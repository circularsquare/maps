//! Line paths, stretches, routes and path search.

use super::*;
use crate::track::compile::{WAY_AB, WAY_BA};
use crate::track::platgoal::{Aim, HopEnds};

/// T-3975: penalty (s) added to each virtual same-piece track hop in the relaxed crossover search (`05-sim.md` 5),
/// so virtual crossovers are used only when no real route serves and as few times as possible.
pub const CROSSOVER_PENALTY_S: f64 = 600.0;

/// T-3975: a virtual same-piece track hop taken by the relaxed route search (`find_hop_relaxed`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VirtualHop {
    pub piece: u32,
    pub from_key: u8,
    pub to_key: u8,
    pub dir: u32,
    pub part: u32,
    /// Index in the hop path of the entry on `to_key` (reached via the virtual hop from `at - 1`).
    pub at: usize,
}

/// T-3975: extract every virtual same-piece track hop from a relaxed hop path.
pub fn extract_virtual_hops(path: &[PathEntry]) -> Vec<VirtualHop> {
    let mut out = vec![];
    for (i, w) in path.windows(2).enumerate() {
        let (a, b) = (w[0], w[1]);
        if path_edge(a) == path_edge(b) && path_dir(a) == path_dir(b) && path_part(a) == path_part(b) && path_key(a) != path_key(b) {
            out.push(VirtualHop {
                piece: path_edge(a),
                from_key: path_key(a),
                to_key: path_key(b),
                dir: path_dir(a),
                part: path_part(a),
                at: i + 1,
            });
        }
    }
    out
}

/// A route search over track ends (T-4033): its states are path entries, held by derived edge (a part of a track,
/// T-4037) and direction. Ties pop in app entry order (`app_entry`, then the entry), as when an entry named only a
/// piece, so routes of equal time come out as they did.
struct Search<'a> {
    net: &'a Network,
    buf: Buf,
}

/// A search's tables, kept between searches (`POOL`) so each starts from clean ones without filling them again: a
/// route search on a big network touches a few hundred of its states.
#[derive(Default)]
struct Buf {
    dist: Vec<f64>,
    /// The entry each state was reached from (`PathEntry::raw`), 0 for none.
    prev: Vec<u64>,
    touched: Vec<u32>,
    heap: BinaryHeap<Step>,
}

thread_local! {
    static POOL: std::cell::RefCell<Vec<Buf>> = const { std::cell::RefCell::new(vec![]) };
}

impl Drop for Search<'_> {
    fn drop(&mut self) {
        let mut buf = std::mem::take(&mut self.buf);
        for &i in &buf.touched {
            buf.dist[i as usize] = f64::INFINITY;
            buf.prev[i as usize] = 0;
        }
        buf.touched.clear();
        buf.heap.clear();
        POOL.with(|p| p.borrow_mut().push(buf));
    }
}

/// How the train of a hop (`find_hop`) stands at its first stop: none arrived (a line's first stop), by a side of the
/// node (`find_path`'s side test, which seeds every leaving track on the other side), on a path entry mid-run (a
/// line's hop after the first: reversing in-place pays `REVERSAL_SEARCH_S`), or standing at a terminus (`Terminus`:
/// reversing in-place is the normal terminus turnaround with no mid-run reversal penalty, so a faster turnback
/// crossover beats detouring around a far end loop).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Arrived {
    None,
    Side(u8),
    On(PathEntry),
    Terminus(PathEntry),
}

impl Arrived {
    /// The arrival after a hop whose path is `p`.
    pub fn after(p: &[PathEntry]) -> Arrived {
        p.last().map_or(Arrived::None, |&q| Arrived::On(q))
    }
    /// The path entry the train arrived on, if any (`On` or `Terminus`).
    pub fn entry(self) -> Option<PathEntry> {
        match self {
            Arrived::On(p) | Arrived::Terminus(p) => Some(p),
            Arrived::None | Arrived::Side(_) => None,
        }
    }
}

/// A heap entry: the time, the tie order (app entry, then entry) and the state's index.
struct Step(f64, u64, u32);
impl PartialEq for Step {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o) == Ordering::Equal
    }
}
impl Eq for Step {}
impl PartialOrd for Step {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Step {
    fn cmp(&self, o: &Self) -> Ordering {
        o.0.total_cmp(&self.0).then(o.1.cmp(&self.1))
    }
}

impl<'a> Search<'a> {
    fn new(net: &'a Network) -> Search<'a> {
        let n = 2 * net.d_slots();
        let mut buf = POOL.with(|p| p.borrow_mut().pop()).unwrap_or_default();
        if buf.dist.len() < n {
            buf.dist.resize(n, f64::INFINITY);
            buf.prev.resize(n, 0);
        }
        Search { net, buf }
    }

    #[inline]
    fn index(&self, d: u32, p: PathEntry) -> usize {
        self.net.d_slot(d) * 2 + path_dir(p) as usize
    }

    fn at(&self, p: PathEntry) -> Option<usize> {
        self.net.entry_d(p).map(|d| self.index(d, p))
    }

    /// Entry `p` on derived edge `d` reached at `t` s from entry `from` (None at the start), where that is sooner
    /// than before.
    fn reach(&mut self, p: PathEntry, d: u32, t: f64, from: Option<PathEntry>) -> bool {
        let i = self.index(d, p);
        let b = &mut self.buf;
        if t < b.dist[i] {
            if b.dist[i] == f64::INFINITY {
                b.touched.push(i as u32);
            }
            b.dist[i] = t;
            b.prev[i] = from.map_or(0, |q| q.raw());
            b.heap.push(Step(t, p.app_order(), i as u32));
            return true;
        }
        false
    }

    /// `reach` for an entry whose derived edge is not known yet (a search's start), at its running time plus `extra`.
    fn start(&mut self, p: PathEntry, extra: f64) {
        if let Some(d) = self.net.entry_d(p) {
            self.reach(p, d, self.net.entry_d_time(p, d) + extra, None);
        }
    }

    /// The next entry to settle: its time, the entry and its derived edge.
    fn pop(&mut self) -> Option<(f64, PathEntry, u32)> {
        while let Some(Step(t, o, i)) = self.buf.heap.pop() {
            if t <= self.buf.dist[i as usize] {
                return Some((t, PathEntry::from_app_order(o), self.net.d_of_slot(i as usize / 2)));
            }
        }
        None
    }

    fn path_to(&self, p: PathEntry) -> Vec<PathEntry> {
        let mut out = vec![p];
        let mut cur = p;
        while let Some(q) = self.at(cur).map(|i| self.buf.prev[i]).filter(|&q| q != 0).map(PathEntry::from_raw) {
            out.push(q);
            cur = q;
        }
        out.reverse();
        out
    }
}


/// T-4255: the first arrivals at every node from one origin (on side 0, side 1 and either), kept to answer the many hops
/// of a stop-marker scan with the same tie order as a single hop (`find_hop`); valid for one state of the network. It
/// holds only the states its search reached.
#[cfg(feature = "track-api")]
pub(crate) struct PathTree {
    /// per node reached, its first arrival on side 0, side 1 and either (`PathEntry::raw`, 0 for none)
    arrivals: std::collections::HashMap<u32, [u64; 3]>,
    /// each state reached (`Search::index`) and the entry it was reached from (raw, 0 for none), by state
    prev: Vec<(u32, u64)>,
    /// T-4772: at each station reached whose platforms name their tracks, every arrival in time order (time, side, raw),
    /// for the platform aim (`Aim`)
    plats: std::collections::HashMap<u32, Vec<(f64, u8, u64)>>,
}

#[cfg(feature = "track-api")]
impl PathTree {
    /// The path to `to` (arriving on side `want` where given), as `find_hop` aims it at the platforms there by `picks`.
    pub(crate) fn path(&self, net: &Network, to: u32, want: Option<u8>, picks: [Option<u8>; 2]) -> Option<(Vec<PathEntry>, u8)> {
        if let Some(list) = self.plats.get(&to) {
            let mut aim = crate::track::platgoal::Aim::new(net, to, want, picks);
            for &(t, side, raw) in list {
                if aim.offer(net, t, side, PathEntry::from_raw(raw)) {
                    break;
                }
            }
            let (end, side) = aim.finish(net)?;
            return Some((self.chain(net, end), side));
        }
        let a = self.arrivals.get(&to)?;
        let end = a[want.map_or(2, |w| w as usize)];
        if end == 0 {
            return None;
        }
        Some((self.chain(net, end), u8::from(end != a[0])))
    }

    /// The entries from the search's start to the one reached as `end` (raw).
    fn chain(&self, net: &Network, end: u64) -> Vec<PathEntry> {
        let mut cur = PathEntry::from_raw(end);
        let mut out = vec![cur];
        while let Some(i) = net.entry_d(cur).map(|d| net.d_slot(d) * 2 + path_dir(cur) as usize) {
            let Ok(k) = self.prev.binary_search_by_key(&(i as u32), |x| x.0) else { break };
            if self.prev[k].1 == 0 {
                break;
            }
            cur = PathEntry::from_raw(self.prev[k].1);
            out.push(cur);
        }
        out.reverse();
        out
    }
}

impl Network {
    /// The constructed station or edge set is complete for a line: it can carry trains.
    pub fn line_constructed(&self, l: u32) -> bool {
        if let Some(r) = self.line_bus.get(l as usize).and_then(|b| b.as_ref()) {
            return r.built;
        }
        if let Some(r) = self.line_ferry.get(l as usize).and_then(|f| f.as_ref()) {
            return r.built && self.line_stops(l).iter().all(|&s| self.node_ok(s) && self.station_built(s));
        }
        self.line_path(l).iter().all(|&p| self.entry_built(p)) && self.back_built(l) && self.line_stops(l).iter().all(|&s| self.node_ok(s) && self.station_built(s) && self.stop_platforms_built(l, s))
    }

    /// T-5066: whether every stop line `l` makes at constructed station `s` can run on constructed platforms
    /// (ignoring `face_blueprint` platforms, so an existing line passing a new blueprint platform keeps running
    /// while a line that only stops or turns on one waits for Construct).
    fn stop_platforms_built(&self, l: u32, s: u32) -> bool {
        if !self.has_blueprint_platforms(s) {
            return true;
        }
        let (stops, path) = (self.line_stops(l), self.line_path(l));
        if path.is_empty() {
            return true;
        }
        let rules = self.line_rules(l);
        let picks = self.line_picks(l);
        let circle = self.loop_kind(stops, path) == LoopKind::Circle;
        let nodes: Vec<u32> = std::iter::once(self.path_nodes(path[0]).0).chain(path.iter().map(|&p| self.path_nodes(p).1)).collect();
        let fwd_stops = self.fwd_stops_of(stops, path, rules, picks);
        let turns = self.stop_reversals(path);
        let Some((at, _)) = self.match_run(&nodes, &fwd_stops, &turns, rules, path) else { return true };
        let idx: Vec<u32> = at.iter().map(|&k| k as u32).collect();
        let fwd = self.run_passes_as(path, &idx, circle, true);
        let rev = if self.line_runs_once(l) {
            None
        } else if let Some((rs, b)) = self.back_run(l) {
            if b.is_empty() {
                None
            } else {
                let rnodes: Vec<u32> = std::iter::once(self.path_nodes(b[0]).0).chain(b.iter().map(|&p| self.path_nodes(p).1)).collect();
                self.match_run(&rnodes, &rs, &self.stop_reversals(&b), rules, &b).map(|(ra, _)| {
                    let mut r = self.run_passes_as(&b, &ra.into_iter().map(|k| k as u32).collect::<Vec<_>>(), circle, true);
                    r.reverse();
                    r
                })
            }
        } else {
            None
        };
        let n = stops.len();
        let pturns = self.path_reversals(path);
        let asym = rev.as_ref().is_some_and(|r| r.len() != n) || self.exact_asymmetric(l);
        for j in 0..n {
            if stops[j] != s {
                continue;
            }
            let end = j == 0 || j + 1 == n || pturns.contains(&at[j]);
            if asym {
                if fwd[j] {
                    return false;
                }
                continue;
            }
            let passed = fwd[j] && rev.as_ref().map_or(true, |r| r[j]);
            if passed || (end && (fwd[j] || rev.as_ref().is_some_and(|r| r[j]))) {
                return false;
            }
        }
        true
    }

    /// T-4897: whether exact rail line `l` has an independent return run whose stops share no common order with
    /// its forward run (`line_back[l]` holds a custom return stop list that is not the reversed forward stops / picks).
    pub fn exact_asymmetric(&self, l: u32) -> bool {
        let i = l as usize;
        if !self.line_ok(l) || !self.line_exact[i] || self.is_bus(l) || self.is_ferry(l) || self.line_runs_once(l) {
            return false;
        }
        let Some(b) = self.line_back.get(i).and_then(|b| b.as_ref()) else { return false };
        let stops = self.line_stops(l);
        if b.stops.len() != stops.len() {
            return true;
        }
        let picks = self.line_picks(l);
        let n = stops.len();
        !(0..n).all(|k| {
            let s = stops[n - 1 - k];
            b.stops[k] == s || picks.iter().any(|&(a, m)| a == s && m == b.stops[k])
        })
    }

    /// Whether a rail line's return run is on constructed track (`entry_built`): its path's partners where every entry
    /// has one (T-4085: a partner may be a track still in the blueprint), else its routed return (T-3422).
    fn back_built(&self, l: u32) -> bool {
        let path = self.line_path(l);
        if self.line_runs_once(l) {
            return true;
        }
        if self.exact_asymmetric(l) {
            return self.line_back[l as usize].as_ref().is_some_and(|b| {
                b.path.iter().all(|&p| self.entry_built(p)) && b.stops.iter().all(|&s| self.node_ok(s) && self.station_built(s))
            });
        }
        if self.partner_return(self.line_stops(l), path, self.line_rules(l), self.line_picks(l)) {
            path.iter().all(|&p| self.partner_entry(p).is_some_and(|q| self.entry_built(q)))
        } else {
            self.back_path(l).map_or(true, |b| b.iter().all(|&p| self.entry_built(p)))
        }
    }

    /// T-3474: the part of a rail line's plan its trains run. A constructed line runs all of it; one
    /// that is not runs the longest stretch of consecutive constructed stops joined by constructed
    /// track with a constructed way back (ties to more stops, then the earlier). None while no two
    /// stops are joined so (the whole plan is previewed), and for buses and ferries. A built arc of
    /// a loop is an open line, run both ways.
    pub fn line_stretch(&self, l: u32) -> Option<Stretch> {
        let i = l as usize;
        if !self.line_ok(l) || self.line_bus[i].is_some() || self.line_ferry[i].is_some() {
            return None;
        }
        let (stops, path) = (self.line_stops(l), self.line_path(l));
        if stops.len() < 2 || path.is_empty() {
            return None;
        }
        if self.line_constructed(l) {
            return Some(Stretch { stop0: 0, stop1: stops.len() as u32, path0: 0, path1: path.len() as u32 });
        }
        let built_stop = |s: u32| self.node_ok(s) && self.station_built(s) && self.stop_platforms_built(l, s);
        let built_entry = |p: PathEntry| self.entry_built(p);
        if stops.iter().filter(|&&s| built_stop(s)).count() < 2 {
            return None;
        }
        let rules = self.line_rules(l);
        // T-4036: on the stop nodes (a stop may be an anchor), places as path indices
        let sn = self.stop_nodes_for(path, stops);
        let (at, _) = self.match_run(&sn.nodes, stops, &self.stop_turns(&sn, path), rules, &sn.arr)?;
        let pos: Vec<usize> = at.iter().map(|&k| sn.path_from(k)).collect();
        let end_of: Vec<usize> = at.iter().map(|&k| sn.path_to(k)).collect();
        let mut best: Option<(Stretch, f64, usize)> = None;
        for a in 0..stops.len() {
            if !built_stop(stops[a]) {
                continue;
            }
            let (mut end, mut len) = (pos[a], 0.0);
            for b in a + 1..stops.len() {
                let next = end_of[b];
                // a stop passed twice (a balloon, a loop back past its first stop) ends the stretch
                if !built_stop(stops[b]) || next <= end || !path[end..next].iter().all(|&p| built_entry(p)) {
                    break;
                }
                len += path[end..next].iter().map(|&p| self.entry_len(p)).sum::<f64>();
                end = next;
                let (ss, sp) = (&stops[a..=b], &path[pos[a]..end]);
                let once = self.runs_once(l, ss, sp);
                if !once && !self.back_run_with(ss, sp, rules, self.line_picks(l)).is_some_and(|(_, back)| back.iter().all(|&p| built_entry(p))) {
                    continue;
                }
                let n = b - a + 1;
                if best.map_or(true, |(_, been, m)| len > been + 1e-9 || ((len - been).abs() <= 1e-9 && n > m)) {
                    best = Some((Stretch { stop0: a as u32, stop1: b as u32 + 1, path0: pos[a] as u32, path1: end as u32 }, len, n));
                }
            }
        }
        best.map(|b| b.0)
    }

    /// T-3474: a line runs part of its plan only: its stretch is not the whole of it.
    pub fn stretch_is_part(&self, l: u32, s: &Stretch) -> bool {
        s.stop0 != 0 || s.stop1 as usize != self.line_stops(l).len() || s.path0 != 0 || s.path1 as usize != self.line_path(l).len()
    }

    /// The edges only a rail line's return run takes, round one-way track such as a flyover's other
    /// leg (T-3422): they must be constructed for it to run, as its path's are.
    pub fn back_only_edges(&self, l: u32) -> Vec<u32> {
        let path = self.line_path(l);
        if self.line_runs_once(l) || (!self.exact_asymmetric(l) && self.partner_return(self.line_stops(l), path, self.line_rules(l), self.line_picks(l))) {
            return vec![];
        }
        let Some(back) = self.back_path(l) else { return vec![] };
        let mut out: Vec<u32> = back.iter().map(|&p| path_edge(p)).filter(|e| !path.iter().any(|&p| path_edge(p) == *e)).collect();
        out.sort_unstable();
        out.dedup();
        out
    }

    /// The point of an edge nearest to (x, y): chainage and distance, m.
    pub fn project(&self, e: u32, x: f64, y: f64) -> (f64, f64) {
        // T-4248: the copy of the point nearest the edge, whose pieces run on from its a end
        let x = frame::near_x(x, self.node_x[self.edge_a[e as usize] as usize]);
        geom::project(self.edge_pieces(e), x, y)
    }

    // ---------------------------------------------------------------- routing

    /// Whether a path entry (edge, direction) may run: a track of the piece runs its way (not
    /// against one-way single track, T-3094), or it is a stub turn's wrong-way leg (T-5415).
    pub fn dir_ok(&self, p: PathEntry) -> bool {
        self.entry_track(p).is_some()
    }

    /// A rail line whose trains run its path once round, one way: a loop set to run one way (T-2981),
    /// or one whose track takes it round only one way (`runs_once`).
    pub fn line_runs_once(&self, l: u32) -> bool {
        self.runs_once(l, self.line_stops(l), self.line_path(l))
    }

    /// Whether line `l` run over `stops` and `path` (its plan or the stretch it runs) is a loop that
    /// runs once round, one way: set so (T-2981), or set both ways where its return run cannot go
    /// round the other way as run 0 goes round (T-3835): one-way track sends it round again, or back
    /// at a station partway, which no player means by a loop.
    pub fn runs_once(&self, l: u32, stops: &[u32], path: &[PathEntry]) -> bool {
        self.loop_kind(stops, path) != LoopKind::None && (self.line_one_way.get(l as usize).copied().unwrap_or(false) || !self.back_laps(stops, path, self.line_rules(l), self.line_picks(l)))
    }

    /// T-3835: a loop's return run goes round once as run 0 does: its path run backward runs, or the
    /// way back `back_run_of` finds turns back no more often than run 0's path and passes the first
    /// stop no more often (no second lap).
    pub fn back_laps(&self, stops: &[u32], path: &[PathEntry], rules: StopRules, picks: &[(u32, u32)]) -> bool {
        if self.partner_return(stops, path, rules, picks) {
            return true;
        }
        let Some((_, back)) = self.back_run_with(stops, path, rules, picks) else { return false };
        let first = stops[0];
        let passes = |p: &[PathEntry]| p.iter().filter(|&&e| self.path_nodes(e).1 == first).count();
        self.path_reversals(&back).len() <= self.path_reversals(path).len() && passes(&back) <= passes(path)
    }

    /// T-4000: whether line `l` runs over `stops` and `path`, by `check_line`'s rules (a way back
    /// included). A removal reroutes a line only onto such a path, else leaves it broken: a reroute
    /// `check_line` refuses would refuse the removal.
    pub fn route_runs(&self, l: u32, stops: &[u32], path: &[PathEntry]) -> bool {
        self.check_route(l, stops, path, self.runs_once(l, stops, path)).is_ok()
    }

    /// A loop set to run one way (T-2981), over `stops` and `path`, whatever its track allows.
    pub(super) fn set_once(&self, l: u32, stops: &[u32], path: &[PathEntry]) -> bool {
        self.line_one_way.get(l as usize).copied().unwrap_or(false) && self.loop_kind(stops, path) != LoopKind::None
    }

    /// The path of a line's return run (T-3094): its path run backward, or where that runs against a
    /// one-way track, the route back through its run 1 stops (`back_run_of`, T-3348). None when
    /// there is no way back.
    pub fn back_path_of(&self, stops: &[u32], path: &[PathEntry], rules: StopRules) -> Option<Vec<PathEntry>> {
        self.back_run_of(stops, path, rules).map(|r| r.1)
    }

    /// Line `l`'s return path (`back_run`: the one it keeps, else worked out).
    pub fn back_path(&self, l: u32) -> Option<Vec<PathEntry>> {
        self.back_run(l).map(|r| r.1)
    }

    /// Rail lines whose kept return run (`line_back`) runs over any of `edges` (sorted).
    pub fn back_over(&self, edges: &[u32]) -> Vec<u32> {
        if edges.is_empty() {
            return vec![];
        }
        (0..self.line_count() as u32)
            .filter(|&l| {
                self.line_ok(l)
                    && self.line_bus.get(l as usize).map_or(true, |b| b.is_none())
                    && self.line_ferry.get(l as usize).map_or(true, |f| f.is_none())
                    && self.line_back[l as usize].as_ref().is_some_and(|b| b.path.iter().any(|&p| edges.binary_search(&path_edge(p)).is_ok()))
            })
            .collect()
    }

    /// T-3954: the rail lines an edit of the pieces `edges` (sorted) may change the return run of, beyond the lines
    /// whose own path runs over them: those keeping a routed return over one of them (`line_back`); those whose
    /// return has no partner somewhere and keeps none (no way back was found, or a loop run one way by its track:
    /// track built anywhere may give them one, T-3835), looked for again after every edit; and those stopping beside
    /// a one-way platform (`way_beside`).
    pub fn back_watch(&self, edges: &[u32]) -> Vec<u32> {
        let over = |l: u32| self.line_back[l as usize].as_ref().is_some_and(|b| b.path.iter().any(|&p| edges.binary_search(&path_edge(p)).is_ok()));
        // T-3973: a track closed to a line by its purpose leaves a partner as one-way track does
        let any_one_way = self.any_one_way() || !self.only_sets.is_empty();
        (0..self.line_count() as u32)
            .filter(|&l| {
                self.line_ok(l)
                    && self.line_bus.get(l as usize).map_or(true, |b| b.is_none())
                    && self.line_ferry.get(l as usize).map_or(true, |f| f.is_none())
                    && (over(l)
                        || (any_one_way
                            && ((self.line_back[l as usize].is_none() && self.line_path(l).iter().any(|&p| self.partner_entry(p).map_or(true, |q| !self.open_to(q, self.line_rules(l).line)))) || self.way_beside(l))
                            // (a loop set to run one way needs no return)
                            && !(self.set_once(l, self.line_stops(l), self.line_path(l)) && self.stretch_set_once(l))))
            })
            .collect()
    }

    /// `back_watch`'s two reasons to look beyond the edited pieces, anywhere: a track with no partner (one-way single
    /// track, a double running one way, the odd track of three: `partner_entry` gives none) or a station whose platform
    /// serves one way (`way_limited`, so `way_beside`).
    pub(crate) fn any_one_way(&self) -> bool {
        (0..self.edge_count() as u32).any(|e| self.edge_ok(e) && self.piece_tracks(e).any(|t| self.track(t).partner.is_none()))
            || (0..self.node_count() as u32).any(|n| self.node_ok(n) && self.platform_len(n) > 0 && self.way_limited(n))
    }

    /// T-3348: line `l` stops at a station whose platform serves one way, so a run may stop at a station beside it
    /// (`way_stops`, its stored pick, which an edit near may take away, `TrackWorld::pick_ops`), and an edit anywhere
    /// near may add or take one: such a line's runs are rebuilt after every edit.
    pub fn way_beside(&self, l: u32) -> bool {
        !self.line_picks(l).is_empty() || self.line_stops(l).iter().any(|&s| self.node_ok(s) && self.way_limited(s))
    }

    /// T-3474: `line_runs_once` for the part of the plan its trains run: a loop's built arc runs
    /// both ways.
    pub fn stretch_runs_once(&self, l: u32) -> bool {
        match self.line_stretch(l) {
            Some(s) => self.runs_once(l, s.stops(self.line_stops(l)), s.path(self.line_path(l))),
            None => self.line_runs_once(l),
        }
    }

    /// `stretch_runs_once` by the line's setting alone.
    pub(super) fn stretch_set_once(&self, l: u32) -> bool {
        match self.line_stretch(l) {
            Some(s) => self.set_once(l, s.stops(self.line_stops(l)), s.path(self.line_path(l))),
            None => self.set_once(l, self.line_stops(l), self.line_path(l)),
        }
    }

    /// Fastest path from `from` to `to` over valid moves, by speed-limit running time. `arrived`
    /// is the side the train came in on at `from`, or None at a line's first stop. It leaves on
    /// the other side, or turns back there at `REVERSAL_SEARCH_S` extra; on the way it may turn
    /// back at a track end at the same cost, a station there or not (T-797, T-3595: never at a
    /// through station it passes or a junction). Returns the path and the side it arrives on at `to`.
    /// Tram track only for a hop to or from a tram stop (T-3889).
    pub fn find_path(&self, from: u32, to: u32, arrived: Option<u8>) -> Option<(Vec<PathEntry>, u8)> {
        self.find_path_side(from, to, arrived, None, self.tram_stop(from) || self.tram_stop(to))
    }

    /// `find_path` arriving at `to` on the side `want` when given (T-798: a loop's closing hop
    /// arrives so the train carries on round). `tram`: the hop is a tram line's, which may run on
    /// any track; else it keeps off tram track (T-3889).
    pub fn find_path_side(&self, from: u32, to: u32, arrived: Option<u8>, want: Option<u8>, tram: bool) -> Option<(Vec<PathEntry>, u8)> {
        self.find_hop(from, to, arrived.map_or(Arrived::None, Arrived::Side), want, tram, HopEnds::default())
    }

    /// T-4772: of a run's first hop's `seeds` (entry leaving `from`, side), those standing first at the platform `picks`
    /// names for the side they leave by, where any does (`first_stop_point`); a side whose pick none stands at keeps all.
    fn start_at_picks(&self, from: u32, picks: [Option<u8>; 2], seeds: &mut Vec<(PathEntry, u8)>) {
        if !self.by_track(from) {
            return;
        }
        let aimed = |st: PathEntry| -> Option<(u8, bool)> {
            let side = self.leave_side(st)?;
            let want = picks[side as usize].filter(|p| self.side_places(from, side).contains(p))?;
            let at = self.first_stop_point(from, st).and_then(|sp| self.platform_place(from, sp.platform));
            Some((side, at == Some(want)))
        };
        let marks: Vec<Option<(u8, bool)>> = seeds.iter().map(|x| aimed(x.0)).collect();
        let hit = [0u8, 1].map(|w| marks.iter().any(|m| *m == Some((w, true))));
        let mut k = 0;
        seeds.retain(|_| {
            let keep = marks[k].map_or(true, |(w, on)| on || !hit[w as usize]);
            k += 1;
            keep
        });
    }

    /// `find_path_side` for a hop of a line: the train at `from` arrived as `arrived` says (on the previous hop's last
    /// entry, T-4036), so it leaves by its track end's moves and turns there by the node's turn moves.
    ///
    /// A stop may be an anchor (a station inside a piece, where the compile cuts its tracks, T-4036): its cut is a node
    /// of the path like any other (T-4037), a train carrying straight on through it into the next part of its track or
    /// turning back onto the same part the other way (`table_from`). The side a train arrives on at an anchor is its
    /// direction along the piece (0 a to b, `arrive_side`).
    ///
    /// T-4772: at a station whose platforms name their tracks it arrives on a track with a platform serving the way it
    /// comes in, by the line's picks there (`ends`, `platgoal::Aim`); a hop starting a run leaves from the platform its
    /// pick at `from` names where it can.
    ///
    /// T-4929: through the hop's waypoints (`ends.vias`) in order, each the first arrival on its track or that track's
    /// partner from the one before, a train never turning back at one but at a track end; one whose track is gone, or
    /// that no train reaches, is passed over.
    pub fn find_hop(&self, from: u32, to: u32, arrived: Arrived, want: Option<u8>, tram: bool, ends: HopEnds) -> Option<(Vec<PathEntry>, u8)> {
        self.find_hop_in(from, to, arrived, want, tram, ends, false)
    }

    /// T-5244: `find_hop` with strict platform aim (`Aim::new_strict`, no `PLAT_REACH_S` fallback to another track)
    /// for exact-mode rail lines.
    pub fn find_hop_strict(&self, from: u32, to: u32, arrived: Arrived, want: Option<u8>, tram: bool, ends: HopEnds) -> Option<(Vec<PathEntry>, u8)> {
        self.find_hop_in(from, to, arrived, want, tram, ends, true)
    }

    #[allow(clippy::too_many_arguments)]
    fn find_hop_in(&self, from: u32, to: u32, arrived: Arrived, want: Option<u8>, tram: bool, ends: HopEnds, strict: bool) -> Option<(Vec<PathEntry>, u8)> {
        if ends.vias[0].is_none() {
            return self.hop_to_avoid(from, to, arrived, want, tram, ends, true, None, strict);
        }
        let live: Vec<_> = ends.vias.iter().flatten().copied().filter(|&v| self.hop_via_live(v)).collect();
        if live.is_empty() {
            return self.hop_to_avoid(from, to, arrived, want, tram, HopEnds { vias: Default::default(), ..ends }, true, None, strict);
        }
        if let Some(r) = self.find_hop_vias(from, to, arrived, want, tram, ends, &live, strict) {
            return Some(r);
        }
        // T-4929 / T-5175: a waypoint no loop-free route reaches is passed over so a track edit never breaks a live
        // line (`vias_now` drops it; `via_slot` verifies the new waypoint was hit in its hop so adding one is refused).
        if live.len() > 1 {
            for i in (0..live.len()).rev() {
                let mut sub = live.clone();
                sub.remove(i);
                if let Some(r) = self.find_hop_vias(from, to, arrived, want, tram, ends, &sub, strict) {
                    return Some(r);
                }
            }
        }
        self.hop_to_avoid(from, to, arrived, want, tram, HopEnds { vias: Default::default(), ..ends }, true, None, strict)
    }

    /// T-5175: route one hop through `live` waypoints in order without repeating any directed `(piece, part, dir)`
    /// segment across sub-legs, so a wrong-way 1-way bypass waypoint never forces a giant loop.
    #[allow(clippy::too_many_arguments)]
    fn find_hop_vias(
        &self, from: u32, to: u32, arrived: Arrived, want: Option<u8>, tram: bool, ends: HopEnds, live: &[crate::track::vias::HopVia], strict: bool,
    ) -> Option<(Vec<PathEntry>, u8)> {
        let make_aim = |want: Option<u8>, picks: [Option<u8>; 2]| {
            if strict { Aim::new_strict(self, to, want, picks, true) } else { Aim::new(self, to, want, picks) }
        };
        let (mut path, mut at, mut arr, mut picks, mut from_side, mut turn) = (vec![], from, arrived, ends.from, ends.from_side, true);
        let mut avoid: std::collections::HashSet<(u32, u32, u32)> = std::collections::HashSet::new();
        let mut prev_via: Option<crate::track::vias::HopVia> = None;
        for (k, &v) in live.iter().enumerate() {
            let target = self.via_target(v);
            let already_on = match (arr.entry(), prev_via) {
                (Some(st), Some(pv)) if self.via_hits(target, st) && pv.0 == v.0 => {
                    if path_dir(st) == 0 { v.2 >= pv.2 } else { v.2 <= pv.2 }
                }
                _ => false,
            };
            if already_on {
                prev_via = Some(v);
                if at == to && k + 1 == live.len() {
                    if let Some(st) = arr.entry() {
                        let side = self.arrive_side(st).unwrap_or(0);
                        if make_aim(want, ends.to).takes(self, side, st) {
                            return Some((path, side));
                        }
                    }
                }
                continue;
            }
            let avoid_opt = (!avoid.is_empty()).then_some(&avoid);
            let (s, hit) = self.search_hop_in::<false>(at, arr, tram, picks, from_side, ends.line, turn, avoid_opt, |_, st, _, _| self.via_hits(target, st));
            let (st, side) = hit?;
            let seg = s.path_to(st);
            for &p in &seg {
                avoid.insert((path_edge(p), path_part(p), path_dir(p)));
            }
            path.extend(seg);
            at = self.arrive_at(st).0;
            prev_via = Some(v);
            // arrived at `to` on its last waypoint: the hop ends there if `to`'s platform and side are the ones aimed at, else
            // (or with waypoints still to pass) it goes on and comes back
            if at == to && k + 1 == live.len() && make_aim(want, ends.to).takes(self, side, st) {
                return Some((path, side));
            }
            (arr, picks, from_side, turn) = (Arrived::On(st), [None; 2], None, self.turn_end(at));
        }
        let avoid_opt = (!avoid.is_empty()).then_some(&avoid);
        let (rest, side) = self.hop_to_avoid(at, to, arr, want, tram, HopEnds { from: picks, to: ends.to, from_side, line: ends.line, vias: Default::default() }, turn, avoid_opt, strict)?;
        path.extend(rest);
        Some((path, side))
    }

    #[allow(clippy::too_many_arguments)]
    fn hop_to_avoid(&self, from: u32, to: u32, arrived: Arrived, want: Option<u8>, tram: bool, ends: HopEnds, turn: bool, avoid: Option<&std::collections::HashSet<(u32, u32, u32)>>, strict: bool) -> Option<(Vec<PathEntry>, u8)> {
        let mut aim = if strict { Aim::new_strict(self, to, want, ends.to, true) } else { Aim::new(self, to, want, ends.to) };
        let (s, _) = self.search_hop_in::<false>(from, arrived, tram, ends.from, ends.from_side, ends.line, turn, avoid, |node, st, side, t| if node == to { aim.offer(self, t, side, st) } else { aim.tick(self, t) });
        let (end, side) = aim.finish(self)?;
        Some((s.path_to(PathEntry::from_raw(end)), side))
    }

    /// T-3975: `find_hop` over the relaxed graph (virtual same-piece track hops at `S_time + CROSSOVER_PENALTY_S`,
    /// skipping purpose-barred tracks) with strict platform aim (`Aim::new_strict`).
    #[allow(clippy::too_many_arguments)]
    pub fn find_hop_relaxed(&self, from: u32, to: u32, arrived: Arrived, want: Option<u8>, tram: bool, ends: HopEnds, must_stop: bool) -> Option<(Vec<PathEntry>, u8)> {
        if ends.vias[0].is_none() {
            return self.hop_to_relaxed(from, to, arrived, want, tram, ends, true, must_stop);
        }
        let (mut path, mut at, mut arr, mut picks, mut from_side, mut turn) = (vec![], from, arrived, ends.from, ends.from_side, true);
        let live: Vec<_> = ends.vias.iter().flatten().copied().filter(|&v| self.hop_via_live(v)).collect();
        let mut avoid: std::collections::HashSet<(u32, u32, u32)> = std::collections::HashSet::new();
        let mut prev_via: Option<crate::track::vias::HopVia> = None;
        for (k, &v) in live.iter().enumerate() {
            let target = self.via_target(v);
            let already_on = match (arr.entry(), prev_via) {
                (Some(st), Some(pv)) if self.via_hits(target, st) && pv.0 == v.0 => {
                    if path_dir(st) == 0 { v.2 >= pv.2 } else { v.2 <= pv.2 }
                }
                _ => false,
            };
            if already_on {
                prev_via = Some(v);
                if at == to && k + 1 == live.len() {
                    if let Some(st) = arr.entry() {
                        let side = self.arrive_side(st).unwrap_or(0);
                        if Aim::new_strict(self, to, want, ends.to, must_stop).takes(self, side, st) {
                            return Some((path, side));
                        }
                    }
                }
                continue;
            }
            let avoid_opt = (!avoid.is_empty()).then_some(&avoid);
            let (s, hit) = self.search_hop_in::<true>(at, arr, tram, picks, from_side, ends.line, turn, avoid_opt, |_, st, _, _| self.via_hits(target, st));
            let (st, side) = hit?;
            let seg = s.path_to(st);
            for &p in &seg {
                avoid.insert((path_edge(p), path_part(p), path_dir(p)));
            }
            path.extend(seg);
            at = self.arrive_at(st).0;
            prev_via = Some(v);
            if at == to && k + 1 == live.len() {
                if Aim::new_strict(self, to, want, ends.to, must_stop).takes(self, side, st) {
                    return Some((path, side));
                }
                // T-5049: hit `via` on the final segment into `to`, but `st` doesn't serve `to`'s platform:
                // allow a virtual crossover on the same piece/part/dir onto a track that serves `to`.
                let e = path_edge(st);
                if self.edge_tracks[e as usize] >= 2 {
                    let dir = path_dir(st);
                    let part = path_part(st);
                    let want_bit = if dir == 0 { WAY_AB } else { WAY_BA };
                    let t1 = self.track_of(st);
                    let recs = &self.edge_recs[e as usize];
                    let s1 = recs.slot_of(path_key(st));
                    let mut best: Option<(usize, PathEntry)> = None;
                    for t2 in self.piece_tracks(e) {
                        if Some(t2) == t1 || self.track(t2).way & want_bit == 0 {
                            continue;
                        }
                        let st2 = with_part(self.track_entry(t2, dir), part);
                        if self.edge_barred(e, tram) || !self.open_to(st2, ends.line) {
                            continue;
                        }
                        if Aim::new_strict(self, to, want, ends.to, must_stop).takes(self, side, st2) {
                            let dist = s1.zip(recs.slot_of(self.track(t2).key)).map_or(1, |(a, b)| a.abs_diff(b) as usize);
                            if best.map_or(true, |(bd, _)| dist < bd) {
                                best = Some((dist, st2));
                            }
                        }
                    }
                    if let Some((_, st2)) = best {
                        path.push(st2);
                        return Some((path, side));
                    }
                }
            }
            (arr, picks, from_side, turn) = (Arrived::On(st), [None; 2], None, self.turn_end(at));
        }
        let avoid_opt = (!avoid.is_empty()).then_some(&avoid);
        let (rest, side) = self.hop_to_relaxed_avoid(at, to, arr, want, tram, HopEnds { from: picks, to: ends.to, from_side, line: ends.line, vias: Default::default() }, turn, must_stop, avoid_opt)?;
        path.extend(rest);
        Some((path, side))
    }

    #[allow(clippy::too_many_arguments)]
    fn hop_to_relaxed(&self, from: u32, to: u32, arrived: Arrived, want: Option<u8>, tram: bool, ends: HopEnds, turn: bool, must_stop: bool) -> Option<(Vec<PathEntry>, u8)> {
        self.hop_to_relaxed_avoid(from, to, arrived, want, tram, ends, turn, must_stop, None)
    }

    #[allow(clippy::too_many_arguments)]
    fn hop_to_relaxed_avoid(&self, from: u32, to: u32, arrived: Arrived, want: Option<u8>, tram: bool, ends: HopEnds, turn: bool, must_stop: bool, avoid: Option<&std::collections::HashSet<(u32, u32, u32)>>) -> Option<(Vec<PathEntry>, u8)> {
        let mut aim = Aim::new_strict(self, to, want, ends.to, must_stop);
        let (s, _) = self.search_hop_in::<true>(from, arrived, tram, ends.from, ends.from_side, ends.line, turn, avoid, |node, st, side, t| if node == to { aim.offer(self, t, side, st) } else { aim.tick(self, t) });
        let (end, side) = aim.finish(self)?;
        Some((s.path_to(PathEntry::from_raw(end)), side))
    }

    /// T-3975: route through `stops` over the relaxed graph, returning `(from_station, to_station, hop_path)` per hop.
    pub fn route_hops_relaxed(&self, stops: &[u32], rules: StopRules, tram: bool) -> Result<Vec<(u32, u32, Vec<PathEntry>)>, usize> {
        if stops.len() < 2 || stops.iter().any(|&s| !self.node_ok(s) || self.platform_len(s) == 0) {
            return Err(0);
        }
        let vias = self.hop_vias(stops, rules.vias, rules.run);
        let rules = StopRules { vias: &vias, ..rules };
        let mut hops: Vec<(u32, u32, Vec<PathEntry>)> = vec![];
        let mut prev_last: Option<PathEntry> = None;
        let mut first_entry: Option<PathEntry> = None;
        let closes = stops.len() >= 3 && stops[0] == stops[stops.len() - 1];
        for (k, w) in stops.windows(2).enumerate() {
            let arrived = prev_last.map_or(Arrived::None, Arrived::On);
            let mut ends = HopEnds::of(rules, w[0], w[1], k, prev_last.is_none());
            ends.from_side = self.hop_from_side(stops, k, rules, closes);
            let want = if closes && k + 2 == stops.len() {
                first_entry.and_then(|f| self.leave_side(f).map(|s| 1 - s))
            } else {
                self.hop_want_side(stops, k, rules, closes)
            };
            let must_stop = k + 2 == stops.len() || ends.to.iter().any(|p| p.is_some()) || want.is_some();
            let (p, _) = self.find_hop_relaxed(w[0], w[1], arrived, want, tram, ends, must_stop).ok_or(k)?;
            if first_entry.is_none() {
                first_entry = p.first().copied();
            }
            prev_last = p.last().copied();
            hops.push((w[0], w[1], p));
        }
        Ok(hops)
    }

    /// T-4255: every node's first arrivals from `from` in one search (`PathTree`), for a stop-marker scan.
    #[cfg(feature = "track-api")]
    pub(crate) fn path_tree(&self, from: u32, arrived: Arrived, tram: bool, picks: [Option<u8>; 2], line: Option<u32>) -> PathTree {
        let mut arrivals: std::collections::HashMap<u32, [u64; 3]> = std::collections::HashMap::new();
        let mut plats: std::collections::HashMap<u32, Vec<(f64, u8, u64)>> = std::collections::HashMap::new();
        let (s, _) = self.search_hop(from, arrived, tram, picks, line, true, |node, st, side, t| {
            if self.by_track(node) {
                plats.entry(node).or_default().push((t, side, st.raw()));
            }
            let at = arrivals.entry(node).or_insert([0; 3]);
            if at[side as usize] == 0 {
                at[side as usize] = st.raw();
            }
            if at[2] == 0 {
                at[2] = st.raw();
            }
            false
        });
        let mut prev: Vec<(u32, u64)> = s.buf.touched.iter().map(|&i| (i, s.buf.prev[i as usize])).collect();
        prev.sort_unstable_by_key(|x| x.0);
        PathTree { arrivals, prev, plats }
    }

    /// A hop's search for line `line` from `from`: the entries settled in time order, each with its node, the side it arrives on there
    /// and its time, handed to `done` until it says stop (then that entry and side). A hop starting a run (`arrived`
    /// None) leaves from the platforms `picks` name at `from` where it can (`first_stop_point`). A train arrived on an entry
    /// turns back there only with `turn` (T-4929: never at a waypoint, `find_hop`).
    fn search_hop(&self, from: u32, arrived: Arrived, tram: bool, picks: [Option<u8>; 2], line: Option<u32>, turn: bool, done: impl FnMut(u32, PathEntry, u8, f64) -> bool) -> (Search<'_>, Option<(PathEntry, u8)>) {
        self.search_hop_in::<false>(from, arrived, tram, picks, None, line, turn, None, done)
    }

    #[allow(clippy::too_many_arguments)]
    fn search_hop_in<const RELAXED: bool>(&self, from: u32, arrived: Arrived, tram: bool, picks: [Option<u8>; 2], from_side: Option<u8>, line: Option<u32>, turn: bool, avoid: Option<&std::collections::HashSet<(u32, u32, u32)>>, mut done: impl FnMut(u32, PathEntry, u8, f64) -> bool) -> (Search<'_>, Option<(PathEntry, u8)>) {
        // (T-3973: and a track open only to other lines, as tram track is barred to a train: `line` None is a line in no set;
        // T-5175: and directed segments already traversed in earlier waypoint sub-legs of this hop)
        let barred = |p: PathEntry| {
            self.edge_barred(path_edge(p), tram)
                || !self.open_to(p, line)
                || avoid.is_some_and(|a| a.contains(&(path_edge(p), path_part(p), path_dir(p))))
        };
        let mut s = Search::new(self);
        let (on, rev_cost) = match arrived {
            Arrived::On(p) => (self.entry_d(p).filter(|_| self.arrive_at(p).0 == from).map(|d| (p, d)), REVERSAL_SEARCH_S),
            Arrived::Terminus(p) => (self.entry_d(p).filter(|_| self.arrive_at(p).0 == from).map(|d| (p, d)), 0.0),
            _ => (None, REVERSAL_SEARCH_S),
        };
        if let Some((p, d)) = on {
            let on = self.table_from(p, d, false).chain(self.cut_from(p, d, false)).map(|m| (m, 0.0));
            let turns = self.table_from(p, d, true).chain(self.cut_from(p, d, true)).filter(|_| turn).map(|m| (m, rev_cost));
            let stubs = self.stub_steps(p, turn.then_some(rev_cost)).map(|(q, nd, c)| (q, c, nd));
            for (nst, k, nd) in on.chain(turns).map(|((q, _, nd), c)| (q, c, nd)).chain(stubs) {
                if !barred(nst) {
                    s.reach(nst, nd, self.entry_d_time(nst, nd) + k, None);
                }
            }
            // T-5049: in relaxed search (crossover planning), allow a virtual turnback onto an opposite-way track
            // of the same 2+ track piece at a turning stop so partway switchbacks can auto-lay a turnback crossover.
            if RELAXED && turn {
                let e = path_edge(p);
                if self.edge_tracks[e as usize] >= 2 {
                    let rev_dir = 1 - path_dir(p);
                    let part = path_part(p);
                    let t1 = self.d_track(d);
                    let recs = &self.edge_recs[e as usize];
                    let slot1 = recs.slot_of(self.track(t1).key);
                    let want_bit = if rev_dir == 0 { WAY_AB } else { WAY_BA };
                    let v_cap = self.v_cap(e).max(1.0);
                    for t2 in self.piece_tracks(e) {
                        if t2 == t1 {
                            continue;
                        }
                        let tr2 = self.track(t2);
                        if tr2.way & want_bit == 0 {
                            continue;
                        }
                        let st2 = with_part(self.track_entry(t2, rev_dir), part);
                        if barred(st2) {
                            continue;
                        }
                        let Some(d2) = self.d_of(t2, part) else { continue };
                        let dist_m = slot1
                            .zip(recs.slot_of(tr2.key))
                            .map_or(TRACK_PITCH_M, |(s1, s2)| s1.abs_diff(s2) as f64 * TRACK_PITCH_M);
                        let s_time = geom::s_len(dist_m, v_cap) / v_cap;
                        s.reach(st2, d2, self.entry_d_time(st2, d2) + rev_cost + s_time + CROSSOVER_PENALTY_S, None);
                    }
                }
            }
        } else {
            let arrived = match arrived {
                Arrived::None => None,
                Arrived::Side(x) => Some(x),
                Arrived::On(p) | Arrived::Terminus(p) => self.arrive_side(p),
            };
            // the entries leaving `from`, each by a side: by its ports, or from an anchor's cut both ways along its piece on
            // every track (carrying straight on leaves by the other side from the one arrived on); at a stop the turn
            // moves run from every arriving end on a side to every leaving end there, so turning back on the side a
            // train arrived on is the side test (`arrived` is a side, not a track)
            let mut seeds: Vec<(PathEntry, u8)> = vec![];
            if let Some((e, k)) = self.cut_at(from) {
                for t in self.piece_tracks(e) {
                    for dir in 0..2 {
                        let p = with_part(self.track_entry(t, dir), if dir == 0 { k + 1 } else { k });
                        if self.track_of(p) == Some(t) {
                            seeds.push((p, 1 - dir as u8));
                        }
                    }
                }
            } else {
                let p = &self.node_ports[from as usize];
                for (k, &c) in p.ends().iter().enumerate() {
                    for q in self.port_entries(c) {
                        seeds.push((q, p.side[k]));
                    }
                }
            }
            if arrived.is_none() {
                if let Some(want_from) = from_side {
                    seeds.retain(|&(_, side)| side == want_from);
                }
            }
            if arrived.is_none() && self.by_track(from) {
                let has_plat: Vec<bool> = seeds.iter().map(|&(st, _)| self.first_stop_point(from, st).is_some()).collect();
                let any_plat = [0u8, 1].map(|w| seeds.iter().zip(&has_plat).any(|(&(_, side), &ok)| side == w && ok));
                let mut idx = 0;
                seeds.retain(|&(_, side)| {
                    let keep = has_plat[idx] || !any_plat[side as usize];
                    idx += 1;
                    keep
                });
            }
            if picks.iter().any(|p| p.is_some()) {
                self.start_at_picks(from, picks, &mut seeds);
            }
            for (st, side) in seeds {
                if !barred(st) {
                    s.start(st, if arrived == Some(side) { rev_cost } else { 0.0 });
                }
            }
        }
        while let Some((t, st, d)) = s.pop() {
            let (node, arr) = self.arrive_at(st);
            let arr_side = match arr {
                Some(i) => self.node_ports[node as usize].side[i],
                None => if self.at_cut(st) { path_dir(st) as u8 } else { 0 },
            };
            if done(node, st, arr_side, t) {
                return (s, Some((st, arr_side)));
            }
            if RELAXED {
                let e = path_edge(st);
                if self.edge_tracks[e as usize] >= 2 {
                    let dir = path_dir(st);
                    let part = path_part(st);
                    let t1 = self.d_track(d);
                    let key1 = self.track(t1).key;
                    let recs = &self.edge_recs[e as usize];
                    let slot1 = recs.slot_of(key1);
                    let want_bit = if dir == 0 { WAY_AB } else { WAY_BA };
                    let v_cap = self.v_cap(e).max(1.0);
                    for t2 in self.piece_tracks(e) {
                        if t2 == t1 {
                            continue;
                        }
                        let tr2 = self.track(t2);
                        if tr2.way & want_bit == 0 {
                            continue;
                        }
                        let st2 = with_part(self.track_entry(t2, dir), part);
                        if barred(st2) {
                            continue;
                        }
                        let Some(d2) = self.d_of(t2, part) else { continue };
                        let dist_m = slot1
                            .zip(recs.slot_of(tr2.key))
                            .map_or(TRACK_PITCH_M, |(s1, s2)| s1.abs_diff(s2) as f64 * TRACK_PITCH_M);
                        let s_time = geom::s_len(dist_m, v_cap) / v_cap;
                        s.reach(st2, d2, t + s_time + CROSSOVER_PENALTY_S, Some(st));
                    }
                }
            }
            // T-5415: a stub turn's moves, turning only where any train may (`stubturn.rs`)
            for (nst, nd, c) in self.stub_steps(st, self.turn_end(node).then_some(REVERSAL_SEARCH_S)) {
                if !barred(nst) {
                    s.reach(nst, nd, t + c + self.entry_d_time(nst, nd), Some(st));
                }
            }
            if arr.is_none() {
                // a cut passed on the way (a train never turns back at a stop it passes): on into the next part
                for (nst, _, nd) in self.cut_from(st, d, false) {
                    if !barred(nst) {
                        s.reach(nst, nd, t + self.entry_d_time(nst, nd), Some(st));
                    }
                }
                continue;
            }
            // a train may turn back at a track end (T-797 B3, T-3595), the way it came: onto its partner, by the
            // node's turn move
            let back = if self.turn_end(node) { arr } else { None };
            let turns = back.into_iter().flat_map(|i| self.table_from(st, d, true).filter(move |x| x.1 == i));
            for (nst, k, nd) in self.table_from(st, d, false).chain(turns) {
                if !barred(nst) {
                    let enter = t + if back == Some(k) { REVERSAL_SEARCH_S } else { 0.0 };
                    s.reach(nst, nd, enter + self.entry_d_time(nst, nd), Some(st));
                }
            }
            // T-5049: in relaxed search (crossover planning), allow a virtual turnback at a bare 2+ track end
            // (headshunt) onto an opposite-way track of the same piece so headshunt reversals auto-lay a crossover.
            if RELAXED && back.is_some() {
                let e = path_edge(st);
                if self.edge_tracks[e as usize] >= 2 {
                    let rev_dir = 1 - path_dir(st);
                    let part = path_part(st);
                    let t1 = self.d_track(d);
                    let recs = &self.edge_recs[e as usize];
                    let slot1 = recs.slot_of(self.track(t1).key);
                    let want_bit = if rev_dir == 0 { WAY_AB } else { WAY_BA };
                    let v_cap = self.v_cap(e).max(1.0);
                    for t2 in self.piece_tracks(e) {
                        if t2 == t1 {
                            continue;
                        }
                        let tr2 = self.track(t2);
                        if tr2.way & want_bit == 0 {
                            continue;
                        }
                        let st2 = with_part(self.track_entry(t2, rev_dir), part);
                        if barred(st2) {
                            continue;
                        }
                        let Some(d2) = self.d_of(t2, part) else { continue };
                        let dist_m = slot1
                            .zip(recs.slot_of(tr2.key))
                            .map_or(TRACK_PITCH_M, |(s1, s2)| s1.abs_diff(s2) as f64 * TRACK_PITCH_M);
                        let s_time = geom::s_len(dist_m, v_cap) / v_cap;
                        s.reach(st2, d2, t + self.entry_d_time(st2, d2) + REVERSAL_SEARCH_S + s_time + CROSSOVER_PENALTY_S, Some(st));
                    }
                }
            }
        }
        (s, None)
    }

    /// T-4036: the running time over chainage `s0..s1` of piece `e`, s: its share of `edge_time` by the speed limits
    /// there.
    pub fn piece_time(&self, e: u32, s0: f64, s1: f64) -> f64 {
        let i = e as usize;
        let len = self.edge_len[i];
        if s0 <= 0.0 && s1 >= len {
            return self.edge_time[i];
        }
        let lims = self.edge_limits(e, self.v_cap(e));
        let over = |a: f64, b: f64| lims.iter().map(|l| (l.s1.min(b) - l.s0.max(a)).max(0.0) / l.v.max(1e-6)).sum::<f64>();
        let all = over(0.0, len);
        if all <= 0.0 {
            return self.edge_time[i] * (s1 - s0).max(0.0) / len.max(1e-9);
        }
        self.edge_time[i] * over(s0, s1) / all
    }

    /// Fastest path through a list of stops, hop by hop; it may turn back at a stop.
    pub fn route(&self, stops: &[u32], rules: StopRules) -> Option<Vec<PathEntry>> {
        if stops.iter().any(|&s| !self.node_ok(s) || self.platform_len(s) == 0) { return None; }
        self.route_hops(stops, rules).ok()
    }

    /// `route` over stops that are all stations, or the first hop with no path (T-2895: hop k runs
    /// from stop k to stop k + 1). Past a one-way station on the way back's track (T-3565,
    /// `route_legs`), and a one-way stop the player set (`ones`, T-3711) the other way.
    pub fn route_hops(&self, stops: &[u32], rules: StopRules) -> Result<Vec<PathEntry>, usize> {
        self.route_hops_t(stops, rules, self.stops_tram(stops))
    }

    /// `route_hops` for a tram line's stops or a train line's (`tram`, T-3889: the whole line's, which
    /// `stops` may be only part of).
    pub fn route_hops_t(&self, stops: &[u32], rules: StopRules, tram: bool) -> Result<Vec<PathEntry>, usize> {
        if let Some(p) = self.route_legs_t(stops, rules, tram) {
            return Ok(p);
        }
        self.route_hops_plain_t(stops, rules, tram)
    }

    /// `route_hops` through every stop.
    pub fn route_hops_plain(&self, stops: &[u32]) -> Result<Vec<PathEntry>, usize> {
        self.route_hops_plain_t(stops, StopRules::NONE, self.stops_tram(stops))
    }

    /// `route_hops_plain` with a line's rules: each hop aims at its platform picks (T-4772, `find_hop`).
    pub fn route_hops_plain_t(&self, stops: &[u32], rules: StopRules, tram: bool) -> Result<Vec<PathEntry>, usize> {
        self.route_hops_from(stops, rules, tram, Arrived::None)
    }

    /// Platform side (0 or 1) used at an open run's end stop: at the first stop (`!is_last`), the side
    /// `leave_side(path[0])` that a train arriving from the return run to turn into `path[0]` stands at;
    /// at the last stop (`is_last`), `arrive_side(*path.last())`.
    pub fn run_end_side(&self, path: &[PathEntry], is_last: bool) -> Option<u8> {
        if is_last {
            path.last().and_then(|&p| self.arrive_side(p))
        } else {
            path.first().and_then(|&p| self.leave_side(p))
        }
    }

    /// Leaving side required by `rules.ones` at the first stop (`k == 0`) of an open line (`!closes`, `run == 0`),
    /// symmetric with `hop_want_side` at the far terminus.
    pub(crate) fn hop_from_side(&self, stops: &[u32], k: usize, rules: StopRules, closes: bool) -> Option<u8> {
        if closes || k != 0 || rules.run != 0 {
            return None;
        }
        self.one_stop_side(rules.ones, stops[0])
    }

    /// T-5199, T-5244: arrival side required by `rules.ones` for hop `k` (`stops[k] -> stops[k + 1]`) of an open line
    /// (`!closes`). Only applies at the far terminus (`k + 2 == stops.len()`) on `run == 0` so an explicit platform
    /// pick at a terminus is never ignored by `find_hop`; interior `ones` stops belong to whichever run naturally
    /// arrives on that side (`route_legs_with` / `match_run`) and must never force the other run out-and-back.
    pub(crate) fn hop_want_side(&self, stops: &[u32], k: usize, rules: StopRules, closes: bool) -> Option<u8> {
        if closes || k + 2 != stops.len() || rules.run != 0 {
            return None;
        }
        self.one_stop_side(rules.ones, stops[k + 1])
    }

    /// T-5049: `route_hops_plain_t` starting the first hop with `first_arrived` (e.g. `Arrived::On(last)` for a
    /// physical turnback reversal or tail-track continuation from the previous run's arrival).
    pub fn route_hops_from(&self, stops: &[u32], rules: StopRules, tram: bool, first_arrived: Arrived) -> Result<Vec<PathEntry>, usize> {
        // T-4929, T-5175: each waypoint resolved to an exact hop of these stops for `rules.run`
        let vias = self.hop_vias(stops, rules.vias, rules.run);
        let rules = StopRules { vias: &vias, ..rules };
        let mut path: Vec<PathEntry> = vec![];
        let closes = stops.len() >= 3 && stops[0] == stops[stops.len() - 1];
        for (k, w) in stops.windows(2).enumerate() {
            let arrived = if path.is_empty() { first_arrived } else { Arrived::after(&path) };
            let mut ends = HopEnds::of(rules, w[0], w[1], k, path.is_empty());
            if path.is_empty() && first_arrived == Arrived::None {
                ends.from_side = self.hop_from_side(stops, k, rules, closes);
            }
            let want = if closes && k + 2 == stops.len() { self.carry_on_side(&path) } else { None };
            let carry = want.and_then(|side| self.closing_hop(w[0], w[1], &path, arrived, side, tram, ends));
            let plain_want = self.hop_want_side(stops, k, rules, closes);
            let plain = self.find_hop(w[0], w[1], arrived, plain_want, tram, ends);
            let (p, _) = match (carry, plain) {
                (Some(c), Some(p)) => if self.carry_worth(&path, &c.0, &p.0) { c } else { p },
                (c, p) => c.or(p).ok_or(k)?,
            };
            path.extend_from_slice(&p);
        }
        Ok(path)
    }

    /// T-5244: route an exact-mode run strictly hop-by-hop over `stops`, aiming at each `ExactStop`'s `(side, place)`
    /// via `find_hop_strict` (`Aim::new_strict`, no `PLAT_REACH_S` fallback) while ignoring `ones`/`picks`/`plats`.
    pub fn route_exact_hops(&self, stops: &[ExactStop], rules: StopRules, tram: bool, first_arrived: Arrived) -> Result<Vec<PathEntry>, usize> {
        let hops = self.route_exact_hops_in::<false>(stops, rules, tram, first_arrived)?;
        let mut path = Vec::new();
        for (_, _, p) in hops {
            path.extend_from_slice(&p);
        }
        Ok(path)
    }

    /// T-5394: relaxed counterpart of `route_exact_hops` for crossover planning, sharing the exact same per-stop
    /// aims, loop-closure rules, and first-stop validation while returning `(from_station, to_station, hop_path)` per hop.
    pub fn route_exact_hops_relaxed(&self, stops: &[ExactStop], rules: StopRules, tram: bool, first_arrived: Arrived) -> Result<Vec<(u32, u32, Vec<PathEntry>)>, usize> {
        self.route_exact_hops_in::<true>(stops, rules, tram, first_arrived)
    }

    fn route_exact_hops_in<const RELAXED: bool>(&self, stops: &[ExactStop], rules: StopRules, tram: bool, first_arrived: Arrived) -> Result<Vec<(u32, u32, Vec<PathEntry>)>, usize> {
        if stops.len() < 2 || stops.iter().any(|s| !self.node_ok(s.node) || self.platform_len(s.node) == 0) {
            return Err(0);
        }
        let exact_valid = |s: ExactStop| -> bool {
            if s.side >= 2 {
                return true;
            }
            if self.by_track(s.node) {
                let sp = self.side_places(s.node, s.side);
                !sp.is_empty() && s.place.map_or(true, |p| sp.contains(&p))
            } else {
                self.one_side(s.node).map_or(true, |w| w == s.side)
            }
        };
        if first_arrived == Arrived::None && !exact_valid(stops[0]) {
            return Err(0);
        }
        let nodes: Vec<u32> = stops.iter().map(|s| s.node).collect();
        let vias = self.hop_vias(&nodes, rules.vias, rules.run);
        let mut hops: Vec<(u32, u32, Vec<PathEntry>)> = vec![];
        let mut path: Vec<PathEntry> = vec![];
        let closes = crate::track::net::exact_closed(stops);
        for (k, w) in stops.windows(2).enumerate() {
            let (a, b) = (w[0], w[1]);
            if !exact_valid(b) {
                return Err(k);
            }
            let arrived = if path.is_empty() { first_arrived } else { Arrived::after(&path) };
            let mut from_picks = [None; 2];
            if path.is_empty() && a.side < 2 {
                from_picks[a.side as usize] = a.place;
            }
            let mut to_picks = [None; 2];
            if b.side < 2 {
                to_picks[b.side as usize] = b.place;
            }
            let from_side = (path.is_empty() && first_arrived == Arrived::None && a.side < 2).then_some(a.side);
            let mut ends = HopEnds { from: from_picks, to: to_picks, from_side, line: rules.line, vias: crate::track::vias::hop_vias_of(&vias, k as u32) };
            let want = (b.side < 2).then_some(b.side);
            let find = |want_side: Option<u8>, hop_ends: HopEnds| {
                if RELAXED {
                    self.find_hop_relaxed(a.node, b.node, arrived, want_side, tram, hop_ends, true)
                } else {
                    self.find_hop_strict(a.node, b.node, arrived, want_side, tram, hop_ends)
                }
            };
            let p = if closes && k + 2 == stops.len() {
                if let Some(&first) = path.first() {
                    let close_side = want.or_else(|| self.carry_on_side(&path));
                    if let Some(side) = close_side {
                        if ends.to[side as usize].is_none() {
                            if let Some(pl) = self.close_place(b.node, side, first) {
                                ends.to[side as usize] = Some(pl);
                            }
                        }
                    }
                    let carry = close_side.and_then(|side| {
                        find(Some(side), ends)
                            .filter(|(h, _)| h.last().map_or(true, |&l| self.closes_on_track(first, l)))
                    });
                    let plain = find(want, ends);
                    match (carry, plain) {
                        (Some(c), Some(p)) => if self.carry_worth(&path, &c.0, &p.0) { c.0 } else { p.0 },
                        (c, p) => c.or(p).ok_or(k)?.0,
                    }
                } else {
                    find(want, ends).ok_or(k)?.0
                }
            } else {
                find(want, ends).ok_or(k)?.0
            };
            if path.is_empty() && first_arrived == Arrived::None && !p.is_empty() && a.side < 2 {
                if self.run_end_side(&p, false).is_some_and(|sd| sd != a.side) {
                    return Err(0);
                }
                if let Some(want_pl) = a.place.filter(|_| self.by_track(a.node)) {
                    let place_of = |t| {
                        self.stop_point(a.node, a.side, t)
                            .and_then(|sp| self.platform_place(a.node, sp.platform))
                    };
                    let p0_track = self.track_of(p[0]);
                    let mate = self.partner_entry(p[0]).and_then(|q| self.track_of(q));
                    let got_pl = self.first_stop_point(a.node, p[0])
                        .and_then(|sp| self.platform_place(a.node, sp.platform));
                    let ok = if got_pl == Some(want_pl) {
                        true
                    } else if p0_track.is_some() && mate == p0_track {
                        // Two-way leaving track always stands on its own track; never fall back to another track's arrival.
                        false
                    } else {
                        // One-way leaving track on an asymmetric bundle (e.g. [2, 2, 2, 1] or [2, 1, 1, 1]):
                        // accept an unpaired opposite-direction arrival matching `want_pl` only when no leaving
                        // track on `a.side` stands first at `want_pl`.
                        let any_first = if let Some((e, k)) = self.cut_at(a.node) {
                            self.piece_tracks(e).any(|t| {
                                let q = with_part(self.track_entry(t, path_dir(p[0])), if path_dir(p[0]) == 0 { k + 1 } else { k });
                                self.track_of(q) == Some(t)
                                    && self.leave_side(q) == Some(a.side)
                                    && self.first_stop_point(a.node, q).and_then(|sp| self.platform_place(a.node, sp.platform)) == Some(want_pl)
                            })
                        } else {
                            self.node_ports[a.node as usize].ends().iter().any(|&c| {
                                self.port_entries(c).any(|q| {
                                    self.leave_side(q) == Some(a.side)
                                        && self.first_stop_point(a.node, q).and_then(|sp| self.platform_place(a.node, sp.platform)) == Some(want_pl)
                                })
                            })
                        };
                        if any_first {
                            false
                        } else if self.from_cut(p[0]) {
                            let e = path_edge(p[0]);
                            let opp_dir = 1 - path_dir(p[0]);
                            let part = path_part(p[0]);
                            self.piece_tracks(e).any(|t| {
                                let q = with_part(self.track_entry(t, opp_dir), part);
                                self.track_of(q) == Some(t) && place_of(t) == Some(want_pl)
                            })
                        } else {
                            self.turns_into(p[0]).into_iter().any(|q| self.track_of(q).and_then(place_of) == Some(want_pl))
                        }
                    };
                    if !ok {
                        return Err(0);
                    }
                }
            }
            path.extend_from_slice(&p);
            hops.push((a.node, b.node, p));
        }
        Ok(hops)
    }

    /// T-5244: derive stored `ExactStop` entries for one run from its routed `stops` and `path` (only stations the run
    /// actually stops at, recording `(node, side, place)`).
    pub fn derive_run_exact_stops(&self, stops: &[u32], path: &[PathEntry], rules: StopRules) -> Vec<ExactStop> {
        if stops.is_empty() {
            return vec![];
        }
        if path.is_empty() {
            return stops
                .iter()
                .copied()
                .filter(|&s| self.node_ok(s))
                .map(|s| {
                    if let Some(&(_, side, place)) = rules.plats.iter().find(|x| x.0 == s && x.1 < 2) {
                        ExactStop { node: s, side, place: Some(place) }
                    } else if let Some(side) = self.one_stop_side(rules.ones, s) {
                        let place = self.by_track(s).then(|| self.side_places(s, side).first().copied()).flatten();
                        ExactStop { node: s, side, place }
                    } else {
                        ExactStop { node: s, side: EXACT_ONLY, place: None }
                    }
                })
                .collect();
        }
        let sn = self.stop_nodes_for(path, stops);
        let Some((at, _)) = self.match_run(&sn.nodes, stops, &self.stop_turns(&sn, path), rules, &sn.arr) else {
            return stops.iter().copied().filter(|&s| self.node_ok(s)).map(|s| ExactStop { node: s, side: EXACT_ONLY, place: None }).collect();
        };
        let mut out = Vec::with_capacity(stops.len());
        for (j, &s) in stops.iter().enumerate() {
            if !self.node_ok(s) {
                continue;
            }
            let k = if j + 1 == stops.len() && stops.len() >= 2 && sn.nodes.last() == Some(&s) {
                sn.nodes.len() - 1
            } else {
                at[j]
            };
            if k == 0 {
                let side = self.one_stop_side(rules.ones, s).or_else(|| self.run_end_side(path, false));
                if self.by_track(s) {
                    let Some(sp) = self.first_stop_point(s, path[0]) else { continue };
                    let place = self.platform_place(s, sp.platform);
                    out.push(ExactStop { node: s, side: side.unwrap_or(EXACT_ONLY), place });
                } else {
                    if self.first_stop_point(s, path[0]).is_none() && self.one_side(s).is_some() {
                        continue;
                    }
                    out.push(ExactStop { node: s, side: side.unwrap_or(EXACT_ONLY), place: None });
                }
            } else {
                let pin = sn.arr[k - 1];
                let side = self.arrive_side(pin);
                if self.one_stop_side(rules.ones, s).is_some_and(|w| side != Some(w)) {
                    continue;
                }
                if self.by_track(s) {
                    let Some(sd) = side else { continue };
                    let Some(place) = self.track_of(pin).and_then(|t| self.arrive_place(s, sd, t)) else { continue };
                    out.push(ExactStop { node: s, side: sd, place: Some(place) });
                } else {
                    if side.is_some_and(|sd| self.one_side(s).is_some_and(|w| w != sd)) {
                        continue;
                    }
                    out.push(ExactStop { node: s, side: side.unwrap_or(EXACT_ONLY), place: None });
                }
            }
        }
        out
    }

    /// Fill in a re-closed loop's cleared first stop (`side == EXACT_ONLY`) from its routed `path[0]`.
    pub fn fill_first_exact_stop(&self, run: &mut [ExactStop], path: &[PathEntry]) {
        let (Some(first), Some(&p0)) = (run.first_mut(), path.first()) else { return };
        if first.side != EXACT_ONLY {
            return;
        }
        let Some(side) = self.run_end_side(path, false) else { return };
        first.side = side;
        if self.by_track(first.node) {
            first.place = self.first_stop_point(first.node, p0).and_then(|sp| self.platform_place(first.node, sp.platform));
        }
    }

    /// T-5244: derive `[run0, run1]` `ExactStop` lists for live rail line `l` from its currently served runs
    /// (used once on `set_line_exact(true)` and on load when `LXS1` has no `LXS2`).
    pub fn derive_exact_stops(&self, l: u32) -> [Vec<ExactStop>; 2] {
        if !self.line_ok(l) || self.is_bus(l) || self.is_ferry(l) || self.is_share(l) {
            return [vec![], vec![]];
        }
        let (stops, path, rules, picks) = (self.line_stops(l), self.line_path(l), self.line_rules(l), self.line_picks(l));
        let fwd_stops = (!picks.is_empty()).then(|| self.way_stops(stops, path, rules, picks).map(|(fwd, _)| fwd)).flatten();
        let run0 = self.derive_run_exact_stops(fwd_stops.as_deref().unwrap_or(stops), path, rules.for_run(0));
        let run1 = if path.is_empty() || self.runs_once(l, stops, path) {
            vec![]
        } else if let Some((own, back)) = self.back_run(l) {
            self.derive_run_exact_stops(&own, &back, rules.for_run(1))
        } else {
            vec![]
        };
        [run0, run1]
    }

    /// T-5244: derive `[run0, run1]` `ExactStop` lists for candidate `LineData` `d` (before it is committed).
    pub fn derive_exact_stops_for_data(&self, id: u32, d: &LineData) -> [Vec<ExactStop>; 2] {
        if d.bus.is_some() || d.ferry.is_some() {
            return [vec![], vec![]];
        }
        let rules = d.rules(id);
        let fwd_stops = (!d.picks.is_empty()).then(|| self.way_stops(&d.stops, &d.path, rules, &d.picks).map(|(fwd, _)| fwd)).flatten();
        let run0 = self.derive_run_exact_stops(fwd_stops.as_deref().unwrap_or(&d.stops), &d.path, rules.for_run(0));
        let once = d.one_way || self.runs_once(id, &d.stops, &d.path);
        let run1 = if d.path.is_empty() || once {
            vec![]
        } else if let Some((own, back)) = self.back_run_with(&d.stops, &d.path, rules, &d.picks) {
            self.derive_run_exact_stops(&own, &back, rules.for_run(1))
        } else {
            vec![]
        };
        [run0, run1]
    }

    /// T-5244: populate `line_exact_stops` once on load for exact lines decoded from legacy `LXS1` without `LXS2`.
    pub fn keep_exact_stops(&mut self) {
        for l in 0..self.line_count() as u32 {
            let i = l as usize;
            if self.line_ok(l)
                && self.line_exact[i]
                && !self.is_share(l)
                && !self.is_bus(l)
                && !self.is_ferry(l)
                && self.line_exact_stops[i][0].is_empty()
                && self.line_exact_stops[i][1].is_empty()
                && !self.line_stops(l).is_empty()
            {
                self.line_exact_stops[i] = self.derive_exact_stops(l);
            }
        }
    }

    /// A loop's closing hop that carries on round at its first stop `to` (T-798), arriving on `side`: at a station with two
    /// or more platforms serving that way, on the one `path` leaves from (T-4772, `close_place`), so a loop never arrives
    /// on one track and leaves on another (`closes_on_track`).
    pub fn closing_hop(&self, from: u32, to: u32, path: &[PathEntry], arrived: Arrived, side: u8, tram: bool, mut ends: HopEnds) -> Option<(Vec<PathEntry>, u8)> {
        let first = *path.first()?;
        if let Some(p) = self.close_place(to, side, first) {
            ends.to[side as usize] = Some(p);
        }
        self.find_hop(from, to, arrived, Some(side), tram, ends).filter(|(h, _)| h.last().map_or(true, |&l| self.closes_on_track(first, l)))
    }

    /// Whether any track joins two nodes, whatever way a train would have to turn on it (T-2895).
    pub fn joined(&self, a: u32, b: u32) -> bool {
        self.joined_by(a, b, true)
    }

    /// `joined`, over rail track only unless `tram` (T-3889).
    /// An anchor (T-4036) is joined to what its piece's ends are.
    pub fn joined_by(&self, a: u32, b: u32, tram: bool) -> bool {
        let ends = |n: u32| match self.anchor_of(n).filter(|x| !self.edge_barred(x.0, tram)) {
            Some((e, _)) => vec![self.edge_a[e as usize], self.edge_b[e as usize]],
            None => vec![n],
        };
        let (from, to) = (ends(a), ends(b));
        if self.anchor_of(a).is_some() && self.anchor_of(a).map(|x| x.0) == self.anchor_of(b).map(|x| x.0) {
            return true;
        }
        let mut seen = vec![false; self.node_count()];
        let mut queue = from.clone();
        for &n in &from {
            seen[n as usize] = true;
        }
        while let Some(n) = queue.pop() {
            if to.contains(&n) {
                return true;
            }
            for &c in self.node_ports[n as usize].ends() {
                if self.edge_barred(c >> 1, tram) {
                    continue;
                }
                let m = self.end_node(c >> 1, 1 - (c & 1));
                if !seen[m as usize] {
                    seen[m as usize] = true;
                    queue.push(m);
                }
            }
        }
        false
    }

    /// The side a path ending at its first node must arrive on to carry straight on into its first
    /// entry (T-798: a circle line); at an anchor, running the way the path leaves (`leave_side`).
    pub fn carry_on_side(&self, path: &[PathEntry]) -> Option<u8> {
        self.leave_side(*path.first()?).map(|s| 1 - s)
    }

    /// Whether a loop's closing hop that carries on round (`carry`) is taken over the plain one,
    /// which may turn back at the first stop (`plain`), both leaving the end of `before`: when `carry`
    /// is at least as fast as `plain` (fastest route; no loop-length slack, T-5233), or when `plain`
    /// turns back on the way more often (back over the line's own track, making no loop at all, T-4223).
    pub fn carry_worth(&self, before: &[PathEntry], carry: &[PathEntry], plain: &[PathEntry]) -> bool {
        let turns = |hop: &[PathEntry]| {
            let mut p: Vec<PathEntry> = before.last().copied().into_iter().collect();
            p.extend_from_slice(hop);
            self.path_reversals(&p).len()
        };
        let t = |p: &[PathEntry]| p.iter().map(|&x| self.entry_time(x)).sum::<f64>();
        turns(plain) > turns(carry) || t(carry) <= t(plain)
    }

    /// T-3021: the quickest way on from a path's last node, round a loop of track and back onto the
    /// path itself, never turning back, within `budget` s of track time: its entries and the index k
    /// into the path's node list where it rejoins. `back`: headed back toward the path's start (the
    /// train leaves node k over `path[k - 1]` the other way, k >= 1, the latest k where several
    /// fit); else carrying on along `path[k]` (a balloon's first pass, k <= `limit`, the earliest).
    /// Over tram track only for a tram line (`tram`, T-3889), and over a track open only to some lines only for line `line`.
    pub fn loop_back(&self, path: &[PathEntry], back: bool, limit: usize, budget: f64, tram: bool, line: Option<u32>) -> Option<(Vec<PathEntry>, usize)> {
        let barred = |p: PathEntry| self.edge_barred(path_edge(p), tram) || !self.open_to(p, line);
        let &last = path.last()?;
        let mut nodes = vec![self.path_nodes(path[0]).0];
        nodes.extend(path.iter().map(|&p| self.path_nodes(p).1));
        self.arrive_side(last)?;
        // per node of the path, the rejoins there: (k, the entry the train carries on into)
        let mut want: std::collections::HashMap<u32, Vec<(usize, PathEntry)>> = Default::default();
        for k in 0..nodes.len().min(limit + 1) {
            let entry = if back {
                if k == 0 { continue; }
                self.reverse_entry(path[k - 1])
            } else if k < path.len() {
                path[k]
            } else {
                continue;
            };
            want.entry(nodes[k]).or_default().push((k, entry));
        }
        let mut s = Search::new(self);
        for (st, _) in self.moves_from(last) {
            if !barred(st) {
                s.start(st, 0.0);
            }
        }
        while let Some((d, st, t)) = s.pop() {
            if d > budget {
                return None;
            }
            let (node, _) = self.arrive_at(st);
            if let Some(ks) = want.get(&node) {
                let goes = |x: &&(usize, PathEntry)| self.table_from(st, t, false).chain(self.cut_from(st, t, false)).any(|m| m.0 == x.1);
                let hit = if back { ks.iter().rev().find(goes) } else { ks.iter().find(goes) };
                if let Some(&(k, _)) = hit {
                    return Some((s.path_to(st), k));
                }
            }
            for (nst, _, nt) in self.table_from(st, t, false).chain(self.cut_from(st, t, false)) {
                if !barred(nst) {
                    s.reach(nst, nt, d + self.entry_d_time(nst, nt), Some(st));
                }
            }
        }
        None
    }

    /// `project` onto edge `e` as its vertices fit it now, for an edit batch whose earlier ops changed the piece and have
    /// not been derived (a join under a platform, then a split).
    pub fn project_fitted(&self, e: u32, x: f64, y: f64) -> (f64, f64) {
        let x = frame::near_x(x, self.node_x[self.edge_a[e as usize] as usize]);
        let f = geom::with_ramps(self.edge_ramps(e), || self.fit(&self.edge_vertices(e)));
        geom::project(&f.pieces, x, y)
    }

    /// Chainage spans of edge `e` that lie on a ramp (the height changes along them), as the edge is fitted now.
    pub fn ramp_spans(&self, e: u32) -> Vec<(f64, f64)> {
        let f = geom::with_ramps(self.edge_ramps(e), || self.fit(&self.edge_vertices(e)));
        f.vert.windows(2).filter(|w| w[0][1] != w[1][1]).map(|w| (w[0][0], w[1][0])).collect()
    }

    /// Where to split an edge at chainage `s` without changing its geometry (notes/T-008.md 4.1):
    /// the new node, the first part (keeps the edge's id) and the second part. A split inside an
    /// arc gets a new PI on each side with the arc's radius; the neighbouring PIs whose legs
    /// change keep their current radius as a set one.
    pub fn split_plan(&self, e: u32, s: f64) -> Result<(NodeData, EdgeData, EdgeData), Issue> {
        if !self.edge_ok(e) {
            return Err(Issue::NoSuchEdge { edge: e });
        }
        geom::with_ramps(self.edge_ramps(e), || self.split_plan_in(e, s))
    }

    pub(super) fn split_plan_in(&self, e: u32, s: f64) -> Result<(NodeData, EdgeData, EdgeData), Issue> {
        let v = self.edge_vertices(e);
        let f = self.fit(&v);
        let mut s = s;
        if s < SPLIT_ROOM || s > f.len - SPLIT_ROOM {
            return Err(Issue::SplitPoint { edge: e });
        }
        // Snap to a piece boundary within 2 m, so new PIs are never a hair from the node.
        for p in &f.pieces {
            for b in [p.s0, p.s0 + p.len] {
                if (s - b).abs() < 2.0 {
                    s = b;
                }
            }
        }
        if geom::on_ramp(&f.vert, s - 1.0, s + 1.0) {
            return Err(Issue::SplitPoint { edge: e });
        }
        let z = geom::height_at(&f.vert, s);
        let level = cost::level_of(z);
        let j = geom::piece_at(&f.pieces, s);
        let piece = f.pieces[j];
        let (x, y, th) = piece.at(s - piece.s0);
        let node = NodeData { x: quant(x), y: quant(y), level, flying: false };
        let freeze = |vv: &mut Vec<Pi>, k: usize, src: usize| {
            if k > 0 && k < vv.len() - 1 && vv[k].radius == 0.0 && f.radius[src] > 0.0 {
                vv[k].radius = quant(f.radius[src]);
            }
        };
        let marker = Pi::new(node.x, node.y, 0.0, level);
        let (mut p1, mut p2): (Vec<Pi>, Vec<Pi>);
        let inside_arc = piece.k != 0.0 && s > piece.s0 + 1e-9 && s < piece.s0 + piece.len - 1e-9;
        if inside_arc {
            let m = f.piece_at_vertex[j] as usize;
            // `r` is the ground radius the new PIs are given; the tangents are plane geometry.
            let scaled = self.frame.scaled();
            let r = quant(piece.ground_radius());
            let rt = if scaled { piece.radius() } else { r };
            let (d1, d2) = if scaled {
                let d1 = piece.plane_d(s - piece.s0);
                (d1, piece.plen - d1)
            } else {
                (s - piece.s0, piece.s0 + piece.len - s)
            };
            let t1 = rt * (d1 * piece.k.abs() / 2.0).tan();
            let t2 = rt * (d2 * piece.k.abs() / 2.0).tan();
            let mut pi1 = Pi::new(quant(x - t1 * th.cos()), quant(y - t1 * th.sin()), r, v[m].level);
            let mut pi2 = Pi::new(quant(x + t2 * th.cos()), quant(y + t2 * th.sin()), r, v[m].level);
            // On the millimetre grid a new PI a few metres from the node turns by a slightly
            // different angle than the arc did, and at the arc's radius its curve would overrun
            // the leg to the node ("does not fit", T-258). Each takes the radius that ends its
            // curve at the node; that is the arc's to well under 1% unless the PI is within a few
            // metres of the node, and then the split goes to the arc's end instead.
            // the radius at `p` (between `a` and `b`) whose tangent is `leg` long
            let fits = |a: (f64, f64), p: &Pi, b: (f64, f64), leg: f64| -> f64 {
                let half = geom::wrap((b.1 - p.y).atan2(b.0 - p.x) - (p.y - a.1).atan2(p.x - a.0)).abs() / 2.0;
                if half < 1e-12 { f64::INFINITY } else { leg / half.tan() }
            };
            let to_node = |p: &Pi| (node.x - p.x).hypot(node.y - p.y);
            // In ground metres (plane radius over k at the PI; k is 1 unscaled).
            let r1 = fits((v[m - 1].x, v[m - 1].y), &pi1, (node.x, node.y), to_node(&pi1)) / self.k_at(pi1.y);
            let r2 = fits((node.x, node.y), &pi2, (v[m + 1].x, v[m + 1].y), to_node(&pi2)) / self.k_at(pi2.y);
            if r1.min(r2) < 0.99 * r {
                let end = if s - piece.s0 < piece.s0 + piece.len - s { piece.s0 } else { piece.s0 + piece.len };
                return self.split_plan(e, end);
            }
            pi1.radius = r.min((r1 * 0.99999 / QUANT).floor() * QUANT);
            pi2.radius = r.min((r2 * 0.99999 / QUANT).floor() * QUANT);
            p1 = v[..m].to_vec();
            p1.push(pi1);
            p1.push(marker);
            p2 = vec![marker, pi2];
            p2.extend_from_slice(&v[m + 1..]);
            freeze(&mut p1, m - 1, m - 1);
            freeze(&mut p2, 2, m + 1);
        } else {
            // On the straight of leg i (a boundary snap lands on a straight's leg too).
            let i = if piece.k == 0.0 {
                f.piece_at_vertex[j] as usize
            } else if (s - piece.s0).abs() < 1e-9 {
                f.piece_at_vertex[j] as usize - 1
            } else {
                f.piece_at_vertex[j] as usize
            };
            // A PI at the split point (a joint kept for its level, T-622) is the node now.
            let at_node = |p: &Pi| (p.x - node.x).hypot(p.y - node.y) < 0.01;
            let drop_prev = i > 0 && at_node(&v[i]);
            let drop_next = i + 1 < v.len() - 1 && at_node(&v[i + 1]);
            p1 = v[..i + !drop_prev as usize].to_vec();
            p1.push(marker);
            p2 = vec![marker];
            p2.extend_from_slice(&v[i + 1 + drop_next as usize..]);
            if !drop_prev {
                freeze(&mut p1, i, i);
            }
            if !drop_next {
                freeze(&mut p2, 1, i + 1);
            }
            // T-622: a ramp is centred between the two vertices of the leg, so cutting the leg
            // would move it. Where the ramp lies on one straight, a vertex at each end of it (on
            // the track, no turn) holds it where it was, on whichever side of the cut it is.
            if !drop_prev && !drop_next && v[i].level != v[i + 1].level {
                let (l0, l1) = (v[i].level, v[i + 1].level);
                // the ramp as laid (T-3027: its length is the edge's), one vertex pair per level change
                let m = (0..i).filter(|&k| v[k].level != v[k + 1].level).count();
                let (r0, r1) = match (f.vert.get(1 + 2 * m), f.vert.get(2 + 2 * m)) {
                    (Some(a), Some(b)) => (a[0] - 0.01, b[0] + 0.01),
                    _ => {
                        let half = geom::ramps().per_level * l1.diff(l0) / 2.0 + 0.01;
                        let c = (f.vert_s[i] + f.vert_s[i + 1]) / 2.0;
                        (c - half, c + half)
                    }
                };
                let (j0, j1) = (geom::piece_at(&f.pieces, r0), geom::piece_at(&f.pieces, r1));
                if r0 > 0.5 && r1 < f.len - 0.5 && j0 == j1 && f.pieces[j0].k == 0.0 {
                    let at = |r: f64, level: Lv| {
                        let (x, y, _) = geom::pos_at(&f.pieces, r);
                        Pi::new(quant(x), quant(y), 0.0, level)
                    };
                    let ramp = [at(r0, l0), at(r1, l1)];
                    if r1 < s {
                        p1.splice(p1.len() - 1..p1.len() - 1, ramp);
                    } else if r0 > s {
                        p2.splice(1..1, ramp);
                    }
                }
            }
        }
        // T-622: two curves back to back (a joined pair of tangent arcs) have no straight between
        // them to spare, and the new node and PIs sit on the millimetre grid, which turns the
        // legs by a hair (a 1,796 m curve's tangent grew 24.413 to 24.426 m). A curve with a set
        // radius that no longer fits gives up 0.05% of it until it does.
        for part in [&mut p1, &mut p2] {
            for _ in 0..10 {
                let bad = self.fit(part).clamped;
                if bad.is_empty() {
                    break;
                }
                for j in bad {
                    part[j].radius = (part[j].radius * 0.9995 / QUANT).floor() * QUANT;
                }
            }
        }
        // T-4112: a ramp is centred between its two vertices, and a cut moves any vertex it changes: cut inside an arc,
        // each part's PI sits at the middle of its own part of the arc, so a ramp that PI held slides along (225 m, onto
        // water, for a station 5 km away). A ramp the cut moved is held where it was, as a bridge holds its ramps.
        let scaled = self.frame.scaled();
        for (part, s0, s1) in [(&mut p1, 0.0, s), (&mut p2, s, f.len)] {
            let want = geom::profile_between(&f.vert, s0, s1);
            if !geom::same_profile(&self.fit(part).vert, &want, 1.0) {
                let held = crate::track::bridge::with_min_radius(self.edge_kind[e as usize].spec().min_radius, || crate::track::bridge::hold_ramps(part, scaled, &want));
                if let Some(v) = held {
                    *part = v;
                }
            }
        }
        let i = e as usize;
        let (built, off, kind, sep) = (self.edge_built[i], self.edge_off[i], self.edge_kind[i], self.edge_sep[i]);
        // A T-079 edge's clicked points go with the half they lie on; one at the split is the
        // node now.
        let (mut t1, mut t2) = (vec![], vec![]);
        for p in &self.edge_thru[i] {
            let sp = self.project(e, p.x, p.y).0;
            if sp < s - 5.0 {
                t1.push(*p);
            } else if sp > s + 5.0 {
                t2.push(*p);
            }
        }
        let (tracks, limit, ramp) = (&self.edge_recs[i], self.edge_limit[i], self.edge_ramp[i]);
        let a = EdgeData { a: self.edge_a[i], b: u32::MAX, tracks: tracks.cleared_at(1), pis: p1[1..p1.len() - 1].to_vec(), built, off, thru: t1, kind, sep, day: self.edge_day[i], limit, ramp, bundle: self.edge_bundle[i] };
        let b = EdgeData { a: u32::MAX, b: self.edge_b[i], tracks: tracks.cleared_at(0), pis: p2[1..p2.len() - 1].to_vec(), built, off, thru: t2, kind, sep, day: self.edge_day[i], limit, ramp, bundle: self.edge_bundle[i] };
        Ok((node, a, b))
    }
}
