//! Line paths, stretches, routes and path search.

use super::*;
use super::super::compile::TrackId;

/// A route search over track ends (T-4033): its states are path entries, held by track and direction. Ties pop in
/// app entry order (`app_entry`, then the entry), as when an entry named only a piece, so routes of equal time come
/// out as they did.
struct Search<'a> {
    net: &'a Network,
    buf: Buf,
    goal: Option<Goal>,
}

/// T-4036: a search's end at an anchor (a stop inside a piece): ranked in the heap by the time a train reaches it,
/// not the time at its piece's end.
struct Goal {
    piece: u32,
    mid: f64,
    want: Option<u8>,
    best: f64,
    entry: PathEntry,
}

/// The heap index of a search's `Goal`.
const GOAL: u32 = u32::MAX;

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
/// node (`find_path`'s side test, which seeds every leaving track on the other side), or on a path entry (a line's
/// hop after the first: its track end's moves and turns).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Arrived {
    None,
    Side(u8),
    On(PathEntry),
}

impl Arrived {
    /// The arrival after a hop whose path is `p`.
    pub fn after(p: &[PathEntry]) -> Arrived {
        p.last().map_or(Arrived::None, |&q| Arrived::On(q))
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
        let n = 2 * net.track_id_count();
        let mut buf = POOL.with(|p| p.borrow_mut().pop()).unwrap_or_default();
        if buf.dist.len() < n {
            buf.dist.resize(n, f64::INFINITY);
            buf.prev.resize(n, 0);
        }
        Search { net, buf, goal: None }
    }

    /// The search's goal reached along entry `p`, entered at `enter` s at its piece's start (`from`: at that chainage
    /// instead, a start inside the piece), where the goal lies ahead on `p`'s piece.
    fn toward(&mut self, p: PathEntry, enter: f64, from: Option<f64>) {
        let Some(g) = self.goal.as_mut() else { return };
        if path_edge(p) != g.piece || g.want.is_some_and(|w| w != path_dir(p) as u8) {
            return;
        }
        let net = self.net;
        let len = net.edge_len[g.piece as usize];
        let (lo, hi) = match (path_dir(p), from) {
            (0, f) => (f.unwrap_or(0.0), g.mid),
            (_, f) => (g.mid, f.unwrap_or(len)),
        };
        if hi < lo + 1e-9 {
            return;
        }
        let d = enter + net.piece_time(g.piece, lo, hi);
        if d < g.best {
            g.best = d;
            g.entry = p;
            self.buf.heap.push(Step(d, p.app_order(), GOAL));
        }
    }

    fn at(&self, p: PathEntry) -> Option<usize> {
        self.net.track_of(p).map(|t| t.0 as usize * 2 + path_dir(p) as usize)
    }

    /// Entry `p` on track `t` reached at `d` s from entry `from` (None at the start), where that is sooner than
    /// before.
    fn reach(&mut self, p: PathEntry, t: TrackId, d: f64, from: Option<PathEntry>) -> bool {
        let i = t.0 as usize * 2 + path_dir(p) as usize;
        let b = &mut self.buf;
        if d < b.dist[i] {
            if b.dist[i] == f64::INFINITY {
                b.touched.push(i as u32);
            }
            b.dist[i] = d;
            b.prev[i] = from.map_or(0, |q| q.raw());
            b.heap.push(Step(d, p.app_order(), i as u32));
            return true;
        }
        false
    }

    /// `reach` for an entry whose track is not known yet (a search's start).
    fn start(&mut self, p: PathEntry, d: f64) {
        if let Some(t) = self.net.track_of(p) {
            self.reach(p, t, d, None);
        }
    }

    /// The next entry to settle: its time, the entry and its track (`TrackId(GOAL)`: the goal, reached on the entry).
    fn pop(&mut self) -> Option<(f64, PathEntry, TrackId)> {
        while let Some(Step(d, o, i)) = self.buf.heap.pop() {
            if i == GOAL {
                if self.goal.as_ref().is_some_and(|g| d <= g.best) {
                    return Some((d, PathEntry::from_app_order(o), TrackId(GOAL)));
                }
                continue;
            }
            if d <= self.buf.dist[i as usize] {
                return Some((d, PathEntry::from_app_order(o), TrackId(i / 2)));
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

impl Network {
    /// The constructed station or edge set is complete for a line: it can carry trains.
    pub fn line_constructed(&self, l: u32) -> bool {
        if let Some(r) = self.line_bus.get(l as usize).and_then(|b| b.as_ref()) {
            return r.built;
        }
        if let Some(r) = self.line_ferry.get(l as usize).and_then(|f| f.as_ref()) {
            return r.built && self.line_stops(l).iter().all(|&s| self.node_ok(s) && self.station_built(s));
        }
        self.line_path(l).iter().all(|&p| self.entry_built(p)) && self.back_built(l) && self.line_stops(l).iter().all(|&s| self.node_ok(s) && self.station_built(s))
    }

    /// Whether a rail line's return run is on constructed track (`entry_built`): its path's partners where every entry
    /// has one (T-4085: a partner may be a track still in the blueprint), else its routed return (T-3422).
    fn back_built(&self, l: u32) -> bool {
        let path = self.line_path(l);
        if self.line_runs_once(l) {
            return true;
        }
        let partners: Option<Vec<PathEntry>> = path.iter().map(|&p| self.partner_entry(p)).collect();
        match partners {
            Some(q) => q.iter().all(|&p| self.entry_built(p)),
            None => self.back_path(l).map_or(true, |b| b.iter().all(|&p| self.entry_built(p))),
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
        let built_stop = |s: u32| self.node_ok(s) && self.station_built(s);
        let built_entry = |p: PathEntry| self.entry_built(p);
        if stops.iter().filter(|&&s| built_stop(s)).count() < 2 {
            return None;
        }
        let ones = self.line_ones(l);
        // T-4036: on the stop nodes (a stop may be an anchor), places as path indices
        let sn = self.stop_nodes_for(path, stops);
        let (at, _) = self.match_run(&sn.nodes, stops, &self.stop_turns(&sn, path), ones, &sn.arr)?;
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
                len += path[end..next].iter().map(|&p| self.edge_len[path_edge(p) as usize]).sum::<f64>();
                end = next;
                let (ss, sp) = (&stops[a..=b], &path[pos[a]..end]);
                let once = self.runs_once(l, ss, sp);
                if !once && !self.back_run_with(ss, sp, ones, self.line_picks(l)).is_some_and(|(_, back)| back.iter().all(|&p| built_entry(p))) {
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
        if self.line_runs_once(l) || path.iter().all(|&p| self.partner_entry(p).is_some()) {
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
        geom::project(self.edge_pieces(e), x, y)
    }

    // ---------------------------------------------------------------- routing

    /// Whether a path entry (edge, direction) may run: a track of the piece runs its way (not
    /// against one-way single track, T-3094).
    pub fn dir_ok(&self, p: PathEntry) -> bool {
        self.track_of(p).is_some()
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
        self.loop_kind(stops, path) != LoopKind::None && (self.line_one_way.get(l as usize).copied().unwrap_or(false) || !self.back_laps(stops, path, self.line_ones(l), self.line_picks(l)))
    }

    /// T-3835: a loop's return run goes round once as run 0 does: its path run backward runs, or the
    /// way back `back_run_of` finds turns back no more often than run 0's path and passes the first
    /// stop no more often (no second lap).
    pub fn back_laps(&self, stops: &[u32], path: &[PathEntry], ones: &[(u32, u8)], picks: &[(u32, u32)]) -> bool {
        if path.iter().all(|&p| self.partner_entry(p).is_some()) {
            return true;
        }
        let Some((_, back)) = self.back_run_with(stops, path, ones, picks) else { return false };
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
    pub fn back_path_of(&self, stops: &[u32], path: &[PathEntry], ones: &[(u32, u8)]) -> Option<Vec<PathEntry>> {
        self.back_run_of(stops, path, ones).map(|r| r.1)
    }

    /// Line `l`'s return path (`back_run`: the one it keeps, else worked out).
    pub fn back_path(&self, l: u32) -> Option<Vec<PathEntry>> {
        self.back_run(l).map(|r| r.1)
    }

    /// T-3954: the rail lines an edit of the pieces `edges` (sorted) may change the return run of, beyond the lines
    /// whose own path runs over them: those keeping a routed return over one of them (`line_back`); those whose
    /// return has no partner somewhere and keeps none (no way back was found, or a loop run one way by its track:
    /// track built anywhere may give them one, T-3835), looked for again after every edit; and those stopping beside
    /// a one-way platform (`way_beside`).
    pub fn back_watch(&self, edges: &[u32]) -> Vec<u32> {
        let over = |l: u32| self.line_back[l as usize].as_ref().is_some_and(|b| b.path.iter().any(|&p| edges.binary_search(&path_edge(p)).is_ok()));
        let any_one_way = (0..self.edge_count() as u32).any(|e| self.one_way_single(e)) || (0..self.node_count() as u32).any(|n| self.station_one(n) != 0);
        (0..self.line_count() as u32)
            .filter(|&l| {
                self.line_ok(l)
                    && self.line_bus.get(l as usize).map_or(true, |b| b.is_none())
                    && self.line_ferry.get(l as usize).map_or(true, |f| f.is_none())
                    && (over(l)
                        || (any_one_way
                            && ((self.line_back[l as usize].is_none() && self.line_path(l).iter().any(|&p| self.partner_entry(p).is_none())) || self.way_beside(l))
                            // (a loop set to run one way needs no return)
                            && !(self.set_once(l, self.line_stops(l), self.line_path(l)) && self.stretch_set_once(l))))
            })
            .collect()
    }

    /// T-3348: line `l` stops at a station whose platform serves one way, so a run may stop at a station beside it
    /// (`way_stops`, its stored pick, which an edit near may take away, `TrackWorld::pick_ops`), and an edit anywhere
    /// near may add or take one: such a line's runs are rebuilt after every edit.
    pub fn way_beside(&self, l: u32) -> bool {
        self.line_stops(l).iter().any(|&s| self.node_ok(s) && self.way_limited(s))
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
        self.find_hop(from, to, arrived.map_or(Arrived::None, Arrived::Side), want, tram)
    }

    /// `find_path_side` for a hop of a line: the train at `from` arrived as `arrived` says (on the previous hop's last
    /// entry, T-4036), so it leaves by its track end's moves and turns there by the node's turn moves.
    ///
    /// T-4036: a stop may be an anchor (a station inside a piece, where the compile cuts its tracks): from one a train
    /// sets off along its piece either way on any track running so, or after arriving on a track carries straight
    /// on along it (a cut has no moves; it never turns back there between a line's ends); a hop to one ends on the
    /// piece's entry, ranked by the time to the anchor. The side a train arrives on at an anchor is its direction along
    /// the piece (0 a to b).
    pub fn find_hop(&self, from: u32, to: u32, arrived: Arrived, want: Option<u8>, tram: bool) -> Option<(Vec<PathEntry>, u8)> {
        let barred = |e: u32| self.edge_barred(e, tram);
        let mut s = Search::new(self);
        if let Some((piece, mid)) = self.anchor_of(to).filter(|a| !barred(a.0)) {
            s.goal = Some(Goal { piece, mid, want, best: f64::INFINITY, entry: entry(piece, 0, 0) });
        }
        let on = match arrived {
            Arrived::On(p) => self.track_of(p).filter(|_| self.arrive_at(p).0 == from).map(|t| (p, t)),
            _ => None,
        };
        if let Some((e, mid)) = self.anchor_of(from) {
            if barred(e) {
                return None;
            }
            let len = self.edge_len[e as usize];
            let along = match arrived {
                Arrived::On(p) if path_edge(p) == e => Some(p),
                _ => None,
            };
            for t in self.piece_tracks(e) {
                for dir in 0..2 {
                    let p = self.track_entry(t, dir);
                    if self.track_of(p) != Some(t) || along.is_some_and(|q| q != p) {
                        continue;
                    }
                    let d = if dir == 0 { self.piece_time(e, mid, len) } else { self.piece_time(e, 0.0, mid) };
                    if s.reach(p, t, d, None) {
                        s.toward(p, 0.0, Some(mid));
                    }
                }
            }
        } else if let Some((p, t)) = on {
            for (nst, k, nt) in self.table_from(p, t, false).map(|m| (m, 0.0)).chain(self.table_from(p, t, true).map(|m| (m, REVERSAL_SEARCH_S))).map(|((q, _, nt), c)| (q, c, nt)) {
                let e = path_edge(nst);
                if !barred(e) && s.reach(nst, nt, self.edge_time[e as usize] + k, None) {
                    s.toward(nst, k, None);
                }
            }
        } else {
            let arrived = match arrived {
                Arrived::None => None,
                Arrived::Side(x) => Some(x),
                Arrived::On(p) => self.arrive_side(p),
            };
            let p = &self.node_ports[from as usize];
            // at a stop the turn moves run from every arriving end on a side to every leaving end there, so turning
            // back on the side a train arrived on is the side test (`arrived` is a side, not a track)
            for (k, &c) in p.ends().iter().enumerate() {
                let turn = if arrived == Some(p.side[k]) { REVERSAL_SEARCH_S } else { 0.0 };
                let e = c >> 1;
                if barred(e) {
                    continue;
                }
                for st in self.port_entries(c) {
                    if let Some(t) = self.track_of(st) {
                        if s.reach(st, t, self.edge_time[e as usize] + turn, None) {
                            s.toward(st, turn, None);
                        }
                    }
                }
            }
        }
        while let Some((d, st, t)) = s.pop() {
            if t.0 == GOAL {
                return Some((s.path_to(st), path_dir(st) as u8));
            }
            let (node, arr) = self.arrive_at(st);
            let arr_side = arr.map_or(0, |i| self.node_ports[node as usize].side[i]);
            if node == to && want.map_or(true, |w| w == arr_side) {
                return Some((s.path_to(st), arr_side));
            }
            // a train may turn back at a track end (T-797 B3, T-3595), the way it came: onto its partner, by the
            // node's turn move
            let back = if self.turn_end(node) { arr } else { None };
            let turns = back.into_iter().flat_map(|i| self.table_from(st, t, true).filter(move |x| x.1 == i));
            for (nst, k, nt) in self.table_from(st, t, false).chain(turns) {
                let e = path_edge(nst);
                if !barred(e) {
                    let enter = d + if back == Some(k) { REVERSAL_SEARCH_S } else { 0.0 };
                    if s.reach(nst, nt, enter + self.edge_time[e as usize], Some(st)) {
                        s.toward(nst, enter, None);
                    }
                }
            }
        }
        None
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
    pub fn route(&self, stops: &[u32], ones: &[(u32, u8)]) -> Option<Vec<PathEntry>> {
        if stops.iter().any(|&s| !self.node_ok(s) || self.platform_len(s) == 0) { return None; }
        self.route_hops(stops, ones).ok()
    }

    /// `route` over stops that are all stations, or the first hop with no path (T-2895: hop k runs
    /// from stop k to stop k + 1). Past a one-way station on the way back's track (T-3565,
    /// `route_legs`), and a one-way stop the player set (`ones`, T-3711) the other way.
    pub fn route_hops(&self, stops: &[u32], ones: &[(u32, u8)]) -> Result<Vec<PathEntry>, usize> {
        self.route_hops_t(stops, ones, self.stops_tram(stops))
    }

    /// `route_hops` for a tram line's stops or a train line's (`tram`, T-3889: the whole line's, which
    /// `stops` may be only part of).
    pub fn route_hops_t(&self, stops: &[u32], ones: &[(u32, u8)], tram: bool) -> Result<Vec<PathEntry>, usize> {
        if let Some(p) = self.route_legs_t(stops, ones, tram) {
            return Ok(p);
        }
        self.route_hops_plain_t(stops, tram)
    }

    /// `route_hops` through every stop.
    pub fn route_hops_plain(&self, stops: &[u32]) -> Result<Vec<PathEntry>, usize> {
        self.route_hops_plain_t(stops, self.stops_tram(stops))
    }

    pub fn route_hops_plain_t(&self, stops: &[u32], tram: bool) -> Result<Vec<PathEntry>, usize> {
        let mut path: Vec<PathEntry> = vec![];
        let closes = stops.len() >= 3 && stops[0] == stops[stops.len() - 1];
        for (k, w) in stops.windows(2).enumerate() {
            let arrived = Arrived::after(&path);
            let want = if closes && k + 2 == stops.len() { self.carry_on_side(&path, stops[0]) } else { None };
            let carry = want.and_then(|_| self.find_hop(w[0], w[1], arrived, want, tram));
            let plain = self.find_hop(w[0], w[1], arrived, None, tram);
            let (p, _) = match (carry, plain) {
                (Some(c), Some(p)) => if self.carry_worth(&c.0, &p.0) { c } else { p },
                (c, p) => c.or(p).ok_or(k)?,
            };
            self.join_hop(&mut path, &p, w[0]);
        }
        Ok(path)
    }

    /// A hop's path from stop `at` put on the end of the path so far: a hop from an anchor (a stop inside a piece,
    /// T-4036) starts on the piece entry the one before it ended on, which the path holds once.
    pub fn join_hop(&self, path: &mut Vec<PathEntry>, hop: &[PathEntry], at: u32) {
        let skip = (path.last().is_some() && path.last() == hop.first() && self.anchor_of(at).is_some()) as usize;
        path.extend_from_slice(&hop[skip.min(hop.len())..]);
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
    /// entry (T-798: a circle line).
    /// At an anchor (`first`, T-4036) it arrives running the way the path leaves.
    pub fn carry_on_side(&self, path: &[PathEntry], first: u32) -> Option<u8> {
        let &p0 = path.first()?;
        if self.anchor_of(first).is_some_and(|a| a.0 == path_edge(p0)) {
            return Some(path_dir(p0) as u8);
        }
        self.port_side(path_edge(p0), path_dir(p0)).map(|s| 1 - s)
    }

    /// Whether a loop's closing hop that carries on round (`carry`) is taken over the plain one,
    /// which may turn back at the first stop (`plain`): when it is at most `CARRY_SLACK_S` slower,
    /// so a closing never runs a long way round the network to avoid a turn (T-3021).
    pub fn carry_worth(&self, carry: &[PathEntry], plain: &[PathEntry]) -> bool {
        let t = |p: &[PathEntry]| p.iter().map(|&x| self.edge_time[path_edge(x) as usize]).sum::<f64>();
        t(carry) <= t(plain) + CARRY_SLACK_S
    }

    /// T-3021: the quickest way on from a path's last node, round a loop of track and back onto the
    /// path itself, never turning back, within `budget` s of track time: its entries and the index k
    /// into the path's node list where it rejoins. `back`: headed back toward the path's start (the
    /// train leaves node k over `path[k - 1]` the other way, k >= 1, the latest k where several
    /// fit); else carrying on along `path[k]` (a balloon's first pass, k <= `limit`, the earliest).
    /// Over tram track only for a tram line (`tram`, T-3889).
    pub fn loop_back(&self, path: &[PathEntry], back: bool, limit: usize, budget: f64, tram: bool) -> Option<(Vec<PathEntry>, usize)> {
        let barred = |p: PathEntry| self.edge_barred(path_edge(p), tram);
        let &last = path.last()?;
        let mut nodes = vec![self.path_nodes(path[0]).0];
        nodes.extend(path.iter().map(|&p| self.path_nodes(p).1));
        self.port_side(path_edge(last), 1 - path_dir(last))?;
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
                s.start(st, self.edge_time[path_edge(st) as usize]);
            }
        }
        while let Some((d, st, t)) = s.pop() {
            if d > budget {
                return None;
            }
            let (node, _) = self.arrive_at(st);
            if let Some(ks) = want.get(&node) {
                let goes = |x: &&(usize, PathEntry)| self.table_from(st, t, false).any(|m| m.0 == x.1);
                let hit = if back { ks.iter().rev().find(goes) } else { ks.iter().find(goes) };
                if let Some(&(k, _)) = hit {
                    return Some((s.path_to(st), k));
                }
            }
            for (nst, _, nt) in self.table_from(st, t, false) {
                if !barred(nst) {
                    s.reach(nst, nt, d + self.edge_time[path_edge(nst) as usize], Some(st));
                }
            }
        }
        None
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
        if self.edge_crossover[e as usize] {
            return Err(Issue::Crossover { edge: e });
        }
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
                        let half = geom::ramps().per_level * (l1 as f64 - l0 as f64).abs() / 2.0 + 0.01;
                        let c = (f.vert_s[i] + f.vert_s[i + 1]) / 2.0;
                        (c - half, c + half)
                    }
                };
                let (j0, j1) = (geom::piece_at(&f.pieces, r0), geom::piece_at(&f.pieces, r1));
                if r0 > 0.5 && r1 < f.len - 0.5 && j0 == j1 && f.pieces[j0].k == 0.0 {
                    let at = |r: f64, level: i8| {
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
        let a = EdgeData { a: self.edge_a[i], b: u32::MAX, tracks: tracks.cleared_at(1), pis: p1[1..p1.len() - 1].to_vec(), built, off, thru: t1, crossover: false, kind, sep, day: self.edge_day[i], limit, ramp, bundle: self.edge_bundle[i] };
        let b = EdgeData { a: u32::MAX, b: self.edge_b[i], tracks: tracks.cleared_at(0), pis: p2[1..p2.len() - 1].to_vec(), built, off, thru: t2, crossover: false, kind, sep, day: self.edge_day[i], limit, ramp, bundle: self.edge_bundle[i] };
        Ok((node, a, b))
    }
}
