//! Line paths, stretches, routes and path search.

use super::*;
use crate::track::tracks::{BlueprintNode, CutEnds};
use crate::track::stops::StopPoint;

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

/// Where a cut falls: the node there, its chainage, and the shape's piece holding it, with the place and heading before rounding.
struct Joint {
    node: NodeData,
    s: f64,
    piece: usize,
    at: (f64, f64, f64),
}

/// Where a cut asked for at chainage `s` falls: on the end of a straight or curve within 2 m. `planned`: the chainage of a
/// planned junction there.
fn snapped(pieces: &[geom::Piece], s: f64, planned: Option<f64>) -> f64 {
    use crate::track::lateral::q64;
    let mut s = planned.unwrap_or(s);
    // An existing plan already chose its boundary. Recover that exact boundary from
    // fixed point without moving the cut to another one on a reshaped host.
    for p in pieces {
        for b in [p.s0, p.s0 + p.len] {
            if planned.map_or_else(|| (s - b).abs() < 2.0, |ps| q64(ps) == q64(b)) {
                s = b;
            }
        }
    }
    s
}

/// The joint of a cut at chainage `s` of a line of this shape (pieces, heights, length) and ramps. Err: no cut can go there. `planned`: the
/// chainage of a planned junction there. `e`: the piece the issue names.
fn joint((pieces, vert, len): (&[geom::Piece], &[[f64; 2]], f64), (from, ramps): (Lv, &[LaidRamp]), s: f64, planned: Option<f64>, e: u32) -> Result<Joint, Issue> {
    if !(SPLIT_ROOM..=len - SPLIT_ROOM).contains(&planned.unwrap_or(s)) {
        return Err(Issue::CutRoom { edge: e });
    }
    let s = snapped(pieces, s, planned);
    Network::off_ramp(vert, s, e)?;
    let piece = geom::piece_at(pieces, s);
    let at = pieces[piece].at(s - pieces[piece].s0);
    let level = heights::slice(from, ramps, s, len).0;
    Ok(Joint { node: NodeData { x: quant(at.0), y: quant(at.1), level, flying: false }, s, piece, at })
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


impl Network {
    /// Cuts join their station to both ends of the host piece. Keep dead seeds too
    /// because a line may still refer to a stop just removed.
    pub(crate) fn track_part(&self, seeds: impl Iterator<Item = u32>) -> Vec<u32> {
        use std::collections::HashSet;
        let mut nodes = HashSet::new();
        let mut pieces = HashSet::new();
        let mut todo: Vec<_> = seeds.collect();
        while let Some(n) = todo.pop() {
            if !nodes.insert(n) || !self.node_ok(n) {
                continue;
            }
            for e in self.pieces_of(n) {
                if self.edge_ok(e) && pieces.insert(e) {
                    todo.extend(self.piece_nodes(e));
                    todo.extend(self.stops_cut_on(e));
                }
            }
        }
        let mut nodes: Vec<_> = nodes.into_iter().collect();
        nodes.sort_unstable();
        nodes
    }

    /// The pieces ending at live node `n` and the one it stands partway along.
    fn pieces_of(&self, n: u32) -> impl Iterator<Item = u32> + '_ {
        let ends = self.node_ports[n as usize].ends().iter().map(|c| c >> 1);
        ends.chain(self.anchor_of(n).map(|x| x.0)).chain(self.dedges.bp_hosts.get(&n).copied())
    }

    /// The pieces whose stub turn can read one of nodes `starts` or a piece there. A stub walk ends at the first built
    /// station serving its track. Searching back, only a station serving every track on the reached piece counts.
    /// At each node the walk asks whether a single beside it meets a passing loop, which reads the loop's
    /// stations and the track past its far end. So the way back from there can hold one built station more, and any
    /// number along the loop: this stops at the second, counting none on a run that could be a loop. A station
    /// that reads a start (`beside_nodes`) is one too.
    pub(super) fn stub_reach(&self, starts: &[u32]) -> Vec<u32> {
        use std::collections::{HashMap, HashSet};
        let hosts: Vec<u32> = starts.iter().filter(|&&n| self.node_ok(n)).flat_map(|&n| self.pieces_of(n)).collect();
        let mut first = starts.to_vec();
        crate::track::loops::beside_nodes(self, starts, &hosts, &mut first);
        let (mut nodes, mut pieces) = (HashSet::new(), HashSet::new());
        // Whether a piece's run could be a loop, worked out once for all its pieces.
        let mut rooms: HashMap<(u32, bool), bool> = HashMap::new();
        // By how many built stations the way there has passed.
        let mut todo = [first, vec![]];
        for passed in 0..todo.len() {
            while let Some(n) = todo[passed].pop() {
                if !nodes.insert(n) || !self.node_ok(n) {
                    continue;
                }
                for e in self.pieces_of(n).filter(|&e| self.edge_ok(e)) {
                    let mut reach = |piece, m, between: usize| {
                        let here = usize::from(self.stops_all_stubs(piece, m));
                        if let Some(next) = todo.get_mut(passed + between + here) {
                            next.push(m);
                        }
                    };
                    pieces.insert(e);
                    let mut on_loop = false;
                    for built in [false, true] {
                        // Its run was taken in from another of its pieces, for no more stations than here.
                        if let Some(&fits) = rooms.get(&(e, built)) {
                            on_loop |= fits;
                            continue;
                        }
                        let (run, fits) = crate::track::loops::loop_room(self, e, built);
                        rooms.extend(run.iter().map(|&p| ((p, built), fits)));
                        on_loop |= fits;
                        for p in run.into_iter().filter(|_| fits) {
                            pieces.insert(p);
                            self.piece_nodes(p).for_each(|m| reach(p, m, 0));
                        }
                    }
                    if !on_loop {
                        for m in self.piece_nodes(e) {
                            reach(e, m, self.stations_between(e, n, m));
                        }
                    }
                }
            }
        }
        pieces.into_iter().collect()
    }

    fn stops_all_stubs(&self, e: u32, n: u32) -> bool {
        self.station_built(n) && (0..self.edge_tracks[e as usize] as usize).all(|slot| self.slot_has_platform(n, e, slot, true))
    }

    /// Built stations serving every track between nodes `n` and `m` on piece `e`.
    fn stations_between(&self, e: u32, n: u32, m: u32) -> usize {
        let cuts = self.cuts_of(e);
        let place = |k: u32| {
            if k == self.edge_a[e as usize] {
                return 0.0;
            }
            let cut = cuts.iter().find(|c| c.2 == k).map(|c| c.1);
            cut.or_else(|| self.host_at(k, e).map(|b| b.chainage())).unwrap_or(self.edge_len[e as usize])
        };
        let (a, b) = (place(n), place(m));
        cuts.iter().filter(|c| a.min(b) < c.1 && c.1 < a.max(b) && self.stops_all_stubs(e, c.2)).count()
    }

    pub fn bus_busways(&self, l: u32, ways: impl FnOnce() -> std::sync::Arc<bus::busway::Busways>) -> bus::BuswayUse {
        let Some(r) = self.line_bus.get(l as usize).and_then(|b| b.as_ref()) else { return Default::default() };
        if !r.kinds.iter().any(|k| k & bus::K_BUSWAY != 0) {
            return Default::default();
        }
        bus::route_busways(self, &ways(), &r.points, &r.kinds)
    }

    /// Whether `l` is a rail line that runs only after Construct, so it goes where a waiting move puts its track. One that
    /// waits for its own crossovers alone is built as soon as its stops are done, on the track as it lies.
    pub(crate) fn rail_line_waits(&self, l: u32) -> bool {
        if !self.line_ok(l) || self.is_bus(l) || self.is_ferry(l) {
            return false;
        }
        // (not `line_broken`: Construct has nothing to build for a broken line on finished track)
        let back = self.line_back[l as usize].iter().flat_map(|b| &b.path);
        let unbuilt = |&p: &PathEntry| self.edge_ok(path_edge(p)) && !self.entry_built(p) && !self.is_crossover_single(path_edge(p));
        self.line_path(l).iter().chain(back).any(unbuilt) || !self.stops_built(l)
    }

    pub fn line_constructed(&self, l: u32) -> bool {
        self.line_constructed_with(l, || self.busways())
    }

    /// A bus service can reuse the grid it already looked up for speed.
    pub fn line_constructed_with(&self, l: u32, ways: impl FnOnce() -> std::sync::Arc<bus::busway::Busways>) -> bool {
        if let Some(r) = self.line_bus.get(l as usize).and_then(|b| b.as_ref()) {
            return r.built && self.bus_busways(l, ways).edges.iter().all(|&e| self.edge_built[e as usize]);
        }
        if let Some(r) = self.line_ferry.get(l as usize).and_then(|f| f.as_ref()) {
            return r.built && self.line_stops(l).iter().all(|&s| self.node_ok(s) && self.station_built(s));
        }
        self.runs_built(l, &[])
    }

    /// Whether rail line `l`'s stored runs and stops are constructed, save the crossovers `own`.
    fn runs_built(&self, l: u32, own: &[u32]) -> bool {
        self.path_built(self.line_path(l), own) && self.back_built(l, own) && self.stops_built(l)
    }

    fn path_built(&self, path: &[PathEntry], own: &[u32]) -> bool {
        path.iter().all(|&p| self.entry_built(p) || own.contains(&path_edge(p)))
    }

    /// Whether line `l`'s trains go on past the last stop of its run `r` (`passes_end`).
    pub(in crate::track) fn line_passes_end(&self, l: u32, r: usize) -> bool {
        let back = self.line_back[l as usize].as_ref().filter(|_| !self.line_runs_once(l)).map_or(&[][..], |b| &b.path[..]);
        let is_loop = self.line_loop(l) != LoopKind::None;
        self.line_runs(l)[r].last().is_some_and(|s| crate::track::runs::passes_end(self, [self.line_path(l), back], is_loop, r, s.node))
    }

    /// Line `l` as an edit to its stops finds it. A line that waits only for its own crossovers was running: the game
    /// lays those in blueprint while the player edits stops and builds them after.
    pub fn edit_from(&self, l: u32) -> EditFrom {
        // (a one-way loop with no path would count as constructed)
        if !self.line_ok(l) || self.is_bus(l) || self.is_ferry(l) || self.line_broken[l as usize] || self.line_path(l).is_empty() {
            return EditFrom::new_line();
        }
        let turns = self.line_loop(l) != LoopKind::Circle;
        let turned = Some(self.line_runs(l).iter().enumerate().filter(|&(r, run)| turns && run.len() > 1 && !self.line_passes_end(l, r)).filter_map(|(_, run)| Some(run.last()?.serves)).collect());
        let back = self.line_back[l as usize].iter().flat_map(|b| &b.path);
        let mut own: Vec<u32> = self.line_path(l).iter().chain(back).filter(|&&p| !self.entry_built(p)).map(|&p| path_edge(p)).collect();
        own.sort_unstable();
        own.dedup();
        own.retain(|&e| self.is_crossover_single(e));
        EditFrom { running: self.runs_built(l, &own), own, turned }
    }

    /// Whether piece `e` may be used by a built rail or tram trip (saving the line's own unbuilt crossovers `own`).
    pub(super) fn piece_built(&self, e: u32, own: &[u32]) -> bool {
        self.edge_ok(e) && !self.edge_barred(e, true) && (self.edge_built[e as usize] || own.contains(&e))
    }

    /// Breadth-first walk over live pieces satisfying `ok`, starting from `starts`, stopping early when `stop(e)` holds.
    pub(super) fn walk_pieces(
        &self,
        starts: impl IntoIterator<Item = u32>,
        mut ok: impl FnMut(u32) -> bool,
        mut stop: impl FnMut(u32) -> bool,
    ) -> (std::collections::HashSet<u32>, bool) {
        use std::collections::{HashSet, VecDeque};
        let mut seen = HashSet::new();
        let mut queue = VecDeque::new();
        for e in starts {
            if self.edge_ok(e) && ok(e) && seen.insert(e) {
                queue.push_back(e);
            }
        }
        while let Some(e) = queue.pop_front() {
            if stop(e) {
                return (seen, true);
            }
            for m in self.piece_nodes(e) {
                if !self.node_ok(m) {
                    continue;
                }
                for next in self.pieces_of(m) {
                    if self.edge_ok(next) && ok(next) && seen.insert(next) {
                        queue.push_back(next);
                    }
                }
            }
        }
        (seen, false)
    }

    /// Whether all the player set on a line is constructed (its stops' stations, the platforms picked and the track
    /// under its waypoints, save the crossovers `own`) and one joined part of the built track holds a place to stand
    /// for every stop and every waypoint. `stops` counts where `runs` names none yet.
    pub(super) fn picks_built(&self, runs: &Runs, stops: &[u32], vias: &Circuit, own: &[u32]) -> bool {
        let station = |n: u32| self.node_ok(n) && self.station_built(n);
        let stops_built = if runs[0].is_empty() {
            stops.iter().all(|&n| station(n))
        } else {
            runs.iter().flatten().all(|s| {
                station(s.node) && station(s.serves) && (!s.is_pinned() || s.any_place(|p| self.place_built(s.node, p)))
            })
        };
        if !stops_built {
            return false;
        }
        let mut via_pieces = vec![];
        for v in vias.all_vias().map(|x| x.2).filter(|v| self.via_live(v)) {
            if !self.path_built(&[entry(v.piece, v.key, 0)], own) {
                return false;
            }
            via_pieces.push(v.piece);
        }
        let stop_places: Vec<[u32; 2]> = if runs[0].is_empty() {
            stops.iter().map(|&n| RunStop::auto(n).stand().places()).collect()
        } else {
            runs.iter().flatten().map(|s| s.stand().places()).collect()
        };
        if via_pieces.is_empty() && stop_places.is_empty() {
            return true;
        }
        let mut seeds: Vec<u32> = if let Some(&first) = via_pieces.first() {
            vec![first]
        } else {
            stop_places[0].into_iter().flat_map(|n| self.pieces_of(n)).collect()
        };
        seeds.sort_unstable();
        seeds.dedup();
        HopBounds::with(self, |bounds| {
            seeds.into_iter().any(|seed| {
                let Some(part) = bounds.built_part(self, seed, own) else { return false };
                via_pieces.iter().all(|e| part.contains(e))
                    && stop_places.iter().all(|places| places.iter().any(|&n| self.pieces_of(n).any(|e| part.contains(&e))))
            })
        })
    }

    /// `line_constructed` for a line as saved: a two-way line saved with no return ran back on its partner tracks.
    pub(crate) fn saved_constructed(&self, l: u32) -> bool {
        let path = self.line_path(l);
        let no_return = !path.is_empty() && !self.line_runs_once(l) && !self.is_bus(l) && !self.is_ferry(l)
            && self.line_back[l as usize].as_ref().is_none_or(|b| b.path.is_empty());
        if !no_return {
            return self.line_constructed(l);
        }
        path.iter().all(|&p| self.entry_built(p) && self.entry_built(self.reverse_entry(p))) && self.stops_built(l)
    }

    fn stops_built(&self, l: u32) -> bool {
        self.line_stops(l).iter().all(|&s| self.node_ok(s) && self.station_built(s) && self.stop_platforms_built(l, s))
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
        let nodes: Vec<u32> = std::iter::once(self.path_nodes(path[0]).0).chain(path.iter().map(|&p| self.path_nodes(p).1)).collect();
        let [fwd, ret] = [0, 1].map(|r| crate::track::runs::way_rows(self.line_runs(l), stops, r));
        let (own, stands) = (self.line_run_stops(l), self.line_stands(l));
        let e = self.shunt_m(&own);
        let turns = self.stop_reversals(e, &own[0], path);
        let Some(at) = self.match_rows(&nodes, &fwd.nodes, &stands, &turns, rules, path) else { return true };
        let back = self.back_path(l).filter(|b| !b.is_empty()).and_then(|b| {
            let rnodes: Vec<u32> = std::iter::once(self.path_nodes(b[0]).0).chain(b.iter().map(|&p| self.path_nodes(p).1)).collect();
            let at = self.match_rows(&rnodes, &ret.nodes, &stands, &self.stop_reversals(e, &own[1], &b), rules.for_run(1), &b)?;
            Some((b, at))
        });
        let back = back.as_ref().map(|(b, at)| (&ret.stations[..], &b[..], at));
        !self.missed_stops(l, stops, (&fwd.stations, path, &at), back, true).contains(&s)
    }

    /// Whether rail line `l`'s two runs share no common stop order (`runs::asymmetric`).
    pub fn exact_asymmetric(&self, l: u32) -> bool {
        let i = l as usize;
        if !self.line_ok(l) || self.is_bus(l) || self.is_ferry(l) || self.line_runs_once(l) {
            return false;
        }
        crate::track::runs::asymmetric(self.line_circuit[i].runs(), self.line_exact[i], self.line_stops(l), false)
    }

    /// Whether a rail line's return run is on constructed track and stations (its stored `line_back`), save the
    /// crossovers `own`.
    fn back_built(&self, l: u32, own: &[u32]) -> bool {
        self.line_runs_once(l)
            || self.line_back.get(l as usize).and_then(|b| b.as_ref()).is_some_and(|b| {
                !b.path.is_empty() && self.path_built(&b.path, own) && self.line_runs(l)[1].iter().all(|s| self.node_ok(s.node) && self.station_built(s.node))
            })
    }

    /// Stop places `(pos, end_of)` along `path` as path indices for line `l` run `r` (`0` forward, `1` return),
    /// using `match_rows` with run `r`'s stop rules.
    pub(crate) fn stop_places(&self, l: u32, r: u8, stops: &[u32], path: &[PathEntry]) -> Option<(Vec<usize>, Vec<usize>)> {
        let rules = self.line_rules(l).for_run(r);
        let own = self.line_run_stops(l);
        let sn = self.stop_nodes_for(path, &own[r as usize]);
        let (at, _) = self.match_rows(&sn.nodes, stops, &self.line_stands(l), &self.stop_turns(self.shunt_m(&own), &sn, path), rules, &sn.arr)?;
        let pos = at.iter().map(|&k| sn.path_from(k)).collect();
        let end_of = at.iter().map(|&k| sn.path_to(k)).collect();
        Some((pos, end_of))
    }

    /// The edges only a rail line's return run takes, round one-way track such as a flyover's other
    /// leg (T-3422): they must be constructed for it to run, as its path's are.
    pub fn back_only_edges(&self, l: u32) -> Vec<u32> {
        let path = self.line_path(l);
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

    /// How far left of piece `e`'s line at its chainage `s` the point (x, y) lies, ground m looking a to b.
    pub(crate) fn left_at(&self, e: u32, s: f64, x: f64, y: f64) -> f64 {
        let (px, py, th) = geom::pos_at(self.edge_pieces(e), s);
        (frame::wrap_dx(x - px) * -th.sin() + (y - py) * th.cos()) / self.k_at(py)
    }

    /// `left_at` where `s` is only near the chainage beside (x, y): one step along the line finds it, with no search.
    pub(crate) fn left_near(&self, e: u32, s: f64, x: f64, y: f64) -> f64 {
        let (px, py, th) = geom::pos_at(self.edge_pieces(e), s);
        let along = (frame::wrap_dx(x - px) * th.cos() + (y - py) * th.sin()) / self.k_at(py);
        self.left_at(e, s + along, x, y)
    }

    // ---------------------------------------------------------------- routing

    /// Whether a path entry (edge, direction) may run: a track of the piece runs its way (not
    /// against one-way single track, T-3094), or it is a stub turn's wrong-way leg (T-5415).
    pub fn dir_ok(&self, p: PathEntry) -> bool {
        self.entry_track(p).is_some()
    }

    /// A rail line whose trains run its path once round, one way: a loop set to run one way.
    pub fn line_runs_once(&self, l: u32) -> bool {
        self.runs_once(l, self.line_stops(l), self.line_path(l))
    }

    /// Whether line `l` run over `stops` and `path` is a loop set to run once round, one way.
    pub fn runs_once(&self, l: u32, stops: &[u32], path: &[PathEntry]) -> bool {
        stops_closed(stops)
            && !path.is_empty()
            && self.line_one_way.get(l as usize).copied().unwrap_or(false)
    }

    /// Line `l`'s stored return path (`line_back`). None when the line runs once round (one-way loop) or has none stored.
    pub fn back_path(&self, l: u32) -> Option<Vec<PathEntry>> {
        if self.line_runs_once(l) {
            return None;
        }
        self.line_back.get(l as usize).and_then(|b| b.as_ref()).map(|b| b.path.clone())
    }

    /// T-1899: the share of what rail line `id`'s trains run, both ways, on high-speed track; 0 with no route.
    pub(crate) fn line_fast_share(&self, id: u32) -> f64 {
        if !self.line_ok(id) || self.is_bus(id) || self.is_ferry(id) || self.line_broken[id as usize] {
            return 0.0;
        }
        // (the network's route, not the trains': an answered edit still owes their services)
        let back = self.back_path(id);
        let (mut all, mut fast) = (0.0, 0.0);
        for (r, path) in [Some(self.line_path(id)), back.as_deref()].into_iter().enumerate() {
            let Some(path) = path else { continue };
            for (&p, win) in path.iter().zip(self.line_windows(id, r, path)) {
                let m = win.map_or_else(|| self.entry_len(p), |(a, b)| b - a);
                all += m;
                if self.track_kind(path_edge(p), path_key(p)).is_hsr() {
                    fast += m;
                }
            }
        }
        if all > 0.0 { fast / all } else { 0.0 }
    }

    /// Return path for a line whose forward run is `(stops, path)` and stored return is `stored`:
    /// `stored` when non-empty, otherwise `path` reversed entry by entry (`reverse_entry`) for an open line,
    /// and empty for a closed loop with no stored return.
    pub fn return_path(&self, stops: &[u32], path: &[PathEntry], stored: Option<&[PathEntry]>) -> Vec<PathEntry> {
        if let Some(b) = stored.filter(|b| !b.is_empty()) {
            return b.to_vec();
        }
        if stops_closed(stops) {
            return vec![];
        }
        path.iter().rev().map(|&p| self.reverse_entry(p)).collect()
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
                    && self.keeps_back_over(l, edges)
            })
            .collect()
    }

    /// Whether line `l` keeps a return run (`line_back`) over any of `edges` (sorted).
    pub(crate) fn keeps_back_over(&self, l: u32, edges: &[u32]) -> bool {
        self.line_back[l as usize].as_ref().is_some_and(|b| b.path.iter().any(|&p| edges.binary_search(&path_edge(p)).is_ok()))
    }

    /// Lines whose forward path (`lines_on_edge`) or kept return run (`line_back`) runs over any of `edges` (sorted).
    pub fn lines_over(&self, edges: &[u32]) -> Vec<u32> {
        let mut lines = self.back_over(edges);
        for &e in edges.iter().filter(|&&e| self.edge_ok(e)) {
            lines.extend_from_slice(self.lines_on_edge(e));
        }
        lines
    }

    /// T-3954: the rail lines an edit of the pieces `edges` (sorted) may change the return run of, beyond the lines
    /// whose own path runs over them: those keeping a routed return over one of them (`line_back`), and those stopping
    /// beside a one-way platform (`way_beside`).
    pub fn back_watch(&self, edges: &[u32]) -> Vec<u32> {
        let any_one_way = self.any_one_way();
        (0..self.line_count() as u32)
            .filter(|&l| {
                self.line_ok(l)
                    && self.line_bus.get(l as usize).map_or(true, |b| b.is_none())
                    && self.line_ferry.get(l as usize).map_or(true, |f| f.is_none())
                    && (self.keeps_back_over(l, edges) ||(any_one_way && self.line_beside[l as usize]))
            })
            .collect()
    }

    /// `back_watch`'s two reasons to look beyond the edited pieces, anywhere: a track with no partner (one-way single
    /// track, a double running one way, the odd track of three: `partner_entry` gives none) or a station whose platform
    /// serves one way (`way_limited`, so `way_beside`).
    pub(crate) fn any_one_way(&self) -> bool {
        #[cfg(test)]
        crate::track::scans::note(crate::track::scans::Scan::AnyOneWay);
        (0..self.edge_count() as u32).any(|e| self.edge_ok(e) && self.piece_tracks(e).any(|t| self.track(t).partner.is_none()))
            || (0..self.node_count() as u32).any(|n| self.node_ok(n) && self.platform_len(n) > 0 && self.way_limited(n))
    }

    /// T-3348: line `l` stops at a station whose platform serves one way, or has a stand-in stop in its runs
    /// (which an edit near may take away, `TrackWorld::pick_ops`), and an edit anywhere
    /// near may add or take one: such a line's runs are rebuilt after every edit.
    pub fn way_beside(&self, l: u32) -> bool {
        self.line_runs(l).iter().flatten().any(|s| s.serves != s.node) || self.line_stops(l).iter().any(|&s| self.node_ok(s) && self.way_limited(s))
    }

    /// The running time of track `key` over the whole of piece `e`, s.
    #[inline]
    pub(crate) fn track_time(&self, e: u32, key: u8) -> f64 {
        // (the route search asks at every step, so the common piece is let go before its records are read)
        if self.ordinary_time.is_empty() || !self.edge_hsr(e) {
            return self.edge_time[e as usize];
        }
        self.kind_time(e, self.track_kind(e, key))
    }

    fn kind_time(&self, e: u32, kind: TrackKind) -> f64 {
        // (a piece marked since the last derive has only its old time, as any edited piece does)
        let ordinary = self.ordinary_time.get(&e).filter(|_| kind != self.edge_kind[e as usize]);
        ordinary.copied().unwrap_or(self.edge_time[e as usize])
    }

    /// T-4036: the running time of a track of `kind` over chainage `s0..s1` of piece `e`, s: its share of the whole
    /// piece's by the speed limits there.
    pub(crate) fn piece_time(&self, e: u32, kind: TrackKind, s0: f64, s1: f64) -> f64 {
        let i = e as usize;
        let len = self.edge_len[i];
        let time = self.kind_time(e, kind);
        if s0 <= 0.0 && s1 >= len {
            return time;
        }
        let lims = self.edge_limits(e, self.v_cap_on(e, kind, self.edge_vert(e)));
        let over = |a: f64, b: f64| lims.iter().map(|l| (l.s1.min(b) - l.s0.max(a)).max(0.0) / l.v.max(1e-6)).sum::<f64>();
        let all = over(0.0, len);
        if all <= 0.0 {
            return time * (s1 - s0).max(0.0) / len.max(1e-9);
        }
        time * over(s0, s1) / all
    }

    /// Where a run leaving on `path` stands at its first stop, as every stop's `(side, place)` reads: the side it
    /// arrived from and, where platforms name their tracks, the platform on the track it arrived on (`start_point`);
    /// the side it leaves by where no platform serves it there.
    pub fn start_stand(&self, came_in: Option<PathEntry>, path: &[PathEntry]) -> Option<(u8, Option<u8>)> {
        let &p0 = path.first()?;
        match self.start_point(came_in, p0, false) {
            Some((side, sp)) => Some((side, self.stand_place(self.path_nodes(p0).0, sp))),
            None => Some((self.leave_side(p0)?, None)),
        }
    }

    /// The side and stop point where a run leaving on `p0` stands at its first stop. `came_in` is the hop the train
    /// came in on (the last of the run before it; None with no such run). Where that hop stops at `p0`'s first node,
    /// the train stands there as it arrived, whether it then turns at the platform or runs on past it to turn (T-5467);
    /// else it turned at the platform, so it stands on the side it leaves by, on the track a train turning into `p0`
    /// arrives on (`first_stop_point_as`). `built_only` skips platforms still in the blueprint.
    pub(crate) fn start_point(&self, came_in: Option<PathEntry>, p0: PathEntry, built_only: bool) -> Option<(u8, StopPoint)> {
        let n = self.path_nodes(p0).0;
        self.arrive_point(came_in, n, built_only)
            .or_else(|| Some((self.leave_side(p0)?, self.first_stop_point_as(n, p0, built_only)?)))
    }

    /// `start_point` at stop `n` where the hop `came_in` stops there as it arrives, else None.
    fn arrive_point(&self, came_in: Option<PathEntry>, n: u32, built_only: bool) -> Option<(u8, StopPoint)> {
        let p = came_in.filter(|&p| self.path_nodes(p).1 == n)?;
        let side = self.arrive_side(p)?;
        Some((side, self.stop_point_as(n, side, self.entry_track(p)?, built_only)?))
    }

    /// `start_stand` at stop `n` where the hop `came_in` stops there as it arrives, else None.
    pub(crate) fn arrive_stand(&self, came_in: Option<PathEntry>, n: u32) -> Option<(u8, Option<u8>)> {
        let (side, sp) = self.arrive_point(came_in, n, false)?;
        Some((side, self.stand_place(n, sp)))
    }

    fn stand_place(&self, n: u32, sp: StopPoint) -> Option<u8> {
        if self.node_ok(n) && self.by_track(n) { self.platform_place(n, sp.platform) } else { None }
    }

    /// Whether any track joins two nodes, whatever way a train would have to turn on it (T-2895).
    pub fn joined(&self, a: u32, b: u32) -> bool {
        self.joined_by(a, b, true)
    }

    /// `joined`, over rail track only unless `tram` (T-3889).
    /// An anchor (T-4036) is joined to what its piece's ends are.
    pub fn joined_by(&self, a: u32, b: u32, tram: bool) -> bool {
        self.joined_any(a, &[b], tram)
    }

    /// `joined_by` any of `targets`: one walk for them all, over at the first it reaches.
    pub fn joined_any(&self, a: u32, targets: &[u32], tram: bool) -> bool {
        if targets.contains(&a) {
            return true;
        }
        if !self.node_ok(a) {
            return false;
        }
        let to: std::collections::HashSet<u32> = targets.iter().copied()
            .filter(|&b| self.node_ok(b))
            .flat_map(|b| self.pieces_of(b))
            .filter(|&e| self.edge_ok(e) && !self.edge_barred(e, tram))
            .collect();
        if to.is_empty() {
            return false;
        }
        // Nearest first, so a joined hover is over at the nearest stop.
        self.walk_pieces(self.pieces_of(a), |e| !self.edge_barred(e, tram), |e| to.contains(&e)).1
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

    /// Chainage spans of edge `e` that lie on a ramp (the height changes along them).
    pub fn ramp_spans(&self, e: u32) -> Vec<(f64, f64)> {
        self.laid_ramps(e).iter().map(|r| r.span()).collect()
    }

    /// Store the wanted fitted radius on any interior corner whose radius re-fitting would shift
    /// (by more than 1 cm), repeating until no corner changes (at most one transition per corner).
    pub(crate) fn keep_radii(&self, pis: &mut [Corner], want: &[f64]) {
        debug_assert_eq!(pis.len(), want.len());
        if pis.len() < 3 {
            return;
        }
        loop {
            let f = self.fit_shape(pis);
            let mut changed = false;
            for j in 1..pis.len() - 1 {
                if want[j] > 0.0 && (f.radius[j] - want[j]).abs() > 0.01 {
                    let q = quant(want[j]);
                    if pis[j].radius != q {
                        pis[j].radius = q;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
    }

    /// Err: a junction at chainage `s` of piece `e`, whose heights are `vert`, would be on a ramp, and a node has one level.
    pub(crate) fn off_ramp(vert: &[[f64; 2]], s: f64, e: u32) -> Result<(), Issue> {
        if geom::on_ramp(vert, s - heights::RAMP_CLEAR_M, s + heights::RAMP_CLEAR_M) { Err(Issue::SplitRamp { edge: e, what: Placing::Junction }) } else { Ok(()) }
    }

    /// Where to split an edge at chainage `s` without changing its geometry (notes/T-008.md 4.1):
    /// the new node, the first part (keeps the edge's id) and the second part. A split inside an
    /// arc stores each half's radius at its own midpoint scale. Kept corners retain their fitted
    /// radii except where the millimetre grid leaves too little room (T-1895).
    pub fn split_plan(&self, e: u32, s: f64) -> Result<(NodeData, EdgeData, EdgeData), Issue> {
        self.split_plan_at(e, s).map(|(nd, a, b, _)| (nd, a, b))
    }

    pub(crate) fn split_plan_at(&self, e: u32, s: f64) -> Result<(NodeData, EdgeData, EdgeData, f64), Issue> {
        if !self.edge_ok(e) {
            return Err(Issue::NoSuchEdge { edge: e });
        }
        self.split_plan_in(e, s)
    }

    /// T-8121: `split_plan_at`'s node and chainage alone, for a caller that only tries the place: read off the piece's stored shape, with no
    /// fit. Only between edits: an op in a batch comes before `derive`, and `Op::Split` cuts what the ones before it left.
    pub(crate) fn split_joint(&self, e: u32, s: f64) -> Result<(NodeData, f64), Issue> {
        self.split_joint_with(e, s, None)
    }

    /// `split_joint` with the piece's ramps at `ramps` instead, where given.
    pub(crate) fn split_joint_with(&self, e: u32, s: f64, ramps: Option<&[LaidRamp]>) -> Result<(NodeData, f64), Issue> {
        if !self.edge_ok(e) {
            return Err(Issue::NoSuchEdge { edge: e });
        }
        let (from, shape) = (self.node_level[self.edge_a[e as usize] as usize], (self.edge_pieces(e), self.edge_vert(e), self.edge_len[e as usize]));
        if cfg!(test) {
            let f = self.fit_line(&self.edge_line(e));
            assert!(shape == (&f.pieces[..], &f.vert[..], f.len), "piece {e} cut at {s} before its shape was derived");
        }
        let vert = ramps.map(|r| heights::vert(from, r, shape.2));
        let shape = (shape.0, vert.as_deref().unwrap_or(shape.1), shape.2);
        joint(shape, (from, ramps.unwrap_or(self.laid_ramps(e))), s, self.planned_cut(e, s), e).map(|j| (j.node, j.s))
    }

    /// Where a cut of piece `e` asked for at `s` falls (`snapped`).
    pub(crate) fn cut_chainage(&self, e: u32, s: f64) -> f64 {
        snapped(self.edge_pieces(e), s, self.planned_cut(e, s))
    }

    /// The chainage of the planned junction at `s` on piece `e`.
    fn planned_cut(&self, e: u32, s: f64) -> Option<f64> {
        let nodes = self.edge_recs[e as usize].blueprint_nodes();
        nodes.iter().find(|b| b.s == crate::track::lateral::q64(s)).map(|b| b.chainage())
    }

    fn cut_bounds(&self, e: u32, s: f64) -> ((f64, u32), (f64, u32)) {
        let i = e as usize;
        let len = self.edge_len[i];
        let nodes = self.edge_recs[i].blueprint_nodes();
        let next = nodes.partition_point(|b| b.chainage() <= s);
        let lo = next.checked_sub(1).map_or((0.0, self.edge_a[i]), |k| (nodes[k].chainage(), nodes[k].node));
        let hi = nodes.get(next).map_or((len, self.edge_b[i]), |b| (b.chainage(), b.node));
        (lo, hi)
    }

    pub(crate) fn point_near(&self, e: u32, s: f64) -> Option<u32> {
        let (lo, hi) = self.cut_bounds(e, s);
        let near = if s - lo.0 <= hi.0 - s { lo } else { hi };
        ((near.0 - s).abs() < SPLIT_ROOM).then_some(near.1)
    }

    /// Where a drawn end that cuts piece `e` at chainage `s` goes (T-3690, T-7411): `s` where the cut as it snaps is
    /// `SPLIT_ROOM` clear of every junction on the piece, planned ones and its two ends alike; else the first such spot
    /// `CUT_ROOM` or more in from the junction it is too near and from the next one. Err: that junction, where the cut
    /// snaps onto it or the track to the next one has no such spot. A click on a ramp stays, for the caller to refuse.
    pub(crate) fn cut_spot(&self, e: u32, s: f64) -> Result<f64, u32> {
        use crate::track::lateral::q64;
        /// Construct rounds each junction to the millimetre in x and y, which moves it up to 0.71 mm along the track.
        const ROUNDING: f64 = 0.001;
        let i = e as usize;
        let len = self.edge_len[i];
        if geom::on_ramp(self.edge_vert(e), s - 1.0, s + 1.0) {
            return Ok(s);
        }
        let (lo, hi) = self.cut_bounds(e, s);
        let room = |at: f64| (at - lo.0).min(hi.0 - at);
        let clear = |at: f64| room(at) >= SPLIT_ROOM + ROUNDING;
        let snapped = |s: f64| self.split_joint(e, s).map(|p| p.1);
        let mut at = s;
        if (SPLIT_ROOM..=len - SPLIT_ROOM).contains(&s) {
            match snapped(s) {
                Ok(v) if !clear(v) => at = v,
                _ => return Ok(s),
            }
            if let Some(m) = [lo, hi].iter().find(|m| q64(m.0) == q64(at)) {
                return Err(m.1);
            }
        }
        let (from, inward) = if at - lo.0 <= hi.0 - at { (lo, 1.0) } else { (hi, -1.0) };
        let mut c = from.0 + inward * ((s - from.0) * inward).max(CUT_ROOM);
        while room(c) >= CUT_ROOM - 1e-6 {
            match snapped(c) {
                Ok(at) if clear(at) => return Ok(c),
                // The snap pulled it back to a curve's end: on past that.
                Ok(at) if (at - from.0) * inward < SPLIT_ROOM + ROUNDING => c += inward,
                _ => break,
            }
        }
        Err(from.1)
    }

    /// Host stretch between chainages `lo` and `hi` on piece `e` without applying a split or sketch.
    /// Returns the stretch's line (both endpoints, interior corners and ramps).
    pub fn stretch_plan(&self, e: u32, lo: f64, hi: f64) -> Result<Line, Issue> {
        if !self.edge_ok(e) {
            return Err(Issue::NoSuchEdge { edge: e });
        }
        let len = self.edge_len[e as usize];
        if lo < -1e-6 || hi > len + 1e-6 || hi <= lo {
            return Err(Issue::CutRoom { edge: e });
        }
        let mut line = self.edge_line(e);
        let mut s_lo = 0.0;
        if lo > 1e-6 {
            let (_, _, second, at) = self.cut_line(&line, lo, self.planned_cut(e, lo), e)?;
            line = second;
            s_lo = at;
        }
        if hi < len - 1e-6 {
            let planned_hi = self.planned_cut(e, hi).map(|ps| ps - s_lo);
            line = self.cut_line(&line, hi - s_lo, planned_hi, e)?.1;
        }
        Ok(line)
    }

    /// `line` cut at chainage `s`: the node there, the two parts and where the cut fell. `e`: the piece an issue names.
    pub(super) fn cut_line(&self, line: &Line, s: f64, planned: Option<f64>, e: u32) -> Result<(NodeData, Line, Line, f64), Issue> {
        let f = self.fit_line(line);
        let v = &line.v[..];
        let Joint { node, s, piece: j, at: (x, y, th) } = joint((&f.pieces, &f.vert, f.len), (line.from, &line.ramps), s, planned, e)?;
        let (piece, level) = (f.pieces[j], node.level);
        let ramps = [(0.0, s), (s, f.len)].map(|(a, b)| heights::slice(line.from, &line.ramps, a, b).1);
        let marker = Corner::new(node.x, node.y, 0.0);
        let (mut p1, mut p2): (Vec<Corner>, Vec<Corner>);
        let (mut w1, mut w2): (Vec<f64>, Vec<f64>);
        // (on each side, the nearest corner's tangent, and by how much its curve and the next one overlap already: the fit lets 1 cm pass)
        let near: [(f64, f64); 2];
        let over = |i: usize| (f.tangent[i] + f.tangent[i + 1] - (v[i].x - v[i + 1].x).hypot(v[i].y - v[i + 1].y)).max(0.0);
        let inside_arc = piece.k != 0.0 && s > piece.s0 + 1e-9 && s < piece.s0 + piece.len - 1e-9;
        if inside_arc {
            let m = f.piece_at_vertex[j] as usize;
            let scaled = self.frame.scaled();
            let rt = piece.radius();
            let ds = s - piece.s0;
            let d1 = piece.plane_d(ds);
            let d2 = piece.plen - d1;
            let t1 = rt * (d1 * piece.k.abs() / 2.0).tan();
            let t2 = rt * (d2 * piece.k.abs() / 2.0).tan();
            let (r1, r2) = (rt / piece.scale_mid(0.0, ds, scaled), rt / piece.scale_mid(ds, piece.len, scaled));
            p1 = v[..m].to_vec();
            p1.push(Corner::new(x - t1 * th.cos(), y - t1 * th.sin(), 0.0));
            w1 = f.radius[..m].to_vec();
            w1.push(r1);
            p2 = vec![Corner::new(x + t2 * th.cos(), y + t2 * th.sin(), 0.0)];
            p2.extend_from_slice(&v[m + 1..]);
            w2 = vec![r2];
            w2.extend_from_slice(&f.radius[m + 1..]);
            near = [(t1, over(m - 1)), (t2, over(m))];
        } else {
            // On the straight of leg i (a boundary snap lands on a straight's leg too).
            let i = if piece.k == 0.0 {
                f.piece_at_vertex[j] as usize
            } else if (s - piece.s0).abs() < 1e-9 {
                f.piece_at_vertex[j] as usize - 1
            } else {
                f.piece_at_vertex[j] as usize
            };
            p1 = v[..=i].to_vec();
            w1 = f.radius[..=i].to_vec();
            p2 = v[i + 1..].to_vec();
            w2 = f.radius[i + 1..].to_vec();
            let after = if i + 2 < v.len() { over(i + 1) } else { 0.0 };
            near = [(f.tangent[i], i.checked_sub(1).map_or(0.0, over)), (f.tangent[i + 1], after)];
        }
        p1.push(marker);
        w1.push(0.0);
        p2.insert(0, marker);
        w2.insert(0, 0.0);
        let r_min = self.edge_kind[e as usize].spec().min_radius;
        p1.reverse();
        w1.reverse();
        self.keep_curve(&mut p1, &mut w1, (x, y, th + std::f64::consts::PI), near[0], r_min, inside_arc);
        p1.reverse();
        w1.reverse();
        self.keep_curve(&mut p2, &mut w2, (x, y, th), near[1], r_min, inside_arc);
        // Keep every corner at its fitted radius.
        self.keep_radii(&mut p1, &w1);
        self.keep_radii(&mut p2, &w2);
        let [first, second] = ramps;
        Ok((node, Line { v: p1, from: line.from, ramps: first }, Line { v: p2, from: level, ramps: second }, s))
    }

    /// T-7549: `half` is a cut line's part from its joint on. Where its first curve reaches the joint, every curve keeps its radius (`want`)
    /// and the first corner gives way: it moves a millimetre or two, or goes where it hardly turns, whichever moves the rail least. `half[1]` is
    /// that corner before rounding, with its curve's `tangent` and how much that is `over` the room beside the next curve already (plane m), `at`
    /// the joint before rounding and the track's heading there. No curve gets under `r_min` that wasn't. Where nothing fits, the corner of a cut
    /// `inside` its curve goes to the nearest millimetre with the radius that fits, and one at a curve's end stays.
    fn keep_curve(&self, half: &mut Vec<Corner>, want: &mut Vec<f64>, at: (f64, f64, f64), (tangent, over): (f64, f64), r_min: f64, inside: bool) {
        let gap = |a: &Corner, b: &Corner| (a.x - b.x).hypot(a.y - b.y);
        let (start, th, k) = (Corner::new(at.0, at.1, 0.0), at.2, self.k_at(at.1));
        if half.len() < 3 || gap(&start, &half[1]) - tangent > FIT_TOL * k {
            return;
        }
        let [joint, corner, next] = [half[0], half[1], half[2]];
        let dir = |a: &Corner, b: &Corner| (b.y - a.y).atan2(b.x - a.x);
        let on = dir(&corner, &next);
        // (tan of half the turn at `c`, and the curve's plane radius)
        let bend = |a: f64, c: &Corner| (geom::wrap(dir(c, &next) - a).abs() / 2.0).tan();
        let r = if want[1] > 0.0 { tangent / bend(th, &corner) } else { 0.0 };
        // (how far the rail moves: a corner by its distance from the curve's two straights, no corner by the curve's from the chord)
        let mut tries = vec![(r * (1.0 - geom::wrap(dir(&start, &next) - th).cos()), None)];
        let legs = [th, on].map(f64::sin_cos);
        for (i, j) in (-4..=4).flat_map(|i| (-4..=4).map(move |j| (i, j))) {
            let c = Corner::new(quant(corner.x + i as f64 * QUANT), quant(corner.y + j as f64 * QUANT), quant(want[1]));
            let moved = legs.map(|(sin, cos)| ((c.x - corner.x) * sin - (c.y - corner.y) * cos).abs());
            tries.push((moved[0].max(moved[1]), Some(c)));
        }
        tries.sort_by(|a, b| a.0.total_cmp(&b.0));
        // (only the half's first corners can change with the one at the joint)
        let near = half.len().min(6);
        for (_, c) in tries {
            let leaves = dir(&joint, &c.unwrap_or(next));
            // (most points without room at the joint need no fit to tell)
            let short = c.is_some_and(|c| r * bend(leaves, &c) > gap(&joint, &c) + QUANT * k);
            if short || geom::wrap(leaves - th).abs() > HEADING_TOL / 2.0 {
                continue;
            }
            let mut p: Vec<Corner> = [joint].into_iter().chain(c).chain(half[2..near].iter().copied()).collect();
            let w: Vec<f64> = [0.0].into_iter().chain(c.map(|c| c.radius)).chain(want[2..near].iter().copied()).collect();
            self.keep_radii(&mut p, &w);
            let f = self.fit_shape(&p);
            // (`keep_radii` leaves a radius within 1 cm; the corner tried has all of its own, unless the fit narrows it)
            let kept = (c.is_none() || !f.clamped.contains(&1))
                && (1..(p.len() - 1).min(4)).all(|i| f.radius[i] >= w[i] - 0.01 && (f.radius[i] >= r_min - 1e-6 || w[i] < r_min - 1e-6));
            // (curves that overlap already may go on doing so, by no more: with no room at all, every point would be turned down)
            let room = f.tangent[1] <= gap(&p[0], &p[1]) + 1e-4 * k && (c.is_none() || f.tangent[1] + f.tangent[2] <= gap(&p[1], &p[2]) + over.max(QUANT * k));
            if kept && room && !f.issues.iter().any(|i| matches!(i, geom::GeomIssue::ZeroLeg(_) | geom::GeomIssue::Reversal(_))) {
                half.splice(1..2, c);
                want.splice(1..2, c.map(|c| c.radius));
                return;
            }
        }
        if inside {
            let c = Corner::new(quant(corner.x), quant(corner.y), 0.0);
            let fits = gap(&joint, &c) / bend(dir(&joint, &c), &c);
            want[1] = quant(want[1] * (fits / r).min(1.0));
            half[1] = Corner { radius: want[1], ..c };
        }
    }

    pub(super) fn split_plan_in(&self, e: u32, s: f64) -> Result<(NodeData, EdgeData, EdgeData, f64), Issue> {
        use crate::track::lateral::q64;
        let nodes = self.edge_recs[e as usize].blueprint_nodes();
        let (node, p1, p2, s) = self.cut_line(&self.edge_line(e), s, self.planned_cut(e, s), e)?;
        let i = e as usize;
        let (built, off, kind, sep) = (self.edge_built[i], self.edge_off[i], self.edge_kind[i], self.edge_sep[i]);
        let (tracks, limit, ramp) = (&self.edge_recs[i], self.edge_limit[i], self.edge_ramp[i]);
        let [sa, sb] = self.edge_shift[i];
        let mut a = EdgeData { a: self.edge_a[i], b: u32::MAX, tracks: tracks.cleared_at(1), pis: p1.corners(), ramps: p1.ramps, built, off, kind, sep, day: self.edge_day[i], limit, ramp, bundle: self.edge_bundle[i], shift: [sa, EndShift::NONE] };
        let mut b = EdgeData { a: u32::MAX, b: self.edge_b[i], tracks: tracks.cleared_at(0), pis: p2.corners(), ramps: p2.ramps, built, off, kind, sep, day: self.edge_day[i], limit, ramp, bundle: self.edge_bundle[i], shift: [EndShift::NONE, sb] };
        if let Some(bp) = nodes.iter().find(|x| x.s == q64(s)) {
            a.b = bp.node;
            b.a = bp.node;
            // Raw state only (the 2nd Op::Split in a batch runs before derive): check the crossover mark directly.
            // A tail merge carries the mark too, but its tail keeps automatic joins, as when drawn on a blueprint.
            let linked = self.node_ports[bp.node as usize].ends().iter()
                .any(|&c| self.edge_recs[(c >> 1) as usize].is_crossover() && self.merges_tail(c >> 1) != Some(true));
            // An edit can widen the host in the same batch that materialises this junction.
            let mut next = self.next_end;
            for (left, right) in a.tracks.recs_mut().iter_mut().zip(b.tracks.recs_mut()) {
                let ids = bp.ends.iter().find(|r| r.0 == left.key).map_or_else(
                    || BlueprintNode::fresh_ends(&mut next), |r| r.1);
                left.end[1] = ids[0];
                right.end[0] = ids[1];
                if linked {
                    left.join[1] = Join::Link;
                    right.join[0] = Join::Link;
                }
            }
        }
        Ok((node, a, b, s))
    }

    /// The nearest blueprint node past `s` on piece `e`, towards end b when `fwd`, and its chainage: a junction to
    /// whatever walks or lays along `e`, though the piece runs on whole through it.
    pub(crate) fn next_blueprint_node(&self, e: u32, s: f64, fwd: bool) -> Option<(u32, f64)> {
        let mut nodes = self.edge_recs[e as usize].blueprint_nodes().iter().map(|b| (b.node, b.chainage()));
        if fwd { nodes.find(|b| b.1 > s) } else { nodes.rfind(|b| b.1 < s) }
    }

    /// Ids for the ends a cut of piece `e` makes, its own from here on: an edit counting on from `next_end` does so after its cuts.
    pub(crate) fn cut_ends(&mut self, e: u32) -> CutEnds {
        let next = &mut self.next_end;
        self.edge_recs[e as usize].recs().iter().map(|r| (r.key, BlueprintNode::fresh_ends(next))).collect()
    }

    /// The `node`, `new_edge` and `ends` of an `Op::Split` of piece `e` at `s`, at the blueprint node there or a fresh one.
    /// What it allocated goes on `nodes` and `edges`.
    pub(crate) fn plan_cut(&mut self, e: u32, s: f64, nodes: &mut Vec<u32>, edges: &mut Vec<u32>) -> (u32, u32, CutEnds) {
        let planned = self.edge_recs[e as usize].blueprint_nodes().iter().find(|b| b.chainage() == s).map(|b| b.node);
        let (node, ends) = match planned {
            Some(node) => (node, vec![]),
            None => {
                nodes.push(self.alloc_node());
                // While an old save's joins are converted, a cut's ends have no ids: Auto joins none of the passing
                // tracks laid between them beside a pair already stored, and the load's mends need those old joins.
                (nodes[nodes.len() - 1], if self.conns_old { vec![] } else { self.cut_ends(e) })
            }
        };
        let new_edge = self.alloc_edge();
        edges.push(new_edge);
        (node, new_edge, ends)
    }

    /// The cut of piece `edge` at `s` as an op, with its node and its new piece.
    #[cfg(test)]
    pub(crate) fn split_op(&mut self, edge: u32, s: f64) -> (u32, u32, crate::track::world::Op) {
        let (node, new_edge, ends) = self.plan_cut(edge, s, &mut vec![], &mut vec![]);
        (node, new_edge, crate::track::world::Op::Split { edge, s, node, new_edge, ends })
    }
}
