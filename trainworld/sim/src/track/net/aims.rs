//! The least time left to the end of a round trip, hop by hop: what aims `cycle::Pass`'s search, and the least a whole
//! cycle can cost.

use super::*;
use crate::track::compile::TrackId;
use crate::track::net::validate::Lends;
use crate::track::vias::TrackSpot;

pub(super) type StopNodes = [u32; 2];
/// A node, and what is left from it for a train arriving by each side, s.
type Seed = (u32, [f64; 2]);

/// Leaves room for a cycle to sum its times in another order than the estimate of them.
pub(super) const AIM_SLACK: f64 = 1.0 - 1e-9;

pub(super) fn distance_to(net: &Network, n: u32, [a, b]: StopNodes) -> f64 {
    let d = net.passage_m(n, a);
    if a == b { d } else { d.min(net.passage_m(n, b)) }
}

/// The least time to the end of the round trip for a train arriving at a node by a side: over track taken either way,
/// each change of ends costing `turn`. A search backward from the next stop or waypoint, carried on only as far as each
/// question needs, towards `from`.
pub(super) struct SideTable {
    from: StopNodes,
    turn: f64,
    pub(super) v_top: f64,
    max_seed: f64,
    /// Each state's time, and whether it is finished. One still waiting can be too dear, so only finished ones may be read.
    best: HashMap<(u32, u8), (f64, bool)>,
    open: BinaryHeap<std::cmp::Reverse<(u64, u32, u8, u64)>>,
}

impl SideTable {
    fn new(net: &Network, from: StopNodes, to: &[Seed], turn: f64, v_top: f64) -> Self {
        let mut t = SideTable { from, turn, v_top, max_seed: 0.0, best: HashMap::new(), open: BinaryHeap::new() };
        for &(n, by_side) in to {
            for (s, time) in by_side.into_iter().enumerate() {
                t.max_seed = t.max_seed.max(time);
                t.push(net, (n, s as u8), time);
            }
        }
        t
    }

    fn push(&mut self, net: &Network, at: (u32, u8), time: f64) {
        if !time.is_finite() {
            return;
        }
        let old = self.best.entry(at).or_insert((f64::INFINITY, false));
        if time < old.0 && !old.1 {
            old.0 = time;
            let f = time + distance_to(net, at.0, self.from) / self.v_top;
            // Nonnegative seconds sort in bit order.
            self.open.push(std::cmp::Reverse((f.to_bits(), at.0, at.1, time.to_bits())));
        }
    }

    fn time(&mut self, net: &Network, want: (u32, u8)) -> f64 {
        self.time_over(net, want, |_| true)
    }

    /// Removing the largest charge for the way on leaves a lower bound even for a different arrival side.
    pub(super) fn hop_floor(&mut self, net: &Network) -> f64 {
        if !self.max_seed.is_finite() {
            return 0.0;
        }
        self.from_time(net, |_| true) - self.max_seed
    }

    /// The shared estimate may use shortcuts this line cannot take and carries costs beyond the stop.
    pub(super) fn direct_s(&self, net: &Network, to: StopNodes, allows: impl Fn(u32) -> bool) -> f64 {
        let mut table = Self::new(net, self.from, &to.map(|n| (n, [0.0; 2])), self.turn, self.v_top);
        table.from_time(net, allows)
    }

    fn from_time(&mut self, net: &Network, allows: impl Fn(u32) -> bool) -> f64 {
        self.from.into_iter().flat_map(|n| [(n, 0), (n, 1)])
            .map(|at| self.time_over(net, at, &allows)).fold(f64::INFINITY, f64::min)
    }

    fn time_over(&mut self, net: &Network, want: (u32, u8), allows: impl Fn(u32) -> bool) -> f64 {
        if let Some(&(t, true)) = self.best.get(&want) {
            return t;
        }
        while let Some(std::cmp::Reverse((_, n, side, bits))) = self.open.pop() {
            let at = (n, side);
            let time = f64::from_bits(bits);
            if self.best[&at] != (time, false) {
                continue;
            }
            self.best.insert(at, (time, true));
            let mut steps = vec![];
            net.undirected_steps(n, |p, t| {
                if net.leave_side(p).is_none_or(|x| x == side) && allows(path_edge(p)) {
                    steps.push((net.path_nodes(p).1, net.arrive_side(p), t));
                }
            });
            for (m, left_by, t) in steps {
                for s in 0..2u8 {
                    let turn = if left_by == Some(s) { self.turn } else { 0.0 };
                    self.push(net, (m, s), time + t + turn);
                }
            }
            if at == want {
                return time;
            }
        }
        f64::INFINITY
    }

    pub(super) fn arriving(&mut self, net: &Network, p: PathEntry) -> f64 {
        let n = net.path_nodes(p).1;
        match net.arrive_side(p) {
            Some(s) => self.time(net, (n, s)),
            None => self.time(net, (n, 0)).min(self.time(net, (n, 1))),
        }
    }

    /// The least time on for a train leaving `n` by each side.
    fn leaving(&mut self, net: &Network, n: u32) -> [f64; 2] {
        let mut steps = vec![];
        net.undirected_steps(n, |p, t| steps.push((p, t)));
        let mut best = [f64::INFINITY; 2];
        for (p, t) in steps {
            let time = t + self.arriving(net, p);
            for (s, b) in best.iter_mut().enumerate() {
                if net.leave_side(p).is_none_or(|x| x as usize == s) {
                    *b = b.min(time);
                }
            }
        }
        best
    }
}

/// A hop's table, and what the rest of the round trip costs on top of what it holds.
pub(super) type HopAim = (Rc<RefCell<SideTable>>, f64);
type TableKey = (StopNodes, Vec<(u32, [u64; 2])>, u64);

/// A node, a waypoint's piece and the bits of its place on it, whether the line may use tram track, and its train type.
type SpotWalk = (u32, u32, u32, bool, u8);

/// What searches on one unchanged network share: hop tables, the lines at each station's platforms, built parts, and the side
/// trains leave a station by towards a waypoint.
pub struct HopBounds {
    v_top: [f64; crate::track::params::TRACK_KINDS],
    tables: HashMap<TableKey, Rc<RefCell<SideTable>>>,
    plats: HashMap<u32, Rc<PlatUses>>,
    built_parts: HashMap<Vec<u32>, Vec<std::collections::HashSet<u32>>>,
    spot_sides: HashMap<SpotWalk, Option<u8>>,
}

thread_local! {
    static SCOPED_BOUNDS: RefCell<Option<(usize, HopBounds)>> = const { RefCell::new(None) };
}

impl HopBounds {
    fn new(net: &Network) -> Self {
        // R109 keeps a search in its join group, even when another group has much faster track.
        let mut v_top = [TrackKind::Regular.v_cap(); crate::track::params::TRACK_KINDS];
        for kind in &net.edge_kind {
            let top = &mut v_top[kind.spec().join_group as usize];
            *top = top.max(kind.v_cap());
        }
        Self { v_top, tables: HashMap::new(), plats: HashMap::new(), built_parts: HashMap::new(), spot_sides: HashMap::new() }
    }

    fn table(&mut self, net: &Network, from: StopNodes, to: &[Seed], turn: f64) -> Rc<RefCell<SideTable>> {
        let key = (from, to.iter().map(|&(n, s)| (n, s.map(f64::to_bits))).collect(), turn.to_bits());
        Rc::clone(self.tables.entry(key).or_insert_with(|| {
            // The backward search can visit any seed's group, even when the origin is disconnected.
            let top = to.iter().map(|&(n, _)| self.v_top[net.node_kind(n).spec().join_group as usize])
                .fold(TrackKind::Regular.v_cap(), f64::max);
            Rc::new(RefCell::new(SideTable::new(net, from, to, turn, top)))
        }))
    }

    /// The lines at the platforms of every station where `layers` leave a platform to choose, stand-ins included.
    pub(super) fn plats_of(&mut self, net: &Network, layers: &[Layer]) -> HashMap<u32, Rc<PlatUses>> {
        let mut nodes: Vec<u32> = layers.iter().filter_map(|l| match l {
            Layer::Stop { stand, .. } if !stand.fixed() => Some([stand.node, stand.serves]),
            _ => None,
        }).flatten().collect();
        nodes.sort_unstable();
        nodes.dedup();
        let missing: Vec<u32> = nodes.iter().copied().filter(|n| !self.plats.contains_key(n)).collect();
        self.plats.extend(net.plat_uses(&missing).into_iter().map(|(n, uses)| (n, Rc::new(uses))));
        nodes.into_iter().map(|n| (n, Rc::clone(&self.plats[&n]))).collect()
    }

    /// The connected part of built rail/tram track (plus `own` crossovers) holding piece `seed`, walked once and kept.
    pub(in crate::track::net) fn built_part(&mut self, net: &Network, seed: u32, own: &[u32]) -> Option<&std::collections::HashSet<u32>> {
        if !net.piece_built(seed, own) {
            return None;
        }
        let parts = self.built_parts.entry(own.to_vec()).or_default();
        if let Some(idx) = parts.iter().position(|p| p.contains(&seed)) {
            return Some(&parts[idx]);
        }
        let (part, _) = net.walk_pieces([seed], |e| net.piece_built(e, own), |_| false);
        parts.push(part);
        parts.last()
    }

    /// Share one `HopBounds` cache across every cycle search and floor check on `net` during `f`. A scope inside another
    /// on the same network keeps the outer one's, and a hover that goes on after a pause keeps its own.
    pub fn scoped<R>(net: &Network, f: impl FnOnce() -> R) -> R {
        let key = net as *const Network as usize;
        if SCOPED_BOUNDS.with(|cell| cell.borrow().as_ref().is_some_and(|(k, _)| *k == key)) {
            return f();
        }
        let own = net.hover.bounds_left().unwrap_or_else(|| HopBounds::new(net));
        let prev = SCOPED_BOUNDS.with(|cell| cell.borrow_mut().replace((key, own)));
        struct Guard<'a>(&'a Network, Option<(usize, HopBounds)>);
        impl Drop for Guard<'_> {
            fn drop(&mut self) {
                let own = SCOPED_BOUNDS.with(|cell| std::mem::replace(&mut *cell.borrow_mut(), self.1.take()));
                if let Some((_, bounds)) = own {
                    self.0.hover.leave_bounds(bounds);
                }
            }
        }
        let _g = Guard(net, prev);
        f()
    }

    /// What `walk` finds for `key`, walked once in a scope. Outside one it is walked each time: a `HopBounds` of its own would
    /// read every piece of the network.
    pub(in crate::track) fn spot_side(net: &Network, key: SpotWalk, walk: impl FnOnce() -> Option<u8>) -> Option<u8> {
        let scope = net as *const Network as usize;
        let held = SCOPED_BOUNDS.with(|cell| cell.borrow().as_ref().filter(|x| x.0 == scope).map(|x| x.1.spot_sides.get(&key).copied()));
        if let Some(Some(side)) = held {
            return side;
        }
        let side = walk();
        if held.is_some() {
            SCOPED_BOUNDS.with(|cell| cell.borrow_mut().iter_mut().for_each(|x| _ = x.1.spot_sides.insert(key, side)));
        }
        side
    }

    pub(in crate::track::net) fn with<R>(net: &Network, f: impl FnOnce(&mut HopBounds) -> R) -> R {
        let key = net as *const Network as usize;
        SCOPED_BOUNDS.with(|cell| {
            if let Ok(mut slot) = cell.try_borrow_mut() {
                if let Some((k, ref mut bounds)) = *slot {
                    if k == key {
                        return f(bounds);
                    }
                }
            }
            f(&mut HopBounds::new(net))
        })
    }

}

/// What one search covers (`trips`): its layers, and the least time left from each.
pub(super) struct Trip {
    pub layers: Vec<Layer>,
    /// The layer of run 0's last stop: the open line's far end, or the lap's own close.
    pub k0: usize,
    pub lends: Vec<u8>,
    pub aims: Vec<HopAim>,
    /// The least the whole trip costs, s.
    pub floor: f64,
}

impl Trip {
    /// `c` is an open line's two runs, or one lap of a loop line (`one_way`) as a circle or a balloon. None where it
    /// doesn't close or some hop has no way at all. `prefs`: `append_layers`.
    pub(super) fn new(net: &Network, c: &CycleRuns, prefs: bool, circle: bool, bounds: &mut HopBounds) -> Option<Trip> {
        let (mut layers, mut laps) = (vec![], vec![]);
        for r in 0..if c.one_way { 1 } else { 2 } {
            append_layers(net, c, r, prefs, circle, &mut layers);
            laps.push(layers.len().checked_sub(1)?);
        }
        let first = *c.runs[0].first()?;
        if !matches!(layers.last(), Some(&Layer::Stop { stand: Stand { node, serves, .. }, .. }) if node == first || serves == first) || !net.node_ok(first) {
            return None;
        }
        let k0 = laps[0];
        let kind = if circle { LoopKind::Circle } else if c.one_way { LoopKind::Balloon } else { LoopKind::None };
        let lends = stretch_lends(net, c, &layers, &laps, kind);
        let (aims, floor) = build_aims(net, c, &layers, k0, circle, &lends, bounds)?;
        Some(Trip { layers, k0, lends, aims, floor })
    }
}

/// What the run ends beside each layer's stretch lend it.
fn stretch_lends(net: &Network, c: &CycleRuns, layers: &[Layer], laps: &[usize], kind: LoopKind) -> Vec<u8> {
    let mut lends = Vec::with_capacity(layers.len());
    for (r, &last) in laps.iter().enumerate() {
        let ends = Lends::new(net, c.runs[r], kind);
        let mut next = 1;
        while lends.len() <= last {
            let stop = matches!(layers[lends.len()], Layer::Stop { .. });
            lends.push(ends.stretch(next));
            next += usize::from(stop);
        }
    }
    lends
}

/// Whether a turn on a stretch may be a run end's: on the first of a run, whose end already stood its turnaround, or
/// beside an end that can't turn and lends its own. `prev` is the layer of the stop the stretch leaves, None for the
/// cycle's first.
pub(super) fn end_turns(prev: Option<usize>, k0: usize, circle: bool, lends: u8) -> bool {
    prev.is_none_or(|k| !circle && k == k0) || lends != 0
}

/// Each layer's `HopAim`, and the least a whole cycle costs. None where some hop has no way at all.
///
/// A train passes a waypoint on an entry of its piece, which ends at a node on that piece (`nodes_on`), so the way there and
/// on from the best of those nodes is never dearer than the train's. Every node on it counts, not only its two ends: a
/// train can stop, turn or branch off partway along it.
fn build_aims(net: &Network, c: &CycleRuns, layers: &[Layer], k0: usize, circle: bool, lends: &[u8], bounds: &mut HopBounds) -> Option<(Vec<HopAim>, f64)> {
    let first = *c.runs[0].first()?;
    let stops: Vec<(usize, StopNodes)> = layers.iter().enumerate().filter_map(|(k, l)| match l {
        Layer::Stop { stand, .. } => Some((k, [stand.node, stand.serves])),
        Layer::Via(_) => None,
    }).collect();
    let mut aims: Vec<Option<HopAim>> = vec![None; layers.len()];
    let least_of = |seeds: &[[f64; 2]; 2]| Some(seeds.iter().flatten().copied().fold(f64::INFINITY, f64::min)).filter(|x| x.is_finite());
    let mut seeds = [[0.0f64; 2]; 2];
    for (j, &(k, to)) in stops.iter().enumerate().rev() {
        let end = !circle && (k == k0 || k == layers.len() - 1);
        if end {
            seeds = seeds.map(|s| [s[0].min(s[1]); 2]);
        }
        let least = least_of(&seeds)?;
        let (from, hop0) = if j == 0 { ([first; 2], 0) } else { (stops[j - 1].1, stops[j - 1].0 + 1) };
        let prev = (j > 0).then(|| stops[j - 1].0);
        let turn = if end_turns(prev, k0, circle, lends[k]) { 0.0 } else { c.turn_s.change_ends(false) };
        // Rounded down, so that hops with the same way on share a table.
        let rel = seeds.map(|s| s.map(|x| if x.is_finite() { ((x - least) * 1e6).floor() / 1e6 } else { x }));
        let base = least + if end { c.turn_s.terminus_s } else { 0.0 };
        let mut to: Vec<Seed> = to.into_iter().zip(rel).collect();
        for at in (hop0 + 1..=k).rev() {
            let Layer::Via((e, ..)) = layers[at - 1] else { unreachable!() };
            let table = bounds.table(net, [net.edge_a[e as usize], net.edge_b[e as usize]], &to, turn);
            let on: Vec<Seed> = net.nodes_on(e).map(|n| (n, [0, 1].map(|s| table.borrow_mut().time(net, (n, s))))).collect();
            aims[at] = Some((table, base));
            // (a waypoint on track joined to nothing is the search's to refuse, which says how far trains get)
            if on.iter().any(|x| x.1.iter().any(|t| t.is_finite())) {
                to = on;
            }
        }
        let table = bounds.table(net, from, &to, turn);
        let at_stop = c.turn_s.change_ends(true);
        seeds = from.map(|n| {
            let [a, b] = table.borrow_mut().leaving(net, n).map(|x| x + base);
            [b.min(a + at_stop), a.min(b + at_stop)]
        });
        aims[hop0] = Some((table, base));
    }
    let floor = least_of(&seeds)? * AIM_SLACK;
    Some((aims.into_iter().collect::<Option<Vec<_>>>()?, floor))
}

/// Where `least_hop_m` goes.
#[derive(Clone, Copy)]
pub(in crate::track) enum HopEnd {
    Node(u32),
    Spot(TrackSpot),
}

impl From<u32> for HopEnd {
    fn from(n: u32) -> Self { HopEnd::Node(n) }
}

impl Network {
    pub(in crate::track) fn hop_track_ok(&self, view: LineView, p: PathEntry) -> bool {
        self.entry_d(p).is_some() && !self.waits_on(view, p)
    }

    pub(in crate::track) fn hop_tracks<'a>(&'a self, view: LineView<'a>, p: PathEntry) -> impl Iterator<Item = PathEntry> + 'a {
        self.piece_tracks(path_edge(p))
            .map(move |t| with_field(self.track_entry(t, path_dir(p)), part_field(p)))
            .filter(move |&q| self.hop_track_ok(view, q))
    }

    /// Straight-line distance from node `from` to the end of a hop, m.
    pub(in crate::track) fn straight_m(&self, from: u32, to: HopEnd) -> f64 {
        match to {
            HopEnd::Node(n) => self.passage_m(from, n),
            HopEnd::Spot(v) => self.apart_m((self.node_x[from as usize], self.node_y[from as usize]), self.via_xy(&v)),
        }
    }

    /// How far along entry `p` the waypoint `v` is, m, on whichever of the piece's tracks. None where `p` doesn't pass it.
    fn metres_to(&self, p: PathEntry, v: &TrackSpot) -> Option<f64> {
        let (a, b) = self.path_window(p).filter(|_| path_edge(p) == v.piece)?;
        let s = (v.s as f64).min(self.edge_len[v.piece as usize]);
        (a <= s && s <= b).then(|| if path_dir(p) == 0 { s - a } else { b - s })
    }

    // Measure the track between stops independently of which tracks connect at each joint.
    pub(in crate::track) fn least_hop_m(&self, from: u32, to: impl Into<HopEnd>, tram: bool, view: LineView, limit: f64) -> Option<(f64, Vec<PathEntry>)> {
        use std::cmp::Reverse;
        let end = to.into();
        // (a waypoint is no node)
        let to = if let HopEnd::Node(n) = end { n } else { u32::MAX };
        let estimate = self.straight_m(from, end);
        if from == to || estimate >= limit {
            return None;
        }
        let mut best = HashMap::from([(from, (0.0, None::<PathEntry>))]);
        let mut open = BinaryHeap::from([Reverse((estimate.to_bits(), from, 0u64))]);
        while let Some(Reverse((_, n, bits))) = open.pop() {
            let metres = f64::from_bits(bits);
            if best[&n].0 != metres {
                continue;
            }
            if n == to {
                let mut path = vec![];
                let mut at = n;
                while let Some(p) = best[&at].1 {
                    path.push(p);
                    at = self.path_nodes(p).0;
                }
                path.reverse();
                return Some((metres, path));
            }
            self.undirected_steps(n, |p, _| {
                if self.edge_barred(path_edge(p), tram) {
                    return;
                }
                let Some(q) = self.hop_tracks(view, p).next() else { return };
                let on_it = if let HopEnd::Spot(v) = end { self.metres_to(q, &v) } else { None };
                let (m, cost) = on_it.map_or_else(|| (self.path_nodes(q).1, metres + self.entry_len(q)), |part| (to, metres + part));
                if best.get(&m).is_some_and(|b| b.0 <= cost) {
                    return;
                }
                let f = cost + if m == to { 0.0 } else { self.straight_m(m, end) };
                if f < limit {
                    best.insert(m, (cost, Some(q)));
                    open.push(Reverse((f.to_bits(), m, cost.to_bits())));
                }
            });
        }
        None
    }

    /// Every node an entry of piece `e` can end at.
    fn nodes_on(&self, e: u32) -> impl Iterator<Item = u32> + '_ {
        self.piece_nodes(e).chain(self.stops_cut_on(e))
    }

    /// Every step off node `n` on some track, whichever way its trains run, with its time on its piece's fastest track. All
    /// of a piece's tracks share its cuts. Even a wrong-way stub leg must be possible here.
    pub(super) fn undirected_steps(&self, n: u32, mut visit: impl FnMut(PathEntry, f64)) {
        let alike = self.ordinary_time.is_empty();
        let mut step = |e, k, dir, start| {
            let fastest = |&t: &TrackId| alike || !self.edge_hsr(e) || self.track_kind(e, self.track(t).key).is_hsr();
            let Some(t) = self.piece_tracks(e).find(fastest) else { return };
            let mut span = [0; 2];
            span[dir as usize] = start;
            for p in self.windows_ahead(with_span(with_part(self.track_entry(t, dir), k), span)) {
                if let Some(d) = self.d_of(t, part_field(p)) {
                    visit(p, self.d_time(d));
                }
            }
        };
        for &port in self.node_ports[n as usize].ends() {
            let e = port >> 1;
            step(e, self.enter_part(e, port & 1), port & 1, 0);
        }
        if let Some((e, k)) = self.cut_at(n) {
            step(e, k, 1, 0);
            step(e, k + 1, 0, 0);
        }
        if let Some((e, ix, b)) = self.blueprint_host(n) {
            let k = self.blueprint_part(e, b.chainage());
            step(e, k, 0, ix);
            step(e, k, 1, ix);
        }
    }
    /// Never more than a line's cycle costs, s, on existing track or over new crossovers (`build_aims`): the sum over its
    /// trips, a loop's laps both of the cheaper kind it may run. None where some stop can't be reached.
    pub fn cycle_floor(&self, c: &CycleRuns) -> Option<f64> {
        HopBounds::with(self, |bounds| self.cycle_floor_in(c, bounds))
    }

    pub(super) fn cycle_floor_in(&self, c: &CycleRuns, bounds: &mut HopBounds) -> Option<f64> {
        let (trips, kinds) = trips(c);
        kinds.iter()
            .filter_map(|&circle| trips.iter().map(|t| Trip::new(self, t, false, circle, bounds).map(|t| t.floor)).sum::<Option<f64>>())
            .min_by(f64::total_cmp)
    }

    /// `cycle_floor` for line `line` running `order` out and back with the stop `new` put in, before its runs are filled
    /// in: the least of the ways its runs may make that stop. Another stop between the ends counts only where `both_ways`
    /// says both runs make it at its own station. None for a loop, whose floor needs its runs (`Placed::floor`).
    pub fn order_floor(&self, line: u32, order: &[u32], both_ways: impl Fn(u32) -> bool, new: &NewStop) -> Option<f64> {
        if order.len() < 2 || stops_closed(order) {
            return None;
        }
        let last = order.len() - 1;
        let at_end = [[Some(RunStop::auto(new.station)); 2]];
        let ways = if [order[0], order[last]].contains(&new.station) { &at_end[..] } else { &new.ways };
        let pick = self.line_pick[line as usize];
        let had = crate::track::runs::all_nodes(self.line_runs(line));
        ways.iter().filter_map(|way| {
            let run = |r: usize| -> Vec<RunStop> {
                order.iter().enumerate().filter_map(|(i, &s)| {
                    if s == new.station {
                        return way[r];
                    }
                    let counts = i == 0 || i == last || (both_ways(s) && !(self.node_ok(s) && self.way_limited(s)));
                    counts.then(|| RunStop::auto(s))
                }).collect()
            };
            let (out, mut back) = (run(0), run(1));
            back.reverse();
            let [out_at, back_at] = [&out, &back].map(|run| run.iter().map(|s| s.node).collect::<Vec<_>>());
            let stops = [order, &[&had[..], &out_at, &back_at].concat()];
            let kind = self.run_type(stops, pick);
            self.cycle_floor(&CycleRuns {
                runs: [&out_at, &back_at], motion: kind.spec().motion(), vias: [&[], &[]], one_way: false, tram: kind == TrainType::Tram,
                line: Some(line), turn_s: self.stands_on(line, stops).into(),
                exact: [&out, &back], lap: LapMode::Either, no_partway: false, is_exact: false, view: View::Planned, own: [&[], &[]],
            })
        }).min_by(f64::total_cmp)
    }
}

/// A station being put on a line, before its runs are filled in.
pub struct NewStop {
    pub station: u32,
    /// Every way the runs may make it between two other stops: where each one stops for it (None: it may pass).
    pub ways: Vec<[Option<RunStop>; 2]>,
}
