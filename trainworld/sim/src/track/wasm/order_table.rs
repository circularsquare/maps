//! Estimates for ranking stop orders only. R21 still prices the complete runs on the router.

use super::platforms::RouteMemo;
use super::slot_price::Price;
use super::{LineData, Network, PathEntry, TrackApi, TrackWorld, TrainType, XO_TIE_S};
use crate::track::runs::{autofill_in, exact_closed, one_way_by_track, reversed_order, PathHint, Runs};
use crate::track::net::{path_edge, with_part, Circuit, LineView, RouteCost, TurnCosts, View};
use crate::track::runs::{stand_at, RunStop};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};

const NEAREST: usize = 8;
type Heading = (u32, u8);
type Hop = (Heading, Heading, bool);

// A run end that carries straight on can spend its turnaround at the first bare end.
// Until then the two prices share the same path.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum Reversal { NoneYet, Included, Paid }

pub(in crate::track) struct HopTable {
    // (a line edit keeps the table, so the line's own crossovers may have changed under it)
    key: (u32, bool, TurnCosts, View, Vec<u32>),
    stations: HashSet<u32>,
    times: HashMap<Hop, RouteCost>,
    turns: HashMap<Heading, bool>,
    misses: HashMap<Hop, f64>,
    #[cfg(test)]
    pub(super) searches: usize,
}

// The same physical parts in either direction, including both sides of an anchor. A reversed
// search walks predecessors of legal entries. Flipping their direction would lose one-way track.
fn entries(net: &Network, n: u32, incoming: bool, tram: bool) -> Vec<PathEntry> {
    let mut result = Vec::new();
    let mut add = |e, part, outward| {
        if net.edge_barred(e, tram) { return; }
        for track in net.piece_tracks(e) {
            let p = with_part(net.track_entry(track, outward ^ u32::from(incoming)), part);
            if net.entry_d(p).is_some() { result.push(p); }
        }
    };
    if let Some((e, k)) = net.cut_at(n) {
        add(e, k, 1);
        add(e, k + 1, 0);
    } else {
        for &c in net.node_ports[n as usize].ends() {
            add(c >> 1, net.enter_part(c >> 1, c & 1), c & 1);
        }
    }
    result
}

fn heading(net: &Network, p: PathEntry, incoming: bool) -> Option<Heading> {
    let (a, b) = net.path_nodes(p);
    if incoming {
        let (_, side, _) = stand_at(net, &RunStop::auto(b).stand(), p)?;
        Some((b, side))
    } else {
        Some((a, 1 - net.leave_side(p)?))
    }
}

impl HopTable {
    #[cfg(test)]
    pub(super) fn prepare<'a>(w: &'a mut TrackWorld, line: u32, stops: &[u32], limit: f64) -> &'a mut Self {
        Self::prepare_with(w, line, stops, limit, w.net.stands_on(line, [stops, &[]]).into(), View::Planned.with_pick(TrainType::Train))
    }

    fn prepare_with<'a>(w: &'a mut TrackWorld, line: u32, stops: &[u32], limit: f64, turns: TurnCosts, view: LineView) -> &'a mut Self {
        let net = &w.net;
        let pick = if net.line_ok(line) { net.line_pick[line as usize] } else { view.pick };
        let tram = net.run_type([stops, &[]], pick) == TrainType::Tram;
        let key = (line, tram, turns, view.view, view.own.concat());
        if w.order_table.as_ref().is_none_or(|t| t.key != key) {
            w.order_table = Some(Box::new(Self {
                key, stations: HashSet::new(), times: HashMap::new(), turns: HashMap::new(),
                misses: HashMap::new(),
                #[cfg(test)]
                searches: 0,
            }));
        }
        let table = w.order_table.as_deref_mut().unwrap();
        let warm = !table.stations.is_empty();
        let stations = stops.iter().copied().collect::<HashSet<_>>();
        for &n in stops {
            if table.stations.contains(&n) { continue; }
            for p in entries(net, n, true, tram) {
                let Some(h) = heading(net, p, true) else { continue };
                let ok = |q| !net.edge_barred(path_edge(q), tram) && net.entry_d(q).is_some();
                let (mut has_turn, mut has_past) = (false, false);
                let mut turn = |q, past| if ok(q) {
                    if past || net.waits_on(view, q) { has_past = true; } else { has_turn = true; }
                };
                for (q, _) in net.turns_from(p) { turn(q, false); }
                for (q, _, _, past) in net.stub_steps(p, Some(0.0)) {
                    if net.turns_back(p, q) { turn(q, past.in_way(view.view)); }
                }
                if has_turn {
                    table.turns.insert(h, false);
                } else if has_past {
                    table.turns.entry(h).or_insert(true);
                }
            }
            for side in 0..2 {
                table.search(net, (n, side), false, &stations, limit, Some(NEAREST));
                if warm || !net.line_ok(line) || !net.line_stops(line).contains(&n) {
                    table.search(net, (n, side), true, &stations, limit, Some(NEAREST));
                }
            }
        }
        table.stations = stations;
        table
    }

    pub(super) fn turn(&self, arrival: Heading, departure: u8, end: bool, auto: bool) -> RouteCost {
        let price = self.key.2;
        let stand = if end { price.terminus_s } else { 0.0 };
        if arrival.1 == departure { return RouteCost::new(false, stand); }
        let base = if end { stand } else { price.change_ends(true) };
        match self.turns.get(&arrival) {
            Some(&false) => RouteCost::new(false, base),
            _ if auto => RouteCost::new(false, XO_TIE_S + base),
            Some(&true) => RouteCost::new(true, base),
            None => RouteCost::INF,
        }
    }

    pub(super) fn hop(&mut self, net: &Network, from: Heading, to: Heading, fresh: bool, limit: f64) -> RouteCost {
        let pair = (from, to, fresh);
        let need = self.times.get(&pair).is_none_or(|c| c.past);
        if need && self.misses.get(&pair).is_none_or(|&old| old < limit) {
            let stops = std::mem::take(&mut self.stations);
            self.search(net, from, false, &stops, limit, None);
            self.stations = stops;
        }
        self.times.get(&pair).copied().filter(|c| c.secs <= limit).unwrap_or(RouteCost::INF)
    }

    fn search(&mut self, net: &Network, start: Heading, reverse: bool, stops: &HashSet<u32>, limit: f64, cap: Option<usize>) {
        use Reversal::*;
        let others = stops.len() - usize::from(stops.contains(&start.0));
        if others == 0 { return; }
        let cap = cap.map(|c| c.min(others));
        #[cfg(test)]
        { self.searches += 1; }
        let tram = self.key.1;
        let view = LineView { view: self.key.3, pick: TrainType::Train, own: [&self.key.4, &[]] };
        let waits = |p| net.waits_on(view, p);
        let mut queue = BinaryHeap::new();
        let mut seen = HashSet::new();
        let mut reached = HashSet::new();
        let mut capped = false;
        // Positive seconds have the same order as their bits; non-past states always pop before past states.
        for p in entries(net, start.0, reverse, tram) {
            if heading(net, p, reverse) == Some(start) {
                queue.push(Reverse((waits(p), net.entry_time(p).to_bits(), p, NoneYet)));
            }
        }
        while let Some(Reverse((past, bits, p, turned))) = queue.pop() {
            let time = f64::from_bits(bits);
            if time > limit { continue; }
            if !seen.insert((p, turned)) { continue; }
            let (a, b) = net.path_nodes(p);
            let n = if reverse { a } else { b };
            if n != start.0 && stops.contains(&n) {
                if let Some(h) = heading(net, p, !reverse) {
                    let (from, to) = if reverse { (h, start) } else { (start, h) };
                    let cost = RouteCost::new(past, time);
                    let mut put = |pair| {
                        self.times.entry(pair).and_modify(|e| *e = e.min(cost)).or_insert(cost);
                    };
                    if turned != Paid { put((from, to, true)); }
                    if turned != Included { put((from, to, false)); }
                    reached.insert(n);
                    if cap.is_some_and(|c| reached.len() >= c) {
                        capped = true;
                        break;
                    }
                }
            }
            let turn = net.turn_end(n).then_some(self.key.2.change_ends(false));
            let mut push = |q, extra: f64, rev, step_past: bool| {
                if net.edge_barred(path_edge(q), tram) || net.entry_d(q).is_none() { return; }
                let run = time + net.entry_time(q);
                let next_past = past || step_past || waits(q);
                let mut offer = |state, next: f64| {
                    if next <= limit && !seen.contains(&(q, state)) { queue.push(Reverse((next_past, next.to_bits(), q, state))); }
                };
                if rev && turned == NoneYet {
                    offer(Included, run);
                    offer(Paid, run + extra);
                } else {
                    offer(turned, run + extra);
                }
            };
            let mut successors = |prev, only: Option<PathEntry>| {
                let mut step = |q, cost, rev, step_past| {
                    if only.is_none_or(|wanted| wanted == q) {
                        push(if reverse { prev } else { q }, cost, rev, step_past);
                    }
                };
                for (q, _) in net.moves_from(prev) { step(q, 0.0, false, false); }
                if let Some(cost) = turn {
                    for (q, _) in net.turns_from(prev) { step(q, cost, true, false); }
                }
                for (q, _, cost, step_past) in net.stub_steps(prev, turn) {
                    step(q, cost, net.turns_back(prev, q), step_past.in_way(view.view));
                }
            };
            if reverse {
                for prev in entries(net, n, true, tram) { successors(prev, Some(p)); }
            } else {
                successors(p, None);
            }
        }
        if !capped {
            // A search that stopped short of its cap ran out to the radius or ran dry; record every unreached pair as a miss.
            for &n in stops {
                for side in 0..2 {
                    let (from, to) = if reverse { ((n, side), start) } else { (start, (n, side)) };
                    for f in [false, true] {
                        let pair = (from, to, f);
                        if self.times.get(&pair).is_none_or(|c| c.past) {
                            self.misses.entry(pair).and_modify(|x| *x = x.max(limit)).or_insert(limit);
                        }
                    }
                }
            }
        }
    }
}


#[cfg(test)]
thread_local! {
    static ORDER: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    pub(super) static PRICED: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    pub(super) static WIDE: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(super) fn with_order<T>(enabled: bool, f: impl FnOnce() -> T) -> T {
    let old = ORDER.replace(enabled);
    let result = f();
    ORDER.set(old);
    result
}

const INF: f64 = f64::INFINITY;
const EPS: f64 = 0.001;
type Matrix = [[RouteCost; 2]; 2];

struct Station {
    id: u32,
    pin: [Option<u8>; 2],
    only: Option<usize>,
    limited: bool,
}

// Station indices stay local to this edit. The inner loop reuses the same two-by-two
// heading transitions across thousands of neighbouring orders.
struct Solve<'a> {
    net: &'a Network,
    table: &'a mut HopTable,
    stations: Vec<Station>,
    outward: Vec<usize>,
    positions: Vec<usize>,
    near: Vec<Vec<usize>>,
    distance: Vec<Vec<f64>>,
    steps: Vec<Option<[Matrix; 2]>>,
    limit: f64,
    auto: bool,
}

impl Solve<'_> {
    fn step(&mut self, a: usize, b: usize, end: bool) -> Matrix {
        let key = a * self.stations.len() + b;
        if let Some(m) = self.steps[key] { return m[end as usize]; }
        let (x, y) = (self.stations[a].id, self.stations[b].id);
        let mut m = [[[RouteCost::INF; 2]; 2]; 2];
        for leave in 0..2 {
            for arrive in 0..2 {
                let from = (x, leave);
                let to = (y, arrive);
                let normal = self.table.hop(self.net, from, to, false, self.limit);
                let fresh = self.table.hop(self.net, from, to, true, self.limit);
                for side in 0..2 {
                    for end in [false, true] {
                        let hop = if end && side == leave { fresh } else { normal };
                        let cell = &mut m[end as usize][side as usize][arrive as usize];
                        *cell = cell.min(hop + self.table.turn((x, side), leave, end, self.auto));
                    }
                }
            }
        }
        self.steps[key] = Some(m);
        m[end as usize]
    }

    fn cost(&mut self, order: &[usize]) -> RouteCost {
        let last = order.len() - 1;
        if [order[0], order[last]].iter().any(|&i| self.stations[i].only.is_some()) { return RouteCost::INF; }
        let flip = if self.outward.is_empty() {
            0
        } else {
            for (j, &i) in order.iter().enumerate() { self.positions[i] = j; }
            usize::from(reversed_order(self.outward.iter().map(|&i| self.positions[i])))
        };
        let mut visits = Vec::with_capacity(order.len() * 2);
        let mut back = Vec::with_capacity(order.len());
        visits.push((order[0], 1, true));
        for j in 1..last {
            let i = order[j];
            let st = &self.stations[i];
            let only = st.only.map(|r| r ^ flip).or_else(|| {
                if !st.limited { return None; }
                if st.pin[1 ^ flip].is_some() { return Some(1); }
                if st.pin[flip].is_some() { return Some(0); }
                let extra = |a: usize, b: usize| {
                    let d = &self.distance;
                    d[a][i] + d[i][b] - d[a][b]
                };
                let next = order[j + 1];
                let prev = back.last().map_or(order[0], |&(k, _, _)| k);
                Some(usize::from(extra(next, prev) < extra(visits.last().unwrap().0, next)))
            });
            if only != Some(1) { visits.push((i, 0, false)); }
            if only != Some(0) { back.push((i, 1, false)); }
        }
        visits.push((order[last], 0, true));
        visits.extend(back.into_iter().rev());
        // Track both possible arrivals at the first terminus so the return must close on it.
        let mut costs = [[RouteCost::new(false, 0.0), RouteCost::INF], [RouteCost::INF, RouteCost::new(false, 0.0)]];
        for j in 0..visits.len() {
            let (a, run, end) = visits[j];
            let b = visits[(j + 1) % visits.len()].0;
            let step = self.step(a, b, end);
            for c in &mut costs {
                if let Some(side) = self.stations[a].pin[run ^ flip] { c[1 - side as usize] = RouteCost::INF; }
                *c = [(c[0] + step[0][0]).min(c[1] + step[1][0]),
                      (c[0] + step[0][1]).min(c[1] + step[1][1])];
            }
        }
        costs[0][0].min(costs[1][1])
    }

    fn improve(&mut self, mut order: Vec<usize>, local: Option<&[usize]>) -> Vec<usize> {
        let mut best = self.cost(&order);
        loop {
            let mut winner = None;
            for i in 0..order.len() {
                for j in 0..order.len() {
                    if i == j { continue; }
                    let (a, b) = (order[i], order[j]);
                    if let Some(set) = local {
                        if !set.contains(&a) && !set.contains(&b) { continue; }
                    } else if !self.near[a].contains(&b) { continue; }
                    for reverse in [false, true] {
                        let mut trial = order.clone();
                        if reverse {
                            trial[i.min(j)..=i.max(j)].reverse();
                        } else {
                            trial.remove(i);
                            trial.insert(j, a);
                        }
                        #[cfg(test)]
                        if local.is_none() { WIDE.set(WIDE.get() + 1); }
                        let price = self.cost(&trial);
                        if price.better_than(best, EPS) {
                            best = price;
                            winner = Some(trial);
                        }
                    }
                }
            }
            let Some(next) = winner else { return order };
            order = next;
        }
    }

    fn solve_near(&mut self, changed: &[usize]) -> Vec<usize> {
        let mut local = changed.to_vec();
        for &i in changed { local.extend_from_slice(&self.near[i]); }
        self.improve((0..self.stations.len()).collect(), Some(&local))
    }

    fn greedy(&mut self) -> Vec<usize> {
        let n = self.stations.len();
        let mut parts: Vec<_> = (0..n).map(|i| vec![i]).collect();
        let mut owner: Vec<_> = (0..n).collect();
        let mut pairs = vec![];
        for a in 0..n {
            for b in 0..a {
                let (i, j) = if self.stations[a].id < self.stations[b].id { (a,b) } else { (b,a) };
                let cost = self.distance[i][j].min(self.distance[j][i]);
                pairs.push((cost.to_bits(), self.stations[i].id, self.stations[j].id, i, j));
            }
        }
        pairs.sort_unstable();
        let mut remaining = n;
        for missing in [true, false] {
            let mut long = vec![];
            for &(bits, x, y, i, j) in &pairs {
                let (a, b) = (owner[i], owner[j]);
                let end = |k: usize, v| parts[k].first() == Some(&v) || parts[k].last() == Some(&v);
                if a == b || !end(a, i) || !end(b, j) { continue; }
                if missing && bits == INF.to_bits() {
                    self.step(i, j, false);
                    self.step(j, i, false);
                    let price = [i*n+j, j*n+i].iter().flat_map(|&k| self.steps[k].unwrap()[0]).flatten().fold(RouteCost::INF, RouteCost::min);
                    long.push((price.secs.to_bits(), x, y, i, j));
                    continue;
                }
                if parts[a].last() != Some(&i) { parts[a].reverse(); }
                if parts[b].first() != Some(&j) { parts[b].reverse(); }
                for &v in &parts[b] { owner[v] = a; }
                let tail = std::mem::take(&mut parts[b]);
                parts[a].extend(tail);
                remaining -= 1;
                if remaining == 1 { break; }
            }
            long.sort_unstable();
            pairs = long;
        }
        std::mem::take(&mut parts[owner[0]])
    }

    fn axis(&self) -> Vec<usize> {
        let point = |i: usize| {
            let k = self.stations[i].id as usize;
            (self.net.node_x[k], self.net.node_y[k])
        };
        let mut order: Vec<_> = (0..self.stations.len()).collect();
        order.sort_by_key(|&i| self.stations[i].id);
        let mut axis = (0.0, 0.0);
        let mut far = 0.0;
        for &a in &order {
            for &b in &order {
                let (dx, dy) = (point(b).0 - point(a).0, point(b).1 - point(a).1);
                let length = dx * dx + dy * dy;
                if length > far { far = length; axis = (dx, dy); }
            }
        }
        let dot = |i| point(i).0 * axis.0 + point(i).1 * axis.1;
        order.sort_by(|&a, &b| dot(a).total_cmp(&dot(b)));
        order
    }

    fn solve_wide(&mut self, near: Vec<usize>) -> Vec<Vec<usize>> {
        let mut choices = vec![];
        for seed in [near, self.greedy(), self.axis()] {
            if choices.contains(&seed) { continue; }
            let order = self.improve(seed, None);
            if !choices.contains(&order) { choices.push(order); }
        }
        choices
    }
}

pub(super) fn quickest_runs(
    api: &mut TrackApi,
    id: u32,
    d: &LineData,
) -> (Option<(Circuit, RouteMemo)>, Option<RouteMemo>) {
    #[cfg(test)]
    PRICED.set(0);
    #[cfg(test)]
    if !ORDER.get() { return (None, None); }
    let net = &api.w.net;
    if d.exact || d.balloon() || exact_closed(&d.circuit.runs()[0]) { return (None, None); }
    let old = if net.line_ok(id) { net.line_stops(id) } else { &[] };
    if super::route_search::closed(old) { return (None, None); }
    let before: HashSet<_> = old.iter().copied().collect();
    let after: HashSet<_> = d.circuit.runs().iter().flatten().map(|s| s.serves).collect();
    if after.len() < 3 || before == after { return (None, None); }

    // Runs are authoritative here. The edit still carries the previous line's stop list.
    let mut view = d.clone();
    view.sync_stops(net);
    let stops = &view.stops;
    if stops.len() != after.len() || !after.iter().all(|n| stops.contains(n)) { return (None, None); }
    let anchor = old.iter().find(|s| after.contains(s)).copied().unwrap_or(stops[0]);
    let mut changed: Vec<_> = stops.iter().enumerate().filter_map(|(i,s)| (!before.contains(s)).then_some(i)).collect();
    for pair in old.windows(2) {
        if after.contains(&pair[0]) != after.contains(&pair[1]) {
            changed.extend(stops.iter().position(|n| pair.contains(n)));
        }
    }
    let auto = api.w.net.turnbacks_enabled();
    let mut base = d.clone();
    if net.line_ok(id) { base.circuit = net.circuit(id).clone(); }
    // Beside the new stop, the click may have put a waypoint next to a stop that another order has elsewhere.
    let origin = if after.is_subset(&before) { &d.circuit } else { &base.circuit };
    let pick_price = api.w.stop_memo.pick.as_ref().and_then(|((pid, _, p_auto), res)| {
        let pick = res.as_ref().ok()?;
        (*pid == id && *p_auto == auto && pick.line.circuit.runs() == d.circuit.runs() && pick.price.cost.is_finite()
            && net.line_data(id).as_ref() == Some(&base))
            .then_some(pick.price)
    });
    let price = |net: &Network, circuit: &Circuit, initial| {
        #[cfg(test)]
        PRICED.set(PRICED.get() + 1);
        super::slot_price::choose_runs_in(net, id, &base, &[LineData { circuit: circuit.clone(), ..base.clone() }], auto, initial)
            .map(|v| (v.1, v.3)).filter(|v| v.0.cost.is_finite())
    };
    let mut clicked_route: Option<RouteMemo> = None;
    let current_best = |net: &Network, best: &mut Option<Price>, clicked_route: &mut Option<RouteMemo>| {
        if best.is_none() {
            if let Some(p) = pick_price {
                #[cfg(test)]
                if crate::track::net::bound_mode() == crate::track::net::Bound::Check {
                    let fresh = super::slot_price::choose_runs_in(net, id, &base, &[LineData { circuit: d.circuit.clone(), ..base.clone() }], auto, None)
                        .map(|v| v.1).filter(|p| p.cost.is_finite());
                    let key = |p: Price| (p.cost.key(), p.on_track);
                    assert_eq!(fresh.map(key), Some(key(p)), "stale pick price for line {id}");
                }
                *best = Some(p);
            } else if let Some((own, route)) = price(net, &d.circuit, None) {
                *best = Some(own);
                *clicked_route = Some(route);
            }
        }
        *best
    };
    // The stored path gives a search radius without routing the edit.
    let mut best = None;
    let from = net.edit_from(id);
    let Some(limit) = net.line_data(id).filter(|line| !line.path.is_empty() && !net.line_broken[id as usize])
        .and_then(|line| {
            let inp = crate::track::net::CycleInput::filled(net, id, &line, from.see(net, &line))?;
            let back = super::route_search::line_back(net, &line);
            net.cycle_rank(&inp.runs(), &[line.path.clone(), back])
        })
        .filter(|c| c.is_finite())
        .or_else(|| current_best(net, &mut best, &mut clicked_route).map(|p| p.cost))
        .map(|c| c.search_limit())
    else { return (None, clicked_route); };
    let turns = net.stands(id, d, [stops, &[]]).into();
    let sees = from.see(net, d);
    HopTable::prepare_with(&mut api.w, id, stops, limit, turns, sees);
    let net = &api.w.net;
    let table = api.w.order_table.as_deref_mut().unwrap();
    let stations: Vec<_> = stops.iter().map(|&id| {
        let mut st = Station { id, pin: [None; 2], only: None, limited: one_way_by_track(net, id) };
        for (r, run) in d.circuit.runs().iter().enumerate() {
            for s in run.iter().filter(|s| s.serves == id) {
                if s.one { st.only = Some(r); }
                if s.picked() && s.side < 2 { st.pin[r] = Some(s.side); }
            }
        }
        st
    }).collect();
    let n = stations.len();
    let index: HashMap<_,_> = stops.iter().enumerate().map(|(i,&s)| (s,i)).collect();
    let neighbours = |table: &HopTable| {
        let mut distance = vec![vec![INF; n]; n];
        for (&((x,_),(y,_),_), &t) in table.times.iter().filter(|(k,_)| !k.2) {
            if let (Some(&a), Some(&b)) = (index.get(&x), index.get(&y)) {
                distance[a][b] = distance[a][b].min(t.secs);
            }
        }
        let near = (0..n).map(|i| {
            let mut row: Vec<_> = (0..n).filter(|&j| j != i).collect();
            row.sort_by_key(|&j| (distance[i][j].min(distance[j][i]).to_bits(), stops[j]));
            row.truncate(NEAREST);
            row
        }).collect();
        (near, distance)
    };
    let (near, distance) = neighbours(table);
    let outward = if !d.circuit.runs()[1].is_empty() && stations.iter().any(|s| s.only.is_some() || s.pin != [None; 2]) {
        d.circuit.runs()[0].iter().map(|s| index[&s.serves]).collect()
    } else { vec![] };
    let mut solve = Solve { net, table, stations, outward, positions: vec![0; n], near, distance, steps: vec![None; n*n], limit, auto };
    let clicked: Vec<_> = (0..n).collect();
    let mut own = solve.cost(&clicked);
    if (!own.is_finite() || own.past) && best.is_none() {
        // An extension (or a past-only route) can reach beyond the old round trip. Populate the longer hops
        // before rebuilding the distances that choose a run for one-way stations.
        let Some(held) = current_best(net, &mut best, &mut clicked_route) else { return (None, clicked_route); };
        solve.limit = held.cost.search_limit();
        solve.steps.fill(None);
        solve.cost(&clicked);
        (solve.near, solve.distance) = neighbours(solve.table);
        own = solve.cost(&clicked);
    }
    let local = solve.solve_near(&changed);
    let orders = solve.solve_wide(local);

    let cx = crate::track::complexes::ComplexesOnce::new();
    let mut seen = vec![stops.clone()];
    let mut winner: Option<(Circuit, RouteMemo)> = None;
    for indices in orders {
        let mut order: Vec<_> = indices.iter().map(|&i| stops[i]).collect();
        if order.iter().position(|&s| s == anchor).unwrap() * 2 >= n { order.reverse(); }
        if seen.contains(&order) { continue; }
        seen.push(order.clone());
        if !solve.cost(&indices).better_than(own, EPS) { continue; }
        let runs = autofill_in(net, d.circuit.runs(), &order, d.one_way, PathHint::Search(sees), &cx);
        if !d.circuit.runs().iter().flatten().filter(|s| s.one || s.is_pinned()).all(|s| runs.iter().flatten().any(|t|
            s.serves == t.serves && (!s.one || t.one) && (!s.is_pinned() || t.is_pinned() && s.same_plat(t))
        )) { continue; }
        let Some(bound) = current_best(net, &mut best, &mut clicked_route) else { return (winner, clicked_route); };
        let circuit = origin.with_runs(net, runs);
        if let Some((own, route)) = price(net, &circuit, Some(bound)) {
            if own.ahead(bound, auto, EPS) {
                best = Some(own);
                winner = Some((circuit, route));
            }
        }
    }
    (winner, clicked_route)
}

/// Time between consecutive stops of `d`'s run `r` along its stored `path`.
fn run_seg_times(net: &Network, d: &LineData, r: usize, path: &[PathEntry]) -> Vec<f64> {
    let run = &d.circuit.runs()[r];
    if run.len() < 2 || path.is_empty() {
        return vec![0.0; run.len().saturating_sub(1)];
    }
    let nodes: Vec<u32> = run.iter().map(|s| s.node).collect();
    let sn = net.stop_nodes_for(path, &nodes);
    let turns = net.stop_turns(net.shunt_m(&crate::track::net::run_stop_nodes(d)), &sn, path);
    let rules = crate::track::net::StopRules { vias: Some(&d.circuit), run: r as u8, ..crate::track::net::StopRules::NONE };
    let Some((at, _)) = net.match_rows(&sn.nodes, &nodes, &crate::track::runs::both_stands(d.circuit.runs(), d.one_way), &turns, rules, &sn.arr) else {
        return vec![0.0; run.len() - 1];
    };
    let mut prefix = Vec::with_capacity(sn.arr.len() + 1);
    prefix.push(0.0);
    for &p in &sn.arr {
        prefix.push(prefix[prefix.len() - 1] + net.entry_time(p));
    }
    at.windows(2).map(|w| (prefix[w[1]] - prefix[w[0]]).max(0.0)).collect()
}

/// Candidate place returned by `unpassed_one_way_places`: interior insertion already has its runs;
/// a line end (`true` = front, `false` = back) is filled lazily only when tried.
#[derive(Clone)]
pub(super) enum OneWayPlace {
    Mid(Runs),
    End(bool),
}

impl OneWayPlace {
    /// None where the hover pauses.
    pub(super) fn runs(self, net: &Network, id: u32, d: &LineData, station: u32, cx: &crate::track::complexes::ComplexesOnce) -> Option<Runs> {
        match self {
            OneWayPlace::Mid(runs) => Some(runs),
            OneWayPlace::End(front) => {
                let mut order = d.stops.clone();
                order.insert(if front { 0 } else { order.len() }, station);
                super::stop_places::filled_in(net, id, d, &order, cx)
            }
        }
    }
}

#[derive(PartialEq)]
struct OneWayAsk {
    runs: Runs,
    station: u32,
    auto_xo: bool,
}

/// Ranked candidate places for an unpassed one-way station on an open simple two-way line,
/// using two `HopTable::search` calls (forward and backward) bounded by the line's present round trip.
/// Best first: no unbuilt track, then least extra time, the price of new crossovers included. Empty where hop times
/// give no place (another kind of station or line, no stored round trip, or none within the limit): the caller
/// then prices every place. None where the hover pauses.
pub(super) fn unpassed_one_way_places(net: &Network, id: u32, d: &LineData, station: u32, auto_xo: bool) -> Option<Vec<OneWayPlace>> {
    net.hover.step(|| OneWayAsk { runs: d.circuit.runs().clone(), station, auto_xo }, || find_one_way_places(net, id, d, station, auto_xo))
}

fn find_one_way_places(net: &Network, id: u32, d: &LineData, station: u32, auto_xo: bool) -> Vec<OneWayPlace> {
    if d.exact
        || crate::track::runs::stops_closed(&d.stops)
        || d.stops.len() < 2
        || d.circuit.runs()[1].is_empty()
        || !net.one_way_station(station)
        || !net.one_way_kept(station)
    {
        return vec![];
    }
    let own = crate::track::net::run_stop_nodes(d);
    let stored_ok = !d.path.is_empty()
        && net.path_runs(&d.path, &own)
        && d.back.as_ref().is_some_and(|b| !b.path.is_empty() && net.path_runs(&b.path, &own));
    let passed = stored_ok
        && (net.path_serves(&d.path, station, &[])
            || d.back.as_ref().is_some_and(|b| net.path_serves(&b.path, station, &[])));
    if passed || !stored_ok {
        return vec![];
    }
    let from = net.edit_from(id);
    let view = from.see(net, d);
    let back_path = d.back.as_ref().map(|b| b.path.as_slice()).unwrap_or(&[]);
    let Some(limit) = crate::track::net::CycleInput::of(net, id, d, view.view)
        .and_then(|inp| net.cycle_rank(&inp.runs(), &[d.path.clone(), back_path.to_vec()]))
        .map(|rc| rc.search_limit())
    else {
        return vec![];
    };

    let mut stops_set: HashSet<u32> = d.circuit.runs().iter().flatten().map(|s| s.node).collect();
    stops_set.insert(station);
    let mut all_stops = d.stops.clone();
    all_stops.push(station);
    let tram = net.run_type([&all_stops, &[]], d.pick) == TrainType::Tram;
    let turns = net.stands_on(id, [&all_stops, &[]]).into();
    let mut table = HopTable {
        key: (id, tram, turns, view.view, view.own.concat()),
        stations: stops_set.clone(),
        times: HashMap::new(),
        turns: HashMap::new(),
        misses: HashMap::new(),
        #[cfg(test)]
        searches: 0,
    };
    for &n in &stops_set {
        for p in entries(net, n, true, tram) {
            let Some(h) = heading(net, p, true) else { continue };
            let ok = |q| !net.edge_barred(path_edge(q), tram) && net.entry_d(q).is_some();
            let (mut has_turn, mut has_past) = (false, false);
            let mut add_turn = |q, past| if ok(q) {
                if past || net.waits_on(view, q) { has_past = true; } else { has_turn = true; }
            };
            for (q, _) in net.turns_from(p) { add_turn(q, false); }
            for (q, _, _, past) in net.stub_steps(p, Some(0.0)) {
                if net.turns_back(p, q) { add_turn(q, past.in_way(view.view)); }
            }
            if has_turn {
                table.turns.insert(h, false);
            } else if has_past {
                table.turns.entry(h).or_insert(true);
            }
        }
    }
    let mut st_sides: Vec<u8> = entries(net, station, true, tram)
        .into_iter()
        .filter_map(|p| heading(net, p, true).map(|h| h.1))
        .collect();
    st_sides.sort_unstable();
    st_sides.dedup();
    for &side in &st_sides {
        table.search(net, (station, side), false, &stops_set, limit, None);
        table.search(net, (station, side), true, &stops_set, limit, None);
        if !st_sides.contains(&(1 - side)) {
            table.search(net, (station, 1 - side), false, &stops_set, limit, None);
        }
    }

    let hop = |from_h: Heading, to_h: Heading| -> RouteCost {
        table.times.get(&(from_h, to_h, false)).copied()
            .or_else(|| table.times.get(&(from_h, to_h, true)).copied())
            .unwrap_or(RouteCost::INF)
    };
    let seg_times = [run_seg_times(net, d, 0, &d.path), run_seg_times(net, d, 1, back_path)];
    enum Cand {
        Mid(usize, usize),
        End(bool),
    }
    let mut scored: Vec<((bool, u64, bool, usize, usize), Cand)> = vec![];
    // Interior places: insert `station` between consecutive stops of run 0 or run 1.
    for r in 0..2 {
        for k in 0..d.circuit.runs()[r].len().saturating_sub(1) {
            let (a, b) = (d.circuit.runs()[r][k], d.circuit.runs()[r][k + 1]);
            let a_sides: &[u8] = if a.side < 2 { std::slice::from_ref(&a.side) } else { &[0, 1] };
            let b_sides: &[u8] = if b.side < 2 { std::slice::from_ref(&b.side) } else { &[0, 1] };
            let mut best: Option<(bool, f64)> = None;
            for &ss in &st_sides {
                for &sa in a_sides {
                    for da in 0..2u8 {
                        let h1 = hop((a.node, da), (station, ss));
                        if !h1.is_finite() { continue; }
                        let ta = if k == 0 { RouteCost::new(false, 0.0) } else { table.turn((a.node, sa), da, false, auto_xo) };
                        if !ta.is_finite() { continue; }
                        for &sb in b_sides {
                            let h2 = hop((station, ss), (b.node, sb));
                            if !h2.is_finite() { continue; }
                            let extra = h1.secs + h2.secs + ta.secs - seg_times[r][k];
                            let past = h1.past || h2.past || ta.past;
                            if best.is_none_or(|cur| (past, extra) < cur) {
                                best = Some((past, extra));
                            }
                        }
                    }
                }
            }
            if let Some((past, extra)) = best {
                let extra_ms = (extra.max(0.0) * 1000.0).round() as u64;
                scored.push(((past, extra_ms, true, r, k + 1), Cand::Mid(r, k + 1)));
            }
        }
    }
    // End places: before first stop or after last stop.
    for front in [true, false] {
        let anchor = if front { d.stops[0] } else { d.stops[d.stops.len() - 1] };
        let mut best: Option<(bool, f64)> = None;
        for &ss in &st_sides {
            for s_out in 0..2u8 {
                let h_out = hop((anchor, s_out), (station, ss));
                if !h_out.is_finite() { continue; }
                for &leave_s in &[1 - ss, ss] {
                    let t_end = if leave_s == ss { RouteCost::new(false, 0.0) } else { table.turn((station, ss), leave_s, true, auto_xo) };
                    if !t_end.is_finite() { continue; }
                    for s_back in 0..2u8 {
                        let h_back = hop((station, leave_s), (anchor, s_back));
                        if !h_back.is_finite() { continue; }
                        let extra = h_out.secs + h_back.secs + t_end.secs;
                        let past = h_out.past || h_back.past || t_end.past;
                        if best.is_none_or(|cur| (past, extra) < cur) {
                            best = Some((past, extra));
                        }
                    }
                }
            }
        }
        if let Some((past, extra)) = best {
            let extra_ms = (extra.max(0.0) * 1000.0).round() as u64;
            scored.push(((past, extra_ms, false, 0, usize::from(!front)), Cand::End(front)));
        }
    }
    scored.sort_by_key(|x| x.0);
    scored.into_iter().map(|(_, c)| match c {
        Cand::Mid(r, pos) => {
            let mut runs = d.circuit.runs().clone();
            runs[r].insert(pos, RunStop::auto(station));
            OneWayPlace::Mid(runs)
        }
        Cand::End(front) => OneWayPlace::End(front),
    }).collect()
}

#[cfg(test)]
#[path = "order_table_tests.rs"]
pub(super) mod tests;
