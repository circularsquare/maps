//! Estimates for ranking stop orders only. R21 still prices the complete runs on the router.

use super::{Network, PathEntry, TrackWorld, XO_TIE_S};
use crate::track::net::{path_edge, with_part, TurnCosts};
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
    key: (u32, bool, TurnCosts),
    stations: HashSet<u32>,
    times: HashMap<Hop, f64>,
    turns: HashSet<Heading>,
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
    pub(super) fn prepare<'a>(w: &'a mut TrackWorld, line: u32, stops: &[u32], limit: f64) -> &'a mut Self {
        let net = &w.net;
        let key = (line, net.stops_tram(stops), TurnCosts::line(net, line));
        if w.order_table.as_ref().is_none_or(|t| t.key != key) {
            w.order_table = Some(Box::new(Self {
                key, stations: HashSet::new(), times: HashMap::new(), turns: HashSet::new(),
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
            for p in entries(net, n, true, key.1) {
                let Some(h) = heading(net, p, true) else { continue };
                let exits = net.turns_from(p).map(|x| x.0)
                    .chain(net.stub_steps(p, Some(0.0)).map(|x| x.0).filter(|&q| net.turns_back(p, q)));
                if exits.into_iter().any(|q| !net.edge_barred(path_edge(q), key.1) && net.entry_d(q).is_some()) {
                    table.turns.insert(h);
                }
            }
            for side in 0..2 {
                table.search(net, (n, side), false, &stations, limit, None);
                if warm || !net.line_stops(line).contains(&n) {
                    table.search(net, (n, side), true, &stations, limit, None);
                }
            }
        }
        table.stations = stations;
        table
    }

    pub(super) fn turn(&self, arrival: Heading, departure: u8, end: bool, auto: bool) -> f64 {
        let price = self.key.2;
        let stand = if end { price.terminus_s } else { 0.0 };
        if arrival.1 == departure { return stand; }
        let extra = if self.turns.contains(&arrival) { 0.0 } else if auto { XO_TIE_S } else { f64::INFINITY };
        extra + if end { stand } else { price.change_ends(true) }
    }

    pub(super) fn hop(&mut self, net: &Network, from: Heading, to: Heading, fresh: bool, limit: f64) -> f64 {
        let pair = (from, to, fresh);
        if !self.times.contains_key(&pair) && self.misses.get(&pair).is_none_or(|&old| old < limit) {
            self.search(net, from, false, &HashSet::from([to.0]), limit, Some(pair));
            if !self.times.contains_key(&pair) { self.misses.insert(pair, limit); }
        }
        self.times.get(&pair).copied().filter(|&t| t <= limit).unwrap_or(f64::INFINITY)
    }

    fn search(&mut self, net: &Network, start: Heading, reverse: bool, stops: &HashSet<u32>, limit: f64, target: Option<Hop>) {
        use Reversal::*;
        let nearby = NEAREST.min(stops.len() - usize::from(stops.contains(&start.0)));
        if nearby == 0 { return; }
        #[cfg(test)]
        { self.searches += 1; }
        let tram = self.key.1;
        let mut queue = BinaryHeap::new();
        let mut seen = HashSet::new();
        let mut reached = HashSet::new();
        // Positive seconds have the same order as their bits.
        for p in entries(net, start.0, reverse, tram) {
            if heading(net, p, reverse) == Some(start) {
                queue.push(Reverse((net.entry_time(p).to_bits(), p, NoneYet)));
            }
        }
        while let Some(Reverse((bits, p, turned))) = queue.pop() {
            let time = f64::from_bits(bits);
            if time > limit { break; }
            if !seen.insert((p, turned)) { continue; }
            let (a, b) = net.path_nodes(p);
            let n = if reverse { a } else { b };
            if n != start.0 && stops.contains(&n) {
                if let Some(h) = heading(net, p, !reverse) {
                    let (from, to) = if reverse { (h, start) } else { (start, h) };
                    if turned != Paid { self.times.entry((from, to, true)).or_insert(time); }
                    if turned != Included { self.times.entry((from, to, false)).or_insert(time); }
                    reached.insert(n);
                    if target.map_or(reached.len() >= nearby, |pair| self.times.contains_key(&pair)) { break; }
                }
            }
            let turn = net.turn_end(n).then_some(self.key.2.change_ends(false));
            let mut push = |q, extra: f64, rev| {
                if net.edge_barred(path_edge(q), tram) || net.entry_d(q).is_none() { return; }
                let run = time + net.entry_time(q);
                let mut offer = |state, next: f64| {
                    if next <= limit && !seen.contains(&(q, state)) { queue.push(Reverse((next.to_bits(), q, state))); }
                };
                if rev && turned == NoneYet {
                    offer(Included, run);
                    offer(Paid, run + extra);
                } else {
                    offer(turned, run + extra);
                }
            };
            let mut successors = |prev, only: Option<PathEntry>| {
                let mut step = |q, cost, rev| {
                    if only.is_none_or(|wanted| wanted == q) {
                        push(if reverse { prev } else { q }, cost, rev);
                    }
                };
                for (q, _) in net.moves_from(prev) { step(q, 0.0, false); }
                if let Some(cost) = turn {
                    for (q, _) in net.turns_from(prev) { step(q, cost, true); }
                }
                for (q, _, cost) in net.stub_steps(prev, turn) { step(q, cost, net.turns_back(prev, q)); }
            };
            if reverse {
                for prev in entries(net, n, true, tram) { successors(prev, Some(p)); }
            } else {
                successors(p, None);
            }
        }
    }
}

#[cfg(test)]
#[path = "order_table_tests.rs"]
pub(super) mod tests;
