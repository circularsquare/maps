//! The ring of an open line's stops (R48, R110): what an edit changes, and the two stops the line is cut at.

use super::circuit::{laps_with, passed_before, Circuit, Entry, Ground};
use super::net::{CycleInput, LineData, Network, PathEntry, RoutedBack};
use super::runs::{drop_stops_where, exact_closed, serve_walk, stand_list, Pin, RunStop, Runs};
use super::vias::TrackSpot;

/// An open line's stops in running order, out and back, each end once: its trains run them round and round, and the
/// line's ends are only the two stops where the list is cut into runs (`cut`).
#[derive(Clone, Debug)]
pub struct Ring {
    pub stops: Vec<RunStop>,
    /// The places in `stops` of run 0's first and last stop.
    pub ends: [usize; 2],
    /// Where the runs hold each stop, an end as its arriving copy.
    pub at: Vec<(usize, usize)>,
    /// The place in `stops` of every stop of each run.
    pub places: [Vec<usize>; 2],
    /// The waypoints trains pass after each stop, before the next one.
    pub vias: Vec<Vec<TrackSpot>>,
}

/// `Ring` after one change, for `cut`.
#[derive(Clone, Debug)]
pub struct RingEdit {
    pub stops: Vec<RunStop>,
    pub ends: [usize; 2],
    /// Where each stop of the ring went, None where it is gone.
    pub to: Vec<Option<usize>>,
}

/// The ring of an open line. None for a loop, for no stops, and for a line without a way back.
pub fn ring(line: &Circuit) -> Option<Ring> {
    let runs = line.runs();
    let [n0, n1] = [runs[0].len(), runs[1].len()];
    if n0 == 0 || exact_closed(&runs[0]) || (n0 > 1 && n1 == 0) {
        return None;
    }
    let joined = |r: usize| n0 > 1 && n1 > 1 && runs[1 - r].last().is_some_and(|s| s.node == runs[r][0].node);
    let (first, last) = (joined(0), joined(1));
    let mut ring = Ring { stops: vec![], ends: [0, 0], at: vec![], places: [vec![], vec![]], vias: vec![] };
    for (r, run) in runs.iter().enumerate() {
        for (i, s) in run.iter().enumerate() {
            let place = match (r, i) {
                (1, 0) if last => n0 - 1,
                (1, i) if first && i + 1 == n1 => 0,
                _ => {
                    ring.stops.push(*s);
                    ring.at.push((r, i));
                    ring.stops.len() - 1
                }
            };
            ring.places[r].push(place);
        }
    }
    if first {
        ring.stops[0] = runs[1][n1 - 1];
        ring.at[0] = (1, n1 - 1);
    }
    ring.ends[1] = (n0 - 1).max(1).min(ring.stops.len() - 1);
    ring.vias = vec![vec![]; ring.stops.len()];
    for (r, hop, spot) in line.all_vias() {
        ring.vias[ring.places[r].get(hop).copied().unwrap_or(0)].push(spot);
    }
    Some(ring)
}

/// The run that goes from stop `i` of a ring of `n` stops to the one after it.
fn ring_run(n: usize, [a, b]: [usize; 2], i: usize) -> usize {
    usize::from((i + n - a) % n >= (b + n - a) % n)
}

/// The two runs of a ring of stops with its `ends` as the line's, and the run and index each stop is left from. An end's
/// pin is stored on its arriving copy.
pub fn cut(stops: &[RunStop], ends: [usize; 2]) -> (Runs, Vec<(usize, usize)>) {
    let (n, a) = (stops.len(), ends[0]);
    if n == 0 {
        return ([vec![], vec![]], vec![]);
    }
    if stops.iter().all(|s| s.node == stops[0].node) {
        let left = (0..n).map(|i| match (i + n - a) % n { 0 => (0, 0), k => (1, k - 1) }).collect();
        return ([vec![stops[a]], (1..n).map(|k| stops[(a + k) % n]).collect()], left);
    }
    let out = (ends[1] + n - a) % n;
    let stop = |k: usize| {
        let mut s = stops[(a + k) % n];
        if k == 0 || k == out || k == n {
            s.one = false;
        }
        s
    };
    let mut runs: Runs = [(0..=out).map(stop).collect(), (out..=n).map(stop).collect()];
    for r in 0..2 {
        runs[r][0].pin = Pin::Auto;
        let [this, other] = if r == 0 { [0, 1] } else { [1, 0] };
        let both: Vec<bool> = runs[this].iter().map(|s| runs[other].iter().any(|x| x.serves == s.serves)).collect();
        for (s, both) in runs[this].iter_mut().zip(both) {
            s.one &= !both;
        }
    }
    let left = (0..n).map(|i| match ring_run(n, ends, i) { 0 => (0, (i + n - a) % n), _ => (1, (i + n - a) % n - out) }).collect();
    (runs, left)
}

impl Ring {
    /// The ring with `stop` put in after each of the stops `gaps`, as end `end` where given.
    pub fn insert(&self, gaps: &[usize], stop: RunStop, end: Option<usize>) -> RingEdit {
        let (mut stops, mut to) = (vec![], vec![]);
        for (i, s) in self.stops.iter().enumerate() {
            to.push(Some(stops.len()));
            stops.push(*s);
            if gaps.contains(&i) {
                stops.push(stop);
            }
        }
        let place = |i: usize| to[i].unwrap();
        let mut ends = self.ends.map(place);
        if let Some(e) = end {
            ends[e] = place(gaps[0]) + 1;
        }
        RingEdit { stops, ends, to }
    }

    /// Every way to put `stop` in after one of the stops `gaps`: with the ends as they are, and next to an end also as that
    /// end, those first. None beside a stop at the same platform.
    pub fn insertions(&self, stop: RunStop, gaps: impl IntoIterator<Item = usize>) -> Vec<RingEdit> {
        let n = self.stops.len();
        let gaps: Vec<usize> = gaps.into_iter()
            .filter(|&g| ![g, (g + 1) % n].iter().any(|&i| self.stops[i].conflicts_with(&stop, true)))
            .collect();
        let mut out = vec![];
        for e in [1, 0] {
            let after = self.ends[e];
            let mut beside = vec![after, (after + n - 1) % n];
            beside.dedup();
            out.extend(beside.into_iter().filter(|g| gaps.contains(g)).map(|g| self.insert(&[g], stop, Some(e))));
        }
        out.extend(gaps.iter().map(|&g| self.insert(&[g], stop, None)));
        out.retain(RingEdit::stays_open);
        out
    }

    /// The ring with `stop` past end `e` as the new end, and the old one stopped at on the way back too, at any platform.
    pub fn past_end(&self, e: usize, stop: RunStop) -> RingEdit {
        let old = self.ends[e];
        let mut edit = self.insert(&[old], stop, Some(e));
        if self.stops.len() > 1 {
            let back = edit.ends[e] + 1;
            edit.stops.insert(back, RunStop { serves: self.stops[old].serves, ..RunStop::auto(self.stops[old].node) });
            edit.ends.iter_mut().chain(edit.to.iter_mut().flatten()).filter(|i| **i >= back).for_each(|i| *i += 1);
            // (the hop on from the old end starts at its way back)
            edit.to[old] = Some(back);
        }
        edit
    }

    /// The ring without the stops `keep` refuses. An end taken off passes to the farther of the stops on each side
    /// of it: the one before it in its run, unless trains stop there on the way back too and only once at the one after.
    /// Two stops at one platform left next to each other are one stop, on a line that isn't `exact` at any platforms of
    /// one station.
    pub fn without(&self, exact: bool, keep: impl Fn(usize) -> bool) -> RingEdit {
        let n = self.stops.len();
        let mut stops: Vec<RunStop> = vec![];
        let mut to = vec![None; n];
        for i in (0..n).filter(|&i| keep(i)) {
            match stops.last_mut().filter(|s| s.conflicts_with(&self.stops[i], exact)) {
                Some(s) => *s = s.prefer_pinned(self.stops[i]),
                None => stops.push(self.stops[i]),
            }
            to[i] = Some(stops.len() - 1);
        }
        let last = stops.len().saturating_sub(1);
        if last > 0 && stops[last].conflicts_with(&stops[0], exact) {
            // (the one trains arrive at first, as above)
            stops[0] = stops[last].prefer_pinned(stops[0]);
            stops.pop();
            to.iter_mut().filter(|t| **t == Some(last)).for_each(|t| *t = Some(0));
        }
        let once = |i: usize| stops.iter().filter(|s| s.serves == stops[i].serves).count() == 1;
        let end = |e: usize, other: Option<usize>| {
            let (from, stop_at) = (self.ends[e], self.ends[1 - e]);
            let fits = |i: usize| to[i].filter(|&i| other.is_none_or(|o| stops[i].node != stops[o].node));
            let before = (0..((from + n - stop_at) % n).max(1)).find_map(|k| fits((from + n - k) % n));
            let after = (0..((stop_at + n - from) % n).max(1)).find_map(|k| fits((from + k) % n));
            before.filter(|&b| once(b) || !after.is_some_and(once)).or(after)
        };
        let last_end = end(1, to[self.ends[0]]);
        let first_end = end(0, last_end).unwrap_or(0);
        RingEdit { ends: [first_end, last_end.unwrap_or(first_end)], stops, to }
    }
}

impl RingEdit {
    /// Ends at one station would make the line a loop, unless it has no other.
    pub(crate) fn stays_open(&self) -> bool {
        let [a, b] = self.ends;
        a != b && (self.stops[a].node != self.stops[b].node || self.stops.iter().all(|s| s.node == self.stops[a].node))
    }
}

impl LineData {
    /// Its stops as a ring, where it is an open exact line: any other open line has one only for taking stops off.
    pub(crate) fn ring(&self) -> Option<Ring> {
        self.exact.then(|| ring(&self.circuit)).flatten()
    }

    /// The line with the stops of its `ring` as `edit` has them. Its waypoints and its pick up and drop off only stops
    /// stay with the stops they were at. The first `split` waypoints of the hop a stop is put in come before it; without
    /// `split`, each goes on the side it lies nearer to.
    pub(crate) fn recut(&self, net: &Network, ring: &Ring, edit: &RingEdit, split: Option<usize>) -> LineData {
        let (runs, left) = cut(&edit.stops, edit.ends);
        let only = self.only_as(ring, edit);
        let (n, m) = (ring.stops.len(), edit.stops.len());
        // (from the first of the stops that became one, so theirs come in running order)
        let first = (0..n).find(|&i| edit.to[i].is_some() && (1..=n).find_map(|k| edit.to[(i + n - k) % n]) != edit.to[i]);
        let circuit = match first.filter(|_| m > 1 && self.circuit.has_vias()) {
            None => self.circuit.with_runs(net, runs),
            Some(first) => {
                let mut after: Vec<Vec<TrackSpot>> = vec![vec![]; m];
                let mut at = 0;
                for i in (first..first + n).map(|i| i % n) {
                    at = edit.to[i].unwrap_or(at);
                    let (vias, next) = (&ring.vias[i], (at + 1) % m);
                    let new = edit.to[i].is_some() && !edit.to.contains(&Some(next)) && edit.stops[next] != ring.stops[(i + 1) % n];
                    let before = if !new {
                        vias.len()
                    } else if let Some(split) = split {
                        split.min(vias.len())
                    } else {
                        let stop = |i: usize| Entry::Stop(edit.stops[i % m]);
                        let added = |v: &TrackSpot, i: usize| net.added(v, stop(i), stop(i + 1));
                        passed_before(&vias.iter().map(|v| (added(v, at), added(v, next))).collect::<Vec<_>>())
                    };
                    after[at].extend(&vias[..before]);
                    after[next].extend(&vias[before..]);
                }
                let vias = after.into_iter().zip(&left).flat_map(|(vias, &(r, hop))| vias.into_iter().map(move |v| (r, hop, v)));
                Circuit::of(laps_with(&runs, vias))
            }
        };
        LineData { circuit, only, ..self.clone() }
    }

    fn only_as(&self, ring: &Ring, edit: &RingEdit) -> Vec<(u32, u8)> {
        self.only.iter().map(|&(st, kinds)| (st, only_after(st, kinds, ring, edit))).filter(|x| x.1 != 0).collect()
    }

    /// The line with stop `i` of its `ring`, no end, over on the other way: put in after a stop there as `to` has them, or only
    /// taken off.
    pub(crate) fn sent_over(&self, net: &Network, ring: &Ring, i: usize, to: Option<(usize, RunStop)>) -> LineData {
        let mut edit = RingEdit { stops: vec![], ends: ring.ends, to: vec![] };
        let mut at = None;
        for (k, s) in ring.stops.iter().enumerate() {
            edit.to.push((k != i).then_some(edit.stops.len()));
            edit.stops.extend((k != i).then_some(*s));
            if let Some((_, stop)) = to.filter(|x| x.0 == k) {
                at = Some(edit.stops.len());
                edit.stops.push(stop);
            }
        }
        edit.ends = ring.ends.map(|e| edit.to[e].unwrap());
        let line = self.recut(net, ring, &edit, None);
        // (the waypoints beside it stay where they are, its pick up or drop off only setting goes along)
        edit.to[i] = at;
        LineData { only: self.only_as(ring, &edit), ..line }
    }

    /// Take off every stop `keep(run, index, stop)` refuses, an end asked for by its arriving copy. Returns whether any went.
    pub(crate) fn drop_stops(&mut self, net: &Network, keep: impl Fn(usize, usize, &RunStop) -> bool) -> bool {
        let removed = if let Some(ring) = ring(&self.circuit) {
            let edit = ring.without(self.exact, |i| keep(ring.at[i].0, ring.at[i].1, &ring.stops[i]));
            *self = self.recut(net, &ring, &edit, None);
            edit.stops.len() < ring.stops.len()
        } else {
            let was = self.circuit.clone();
            let keep = |r: usize, i: usize, _: &RunStop| {
                let (r, i) = was.arrival(r, i);
                keep(r, i, &was.runs()[r][i])
            };
            self.circuit.update_runs(net, |runs| drop_stops_where(runs, self.exact, keep))
        };
        if removed && self.circuit.runs().iter().all(Vec::is_empty) {
            self.circuit = Circuit::default();
            self.one_way = false;
            self.only.clear();
            self.xo_drops.clear();
        }
        removed
    }

    /// Take the one stop `(run, index)` off an open exact line's ring. False where it has no ring or no such stop.
    pub(crate) fn drop_ring_stop(&mut self, net: &Network, at: (usize, usize)) -> bool {
        self.ring().is_some() && self.drop_visits(net, &[at])
    }

    /// Take the stops `at`, each a `(run, index)` and either copy of an end, off the line in one go. False where there are
    /// none.
    pub(crate) fn drop_visits(&mut self, net: &Network, at: &[(usize, usize)]) -> bool {
        let gone: Vec<(usize, usize)> = at.iter().map(|&(r, i)| self.circuit.arrival(r, i)).collect();
        let any = self.drop_stops(net, |r, i, _| !gone.contains(&(r, i)));
        // run 0 is the one stops are added to: a run 1 left alone would be a dead end for the next click
        if self.circuit.runs()[0].is_empty() {
            self.circuit.update_runs(net, |runs| runs.swap(0, 1));
        }
        any
    }

    /// Put `stop` in run `r` before index `pos`, through the ring where the line has one: never past an end there, which
    /// goes only by a click past it.
    pub(crate) fn put_in(&mut self, net: &Network, (r, pos): (usize, usize), stop: RunStop) {
        let Some(ring) = self.ring() else { return self.circuit.update_runs(net, |runs| runs[r].insert(pos, stop)) };
        let before = pos.clamp(1, self.circuit.runs()[r].len() - 1) - 1;
        *self = self.recut(net, &ring, &ring.insert(&[ring.places[r][before]], stop, None), None);
    }

    /// The line cut short at station `end`, its last stop where `last`, else its first: `keep` says which stops of each run
    /// are on this side of it. The new end is one stop, where trains arrive at it. None where no stop there is kept.
    pub(crate) fn ended_at(&self, net: &Network, ring: &Ring, mut keep: [Vec<bool>; 2], end: u32, last: bool) -> Option<LineData> {
        let [came, went] = if last { [0, 1] } else { [1, 0] };
        let at = |r: usize| (0..keep[r].len()).filter(|&k| keep[r][k] && self.circuit.runs()[r][k].serves == end).collect::<Vec<_>>();
        let (arrives, leaves) = (at(came).last().copied(), at(went).first().copied());
        if let (Some(_), Some(k)) = (arrives, leaves) {
            keep[went][k] = false;
        }
        let (r, k) = arrives.map(|k| (came, k)).or(leaves.map(|k| (went, k)))?;
        let mut edit = ring.without(self.exact, |k| keep[ring.at[k].0][ring.at[k].1]);
        if let Some(k) = edit.to[ring.places[r][k]] {
            edit.ends[usize::from(last)] = k;
        }
        Some(self.recut(net, ring, &edit, None))
    }
}

impl Network {
    /// Where the trains of open exact line `d` turn on `paths`, its joined runs: the places in `ring` of the stops nearest
    /// the middle of each turn. A turn is a stretch between passing a piece one way and next passing it the other way with
    /// no shorter one inside: a reversal has no length, a loop its own.
    fn turn_stops(&self, d: &LineData, ring: &Ring, stops_at: &[usize], paths: &[Vec<PathEntry>; 2]) -> Vec<usize> {
        let own = super::net::run_stop_nodes(d);
        let e = self.shunt_m(&own);
        let round: Vec<PathEntry> = paths.iter().flatten().copied().collect();
        let m = round.len();
        let mut at = vec![0.0];
        for (len, _) in paths.iter().zip(&own).flat_map(|(path, own)| self.entry_runs(e, own, path)) {
            at.push(at[at.len() - 1] + len);
        }
        let total = at[m];
        let mut passes: std::collections::HashMap<u32, Vec<(usize, f64, f64)>> = Default::default();
        for (i, &p) in round.iter().enumerate() {
            if let Some(x) = self.d_entry(p) {
                let (a, b, _) = self.d_window(x.edge());
                passes.entry(super::net::path_edge(p)).or_default().push((i, a, b));
            }
        }
        // The entry where the piece under entry `i` is next passed the other way, counted on past the end of the round.
        let next = |i: usize| {
            let own = passes.get(&super::net::path_edge(round[i]))?;
            let &(_, a, b) = own.iter().find(|x| x.0 == i)?;
            own.iter()
                .filter(|x| super::net::path_dir(round[x.0]) != super::net::path_dir(round[i]) && b.min(x.2) - a.max(x.1) > 1.0)
                .map(|x| if x.0 > i { x.0 } else { x.0 + m })
                .min()
        };
        let next: Vec<Option<usize>> = (0..m).map(next).collect();
        let mut out: Vec<usize> = vec![];
        let mut shortest = usize::MAX;
        for i in (0..2 * m).rev() {
            let Some(j) = next[i % m].map(|j| j + i / m * m).filter(|&j| j < shortest) else { continue };
            shortest = j;
            if i >= m {
                continue;
            }
            let end = if j < m { at[j] } else { at[j - m] + total };
            let middle = 0.5 * (at[i + 1] + end);
            // (level, the stop trains make first)
            let off = |k: usize| (at[stops_at[k]] - middle + 1.5 * total).rem_euclid(total) - 0.5 * total;
            let near = (0..ring.stops.len()).min_by(|&x, &y| {
                let (x, y) = (off(x), off(y));
                if (x.abs() - y.abs()).abs() < 1.0 { x.total_cmp(&y) } else { x.abs().total_cmp(&y.abs()) }
            });
            out.extend(near.filter(|k| !out.contains(k)));
        }
        out
    }
}

impl LineData {
    /// Moves an open exact line's ends to the stops where its trains turn around on `paths`, its joined runs; with more than
    /// two, the two farthest apart, leaving out stations trains turn at both ways. The stops, their order and the way stay.
    /// Returns the place in the ring of the new first stop, None where the ends stay.
    pub(crate) fn cut_at_turns(&mut self, net: &Network, paths: &mut [Vec<PathEntry>; 2]) -> Option<usize> {
        let ring = self.ring().filter(|ring| ring.stops.len() > 2)?;
        let own = super::net::run_stop_nodes(self);
        let shunt_m = net.shunt_m(&own);
        let m = paths[0].len() + paths[1].len();
        let visits = [0, 1].map(|r| serve_walk(net, &stand_list(&own[r], &self.circuit.runs()[r]), &net.cycle_vias(&own[r], &self.circuit, r), shunt_m, &paths[r]));
        let stops_at: Vec<usize> = ring.at.iter()
            .map(|&(r, i)| visits[r].served[i].then(|| (visits[r].at[i] as usize + r * paths[0].len()) % m))
            .collect::<Option<_>>()?;
        let turns = net.turn_stops(self, &ring, &stops_at, paths);
        let once: Vec<usize> = turns.iter().copied()
            .filter(|&i| !turns.iter().any(|&j| j != i && ring.stops[j].serves == ring.stops[i].serves))
            .collect();
        let turns = if turns.len() > 2 && once.len() >= 2 { once } else { turns };
        let apart = |i: usize, j: usize| net.passage_m(ring.stops[i].node, ring.stops[j].node);
        // (ends at one station would make the line a loop)
        let pairs = || turns.iter().enumerate()
            .flat_map(|(k, &i)| turns[k + 1..].iter().map(move |&j| (i, j)))
            .filter(|&(i, j)| ring.stops[i].node != ring.stops[j].node);
        let [a, b] = ring.ends;
        let farthest = pairs().map(|(i, j)| apart(i, j)).max_by(f64::total_cmp)?;
        let tied = || pairs().filter(|&(i, j)| apart(i, j) > farthest - 1.0);
        let (i, j) = tied().find(|&(i, j)| [(a, b), (b, a)].contains(&(i, j))).or_else(|| tied().next())?;
        // The first end stays first, else the one trains make nearest to it.
        let n = ring.stops.len();
        let from_first = |i: usize| (i + n - a) % n;
        let near = |i: usize| from_first(i).min(n - from_first(i));
        let ends = if (near(i), from_first(i)) <= (near(j), from_first(j)) { [i, j] } else { [j, i] };
        if ends == ring.ends {
            return None;
        }
        let edit = RingEdit { stops: ring.stops.clone(), ends, to: (0..n).map(Some).collect() };
        *self = self.recut(net, &ring, &edit, None);
        let round: Vec<PathEntry> = paths.iter().flatten().copied().collect();
        let way = |from: usize, to: usize| (0..(to + m - from) % m).map(|k| round[(from + k) % m]).collect::<Vec<_>>();
        let [p, q] = ends.map(|i| stops_at[i]);
        *paths = [way(p, q), way(q, p)];
        self.circuit.settle_auto(net, paths, false, true);
        Some(ends[0])
    }

    /// `cut_at_turns` on the line as it runs, for an edit to start from.
    pub(crate) fn end_at_turns(&mut self, net: &Network) -> Option<usize> {
        if !self.exact || exact_closed(&self.circuit.runs()[0]) || self.path.is_empty() {
            return None;
        }
        let back = self.back.as_ref().filter(|b| !b.path.is_empty() && net.runs_gap(false, [&self.path, &b.path]).is_none())?;
        let mut paths = [self.path.clone(), back.path.clone()];
        let first = self.cut_at_turns(net, &mut paths)?;
        let [out, back] = paths;
        self.path = out;
        self.back = Some(RoutedBack { path: back });
        self.sync_stops(net);
        Some(first)
    }

    /// `end_at_turns` for an edit of the stop `(run, index)`, which it returns where it is then.
    pub(crate) fn stop_at_turns(&mut self, net: &Network, (r, i): (usize, usize)) -> (usize, usize) {
        let Some((n, k)) = self.ring().and_then(|ring| Some((ring.stops.len(), *ring.places[r].get(i)?))) else { return (r, i) };
        match self.end_at_turns(net) {
            Some(first) => self.ring().unwrap().at[(k + n - first) % n],
            None => (r, i),
        }
    }
}

/// Station `st`'s pick up and drop off only setting (`pack_only`) once its stops are as `edit` has them. A run's setting
/// says whether riders board and alight at its stops, so a stop now in the other run, or an end no longer, takes it along.
/// Where stops come to share a run's setting, riders board if they did at any of them, and alight likewise.
fn only_after(st: u32, packed: u8, ring: &Ring, edit: &RingEdit) -> u8 {
    use super::net::{pack_only, unpack_only, ALIGHT_ONLY, BOARD_ONLY};
    let (n, m) = (ring.stops.len(), edit.stops.len());
    let kinds = <[u8; 2]>::from(unpack_only(packed));
    let runs = |n: usize, ends: [usize; 2], i: usize| [ring_run(n, ends, (i + n - 1) % n), ring_run(n, ends, i)];
    let stops: Vec<([usize; 2], [usize; 2])> = (0..n)
        .filter(|&i| ring.stops[i].serves == st)
        .filter_map(|i| Some((runs(n, ring.ends, i), runs(m, edit.ends, edit.to[i]?))))
        .collect();
    if stops.iter().all(|(old, new)| old == new) {
        return packed;
    }
    let kind = |r: usize| {
        let closed = |side: usize, only: u8| {
            let mut here = stops.iter().filter(|(_, new)| new[side] == r).peekable();
            here.peek().is_some() && here.all(|(old, _)| kinds[old[side]] == only)
        };
        match (closed(0, BOARD_ONLY), closed(1, ALIGHT_ONLY)) {
            (true, false) => BOARD_ONLY,
            (false, true) => ALIGHT_ONLY,
            _ => 0,
        }
    };
    pack_only(kind(0), kind(1))
}

impl CycleInput {
    /// `settle_runs` for a route that is stored: an exact line's ends move to where its trains turn.
    pub fn apply_runs(net: &Network, d: &mut LineData, runs: [Vec<PathEntry>; 2]) -> Option<RoutedBack> {
        d.back = Self::settle_runs(net, d, runs);
        d.end_at_turns(net);
        d.back.take()
    }
}
