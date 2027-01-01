//! A rail line's stops and waypoints (`LineData::circuit`, `Network::line_circuit`): one list per run, in the order trains
//! pass them, a waypoint an entry among the stops. The lists hold every stop once, where trains come to it: a run of an open
//! line starts at the other one's last stop, a loop's lap at its own last. The fields are private, so a line is written
//! through the doors here: those that keep every stop where it is in the order leave the waypoints alone, and those that set the runs anew give
//! each waypoint its place among the new stops (`place`).

use super::net::{Network, Offsets, PathEntry};
use super::runs::{exact_closed, settle_auto, stops_closed, Pin, RunStop, Runs};
use super::vias::TrackSpot;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Entry {
    Stop(RunStop),
    Via(TrackSpot),
}

/// The runs a line's trains make (`0` out, `1` back; run 1 empty on a loop run one way), each with its waypoints.
pub type Laps = [Vec<Entry>; 2];

type Starts = [Option<usize>; 2];

/// What stands at a place of the line: the stop `(run, index)` of `runs`, or waypoint `k` of `all_vias`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum At {
    Stop(usize, usize),
    Via(usize),
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Circuit {
    laps: Laps,
    /// The run at whose last stop each run starts, which `laps` leaves out there (`join`): its own on a loop. None where the
    /// lap holds the stop it starts at.
    starts: Starts,
    /// `laps` without the waypoints and with the stop each run starts at, for the many readers of the stops alone
    /// (`runs_of`). `LineData::stops` is a view of it, written by `LineData::sync_stops`. Saved in `LRS1`.
    runs: Runs,
}

/// `lap`'s waypoints, each with its hop where `before` stops come before the lap's own.
fn vias_of(lap: &[Entry], before: usize) -> impl Iterator<Item = (usize, TrackSpot)> + '_ {
    let mut stops = before;
    lap.iter().filter_map(move |e| match *e {
        Entry::Stop(_) => {
            stops += 1;
            None
        }
        Entry::Via(spot) => Some((stops.saturating_sub(1), spot)),
    })
}

/// `runs` with each of `vias` (run, hop, spot), in order, after the stop its hop starts at.
pub(crate) fn laps_with(runs: &Runs, vias: impl IntoIterator<Item = (usize, usize, TrackSpot)>) -> Laps {
    let mut after: [Vec<Vec<Entry>>; 2] = [0, 1].map(|r| vec![vec![]; runs[r].len().max(1)]);
    for (r, hop, spot) in vias {
        let last = after[r].len() - 1;
        after[r][hop.min(last)].push(Entry::Via(spot));
    }
    let [a, b] = after;
    let lap = |run: &[RunStop], after: Vec<Vec<Entry>>| -> Vec<Entry> {
        let mut stops = run.iter();
        after.into_iter().flat_map(|vias| stops.next().map(|s| Entry::Stop(*s)).into_iter().chain(vias)).collect()
    };
    [lap(&runs[0], a), lap(&runs[1], b)]
}

fn is_stop(e: &Entry) -> bool {
    matches!(e, Entry::Stop(_))
}

fn stops_of(lap: &[Entry]) -> impl DoubleEndedIterator<Item = RunStop> + '_ {
    lap.iter().filter_map(|e| if let Entry::Stop(s) = e { Some(*s) } else { None })
}

fn stops_mut(lap: &mut [Entry]) -> impl DoubleEndedIterator<Item = &mut RunStop> {
    lap.iter_mut().filter_map(|e| if let Entry::Stop(s) = e { Some(s) } else { None })
}

/// The run at whose last stop each run starts: a loop's lap at its own, and an open line's runs are made to start at each
/// other's. One stop missing from the other run is put there, and a stop put in as an end isn't one-way and keeps only a
/// platform the player chose. That platform wins over an automatic one, whichever copy has it, and stays with the copy trains arrive at. None for the lists
/// that stand as they are: a line without a way back, and one stop with nowhere else to go.
fn join(laps: &mut Laps) -> Starts {
    let runs = laps.each_ref().map(|lap| stops_of(lap).collect::<Vec<_>>());
    let [n0, n1] = runs.each_ref().map(Vec::len);
    if exact_closed(&runs[0]) {
        return [0, 1].map(|r| exact_closed(&runs[r]).then_some(r));
    }
    if n0 == 0 || n1 == 0 {
        return [None; 2];
    }
    let first = runs[0][0];
    if (n0 == 1 || n1 == 1) && runs.iter().flatten().all(|s| s.node == first.node) {
        if n0 == n1 && first.same_plat(&runs[1][0]) {
            *stops_mut(&mut laps[0]).next().unwrap() = first.prefer_pinned(runs[1][0]);
            laps[1].retain(|e| !is_stop(e));
        }
        return [None; 2];
    }
    if n0 == 1 && [runs[1][0], runs[1][n1 - 1]].iter().all(|s| s.node == first.node) {
        // (both ends would be the way out's one stop, so it goes on to the next)
        let next = laps[1].iter().enumerate().filter(|(_, e)| is_stop(e)).nth(1).unwrap().0;
        let hop: Vec<Entry> = laps[1].drain(..next).filter(|e| !is_stop(e)).collect();
        laps[0].extend(hop);
        laps[0].push(Entry::Stop(runs[1][1]));
    }
    for out in 0..2 {
        let back = 1 - out;
        let (end, start) = (stops_of(&laps[out]).next_back().unwrap(), stops_of(&laps[back]).next().unwrap());
        let shared = if end.node == start.node {
            end.prefer_pinned(start)
        } else {
            let of_back_run = if out == 0 { start } else { end };
            let from = usize::from(!stops_of(&laps[0]).any(|s| s.node == of_back_run.node));
            let s = RunStop { one: false, ..if from == out { end } else { start } };
            let s = if s.is_pinned() { s } else { RunStop { stop_s: s.stop_s, serves: s.serves, ..RunStop::auto(s.node) } };
            if from == out { laps[back].insert(0, Entry::Stop(s)) } else { laps[out].push(Entry::Stop(s)) }
            s
        };
        *stops_mut(&mut laps[out]).next_back().unwrap() = shared;
        *stops_mut(&mut laps[back]).next().unwrap() = RunStop { pin: Pin::Auto, ..shared };
    }
    [Some(1), Some(0)]
}

fn runs_of(laps: &Laps, starts: Starts) -> Runs {
    [0, 1].map(|r| {
        let start = starts[r].map(|from| {
            let end = stops_of(&laps[from]).next_back().unwrap();
            if from == r { end } else { RunStop { pin: Pin::Auto, ..end } }
        });
        start.into_iter().chain(stops_of(&laps[r])).collect()
    })
}

/// Put `entry` into `lap` after its first `before` stops and `slot` waypoints, never past the next stop.
fn insert(lap: &mut Vec<Entry>, before: usize, slot: usize, entry: Entry) {
    let stops: Vec<usize> = lap.iter().enumerate().filter(|(_, e)| is_stop(e)).map(|(i, _)| i).collect();
    let before = before.min(stops.len());
    let start = if before == 0 { 0 } else { stops[before - 1] + 1 };
    let end = stops.get(before).copied().unwrap_or(lap.len());
    lap.insert((start + slot).min(end), entry);
}

/// Only where a run starts or ends can its trains turn back on a list of platforms (`RunStop::lit`). Which kind of loop
/// a closed lap is isn't known here: `LineData::clear_circle_lists` and `settle_auto` clear a circle's.
fn end_lists(laps: &mut Laps, starts: Starts) {
    for (lap, from) in laps.iter_mut().zip(starts) {
        let mut stops = stops_mut(lap);
        stops.next_back();
        if from.is_none() {
            stops.next();
        }
        stops.for_each(|s| s.lit = 0);
        #[cfg(test)]
        stops_of(lap).for_each(|s| s.check_list());
    }
}

impl Circuit {
    /// A line without waypoints.
    pub fn new(runs: Runs) -> Circuit {
        Circuit::of(laps_with(&runs, []))
    }

    /// The line whose runs are `laps`, each with the stop it starts at.
    pub(crate) fn of(mut laps: Laps) -> Circuit {
        let starts = join(&mut laps);
        for (lap, _) in laps.iter_mut().zip(starts).filter(|(_, from)| from.is_some()) {
            lap.remove(lap.iter().position(is_stop).unwrap());
        }
        end_lists(&mut laps, starts);
        Circuit { runs: runs_of(&laps, starts), laps, starts }
    }

    pub fn runs(&self) -> &Runs {
        &self.runs
    }

    /// Every stored id moved along (`Network::append`).
    #[deny(unused_variables)]
    pub(super) fn shift_ids(&mut self, by: &Offsets) {
        let Circuit { laps, starts: _, runs } = self;
        for entry in laps.iter_mut().flatten() {
            match entry {
                Entry::Stop(stop) => by.stop(stop),
                Entry::Via(spot) => by.spot(spot),
            }
        }
        runs.iter_mut().flatten().for_each(|stop| by.stop(stop));
    }

    /// Where in `runs` trains arrive at stop `(r, i)`: at the end of a run where `r` starts at it, else the stop itself.
    pub fn arrival(&self, r: usize, i: usize) -> (usize, usize) {
        self.starts[r].filter(|_| i == 0).map_or((r, i), |from| (from, self.runs[from].len() - 1))
    }

    /// How many stops of run `r` its lap leaves out.
    fn left_out(&self, r: usize) -> usize {
        usize::from(self.starts[r].is_some())
    }

    /// Stop `(r, i)` as trains arrive at it, with the player's choice of platform.
    pub fn arriving(&self, r: usize, i: usize) -> &RunStop {
        let (r, i) = self.arrival(r, i);
        &self.runs[r][i]
    }

    pub fn has_vias(&self) -> bool {
        !self.laps.iter().flatten().all(is_stop)
    }

    /// What stands at place `n`. The places count the lists of run 0 and then run 1, stops and waypoints alike, so an end
    /// and a loop's first stop are one place, where trains arrive at them.
    pub fn nth(&self, n: usize) -> Option<At> {
        let (r, at) = if n < self.laps[0].len() { (0, n) } else { (1, n - self.laps[0].len()) };
        let stops = |lap: &[Entry]| lap.iter().filter(|e| is_stop(e)).count();
        Some(if is_stop(self.laps[r].get(at)?) {
            At::Stop(r, stops(&self.laps[r][..at]) + self.left_out(r))
        } else {
            At::Via(self.laps.iter().flatten().take(n).filter(|e| !is_stop(e)).count())
        })
    }

    /// The place of `at`, either copy of an end.
    pub fn number(&self, at: At) -> Option<usize> {
        let places = self.laps.iter().flatten().enumerate();
        match at {
            At::Via(k) => places.filter(|(_, e)| !is_stop(e)).nth(k).map(|x| x.0),
            At::Stop(r, i) => {
                let (r, i) = self.arrival(r, i);
                let before = if r == 0 { 0 } else { stops_of(&self.laps[0]).count() };
                places.filter(|(_, e)| is_stop(e)).nth(before + i - self.left_out(r)).map(|x| x.0)
            }
        }
    }

    /// The gap a new stop or waypoint next to place `n` goes in, after it unless `before`: its run and hop, and beside a
    /// waypoint behind how many of the hop's. After the last stop of a run that none goes on from, the hop is one past its last.
    pub fn gap_beside(&self, n: usize, before: bool) -> Option<(usize, usize, Option<usize>)> {
        match self.nth(n)? {
            At::Via(k) => {
                let (r, hop, _) = self.all_vias().nth(k)?;
                let ahead = self.all_vias().take(k).filter(|v| (v.0, v.1) == (r, hop)).count();
                Some((r, hop, Some(ahead + usize::from(!before))))
            }
            At::Stop(r, i) if before => Some((r, i.checked_sub(1)?, None)),
            At::Stop(r, i) if i + 1 < self.runs[r].len() => Some((r, i, None)),
            At::Stop(r, i) => Some((0..2).find(|&to| self.starts[to] == Some(r)).map_or((r, i, None), |to| (to, 0, None))),
        }
    }

    /// Run `r`'s waypoints in running order, each with its hop among the run's stops, from 0.
    pub fn vias(&self, r: usize) -> impl Iterator<Item = (usize, TrackSpot)> + '_ {
        vias_of(&self.laps[r], self.left_out(r))
    }

    /// Every waypoint in running order, as (run, hop, spot): the order the app counts them in.
    pub fn all_vias(&self) -> impl Iterator<Item = (usize, usize, TrackSpot)> + '_ {
        (0..2).flat_map(|r| self.vias(r).map(move |(hop, spot)| (r, hop, spot)))
    }

    /// Run `r`'s waypoints as `vias` gives them, but counted in the hops of `stops`: a list of nodes that may hold other
    /// stops than the run's own, or have them in another order. None in a list of under two stops.
    pub(crate) fn vias_along(&self, ground: &impl Ground, r: usize, stops: &[u32]) -> Vec<(usize, TrackSpot)> {
        if stops.len() < 2 || self.laps[r].iter().all(is_stop) {
            return vec![];
        }
        if self.runs[r].iter().map(|s| s.node).eq(stops.iter().copied()) {
            return self.vias(r).collect();
        }
        let by_node = |nodes: &mut dyn Iterator<Item = u32>| [nodes.map(RunStop::auto).collect(), vec![]];
        let was = laps_with(&by_node(&mut self.runs[r].iter().map(|s| s.node)), self.vias(r).map(|(hop, spot)| (0, hop, spot)));
        vias_of(&place(&was, &by_node(&mut stops.iter().copied()), ground)[0], 0).collect()
    }

    /// For a change to which stops there are or their order: each waypoint gets its place among the new ones. An edit calls
    /// it once, with the runs it ends with, since a run emptied and filled again says nothing of where they stood. The same
    /// stations in the same order move none, not even one on a run without stops.
    pub fn set_runs(&mut self, ground: &impl Ground, runs: Runs) {
        let now = Circuit::new(runs);
        let same = |(was, now): (&Vec<RunStop>, &Vec<RunStop>)| was.iter().map(|s| s.serves).eq(now.iter().map(|s| s.serves));
        if self.starts == now.starts && self.runs.iter().zip(&now.runs).all(same) {
            self.restand(&now.runs);
        } else if !self.has_vias() {
            *self = now;
        } else {
            *self = Circuit::of(place(&laps_with(&self.runs, self.all_vias()), &now.runs, ground));
        }
    }

    /// `set_runs` in place.
    pub fn update_runs<T>(&mut self, ground: &impl Ground, f: impl FnOnce(&mut Runs) -> T) -> T {
        let mut runs = self.runs.clone();
        let out = f(&mut runs);
        self.set_runs(ground, runs);
        out
    }

    /// A copy with other runs.
    pub fn with_runs(&self, ground: &impl Ground, runs: Runs) -> Circuit {
        let mut out = self.clone();
        out.set_runs(ground, runs);
        out
    }

    /// Close or keep the line as a loop the player runs one way: `lap`, and no way back. The way back's waypoints go over to
    /// it, but for those on one-way track that it doesn't pass between the same two stops: they come off.
    pub(crate) fn run_once(&mut self, net: &Network, lap: Vec<RunStop>) {
        let serves = |run: &[RunStop]| run.iter().map(|s| s.serves).collect::<Vec<_>>();
        let (out, back) = (serves(&lap), serves(&self.runs[1]));
        let fits = |hop: usize| between(&out, (back.get(hop).copied(), back.get(hop + 1).copied()), hop).is_some();
        // (one whose track is gone comes off with it, `gone_ops`)
        let goes = |v: &TrackSpot| !net.via_live(v) || net.via_two_way(v);
        let vias: Vec<_> = self.all_vias().filter(|(r, hop, v)| *r == 0 || !back.is_empty() && goes(v) || fits(*hop)).collect();
        *self = Circuit::of(laps_with(&self.runs, vias));
        self.set_runs(net, [lap, vec![]]);
    }

    /// The stops of `runs`, each for the one in its place. Trains' arrival at an end counts, not where a run starts.
    fn restand(&mut self, runs: &Runs) {
        for r in 0..2 {
            let at = self.left_out(r);
            stops_mut(&mut self.laps[r]).zip(&runs[r][at..]).for_each(|(s, now)| *s = *now);
        }
        self.stood();
    }

    /// The last step of a change to stops where they stand, which can make a loop of an open line.
    fn stood(&mut self) {
        let was_loop = exact_closed(&self.runs[0]);
        end_lists(&mut self.laps, self.starts);
        self.runs = runs_of(&self.laps, self.starts);
        if exact_closed(&self.runs[0]) != was_loop {
            *self = Circuit::of(laps_with(&self.runs, self.all_vias()));
        }
    }

    /// Change stop `(r, i)` where it stands: where trains arrive at it, whichever run's copy is named.
    pub fn change_stop(&mut self, r: usize, i: usize, f: impl FnOnce(&mut RunStop)) {
        let (r, i) = self.arrival(r, i);
        let at = i - self.left_out(r);
        f(stops_mut(&mut self.laps[r]).nth(at).unwrap());
        self.stood();
    }

    /// Change every stop where it stands, an end once.
    pub fn each_stop(&mut self, f: impl FnMut(&mut RunStop)) {
        self.laps.iter_mut().flat_map(|lap| stops_mut(lap)).for_each(f);
        self.stood();
    }

    /// `runs::settle_auto` by the line's own waypoints. It settles stops where they stand.
    pub fn settle_auto(&mut self, net: &Network, cy_runs: &[Vec<PathEntry>; 2], balloon: bool, exact: bool) {
        let mut runs = self.runs.clone();
        settle_auto(net, &mut runs, cy_runs, balloon, exact, self);
        self.restand(&runs);
    }

    /// Put a waypoint in hop `hop` of run `run`, behind the first `slot` there.
    pub fn insert_via(&mut self, run: usize, hop: usize, slot: usize, spot: TrackSpot) {
        let before = hop + 1 - self.left_out(run);
        insert(&mut self.laps[run], before, slot, Entry::Via(spot));
    }

    /// Put a stop in hop `hop` of run `run`, behind the first `slot` waypoints there.
    pub fn insert_stop(&mut self, run: usize, hop: usize, slot: usize, stop: RunStop) {
        let mut laps = laps_with(&self.runs, self.all_vias());
        insert(&mut laps[run], hop + 1, slot, Entry::Stop(stop));
        *self = Circuit::of(laps);
    }

    /// Take out waypoint `k` of `all_vias`, and say where it stood.
    pub fn remove_via(&mut self, k: usize) -> Option<(usize, usize, TrackSpot)> {
        let was = self.all_vias().nth(k)?;
        let mut i = 0;
        self.retain_vias(|_, _| {
            i += 1;
            i != k + 1
        });
        Some(was)
    }

    /// For a waypoint whose track is numbered or measured anew, never to move it elsewhere.
    pub fn each_spot(&mut self, mut f: impl FnMut(&mut TrackSpot)) {
        for e in self.laps.iter_mut().flatten() {
            if let Entry::Via(spot) = e {
                f(spot);
            }
        }
    }

    /// Keep the waypoints for which `keep(run, spot)` holds.
    pub fn retain_vias(&mut self, mut keep: impl FnMut(usize, &TrackSpot) -> bool) {
        for (r, lap) in self.laps.iter_mut().enumerate() {
            lap.retain(|e| if let Entry::Via(spot) = e { keep(r, spot) } else { true });
        }
    }

    /// The line as pasted: every stop and waypoint numbered anew, those not copied left out.
    pub fn filter_map(&self, stop: impl Fn(&RunStop) -> Option<RunStop>, spot: impl Fn(&TrackSpot) -> Option<TrackSpot>) -> Circuit {
        Circuit::of(laps_with(&self.runs, self.all_vias()).each_ref().map(|lap| lap.iter().filter_map(|e| Some(match e {
            Entry::Stop(s) => Entry::Stop(stop(s)?),
            Entry::Via(v) => Entry::Via(spot(v)?),
        })).collect()))
    }

    /// The loop with its laps the other way round.
    pub fn other_lap_first(&self) -> Circuit {
        let [out, back] = laps_with(&self.runs, self.all_vias());
        Circuit::of([back, out])
    }

    /// A balloon with a longer stem: `stop` for its first stop, and past its last. The old last is where trains stop at the
    /// old first one.
    pub fn grow_stem(&self, stop: RunStop) -> Circuit {
        let mut out = self.clone();
        for lap in out.laps.iter_mut().filter(|lap| lap.iter().any(is_stop)) {
            lap.push(Entry::Stop(stop));
        }
        out.stood();
        out
    }
}

/// What placing a waypoint asks of its track.
pub trait Ground {
    /// Straight-line distance it adds to the way from `a` to `b`, m.
    fn added(&self, spot: &TrackSpot, a: Entry, b: Entry) -> f64;

    /// What it adds behind the first `slot` of the waypoints `held` between stops `a` and `b`.
    fn added_behind(&self, spot: &TrackSpot, [a, b]: [RunStop; 2], held: &[TrackSpot], slot: usize) -> f64 {
        let before = slot.checked_sub(1).map_or(Entry::Stop(a), |k| Entry::Via(held[k]));
        self.added(spot, before, held.get(slot).map_or(Entry::Stop(b), |v| Entry::Via(*v)))
    }
}

impl Ground for Network {
    fn added(&self, spot: &TrackSpot, a: Entry, b: Entry) -> f64 {
        if self.via_live(spot) { self.added_between_m(self.via_xy(spot), a, b) } else { 0.0 }
    }
}

/// How many of a gap's waypoints, in order, trains pass before the stops put into it: the split that adds least straight way,
/// from what each adds before and after them. Level, before.
pub(crate) fn passed_before(added: &[(f64, f64)]) -> usize {
    let cost = |k: usize| added[..k].iter().map(|x| x.0).sum::<f64>() + added[k..].iter().map(|x| x.1).sum::<f64>();
    (0..=added.len()).rev().min_by(|&i, &j| cost(i).total_cmp(&cost(j))).unwrap_or(0)
}

/// The first and last of the hops some waypoints go in, the same where no stops come between.
pub(crate) struct Found {
    pub first: usize,
    pub last: usize,
    /// The list has their stops the other way round, so they come in reverse order.
    turned: bool,
    /// They go behind the hop's other waypoints.
    behind: bool,
}

impl Found {
    fn hops(first: usize, last: usize) -> Found {
        Found { first, last, turned: false, behind: false }
    }
}

/// The hops of `stops` between `p` and a later `q`, those nearest to hop `idx`, the narrower of two as near. A loop's first
/// stop is its last too, so with no `p` right before `q` but `q` right before `p`, it has them the other way round.
fn between(stops: &[u32], (p, q): (Option<u32>, Option<u32>), idx: usize) -> Option<(usize, usize)> {
    let (p, q) = (p?, q?);
    let has = |a, b| stops.windows(2).any(|w| w == [a, b]);
    if stops_closed(stops) && !has(p, q) && has(q, p) {
        return None;
    }
    let at = |s: u32| (0..stops.len()).filter(move |&i| stops[i] == s);
    let (i, j) = at(p)
        .flat_map(|i| at(q).filter(move |&j| j > i).map(move |j| (i, j)))
        .min_by_key(|&(i, j)| (i.abs_diff(idx) + j.abs_diff(idx + 1), j - i))?;
    Some((i, j - 1))
}

/// Where in `stops`, two or more, the waypoints go that were in hop `idx` of another list, between its stops `p` and `q`:
/// between them, also turned round, else right after `p`, else right before `q`.
pub(crate) fn find_hop(stops: &[u32], (p, q): (Option<u32>, Option<u32>), idx: usize) -> Found {
    let last = stops.len() - 2;
    if let Some((first, last)) = between(stops, (p, q), idx) {
        return Found::hops(first, last);
    }
    let hop = |k: usize| Found::hops(k, k);
    let mirror = last.saturating_sub(idx);
    if let Some(k) = (0..=last).filter(|&k| (Some(stops[k]), Some(stops[k + 1])) == (q, p)).min_by_key(|&k| k.abs_diff(mirror)) {
        return Found { turned: true, ..hop(k) };
    }
    // (a loop's first and last stop are one: a hop leaves the first and arrives at the last)
    let after = (0..stops.len()).filter(|&i| Some(stops[i]) == p).min_by_key(|&i| (i > last, i.abs_diff(idx)));
    let before = (0..stops.len()).filter(|&i| Some(stops[i]) == q).min_by_key(|&i| (i == 0, i.abs_diff(idx + 1)));
    match (after, before) {
        (Some(i), _) => hop(i.min(last)),
        (None, Some(j)) => Found { behind: true, ..hop(j.saturating_sub(1)) },
        (None, None) => hop(0),
    }
}

/// Where in `now` the two stops around hop `h` of `was` are, the nearest that `now` still has, if stops were only taken off
/// and put in: those left in their old order, even where one put in (a loop's second pass) reads as the turned pair.
fn around(was: &[u32], now: &[u32], h: usize) -> Option<(usize, usize)> {
    let mut next = 0;
    let at = was.iter().enumerate().filter(|(_, s)| now.contains(s)).map(|(k, s)| {
        next += now[next..].iter().position(|t| t == s)? + 1;
        Some((k, next - 1))
    }).collect::<Option<Vec<_>>>()?;
    let i = at.iter().rev().find(|x| x.0 <= h)?.1;
    Some((i, at.iter().find(|x| x.0 > h)?.1))
}

/// `laps`' waypoints among the stops of `runs`. A change at one place moves none: each run is held against itself by the
/// stations it stops for, and a waypoint between two stops of the common start or end stays between them. Only where stops
/// come in another order is a waypoint looked up by its two stops, in its own run first. The other run's say nothing of
/// where they are among a run's own, so each goes where it adds least straight way, behind the one before it.
fn place(laps: &Laps, runs: &Runs, ground: &impl Ground) -> Laps {
    let stops = runs.each_ref().map(|run| run.iter().map(|s| s.serves).collect::<Vec<_>>());
    let mut out: Vec<(usize, usize, bool, usize, TrackSpot)> = vec![];
    for r in 0..2 {
        let was: Vec<u32> = stops_of(&laps[r]).map(|s| s.serves).collect();
        let now = &stops[r];
        let (n, m) = (was.len(), now.len());
        let start = was.iter().zip(now).take_while(|(a, b)| a == b).count();
        let end = was[start..].iter().rev().zip(now[start..].iter().rev()).take_while(|(a, b)| a == b).count();
        let vias: Vec<_> = vias_of(&laps[r], 0).collect();
        for vias in vias.chunk_by(|a, b| a.0 == b.0) {
            let h = vias[0].0;
            let (to, found) = if n == 0 && m == 0 || stops.iter().all(|s| s.len() < 2) {
                // (they wait until the run gets stops)
                (r, Found::hops(0, 0))
            } else if h + 1 < start {
                (r, Found::hops(h, h))
            } else if h + 1 < n && h + end >= n {
                (r, Found::hops(h + m - n, h + m - n))
            } else if h + 1 < n && start > 0 && end > 0 && (start + end == n || start + end == m) {
                // (stops were only put in there, or only taken out)
                (r, Found::hops(start - 1, m - end - 1))
            } else if let Some((i, j)) = around(&was, now, h) {
                (r, Found::hops(i, j - 1))
            } else {
                let across = if r == 1 { stops[0].len().saturating_sub(2).saturating_sub(h) } else { h };
                let pair = (was.get(h).copied(), was.get(h + 1).copied());
                let own = if m >= 2 { r } else { 1 - r };
                let (to, idx) = [(r, h), (1 - r, across)].into_iter().find(|&(to, idx)| between(&stops[to], pair, idx).is_some()).unwrap_or((own, h));
                let left = |s: &u32| stops[to].contains(s);
                let earlier = || was[..h].iter().rev().copied().find(left);
                let p = pair.0.filter(left).or_else(|| if pair.1.is_some_and(|q| left(&q)) { None } else { earlier() });
                (to, find_hop(&stops[to], (p, pair.1), idx))
            };
            let added = |k: usize, v: &TrackSpot| ground.added(v, Entry::Stop(runs[to][k]), Entry::Stop(runs[to][k + 1]));
            let before = if found.first == found.last {
                vias.len()
            } else {
                passed_before(&vias.iter().map(|(_, v)| (added(found.first, v), added(found.last, v))).collect::<Vec<_>>())
            };
            let at = out.len();
            out.extend(vias.iter().enumerate().map(|(i, x)| (to, if i < before { found.first } else { found.last }, found.behind, r, x.1)));
            if found.turned {
                out[at..].reverse();
            }
        }
    }
    out.sort_by_key(|o| (o.0, o.1, o.2));
    let hops = out.chunk_by(|a, b| (a.0, a.1) == (b.0, b.1)).flat_map(|hop| {
        let (to, k, ..) = hop[0];
        let of = |own: bool| hop.iter().filter(move |o| (o.3 == to) == own).map(|o| o.4);
        let mut vias: Vec<TrackSpot> = of(true).collect();
        let mut from = 0;
        for v in of(false) {
            let slot = runs[to].get(k..k + 2).map_or(vias.len(), |ends| {
                let added = |slot: usize| ground.added_behind(&v, [ends[0], ends[1]], &vias, slot);
                (from..=vias.len()).rev().min_by(|&i, &j| added(i).total_cmp(&added(j))).unwrap()
            });
            vias.insert(slot, v);
            from = slot + 1;
        }
        vias.into_iter().map(move |v| (to, k, v))
    });
    laps_with(runs, hops)
}

impl Network {
    /// Line `l`'s stops and waypoints; none for a line that isn't there.
    pub fn circuit(&self, l: u32) -> &Circuit {
        static NONE: Circuit = Circuit { laps: [vec![], vec![]], starts: [None; 2], runs: [vec![], vec![]] };
        self.line_circuit.get(l as usize).unwrap_or(&NONE)
    }

    pub fn set_line_runs(&mut self, l: u32, runs: Runs) {
        let mut circuit = std::mem::take(&mut self.line_circuit[l as usize]);
        circuit.set_runs(self, runs);
        self.line_circuit[l as usize] = circuit;
    }

    pub fn update_line_runs<T>(&mut self, l: u32, f: impl FnOnce(&mut Runs) -> T) -> T {
        let mut runs = self.line_circuit[l as usize].runs.clone();
        let out = f(&mut runs);
        self.set_line_runs(l, runs);
        out
    }

    pub fn each_line_stop(&mut self, l: u32, f: impl FnMut(&mut RunStop)) {
        self.line_circuit[l as usize].each_stop(f)
    }
}
