//! A rail line's stops and waypoints (`LineData::circuit`, `Network::line_circuit`): one list per run, in the order trains
//! pass them, a waypoint an entry among the stops. An open line's lists hold every stop once, where trains come to it: a
//! run starts at the other one's last stop. The fields are private, so a line is written through the doors here:
//! those that keep every stop where it is in the order leave the waypoints alone, and those that set the runs anew give
//! each waypoint its place among the new stops (`place`).

use super::net::{Network, PathEntry};
use super::runs::{exact_closed, settle_auto, stops_closed, Pin, RunStop, Runs};
use super::vias::TrackSpot;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Entry {
    Stop(RunStop),
    Via(TrackSpot),
}

/// The runs a line's trains make (`0` out, `1` back; run 1 empty on a loop run one way), each with its waypoints.
pub type Laps = [Vec<Entry>; 2];

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Circuit {
    laps: Laps,
    /// Each run starts at the other's last stop, which `laps` leaves out there (`join`). A loop's lists can hold the same
    /// stops, so it can't be told from them.
    joined: bool,
    /// `laps` without the waypoints and with the stop each run starts at, for the many readers of the stops alone
    /// (`runs_of`). `LineData::stops` is a view of it, written by `LineData::sync_stops`. Saved in `LRS1`.
    runs: Runs,
    /// The stops either side of a waypoint on one-way track came the other way round when the runs were last set, so no
    /// train can pass it between them. `settle_edit` refuses such an edit.
    against: bool,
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

/// Make each run of an open line start at the stop the other one ends at, and say whether they do. One stop missing from
/// the other run is put there, and a stop put in as an end isn't one-way and keeps only a platform the player chose. That
/// platform wins over an automatic one, whichever copy has it, and stays with the copy trains arrive at. False for the
/// lists that stand as they are: a loop, a line without a way back, and one stop with nowhere else to go.
fn join(laps: &mut Laps) -> bool {
    let runs = laps.each_ref().map(|lap| stops_of(lap).collect::<Vec<_>>());
    let [n0, n1] = runs.each_ref().map(Vec::len);
    if n0 == 0 || n1 == 0 || exact_closed(&runs[0]) {
        return false;
    }
    let first = runs[0][0];
    if (n0 == 1 || n1 == 1) && runs.iter().flatten().all(|s| s.node == first.node) {
        if n0 == n1 && first.same_plat(&runs[1][0]) {
            *stops_mut(&mut laps[0]).next().unwrap() = first.prefer_pinned(runs[1][0]);
            laps[1].retain(|e| !is_stop(e));
        }
        return false;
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
            let s = if s.is_pinned() { s } else { RunStop { serves: s.serves, ..RunStop::auto(s.node) } };
            if from == out { laps[back].insert(0, Entry::Stop(s)) } else { laps[out].push(Entry::Stop(s)) }
            s
        };
        *stops_mut(&mut laps[out]).next_back().unwrap() = shared;
        *stops_mut(&mut laps[back]).next().unwrap() = RunStop { pin: Pin::Auto, ..shared };
    }
    true
}

fn runs_of(laps: &Laps, joined: bool) -> Runs {
    [0, 1].map(|r| {
        let start = joined.then(|| RunStop { pin: Pin::Auto, ..stops_of(&laps[1 - r]).next_back().unwrap() });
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

impl Circuit {
    /// A line without waypoints.
    pub fn new(runs: Runs) -> Circuit {
        Circuit::of(laps_with(&runs, []))
    }

    /// The line whose runs are `laps`, each with the stop it starts at.
    pub(crate) fn of(mut laps: Laps) -> Circuit {
        let joined = join(&mut laps);
        if joined {
            for lap in &mut laps {
                lap.remove(lap.iter().position(is_stop).unwrap());
            }
        }
        Circuit { runs: runs_of(&laps, joined), laps, joined, against: false }
    }

    /// The same edited line with `laps` for its lists.
    pub(crate) fn relaid(&self, laps: Laps) -> Circuit {
        Circuit { against: self.against, ..Circuit::of(laps) }
    }

    /// The line as it is stored: the next edit starts from it.
    pub(crate) fn stored(self) -> Circuit {
        Circuit { against: false, ..self }
    }

    pub fn runs(&self) -> &Runs {
        &self.runs
    }

    /// Where in `runs` trains arrive at stop `(r, i)`: the other run's last where `r` starts at it, else the stop itself.
    pub fn arrival(&self, r: usize, i: usize) -> (usize, usize) {
        if self.joined && i == 0 { (1 - r, self.runs[1 - r].len() - 1) } else { (r, i) }
    }

    /// Stop `(r, i)` as trains arrive at it, with the player's choice of platform.
    pub fn arriving(&self, r: usize, i: usize) -> &RunStop {
        let (r, i) = self.arrival(r, i);
        &self.runs[r][i]
    }

    pub fn has_vias(&self) -> bool {
        !self.laps.iter().flatten().all(is_stop)
    }

    /// Run `r`'s waypoints in running order, each with its hop among the run's stops, from 0.
    pub fn vias(&self, r: usize) -> impl Iterator<Item = (usize, TrackSpot)> + '_ {
        vias_of(&self.laps[r], usize::from(self.joined))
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
        vias_of(&place(&was, &by_node(&mut stops.iter().copied()), ground).0[0], 0).collect()
    }

    pub(crate) fn against(&self) -> bool {
        self.against
    }

    /// For a change to which stops there are or their order: each waypoint gets its place among the new ones. An edit calls
    /// it once, with the runs it ends with, since a run emptied and filled again says nothing of where they stood. The same
    /// stations in the same order move none, not even one on a run without stops.
    pub fn set_runs(&mut self, ground: &impl Ground, runs: Runs) {
        let now = Circuit::new(runs);
        let same = |(was, now): (&Vec<RunStop>, &Vec<RunStop>)| was.iter().map(|s| s.serves).eq(now.iter().map(|s| s.serves));
        if self.joined == now.joined && self.runs.iter().zip(&now.runs).all(same) {
            self.restand(&now.runs);
        } else if !self.has_vias() {
            *self = now;
        } else {
            let (laps, against) = place(&laps_with(&self.runs, self.all_vias()), &now.runs, ground);
            *self = Circuit { against: self.against || against, ..Circuit::of(laps) };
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

    /// The stops of `runs`, each for the one in its place. Trains' arrival at an end counts, not where a run starts.
    fn restand(&mut self, runs: &Runs) {
        for (lap, run) in self.laps.iter_mut().zip(runs) {
            stops_mut(lap).zip(&run[usize::from(self.joined)..]).for_each(|(s, now)| *s = *now);
        }
        self.stood();
    }

    /// The last step of a change to stops where they stand. One that makes a loop of an open line gives each run a start of
    /// its own, and one that opens a loop shares its ends.
    fn stood(&mut self) {
        let was_loop = exact_closed(&self.runs[0]);
        self.runs = runs_of(&self.laps, self.joined);
        if exact_closed(&self.runs[0]) != was_loop {
            *self = self.relaid(laps_with(&self.runs, self.all_vias()));
        }
    }

    /// Change stop `(r, i)` where it stands: where trains arrive at it, whichever run's copy is named.
    pub fn change_stop(&mut self, r: usize, i: usize, f: impl FnMut(&mut RunStop)) {
        self.change_stops(r, &[i], f);
    }

    /// `change_stop` for several stops of run `r` as one change: a loop's two ends, changed one by one, would open it.
    pub fn change_stops(&mut self, r: usize, at: &[usize], mut f: impl FnMut(&mut RunStop)) {
        for &i in at {
            let (r, i) = self.arrival(r, i);
            f(stops_mut(&mut self.laps[r]).nth(i - usize::from(self.joined)).unwrap());
        }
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
        insert(&mut self.laps[run], hop + 1 - usize::from(self.joined), slot, Entry::Via(spot));
    }

    /// Put a stop in hop `hop` of run `run`, behind the first `slot` waypoints there.
    pub fn insert_stop(&mut self, run: usize, hop: usize, slot: usize, stop: RunStop) {
        let mut laps = laps_with(&self.runs, self.all_vias());
        insert(&mut laps[run], hop + 1, slot, Entry::Stop(stop));
        *self = self.relaid(laps);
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

    /// A balloon with a longer stem: `stop` for its first stop, and past its last. The old last is where trains stop at the
    /// old first one.
    pub fn grow_stem(&self, stop: RunStop) -> Circuit {
        let mut laps = self.laps.clone();
        for lap in laps.iter_mut() {
            if let Some(first) = lap.iter_mut().find(|e| matches!(e, Entry::Stop(_))) {
                *first = Entry::Stop(stop);
                lap.push(Entry::Stop(stop));
            }
        }
        self.relaid(laps)
    }
}

/// What placing a waypoint asks of its track.
pub trait Ground {
    /// Whether trains can pass it either way, so no order of its stops is against it.
    fn two_way(&self, spot: &TrackSpot) -> bool;
    /// Straight-line distance it adds to the way from node `a` to node `b`, m.
    fn added(&self, spot: &TrackSpot, a: u32, b: u32) -> f64;
}

impl Ground for Network {
    fn two_way(&self, spot: &TrackSpot) -> bool {
        // (one whose track is gone comes off with it, `gone_ops`)
        !self.via_live(spot) || self.via_two_way(spot)
    }

    fn added(&self, spot: &TrackSpot, a: u32, b: u32) -> f64 {
        if self.via_live(spot) { self.via_hop_added_m(self.via_xy(spot), a, b) } else { 0.0 }
    }
}

/// How many of a gap's waypoints, in order, trains pass before the stops put into it: the split that adds least straight way,
/// from what each adds before and after them. Level, before.
pub(crate) fn passed_before(added: &[(f64, f64)]) -> usize {
    let cost = |k: usize| added[..k].iter().map(|x| x.0).sum::<f64>() + added[k..].iter().map(|x| x.1).sum::<f64>();
    (0..=added.len()).rev().min_by(|&i, &j| cost(i).total_cmp(&cost(j))).unwrap_or(0)
}

/// A run to find a waypoint's place in: its stops as they are told apart, and the nodes they are measured from.
struct Hops<'a> {
    stops: &'a [u32],
    nodes: &'a [u32],
}

impl Hops<'_> {
    fn count(&self) -> usize {
        self.stops.len().saturating_sub(1)
    }

    fn pair(&self, k: usize) -> (u32, u32) {
        (self.stops[k], self.stops[k + 1])
    }

    fn least(&self, ground: &impl Ground, spot: &TrackSpot, hops: std::ops::Range<usize>) -> usize {
        let lo = hops.start;
        hops.min_by(|&i, &j| ground.added(spot, self.nodes[i], self.nodes[i + 1]).total_cmp(&ground.added(spot, self.nodes[j], self.nodes[j + 1]))).unwrap_or(lo)
    }

    /// The hop between stop `a` and a later `b` nearest to hop `idx`, the narrower of two as near; with stops between them the
    /// one that adds least. A loop's first stop is its last too, so with no `a` right before `b` but `b` right before `a`, it
    /// has them the other way round.
    fn between(&self, ground: &impl Ground, spot: &TrackSpot, (a, b): (u32, u32), idx: usize) -> Option<usize> {
        let has = |p| (0..self.count()).any(|k| self.pair(k) == p);
        if stops_closed(self.stops) && !has((a, b)) && has((b, a)) {
            return None;
        }
        let at = |s: u32| self.stops.iter().enumerate().filter(move |x| *x.1 == s).map(|x| x.0);
        let (i, j) = at(a)
            .flat_map(|i| at(b).filter(move |&j| j > i).map(move |j| (i, j)))
            .min_by_key(|&(i, j)| (i.abs_diff(idx) + j.abs_diff(idx + 1), j - i))?;
        Some(self.least(ground, spot, i..j))
    }

    /// The hop from `b` straight to `a`, nearest to where hop `idx` is in the run turned round.
    fn turned(&self, (a, b): (u32, u32), idx: usize) -> Option<usize> {
        let mirror = self.count().saturating_sub(1).saturating_sub(idx);
        (0..self.count()).filter(|&k| self.pair(k) == (b, a)).min_by_key(|&k| k.abs_diff(mirror))
    }

    /// The hop nearest to where a waypoint was, by whichever of its two stops is left, and whether it goes behind that hop's
    /// others. A loop's first stop is its last too: a hop leaves the first and arrives at the last.
    fn near(&self, ground: &impl Ground, spot: &TrackSpot, (a, b): (Option<u32>, Option<u32>), idx: usize) -> (usize, bool) {
        let (n, hops) = (self.stops.len(), self.count());
        let left = a.and_then(|a| (0..n - 1).filter(|&i| self.stops[i] == a).min_by_key(|&i| i.abs_diff(idx)).or((self.stops[n - 1] == a).then_some(n - 1)));
        let right = b.and_then(|b| (1..n).filter(|&i| self.stops[i] == b).min_by_key(|&i| i.abs_diff(idx + 1)).or((self.stops[0] == b).then_some(0)));
        match (left, right) {
            (Some(i), Some(j)) => {
                let lo = i.min(j).min(hops - 1);
                (self.least(ground, spot, lo..i.max(j).max(lo + 1)), false)
            }
            (Some(i), None) => (i.min(hops - 1), false),
            (None, Some(j)) => (j.saturating_sub(1), j == n - 1),
            (None, None) => (self.least(ground, spot, 0..hops), false),
        }
    }
}

/// The hop of `stops`, two or more, for a waypoint that was in hop `idx` of another list, between the stops `pair`.
pub(crate) fn hop_between(ground: &impl Ground, stops: &[u32], spot: &TrackSpot, pair: (u32, u32), idx: usize) -> usize {
    let hops = Hops { stops, nodes: stops };
    let turned = || ground.two_way(spot).then(|| hops.turned(pair, idx)).flatten();
    hops.between(ground, spot, pair, idx).or_else(turned).unwrap_or_else(|| hops.near(ground, spot, (Some(pair.0), Some(pair.1)), idx).0)
}

/// `laps`' waypoints among the stops of `runs`, and whether one on one-way track has its two stops the other way round now
/// (`Circuit::against`). A change at one place moves none: each run is held against itself by the stations it stops for, and
/// a waypoint between two stops of the common start or end stays between them. Only where stops come in another order is
/// a waypoint looked up by its two stops, in its own run first.
fn place(laps: &Laps, runs: &Runs, ground: &impl Ground) -> (Laps, bool) {
    let stops = runs.each_ref().map(|run| run.iter().map(|s| s.serves).collect::<Vec<_>>());
    let nodes = runs.each_ref().map(|run| run.iter().map(|s| s.node).collect::<Vec<_>>());
    let hops = |r: usize| Hops { stops: &stops[r], nodes: &nodes[r] };
    let runs_twice = |r: usize| stops[r].len() >= 2;
    let mut against = false;
    // (run, hop, behind the hop's others, turned round, spot)
    let mut out: Vec<(usize, usize, bool, bool, TrackSpot)> = vec![];
    for r in 0..2 {
        let was: Vec<u32> = laps[r].iter().filter_map(|e| if let Entry::Stop(s) = e { Some(s.serves) } else { None }).collect();
        let now = &stops[r];
        let (n, m) = (was.len(), now.len());
        let start = was.iter().zip(now).take_while(|(a, b)| a == b).count();
        let end = was[start..].iter().rev().zip(now[start..].iter().rev()).take_while(|(a, b)| a == b).count();
        let one_gap = start > 0 && end > 0;
        let (gone, put) = (n - start - end, m - start - end);
        let before = if one_gap && gone == 0 && put > 0 {
            let side = |i: usize, v: &TrackSpot| ground.added(v, nodes[r][i], nodes[r][i + 1]);
            passed_before(&vias_of(&laps[r], 0).filter(|x| x.0 + 1 == start).map(|(_, v)| (side(start - 1, &v), side(start - 1 + put, &v))).collect::<Vec<_>>())
        } else {
            0
        };
        let mut nth = 0;
        for (h, spot) in vias_of(&laps[r], 0) {
            let pair = (was.get(h).copied(), was.get(h + 1).copied());
            // (a run without stops, before and after, keeps its waypoints until it gets some)
            let kept = if m == 1 || n == 0 && m == 0 {
                Some(0)
            } else if pair.1.is_none() || m < 2 {
                None
            } else if h + 1 < start {
                Some(h)
            } else if h + end >= n {
                Some(h + m - n)
            } else if one_gap && put == 0 {
                Some(start - 1)
            } else if one_gap && gone == 0 {
                nth += 1;
                Some(if nth <= before { start - 1 } else { start - 1 + put })
            } else {
                None
            };
            if let Some(hop) = kept {
                out.push((r, hop, false, false, spot));
                continue;
            }
            let (own, other) = (runs_twice(r), runs_twice(1 - r));
            if !own && !other {
                out.push((r, 0, false, false, spot));
                continue;
            }
            let two_way = ground.two_way(&spot);
            if let (Some(a), Some(b)) = pair {
                let forward = |r: usize, idx: usize| runs_twice(r).then(|| hops(r).between(ground, &spot, (a, b), idx)).flatten().map(|k| (r, k));
                let across = if r == 1 { stops[0].len().saturating_sub(2).saturating_sub(h) } else { h };
                if let Some((r, k)) = forward(r, h).or_else(|| forward(1 - r, across)) {
                    out.push((r, k, false, false, spot));
                    continue;
                }
                let by = if own { r } else { 1 - r };
                if let Some(k) = two_way.then(|| hops(by).turned((a, b), h)).flatten() {
                    let at = out.iter().position(|o| (o.0, o.1, o.3) == (by, k, true)).unwrap_or(out.len());
                    out.insert(at, (by, k, false, true, spot));
                    continue;
                }
                against |= !two_way && own && stops[r].contains(&a) && stops[r].contains(&b);
            }
            if !own && !two_way {
                out.push((r, 0, false, false, spot));
                continue;
            }
            let by = if own { r } else { 1 - r };
            let (k, behind) = hops(by).near(ground, &spot, pair, h);
            out.push((by, k, behind, false, spot));
        }
    }
    out.sort_by_key(|o| (o.0, o.1, o.2));
    (laps_with(runs, out.into_iter().map(|o| (o.0, o.1, o.4))), against)
}

impl Network {
    /// Line `l`'s stops and waypoints; none for a line that isn't there.
    pub fn circuit(&self, l: u32) -> &Circuit {
        static NONE: Circuit = Circuit { laps: [vec![], vec![]], joined: false, runs: [vec![], vec![]], against: false };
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
