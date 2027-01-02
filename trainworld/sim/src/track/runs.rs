//! T-5416: single per-run stop list (`RunStop`) for every rail line,
//! and the sole writer (`LineData::sync_stops`) of the derived `stops` view.

use std::f64::consts::PI;
use std::ops::Range;

use super::complexes::ComplexesOnce;
use super::circuit::Circuit;
use super::vias::HopVia;
use super::net::{CycleInput, LineData, LineView, Network, PathEntry, RunRules};

/// Whether a station-id slice forms a closed loop.
pub fn stops_closed(s: &[u32]) -> bool {
    s.len() >= 3 && s[0] == s[s.len() - 1]
}

/// Whether `run[i]` is where a loop's lap starts: its closing stop again.
pub(crate) fn lap_start(run: &[RunStop], i: usize) -> bool {
    i == 0 && exact_closed(run)
}

/// Whether stop `(r, i)` of an exact rail line has no side set yet (`EXACT_ONLY`), where trains arrive at it, nor a list
/// of platforms.
pub(crate) fn exact_stop_blank(c: &Circuit, r: usize, i: usize) -> bool {
    let s = c.runs()[r][i];
    c.arrival(r, i) == (r, i) && s.lit == 0 && s.side == EXACT_ONLY
}

/// Fill every side-blank stop of an exact rail line with `facing_stand` as `Pin::Auto`.
pub(crate) fn fill_exact_blanks(net: &Network, c: &mut Circuit) -> bool {
    let mut changed = false;
    for r in 0..2 {
        for i in 0..c.runs()[r].len() {
            if !exact_stop_blank(c, r, i) {
                continue;
            }
            let run = &c.runs()[r];
            let prev = i.checked_sub(1).map(|k| run[k].node);
            if let Some((side, place)) = net.facing_stand(run[i].node, prev, run.get(i + 1).map(|s| s.node)) {
                c.change_stop(r, i, |s| {
                    if s.is_pinned() && s.node != s.serves {
                        s.serves = s.node;
                    }
                    s.put(s.node, side, place);
                    s.pin = Pin::Auto;
                });
                changed = true;
            }
        }
    }
    changed
}

/// Arrival side for a single-platform / non-sided station (`line_platforms`, `platform_stop`, `RunStop::side`).
pub const EXACT_ONLY: u8 = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Pin {
    Auto = 0,
    Pinned = 1,
}

const _: () = assert!(super::tracks::MAX_TRACKS <= u16::BITS as usize);

/// Platform key `p` as `RunStop::lit` holds it.
fn bit(p: u8) -> u16 {
    1u16.checked_shl(p as u32).unwrap_or(0)
}

/// One stop of one run: where the train stops, and whether the player chose it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RunStop {
    pub stop_s: Option<u32>,
    pub node: u32,
    /// Arrival side: 0, 1 or `EXACT_ONLY` (2).
    pub side: u8,
    /// Platform key (`PlatformAt::place`, stable across piece splits).
    pub place: Option<u8>,
    pub pin: Pin,
    /// The platforms of `node` trains turn back on at a line's end, a bit per key. 0 for no list: they use `place` alone,
    /// and may turn past it. `place` is the one of them the line's route comes in on, none until a route finds one.
    pub lit: u16,
    /// The player set this stop one-way; its station's other run doesn't stop here.
    pub one: bool,
    /// Station this stop is listed as (`== node` except a stand-in, today's `picks`).
    pub serves: u32,
}

/// Where a stop may stand: its `node`, its `serves` station (`== node` when pinned or not a stand-in),
/// and when pinned the side it must stand at (`EXACT_ONLY` for either) and its platforms, a bit per key (0 for any).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stand {
    pub node: u32,
    pub serves: u32,
    pub pinned: Option<(u8, u16)>,
    pub side: Option<u8>,
}

impl Stand {
    /// The station nodes a train may stand at for this stop.
    pub(crate) fn places(&self) -> [u32; 2] {
        [self.node, self.serves]
    }

    /// Whether the stop leaves the route no platform to choose.
    pub(crate) fn fixed(&self) -> bool {
        self.pinned.is_some_and(|(_, keys)| keys.count_ones() < 2)
    }

    pub(crate) fn matches_node(&self, node: u32) -> bool {
        self.places().contains(&node)
    }
}

/// R24: whether a train arriving on `entry` may stand at `stand`, returning `(node, side, place)` where it stands.
pub fn stand_at(net: &Network, stand: &Stand, entry: PathEntry) -> Option<(u32, u8, Option<u8>)> {
    let node = net.path_nodes(entry).1;
    stand.matches_node(node).then_some(())?;
    stand_on(net, stand, node, net.arrive_side(entry)?, net.entry_track(entry)?)
}

/// Each time a train running `path` passes `node` at a platform it can stop at (R24): its arrival side and platform there.
pub(crate) fn path_passes<'a>(net: &'a Network, path: &'a [PathEntry], node: u32) -> impl Iterator<Item = (u8, Option<u8>)> + 'a {
    let stand = RunStop::auto(node).stand();
    path.iter().filter_map(move |&e| stand_at(net, &stand, e)).map(|(_, side, place)| (side, place)).filter(move |&(side, _)| net.one_side(node).is_none_or(|w| w == side))
}

/// Whether a train running `path` passes `node` at a platform it can stop at (R24).
pub(crate) fn path_stands(net: &Network, path: &[PathEntry], node: u32) -> bool {
    path_passes(net, path, node).next().is_some()
}

/// Turn a stored stand-in at `station` (`node == station && serves != station`) into its own stop in the same place
/// in that run; returns `None` if `station` is not standing in for another stop.
pub(crate) fn stand_in_to_stop(runs: &Runs, station: u32) -> Option<Runs> {
    if !runs.iter().flatten().any(|s| s.node == station && s.serves != station) {
        return None;
    }
    let mut out = runs.clone();
    for r in &mut out {
        for s in r.iter_mut() {
            if s.node == station && s.serves != station {
                s.serves = station;
            }
        }
    }
    Some(out)
}

/// Load-only repair for open simple lines: for each middle stop in `want` that `runs[r]` should make and that `path`
/// doesn't stand at (`path_stands`), store the nearest complex neighbor serving that way that `path` does stand at
/// (preferring `picks` where `path` stands at it), unless listed in `stops` or already taken. Only adds or moves,
/// never drops. Returns whether `runs[r]` changed.
pub(crate) fn stops_on_route(
    net: &Network,
    runs: &mut Runs,
    r: usize,
    stops: &[u32],
    path: &[PathEntry],
    want: &[u32],
    picks: &[(u32, u32)],
    cx: &ComplexesOnce,
) -> bool {
    if path.is_empty() || stops.len() < 3 || stops_closed(stops) || want.is_empty() {
        return false;
    }
    let (first, last) = (stops[0], stops[stops.len() - 1]);
    if !want.iter().any(|&st| st != first && st != last && net.node_ok(st) && net.way_limited(st)) {
        return false;
    }
    let mut taken: Vec<u32> = vec![];
    for s in runs.iter().flatten() {
        if s.node != s.serves && !taken.contains(&s.node) {
            taken.push(s.node);
        }
    }
    let mut changed = false;
    for &st in want {
        if st == first || st == last || !net.node_ok(st) || !net.way_limited(st) {
            continue;
        }
        let existing = runs[r].iter().position(|s| s.serves == st);
        if let Some(idx) = existing {
            let cur = runs[r][idx];
            if cur.is_pinned() || path_stands(net, path, cur.node) {
                continue;
            }
        } else if !runs[1 - r].iter().any(|s| s.serves == st && s.node == st) && path_stands(net, path, st) {
            continue;
        }
        let group = net.way_group(st, cx);
        let picked = picks.iter().filter(|x| x.0 == st).map(|x| x.1)
            .filter(|m| group.contains(m))
            .chain(group.iter().copied())
            .find(|&m| !stops.contains(&m) && !taken.contains(&m) && path_stands(net, path, m));
        let Some(m) = picked else { continue };
        if let Some(idx) = existing {
            runs[r][idx] = RunStop { stop_s: runs[r][idx].stop_s, serves: st, ..RunStop::auto(m) };
        } else {
            let Some(k) = stops.iter().position(|&x| x == st) else { continue };
            let pos = runs[r].iter().position(|s| {
                stops.iter().position(|&x| x == s.serves).is_some_and(|i| if r == 0 { i > k } else { i < k })
            }).unwrap_or(runs[r].len());
            runs[r].insert(pos, RunStop { serves: st, ..RunStop::auto(m) });
        }
        taken.push(m);
        changed = true;
    }
    changed
}

pub(crate) fn stand_on(net: &Network, stand: &Stand, arr: u32, side: u8, t: super::compile::TrackId) -> Option<(u32, u8, Option<u8>)> {
    if !stand.matches_node(arr) || stand.side.is_some_and(|s| s != side && net.can_one_stop(stand.serves)) || net.stop_point(arr, side, t).is_none() {
        return None;
    }
    let place = net.arrive_place(arr, side, t);
    if let Some((p_side, keys)) = stand.pinned {
        if arr != stand.node || (p_side < EXACT_ONLY && side != p_side) {
            return None;
        }
        if keys != 0 && place.is_some_and(|x| keys & bit(x) == 0) {
            return None;
        }
    }
    Some((arr, side, place))
}

impl RunStop {
    // A loop can run back over the outward stops in reverse without listing its own stops.
    pub(in crate::track) fn arrival(run: &[Self], i: usize) -> Option<&Self> {
        run.get(i).filter(|_| i > 0)
    }

    pub fn auto(node: u32) -> Self { Self { stop_s: None, node, side: EXACT_ONLY, place: None, pin: Pin::Auto, lit: 0, one: false, serves: node } }
    pub fn pinned(node: u32, side: u8, place: Option<u8>) -> Self { Self { stop_s: None, node, side, place, pin: Pin::Pinned, lit: 0, one: false, serves: node } }
    /// The player's choice of one platform for this stop.
    pub(crate) fn pin_to(&mut self, node: u32, side: u8, place: Option<u8>) {
        self.put(node, side, place);
        (self.pin, self.lit) = (Pin::Pinned, 0);
    }
    /// Stand at another node, side or platform: the one way to change them, since a list is its station's and holds the
    /// platform the route comes in on.
    pub(crate) fn put(&mut self, node: u32, side: u8, place: Option<u8>) {
        if node != self.node || !place.is_some_and(|p| self.lights(p)) {
            self.lit = 0;
        }
        (self.node, self.side, self.place) = (node, side, place);
    }
    /// Turn back on the platforms `keys` too; none is no list. A stop without a platform yet waits for a route to one of
    /// them, from either side.
    pub(crate) fn light(&mut self, keys: u16) {
        if keys == 0 {
            self.lit = 0;
            return;
        }
        self.lit = keys | self.place.map_or(0, bit);
        if self.place.is_none() {
            self.side = EXACT_ONLY;
        }
    }
    /// The player's choice of the platforms `keys`, at least one, for a line's end: its trains turn back on them.
    pub(crate) fn pick(&mut self, keys: u16) {
        let place = self.place.filter(|&p| keys & bit(p) != 0).unwrap_or(keys.trailing_zeros() as u8);
        self.pin_to(self.node, self.side, Some(place));
        self.light(keys);
    }
    /// The picked platform is `place` now, as the running side changes; a list of it alone goes with it.
    pub(crate) fn repick(&mut self, place: u8) {
        let listed = self.lit != 0;
        self.put(self.node, self.side, Some(place));
        if listed {
            self.light(bit(place));
        }
    }
    /// Hold the stop where it is as the player's choice; a list it waits on for a route stays. The game's own list of one
    /// platform only held the stop there, which the pick does.
    pub(crate) fn hold(&mut self) {
        if !self.is_pinned() && self.place.is_some() && self.lit.count_ones() == 1 {
            self.lit = 0;
        }
        self.pin = Pin::Pinned;
    }
    /// Only the platforms `left` of its list are still there: the others leave it, and what is left stays chosen, waiting
    /// for a route where the stop's own is gone. One with none left keeps its list, which nothing serves.
    pub(crate) fn keep_listed(&mut self, left: u16) {
        let left = self.lit & left;
        if left == 0 || left == self.lit {
            return;
        }
        if !self.place.is_some_and(|p| left & bit(p) != 0) {
            self.place = None;
        }
        self.light(left);
    }
    /// Whether platform `p` is in the stop's list.
    pub(crate) fn lights(&self, p: u8) -> bool { self.lit & bit(p) != 0 }
    /// Its platforms, a bit per key: its list, else the one it has.
    pub(crate) fn keys(&self) -> u16 { if self.lit != 0 { self.lit } else { self.place.map_or(0, bit) } }
    /// Whether `ok` holds for a platform it may stand at; true where it names none.
    pub(crate) fn any_place(&self, ok: impl Fn(u8) -> bool) -> bool {
        self.keys() == 0 || (0..u16::BITS as u8).any(|p| self.keys() & bit(p) != 0 && ok(p))
    }
    #[cfg(test)]
    pub(crate) fn check_list(&self) {
        let fits = self.place.map_or(self.side == EXACT_ONLY, |p| self.lights(p));
        assert!(self.lit == 0 || fits, "a list without the stop's own platform: {self:?}");
    }
    pub fn is_pinned(&self) -> bool { self.pin == Pin::Pinned }
    /// Pinned with no choice of platforms.
    pub(crate) fn picked(&self) -> bool { self.is_pinned() && self.lit.count_ones() < 2 }
    /// Whether its trains must turn back at it, where it ends a run: the player chose its list. The game's own doesn't bind.
    pub(crate) fn turns_here(&self) -> bool { self.is_pinned() && self.lit != 0 }
    pub(crate) fn prefer_pinned(self, other: Self) -> Self {
        // (one platform before a list, a list before the game's choice)
        let rank = |s: &Self| s.is_pinned() as u8 + s.picked() as u8;
        if rank(&other) > rank(&self) { Self { stop_s: self.stop_s, ..other } } else { self }
    }
    pub fn same_plat(&self, o: &Self) -> bool { (self.node, self.side, self.place) == (o.node, o.side, o.place) }
    pub fn one_platform_with(&self, other: &Self) -> bool {
        self.node == other.node
            && (self.side == other.side || self.side == EXACT_ONLY || other.side == EXACT_ONLY)
            && (self.place == other.place || self.place.is_none() || other.place.is_none())
    }
    pub fn conflicts_with(&self, other: &Self, exact: bool) -> bool {
        if exact { self.one_platform_with(other) } else { self.node == other.node }
    }
    pub fn plat_key(&self) -> (u32, u8, Option<u8>) { (self.node, self.side, self.place) }
    pub fn stand(&self) -> Stand {
        Stand {
            node: self.node,
            serves: if self.pin == Pin::Auto { self.serves } else { self.node },
            side: (self.one && self.side < 2).then_some(self.side),
            pinned: self.listed().filter(|_| self.is_pinned()).or((self.picked() && self.side < 2).then_some((self.side, self.keys()))),
        }
    }
    /// `stand` as the route search first asks it: an Auto end keeps to its list too.
    pub(crate) fn lit_stand(&self) -> Stand {
        let stand = self.stand();
        Stand { pinned: stand.pinned.or(self.listed()), ..stand }
    }
    /// Its list as `Stand::pinned`, where trains may come in from either side: not at one picked platform with its side.
    pub(crate) fn listed(&self) -> Option<(u8, u16)> { (self.lit != 0 && !(self.picked() && self.side < 2)).then_some((EXACT_ONLY, self.lit)) }
}

pub(crate) fn run_stands(c: &super::net::CycleRuns, r: usize) -> Vec<Stand> {
    stand_list(c.runs[r], c.exact[r])
}

pub(crate) fn stand_list(nodes: &[u32], exact: &[RunStop]) -> Vec<Stand> {
    nodes.iter().enumerate().map(|(i, &node)| {
        exact.get(i).filter(|s| s.node == node).copied().unwrap_or_else(|| RunStop::auto(node)).stand()
    }).collect()
}

/// Where both runs of a line stand at the stops they make (`stop_nodes_of`).
pub(crate) fn both_stands(runs: &Runs, one_way: bool) -> [Vec<Stand>; 2] {
    let own = crate::track::net::stop_nodes_of(runs, one_way);
    [0, 1].map(|r| stand_list(&own[r], &runs[r]))
}

pub(crate) fn hop_targets<'a>(net: &'a Network, vias: &'a [(usize, HopVia)], hop: usize) -> impl Iterator<Item = HopVia> + 'a {
    vias.iter().filter(move |v| v.0 == hop && net.hop_via_live(v.1)).map(|v| v.1)
}

#[derive(Debug)]
pub(crate) struct Visits {
    pub at: Vec<u32>,
    pub served: Vec<bool>,
}

impl Visits {
    pub fn entries(&self) -> impl Iterator<Item = u32> + '_ {
        self.at.iter().zip(&self.served).filter_map(|(&k, &served)| served.then_some(k))
    }

    pub fn nodes(&self, net: &Network, path: &[PathEntry]) -> Vec<u32> {
        self.entries().map(|k| if k == 0 { net.path_nodes(path[0]).0 } else { net.path_nodes(path[k as usize - 1]).1 }).collect()
    }
}

/// Where the trains of `c`'s run `r` stop on `path` (`serve_walk`). `c` holds both runs, never one lap of a loop.
pub(crate) fn run_visits(net: &Network, c: &super::net::CycleRuns, r: usize, path: &[PathEntry]) -> Visits {
    serve_walk(net, &run_stands(c, r), c.vias[r], net.shunt_m(&c.runs), path)
}

/// Entry zero is the departure. A pass before a required waypoint cannot consume a stop. The trains shunt `e` m in
/// (`Network::shunt_m`), which only a run with waypoints asks.
pub(crate) fn serve_walk(net: &Network, stands: &[Stand], vias: &[(usize, HopVia)], e: f64, path: &[PathEntry]) -> Visits {
    let own: Vec<u32> = if vias.is_empty() { vec![] } else { stands.iter().map(|s| s.node).collect() };
    let mut visits = Visits { at: vec![0; stands.len()], served: vec![false; stands.len()] };
    let mut from = 0;
    for (j, stand) in stands.iter().enumerate() {
        if j == 0 {
            visits.served[j] = !path.is_empty();
            continue;
        }
        let mut targets = hop_targets(net, vias, j - 1).peekable();
        let last = j + 1 == stands.len();
        let start = if last && targets.peek().is_none() { from.max(path.len().saturating_sub(1)) } else { from };
        let hit = (start..path.len()).find(|&i| {
            while targets.peek().is_some_and(|&v| net.via_hits(v, e, &own, path, i)) {
                targets.next();
            }
            targets.peek().is_none() && (!last || i + 1 == path.len()) && stand_at(net, stand, path[i]).is_some()
        });
        if let Some(i) = hit {
            from = i + 1;
            visits.served[j] = true;
        }
        visits.at[j] = if last { path.len() } else { from } as u32;
    }
    visits
}

/// Per-run stop lists: 0 out, 1 back; run 1 empty on a one-way line or closed loop.
pub type Runs = [Vec<RunStop>; 2];

/// A swap still serves the same platforms. A visit added or lost has no previous or next platform to compare.
pub(crate) fn stops_moved(before: &Runs, after: &Runs) -> Vec<u32> {
    let mut moved = vec![];
    if before == after { return moved; }
    let matches = |a: &RunStop, b: &RunStop| {
        a.serves == b.serves && a.node == b.node && (a.place == b.place || a.place.is_none() || b.place.is_none())
    };
    let missing = |s: &RunStop, runs: &Runs| !runs.iter().flatten().any(|other| matches(s, other));
    for (old, new) in before.iter().zip(after) {
        for s in new {
            if moved.contains(&s.serves) || old.iter().any(|o| matches(s, o)) { continue; }
            if !old.iter().any(|o| o.serves == s.serves) { continue; }
            let lost = before.iter().flatten().filter(|o| o.serves == s.serves).any(|o| missing(o, after));
            let gained = after.iter().flatten().filter(|n| n.serves == s.serves).any(|n| missing(n, before));
            if lost || gained { moved.push(s.serves); }
        }
    }
    moved
}

/// Whether a run is a loop's lap.
pub fn exact_closed(stops: &[RunStop]) -> bool {
    stops.len() >= 3 && stops[0].node == stops[stops.len() - 1].node
}

/// Close a loop's laps again at their next stop after the one they started and ended at went (those `was_closed` says were
/// closed). Two laps that would start at two stations both start at the first one both stop at instead, so that one list
/// still holds the stops only one of them makes. A station a lap comes by twice is no such start: the two could start at
/// different platforms of it.
pub fn reclose_laps(runs: &mut Runs, was_closed: [bool; 2]) {
    for (run, was_closed) in runs.iter_mut().zip(was_closed) {
        if was_closed && run.len() >= 2 && run[0].node != run[run.len() - 1].node {
            run.push(run[0]);
        }
    }
    if was_closed == [false; 2] || !runs.iter().all(|r| exact_closed(r)) || runs[0][0].serves == runs[1][0].serves {
        return;
    }
    let once = |run: &[RunStop], st: u32| run[1..].iter().filter(|s| s.serves == st).count() == 1;
    let Some(start) = runs[0].iter().map(|s| s.serves).find(|&st| once(&runs[0], st) && once(&runs[1], st)) else { return };
    for run in runs {
        rotate_lap(run, start);
    }
}

pub(crate) fn rotate_lap(run: &mut Vec<RunStop>, start: u32) {
    run.remove(0);
    let at = run.iter().position(|s| s.serves == start).unwrap_or(0);
    run.rotate_left(at);
    run.push(run[0]);
}

/// Whether either run contains any `Pin::Pinned` stop.
pub fn any_pinned(runs: &Runs) -> bool {
    runs.iter().any(|r| r.iter().any(RunStop::is_pinned))
}

/// Every distinct `node` and `serves` appearing in either run (for `set_line` filtering).
pub fn all_nodes(runs: &Runs) -> Vec<u32> {
    let mut out = Vec::with_capacity((runs[0].len() + runs[1].len()) * 2);
    for r in runs {
        for s in r {
            out.push(s.node);
            if s.serves != s.node {
                out.push(s.serves);
            }
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

/// The arriving end of run `r` where it is at `node`. Where stored `runs[r]` is empty (a one-way loop whose run 1 is
/// copied from run 0), reads `runs[0]`.
pub fn end_stop(runs: &Runs, r: usize, node: u32) -> Option<&RunStop> {
    let stops = runs.get(r).filter(|s| !s.is_empty()).unwrap_or(&runs[0]);
    stops.last().filter(|s| s.node == node)
}

/// Turn a closed loop's stored copies into an open line's old runs for `autofill`, splitting run 0 at `p` (where the
/// loop starts coming back). A circle's first stop becomes Auto with no platform: the open line's trains come to that end
/// from the other side.
pub fn opened(runs: &Runs, p: usize, kind: crate::track::net::LoopKind) -> Runs {
    if runs[0].is_empty() {
        return [vec![], vec![]];
    }
    let p = p.min(runs[0].len() - 1);
    let mut r0 = runs[0][..=p].to_vec();
    if kind != crate::track::net::LoopKind::Balloon {
        r0[0] = RunStop { serves: r0[0].serves, ..RunStop::auto(r0[0].node) };
    }
    let r1 = if kind == crate::track::net::LoopKind::Balloon {
        runs[0][p..].to_vec()
    } else if runs[1].len() > 1 {
        runs[1][1..].to_vec()
    } else {
        vec![]
    };
    [r0, r1]
}

/// An open line's runs as the laps of the circle they close into at its first stop: each keeps the stops it makes, and lap 0
/// gets the closing one. Only the way back arrives there now, so its lap keeps the platform picked there, and lap 0 comes in
/// from the other side. The way back no longer starts at the far end, so that stop's time stays with the way out.
pub(crate) fn close_runs(runs: &Runs) -> Runs {
    let [mut out, mut back] = runs.clone();
    let end = back.len() - 1;
    let first = RunStop { serves: out[0].serves, ..RunStop::auto(out[0].node) };
    back[0].stop_s = None;
    if !back[end].is_pinned() {
        back[end] = RunStop { stop_s: back[end].stop_s, ..first };
    }
    out[0] = first;
    out.push(first);
    back.insert(0, first);
    [out, back]
}

/// The laps of `circle`, which run `paths`, with the stops `rest` (by the way that made each) put in where a lap passes their
/// platform, each visit at its own pass. One that both laps pass stays with the way that made it. None where a visit has no
/// pass of its own.
pub(crate) fn put_on_passing_laps(net: &Network, circle: &Circuit, paths: [&[PathEntry]; 2], rest: &Runs) -> Option<Runs> {
    let shunt_m = net.shunt_m(&circle.runs().each_ref().map(|run| run.iter().map(|s| s.node).collect::<Vec<_>>()));
    // Each lap's stops with how far along its path they are.
    let mut laps = [0, 1].map(|r| {
        let run = &circle.runs()[r];
        let nodes: Vec<u32> = run.iter().map(|s| s.node).collect();
        let at = serve_walk(net, &stand_list(&nodes, run), &net.cycle_vias(&nodes, circle, r), shunt_m, paths[r]).at;
        at.into_iter().zip(run.iter().copied()).collect::<Vec<_>>()
    });
    let mut nodes: Vec<u32> = rest.iter().flatten().map(|s| s.node).collect();
    nodes.sort_unstable();
    nodes.dedup();
    for n in nodes {
        let stands = |&(_, &p): &(usize, &PathEntry)| net.path_nodes(p).1 == n && pass_stands(net, p) == Some(true);
        let passes = paths.map(|path| path.iter().enumerate().filter(stands).map(|(i, _)| i).collect::<Vec<_>>());
        let visits = rest.each_ref().map(|way| way.iter().filter(|s| s.node == n).copied().collect::<Vec<_>>());
        if passes.iter().all(Vec::is_empty) {
            return None;
        }
        for r in 0..2 {
            if passes[r].is_empty() || visits[r].is_empty() && !passes[1 - r].is_empty() {
                continue;
            }
            let (mine, other) = if visits[r].is_empty() { (&visits[1 - r], &visits[r]) } else { (&visits[r], &visits[1 - r]) };
            if mine.len() != passes[r].len() {
                return None;
            }
            for (k, (&i, &s)) in passes[r].iter().zip(mine).enumerate() {
                let stop = other.get(k).map_or(s, |&o| RunStop { stop_s: s.stop_s.or(o.stop_s), ..s.prefer_pinned(o) });
                laps[r].push((i as u32 + 1, stop));
            }
        }
    }
    Some(laps.map(|mut lap| {
        let end = lap.iter().rposition(|(_, s)| s.serves == lap[0].1.serves).map(|i| lap.remove(i));
        lap.sort_by_key(|x| x.0);
        lap.into_iter().chain(end).map(|x| x.1).collect()
    }))
}

/// A loop's laps as the runs of the line left when its trains turn back at station `turn`, and its stations in order. Each
/// lap goes the whole way out and back, so a stop one of them makes is a stop of that way, at the platform picked in either:
/// `before` holds the laps with the stop taken off still in, since without it one stop is left of the two beside it.
pub(crate) fn opened_at(laps: &Runs, turn: u32, before: &Runs) -> (Runs, Vec<u32>) {
    let add = |to: &mut Vec<RunStop>, from: &[RunStop]| {
        for (i, s) in from.iter().enumerate() {
            let place = |x: &RunStop| to.iter().position(|y| y.serves == x.serves);
            if place(s).is_none() {
                let after = from[..i].iter().rev().find_map(place);
                to.insert(after.map_or(0, |k| k + 1), *s);
            }
        }
    };
    let mut runs: Runs = [vec![], vec![]];
    for lap in laps {
        if let Some(p) = lap.iter().position(|s| s.serves == turn) {
            add(&mut runs[0], &lap[..=p]);
            add(&mut runs[1], &lap[p..]);
        }
    }
    for s in before.iter().flatten().filter(|s| s.is_pinned()) {
        for x in runs.iter_mut().flatten().filter(|x| x.serves == s.serves && x.side == s.side) {
            *x = x.prefer_pinned(*s);
        }
    }
    let mut order = runs[0].clone();
    add(&mut order, &runs[1].iter().rev().copied().collect::<Vec<_>>());
    let order = order.iter().map(|s| s.serves).collect();
    (runs, order)
}

/// A train visits both runs of an open line, but only one lap of a loop. Count the most visits
/// to a platform on any one trip, each stop where trains arrive at it.
fn exact_platform_counts(line: &Circuit) -> Vec<((u32, u8, Option<u8>), usize)> {
    let stops = line.runs();
    let mut counts: Vec<((u32, u8, Option<u8>), [usize; 2])> = vec![];
    for (r, run) in stops.iter().enumerate() {
        for (i, s) in run.iter().enumerate() {
            if !s.is_pinned() || line.arrival(r, i) != (r, i) {
                continue;
            }
            let k = s.plat_key();
            if let Some(c) = counts.iter_mut().find(|x| x.0 == k) {
                c.1[r] += 1;
            } else {
                let mut visits = [0; 2];
                visits[r] = 1;
                counts.push((k, visits));
            }
        }
    }
    let closed = exact_closed(&stops[0]);
    counts.into_iter().map(|(k, [a, b])| (k, if closed { a.max(b) } else { a + b })).collect()
}

/// Whether `new` introduces a duplicate same-platform stop compared to `old` (disallowed except explicit
/// "Add a stop after"; existing duplicates stay allowed during unrelated edits). Shared termini and
/// single-ended dead-end switchback stations (`node_ports.n <= 1`) are exempt across runs.
pub fn exact_stops_has_new_dup(net: &Network, old: &Circuit, new: &Circuit) -> bool {
    let counts = |line: &Circuit| -> Vec<((u32, u8, Option<u8>), usize)> {
        let stops = line.runs();
        let mut c = exact_platform_counts(line);
        if !exact_closed(&stops[0]) && !stops[0].is_empty() && !stops[1].is_empty() {
            let mut seen_dead: Vec<(u32, u8, Option<u8>)> = vec![];
            for (i, es) in stops[0].iter().enumerate() {
                if !es.is_pinned() || line.arrival(0, i) != (0, i) {
                    continue;
                }
                let k = es.plat_key();
                if seen_dead.contains(&k) {
                    continue;
                }
                let is_dead = net.node_ok(es.node) && net.anchor_of(es.node).is_none() && net.port_count(es.node) <= 1;
                if !is_dead {
                    continue;
                }
                let in_r1_interior = stops[1].iter().enumerate().any(|(j, b)| {
                    b.is_pinned() && line.arrival(1, j) == (1, j) && b.plat_key() == k
                });
                if in_r1_interior {
                    seen_dead.push(k);
                    if let Some(entry) = c.iter_mut().find(|x| x.0 == k) {
                        entry.1 = entry.1.saturating_sub(1);
                    }
                }
            }
        }
        c
    };
    let new_counts = counts(new);
    let old_counts = counts(old);
    new_counts.iter().any(|&(k, n)| {
        if n <= 1 {
            return false;
        }
        let prev = old_counts.iter().find(|x| x.0 == k).map_or(0, |x| x.1);
        n > prev.max(1)
    })
}

impl Network {
    /// Whether `d` introduces a refused duplicate same-platform stop on exact rail line `id`.
    pub fn new_dup_refused(&self, id: u32, d: &LineData, allow_dup: bool) -> bool {
        if !d.exact || d.bus.is_some() || d.ferry.is_some() || allow_dup {
            return false;
        }
        let old = if self.line_ok(id) { self.circuit(id) } else { &Circuit::default() };
        exact_stops_has_new_dup(self, old, &d.circuit)
    }
}

/// Whether stored stop `s` matches platform `(station, side, place)` (`place == 255` means no specific place).
pub fn matches_plat(net: &Network, s: &RunStop, station: u32, side: u8, place: u32, first_place: Option<u8>) -> bool {
    if s.node != station {
        return false;
    }
    if !(s.side == side || side == EXACT_ONLY || s.side == EXACT_ONLY) {
        return false;
    }
    if place < 255 && net.by_track(station) {
        s.place == Some(place as u8) || (s.place.is_none() && first_place.map_or(true, |fp| fp == place as u8))
    } else {
        true
    }
}

/// Whether either run has a stop matching `(station, side, place)`.
pub fn has_plat(net: &Network, runs: &Runs, station: u32, side: u8, place: u32, first_place: Option<u8>) -> bool {
    runs[0].iter().chain(&runs[1]).any(|s| matches_plat(net, s, station, side, place, first_place))
}

/// Take off every stop `keep(run_idx, stop_idx, stop)` refuses, all at once: a loop whose laps lose their first stop one after
/// the other would close at another station in between. A lap whose first stop goes ends at the next one where trains
/// arrive there, on that stop's own platform.
pub fn drop_stops_where(runs: &mut Runs, exact: bool, keep: impl Fn(usize, usize, &RunStop) -> bool) -> bool {
    let was_closed = [exact_closed(&runs[0]), exact_closed(&runs[1])];
    let mut changed = false;
    for (r, run) in runs.iter_mut().enumerate() {
        let before = run.len();
        let starts_there = run.first().is_some_and(|s| keep(r, 0, s));
        let mut i = 0;
        run.retain(|s| {
            i += 1;
            keep(r, i - 1, s)
        });
        run.dedup_by(|next, prev| {
            let merge = prev.conflicts_with(next, exact);
            if merge && exact {
                *prev = prev.prefer_pinned(*next);
            }
            merge
        });
        if exact && starts_there && exact_closed(run) {
            let last = run.len() - 1;
            run[last] = run[last].prefer_pinned(run[0]);
        }
        if run.len() != before {
            changed = true;
        }
    }
    reclose_laps(runs, was_closed);
    changed
}

/// The path `autofill` / `autofill_in` decides one-way stops on: `Run0` goes through run 0's stand-ins (with the
/// stored way back where it runs, used only to tell when run 1 stands at a one-way stop), `Stops` through `order`,
/// and with no path yet `Search` finds one on the track its view sees. `NoRoute`: known to have none, as where a `Search`
/// fails, so the runs come from the old ones.
#[derive(Clone, Copy)]
pub enum PathHint<'a> {
    Run0(&'a [PathEntry], Option<&'a [PathEntry]>),
    Stops(&'a [PathEntry]),
    Search(LineView<'a>),
    NoRoute,
}

/// Whether the station at the end of `p` has a platform for trains coming that way, None on track that doesn't run this way.
/// The router moves a lap to a track with a platform (`platform_misses`), so any track running its way will do.
fn pass_stands(net: &Network, p: PathEntry) -> Option<bool> {
    let n = net.path_nodes(p).1;
    net.arrive_side(p).zip(net.entry_track(p)).map(|(w, t)| match net.by_track(n) {
        true => !net.side_places(n, w).is_empty(),
        false => net.stop_point(n, w, t).is_some() && net.one_side(n).is_none_or(|one| one == w),
    })
}

/// The stops of a loop's lap over `path`, each with the side it arrives by: every pass of a station `listed` names (by
/// the node passed) where a track running the lap's way there has a platform, once where two would be in a row, from its
/// first node back to it. A pass on track that doesn't run this way stays a stop, so one-way track still refuses the lap
/// (R62); where a stand-in has no platform for the pass, the station itself is the stop.
pub(crate) fn lap_stops(net: &Network, path: &[PathEntry], listed: impl Fn(u32) -> Option<u32>) -> Vec<(RunStop, Option<u8>)> {
    let Some(&p0) = path.first() else { return vec![] };
    let start = net.path_nodes(p0).0;
    let first = RunStop { serves: listed(start).unwrap_or(start), ..RunStop::auto(start) };
    let mut out = vec![(first, None)];
    for &p in path {
        let n = net.path_nodes(p).1;
        let Some(serves) = listed(n).filter(|&s| out.last().unwrap().0.serves != s) else { continue };
        let side = net.arrive_side(p);
        let node = match pass_stands(net, p) {
            Some(true) => n,
            Some(false) if serves == n => continue,
            _ => serves,
        };
        out.push((RunStop { serves, ..RunStop::auto(node) }, side));
    }
    // Both ends are the stop the lap closes at: its first node may be a stand-in only the other lap stops at.
    if out[out.len() - 1].0.serves != first.serves {
        out.push((RunStop::auto(first.serves), None));
    }
    out[0].0.node = out[out.len() - 1].0.node;
    out
}

/// Lap 1 of a loop whose lap 0 stops at `outward` along `path`: the stations of `outward` and `more` by `lap_stops` along
/// that path the other way, with the platforms picked in `more` where it arrives as they do. With no path, or none of
/// them on it, `outward` reversed. Empty where the loop has only lap 0 (R62): lap 0 stops on the loop itself, the track
/// it passes once, and lap 1 would stop only on the stem.
pub(crate) fn return_lap(net: &Network, outward: &[RunStop], more: &[RunStop], path: &[PathEntry]) -> Vec<RunStop> {
    let back: Vec<PathEntry> = path.iter().rev().map(|&p| net.reverse_entry(p)).collect();
    let at = |s: &&RunStop, n: u32| s.node == n || s.serves == n;
    let listed = |n: u32| return_stops(outward).chain(more).find(|s| at(s, n)).map(|s| s.serves);
    let lap = lap_stops(net, &back, listed);
    let mut passed: Vec<u32> = path.first().map(|&p| net.path_nodes(p).0).into_iter()
        .chain(path.iter().map(|&p| net.path_nodes(p).1))
        .filter_map(|n| outward.iter().chain(more).find(|s| at(s, n)).map(|s| s.serves))
        .collect();
    passed.dedup();
    let on_loop = |s: &RunStop| passed.iter().filter(|&&x| x == s.serves).count() == 1;
    if outward.iter().any(on_loop) && !lap.iter().any(|(s, _)| on_loop(s)) {
        return vec![];
    }
    if lap.len() < 3 {
        return return_stops(outward).map(|s| RunStop::auto(s.serves)).collect();
    }
    lap.into_iter()
        .map(|(s, side)| {
            let mut matches = more.iter().filter(|x| x.node == s.node && side == Some(x.side));
            let stop_s = matches.clone().next().and_then(|x| x.stop_s);
            let platform = matches.find(|x| x.is_pinned()).copied().unwrap_or(s);
            RunStop { stop_s, serves: s.serves, one: false, ..platform }
        })
        .collect()
}

fn return_stops(outward: &[RunStop]) -> impl Iterator<Item = &RunStop> {
    outward.iter().enumerate().rev().filter_map(move |(i, s)| {
        (i == 0 || i + 1 == outward.len() || !s.one).then_some(s)
    })
}

/// Fill an empty run 1 on a two-way line before its return is routed (a loop: `return_lap`, else exact: reversed run 0
/// as Auto stops).
pub(crate) fn seed_empty_lap1(net: &Network, runs: &mut Runs, path: &[PathEntry]) {
    runs[1] = if exact_closed(&runs[0]) {
        return_lap(net, &runs[0], &[], path)
    } else {
        return_stops(&runs[0]).map(|s| RunStop { serves: s.serves, ..RunStop::auto(s.node) }).collect()
    };
}

/// Simple-mode stop-list builder: builds `[run 0, run 1]` for `order`, preserving existing stops from `old`
/// and deciding which run stops at each station via `own_ways`: a run the station can't serve keeps its stored
/// stand-in, else stands at another node of the same station, else passes (R44).
pub fn autofill(net: &Network, old: &Runs, order: &[u32], one_way: bool, path_hint: PathHint<'_>) -> Runs {
    autofill_in(net, old, order, one_way, path_hint, &ComplexesOnce::new())
}

/// A majority of reversed neighbours swaps which trip carries the player's platform choices.
pub(crate) fn reversed_order(positions: impl Iterator<Item = usize>) -> bool {
    let mut previous = None;
    let mut balance = 0;
    for position in positions {
        if let Some(prev) = previous {
            balance += (prev > position) as i32 - (prev < position) as i32;
        }
        previous = Some(position);
    }
    balance > 0
}

pub(crate) fn autofill_in(net: &Network, old: &Runs, order: &[u32], one_way: bool, path_hint: PathHint<'_>, cx: &ComplexesOnce) -> Runs {
    let old_closed = exact_closed(&old[0]);
    let new_closed = stops_closed(order);
    let had_r1 = !old[1].is_empty();
    let flipped = !old_closed && !new_closed && had_r1
        && reversed_order(old[0].iter().filter_map(|s| order.iter().position(|&x| x == s.serves)));
    // A lap's first stop records a departure. When opening, only its closing arrival owns the pick.
    let [old0, old1] = if flipped { [&old[1], &old[0]] } else { old.each_ref() }
        .map(|run| if !new_closed && exact_closed(run) { &run[1..] } else { run.as_slice() });
    let mut used0 = vec![false; old0.len()];
    let mut used1 = vec![false; old1.len()];
    let keep_role = |old_run: &[RunStop], j: usize, new_end: bool| -> RunStop {
        let mut rs = old_run[j];
        // Opening a lap already skipped its departure. On a longer stem the later visit owns the old closing time.
        if j == 0 && rs.stop_s.is_some() && (!old_closed || new_closed && order.iter().filter(|&&n| n == rs.serves).nth(1).is_some()) {
            rs.stop_s = None;
        }
        if new_end {
            rs.one = false;
        }
        if !old_closed && !new_closed && !rs.is_pinned() && (j == 0 || j + 1 == old_run.len()) != new_end {
            rs.put(rs.node, EXACT_ONLY, None);
        }
        rs
    };
    let old_runs = [old0, old1];
    let try_pick = |r: usize, used: &mut [bool], node: u32, serves: u32, idx: usize, len: usize| {
        let old_run = old_runs[r];
        let last = idx + 1 == len;
        let start = if r == 0 && old_closed && new_closed && last { old_run.len() - 1 } else { 0 };
        // A new lap's departure can reuse Auto, but only the arrival can take a player's pick.
        let departure = new_closed && idx == 0 && !exact_closed(old_run);
        (start..old_run.len())
            .find(|&j| !used[j] && old_run[j].serves == serves && old_run[j].node == node)
            .filter(|&j| !departure || old_run[j].pin == Pin::Auto)
            .map(|j| {
                used[j] = true;
                keep_role(old_run, j, idx == 0 || last)
            })
    };
    let pick_from = |r, used: &mut [bool], node, serves, idx, len| {
        try_pick(r, used, node, serves, idx, len)
            .unwrap_or(RunStop { serves, ..RunStop::auto(node) })
    };

    if (one_way && new_closed) || order.len() < 2 {
        let mut r0 = Vec::with_capacity(order.len());
        for (idx, &st) in order.iter().enumerate() {
            let node0 = old0.iter().find(|s| s.serves == st && s.is_pinned()).map_or(st, |s| s.node);
            let rs = try_pick(0, &mut used0, node0, st, idx, order.len()).unwrap_or_else(|| {
                let node1 = old1.iter().find(|s| s.serves == st && s.is_pinned()).map_or(st, |s| s.node);
                pick_from(1, &mut used1, node1, st, idx, order.len())
            });
            r0.push(rs);
        }
        return [r0, vec![]];
    }

    let is_end = |st: u32| order.first() == Some(&st) || order.last() == Some(&st);
    // A station stays out of a run only where the player made it a one-way stop (`one`) or its
    // track forces it now; a split the track forced once is worked out again (notes/T-5416.md §1.2).
    let player_one = |run: &[RunStop], other: &[RunStop], st: u32| {
        !is_end(st) && !other.iter().any(|s| s.serves == st) && run.iter().any(|s| s.serves == st && s.one)
    };

    let inner = &order[1..order.len().saturating_sub(1)];
    let has_stand_in = old.iter().flatten().any(|s| s.node != s.serves);
    let needs_split = has_stand_in || inner.iter().any(|&st| net.node_ok(st) && net.way_limited(st));

    let routed_p;
    let mut routed_r1: Vec<PathEntry> = vec![];
    let path_info = if needs_split {
        let mut old_ones: Vec<(u32, u8)> = vec![];
        for (r, s) in old0.iter().map(|s| (0, s)).chain(old1.iter().map(|s| (1, s))) {
            let (run, other) = if r == 0 { (old0, old1) } else { (old1, old0) };
            if s.side < 2 && player_one(run, other, s.serves) && !old_ones.iter().any(|x| x.0 == s.serves) {
                old_ones.push((s.serves, s.side));
            }
        }
        let rules = crate::track::net::StopRules { ones: &old_ones, ..crate::track::net::StopRules::NONE };
        let legs = net.legs(order, &old_ones);
        let passable: Vec<bool> = (0..order.len()).map(|j| !new_closed && j > 0 && j + 1 < order.len() && (legs[j] || (net.node_ok(order[j]) && net.way_limited(order[j])))).collect();
        // The path was routed with these runs, before the edit assigns the new stops.
        let (path0, path1_hint, use_run0, nodes) = match path_hint {
            PathHint::Run0(p, b) => {
                let nodes = if old.iter().all(Vec::is_empty) {
                    [order.to_vec(), order.to_vec()]
                } else {
                    [old0, old1].map(|run| run.iter().map(|s| s.node).collect())
                };
                (Some(p), b, true, nodes)
            }
            PathHint::Stops(p) => (Some(p), None, false, [order.to_vec(), vec![]]),
            PathHint::NoRoute => (None, None, false, Default::default()),
            PathHint::Search(view) => {
                let mut keep: [Vec<bool>; 2] = [
                    (0..order.len()).map(|j| !passable[j] || player_one(old0, old1, order[j])).collect(),
                    (0..order.len()).map(|j| !passable[j] || player_one(old1, old0, order[j])).collect(),
                ];
                let list = |k: &[bool], rev: bool| {
                    let mut s: Vec<u32> = order.iter().zip(k).filter(|x| *x.1).map(|x| *x.0).collect();
                    if rev { s.reverse(); }
                    s.dedup();
                    s
                };
                let lists = |k: &[Vec<bool>; 2]| [list(&k[0], false), if new_closed { vec![] } else { list(&k[1], true) }];
                let route_keep = |k: &[Vec<bool>; 2]| {
                    let [r0, r1] = lists(k);
                    net.plain_cycle([&r0, &r1], None, None, view)
                };
                let mut cy = route_keep(&keep);
                if let Some(ref mut cur) = cy {
                    // General quickest-round-trip rule; ties stay on run 0 (D4).
                    for j in 1..order.len().saturating_sub(1) {
                        let st = order[j];
                        if keep[0][j] || keep[1][j] || cur.runs.iter().any(|p| net.path_serves(p, st, &[])) { continue; }
                        let mut best: Option<(usize, crate::track::net::Cycle)> = None;
                        for r in 0..2 {
                            let mut trial = keep.clone();
                            trial[r][j] = true;
                            let Some(c) = route_keep(&trial) else { continue };
                            if best.as_ref().is_none_or(|b| c.rank().better_than(b.1.rank(), 0.001)) {
                                best = Some((r, c));
                            }
                        }
                        if let Some((r, c)) = best { keep[r][j] = true; *cur = c; }
                    }
                }
                routed_p = cy.map(|c| { let [r0, r1] = c.runs; routed_r1 = r1; r0 });
                (routed_p.as_deref(), None, false, lists(&keep))
            }
        };
        let path1 = path1_hint.unwrap_or(&routed_r1);
        let match_path = |p0: &[PathEntry], ms: &[u32]| {
            let sn = net.stop_nodes_for(p0, &nodes[0]);
            let turns = net.stop_turns(net.shunt_m(&nodes), &sn, p0);
            let (at, stopped) = if ms == order { net.match_run_passable(&sn.nodes, ms, &turns, rules, &sn.arr, &passable)? } else { net.match_run(&sn.nodes, ms, &turns, rules, &sn.arr)? };
            let rev_turns = net.path_turns(&sn, p0);
            Some((sn, at, stopped, legs.clone(), rev_turns, ms.to_vec(), path1))
        };
        path0.and_then(|p0| {
            let fwd = use_run0.then(|| service_rows(old0, order, false).0);
            fwd.as_deref().filter(|f| *f != order).and_then(|f| match_path(p0, f)).or_else(|| match_path(p0, order))
        })
    } else {
        None
    };

    let pinned_in = |r: usize, st: u32| -> Option<u32> {
        old_runs[r].iter().find(|s| s.serves == st && s.is_pinned()).map(|s| s.node)
    };
    let stored_stand_in = |r: usize, st: u32| -> Option<u32> {
        old_runs[r].iter().find(|s| s.serves == st && s.node != st).map(|s| s.node)
    };
    // `taken` starts as every stand-in stored on either run, so a stop never takes one another stop stored.
    let mut taken: Vec<u32> = vec![];
    for s in old.iter().flatten() {
        if s.node != s.serves && !taken.contains(&s.node) {
            taken.push(s.node);
        }
    }
    let mut claimed: Vec<(u32, u32)> = vec![];
    let pick_alt = |st: u32, th: f64, prefer: Option<u32>, taken: &mut Vec<u32>, claimed: &mut Vec<(u32, u32)>| -> Option<u32> {
        if net.serves_heading(st, th) {
            return None;
        }
        let stored = prefer.filter(|&p| {
            !order.contains(&p)
                && !claimed.iter().any(|&(sv, n)| n == p && sv != st)
                && net.serving_members(st, th, &[], cx).contains(&p)
        });
        let m = stored.or_else(|| {
            let sid = net.station_of(st)?;
            let nodes = net.station_nodes(sid);
            if nodes.iter().any(|&m| m != st && order.contains(&m) && net.serves_heading(m, th)) {
                return None;
            }
            net.sister_serving(st, th, taken)
        })?;
        if !taken.contains(&m) {
            taken.push(m);
        }
        claimed.push((st, m));
        Some(m)
    };

    let mut r0_picks: Vec<(u32, u32)> = Vec::with_capacity(order.len());
    let mut r1_picks: Vec<(u32, u32)> = Vec::with_capacity(order.len());
    for (j, &st) in order.iter().enumerate() {
        let end = j == 0 || j + 1 == order.len();
        // (both runs stop at a line's end anyway: only a stop between the ends was asked for both ways)
        let kept_both = !end && old_runs.iter().all(|run| run.len() > 2 && run[1..run.len() - 1].iter().any(|s| s.serves == st && s.node == st));
        let choice: [Option<u32>; 2] = if end || kept_both {
            [Some(st), Some(st)]
        } else if player_one(old0, old1, st) {
            [Some(old0.iter().find(|s| s.serves == st).map_or(st, |s| s.node)), None]
        } else if player_one(old1, old0, st) {
            [None, Some(old1.iter().find(|s| s.serves == st).map_or(st, |s| s.node))]
        } else if let Some((ref sn, ref at, ref stopped, ref legs, ref rev_turns, ref match_stops, path1)) = path_info {
            let split: Option<([bool; 2], [f64; 2])> = if legs[j] {
                net.leg_heading(st).map(|h| {
                    let on_r0 = stopped[j] && match_stops[j] == st;
                    ([on_r0, !on_r0], if on_r0 { [h, h + PI] } else { [h + PI, h] })
                })
            } else {
                let k = at[j];
                let last_sn = sn.nodes.len().saturating_sub(1);
                let has_old_si = old_runs.iter().any(|r| r.iter().any(|s| s.serves == st && s.node != st));
                let on_thru = stopped[j] && net.node_ok(st) && (net.way_limited(st) || has_old_si) && k > 0 && k < last_sn && !rev_turns.contains(&k);
                if let Some(side) = on_thru.then(|| net.arrive_side(sn.arr[k - 1])).flatten() {
                    let at_node = match_stops[j];
                    let th0 = net.node_heading[at_node as usize] + if side == 0 { 0.0 } else { PI };
                    let own = if at_node == st { net.own_ways(st, sn.arr[k - 1], sn.arr[k]) } else { [net.serves_heading(st, th0), net.serves_heading(st, th0 + PI)] };
                    Some((own, [th0, th0 + PI]))
                } else if !stopped[j] && net.node_ok(st) && net.way_limited(st) && net.path_serves(path1, st, &[]) {
                    path1.iter().find(|&&p| net.path_nodes(p).1 == st).and_then(|&p| net.arrive_side(p))
                        .map(|s| { let th1 = net.node_heading[st as usize] + if s == 0 { 0.0 } else { PI }; ([false, true], [th1 + PI, th1]) })
                } else {
                    None
                }
            };
            if let Some((own, headings)) = split {
                let mut c = [None, None];
                for r in 0..2 {
                    c[r] = pinned_in(r, st).or_else(|| if own[r] { Some(st) } else { pick_alt(st, headings[r], stored_stand_in(r, st), &mut taken, &mut claimed) });
                }
                // A station neither run reaches on the track there still stays a stop: run 0 crosses over to it.
                if c[0].is_none() && c[1].is_none() { c[0] = Some(st); }
                c
            } else {
                [Some(pinned_in(0, st).unwrap_or(st)), Some(pinned_in(1, st).unwrap_or(st))]
            }
        } else {
            let in0 = old0.iter().any(|s| s.serves == st);
            let in1 = old1.iter().any(|s| s.serves == st);
            let keep_split = had_r1 && in0 != in1 && net.node_ok(st) && net.way_limited(st);
            [
                (!keep_split || in0).then(|| pinned_in(0, st).unwrap_or(st)),
                (!keep_split || in1).then(|| pinned_in(1, st).unwrap_or(st)),
            ]
        };
        if let Some(m) = choice[0] {
            r0_picks.push((m, st));
        }
        if let Some(m) = choice[1] {
            r1_picks.push((m, st));
        }
    }
    let r0: Vec<RunStop> = r0_picks
        .iter()
        .enumerate()
        .map(|(idx, &(n, st))| pick_from(0, &mut used0, n, st, idx, r0_picks.len()))
        .collect();
    let r1: Vec<RunStop> = r1_picks
        .iter()
        .rev()
        .enumerate()
        .map(|(idx, &(n, st))| pick_from(1, &mut used1, n, st, idx, r1_picks.len()))
        .collect();
    [r0, r1]
}

/// The run a train goes on with at the end of run `r`: the same lap again on a loop, else the way back.
pub fn run_after(is_loop: bool, r: usize) -> usize {
    if is_loop { r } else { 1 - r }
}

/// Whether trains are known to go on past the stop at `node`, the last of run `r`, where a player's list would turn them
/// (`RunStop::turns_here`). An old save's lists don't say so yet (`Network::ends_old`).
pub(crate) fn passes_end(net: &Network, paths: [&[PathEntry]; 2], is_loop: bool, r: usize, node: u32) -> bool {
    let Some((&a, &b)) = paths[r].last().zip(paths[run_after(is_loop, r)].first()) else { return false };
    let sides = net.arrive_side(a).zip(net.leave_side(b));
    !net.ends_old && [net.path_nodes(a).1, net.path_nodes(b).0] == [node; 2] && sides.is_some_and(|(came, left)| came != left)
}

/// The run and hop a train on run `r` comes in on at its first stop (`Network::start_stand`): the other run's last
/// on an open line, this lap's own last on a balloon, none on a circle (whose trains leave the way they came).
pub fn came_in(kind: crate::track::net::LoopKind, r: usize, paths: [&[PathEntry]; 2]) -> Option<(usize, PathEntry)> {
    match kind {
        crate::track::net::LoopKind::Circle => None,
        crate::track::net::LoopKind::Balloon => paths[r].last().copied().map(|p| (r, p)),
        crate::track::net::LoopKind::None => paths[1 - r].last().copied().map(|p| (1 - r, p)),
    }
}

/// Settle every stop in `runs` that is `Pin::Auto` or has a list to the `(node, side, place)` its routed cycle `cy_runs`
/// actually stopped at ("the path wins"); an Auto end's list goes where that platform isn't in it. On an exact line
/// (`exact`), each settled stop becomes `Pin::Pinned`, and a `Pin::Pinned` stop with blank fields (side `EXACT_ONLY`, or
/// no platform at a by-track station) gets those filled once without rewriting any set field, on any line where it has a
/// list of one platform. `line` holds the line's
/// waypoints, and which runs start at the other one's end: that stop is settled where trains arrive at it.
pub fn settle_auto(net: &Network, runs: &mut Runs, cy_runs: &[Vec<PathEntry>; 2], balloon: bool, exact: bool, line: &Circuit) {
    // (before any stop settles on a stand-in: what the search went by)
    let shunt_m = net.shunt_m(&runs.each_ref().map(|run| run.iter().map(|s| s.node).collect::<Vec<_>>()));
    for r in 0..2 {
        let path = &cy_runs[r];
        if runs[r].len() < 2 || path.is_empty() {
            continue;
        }
        let n0 = net.path_nodes(path[0]).0;
        let (from, at) = line.arrival(r, 0);
        let starts_at_end = (from, at) != (r, 0);
        if starts_at_end {
            let end = runs[from][at];
            let node = if !end.is_pinned() && n0 == end.serves { n0 } else { end.node };
            let mut start = RunStop { pin: Pin::Auto, ..end };
            start.put(node, end.side, end.place);
            runs[r][0] = start;
        }
        let run = &mut runs[r];
        let last = run.len() - 1;
        let is_loop = exact_closed(run);
        let turning = balloon || !is_loop;
        let pin0 = run[0].is_pinned();
        let fill0 = !pin0
            || (exact && (run[0].side == EXACT_ONLY || (run[0].place.is_none() && net.by_track(run[0].node))));
        if fill0 && !starts_at_end && (n0 == run[0].node || (!pin0 && n0 == run[0].serves)) {
            let (side, place) = net.start_stand(cy_runs[1 - r].last().copied(), path).unwrap_or((EXACT_ONLY, None));
            let place = if net.by_track(n0) { place } else { None };
            if !pin0 {
                run[0].put(n0, side, place);
                if exact {
                    run[0].hold();
                }
            } else if run[0].side == EXACT_ONLY || side == run[0].side {
                let n0 = run[0].node;
                run[0].put(n0, side, place);
            }
        }
        let nodes: Vec<_> = run.iter().map(|s| s.node).collect();
        let stands = stand_list(&nodes, run);
        let visits = serve_walk(net, &stands, &net.cycle_vias(&nodes, line, r), shunt_m, path);
        for (k, s) in run.iter_mut().enumerate().skip(1) {
            if visits.served[k] {
                let (node, side, place) = stand_at(net, &stands[k], path[visits.at[k] as usize - 1]).unwrap();
                if !s.picked() {
                    s.put(node, side, place);
                    if exact {
                        s.hold();
                    }
                } else if (exact || s.lit != 0) && (s.side == EXACT_ONLY || s.place.is_none() && net.by_track(s.node)) {
                    s.put(s.node, side, place);
                }
            }
            // (an automatic list doesn't turn trains, until Exact stops make it the player's)
            if k != last || !turning || s.turns_here() && passes_end(net, cy_runs.each_ref().map(Vec::as_slice), is_loop, r, s.node) {
                s.lit = 0;
            }
        }
    }
}

/// Whether station `st` is one-way because of its track right now: a one-way leg stop, a one-track station, or one
/// whose platforms by track serve one way only. Such a station is in one run only without being a player's choice.
pub fn one_way_by_track(net: &Network, st: u32) -> bool {
    net.node_ok(st) && (net.leg_stop(st) || net.one_side(st).is_some() || (net.by_track(st) && net.served_ways(st) != 3))
}

fn has_open_return(runs: &Runs) -> bool {
    !runs[1].is_empty() && !exact_closed(&runs[0])
}

/// A split dictated by the track may disappear when a platform is built. Planned stations
/// have no built platforms yet, so way_limited cannot tell their directions apart.
pub(crate) fn mark_ones(net: &Network, runs: &mut Runs) -> bool {
    let mut changed = false;
    if runs.iter().all(|run| !run.is_empty()) {
        for r in 0..2 {
            let served: std::collections::HashSet<_> = runs[1 - r].iter().map(|s| s.serves).collect();
            let run = &mut runs[r];
            let len = run.len();
            for (i, s) in run.iter_mut().enumerate() {
                let st = s.serves;
                if i != 0 && i + 1 < len && !s.one && !served.contains(&st)
                    && net.can_one_stop(st) && (!net.station_built(st) || !net.way_limited(st))
                {
                    s.one = true;
                    changed = true;
                }
            }
        }
    }
    changed
}

/// The `ones` view of a line's runs: on a closed line, every stop carrying the player's `one` mark (from either lap);
/// on an open line, each station stopped at in one run only that a player can make one-way, with its side.
pub fn ones_of(net: &Network, runs: &Runs) -> Vec<(u32, u8)> {
    let mut ones: Vec<(u32, u8)> = vec![];
    if exact_closed(&runs[0]) {
        for s in runs[0].iter().chain(runs[1].iter()) {
            if s.one && s.side < 2 && !ones.iter().any(|x| x.0 == s.serves) {
                ones.push((s.serves, s.side));
            }
        }
    } else if has_open_return(runs) {
        for (r, s) in runs[0].iter().map(|s| (0, s)).chain(runs[1].iter().map(|s| (1, s))) {
            let one = !runs[1 - r].iter().any(|x| x.serves == s.serves) && net.can_one_stop(s.serves);
            if one && !ones.iter().any(|x| x.0 == s.serves) {
                ones.push((s.serves, s.side));
            }
        }
    }
    ones
}

/// T-6029: one-time load migration for saves below `ONES_LEVEL` that encoded player one-way stops as pins.
pub(crate) fn ones_from_old_pins(net: &Network, runs: &mut Runs, exact: bool) {
    if exact_closed(&runs[0]) || runs[1].is_empty() {
        return;
    }
    let r0_serves: Vec<u32> = runs[0].iter().map(|s| s.serves).collect();
    let r1_serves: Vec<u32> = runs[1].iter().map(|s| s.serves).collect();
    if exact {
        if !r0_serves.iter().all(|st| r1_serves.contains(st)) {
            return;
        }
        for s in &mut runs[1] {
            if !r0_serves.contains(&s.serves) && s.is_pinned() && s.side < 2 && s.place.is_none() && net.by_track(s.node) {
                s.one = true;
            }
        }
        return;
    }
    for r in 0..2 {
        let other = if r == 0 { &r1_serves } else { &r0_serves };
        let len = runs[r].len();
        for (i, s) in runs[r].iter_mut().enumerate() {
            if i > 0 && i + 1 < len && s.is_pinned() && !other.contains(&s.serves) {
                s.one = true;
                if s.place.is_none() && s.node == s.serves && s.side < 2 {
                    s.pin = Pin::Auto;
                }
            }
        }
    }
}

/// Rows follow the station list. Each range follows travel order, even for the return.
/// A passed station has an empty range. Adjacent platform visits share a station row.
fn run_stops_opt_of(run: &[RunStop], stops: &[u32], rev: bool) -> Vec<Range<usize>> {
    let n = run.len();
    let item = |idx: usize| if rev { &run[n - 1 - idx] } else { &run[idx] };
    let mut k = 0;
    stops.iter().map(|&st| {
        let Some(first) = (k..n).find(|&idx| item(idx).serves == st) else { return k..k };
        k = first + 1;
        while k < n && item(k).serves == st {
            k += 1;
        }
        if rev { n - k..n - first } else { first..k }
    }).collect()
}

fn run_nodes_opt_of(run: &[RunStop], stops: &[u32], rev: bool) -> Vec<Option<u32>> {
    run_stops_opt_of(run, stops, rev).into_iter().map(|row| run[row].first().map(|s| s.node)).collect()
}

pub(crate) fn service_rows(run: &[RunStop], stops: &[u32], rev: bool) -> (Vec<u32>, Vec<Range<usize>>) {
    let rows = run_stops_opt_of(run, stops, rev);
    let nodes = rows.iter().zip(stops).map(|(row, &s)| run[row.clone()].first().map_or(s, |x| x.node)).collect();
    (nodes, rows)
}

/// For each stop `j` in `stops`, `Some(node)` of the next `RunStop` in `runs[r]` with `serves == stops[j]`, else `None`.
/// `r == 1` matches `runs[1]` in reverse so indices align with `stops`.
pub fn run_nodes_opt(runs: &Runs, stops: &[u32], r: usize) -> Vec<Option<u32>> {
    run_nodes_opt_of(&runs[r], stops, r == 1)
}

/// For each stop `j` in `stops`, the node `runs[r]` stops at (`run_nodes_opt`), or `stops[j]` where the run passes it.
pub fn run_nodes(runs: &Runs, stops: &[u32], r: usize) -> Vec<u32> {
    service_rows(&runs[r], stops, r == 1).0
}

/// Every `(node, side, place)` stored on `runs` with `side < 2` and a platform, first per `(node, side)`.
pub fn runs_places(runs: &Runs) -> Vec<(u32, u8, u8)> {
    let mut out: Vec<(u32, u8, u8)> = vec![];
    for s in runs.iter().flatten() {
        let Some(place) = s.place.filter(|_| s.side < 2) else { continue };
        if !out.iter().any(|x| x.0 == s.node && x.1 == s.side) {
            out.push((s.node, s.side, place));
        }
    }
    out
}

/// Stand-in `(serves, node)` pairs derived from `runs`.
pub(crate) fn picks_of(runs: &Runs) -> Vec<(u32, u32)> {
    let mut picks: Vec<(u32, u32)> = vec![];
    for r in runs {
        for s in r {
            if s.serves != s.node && !picks.contains(&(s.serves, s.node)) {
                picks.push((s.serves, s.node));
            }
        }
    }
    picks
}

/// Whether `runs[0]` and `runs[1]` reversed list their shared stations in different order, or are laps with different starts.
fn shared_order_differs(runs: &Runs) -> bool {
    let in_run = |r: &[RunStop], st: u32| r.iter().any(|x| x.serves == st);
    let mut out: Vec<u32> = runs[0].iter().map(|s| s.serves).filter(|&st| in_run(&runs[1], st)).collect();
    let mut back: Vec<u32> = runs[1].iter().rev().map(|s| s.serves).filter(|&st| in_run(&runs[0], st)).collect();
    out.dedup();
    back.dedup();
    out != back || runs.iter().all(|r| exact_closed(r)) && runs[0][0].serves != runs[1][0].serves
}

/// Where both runs of an open simple line stop at one node between its ends and it no longer serves one of them, move
/// that run's stop to the station's other node serving its way, else drop it. Pinned stops stay.
pub(crate) fn move_unserved_one_way(
    net: &Network,
    runs: &mut Runs,
    stops: &[u32],
    exact: bool,
    paths: Option<[&[PathEntry]; 2]>,
) {
    if exact || stops.len() < 3 || stops_closed(stops) || runs[0].is_empty() || runs[1].is_empty() {
        return;
    }
    let own = crate::track::net::stop_nodes_of(runs, false);
    let (first, last) = (stops[0], stops[stops.len() - 1]);
    for &st in &stops[1..stops.len() - 1] {
        // (blueprint: a line switched back from exact stops, where the player picked a platform still to be constructed)
        if st == first || st == last || !net.node_ok(st) || !(net.one_way_station(st) || net.way_limited(st) && !net.has_blueprint_platforms(st)) {
            continue;
        }
        let Some(rs0) = runs[0].iter().find(|s| s.serves == st && s.node == st).copied() else { continue };
        let Some(rs1) = runs[1].iter().find(|s| s.serves == st && s.node == st).copied() else { continue };
        let should_drop = |r: usize, rs: RunStop| -> bool {
            if rs.is_pinned() {
                return false;
            }
            if rs.side < 2 {
                !net.serves_way(st, rs.side == 0) && net.serves_way(st, rs.side != 0)
            } else {
                paths.is_some_and(|ps| !ps[r].is_empty() && net.path_runs(ps[r], &own) && !path_stands(net, ps[r], st))
            }
        };
        let r = match (should_drop(0, rs0), should_drop(1, rs1)) {
            (true, false) => 0,
            (false, true) => 1,
            _ => continue,
        };
        // (asked with no side: the kept stop's stored one is from before the edit)
        let taken: Vec<u32> = stops.iter().copied().chain(runs.iter().flatten().map(|s| s.node)).collect();
        if let Some(m) = net.unserved_heading(RunStop::auto(st)).and_then(|th| net.sister_serving(st, th, &taken)) {
            for s in runs[r].iter_mut().filter(|s| s.serves == st && s.node == st) {
                s.put(m, EXACT_ONLY, None);
            }
        } else {
            runs[r].retain(|s| !(s.serves == st && s.node == st));
        }
    }
}

/// Re-split a simple rail line's runs via `autofill_in` using `paths` as hint; returns `Some(new_runs)`
/// when any run's `(serves, node)` list changes (a station added/dropped or a stand-in moved).
pub(crate) fn resplit(net: &Network, runs: &Runs, exact: bool, stops: &[u32], one_way: bool, paths: Option<[&[PathEntry]; 2]>, view: LineView, cx: &ComplexesOnce) -> Option<Runs> {
    if exact || matches!(paths, Some([[], _])) || stops.len() < 2 || (stops_closed(stops) && (one_way || runs[1].is_empty())) {
        return None;
    }
    if !runs[1].is_empty() && shared_order_differs(runs) {
        return None;
    }
    let same_serves = !runs[1].is_empty()
        && runs[0].len() == stops.len()
        && runs[1].len() == stops.len()
        && runs[0].iter().zip(stops).all(|(s, &st)| s.serves == st && s.node == st)
        && runs[1].iter().rev().zip(stops).all(|(s, &st)| s.serves == st && s.node == st);
    if same_serves && !stops[1..stops.len() - 1].iter().any(|&st| net.node_ok(st) && net.way_limited(st)) {
        return None;
    }
    let mut cleaned = runs.clone();
    move_unserved_one_way(net, &mut cleaned, stops, exact, paths);
    let own = crate::track::net::stop_nodes_of(runs, one_way);
    let hint = paths
        .filter(|[p0, _]| net.path_runs(p0, &own))
        .map_or(PathHint::Search(view), |[p0, p1]| {
            PathHint::Run0(p0, (!p1.is_empty() && net.path_runs(p1, &own)).then_some(p1))
        });
    let next = autofill_in(net, &cleaned, stops, one_way, hint, cx);
    let same = |a: &[RunStop], b: &[RunStop]| a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.serves == y.serves && x.node == y.node);
    (!(same(&next[0], &runs[0]) && same(&next[1], &runs[1]))).then_some(next)
}

/// Propose a re-split of `d` on `base`, route the candidate with `route`, settle it, and accept it only when routing
/// succeeds, the settled candidate's cycle costs no more than `d`'s on `base` (when `base` still runs and prices),
/// and the routed runs split the settled candidate the same way; otherwise returns `None` and the caller keeps the
/// old runs.
pub(crate) fn resplit_routed<T>(
    net: &Network,
    l: u32,
    d: &LineData,
    base: Option<[&[PathEntry]; 2]>,
    view: crate::track::net::View,
    cx: &ComplexesOnce,
    mut route: impl FnMut(&LineData) -> Option<([Vec<PathEntry>; 2], T)>,
) -> Option<(Runs, [Vec<PathEntry>; 2], T)> {
    let view = view.with_pick(d.pick);
    let cand = resplit(net, d.circuit.runs(), d.exact, &d.stops, d.one_way, base, view, cx)?;
    let mut trial = d.clone();
    trial.circuit.set_runs(net, cand.clone());
    let (cy_runs, extra) = route(&trial)?;
    trial.circuit.settle_auto(net, &cy_runs, d.balloon(), d.exact);
    if let Some(base) = base {
        let own = crate::track::net::run_stop_nodes(d);
        let base_runs = !base[0].is_empty()
            && net.path_runs(base[0], &own)
            && (d.circuit.runs()[1].is_empty() || (!base[1].is_empty() && net.path_runs(base[1], &own)));
        if base_runs {
            if let Some(base_rank) = CycleInput::of(net, l, d, view)
                .and_then(|inp| net.cycle_rank(&inp.runs(), &[base[0].to_vec(), base[1].to_vec()]))
            {
                let cand_rank = CycleInput::of(net, l, &trial, view)
                    .and_then(|inp| net.cycle_rank(&inp.runs(), &cy_runs));
                let laps = |r: [&[PathEntry]; 2]| if r[1].is_empty() { 1.0 } else { 2.0 };
                let per_lap = |rc: crate::track::net::RouteCost, r: [&[PathEntry]; 2]| {
                    crate::track::net::RouteCost::new(rc.past, rc.secs / laps(r))
                };
                if cand_rank.is_none_or(|c| per_lap(base_rank, base).lt(per_lap(c, [&cy_runs[0], &cy_runs[1]]))) {
                    return None;
                }
            }
        }
    }
    resplit(net, trial.circuit.runs(), d.exact, &d.stops, d.one_way, Some([&cy_runs[0], &cy_runs[1]]), view, cx).is_none().then_some((cand, cy_runs, extra))
}

/// Whether rail line `runs` share no common stop order, so demand packs the line as two one-way lines.
pub fn asymmetric(runs: &Runs, exact: bool, stops: &[u32], once: bool) -> bool {
    if once || runs[1].is_empty() {
        return false;
    }
    if exact {
        return runs[1].len() != stops.len() || runs[1].iter().rev().zip(stops).any(|(r, &s)| r.serves != s);
    }
    shared_order_differs(runs)
}

/// Make a balloon lap's closing and first stops one stop, a chosen platform before an automatic arrival.
/// Nothing to do for any other line: `Circuit` holds an open line's ends once.
pub fn share_ends(runs: &mut Runs, kind: crate::track::net::LoopKind) {
    if kind != crate::track::net::LoopKind::Balloon || !exact_closed(&runs[0]) {
        return;
    }
    for run in runs.iter_mut().filter(|run| exact_closed(run)) {
        let last = run.len() - 1;
        let s = run[last].prefer_pinned(run[0]);
        (run[0], run[last]) = (s, s);
    }
}

/// Whether either run has a stop serving station `n`.
pub fn stops_at(runs: &Runs, n: u32) -> bool {
    runs.iter().flatten().any(|s| s.serves == n)
}

pub(super) fn has_unserved(runs: &Runs, stops: &[u32]) -> bool {
    has_open_return(runs) && stops.iter().any(|&stop| !stops_at(runs, stop))
}

pub(super) fn serve_unserved(runs: &mut Runs, stops: &[u32]) {
    let mut i = 0;
    for &stop in stops.iter().rev() {
        if runs[1].get(i).is_some_and(|s| s.serves == stop) {
            i += 1;
        } else if !stops_at(runs, stop) {
            runs[1].insert(i, RunStop::auto(stop));
            i += 1;
        }
    }
}

impl LineData {
    /// Which stations this line lists with `runs`: run 0's in order, and the stops only run 1
    /// makes, from that run's end. An exact line lists only a return-side one-way stop so (`one`), and
    /// only where run 1 stops at all of run 0's stations: its other stops of run 1 only are a route of its own. Lines
    /// whose runs share no order list only run 0's stops.
    fn listed(&self, runs: &Runs) -> (Vec<u32>, Vec<u32>) {
        let mut stops: Vec<u32> = runs[0].iter().map(|s| s.serves).collect();
        stops.dedup();
        let mut back_only: Vec<u32> = vec![];
        for s in runs[1].iter().rev() {
            if !stops.contains(&s.serves) && (!self.exact || s.one) && !back_only.contains(&s.serves) {
                back_only.push(s.serves);
            }
        }
        // (asked last: few lines have such a stop, and every candidate of a hover comes through here)
        let r0_in_r1 = || runs[0].iter().all(|s| runs[1].iter().any(|x| x.serves == s.serves));
        if !back_only.is_empty() && (crate::track::net::line_runs_once(self) || self.exact && !r0_in_r1() || shared_order_differs(runs)) {
            back_only.clear();
        }
        (stops, back_only)
    }

    /// The stations `sync_stops` would list for this line with `runs`, in no set order.
    pub(crate) fn stations(&self, runs: &Runs) -> Vec<u32> {
        let (mut stops, back_only) = self.listed(runs);
        stops.extend(back_only);
        stops
    }

    /// Sole writer of the derived `stops` view from `self.runs`.
    /// Called by `Network::set_line` for every non-share rail line.
    pub fn sync_stops(&mut self, net: &Network) {
        // Merge run-1-only stations (e.g. opposite-leg or return-side one-way stops) into `stops` where run 0 passes
        // them, since every reader matches the whole list against each run's path; one it doesn't pass goes just before
        // run 1's neighbouring stop.
        let (mut stops, back_only) = self.listed(self.circuit.runs());
        if !back_only.is_empty() {
            let start = usize::from(exact_closed(&self.circuit.runs()[0]));
            // The way back as the list has it: its stations from the far end of the line, one that is two platforms in a
            // row once.
            let own_or_back = |st: &u32| stops.contains(st) || back_only.contains(st);
            let mut back: Vec<u32> = self.circuit.runs()[1].iter().rev().map(|s| s.serves).filter(own_or_back).collect();
            back.dedup();
            let own = crate::track::net::run_stop_nodes(self);
            let sn = net.stop_nodes_for(&self.path, &own[0]);
            let ones = ones_of(net, self.circuit.runs());
            let rules = crate::track::net::StopRules { ones: &ones, ..crate::track::net::StopRules::NONE };
            let fwd = service_rows(&self.circuit.runs()[0], &stops, false).0;
            let matched = net.match_run(&sn.nodes, &fwd, &net.stop_turns(net.shunt_m(&own), &sn, &self.path), rules, &sn.arr);
            // Whether the list as it stands has these stops, in both runs' order.
            let in_order = |run: &[u32]| {
                let mut list = self.stops.iter();
                run.iter().all(|s| list.any(|x| x == s))
            };
            let fits = self.stops.len() == stops.len() + back_only.len() && in_order(&stops) && in_order(&back);
            // Partway through an edit the path can name split pieces and match nothing: that says nothing of the order.
            if fits && matched.is_none() {
                return;
            }
            // Each stop's place on the path; all 0 where the path doesn't match, which leaves no room to look in.
            let mut at = matched.map_or_else(|| vec![0; stops.len()], |m| m.0);
            // From the far end, each at the last pass before its next stop: the place that leaves the most room. A station
            // the lap comes by twice is that stop at the visit run 1 makes next, counted from the end too. A lap's closing
            // stop is the list's closing row, which leaves the first station's other visits to the stops that make them.
            let mut next = stops.len() - start;
            if start == 1 && back.last() == stops.last() {
                back.pop();
            }
            for (idx, &st) in back.iter().enumerate().rev() {
                if !back_only.contains(&st) || back[..idx].contains(&st) {
                    next = stops[start..next.max(start)].iter().rposition(|&x| x == st).map_or(next, |p| p + start);
                    continue;
                }
                let prev = back[..idx].iter().rev()
                    .find_map(|&prev| stops[..next].iter().rposition(|&x| x == prev))
                    .unwrap_or(next);
                let place = |i: usize| at.get(i).copied().unwrap_or(0);
                let (lo, hi) = (place(prev), place(next));
                let (ins, k) = match (lo + 1..hi).rev().find(|&k| sn.nodes[k] == st) {
                    Some(k) => (prev + 1 + at[prev + 1..next].partition_point(|&x| x <= k), k),
                    None => (next, hi),
                };
                stops.insert(ins, st);
                at.insert(ins, k);
                next = ins;
            }
        }
        self.stops = stops;
    }

    /// Derive owned `ones` and `plats` from `self.runs` for one `StopRules` borrow.
    pub fn run_rules(&self, net: &Network) -> RunRules {
        RunRules {
            ones: ones_of(net, self.circuit.runs()),
            plats: net.runs_plats(self.circuit.runs(), true),
        }
    }

    /// Exact and asymmetric returns have their own order. A simple return shares the
    /// line's station rows in reverse, including stations served only on the way out.
    pub(crate) fn return_rows(&self) -> (Vec<u32>, Vec<Range<usize>>) {
        return_rows(self.circuit.runs(), &self.stops, &self.path, self.exact, self.one_way)
    }
}

/// `LineData::return_rows` of a line's fields.
fn return_rows(runs: &Runs, stops: &[u32], path: &[PathEntry], exact: bool, one_way: bool) -> (Vec<u32>, Vec<Range<usize>>) {
    let back = &runs[1];
    if back.is_empty() {
        let [_, nodes] = crate::track::net::stop_nodes_of(runs, one_way);
        return own_rows(&nodes, |&n| n, |&n| n);
    }
    if exact || path.is_empty() || stops.is_empty() || asymmetric(runs, exact, stops, exact_closed(&runs[0]) && one_way) {
        own_rows(back, |s| s.serves, |s| s.node)
    } else {
        let (mut nodes, mut rows) = service_rows(back, stops, true);
        nodes.reverse();
        rows.reverse();
        (nodes, rows)
    }
}

/// The stops one way of a line makes, in its order: the station each serves and where its trains stand there, platforms in
/// a row at one station once.
pub(crate) struct WayRows {
    pub stations: Vec<u32>,
    pub nodes: Vec<u32>,
}

/// `WayRows` of run `r`. A way out not worked out yet makes every stop of the line's list `stops`, a way back the way out's.
pub(crate) fn way_rows(runs: &Runs, stops: &[u32], r: usize) -> WayRows {
    if !runs[r].is_empty() {
        let (nodes, rows) = own_rows(&runs[r], |s| s.serves, |s| s.node);
        return WayRows { stations: rows.iter().map(|row| runs[r][row.start].serves).collect(), nodes };
    }
    if r == 0 {
        return WayRows { stations: stops.to_vec(), nodes: stops.to_vec() };
    }
    let mut out = way_rows(runs, stops, 0);
    out.stations.reverse();
    out.nodes.reverse();
    out
}

fn own_rows<T>(run: &[T], station: impl Fn(&T) -> u32, node: impl Fn(&T) -> u32) -> (Vec<u32>, Vec<Range<usize>>) {
    let mut start = 0;
    run.chunk_by(|a, b| station(a) == station(b)).map(|group| {
        let row = start..start + group.len();
        start = row.end;
        (node(&group[0]), row)
    }).unzip()
}

impl Network {
    /// `return_rows`' stops of live line `l`.
    pub(crate) fn back_rows(&self, l: u32) -> Vec<u32> {
        if !self.line_ok(l) {
            return vec![];
        }
        let i = l as usize;
        return_rows(self.line_runs(l), self.line_stops(l), self.line_path(l), self.line_exact[i], self.line_one_way[i]).0
    }

    /// The `plats` view of `used`: `(node, side, place)` at stations with 2 or more platforms on that side.
    /// `mid_batch`: inside `Op::Batch`, before `derive` rebuilds `stop_points` for a freshly split piece,
    /// `side_places` may be 0 for a while, so a by-track station with 3+ places counts as multi until then.
    pub(crate) fn runs_plats(&self, used: &Runs, mid_batch: bool) -> Vec<(u32, u8, u8)> {
        runs_places(used)
            .into_iter()
            .filter(|&(node, side, _)| {
                if !self.node_ok(node) {
                    return false;
                }
                let sp_len = self.side_places(node, side).len();
                sp_len >= 2 || (mid_batch && sp_len == 0 && self.by_track(node) && self.station_places(node).len() >= 3)
            })
            .collect()
    }

    pub(crate) fn line_places(&self, i: usize, mid_batch: bool) -> Vec<(u32, u8, u8)> {
        self.runs_plats(self.line_runs(i as u32), mid_batch)
    }

    fn rail_line(&self, i: usize) -> bool {
        self.line_ok(i as u32) && self.line_bus[i].is_none() && self.line_ferry[i].is_none()
    }

    pub(super) fn stops_in_part(&self, l: u32, nodes: &[u32]) -> bool {
        let reached = |n: u32| nodes.binary_search(&n).is_ok();
        self.line_stops(l).iter().copied().any(reached)
            || self.line_runs(l).iter().flatten().any(|s| reached(s.node) || reached(s.serves))
    }

    pub(super) fn update_line_views(&mut self, touched: &[u32], nodes: &[u32], stations: &[u32]) {
        let mut lines = touched.to_vec();
        // Removed stations can still occur in runs until the edit finishes.
        if !stations.is_empty() || nodes.iter().any(|&n| self.is_station(n)) {
            for i in 0..self.line_count() {
                if self.rail_line(i) && self.stops_in_part(i as u32, nodes) {
                    lines.push(i as u32);
                }
            }
            lines.sort_unstable();
            lines.dedup();
        }
        for l in lines {
            if self.rail_line(l as usize) {
                self.write_line_views(l as usize, false);
            }
        }
    }

    #[cfg(test)]
    pub(super) fn check_line_views(&self) {
        for i in 0..self.line_count() {
            if self.rail_line(i) {
                assert_eq!(self.line_plats[i], self.line_places(i, false), "platforms on line {i}");
                assert_eq!(self.line_ones[i], ones_of(self, self.line_circuit[i].runs()), "one-way stops on line {i}");
                assert_eq!(self.line_beside[i], self.way_beside(i as u32), "one-way platforms on line {i}");
            }
        }
    }

    pub(crate) fn write_line_views(&mut self, i: usize, mid_batch: bool) {
        self.line_plats[i] = self.line_places(i, mid_batch);
        self.line_ones[i] = ones_of(self, self.line_circuit[i].runs());
        self.line_beside[i] = self.way_beside(i as u32);
    }

    pub(crate) fn refresh_line_views(&mut self) {
        for i in 0..self.line_count() {
            if !self.rail_line(i) {
                continue;
            }
            self.write_line_views(i, false);
        }
    }
}

#[cfg(test)]
#[path = "runs_tests.rs"]
pub(crate) mod tests;
