//! T-4552 (T-4511 stage 10): the 90 s minimum gap. After the spacing has placed the phases, trains of different lines that leave
//! one platform for one platform at the next stop (`span::gaps::shared_hops`, a shared stretch's stops) are moved apart until
//! they leave at least `MIN_GAP_S` apart wherever their ranges allow: the train of the line that runs less often moves, by the
//! smallest shift that clears every shared stop it leaves (notes/T-4511.md "The 90 s minimum gap"). The shifts are moves of kind
//! `Gap` in `Service::moves`, worked out again on every `retime` from the player's moves alone and never stored or saved, so a
//! load, an undo and every window agree. A train the player moved stays where it is (a player's step that would leave it under the gap from a train that can't move aside is refused, `gap_clash`), a train timed with another as the player spaced them moves with it (`held_pairs`), and no
//! train enters or leaves service: a shift keeps its train's stand at each end (rule 1 of `move_range`), the line's own
//! trains `line_occ` apart (rule 2), counting the other trains' gap shifts, and its own local day (rule 4).
//!
//! Worked out on one fixed weekday and one fixed weekend day (`timing::DAY_REF`, plain week, no eras or calendar), from the
//! slot's own timetable (variant 0), a day at a time: trains near midnight are not spaced against the next day's.

//! T-4553: the pass is worked out per component, the lines that share a stop's track or have trains timed with each other, which
//! no train outside can touch, and what a component's pass gave is kept (`GapCache`) under everything the component's pass reads,
//! so an edit that touches none of a component's inputs works out nothing there.

use std::collections::{BTreeMap, HashMap, HashSet};

use super::moves::{self, Move, Pair, Train};
use super::net::{LoopKind, ALIGHT_ONLY};
use super::params::{first_day_of_row, row_of_day, DAY_ROWS, SLOTS, WEEKDAYS, WEEKEND};
use super::service::{Lattice, Service};
use super::span::gaps::{shared_hops, SHARED};
use super::params::TURN_MIN_S;
use super::timing::GroupKey;
use super::world::TrackWorld;

mod auto;


/// Passes kept per component: with the one before the last kept too, an undo finds the pass from before the edit.
const KEEP: usize = 2;
/// Fewest seconds between trains of two lines leaving one platform onto one track.
pub const MIN_GAP_S: f64 = 90.0;
/// Fewest seconds between two trains of one line leaving one way (as `move_train::MIN_APART_S`).
const MIN_OWN_S: f64 = 60.0;
/// Furthest the game's own shifts (`Gap`, `Auto`) move a train either way.
const SHIFT_MAX_S: f64 = 1800.0;
const DAY: f64 = 86400.0;
/// Slack on the 90 s so a shift worked out to the boundary reads as clear.
const EPS: f64 = 1e-6;

/// `list.partition_point(pred)`, found by galloping out from `hint`: the same index, read mostly near the hint, so a search
/// near where a train already is in a long hop list touches a few nearby entries instead of the whole list's cache lines.
fn near<T>(list: &[T], hint: usize, pred: impl Fn(&T) -> bool) -> usize {
    let n = list.len();
    let h = hint.min(n);
    if h < n && pred(&list[h]) {
        // the answer is past h
        let (mut lo, mut step) = (h + 1, 1);
        while lo + step <= n && pred(&list[lo + step - 1]) {
            lo += step;
            step *= 2;
        }
        let hi = (lo + step).min(n);
        lo + list[lo..hi].partition_point(&pred)
    } else {
        // the answer is at h or before
        let (mut hi, mut step) = (h, 1);
        while hi >= step && !pred(&list[hi - step]) {
            hi -= step;
            step *= 2;
        }
        let lo = if hi >= step { hi - step + 1 } else { 0 };
        lo + list[lo..hi].partition_point(&pred)
    }
}

/// One departure of a running line on the reference day.
struct Tr {
    line: u32,
    run: u8,
    row: u8,
    /// its drawn time (the pattern's, with the player's move)
    draw: f64,
    hw: f64,
    /// the player's moves stay put; so does a circle's train and one with no shared stop
    fixed: bool,
    /// the shift, seconds: auto-space's and the gap's together
    s: f64,
    /// where auto-space put it (0 for a train of a line without it): the gap's shifts start from here
    home: f64,
    /// its line has auto-space on, so its train is moved to even out the gaps
    auto: bool,
    /// the stops this run leaves that no other line shares: its own wait there is scored once for each
    alone: f64,
    /// the key of the departure's moves
    key: f64,
    /// (hop, seconds after `draw`) of each shared stop it leaves
    stops: Vec<(u32, f64)>,
    /// per stop, about where it is in its hop's list: a hint for `near`, which other trains' shifts make a few places out
    pos: Vec<u32>,
    /// the train of its line and run before and after it
    before: Option<u32>,
    after: Option<u32>,
    /// one of those is not among the day's trains, or leaves the other side of a pause (`Lattice::pauses`)
    edge: bool,
    /// the departure its train takes next, the one whose train it takes, and the room the stand between gives (s)
    next: Option<u32>,
    prev: Option<u32>,
    room: f64,
    /// fewest seconds from its line's neighbours
    own_gap: f64,
    /// seconds it may shift and stay on the local day of its pattern departure (`moves::day_room`)
    day: (f64, f64),
    /// the train it moves with by the same seconds (`held_pairs`, weekdays): one at most, so every shift moves both
    partner: Option<u32>,
    /// the index in the player's step being checked that put it here (`gap_clash`)
    mine: Option<usize>,
    /// T-4915: the other train and shared hop that caused this train's gap shift, for its hover.
    cause: Option<(u32, u32)>,
}

/// A train the player's step would move: its line, run, departure in its pattern, where its pattern draws it on the day it
/// was picked, and the seconds it would be moved in all.
#[derive(Clone, Copy)]
pub(super) struct Hypo {
    pub line: u32,
    pub run: u8,
    pub dep: f64,
    /// its time of day as a move's key (`moves::key_of`), put in by `gap_clash`
    pub key: f64,
    pub base: f64,
    pub total: f64,
}

/// What stops a player's step: the line of the other train and when it leaves the stop the two share (the day's game time).
pub(super) struct GapClash {
    pub line: u32,
    pub at: f64,
}

/// What the gap's solve has moved, so a search that failed is not repeated while nothing it reads has (`Model::unchanged`).
/// Steps count the shifts made, from 1.
#[derive(Default)]
struct Seen {
    on: bool,
    step: u32,
    /// the time of the first bucket
    base: f64,
    /// per hop, per `SEEN_S` of time, the step of the last shift that moved a departure into, out of or within it
    hop: Vec<Vec<u32>>,
    /// per train, the step it last moved at
    moved: Vec<u32>,
    /// per train, the step its search last failed at (0: it has not failed since it was last searched)
    failed: Vec<u32>,
}

/// Seconds a bucket of `Seen::hop` covers.
const SEEN_S: f64 = 60.0;

impl Seen {
    fn new(hops: &[Vec<(f64, u32)>], trains: usize) -> Seen {
        let (lo, hi) = hops.iter().flatten().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), x| (a.min(x.0), b.max(x.0)));
        if !(lo <= hi) {
            return Seen::default();
        }
        // a shift and the gap either side reach this far past the departures as they stand
        let pad = 2.0 * SHIFT_MAX_S + 2.0 * MIN_GAP_S + SEEN_S;
        let n = ((hi - lo + 2.0 * pad) / SEEN_S) as usize + 1;
        Seen { on: true, step: 1, base: lo - pad, hop: vec![vec![0; n]; hops.len()], moved: vec![0; trains], failed: vec![0; trains] }
    }

    fn bucket(&self, t: f64) -> usize {
        let n = self.hop.first().map_or(1, |h| h.len());
        (((t - self.base) / SEEN_S).max(0.0) as usize).min(n - 1)
    }
}

struct Model {
    /// per hop, what its departures look like next to one another (`auto::Model::classes`), once an auto-space line needs it
    sig: Vec<u64>,
    scr: auto::Scratch,
    seen: Seen,
    trs: Vec<Tr>,
    /// per hop, its departures (time with the shift, train) sorted by time
    hops: Vec<Vec<(f64, u32)>>,
}

impl Model {
    /// A train and the one moved with it.
    fn group(&self, t: u32) -> Vec<u32> {
        let mut g = vec![t];
        g.extend(self.trs[t as usize].partner);
        g
    }

    /// The seconds the trains of `g` may be shifted to either way (they share one shift), counting their neighbours as they
    /// are now; None where none can.
    fn range(&self, g: &[u32]) -> Option<(f64, f64)> {
        let (mut lo, mut hi) = (-SHIFT_MAX_S, SHIFT_MAX_S);
        for &t in g {
            let tr = &self.trs[t as usize];
            let (mut l, mut h) = ((-SHIFT_MAX_S).max(tr.day.0), SHIFT_MAX_S.min(tr.day.1));
            if let Some(n) = tr.next {
                h = h.min(self.trs[n as usize].s + tr.room);
            }
            if let Some(p) = tr.prev {
                let p = &self.trs[p as usize];
                l = l.max(p.s - p.room);
            }
            if let Some(b) = tr.before {
                let b = &self.trs[b as usize];
                l = l.max(b.s + b.draw + tr.own_gap - tr.draw);
            }
            if let Some(a) = tr.after {
                let a = &self.trs[a as usize];
                h = h.min(a.s + a.draw - tr.own_gap - tr.draw);
            }
            // a train already past a limit stays where it is
            lo = lo.max(l.min(tr.s));
            hi = hi.min(h.max(tr.s));
        }
        (lo <= hi).then_some((lo, hi))
    }

    /// The smallest shift of `t` (and its partner) that clears every shared stop they leave, within their range: each
    /// departure of another line near a stop shuts out the shifts that would put them under the gap from it, and the shift
    /// nearest 0 outside what is shut out is the answer.
    fn clear_shift(&self, t: u32) -> Option<f64> {
        let g = self.group(t);
        if g.iter().any(|&u| self.trs[u as usize].fixed) {
            return None;
        }
        let (full_lo, full_hi) = self.range(&g)?;
        let home = self.trs[t as usize].home;
        // the nearest shift is looked for in a widening window, so most are found among the few trains near home
        let mut reach = 240.0f64;
        loop {
            let (lo, hi) = (full_lo.max(home - reach), full_hi.min(home + reach));
            if lo <= hi {
                if let Some(s) = self.nearest_clear(&g, lo, hi, home) {
                    return Some(s);
                }
            }
            // a wider window would search the same range again
            if reach >= SHIFT_MAX_S || (lo <= full_lo && hi >= full_hi) {
                return None;
            }
            reach *= 4.0;
        }
    }

    /// The shift nearest `home` within `lo..=hi` that leaves every stop of the trains of `g` the gap from other lines'
    /// departures: each such departure shuts out the shifts that would put a train under the gap from it.
    fn nearest_clear(&self, g: &[u32], lo: f64, hi: f64, home: f64) -> Option<f64> {
        // (from, to): the open stretches of shifts that leave a train of another line under the gap
        let mut shut: Vec<(f64, f64)> = vec![];
        for &u in g {
            let tr = &self.trs[u as usize];
            for (&(h, off), &hint) in tr.stops.iter().zip(&tr.pos) {
                let (list, at) = (&self.hops[h as usize], tr.draw + off);
                let from = near(list, hint as usize, |x| x.0 <= at + lo - MIN_GAP_S + EPS);
                for x in list[from..].iter().take_while(|x| x.0 < at + hi + MIN_GAP_S - EPS) {
                    if self.trs[x.1 as usize].line != tr.line && !g.contains(&x.1) {
                        shut.push((x.0 - at - MIN_GAP_S + EPS, x.0 - at + MIN_GAP_S - EPS));
                    }
                }
            }
        }
        shut.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut best: Option<f64> = None;
        let mut consider = |a: f64, b: f64| {
            let (a, b) = (a.max(lo), b.min(hi));
            if a <= b {
                let s = home.clamp(a, b);
                if best.map_or(true, |c| (s - home).abs() < (c - home).abs() || ((s - home).abs() == (c - home).abs() && s < c)) {
                    best = Some(s);
                }
            }
        };
        let mut open_from = f64::NEG_INFINITY;
        for (a, b) in shut {
            consider(open_from, a);
            open_from = open_from.max(b);
        }
        consider(open_from, f64::INFINITY);
        best
    }

    fn shift(&mut self, t: u32, s: f64) {
        if self.seen.on {
            self.seen.step += 1;
        }
        for u in self.group(t) {
            let was = self.trs[u as usize].s;
            self.trs[u as usize].s = s;
            if self.seen.on {
                self.seen.moved[u as usize] = self.seen.step;
                for &(h, off) in &self.trs[u as usize].stops {
                    let at = self.trs[u as usize].draw + off;
                    for x in [at + was, at + s] {
                        let b = self.seen.bucket(x);
                        self.seen.hop[h as usize][b] = self.seen.step;
                    }
                }
            }
            for i in 0..self.trs[u as usize].stops.len() {
                let (h, off) = self.trs[u as usize].stops[i];
                let (old, at) = (self.trs[u as usize].draw + off + was, self.trs[u as usize].draw + off + s);
                let before = |e: &(f64, u32), k: (f64, u32)| e.0 < k.0 || (e.0 == k.0 && e.1 < k.1);
                let hint = self.trs[u as usize].pos[i] as usize;
                let list = &mut self.hops[h as usize];
                let p = near(list, hint, |e| before(e, (old, u)));
                if list.get(p).map(|e| e.1) != Some(u) {
                    continue;
                }
                list[p].0 = at;
                let now = if at > old {
                    let q = near(&list[p + 1..], 0, |e| before(e, (at, u)));
                    list[p..=p + q].rotate_left(1);
                    p + q
                } else {
                    let q = near(&list[..p], p, |e| before(e, (at, u)));
                    list[q..=p].rotate_right(1);
                    q
                };
                self.trs[u as usize].pos[i] = now as u32;
            }
        }
    }

    /// When train `t` leaves the stop of hop `h`, shifted as it is now.
    fn leaves(&self, t: u32, h: u32) -> Option<f64> {
        let tr = &self.trs[t as usize];
        tr.stops.iter().find(|x| x.0 == h).map(|&(_, off)| tr.draw + off + tr.s)
    }

    /// Move trains until no pair of different lines leaves a stop within the gap, or none can move; the pairs left. A shift
    /// clears every stop of the train moved (`clear_shift`), so it makes no new pair: the pairs of a stop are found once.
    fn solve(&mut self) -> Vec<(u32, u32)> {
        self.seen = Seen::new(&self.hops, self.trs.len());
        let mut stuck: HashSet<(u32, u32)> = HashSet::new();
        for h in 0..self.hops.len() {
            let mut close: Vec<(u32, u32)> = vec![];
            let list = &self.hops[h];
            for (i, &(ti, x)) in list.iter().enumerate() {
                for &(tj, y) in &list[i + 1..] {
                    if tj - ti >= MIN_GAP_S - EPS {
                        break;
                    }
                    let (a, b) = (&self.trs[x as usize], &self.trs[y as usize]);
                    if a.line != b.line && a.partner != Some(y) {
                        close.push((x, y));
                    }
                }
            }
            for (x, y) in close {
                let (Some(tx), Some(ty)) = (self.leaves(x, h as u32), self.leaves(y, h as u32)) else { continue };
                if (tx - ty).abs() >= MIN_GAP_S - EPS {
                    continue;
                }
                let (a, b) = (&self.trs[x as usize], &self.trs[y as usize]);
                // the line that runs less often moves, the lower line on a tie; the other when it cannot
                let a_first = a.hw > b.hw || (a.hw == b.hw && a.line < b.line);
                let order = if a_first { [(x, y), (y, x)] } else { [(y, x), (x, y)] };
                let done = order.iter().any(|&(m, other)| match self.clear_shift_seen(m) {
                    Some(s) => {
                        self.shift(m, s);
                        for u in self.group(m) {
                            self.trs[u as usize].cause = Some((other, h as u32));
                        }
                        true
                    }
                    None => false,
                });
                // a shift clears every stop of the train moved, so a pair cleared here is cleared where it was stuck before
                if done {
                    stuck.remove(&(x.min(y), x.max(y)));
                } else {
                    stuck.insert((x.min(y), x.max(y)));
                }
            }
        }
        self.seen.on = false;
        let mut v: Vec<(u32, u32)> = stuck.into_iter().collect();
        v.sort();
        v
    }

    /// `clear_shift`, except that a train whose search failed is not searched again until a shift has touched something
    /// the search reads: a pair stuck at one stop is close at the next stops of their shared stretch too, and the search
    /// covers every stop at once.
    fn clear_shift_seen(&mut self, m: u32) -> Option<f64> {
        let since = self.seen.failed[m as usize];
        if since != 0 && self.unchanged(m, since) {
            #[cfg(test)]
            if CHECK.load(std::sync::atomic::Ordering::Relaxed) {
                assert!(self.clear_shift(m).is_none(), "gap pass: a search skipped as unchanged would have found a shift");
            }
            return None;
        }
        let r = self.clear_shift(m);
        self.seen.failed[m as usize] = if r.is_none() { self.seen.step } else { 0 };
        r
    }

    /// Whether nothing `clear_shift(m)` reads has moved since step `since`: its trains, the trains that bound their range,
    /// and the departures of every hop list near where they could go.
    fn unchanged(&self, m: u32, since: u32) -> bool {
        let g = self.group(m);
        let sn = &self.seen;
        let late = |u: Option<u32>| u.is_some_and(|u| sn.moved[u as usize] > since);
        if g.iter().any(|&u| {
            let tr = &self.trs[u as usize];
            sn.moved[u as usize] > since || late(tr.next) || late(tr.prev) || late(tr.before) || late(tr.after)
        }) {
            return false;
        }
        let Some((lo, hi)) = self.range(&g) else { return true };
        g.iter().all(|&u| {
            let tr = &self.trs[u as usize];
            tr.stops.iter().all(|&(h, off)| {
                let at = tr.draw + off;
                let (b0, b1) = (sn.bucket(at + lo - MIN_GAP_S), sn.bucket(at + hi + MIN_GAP_S));
                sn.hop[h as usize][b0..=b1].iter().all(|&x| x <= since)
            })
        })
    }

    /// When train `other` leaves the stop it shares with `me` within the gap of it, as seconds after `me`'s own departure.
    fn clash_after(&self, me: u32, other: u32) -> Option<f64> {
        let tr = &self.trs[me as usize];
        tr.stops.iter().find_map(|&(h, off)| {
            let at = tr.draw + off + tr.s;
            self.hops[h as usize].iter().find(|x| x.1 == other && (x.0 - at).abs() < MIN_GAP_S - EPS).map(|x| x.0 - tr.draw)
        })
    }
}

impl TrackWorld {
    /// The gap moves of every shared stretch, put into the lines' moves beside the player's (the pass above); with the gap
    /// off, none. Returns the pairs it could not clear. Each component is worked out only where something its pass reads has
    /// changed since it last was (`gap_cache`). `changed`: as `timing::retime`'s.
    pub(super) fn gap_moves(&mut self, changed: &[bool]) -> usize {
        let n = self.svc.lines.len();
        let mut fresh: Vec<Vec<Move>> = vec![vec![]; n];
        // the unchanged lines whose component's last pass stands: their moves are as that pass left them
        let mut stands = vec![false; n];
        let mut left = 0;
        let hops = if self.gap_on { shared_hops(&self.svc) } else { HashMap::new() };
        let mut cache = std::mem::take(&mut self.gap_cache);
        let mut kept: HashMap<u32, Vec<GapEntry>> = HashMap::new();
        if hops.values().any(|&h| h == SHARED) {
            let on = shared_lines(&self.svc, &hops);
            super::timing::spaced_pairs(&self.net, &mut self.svc, &on, changed);
            let comps = components(&self.svc, &hops);
            let occ = self.occ_table();
            for (lines, pairs) in comps.lines.iter().zip(&comps.pairs) {
                let mut was = cache.by.remove(&lines[0]).unwrap_or_default();
                let key = self.comp_key(lines, pairs, &occ, was.first().map(|e| &e.key), changed);
                let entry = match was.iter().position(|e| e.key == key) {
                    Some(i) => {
                        cache.hit += 1;
                        if i == 0 {
                            lines.iter().for_each(|&l| stands[l as usize] = !changed[l as usize]);
                        }
                        was.remove(i)
                    }
                    None => {
                        cache.miss += 1;
                        self.solve_comp(lines, pairs, &hops, &occ, key)
                    }
                };
                left += entry.left;
                for &(l, m) in entry.out.iter().filter(|x| !stands[x.0 as usize]) {
                    fresh[l as usize].push(m);
                }
                was.truncate(KEEP - 1);
                was.insert(0, entry);
                kept.insert(lines[0], was);
            }
        } else {
            // (else its keys would miss the edits until a stretch is shared again)
            self.svc.spaced.clear();
        }
        cache.by = kept;
        self.gap_cache = cache;
        for (l, f) in fresh.into_iter().enumerate().filter(|x| !stands[x.0]) {
            let cur = self.svc.moves_of(l);
            if f.is_empty() && cur.iter().all(|m| !m.kind.derived()) {
                continue;
            }
            let mut want = moves::player(&cur);
            want.extend(f);
            if *moves::sorted(want.clone()) != *cur {
                self.svc.set_eff(l, want);
            }
        }
        #[cfg(test)]
        if CHECK.load(std::sync::atomic::Ordering::Relaxed) && hops.values().any(|&h| h == SHARED) {
            crate::track::scans::without_counting(|| self.check_whole(left, &hops));
        }
        left
    }

    /// One component's pass: every kind of day's model solved, the moves it makes and the pairs it leaves.
    fn solve_comp(&self, lines: &[u32], pairs: &[Pair], hops: &HashMap<(u32, u32), u32>, occ: &[[f64; 2]], key: GroupKey) -> GapEntry {
        let (mut out, mut left) = (vec![], 0);
        for row in 0..DAY_ROWS {
            #[cfg(test)]
            let t = std::time::Instant::now();
            let mut model = self.build_row(row, hops, occ, &[], lines, pairs);
            #[cfg(test)]
            parts_add(&[t.elapsed().as_secs_f64() * 1e3, 0.0, 0.0]);
            left += model.settle().len();
            out.extend(model.moves());
        }
        GapEntry { key, out, left }
    }

    /// Per line and run, the longest time one of its trains holds a place it uses (`line_occ`, for every line in one scan).
    fn occ_table(&self) -> Vec<[f64; 2]> {
        let cap = &self.svc.cap;
        let mut t = vec![[0.0f64; 2]; self.svc.lines.len()];
        for r in (0..cap.res.len()).filter(|&r| !cap.is_follow(r)) {
            for u in cap.users_of(r) {
                if let Some(x) = t.get_mut(u.line as usize).and_then(|x| x.get_mut(u.run as usize)) {
                    *x = x.max(u.occ);
                }
            }
        }
        t
    }

    /// Everything a component's pass reads, as bits: each line's current departure pattern, player moves, timetables and stops,
    /// the places its trains hold, and the pairs it moves as one (never eras, shifts or the calendar). The stretches it shares
    /// follow from the lines' stops: every line that runs one is in the component.
    /// Two passes that read the same bits give the same moves. (A new input to `build_row` or what `line_trips_plain` reads goes
    /// in here too: the check in the tests, `check_whole`, fails where one is missing.)
    fn comp_key(&self, lines: &[u32], pairs: &[Pair], occ: &[[f64; 2]], last: Option<&GroupKey>, changed: &[bool]) -> GroupKey {
        let mut shared: Vec<u64> = self.net.slots().map(|s| s as u64).collect();
        for l in lines.iter().map(|&l| l as usize) {
            shared.extend([self.net.autospace(l) as u64, occ[l][0].to_bits(), occ[l][1].to_bits()]);
        }
        for p in pairs {
            for t in [p.timed, p.other] {
                shared.extend([t.line as u64, t.run as u64, t.lev as u64, t.place as u64]);
            }
        }
        GroupKey::read(last, changed, lines, shared, |l, out| self.line_words(l as usize, out))
    }

    /// Line `l`'s own part of `comp_key`.
    fn line_words(&self, l: usize, out: &mut Vec<u64>) {
        let (net, svc) = (&self.net, &self.svc);
        let Some(ls) = svc.lines.get(l).filter(|ls| ls.running && !ls.is_bus() && !ls.ferry) else { return out.push(0) };
        let Some(lat) = svc.lattice(net, l) else { return out.push(1) };
        out.extend([2, ls.ok as u64, (ls.kind == LoopKind::Circle) as u64, ls.is_loop() as u64, ls.one_way as u64]);
        lat_words(&lat, out);
        svc.cap_words(net, l, |w| out.push(w));
        out.extend(moves::words(&moves::player(&svc.moves_of(l))));
        if net.autospace(l) {
            out.extend((0..SLOTS).flat_map(|lev| [0, 1].map(|r| ls.gaps_s(net, l, lev, r).to_bits())));
        }
        out.extend([ls.stand.dwell_s, ls.stand.terminus_s].map(f64::to_bits));
        out.extend(ls.close_stands().map(f64::to_bits));
        out.extend(net.slots().map(|lev| net.line_tph_on(l, WEEKEND, lev).to_bits() as u64));
        let n = ls.stops.len();
        for (r, run) in ls.runs.iter().enumerate() {
            for lev in 0..SLOTS {
                out.extend([run.prof[lev].duration.to_bits(), fold(run.prof[lev].dep.iter().map(|x| x.to_bits()))]);
            }
            for k in 0..n.saturating_sub(1) {
                let (a, b) = (ls.stop_node(r, k), ls.stop_node(r, k + 1));
                let only = ls.stop_only_at(r, k);
                out.extend([a.map_or(u64::MAX, |x| x as u64), b.map_or(u64::MAX, |x| x as u64), run.passes(k) as u64, only as u64]);
            }
        }
    }

    /// T-4553: whether the player's step, which would leave `hypo` (a train and the trains timed with it) moved as given, leaves
    /// one of them under the gap from another line's train that cannot move aside (the pass is run with the step made, and
    /// the pairs it leaves are those the step adds). `row` is the kind of day of the trains. None with the gap off. Only the
    /// components the trains are in are worked out.
    pub(super) fn gap_clash(&self, row: usize, hypo: &[Hypo]) -> Option<GapClash> {
        let hypo: Vec<Hypo> = hypo
            .iter()
            .filter(|h| h.total != 0.0)
            .filter_map(|h| {
                let lat = self.svc.lattice(&self.net, h.line as usize)?;
                Some(Hypo { key: moves::key_of(h.dep, lat.shift + lat.lead), ..*h })
            })
            .collect();
        if !self.gap_on || hypo.is_empty() {
            return None;
        }
        let hops = shared_hops(&self.svc);
        if !hops.values().any(|&h| h == SHARED) {
            return None;
        }
        let comps = components(&self.svc, &hops);
        let (mut lines, mut pairs) = (vec![], vec![]);
        for (ls, ps) in comps.lines.iter().zip(&comps.pairs) {
            if ls.iter().any(|l| hypo.iter().any(|h| h.line == *l)) {
                lines.extend(ls.iter().copied());
                pairs.extend(ps.iter().copied());
            }
        }
        if lines.is_empty() {
            return None;
        }
        lines.sort_unstable();
        pairs.sort_by_key(|p| (p.timed, p.other));
        let occ = self.occ_table();
        let id = |m: &Model, t: u32| {
            let t = &m.trs[t as usize];
            (t.line, t.run, t.key.to_bits())
        };
        let mut was = self.build_row(row, &hops, &occ, &[], &lines, &pairs);
        let old: HashSet<_> = was.settle().into_iter().map(|(x, y)| (id(&was, x).min(id(&was, y)), id(&was, x).max(id(&was, y)))).collect();
        let mut now = self.build_row(row, &hops, &occ, &hypo, &lines, &pairs);
        for (x, y) in now.settle() {
            let (me, other) = match (now.trs[x as usize].mine, now.trs[y as usize].mine) {
                (Some(_), _) => (x, y),
                (_, Some(_)) => (y, x),
                _ => continue,
            };
            if old.contains(&(id(&now, x).min(id(&now, y)), id(&now, x).max(id(&now, y)))) {
                continue;
            }
            let (Some(i), Some(after)) = (now.trs[me as usize].mine, now.clash_after(me, other)) else { continue };
            return Some(GapClash { line: now.trs[other as usize].line, at: hypo[i].base + hypo[i].total + after });
        }
        None
    }

    /// The pass over every line at once, as before it was worked out by component, compared with the moves the lines have now.
    #[cfg(test)]
    fn check_whole(&self, left: usize, hops: &HashMap<(u32, u32), u32>) {
        let occ = &self.occ_table()[..];
        if self.svc.timing_held.is_none() {
            let mut fresh_svc = self.svc.clone();
            fresh_svc.spaced.clear();
            super::timing::spaced_pairs(&self.net, &mut fresh_svc, &shared_lines(&self.svc, hops), &vec![true; self.svc.lines.len()]);
            let mut got: Vec<(u32, Vec<Pair>)> = self.svc.spaced.iter().map(|(&k, (_, ps))| (k, ps.clone())).collect();
            let mut want: Vec<(u32, Vec<Pair>)> = fresh_svc.spaced.iter().map(|(&k, (_, ps))| (k, ps.clone())).collect();
            got.sort_by_key(|x| x.0);
            want.sort_by_key(|x| x.0);
            assert_eq!(got, want, "gap pass: cached spaced pairs differ from fresh (an input missing from cluster_key?)");
        }
        let n = self.svc.lines.len();
        let all: Vec<u32> = (0..n as u32).collect();
        let mut pairs = held_pairs(&self.svc);
        pairs.sort_by_key(|p| (p.timed, p.other));
        let mut whole: Vec<Vec<Move>> = vec![vec![]; n];
        let mut whole_left = 0;
        for row in 0..DAY_ROWS {
            let mut model = self.build_row(row, hops, occ, &[], &all, &pairs);
            whole_left += model.settle().len();
            for (l, m) in model.moves() {
                whole[l as usize].push(m);
            }
        }
        let norm = |v: &[Move]| -> Vec<(u8, u64, u8, u32, u32, u32)> {
            let mut x: Vec<_> = v.iter().map(|m| (m.row, m.at.to_bits(), m.run, m.secs.to_bits(), m.other_line, m.other_at.to_bits())).collect();
            x.sort();
            x
        };
        for l in 0..n {
            let derived: Vec<Move> = self.svc.moves_of(l).iter().copied().filter(|m| m.kind.derived()).collect();
            assert_eq!(norm(&derived), norm(&whole[l]), "gap pass: line {l}'s moves from the kept components are not the whole pass's (an input missing from comp_key?)");
        }
        assert_eq!(left, whole_left, "gap pass: pairs left");
    }

    /// The model of one kind of day's reference day: every running rail and tram line's trains that leave a shared stop, as
    /// they run without the gap's moves, `hypo` made as well.
    fn build_row(&self, row: usize, hops: &HashMap<(u32, u32), u32>, occ: &[[f64; 2]], hypo: &[Hypo], lines: &[u32], pairs: &[Pair]) -> Model {
        let (net, svc) = (&self.net, &self.svc);
        let mut hop_id: HashMap<(u32, u32), u32> = HashMap::new();
        let mut trs: Vec<Tr> = vec![];
        let mut by_run: HashMap<(u32, u8), Vec<u32>> = HashMap::new();
        // the lines with trains timed to another's (weekdays only, as `retime` times them) join the model to move with them
        let paired: HashSet<u32> = if row == WEEKDAYS { pairs.iter().flat_map(|p| [p.timed.line, p.other.line]).collect() } else { HashSet::new() };
        // one fixed day per kind of day (plain week, no eras or calendar), so moves never depend on date or edit history
        let ref_day = first_day_of_row(super::timing::DAY_REF, row);
        for &l in lines {
            let l = l as usize;
            let Some(ls) = svc.lines.get(l).filter(|ls| ls.running && !ls.is_bus() && !ls.ferry) else { continue };
            let n = ls.stops.len();
            let shared = |r: usize, k: usize| Some((ls.stop_node(r, k)?, ls.stop_node(r, k + 1)?)).filter(|h| hops.get(h) == Some(&SHARED));
            if !paired.contains(&(l as u32)) && !(0..2).any(|r| (0..n.saturating_sub(1)).any(|k| shared(r, k).is_some())) {
                continue;
            }
            let Some(lat) = svc.lattice(net, l) else { continue };
            let day = (ref_day as f64) * DAY - lat.shift;
            // the day's trains are those whose pattern leaves in it, not where they are drawn (a moved train would leave or enter
            // the day with its move); trains of the days either side stay as the neighbours that bound a move
            let (dur, hcap) = svc.reach_over(net, l, &[]);
            let (earlier, later) = svc.move_reach(l, &[], true);
            let pad = dur + hcap + earlier.max(later) + 120.0;
            let trips: Vec<_> = svc
                .line_trips_plain(net, l, day - pad, day + DAY + pad)
                .into_iter()
                .filter(|t| (t.run as usize) < 2 && row_of_day(((t.dep + lat.shift) / DAY).floor() as i64) == row)
                .collect();
            let in_day = |t: &crate::track::service::Trip| t.dep >= day && t.dep < day + DAY;
            let stand = ls.close_stands().map(|s| s.min(TURN_MIN_S));
            let occ = [occ[l][0].max(MIN_OWN_S), occ[l][1].max(MIN_OWN_S)];
            // the stops each run leaves for a shared stretch, as (stop, hop)
            let ks: [Vec<(usize, u32)>; 2] = std::array::from_fn(|r| {
                (0..n.saturating_sub(1))
                    .filter(|&k| !ls.runs[r].passes(k) && ls.stop_only_at(r, k) & ALIGHT_ONLY == 0)
                    .filter_map(|k| {
                        let h = shared(r, k)?;
                        let next = hop_id.len() as u32;
                        Some((k, *hop_id.entry(h).or_insert(next)))
                    })
                    .collect()
            });
            let ids: Vec<u32> = (0..trips.len() as u32).map(|i| trs.len() as u32 + i).collect();
            // the player's moves alone: where a train sits without the game's own
            let ng = moves::player(&svc.moves_of(l));
            let daily = net.daily_of(l).is_some();
            let spaced = !daily && net.autospace(l);
            let alone: [f64; 2] = std::array::from_fn(|r| {
                (0..n.saturating_sub(1))
                    .filter(|&k| !ls.runs[r].passes(k) && ls.stop_only_at(r, k) & ALIGHT_ONLY == 0 && shared(r, k).is_none())
                    .count() as f64
            });
            let ofs = lat.shift + lat.lead;
            let mut d0 = Vec::with_capacity(trips.len());
            for t in &trips {
                let r = t.run as usize;
                let base = t.draw - t.moved as f64;
                let key = moves::key_of(t.dep, ofs);
                let h = hypo.iter().position(|h| in_day(t) && h.line == l as u32 && h.run == t.run && moves::apart(h.key, key) < 0.5 * t.hw.max(1.0));
                let own = moves::secs(&ng, r, t.dep, t.hw, ofs, row);
                let draw = base + h.map_or(own, |i| hypo[i].total);
                d0.push(draw);
                let prof = ls.prof_of(r, t.level as usize, 0);
                let stops: Vec<(u32, f64)> = if in_day(t) { ks[r].iter().filter_map(|&(k, h)| Some((h, *prof.dep.get(k)?))).collect() } else { vec![] };
                if in_day(t) {
                    by_run.entry((l as u32, t.run)).or_default().push(trs.len() as u32);
                }
                trs.push(Tr {
                    line: l as u32,
                    run: t.run,
                    row: row as u8,
                    draw,
                    hw: t.hw,
                    fixed: daily || h.is_some() || own != 0.0 || ls.kind == LoopKind::Circle || !in_day(t),
                    s: 0.0,
                    home: 0.0,
                    auto: spaced,
                    alone: alone[r],
                    key,
                    stops,
                    pos: vec![],
                    before: None,
                    after: None,
                    edge: false,
                    next: None,
                    prev: None,
                    room: 0.0,
                    own_gap: occ[r],
                    day: moves::day_room(t.dep, lat.shift),
                    partner: None,
                    mine: h,
                    cause: None,
                });
            }
            let local_day = |g: f64| ((g + lat.shift) / DAY).floor() as i64;
            let pauses = lat.pauses(local_day(day - pad)..=local_day(day + DAY + pad));
            for (i, t) in trips.iter().enumerate() {
                if let Some(j) = trips[..i].iter().rposition(|u| u.run == t.run) {
                    trs[ids[i] as usize].before = Some(ids[j]);
                    trs[ids[j] as usize].after = Some(ids[i]);
                    if !in_day(&trips[j]) || !in_day(t) || pauses.iter().any(|&p| trips[j].dep < p && p < t.dep) {
                        trs[ids[i] as usize].edge = true;
                        trs[ids[j] as usize].edge = true;
                    }
                }
                if let Some(nx) = t.next {
                    // (`line_trips_plain` sorts by `draw`)
                    let at = trips.partition_point(|u| u.draw < nx);
                    if let Some(u) = (at..trips.len()).take_while(|&u| trips[u].draw == nx).find(|&u| t.takes(&trips[u])) {
                        let dur = ls.prof_of(t.run as usize, t.level as usize, 0).duration;
                        trs[ids[i] as usize].next = Some(ids[u]);
                        trs[ids[u] as usize].prev = Some(ids[i]);
                        trs[ids[i] as usize].room = (d0[u] - d0[i] - dur - stand[t.run as usize]).max(0.0);
                    }
                }
            }
        }
        // trains timed with each other (on weekdays only, as `retime` times them) move together, a train with one other only, the
        // first in the pairs' order: one moving with two would leave one of them behind whenever the other's pair moved
        if row == WEEKDAYS && !pairs.is_empty() {
            let find = |t: Train| -> Option<u32> {
                let list = by_run.get(&(t.line, t.run))?;
                let key = svc.place_key(net, t)?;
                list.iter().copied().find(|&i| moves::apart(trs[i as usize].key, key) < 0.5 * trs[i as usize].hw.max(1.0))
            };
            let mut links: Vec<(u32, u32)> = vec![];
            for p in pairs.iter().filter(|p| by_run.contains_key(&(p.timed.line, p.timed.run)) && by_run.contains_key(&(p.other.line, p.other.run))) {
                if let (Some(a), Some(b)) = (find(p.timed), find(p.other)) {
                    links.push((a, b));
                }
            }
            for (a, b) in links {
                if a != b && trs[a as usize].partner.is_none() && trs[b as usize].partner.is_none() {
                    trs[a as usize].partner = Some(b);
                    trs[b as usize].partner = Some(a);
                }
            }
        }
        // a train with no shared stop and none to move with stays put
        for tr in trs.iter_mut().filter(|t| t.stops.is_empty() && t.partner.is_none()) {
            tr.fixed = true;
        }
        // (time, train, its stop) per hop
        let mut lists: Vec<Vec<(f64, u32, u32)>> = vec![vec![]; hop_id.len()];
        for (i, tr) in trs.iter().enumerate() {
            for (k, &(h, off)) in tr.stops.iter().enumerate() {
                lists[h as usize].push((tr.draw + off, i as u32, k as u32));
            }
        }
        for tr in &mut trs {
            tr.pos = vec![0; tr.stops.len()];
        }
        for l in &mut lists {
            l.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            for (j, &(_, i, k)) in l.iter().enumerate() {
                trs[i as usize].pos[k as usize] = j as u32;
            }
        }
        let hops = lists.into_iter().map(|l| l.into_iter().map(|x| (x.0, x.1)).collect()).collect();
        Model { sig: vec![], scr: Default::default(), seen: Seen::default(), hops, trs }
    }

    /// Largest `Seen::hop` bucket count across components on `row`, for testing that the fixed-day model stays within a day.
    #[cfg(test)]
    pub(super) fn seen_buckets(&self, row: usize) -> usize {
        let hops = shared_hops(&self.svc);
        let comps = components(&self.svc, &hops);
        let occ = self.occ_table();
        comps
            .lines
            .iter()
            .zip(&comps.pairs)
            .map(|(lines, pairs)| {
                let m = self.build_row(row, &hops, &occ, &[], lines, pairs);
                Seen::new(&m.hops, m.trs.len()).hop.iter().map(Vec::len).max().unwrap_or(0)
            })
            .max()
            .unwrap_or(0)
    }
}

/// What one component's pass gave, with the key it read (`TrackWorld::comp_key`).
pub(super) struct GapEntry {
    key: GroupKey,
    /// (line, move) of every gap move of every kind of day
    out: Vec<(u32, Move)>,
    left: usize,
}

/// The components' last `KEEP` passes, newest first, by each one's first line; `hit` and `miss` count the components kept and
/// worked out.
#[derive(Default)]
pub struct GapCache {
    by: HashMap<u32, Vec<GapEntry>>,
    pub hit: usize,
    pub miss: usize,
}
/// The lines the pass works out together, each ascending (so the hops and trains are numbered as one pass over every line
/// numbers them), with the pairs of trains timed together that lie in each: lines that run one hop between two stops joined,
/// and the lines of every pair. A line that shares no stretch with any of its component's lines but a pair is in it too, as its
/// trains move with those of the pair.
struct Components {
    lines: Vec<Vec<u32>>,
    pairs: Vec<Vec<Pair>>,
}

fn components(svc: &Service, hops: &HashMap<(u32, u32), u32>) -> Components {
    fn root(up: &mut [u32], mut x: u32) -> u32 {
        while up[x as usize] != x {
            up[x as usize] = up[up[x as usize] as usize];
            x = up[x as usize];
        }
        x
    }
    fn join(up: &mut [u32], a: u32, b: u32) {
        let (ra, rb) = (root(up, a), root(up, b));
        up[ra.max(rb) as usize] = ra.min(rb);
    }
    let n = svc.lines.len();
    let mut up: Vec<u32> = (0..n as u32).collect();
    let (mut on, mut in_pair) = (vec![false; n], vec![false; n]);
    let mut owner: HashMap<(u32, u32), u32> = HashMap::new();
    for l in 0..n {
        let Some(ls) = svc.lines.get(l).filter(|ls| ls.running && !ls.is_bus() && !ls.ferry) else { continue };
        for r in 0..2 {
            for k in 0..ls.stops.len().saturating_sub(1) {
                let (Some(a), Some(b)) = (ls.stop_node(r, k), ls.stop_node(r, k + 1)) else { continue };
                if hops.get(&(a, b)) == Some(&SHARED) {
                    on[l] = true;
                    let o = *owner.entry((a, b)).or_insert(l as u32);
                    join(&mut up, o, l as u32);
                }
            }
        }
    }
    let all = held_pairs(svc);
    for p in &all {
        join(&mut up, p.timed.line, p.other.line);
        in_pair[p.timed.line as usize] = true;
        in_pair[p.other.line as usize] = true;
    }
    let mut by: BTreeMap<u32, (Vec<u32>, Vec<Pair>, bool)> = BTreeMap::new();
    for l in (0..n).filter(|&l| on[l] || in_pair[l]) {
        let e = by.entry(root(&mut up, l as u32)).or_default();
        e.0.push(l as u32);
        e.2 |= on[l];
    }
    for p in all {
        if let Some(e) = by.get_mut(&root(&mut up, p.timed.line)) {
            e.1.push(p);
        }
    }
    let mut out = Components { lines: vec![], pairs: vec![] };
    for (_, (lines, mut pairs, shares)) in by {
        if shares {
            pairs.sort_by_key(|p| (p.timed, p.other));
            out.lines.push(lines);
            out.pairs.push(pairs);
        }
    }
    out
}

/// Running rail and tram lines that leave at least one shared hop.
fn shared_lines(svc: &Service, hops: &HashMap<(u32, u32), u32>) -> Vec<u32> {
    (0..svc.lines.len())
        .filter(|&l| {
            let Some(ls) = svc.lines.get(l).filter(|ls| ls.running && !ls.is_bus() && !ls.ferry) else { return false };
            (0..2).any(|r| {
                (0..ls.stops.len().saturating_sub(1))
                    .any(|k| matches!((ls.stop_node(r, k), ls.stop_node(r, k + 1)), (Some(a), Some(b)) if hops.get(&(a, b)) == Some(&SHARED)))
            })
        })
        .map(|l| l as u32)
        .collect()
}

/// T-6454: the pairs the pass moves as one: those `timing::spaced_pairs` timed at the player's spacing (without the
/// game's gap/auto moves), whose timed train ran a timetable of its own. Because these never depend on what the pass
/// moved, one pass and one retime settle.
fn held_pairs(svc: &Service) -> Vec<Pair> {
    let n = svc.lines.len();
    svc.spaced
        .values()
        .flat_map(|(_, ps)| ps.iter().copied())
        .filter(|p| (p.timed.line as usize) < n && (p.other.line as usize) < n)
        .collect()
}

fn lat_words(lat: &Lattice, out: &mut Vec<u64>) {
    out.extend(lat.tph.iter().chain(&lat.rest_tph).map(|x| x.to_bits() as u64));
    out.extend(lat.off.iter().chain(&lat.phase).chain(&lat.rest_off).chain(&lat.rest_phase).chain([&lat.lead, &lat.shift]).map(|x| x.to_bits()));
    out.push(lat.rest_on as u64);
    out.extend(lat.period_slot.iter().map(|&s| s as u64));
    out.extend(lat.hours.words());
    if let Some(d) = &lat.daily {
        d.words(out);
    }
}

/// Bits of every number in `xs`, folded (FNV-1a over the words).
fn fold(xs: impl Iterator<Item = u64>) -> u64 {
    xs.fold(0xcbf2_9ce4_8422_2325, |h, x| (h ^ x).wrapping_mul(0x100_0000_01b3))
}

/// Milliseconds the components' passes spent building their models, in auto-space and in the gap's solve, since the last
/// `parts_take` (the timing test reads them).
#[cfg(test)]
static PARTS: std::sync::Mutex<[f64; 3]> = std::sync::Mutex::new([0.0; 3]);

#[cfg(test)]
fn parts_add(x: &[f64; 3]) {
    let mut p = PARTS.lock().unwrap();
    for i in 0..3 {
        p[i] += x[i];
    }
}

#[cfg(test)]
pub fn parts_take() -> [f64; 3] {
    std::mem::take(&mut *PARTS.lock().unwrap())
}

/// Tests compare every pass with the whole one (`TrackWorld::check_whole`); the timing test turns it off.
#[cfg(test)]
pub static CHECK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// The lines of each component (the timing test reads them).
#[cfg(test)]
pub fn component_lines(w: &TrackWorld) -> Vec<Vec<u32>> {
    components(&w.svc, &shared_hops(&w.svc)).lines
}

/// Milliseconds of the parts of a pass that run whatever changed (the timing test reads them): the shared hops, the
/// components, the places held, and every component's key.
#[cfg(test)]
pub fn overhead_ms(w: &TrackWorld) -> [f64; 4] {
    let t = std::time::Instant::now();
    let hops = shared_hops(&w.svc);
    let t1 = t.elapsed().as_secs_f64() * 1e3;
    let comps = components(&w.svc, &hops);
    let t2 = t.elapsed().as_secs_f64() * 1e3;
    let occ = w.occ_table();
    let t3 = t.elapsed().as_secs_f64() * 1e3;
    let every = vec![true; w.svc.lines.len()];
    for (l, p) in comps.lines.iter().zip(&comps.pairs) {
        std::hint::black_box(w.comp_key(l, p, &occ, None, &every));
    }
    let t4 = t.elapsed().as_secs_f64() * 1e3;
    [t1, t2 - t1, t3 - t2, t4 - t3]
}
