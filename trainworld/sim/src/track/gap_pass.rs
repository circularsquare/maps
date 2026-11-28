//! T-4552 (T-4511 stage 10): the 90 s minimum gap. After the spacing has placed the phases, trains of different lines that leave
//! one platform for one platform at the next stop (`span::gaps::shared_hops`, a shared stretch's stops) are moved apart until
//! they leave at least `MIN_GAP_S` apart wherever their ranges allow: the train of the line that runs less often moves, by the
//! smallest shift that clears every shared stop it leaves (notes/T-4511.md "The 90 s minimum gap"). The shifts are moves of kind
//! `Gap` in `Service::moves`, worked out again on every `retime` from the player's moves alone and never stored or saved, so a
//! load, an undo and every window agree. A train the player moved stays where it is (a player's step that would leave it under the gap from a train that can't move aside is refused, `gap_clash`), a train timed with another (`Service::partners`) moves with it, and no
//! train enters or leaves service: a shift keeps its train's stand at each end (rule 1 of `move_range`) and the line's own
//! trains `line_occ` apart (rule 2), counting the other trains' gap shifts.
//!
//! Worked out on each kind of day's reference day, from the slot's own timetable (variant 0), a day at a time: trains near
//! midnight are not spaced against the next day's.

use std::collections::{HashMap, HashSet};

use super::moves::{self, Move, MoveKind, Train, MAX_MOVE_S};
use super::net::{LoopKind, ALIGHT_ONLY};
use super::params::{DAY_ROWS, WEEKDAYS};
use super::span::gaps::{shared_hops, SHARED};
use super::timing::TURN_MIN_S;
use super::world::TrackWorld;

/// Fewest seconds between trains of two lines leaving one platform onto one track.
pub const MIN_GAP_S: f64 = 90.0;
/// Fewest seconds between two trains of one line leaving one way (as `move_train::MIN_APART_S`).
const MIN_OWN_S: f64 = 60.0;
const DAY: f64 = 86400.0;
/// A shift under this is none.
const MIN_SHIFT_S: f64 = 0.5;
/// Slack on the 90 s so a shift worked out to the boundary reads as clear.
const EPS: f64 = 1e-6;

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
    /// the gap shift, seconds
    s: f64,
    /// the key of the departure's moves
    key: f64,
    /// (hop, seconds after `draw`) of each shared stop it leaves
    stops: Vec<(u32, f64)>,
    /// the train of its line and run before and after it
    before: Option<u32>,
    after: Option<u32>,
    /// the departure its train takes next, the one whose train it takes, and the room the stand between gives (s)
    next: Option<u32>,
    prev: Option<u32>,
    room: f64,
    /// fewest seconds from its line's neighbours
    own_gap: f64,
    /// the trains `retime` timed directly with it (weekdays), which move with it by the same seconds
    partners: Vec<u32>,
    /// the index in the player's step being checked that put it here (`gap_clash`)
    mine: Option<usize>,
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

struct Model {
    trs: Vec<Tr>,
    /// per hop, its departures (time with the shift, train) sorted by time
    hops: Vec<Vec<(f64, u32)>>,
}

impl Model {
    /// A train and the trains moved with it.
    fn group(&self, t: u32) -> Vec<u32> {
        let mut g = vec![t];
        g.extend(self.trs[t as usize].partners.iter().copied());
        g
    }

    /// The seconds the trains of `g` may be shifted to either way (they share one shift), counting their neighbours as they
    /// are now; None where none can.
    fn range(&self, g: &[u32]) -> Option<(f64, f64)> {
        let (mut lo, mut hi) = (-MAX_MOVE_S, MAX_MOVE_S);
        for &t in g {
            let tr = &self.trs[t as usize];
            let (mut l, mut h) = (-MAX_MOVE_S, MAX_MOVE_S);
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

    /// The smallest shift of `t` (and its partners) that clears every shared stop they leave, within their range: each
    /// departure of another line near a stop shuts out the shifts that would put them under the gap from it, and the shift
    /// nearest 0 outside what is shut out is the answer.
    fn clear_shift(&self, t: u32) -> Option<f64> {
        let g = self.group(t);
        if g.iter().any(|&u| self.trs[u as usize].fixed) {
            return None;
        }
        let (full_lo, full_hi) = self.range(&g)?;
        // the nearest shift is looked for in a widening window, so most are found among the few trains near 0
        let mut reach = 240.0f64;
        loop {
            let (lo, hi) = (full_lo.max(-reach), full_hi.min(reach));
            if lo <= hi {
                if let Some(s) = self.nearest_clear(&g, lo, hi) {
                    return Some(s);
                }
            }
            if reach >= MAX_MOVE_S {
                return None;
            }
            reach *= 4.0;
        }
    }

    /// The shift nearest 0 within `lo..=hi` that leaves every stop of the trains of `g` the gap from other lines'
    /// departures: each such departure shuts out the shifts that would put a train under the gap from it.
    fn nearest_clear(&self, g: &[u32], lo: f64, hi: f64) -> Option<f64> {
        // (from, to): the open stretches of shifts that leave a train of another line under the gap
        let mut shut: Vec<(f64, f64)> = vec![];
        for &u in g {
            let tr = &self.trs[u as usize];
            for &(h, off) in &tr.stops {
                let (list, at) = (&self.hops[h as usize], tr.draw + off);
                let from = list.partition_point(|x| x.0 <= at + lo - MIN_GAP_S + EPS);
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
                let s = 0.0f64.clamp(a, b);
                if best.map_or(true, |c| s.abs() < c.abs() || (s.abs() == c.abs() && s < c)) {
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
        for u in self.group(t) {
            let was = self.trs[u as usize].s;
            self.trs[u as usize].s = s;
            for i in 0..self.trs[u as usize].stops.len() {
                let (h, off) = self.trs[u as usize].stops[i];
                let (old, at) = (self.trs[u as usize].draw + off + was, self.trs[u as usize].draw + off + s);
                let before = |e: &(f64, u32), k: (f64, u32)| e.0 < k.0 || (e.0 == k.0 && e.1 < k.1);
                let list = &mut self.hops[h as usize];
                let p = list.partition_point(|e| before(e, (old, u)));
                if list.get(p).map(|e| e.1) != Some(u) {
                    continue;
                }
                list[p].0 = at;
                if at > old {
                    let q = list[p + 1..].partition_point(|e| before(e, (at, u)));
                    list[p..=p + q].rotate_left(1);
                } else {
                    let q = list[..p].partition_point(|e| before(e, (at, u)));
                    list[q..=p].rotate_right(1);
                }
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
                    if a.line != b.line && !a.partners.contains(&y) {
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
                let order = if a_first { [x, y] } else { [y, x] };
                let done = order.iter().any(|&m| match self.clear_shift(m) {
                    Some(s) => {
                        self.shift(m, s);
                        true
                    }
                    None => false,
                });
                if !done {
                    stuck.insert((x.min(y), x.max(y)));
                }
            }
        }
        let mut v: Vec<(u32, u32)> = stuck.into_iter().collect();
        v.sort();
        v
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
    /// off, none. Returns the pairs it could not clear.
    pub(super) fn gap_moves(&mut self) -> usize {
        let n = self.svc.lines.len();
        let mut fresh: Vec<Vec<Move>> = vec![vec![]; n];
        let mut left = 0;
        let hops = if self.gap_on { shared_hops(&self.svc) } else { HashMap::new() };
        if hops.values().any(|&h| h == SHARED) {
            for row in 0..DAY_ROWS {
                let mut model = self.build_row(row, &hops, &[]);
                left += model.solve().len();
                for tr in model.trs.iter().filter(|t| !t.fixed && t.s.abs() >= MIN_SHIFT_S) {
                    fresh[tr.line as usize].push(Move { run: tr.run, at: tr.key, secs: tr.s as f32, kind: MoveKind::Gap, row: tr.row });
                }
            }
        }
        for (l, f) in fresh.into_iter().enumerate() {
            let cur = self.svc.moves_of(l);
            let mut want: Vec<Move> = cur.iter().copied().filter(|m| m.kind != MoveKind::Gap).collect();
            want.extend(f);
            if *moves::sorted(want.clone()) != *cur {
                self.svc.set_eff(l, want);
            }
        }
        left
    }

    /// T-4553: whether the player's step, which would leave `hypo` (a train and the trains timed with it) moved as given, leaves
    /// one of them under the gap from another line's train that cannot move aside (the pass is run with the step made, and
    /// the pairs it leaves are those the step adds). `row` is the kind of day of the trains. None with the gap off.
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
        let id = |m: &Model, t: u32| {
            let t = &m.trs[t as usize];
            (t.line, t.run, t.key.to_bits())
        };
        let mut was = self.build_row(row, &hops, &[]);
        let old: HashSet<_> = was.solve().into_iter().map(|(x, y)| (id(&was, x).min(id(&was, y)), id(&was, x).max(id(&was, y)))).collect();
        let mut now = self.build_row(row, &hops, &hypo);
        for (x, y) in now.solve() {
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

    /// The model of one kind of day's reference day: every running rail and tram line's trains that leave a shared stop, as
    /// they run without the gap's moves, `hypo` made as well.
    fn build_row(&self, row: usize, hops: &HashMap<(u32, u32), u32>, hypo: &[Hypo]) -> Model {
        let (net, svc) = (&self.net, &self.svc);
        let mut hop_id: HashMap<(u32, u32), u32> = HashMap::new();
        let mut trs: Vec<Tr> = vec![];
        let mut by_run: HashMap<(u32, u8), Vec<u32>> = HashMap::new();
        // the lines with trains timed to another's (weekdays only, as `retime` times them) join the model to move with them
        let paired: HashSet<u32> = if row == WEEKDAYS { svc.pairs.values().flatten().flat_map(|p| [p.timed.line, p.other.line]).collect() } else { HashSet::new() };
        for l in 0..svc.lines.len() {
            let Some(ls) = svc.lines.get(l).filter(|ls| ls.running && !ls.is_bus() && !ls.ferry) else { continue };
            let n = ls.stops.len();
            let shared = |r: usize, k: usize| Some((ls.stop_node(r, k)?, ls.stop_node(r, k + 1)?)).filter(|h| hops.get(h) == Some(&SHARED));
            if !paired.contains(&(l as u32)) && !(0..2).any(|r| (0..n.saturating_sub(1)).any(|k| shared(r, k).is_some())) {
                continue;
            }
            let Some(lat) = svc.lattice(net, l) else { continue };
            let day = (svc.ref_day_row(l, row) as f64) * DAY - lat.shift;
            let trips: Vec<_> = svc.line_trips(net, l, day, day + DAY).into_iter().filter(|t| (t.run as usize) < 2 && lat.row_at(t.dep) == row).collect();
            let stand = ls.close_stand(net, l as u32).min(TURN_MIN_S);
            let occ = [self.line_occ(l as u32, 0).max(MIN_OWN_S), self.line_occ(l as u32, 1).max(MIN_OWN_S)];
            // the stops each run leaves for a shared stretch, as (stop, hop)
            let ks: [Vec<(usize, u32)>; 2] = std::array::from_fn(|r| {
                (0..n.saturating_sub(1))
                    .filter(|&k| !ls.runs[r].passes(k) && ls.only.get(if r == 0 { k } else { n - 1 - k }).copied().unwrap_or(0) != ALIGHT_ONLY)
                    .filter_map(|k| {
                        let h = shared(r, k)?;
                        let next = hop_id.len() as u32;
                        Some((k, *hop_id.entry(h).or_insert(next)))
                    })
                    .collect()
            });
            let ids: Vec<u32> = (0..trips.len() as u32).map(|i| trs.len() as u32 + i).collect();
            // the player's moves alone: where a train sits without the gap's
            let ng: Vec<Move> = svc.moves_of(l).iter().copied().filter(|m| m.kind != MoveKind::Gap).collect();
            let ofs = lat.shift + lat.lead;
            let mut d0 = Vec::with_capacity(trips.len());
            for t in &trips {
                let r = t.run as usize;
                let base = t.draw - t.moved as f64;
                let key = moves::key_of(t.dep, ofs);
                let h = hypo.iter().position(|h| h.line == l as u32 && h.run == t.run && moves::apart(h.key, key) < 0.5 * t.hw.max(1.0));
                let own = moves::secs(&ng, r, t.dep, t.hw, ofs, row);
                let draw = base + h.map_or(own, |i| hypo[i].total);
                d0.push(draw);
                let prof = ls.prof_of(r, t.level as usize, 0);
                let stops: Vec<(u32, f64)> = ks[r].iter().filter_map(|&(k, h)| Some((h, *prof.dep.get(k)?))).collect();
                by_run.entry((l as u32, t.run)).or_default().push(trs.len() as u32);
                trs.push(Tr {
                    line: l as u32,
                    run: t.run,
                    row: row as u8,
                    draw,
                    hw: t.hw,
                    fixed: h.is_some() || own != 0.0 || ls.kind == LoopKind::Circle,
                    s: 0.0,
                    key,
                    stops,
                    before: None,
                    after: None,
                    next: None,
                    prev: None,
                    room: 0.0,
                    own_gap: occ[r],
                    partners: vec![],
                    mine: h,
                });
            }
            let by_draw: Vec<(f64, usize)> = {
                let mut v: Vec<(f64, usize)> = trips.iter().enumerate().map(|(i, t)| (t.draw, i)).collect();
                v.sort_by(|a, b| a.0.total_cmp(&b.0));
                v
            };
            for (i, t) in trips.iter().enumerate() {
                if let Some(j) = trips[..i].iter().rposition(|u| u.run == t.run) {
                    trs[ids[i] as usize].before = Some(ids[j]);
                    trs[ids[j] as usize].after = Some(ids[i]);
                }
                if let Some(nx) = t.next {
                    let at = by_draw.partition_point(|x| x.0 < nx - 0.5);
                    if let Some(&(_, u)) = by_draw.get(at).filter(|x| (x.0 - nx).abs() < 0.5) {
                        let dur = ls.prof_of(t.run as usize, t.level as usize, 0).duration;
                        trs[ids[i] as usize].next = Some(ids[u]);
                        trs[ids[u] as usize].prev = Some(ids[i]);
                        trs[ids[i] as usize].room = (d0[u] - d0[i] - dur - stand).max(0.0);
                    }
                }
            }
        }
        // trains timed with each other (on weekdays only, as `retime` times them) move together
        if row == WEEKDAYS && !svc.pairs.is_empty() {
            let find = |t: Train| -> Option<u32> {
                let list = by_run.get(&(t.line, t.run))?;
                let key = svc.place_key(net, t)?;
                list.iter().copied().find(|&i| moves::apart(trs[i as usize].key, key) < 0.5 * trs[i as usize].hw.max(1.0))
            };
            let timed = |x: &Train| svc.lines.get(x.line as usize).and_then(|ls| ls.runs.get(x.run as usize)).is_some_and(|r| r.var_at(x.lev as usize, x.place) != 0);
            let mut links: Vec<(u32, u32)> = vec![];
            for p in svc.pairs.values().flatten().filter(|p| timed(&p.timed) && by_run.contains_key(&(p.timed.line, p.timed.run)) && by_run.contains_key(&(p.other.line, p.other.run))) {
                if let (Some(a), Some(b)) = (find(p.timed), find(p.other)) {
                    links.push((a, b));
                }
            }
            for (a, b) in links {
                if !trs[a as usize].partners.contains(&b) {
                    trs[a as usize].partners.push(b);
                    trs[b as usize].partners.push(a);
                }
            }
        }
        // a train with no shared stop and none to move with stays put
        for tr in trs.iter_mut().filter(|t| t.stops.is_empty() && t.partners.is_empty()) {
            tr.fixed = true;
        }
        let mut model = Model { hops: vec![vec![]; hop_id.len()], trs };
        for (i, tr) in model.trs.iter().enumerate() {
            for &(h, off) in &tr.stops {
                model.hops[h as usize].push((tr.draw + off, i as u32));
            }
        }
        for h in &mut model.hops {
            h.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        }
        model
    }
}
