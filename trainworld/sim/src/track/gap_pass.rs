//! T-4552 (T-4511 stage 10): the 90 s minimum gap. After the spacing has placed the phases, trains of different lines that leave
//! one platform for one platform at the next stop (`span::gaps::shared_hops`, a shared stretch's stops) are moved apart until
//! they leave at least `MIN_GAP_S` apart wherever their ranges allow: the train of the line that runs less often moves, by the
//! smallest shift that clears every shared stop it leaves (notes/T-4511.md "The 90 s minimum gap"). The shifts are moves of kind
//! `Gap` in `Service::moves`, worked out again on every `retime` from the player's moves alone and never stored or saved, so a
//! load, an undo and every window agree. A train the player moved stays where it is (T-4553 refuses their steps), and no
//! train enters or leaves service: a shift keeps its train's stand at each end (rule 1 of `move_range`) and the line's own
//! trains `line_occ` apart (rule 2), counting the other trains' gap shifts.
//!
//! Worked out on each kind of day's reference day, from the slot's own timetable (variant 0), a day at a time: trains near
//! midnight are not spaced against the next day's.

use std::collections::{HashMap, HashSet};

use super::moves::{self, Move, MoveKind, MAX_MOVE_S};
use super::net::{LoopKind, ALIGHT_ONLY};
use super::params::DAY_ROWS;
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
}

struct Model {
    trs: Vec<Tr>,
    /// per hop, its departures (time with the shift, train) sorted by time
    hops: Vec<Vec<(f64, u32)>>,
}

impl Model {
    /// The seconds train `t` may be shifted to either way, counting its neighbours as they are now.
    fn range(&self, t: u32) -> (f64, f64) {
        let tr = &self.trs[t as usize];
        let (mut lo, mut hi) = (-MAX_MOVE_S, MAX_MOVE_S);
        if let Some(n) = tr.next {
            hi = hi.min(self.trs[n as usize].s + tr.room);
        }
        if let Some(p) = tr.prev {
            let p = &self.trs[p as usize];
            lo = lo.max(p.s - p.room);
        }
        if let Some(b) = tr.before {
            let b = &self.trs[b as usize];
            lo = lo.max(b.s + b.draw + tr.own_gap - tr.draw);
        }
        if let Some(a) = tr.after {
            let a = &self.trs[a as usize];
            hi = hi.min(a.s + a.draw - tr.own_gap - tr.draw);
        }
        // a train already past a limit stays where it is
        (lo.min(tr.s), hi.max(tr.s))
    }

    /// How many other lines' departures leave a stop of `t` within the gap of it when it is shifted by `s`.
    fn clashes(&self, t: u32, s: f64) -> usize {
        let tr = &self.trs[t as usize];
        let mut n = 0;
        for &(h, off) in &tr.stops {
            let (list, at) = (&self.hops[h as usize], tr.draw + off + s);
            let from = list.partition_point(|x| x.0 <= at - MIN_GAP_S + EPS);
            n += list[from..].iter().take_while(|x| x.0 < at + MIN_GAP_S - EPS).filter(|x| self.trs[x.1 as usize].line != tr.line).count();
        }
        n
    }

    /// The smallest shift of `t` that clears every shared stop it leaves, within its range.
    fn clear_shift(&self, t: u32) -> Option<f64> {
        let tr = &self.trs[t as usize];
        if tr.fixed {
            return None;
        }
        let (lo, hi) = self.range(t);
        let mut cands = vec![0.0];
        for &(h, off) in &tr.stops {
            let (list, at) = (&self.hops[h as usize], tr.draw + off);
            let from = list.partition_point(|x| x.0 < at + lo - MIN_GAP_S - 1.0);
            for x in list[from..].iter().take_while(|x| x.0 <= at + hi + MIN_GAP_S + 1.0) {
                if self.trs[x.1 as usize].line != tr.line {
                    cands.extend([x.0 - at + MIN_GAP_S, x.0 - at - MIN_GAP_S]);
                }
            }
        }
        cands.retain(|s| (lo..=hi).contains(s));
        cands.sort_by(|a, b| a.abs().total_cmp(&b.abs()).then(a.total_cmp(b)));
        cands.dedup();
        cands.into_iter().find(|&s| self.clashes(t, s) == 0)
    }

    fn shift(&mut self, t: u32, s: f64) {
        self.trs[t as usize].s = s;
        for i in 0..self.trs[t as usize].stops.len() {
            let (h, off) = self.trs[t as usize].stops[i];
            let at = self.trs[t as usize].draw + off + s;
            let list = &mut self.hops[h as usize];
            if let Some(e) = list.iter_mut().find(|e| e.1 == t) {
                e.0 = at;
            }
            list.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        }
    }

    /// Move trains until no pair of different lines leaves a stop within the gap, or none can move; the pairs left.
    fn solve(&mut self) -> usize {
        let mut stuck: HashSet<(u32, u32)> = HashSet::new();
        for h in 0..self.hops.len() {
            'again: loop {
                let list = self.hops[h].clone();
                for (i, &(ti, x)) in list.iter().enumerate() {
                    for &(tj, y) in &list[i + 1..] {
                        if tj - ti >= MIN_GAP_S - EPS {
                            break;
                        }
                        let (a, b) = (&self.trs[x as usize], &self.trs[y as usize]);
                        if a.line == b.line || stuck.contains(&(x.min(y), x.max(y))) {
                            continue;
                        }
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
                        continue 'again;
                    }
                }
                break;
            }
        }
        stuck.len()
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
            // the pass reads the lines as the player runs them
            let before: Vec<_> = (0..n).map(|l| self.svc.moves_of(l)).collect();
            for l in 0..n {
                self.strip_gap(l);
            }
            for row in 0..DAY_ROWS {
                left += self.gap_row(row, &hops, &mut fresh);
            }
            for l in 0..n {
                if l < self.svc.moves.len() {
                    self.svc.moves[l] = before[l].clone();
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

    /// Line `l`'s moves without the gap's, set without noting a change.
    fn strip_gap(&mut self, l: usize) {
        if self.svc.moves.get(l).is_some_and(|m| m.iter().any(|m| m.kind == MoveKind::Gap)) {
            let v: Vec<Move> = self.svc.moves[l].iter().copied().filter(|m| m.kind != MoveKind::Gap).collect();
            self.svc.moves[l] = moves::sorted(v);
        }
    }

    fn gap_row(&self, row: usize, hops: &HashMap<(u32, u32), u32>, fresh: &mut [Vec<Move>]) -> usize {
        let (net, svc) = (&self.net, &self.svc);
        let mut hop_id: HashMap<(u32, u32), u32> = HashMap::new();
        let mut trs: Vec<Tr> = vec![];
        for l in 0..svc.lines.len() {
            let Some(ls) = svc.lines.get(l).filter(|ls| ls.running && !ls.is_bus() && !ls.ferry) else { continue };
            let n = ls.stops.len();
            let shared = |r: usize, k: usize| Some((ls.stop_node(r, k)?, ls.stop_node(r, k + 1)?)).filter(|h| hops.get(h) == Some(&SHARED));
            if !(0..2).any(|r| (0..n.saturating_sub(1)).any(|k| shared(r, k).is_some())) {
                continue;
            }
            let Some(lat) = svc.lattice(net, l) else { continue };
            let day = (svc.ref_day_row(l, row) as f64) * DAY - lat.shift;
            let trips: Vec<_> = svc.line_trips(net, l, day, day + DAY).into_iter().filter(|t| (t.run as usize) < 2 && lat.row_at(t.dep) == row).collect();
            let stand = ls.close_stand(net, l as u32).min(TURN_MIN_S);
            let ids: Vec<u32> = (0..trips.len() as u32).map(|i| trs.len() as u32 + i).collect();
            for t in &trips {
                let r = t.run as usize;
                let prof = ls.prof_of(r, t.level as usize, 0);
                let stops: Vec<(u32, f64)> = (0..n.saturating_sub(1))
                    .filter(|&k| !ls.runs[r].passes(k) && ls.only.get(if r == 0 { k } else { n - 1 - k }).copied().unwrap_or(0) != ALIGHT_ONLY)
                    .filter_map(|k| {
                        let h = shared(r, k)?;
                        let next = hop_id.len() as u32;
                        Some((*hop_id.entry(h).or_insert(next), *prof.dep.get(k)?))
                    })
                    .collect();
                trs.push(Tr {
                    line: l as u32,
                    run: t.run,
                    row: row as u8,
                    draw: t.draw,
                    hw: t.hw,
                    fixed: t.moved != 0.0 || ls.kind == LoopKind::Circle || stops.is_empty(),
                    s: 0.0,
                    key: moves::key_of(t.dep, lat.shift + lat.lead),
                    stops,
                    before: None,
                    after: None,
                    next: None,
                    prev: None,
                    room: 0.0,
                    own_gap: self.line_occ(l as u32, t.run).max(MIN_OWN_S),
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
                    if let Some(&(d, u)) = by_draw.get(at).filter(|x| (x.0 - nx).abs() < 0.5) {
                        let _ = d;
                        let dur = ls.prof_of(t.run as usize, t.level as usize, 0).duration;
                        trs[ids[i] as usize].next = Some(ids[u]);
                        trs[ids[u] as usize].prev = Some(ids[i]);
                        trs[ids[i] as usize].room = (nx - t.draw - dur - stand).max(0.0);
                    }
                }
            }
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
        let left = model.solve();
        for tr in model.trs.iter().filter(|t| !t.fixed && t.s.abs() >= MIN_SHIFT_S) {
            fresh[tr.line as usize].push(Move { run: tr.run, at: tr.key, secs: tr.s as f32, kind: MoveKind::Gap, row: tr.row });
        }
        left
    }
}
