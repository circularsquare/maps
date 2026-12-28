//! T-4545 (T-4511 stage 3): moving one train. The edit is `Op::MoveTrain` (a line's whole list of moves, undone by the list it
//! found), a service edit like a nudge: nothing to settle or place, trains running carry on (`note_changes` leaves an era
//! at the edit), and the line's rows holding a moved train are not placed again (`Service::move_holds`).
//!
//! How far a train moves (notes/T-4511.md "How far it moves"), worked out on each trip's own timetable as it runs now
//! (`Trip::var`; `clamp_moves` runs before `timing::retime`, so right after a pattern or move change and on first load
//! `Trip::var` is still 0 there until a later pass):
//! 1. its train makes its next departure on its own waits, standing at the far end no less than `TURN_MIN_S` (and the
//!    train that runs it stood at the first stop that long before on its own waits); a train going into or out of
//!    service has no stand to keep: a line set by train counts stands exactly its turnaround, so about 2 minutes either
//!    way; a Headway line adds its spare time;
//! 2. it keeps clear of its own line's trains before and after it, by the longest time one of its trains holds a place it
//!    uses that way (`User::occ`) and at least a minute;
//! 3. its line runs a timetable: a running rail or tram line, not a circle;
//! 4. it stays on its own local day.
//! `hand_over` pairs trains by the unmoved times (`Trip::ready`), so a move in range never brings a train into service
//! or sends one away.

use super::gap_pass::Hypo;
use super::moves::{self, Move, MoveKind, Train, MAX_MOVE_S, MIN_MOVE_S};
use super::service::move_dep;
use super::params::TURN_MIN_S;
use super::net::LoopKind;
use super::params::WEEKDAYS;
use std::collections::BTreeMap;
use super::world::{Op, TrackWorld};

const DAY: f64 = 86400.0;
/// Fewest seconds between two trains of one line leaving one way.
const MIN_APART_S: f64 = 60.0;

/// What stops a train moving further one way.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Why {
    /// Its train has to leave `node` again at game time `at` (rule 1, later).
    Leaves { node: u32, at: f64 },
    /// The train that runs it only gets to `node` at `at` (rule 1, earlier).
    Arrives { node: u32, at: f64 },
    /// Too close to line `line`'s train leaving at `at` (rule 2; another line when a timed partner's neighbour is the limit).
    Close { line: u32, at: f64 },
    /// T-4553: under the gap from the train of line `line` leaving a stop they share at `at`, which cannot move aside.
    Gap { line: u32, at: f64 },
    /// The furthest any train moves.
    Far,
    /// The move would leave its own local day.
    Midnight,
    /// Its line runs no timetable of its own (rule 3).
    NoTimetable,
    /// The line has no such departure.
    NoTrain,
}

/// A train's range: the seconds it is moved now, and the furthest it may be (total, from where its pattern puts it).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Range {
    /// where its pattern draws it on that day, unmoved
    pub base: f64,
    /// the picked departure's headway, seconds
    pub hw: f64,
    /// the seconds the player has moved it (not the game's gap moves)
    pub now: f64,
    pub lo: f64,
    pub hi: f64,
    pub lo_why: Why,
    pub hi_why: Why,
    /// the ends before a train past a limit (its neighbours moved since) is let stay where it is: where the stored seconds
    /// are clamped to (`clamp_moves`)
    pub raw_lo: f64,
    pub raw_hi: f64,
}

/// Seconds the whole group can still move from here. A step can be refused sooner by Why::Gap.
pub struct Room {
    group: Vec<(u32, u8, f64, Range)>,
    pub lo: f64,
    pub lo_why: Why,
    pub hi: f64,
    pub hi_why: Why,
}

impl Room {
    pub fn partner_lines(&self) -> Vec<u32> {
        let mut out: Vec<u32> = self.group.iter().skip(1).map(|g| g.0).collect();
        out.sort_unstable();
        out.dedup();
        out
    }
}

/// A move refused: the total it could go to that way instead (`limit`), and why it can't go further.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Refused {
    pub limit: f64,
    pub why: Why,
}

fn none(why: Why) -> Refused {
    Refused { limit: 0.0, why }
}

impl TrackWorld {
    /// The longest time one of line `l`'s trains holds a place it uses running run `run` (`User::occ`).
    pub(super) fn line_occ(&self, l: u32, run: u8) -> f64 {
        let cap = &self.svc.cap;
        // (a following loss's users hold no place: the owner's `occ` is where its stretch ends)
        cap.resources_of_lines(std::iter::once(l), false).into_iter().map(|r| r as usize).filter(|&r| !cap.is_follow(r)).flat_map(|r| cap.users_of(r)).filter(|u| u.line == l && u.run == run).map(|u| u.occ).fold(0.0, f64::max)
    }

    /// Where the train of line `line` leaving at `dep` (its pattern's time, `Trip::dep`) running `run` may be moved to, and
    /// what stops it each way (rules 1 to 4). A move runs on every day of its kind, so the room is that kind of day's, as
    /// `clamped` holds it, whatever the days next to it are.
    pub fn move_range(&self, line: u32, run: u8, dep: f64) -> Result<Range, Refused> {
        let row = self.svc.lattice(&self.net, line as usize).map(|lat| lat.row_at(dep));
        match self.range_on(line, run, dep, row) {
            // a train of the next day's timetable leaves up to `lead` before midnight: next to a day of the other kind, only
            // the calendar has it
            Err(Refused { why: Why::NoTrain, .. }) => self.range_on(line, run, dep, None),
            r => r,
        }
    }

    /// `move_range` with every day of kind `row` when given, whatever the line's calendar says.
    fn range_on(&self, line: u32, run: u8, dep: f64, row: Option<usize>) -> Result<Range, Refused> {
        let net = &self.net;
        let l = line as usize;
        let ls = self.svc.lines.get(l).filter(|x| x.ok && x.running && x.holds_track() && x.kind != LoopKind::Circle && (run as usize) < x.live_runs());
        let ls = match ls {
            Some(x) if net.line_ok(line) && !net.is_ferry(line) && net.daily_of(l).is_none() => x,
            _ => return Err(none(Why::NoTimetable)),
        };
        let (dur, hcap) = self.svc.reach(net, l);
        let (earlier, later) = self.svc.move_reach(l, self.svc.eras_of(l), false);
        let trips = self.svc.line_trips_on(net, l, row, dep - dur - hcap - earlier - 120.0, dep + 2.0 * hcap + later + 120.0);
        let Some(me) = trips.iter().find(|t| t.run == run && (t.dep - dep).abs() < 0.5) else { return Err(none(Why::NoTrain)) };
        let base = me.draw - me.moved as f64;
        // the game's own moves (the gap's, auto-space's) are not the player's: a step starts from the player's
        let cur = match self.svc.moves_of(l).iter().any(|m| m.kind.derived()).then(|| self.svc.lattice(net, l)).flatten() {
            Some(lat) => {
                let ng = moves::player(&self.svc.moves_of(l));
                moves::secs(&ng, run as usize, me.dep, me.hw, lat.shift + lat.lead, row.unwrap_or_else(|| lat.row_at(me.dep)))
            }
            None => me.moved as f64,
        };
        let stand = |r: u8| ls.close_stand(r as usize).min(TURN_MIN_S);
        let stops = net.line_stops(line);
        let (first, last) = if run == 0 { (stops.first(), stops.last()) } else { (stops.last(), stops.first()) };
        let (first, last) = (first.copied().unwrap_or(u32::MAX), last.copied().unwrap_or(u32::MAX));
        let (mut lo, mut lo_why) = (-MAX_MOVE_S, Why::Far);
        let (mut hi, mut hi_why) = (MAX_MOVE_S, Why::Far);
        // rule 1: later, the train reaches the far end that much later on its own waits and still takes its next departure
        if let (Some(next), Some(left)) = (me.next, ls.stand_left(me)) {
            let room = left + me.moved as f64 - stand(run);
            if room < hi {
                (hi, hi_why) = (room, Why::Leaves { node: last, at: next });
            }
        }
        // and earlier, the train that runs it only got to the first stop on its last journey (on its own waits) that long before
        if let Some(prev) = trips.iter().find(|t| t.takes(me)) {
            if let Some(left) = ls.stand_left(prev) {
                let room = me.moved as f64 - (left - stand(prev.run));
                if room > lo {
                    (lo, lo_why) = (room, Why::Arrives { node: first, at: me.draw - left });
                }
            }
        }
        // rule 2: clear of its own line's trains before and after it, as they run
        let gap = self.line_occ(line, run).max(MIN_APART_S);
        let same = |t: &&super::service::Trip| t.run == run;
        let mut prev_same = trips.iter().filter(same).filter(|t| t.dep < me.dep).max_by(|a, b| a.dep.total_cmp(&b.dep)).copied();
        let mut next_same = trips.iter().filter(same).filter(|t| t.dep > me.dep).min_by(|a, b| a.dep.total_cmp(&b.dep)).copied();
        if prev_same.is_none() || next_same.is_none() {
            let span = MAX_MOVE_S + dur + hcap + earlier.max(later) + 120.0;
            let wide = self.svc.line_trips_on(net, l, row, dep - span, dep + span);
            if prev_same.is_none() {
                prev_same = wide.iter().filter(same).filter(|t| t.dep < me.dep).max_by(|a, b| a.dep.total_cmp(&b.dep)).copied();
            }
            if next_same.is_none() {
                next_same = wide.iter().filter(same).filter(|t| t.dep > me.dep).min_by(|a, b| a.dep.total_cmp(&b.dep)).copied();
            }
        }
        if let Some(p) = prev_same {
            let room = p.draw + gap - base;
            if room > lo {
                (lo, lo_why) = (room, Why::Close { line, at: p.draw });
            }
        }
        if let Some(n) = next_same {
            let room = n.draw - gap - base;
            if room < hi {
                (hi, hi_why) = (room, Why::Close { line, at: n.draw });
            }
        }
        // rule 4: stay on the local day of its pattern departure (not reaching the next midnight)
        let (d_lo, d_hi) = moves::day_room(me.dep, ls.shift);
        let shift_base = me.dep - base;
        let lo_day = d_lo + shift_base;
        if lo_day > lo {
            (lo, lo_why) = (lo_day, Why::Midnight);
        }
        let hi_day = d_hi + shift_base;
        if hi_day < hi {
            (hi, hi_why) = (hi_day, Why::Midnight);
        }
        let (raw_lo, raw_hi) = (lo, hi);
        // a train already past a limit (its neighbours moved since) stays where it is and moves back only
        if lo > cur {
            (lo, lo_why) = (cur, lo_why);
        }
        if hi < cur {
            (hi, hi_why) = (cur, hi_why);
        }
        Ok(Range { base, hw: me.hw, now: cur, lo, hi, lo_why, hi_why, raw_lo, raw_hi })
    }

    /// The trains that move with the one of line `line` leaving at `dep` (T-4548): those `retime` timed directly with it, as
    /// (line, run, departure in their pattern) on the day of `dep`, with their ranges. The train itself comes first.
    fn group(&self, line: u32, run: u8, dep: f64, own: Range) -> Vec<(u32, u8, f64, Range)> {
        let mut out = vec![(line, run, dep, own)];
        let net = &self.net;
        let Some(lat) = self.svc.lattice(net, line as usize) else { return out };
        // timed pairs are worked out on a weekday only
        if lat.row_at(dep) != WEEKDAYS {
            return out;
        }
        let Some(me) = self.svc.train_at(net, line as usize, run, moves::key_of(dep, lat.shift + lat.lead)) else { return out };
        for p in self.svc.partners(me) {
            if net.daily_of(p.line as usize).is_some() {
                continue;
            }
            let (Some(k), Some(pl)) = (self.svc.place_key(net, p), self.svc.lattice(net, p.line as usize)) else { continue };
            let ofs = pl.shift + pl.lead;
            // the partner's departure nearest this one's, on the same day
            let g = dep + (k - ofs - dep + 0.5 * DAY).rem_euclid(DAY) - 0.5 * DAY;
            let (pe, pl_later) = self.svc.move_reach(p.line as usize, self.svc.eras_of(p.line as usize), false);
            let trips = self.svc.line_trips(net, p.line as usize, g - 7200.0 - pe, g + 7200.0 + pl_later);
            let Some(t) = trips.iter().filter(|t| t.run == p.run && moves::apart(moves::key_of(t.dep, ofs), k) < 0.5 * t.hw).min_by(|a, b| moves::apart(moves::key_of(a.dep, ofs), k).total_cmp(&moves::apart(moves::key_of(b.dep, ofs), k))) else { continue };
            if let Ok(r) = self.move_range(p.line, p.run, t.dep) {
                out.push((p.line, p.run, t.dep, r));
            }
        }
        out
    }

    pub fn move_room(&self, line: u32, run: u8, dep: f64) -> Result<Room, Refused> {
        let r = self.move_range(line, run, dep)?;
        let group = self.group(line, run, dep, r);
        // the furthest every train of the group goes each way, as seconds more than it is moved now
        let (mut lo, mut lo_why, mut hi, mut hi_why) = (f64::NEG_INFINITY, Why::Far, f64::INFINITY, Why::Far);
        for g in &group {
            if g.3.lo - g.3.now > lo {
                (lo, lo_why) = (g.3.lo - g.3.now, g.3.lo_why);
            }
            if g.3.hi - g.3.now < hi {
                (hi, hi_why) = (g.3.hi - g.3.now, g.3.hi_why);
            }
        }
        Ok(Room { group, lo, lo_why, hi, hi_why })
    }

    /// The edit that moves that train `by` seconds later (earlier when negative) than it runs now, as far as its range
    /// allows. None for no step; refused, with the reason, where it can go no further that way (the step's end is the range's).
    /// T-4548: the trains timed with it move by the same seconds (stored as moves of their lines marked `With`), the step
    /// ending at the tightest of their ranges, and a train back at 0 takes its partners back to where they were.
    pub fn move_op(&self, line: u32, run: u8, dep: f64, by: f64) -> Result<Option<Op>, Refused> {
        // T-5116: an exact daily line's trains move freely anywhere in the 24-hour day, directly updating its departure list
        if let Some(daily) = self.net.daily_of(line as usize) {
            if by.abs() < MIN_MOVE_S {
                return Ok(None);
            }
            let Some(ls) = self.svc.lines.get(line as usize).filter(|x| x.ok && x.running && x.holds_track() && (run as usize) < x.live_runs()) else {
                return Err(none(Why::NoTimetable));
            };
            let Some(lat) = self.svc.lattice(&self.net, line as usize) else {
                return Err(none(Why::NoTimetable));
            };
            let row = if daily.has_weekend() { lat.row_at(dep) } else { WEEKDAYS };
            let local_sec = ((dep + ls.shift).rem_euclid(DAY)).round() as u32 % 86400;
            let list = &daily.deps_on(row)[run as usize];
            let Some((idx, &old_sec)) = list.iter().enumerate().min_by_key(|(_, &s)| {
                let d = (s as i64 - local_sec as i64).abs();
                d.min(86400 - d)
            }) else {
                return Err(none(Why::NoTrain));
            };
            let diff = (old_sec as i64 - local_sec as i64).abs();
            if diff.min(86400 - diff) > 2 {
                return Err(none(Why::NoTrain));
            }
            let new_sec = (old_sec as i64 + by.round() as i64).rem_euclid(86400) as u32;
            if new_sec == old_sec {
                return Ok(None);
            }
            if list.iter().enumerate().any(|(i, &s)| i != idx && s == new_sec) {
                return Err(Refused { limit: 0.0, why: Why::Close { line, at: dep + by } });
            }
            let mut next = (**daily).clone();
            let target = &mut next.deps_on_mut(row)[run as usize];
            target[idx] = new_sec;
            next.normalize(ls.one_way);
            return Ok(Some(Op::DailySchedule { id: line, daily: Some(std::rc::Rc::new(next)) }));
        }
        let Room { group, lo, lo_why, hi, hi_why } = self.move_room(line, run, dep)?;
        if by.abs() < MIN_MOVE_S {
            return Ok(None);
        }
        let r = group[0].3;
        let delta = by.clamp(lo, hi);
        if delta.abs() < MIN_MOVE_S {
            return Err(if by > 0.0 { Refused { limit: r.now + hi, why: hi_why } } else { Refused { limit: r.now + lo, why: lo_why } });
        }
        let to = r.now + delta;
        let delta = if to.abs() < MIN_MOVE_S { -r.now } else { delta };
        let to = if to.abs() < MIN_MOVE_S { 0.0 } else { to };
        // T-4553: under the gap from another line's train that cannot move aside (the pass runs with the step made)
        if let Some(lat) = self.svc.lattice(&self.net, line as usize) {
            let hypo: Vec<Hypo> = group
                .iter()
                .enumerate()
                .map(|(i, &(l, run, dep, rg))| {
                    let total = if i == 0 { to } else { rg.now + delta };
                    Hypo { line: l, run, dep, key: 0.0, base: rg.base, total: if total.abs() < MIN_MOVE_S { 0.0 } else { total } }
                })
                .collect();
            if let Some(c) = self.gap_clash(lat.row_at(dep), &hypo) {
                return Err(Refused { limit: r.now, why: Why::Gap { line: c.line, at: c.at } });
            }
        }
        let mut lists: std::collections::BTreeMap<u32, Vec<Move>> = Default::default();
        for (i, &(l, run, dep, rg)) in group.iter().enumerate() {
            let total = if i == 0 { to } else { rg.now + delta };
            let total = if total.abs() < MIN_MOVE_S { 0.0 } else { total };
            // the headway of that departure: the moves of its run within half of it are its own
            let hw = rg.hw;
            let Some(lat) = self.svc.lattice(&self.net, l as usize) else {
                if i == 0 {
                    return Err(none(Why::NoTimetable));
                }
                continue;
            };
            let key = moves::key_of(dep, lat.shift + lat.lead);
            let row = lat.row_at(dep);
            let list = lists.entry(l).or_insert_with(|| self.net.stored_moves(l as usize).to_vec());
            let near = |m: &Move| m.run == run && m.row as usize == row && moves::apart(m.at, key) < 0.5 * hw.max(1.0);
            let kind = if i > 0 && !list.iter().any(|m| near(m) && m.kind == MoveKind::Own) { MoveKind::With } else { MoveKind::Own };
            list.retain(|m| !near(m));
            if total != 0.0 {
                list.push(Move::new(run, key, total as f32, kind, row as u8));
            }
        }
        let mut ops: Vec<Op> = lists.into_iter().map(|(line, moves)| Op::MoveTrain { line, moves }).collect();
        Ok(Some(if ops.len() == 1 { ops.pop().unwrap() } else { Op::Batch(ops) }))
    }
}

impl TrackWorld {
    /// T-4612: how many of line `l`'s trains the player moved (their own and those moved with a train timed to them), those
    /// waiting for their departure included.
    pub fn moved_count(&self, l: u32) -> usize {
        self.net.stored_moves(l as usize).iter().filter(|m| matches!(m.kind, MoveKind::Own | MoveKind::With)).count()
    }

    /// T-4612: the one edit that takes every train the player moved on line `line` back to its pattern, moves waiting for a train
    /// included, and with them the player's moves of the trains timed with its own moved ones, on their lines. It only takes
    /// moves away, so it asks no date and no room. None for a line with none.
    pub fn reset_moves_op(&self, line: u32) -> Option<Op> {
        let player = |m: &Move| matches!(m.kind, MoveKind::Own | MoveKind::With);
        let stored = self.net.stored_moves(line as usize);
        if !stored.iter().any(player) {
            return None;
        }
        let exact = |l: u32| self.net.daily_of(l as usize).is_some();
        // timed pairs are worked out on a weekday only
        let train = |l: u32, m: &Move| if m.row as usize == WEEKDAYS { self.svc.train_at(&self.net, l as usize, m.run, m.at) } else { None };
        let mut timed: BTreeMap<u32, Vec<Train>> = BTreeMap::new();
        for me in stored.iter().filter(|m| m.kind == MoveKind::Own && !exact(line)).filter_map(|m| train(line, m)) {
            for p in self.svc.partners(me).into_iter().filter(|p| p.line != line && !exact(p.line)) {
                timed.entry(p.line).or_default().push(p);
            }
        }
        let mut kept: BTreeMap<u32, Vec<Move>> = BTreeMap::new();
        kept.insert(line, stored.iter().copied().filter(|m| !player(m)).collect());
        for (l, trains) in timed {
            let all = self.net.stored_moves(l as usize);
            let left: Vec<Move> = all.iter().copied().filter(|m| !(player(m) && train(l, m).is_some_and(|t| trains.contains(&t)))).collect();
            if left.len() < all.len() {
                kept.insert(l, left);
            }
        }
        let mut ops: Vec<Op> = kept.into_iter().map(|(line, moves)| Op::MoveTrain { line, moves }).collect();
        Some(if ops.len() == 1 { ops.pop().unwrap() } else { Op::Batch(ops) })
    }

    /// T-4550: put line `l`'s moved trains as the player made them (`Network::line_moves`, replacing them); they run as made
    /// until the next `clamp_moves`.
    pub fn set_moves(&mut self, l: usize, v: Vec<Move>) {
        let v = self.net.set_stored_moves(l, v);
        self.svc.set_eff(l, v.to_vec());
    }

    /// T-4547: each line's stored moves clamped to the room its trains have now (`Range::raw_lo`, `raw_hi`; a train is always
    /// let stay unmoved), as they run (`Service::moves`). A move with no departure to take it, or on a line that runs no
    /// timetable, runs as stored. The room is read on a day of the move's own kind, whatever date that is. Run before `retime`, which reads what runs; a train's room depends on its neighbours'
    /// moves, so it goes round until they stop changing (three times at most, the next edit that reaches a line goes on from there).
    pub(super) fn clamp_moves(&mut self) {
        if self.net.line_moves.iter().all(|s| s.is_empty()) {
            return;
        }
        for l in 0..self.net.line_moves.len() {
            if self.net.daily_of(l).is_some() {
                if !self.svc.moves_of(l).is_empty() {
                    self.svc.set_eff(l, vec![]);
                }
                continue;
            }
            let st = self.net.stored_moves(l);
            if st.is_empty() {
                continue;
            }
            for _ in 0..3 {
                let eff: Vec<Move> = st.iter().map(|m| Move { secs: self.clamped(l as u32, m), ..*m }).collect();
                if *moves::sorted(eff.clone()) == *moves::player(&self.svc.moves_of(l)) {
                    break;
                }
                self.svc.set_eff(l, eff);
            }
        }
    }

    fn clamped(&self, line: u32, m: &Move) -> f32 {
        let l = line as usize;
        let Some(lat) = self.svc.lattice(&self.net, l) else { return m.secs };
        let Some((d, ..)) = move_dep(&lat, m, self.svc.ref_day_row(l, m.row as usize), &mut vec![]) else { return m.secs };
        match self.range_on(line, m.run, d, Some(m.row as usize)) {
            Ok(r) => (m.secs as f64).max(r.raw_lo.min(0.0)).min(r.raw_hi.max(0.0)) as f32,
            Err(_) => m.secs,
        }
    }
}

#[cfg(test)]
mod tests;
