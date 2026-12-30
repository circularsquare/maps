//! In-flight train continuity across edits, eras, shifts, pruning, and binary era serialization.

use super::lattice::{Cal, Hours, Lattice};
use super::{Run, Service, LATE_MAX_S};
use crate::track::moves::Moves;
use crate::track::net::{Network, PathEntry};
use crate::track::params::*;
use crate::track::profile::{self, Profile};

/// A train running when an edit is applied: where it is on its profile (T-206).
#[derive(Clone, Copy, Debug)]
pub struct InFlight {
    line: u32,
    run: u8,
    level: u8,
    var: u8,
    dep: f64,
    s: f64,
    /// Standing at a stop: seconds before it would have left; with `s` infinite, standing at its
    /// last stop: seconds it has stood there.
    stopped_left: Option<f64>,
    /// The place on the ground when `s` is finite: the piece entry it is on, which time that entry
    /// comes up in the run, and the metres into it. A changed run can start somewhere else, so
    /// the offset alone would move the train. In piece terms (T-4032): an edit can give the piece
    /// other tracks (single made double), and the train keeps its place.
    at: Option<Place>,
    /// T-4133: what `note_changes` reads of its profile and run (`train_key`): the same after the edit,
    /// the train stands where it was.
    key: u64,
}

/// Where a run goes over each piece entry: the index of its first entry there, and the piece entry; None on track an
/// edit since took away (`Network::d_live`). The parts of a cut track it runs straight on over (past an anchor, not a
/// piece's end) are one. Read from the run's own tracks and nodes, as an answered edit's owed services read a run built
/// before the edit over the track after it (`pay_owed`).
fn piece_starts(net: &Network, r: &Run) -> Vec<(usize, Option<PathEntry>)> {
    let on = |i: usize| {
        let (x, y) = (r.segs[i - 1], r.segs[i]);
        if !net.d_live(x.edge()) || !net.d_live(y.edge()) || net.d_pentry(x) != net.d_pentry(y) {
            return false;
        }
        let e = net.d_piece(y.edge()) as usize;
        r.nodes[i] != net.edge_a[e] && r.nodes[i] != net.edge_b[e]
    };
    (0..r.segs.len()).filter(|&i| i == 0 || !on(i)).map(|i| (i, net.d_live(r.segs[i].edge()).then(|| net.d_pentry(r.segs[i])))).collect()
}

/// Where a train is on its run's path (`ground_at`), as `InFlight::at` keeps it: the piece entry, which time the run
/// comes onto it, the nodes either side of the train there (piece ends and anchors' cuts, which stay where they are when
/// an edit cuts the piece again or the run starts elsewhere on it) with the metres back to the one before and on to the
/// one after, and the metres from where the run came onto the entry.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Place {
    entry: PathEntry,
    nth: usize,
    from: (u32, f64),
    to: (u32, f64),
    into: f64,
}

/// T-4133: the bits of what moving a train again reads: its profile's phases and length, and its
/// run's path and offsets.
fn train_key(r: &Run, p: &Profile) -> u64 {
    let bits = p.phases.iter().flat_map(|x| [x.t, x.s, x.v, x.a]).chain([p.duration, r.len]).chain(r.seg_off.iter().copied()).map(f64::to_bits);
    bits.chain(r.segs.iter().map(|&x| x.raw() as u64)).fold(0xcbf2_9ce4_8422_2325, |h, x| (h ^ x).wrapping_mul(0x100_0000_01b3))
}

/// Where offset `s` is on a run's path, as `InFlight::at` keeps it.
pub(crate) fn ground_at(net: &Network, r: &Run, s: f64) -> Option<Place> {
    if r.segs.is_empty() {
        return None;
    }
    let starts = piece_starts(net, r);
    let k = starts.partition_point(|&(i, _)| r.seg_off[i] <= s).saturating_sub(1);
    let (i, p) = starts[k];
    let entry = p?;
    let nth = starts[..k].iter().filter(|x| x.1 == Some(entry)).count();
    let end = starts.get(k + 1).map_or(r.segs.len(), |x| x.0);
    let j = i + r.seg_off[i..end].partition_point(|&o| o <= s).saturating_sub(1);
    Some(Place { entry, nth, from: (r.nodes[j], s - r.seg_off[j]), to: (r.nodes[j + 1], r.node_s[j + 1] - s), into: s - r.seg_off[i] })
}

/// The offset on a run of a place `ground_at` found on its old path, within the run's stretch of that entry: from the
/// node before it, else the one after, else where the run comes onto the entry. None when the new path no longer has
/// that entry.
pub(crate) fn offset_at(net: &Network, r: &Run, at: Place) -> Option<f64> {
    let starts = piece_starts(net, r);
    let k = (0..starts.len()).filter(|&k| starts[k].1 == Some(at.entry)).nth(at.nth)?;
    let (i, next) = (starts[k].0, starts.get(k + 1).map_or(r.segs.len(), |x| x.0));
    let s = match (i..next).find(|&q| r.nodes[q] == at.from.0) {
        Some(q) => r.seg_off[q] + at.from.1,
        None => match (i + 1..=next).find(|&q| r.nodes[q] == at.to.0) {
            Some(q) => r.node_s[q] - at.to.1,
            None => r.seg_off[i] + at.into,
        },
    };
    Some(s.min(r.node_s[next]).max(r.seg_off[i]))
}

/// The service as an edit found it (`Service::before_edit`, then `note_changes`): one row per line
/// read, its in-flight trains grouped by line, and (for whole-save reads) the `changed` cursor.
#[derive(Clone, Debug, Default)]
pub struct Before {
    lines: Vec<(usize, Option<Lattice>, Moves, [f64; 2 * SLOTS])>,
    flight: Vec<InFlight>,
    /// T-4133: `Some(noted)` on whole-save reads (`lines: None`), so `note_changes` skips shifts
    /// for lines neither noted nor reshaped (`Service::touched_since`).
    noted: Option<usize>,
}

/// The earliest time a profile's train has reached `s` (it never goes back), within `[0, dur]`.
fn time_reaching(ph: &[profile::Phase], dur: f64, s: f64) -> f64 {
    let (mut lo, mut hi) = (0.0, dur);
    if profile::state_at(ph, hi).0 < s {
        return hi;
    }
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        if profile::state_at(ph, mid).0 >= s { hi = mid } else { lo = mid }
    }
    hi
}

/// The pattern a line ran before a change at `until` (T-206): departures before `until` keep it,
/// so trains already running keep their places; later departures follow the next pattern.
#[derive(Clone, Debug, PartialEq)]
pub struct Era {
    pub until: f64,
    pub lat: Lattice,
    /// T-4544: the moves its trains ran (a loaded era's run none).
    pub moves: Moves,
    /// The trains drawn at `until` (run, departure): only these may stand at a terminal across
    /// the change for a departure of the new pattern, so a train that had left service never
    /// comes back.
    pub drawn: Vec<(u8, f64)>,
    /// T-3346 stage 2: the timetable variant each drawn train was running (run, departure, var):
    /// it keeps it where the line still has one by that number, so a change moves no train's end.
    /// Not saved (a loaded era's trains run their slot's).
    pub vars: Vec<(u8, f64, u8)>,
}

/// T-3346 stage 2: the variant an era's departure runs: the one its train was running when the era
/// ended, where the run still has one by that number.
pub(super) fn era_var(e: &Era, run: &Run, r: usize, d: f64, lev: u8) -> u8 {
    e.vars.iter().find(|x| x.0 as usize == r && x.1 == d).map_or(0, |x| if (x.2 as usize) <= run.vars[lev as usize].len() { x.2 } else { 0 })
}

/// An era's pattern is looked back over this long for its last departure.
pub(super) const ERA_LOOKBACK_S: f64 = 4.0 * 3600.0;
/// An era may end this far after the clock: an edit takes effect a moment ahead (T-1071).
const ERA_AHEAD_S: f64 = 3600.0;

impl Service {
    fn read_line_before(
        &self,
        net: &Network,
        now: f64,
        l: usize,
        buf: &mut Vec<super::Trip>,
        trips: &mut Vec<super::Trip>,
        keys: &mut Vec<([u8; 3], u64)>,
        out_lines: &mut Vec<(usize, Option<Lattice>, Moves, [f64; 2 * SLOTS])>,
        flight: &mut Vec<InFlight>,
    ) {
        if l >= self.lines.len() || l >= net.line_tph.len() {
            out_lines.push((l, None, Moves::default(), [0.0; 2 * SLOTS]));
            return;
        }
        out_lines.push((l, self.lattice(net, l), self.moves_of(l), self.trip_lens(net, l)));
        if !now.is_finite() {
            return;
        }
        trips.clear();
        self.line_window(net, l, now, now + 1e-3, buf, trips);
        if trips.is_empty() {
            return;
        }
        trips.sort_by(|a, b| a.draw.total_cmp(&b.draw).then(a.run.cmp(&b.run)));
        keys.clear();
        let ls = &self.lines[l];
        for t in trips.iter() {
            let p = ls.prof_of(t.run as usize, t.level as usize, t.var);
            let at_key = [t.run, t.level, t.var];
            let key = match keys.iter().find(|x| x.0 == at_key) {
                Some(&(_, k)) => k,
                None => {
                    let k = train_key(&ls.runs[t.run as usize], p);
                    keys.push((at_key, k));
                    k
                }
            };
            let tau = now - t.draw;
            if tau < 0.0 {
                continue;
            }
            if tau >= p.duration {
                // standing at the terminal: as long again after the new profile's arrival
                flight.push(InFlight { line: t.line, run: t.run, level: t.level, var: t.var, dep: t.dep, s: f64::INFINITY, stopped_left: Some(tau - p.duration), at: None, key });
                continue;
            }
            let (s, v) = profile::state_at(&p.phases, tau);
            let stopped_left = (v < 0.01).then(|| time_reaching(&p.phases, p.duration, s + 0.05) - tau);
            let at = ground_at(net, &ls.runs[t.run as usize], s);
            flight.push(InFlight { line: t.line, run: t.run, level: t.level, var: t.var, dep: t.dep, s, stopped_left, at, key });
        }
    }

    /// Each line's pattern, trip lengths, moves, and trains running at `now`, read line by line
    /// (`note_changes` after). `lines: None` reads every line; `Some(ids)` reads only `ids` (T-7316).
    pub fn before_edit(&self, net: &Network, now: f64, lines: Option<&[usize]>) -> Before {
        let mut buf = vec![];
        let mut trips = vec![];
        let mut keys = vec![];
        let mut flight = vec![];
        match lines {
            Some(ids) => {
                #[cfg(test)]
                crate::track::scans::count("eras.before_lines", ids.len());
                let mut out_lines = Vec::with_capacity(ids.len());
                for &l in ids {
                    self.read_line_before(net, now, l, &mut buf, &mut trips, &mut keys, &mut out_lines, &mut flight);
                }
                Before { lines: out_lines, flight, noted: None }
            }
            None => {
                let mut out_lines = Vec::with_capacity(self.lines.len());
                for l in 0..self.lines.len() {
                    self.read_line_before(net, now, l, &mut buf, &mut trips, &mut keys, &mut out_lines, &mut flight);
                }
                Before { lines: out_lines, flight, noted: Some(self.changed.len()) }
            }
        }
    }

    /// T-4133: per line, whether the edit since `noted` noted it (`note_changed`: rebuilt,
    /// rescheduled, its profiles recomputed or its variants moved by `timing::retime`, or the net
    /// changed under it): what the clock worker reads again. A line it did not note runs the
    /// profiles and variants it ran, so its trains stand where they were.
    fn touched_since(&self, noted: usize) -> Vec<bool> {
        let n = self.lines.len();
        if self.changed_all || self.changed.len() < noted {
            return vec![true; n];
        }
        let mut on = vec![false; n];
        for &l in &self.changed[noted..] {
            if let Some(x) = on.get_mut(l as usize) {
                *x = true;
            }
        }
        on
    }

    /// A line's trip lengths (run, turnaround and stored overtake wait) per run and slot.
    fn trip_lens(&self, net: &Network, l: usize) -> [f64; 2 * SLOTS] {
        let ls = &self.lines[l];
        std::array::from_fn(|k| if ls.ok && l < net.line_count() && net.slot_worked(k % SLOTS) { ls.trip_len_var(net, l as u32, k / SLOTS, k % SLOTS, 0) } else { 0.0 })
    }

    /// Push an era for line `l` when its pattern, trip lengths, or moves changed; returns whether it changed.
    /// T-8373: none for one that had trains and stopped only to wait for its own unbuilt crossovers (`waited`): with no
    /// era its pattern runs the whole day, as in an opened save, so its trains are out at once, partway along it too.
    /// One opened a moment before gets that opening's era back, so only the trains that left since are out.
    #[allow(clippy::too_many_arguments)]
    fn note_line_era(
        &mut self,
        net: &Network,
        now: f64,
        l: usize,
        was_lat: Option<&Lattice>,
        was_moves: Option<&Moves>,
        was_lens: Option<&[f64; 2 * SLOTS]>,
        flight: &[InFlight],
    ) -> bool {
        let Some(after) = self.lattice(net, l) else {
            let eras = std::mem::take(&mut self.eras[l]);
            self.shifts[l].clear();
            if let Some(was) = was_lat {
                let opened = eras.iter().rfind(|e| e.drawn.is_empty() || !e.lat.has_trains()).map_or(f64::NEG_INFINITY, |e| e.until);
                self.waited[l] = was.has_trains().then_some(opened);
            }
            let from = net.edit_from(l as u32);
            if !from.running || from.own.is_empty() {
                self.waited[l] = None;
            }
            return false;
        };
        if let Some(until) = self.waited[l].take().filter(|_| was_lat.is_none()) {
            self.eras[l] = if until.is_finite() { vec![Era { until, lat: Lattice::NONE, moves: Moves::default(), drawn: vec![], vars: vec![] }] } else { vec![] };
            self.shifts[l].clear();
            return true;
        }
        let was = was_lat.cloned().unwrap_or(Lattice::NONE);
        let lens = self.trip_lens(net, l);
        let reshaped = was_lens.is_some_and(|b| b.iter().zip(&lens).any(|(x, y)| (x - y).abs() > 1e-6));
        // T-4545: a move edit is a service edit with the edit lead as a new pattern is: the trains running carry on, so
        // the line's moves from before the edit stay with an era
        let removed = was_moves.is_some_and(|b| *b != self.moves_of(l));
        let changed = was != after || reshaped || removed;
        let v = &mut self.eras[l];
        match v.last() {
            // a change at the same instant: the pattern before the instant stands for
            // everything before it
            Some(e) if e.until >= now => {}
            _ if changed => {
                let drawn = flight.iter().filter(|f| f.line as usize == l).map(|f| (f.run, f.dep)).collect();
                let vars = flight.iter().filter(|f| f.line as usize == l && f.var > 0).map(|f| (f.run, f.dep, f.var)).collect();
                v.push(Era { until: now, lat: was, moves: was_moves.cloned().unwrap_or_default(), drawn, vars })
            }
            _ => {}
        }
        changed
    }

    /// After an edit at game time `now` (T-206): a running line whose pattern changed keeps its
    /// old one for departures before `now`, so its trains in service run on; a line not running
    /// before had no departures, but for one that waited for its own crossovers (`note_line_era`). A line that stops running forgets its eras. A train running
    /// when its profile changed is drawn from where it was (`shifts`): at the same place, or
    /// standing at the same stop for the time it had left there.
    pub fn note_changes(&mut self, net: &Network, before: &Before, now: f64) {
        if !now.is_finite() {
            return;
        }
        // T-4133: on whole-save reads, only lines the edit noted or whose pattern moved need shifts.
        let mut moved = before.noted.map(|n| self.touched_since(n));
        self.eras.resize(self.lines.len(), vec![]);
        self.shifts.resize(self.lines.len(), vec![]);
        self.waited.resize(self.lines.len(), None);
        for (l, lat, moves, lens) in &before.lines {
            if *l < self.lines.len() {
                let c = self.note_line_era(net, now, *l, lat.as_ref(), Some(moves), Some(lens), &before.flight);
                if let Some(m) = moved.as_mut() {
                    m[*l] |= c;
                }
            }
        }
        if let Some(m) = moved.as_mut() {
            for l in before.lines.len()..self.lines.len() {
                m[l] |= self.note_line_era(net, now, l, None, None, None, &before.flight);
            }
        }
        let mut cur_line = u32::MAX;
        let mut keys: Vec<([u8; 3], u64)> = vec![];
        for f in &before.flight {
            let l = f.line as usize;
            if moved.as_ref().is_some_and(|m| !m.get(l).copied().unwrap_or(true)) {
                continue;
            }
            let Some(ls) = self.lines.get(l).filter(|ls| ls.running && l < net.line_count()) else { continue };
            if f.line != cur_line {
                keys.clear();
                cur_line = f.line;
            }
            // T-3346 stage 2: the timetable that departure runs now (after the eras above)
            let var = self.var_now(net, l, f.run as usize, f.dep);
            // T-4133: on the profile and run it had, a train stands where it was (moving it again
            // would only round its shift)
            let at_key = [f.run, f.level, var];
            let k = match keys.iter().find(|x| x.0 == at_key) {
                Some(&(_, k)) => k,
                None => {
                    let k = train_key(&ls.runs[f.run as usize], ls.prof_of(f.run as usize, f.level as usize, var));
                    keys.push((at_key, k));
                    k
                }
            };
            if k == f.key {
                continue;
            }
            let p = ls.prof_of(f.run as usize, f.level as usize, var);
            let moved_s = f.at.and_then(|a| offset_at(net, &ls.runs[f.run as usize], a));
            let f = &InFlight { s: moved_s.unwrap_or(f.s), ..*f };
            let tau = match f.stopped_left {
                Some(stood) if f.s.is_infinite() => p.duration + stood,
                Some(left) => {
                    let arrive = time_reaching(&p.phases, p.duration, f.s - 0.05);
                    let leave = time_reaching(&p.phases, p.duration, f.s + 0.05);
                    (leave - left).max(arrive).min(leave)
                }
                None => time_reaching(&p.phases, p.duration, f.s),
            };
            let by = now - tau - f.dep;
            let v = &mut self.shifts[l];
            v.retain(|x| !(x.0 == f.run && x.1 == f.dep));
            if by.abs() > 1e-3 {
                v.push((f.run, f.dep, by));
            }
        }
    }

    /// Forget eras whose trains can no longer be drawn at `now`, or that lie more than an hour
    /// after it (the clock went back; an edit takes effect a moment ahead, T-1071).
    pub fn prune_eras(&mut self, net: &Network, now: f64) {
        if !now.is_finite() {
            return;
        }
        for l in 0..self.eras.len().max(self.shifts.len()) {
            if self.eras_of(l).is_empty() && self.shifts.get(l).map_or(true, |v| v.is_empty()) {
                continue;
            }
            let (dur, hcap) = if l < self.lines.len() { self.reach(net, l) } else { (0.0, 0.0) };
            let (_, later) = self.move_reach(l, self.eras_of(l), false);
            let keep = now - 3600.0 - LATE_MAX_S - dur - 2.0 * hcap - 60.0 - later;
            if let Some(v) = self.eras.get_mut(l) {
                v.retain(|e| e.until > keep && e.until <= now + ERA_AHEAD_S);
            }
            if let Some(v) = self.shifts.get_mut(l) {
                v.retain(|x| x.1 > keep && x.1 <= now + ERA_AHEAD_S);
            }
        }
    }

    /// The eras and shifts for a save (T-1071), so a game saved while trains change over loads
    /// with them where they were: per line that has any, its place among the live lines (as
    /// `save::encode` numbers them), then each era and each shift, little-endian. Empty when no
    /// line has any.
    /// T-3542 (`ERA3`, `wide`): every slot of each era and the slot of each period, where some era
    /// runs other slots than three rows' (`eras_wide`); otherwise each row's slot, as before slots.
    pub fn encode_eras(&self, net: &Network) -> Vec<u8> {
        let hours = self.eras_hours(net);
        let wide = hours || self.eras_wide(net);
        let mut out = vec![];
        let mut n = 0u32;
        let mut body = vec![];
        for (i, l) in (0..net.line_count()).filter(|&l| net.line_ok(l as u32)).enumerate() {
            let (eras, shifts) = (self.eras_of(l), self.shifts.get(l).map_or(&[][..], |v| &v[..]));
            if eras.is_empty() && shifts.is_empty() {
                continue;
            }
            n += 1;
            body.extend((i as u32).to_le_bytes());
            body.extend((eras.len() as u32).to_le_bytes());
            for e in eras {
                body.extend(e.until.to_le_bytes());
                // T-3542: per row (a 3-row line's slots, `ROW_SLOT`), as before slots, or every slot
                if wide {
                    e.lat.tph.iter().for_each(|x| body.extend(x.to_le_bytes()));
                    e.lat.off.iter().for_each(|x| body.extend(x.to_le_bytes()));
                } else {
                    slots_to_rows(e.lat.tph).iter().for_each(|x| body.extend(x.to_le_bytes()));
                    slots_to_rows(e.lat.off).iter().for_each(|x| body.extend(x.to_le_bytes()));
                }
                body.extend(e.lat.lead.to_le_bytes());
                body.extend(e.lat.shift.to_le_bytes());
                // T-1925 (`ERA2`): the departure phases
                if wide {
                    e.lat.phase.iter().for_each(|x| body.extend(x.to_le_bytes()));
                    body.extend(e.lat.period_slot.map(|s| s as u8));
                    // T-3542 (`ERA4`): the pieces of moved hours and their own rates, weekdays'
                    if hours {
                        let h = &e.lat.hours;
                        body.push(h.n);
                        for i in 0..h.n as usize {
                            let p = h.pieces[i];
                            body.extend([p.a, p.b, p.q, p.k, h.own_on[i] as u8]);
                            if h.own_on[i] {
                                let (t, o, ph) = h.own[i][WEEKDAYS];
                                body.extend(t.to_le_bytes());
                                body.extend(o.to_le_bytes());
                                body.extend(ph.to_le_bytes());
                            }
                        }
                    }
                } else {
                    slots_to_rows(e.lat.phase).iter().for_each(|x| body.extend(x.to_le_bytes()));
                }
                body.extend((e.drawn.len() as u32).to_le_bytes());
                for &(r, d) in &e.drawn {
                    body.push(r);
                    body.extend(d.to_le_bytes());
                }
            }
            body.extend((shifts.len() as u32).to_le_bytes());
            for &(r, d, by) in shifts {
                body.push(r);
                body.extend(d.to_le_bytes());
                body.extend(by.to_le_bytes());
            }
        }
        if n > 0 {
            out.extend(n.to_le_bytes());
            out.extend(body);
        }
        out
    }

    /// Eras and shifts from `encode_eras`, onto a service just built from the saved network.
    /// `phases`: the eras carry departure phases (`ERA2`, T-1925); older ones (`ERA1`) do not.
    /// T-3542: some era of a live line runs other slots than a line of three rows in a game of three
    /// (`encode_eras` then writes `ERA3`).
    pub fn eras_wide(&self, net: &Network) -> bool {
        (0..net.line_count()).filter(|&l| net.line_ok(l as u32)).any(|l| self.eras_of(l).iter().any(|e| e.lat.period_slot != PERIOD_SLOT_3))
    }

    /// T-3542: some era of a live line runs moved hours (`Lattice::hours`; `encode_eras` then writes`ERA4`).
    pub fn eras_hours(&self, net: &Network) -> bool {
        (0..net.line_count()).filter(|&l| net.line_ok(l as u32)).any(|l| self.eras_of(l).iter().any(|e| e.lat.hours.n > 0))
    }

    /// `wide`: `ERA3` eras, with every slot and each period's slot (T-3542); `hours`: `ERA4`, with
    /// the pieces of moved hours too.
    pub fn decode_eras(&mut self, bytes: &[u8], phases: bool, wide: bool, hours: bool) -> Result<(), String> {
        let mut at = 0usize;
        let mut take = |n: usize| -> Result<&[u8], String> {
            let b = bytes.get(at..at + n).ok_or("truncated eras")?;
            at += n;
            Ok(b)
        };
        macro_rules! num {
            ($t:ty) => {
                <$t>::from_le_bytes(take(std::mem::size_of::<$t>())?.try_into().unwrap())
            };
        }
        let lines = self.lines.len();
        let mut eras = vec![vec![]; lines];
        let mut shifts = vec![vec![]; lines];
        for _ in 0..num!(u32) {
            let l = num!(u32) as usize;
            let mut v = vec![];
            for _ in 0..num!(u32) {
                let until = num!(f64);
                let (mut tph, mut off, mut phase, mut period_slot) = ([0.0f32; SLOTS], [0.0; SLOTS], [0.0; SLOTS], PERIOD_SLOT_3);
                if wide {
                    for v in tph.iter_mut() { *v = num!(f32); }
                    for v in off.iter_mut() { *v = num!(f64); }
                } else {
                    tph = rows_to_slots([num!(f32), num!(f32), num!(f32)], 0.0);
                    off = rows_to_slots([num!(f64), num!(f64), num!(f64)], 0.0);
                }
                let (lead, shift) = (num!(f64), num!(f64));
                if wide {
                    for v in phase.iter_mut() { *v = num!(f64); }
                    for v in period_slot.iter_mut() { *v = (num!(u8) as usize).min(SLOTS - 1); }
                } else if phases {
                    phase = rows_to_slots([num!(f64), num!(f64), num!(f64)], 0.0);
                }
                let mut h = Hours::NONE;
                if hours {
                    h.n = num!(u8).min(PIECES_MAX as u8);
                    for i in 0..h.n as usize {
                        let (a, b, q, k, on) = (num!(u8), num!(u8), num!(u8).min(4), num!(u8).min(4), num!(u8));
                        h.pieces[i] = DayPiece { a, b, q, k };
                        h.own_on[i] = on != 0;
                        if on != 0 {
                            let o = (num!(f32), num!(f64), num!(f64));
                            h.own[i] = [o; DAY_ROWS];
                        }
                    }
                }
                let mut drawn = vec![];
                for _ in 0..num!(u32) {
                    drawn.push((num!(u8), num!(f64)));
                }
                // T-3521: weekend trains are not in the era bytes: an old pattern loads running its
                // weekday trains every day
                v.push(Era { until, lat: Lattice { tph, off, lead, shift, phase, rest_tph: tph, rest_off: off, rest_phase: phase, rest_on: false, cal: Cal::NONE, period_slot, hours: h, daily: None }, moves: Moves::default(), drawn, vars: vec![] });
            }
            let mut s = vec![];
            for _ in 0..num!(u32) {
                s.push((num!(u8), num!(f64), num!(f64)));
            }
            // A line that is not running keeps no eras or shifts (same rule as `note_line_era`).
            if l < lines && self.lines[l].running {
                eras[l] = v;
                shifts[l] = s;
            }
        }
        self.eras = eras;
        self.shifts = shifts;
        Ok(())
    }

    /// A line's eras (empty for most).
    pub fn eras_of(&self, l: usize) -> &[Era] {
        self.eras.get(l).map_or(&[], |v| &v[..])
    }
}
