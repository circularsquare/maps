//! Departure patterns (`Lattice`, `Hours`, `Cal`), stretches, and departure generation.

use super::{Service, Trip};
use crate::track::daily::DailySchedule;
use crate::track::moves::{self, Move, Moves};
use crate::track::net::{DayFleet, Network};
use crate::track::params::*;
use std::rc::Rc;

/// A line's departure pattern (T-206): trains an hour per demand level, and where run 1's
/// departures sit after each period's start (a whole-line fleet's reverse trips follow the forward
/// ones round the circuit; 0 otherwise; infinite on a one-way loop, which has none, T-2981), and `shift`, the line's local time ahead of the game
/// clock (T-309): its periods start on its own region's hours. `lead`: seconds every period's
/// departures leave the ends before its start, so a train belongs to the period in force when it
/// reaches the line's middle (T-835); one figure for both runs keeps a whole-line fleet aligned.
/// `phase`: seconds every departure of a level leaves after that, both runs, under a headway, so
/// lines sharing track leave apart (T-1925, `spacing::place`).
#[derive(Clone, Debug, PartialEq)]
pub struct Lattice {
    pub tph: [f32; SLOTS],
    pub off: [f64; SLOTS],
    pub lead: f64,
    pub shift: f64,
    pub phase: [f64; SLOTS],
    /// T-3521: weekends' trains an hour, offsets and phases per level (`LineData::weekend`), as
    /// `tph`, `off` and `phase` are the weekdays'; `rest_on` false: every day runs the weekdays'.
    pub rest_tph: [f32; SLOTS],
    pub rest_off: [f64; SLOTS],
    pub rest_phase: [f64; SLOTS],
    pub rest_on: bool,
    /// The line's own calendar around now (holidays, its country's weekend): the kind of those days. The pattern reads it
    /// under `rest_on` alone, moves on every line (`row_at`).
    pub cal: Cal,
    /// T-3542: the slot serving each period (`Network::period_slot`): the periods of one slot
    /// join into one stretch of departures.
    pub period_slot: [usize; 5],
    /// T-3542: the line's day in pieces where its hours differ from the default's (`n` 0: the
    /// periods, as at the default hours).
    pub hours: Hours,
    /// T-5116: exact daily departure lists when the line is in Exact mode; None for period mode.
    pub daily: Option<Rc<DailySchedule>>,
}

impl Lattice {
    /// T-3346 stage 2: what a run's variants are worked out for: the pattern without its calendar,
    /// which moves on day by day without changing a weekday's departures.
    pub fn timing_key(&self, moves: &Moves) -> TimingKey {
        TimingKey { lat: Lattice { cal: Cal::NONE, ..self.clone() }, moves: moves.clone() }
    }

    /// Whether any train leaves on any day, in the line's own hours included.
    pub fn has_trains(&self) -> bool {
        let own = self.hours.own_on.iter().zip(&self.hours.own).take(self.hours.n as usize);
        self.tph.iter().any(|&t| t > 0.0)
            || self.rest_on && self.rest_tph.iter().any(|&t| t > 0.0)
            || own.filter(|(on, _)| **on).any(|(_, rows)| rows[WEEKDAYS].0 > 0.0 || self.rest_on && rows[WEEKEND].0 > 0.0)
    }
}

/// T-4544: what a line's variants were worked out for: its pattern and its moves (a moved train changes the
/// times its neighbours' waits are timed from).
#[derive(Clone, Debug, PartialEq)]
pub struct TimingKey {
    pub lat: Lattice,
    pub moves: Moves,
}

/// T-3542: a line's day cut at its own hours as well as the periods' (`params::day_pieces`), each
/// piece run by its row: in a slot of one row at the slot's rate, offset and phase; in a slot its
/// hours share between rows (`Network::mixed`) at that row's own (`own`, per kind of day).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hours {
    pub n: u8,
    pub pieces: [DayPiece; PIECES_MAX],
    /// Per piece: whether it runs `own` rather than its slot's.
    pub own_on: [bool; PIECES_MAX],
    /// Per piece, weekdays then weekends: trains an hour, offset, phase.
    pub own: [[(f32, f64, f64); DAY_ROWS]; PIECES_MAX],
}

impl Hours {
    pub const NONE: Hours = Hours { n: 0, pieces: [DayPiece { a: 0, b: 0, q: 0, k: 0 }; PIECES_MAX], own_on: [false; PIECES_MAX], own: [[(0.0, 0.0, 0.0); DAY_ROWS]; PIECES_MAX] };
    /// What a hash of a pattern reads of its hours (`span::span_key`): nothing at `n` 0.
    pub fn words(&self) -> Vec<u64> {
        let mut out = vec![];
        for i in 0..self.n as usize {
            let p = self.pieces[i];
            out.push(1 << 48 | (p.a as u64) << 24 | (p.b as u64) << 16 | (p.q as u64) << 8 | p.k as u64);
            if self.own_on[i] {
                for &(t, o, ph) in &self.own[i] { out.extend([t.to_bits() as u64, o.to_bits(), ph.to_bits()]); }
            }
        }
        out
    }
    /// T-3931: the piece whose period's slot piece `i` runs the timetable of (its waits, round
    /// trip, spare time and phase): in a slot its hours share between rows (`own_on`), the nearest
    /// piece of its own row, through the day, that has a slot to itself, so a moved hour of the
    /// morning runs as the morning does; itself where its row has none.
    pub fn row_piece(&self, i: usize) -> usize {
        let n = self.n as usize;
        if !self.own_on[i] || n == 0 {
            return i;
        }
        let k = self.pieces[i].k;
        // (the day's last piece runs on into its first: the night crosses midnight)
        let find = |step: usize| {
            let mut j = i;
            for d in 1..n {
                j = (j + step) % n;
                if self.pieces[j].k != k {
                    return None;
                }
                if !self.own_on[j] {
                    return Some((d, j));
                }
            }
            None
        };
        match (find(1), find(n - 1)) {
            (Some(a), Some(b)) => if b.0 < a.0 { b.1 } else { a.1 },
            (Some(a), None) | (None, Some(a)) => a.1,
            (None, None) => i,
        }
    }
}

/// One stretch of a day's departures (`day_stretches`): local hours, level (`Lattice::levels_on`),
/// trains an hour, offset and phase.
#[derive(Clone, Copy, Debug)]
struct Stretch {
    h0: f64,
    h1: f64,
    lev: usize,
    tph: f32,
    off: f64,
    phase: f64,
}

impl Lattice {
    pub const NONE: Lattice = Lattice { tph: [0.0; SLOTS], off: [0.0; SLOTS], lead: 0.0, shift: 0.0, phase: [0.0; SLOTS], rest_tph: [0.0; SLOTS], rest_off: [0.0; SLOTS], rest_phase: [0.0; SLOTS], rest_on: false, cal: Cal::NONE, period_slot: PERIOD_SLOT_3, hours: Hours::NONE, daily: None };
    /// Each period's slot on local day `day` (`period_slot`) plus `SLOTS` times the day's kind
    /// (weekdays or weekends; always weekdays without `rest_on`).
    pub fn levels_on(&self, day: i64) -> [usize; 5] {
        let row = if self.rest_on { self.cal.row(day) } else { WEEKDAYS };
        std::array::from_fn(|q| self.period_slot[q] + SLOTS * row)
    }
    /// T-4549: the kind of day (`WEEKDAYS`, `WEEKEND`) of the local day game time `g` falls in, by the line's own calendar
    /// (`cal`, the week where it has none); what a move's kind is checked against. Not gated by `rest_on`.
    pub fn row_at(&self, g: f64) -> usize {
        self.cal.row(((g + self.shift) / DAY_S).floor() as i64)
    }
    /// The seconds `moves` give `t`'s departure on this pattern, its line's now, which a trip that left before an edit did not
    /// run; `row`: the kind of day, the departure's own when None.
    pub(crate) fn secs_now(&self, moves: &[Move], t: &Trip, row: Option<usize>) -> f64 {
        moves::secs(moves, t.run as usize, t.dep, t.hw, self.shift + self.lead, row.unwrap_or_else(|| self.row_at(t.dep)))
    }
    /// A slot's trains an hour, offset and phase (`levels_on`).
    pub fn slot(&self, s: usize) -> (f32, f64, f64) {
        let lev = s % SLOTS;
        if s < SLOTS { (self.tph[lev], self.off[lev], self.phase[lev]) } else { (self.rest_tph[lev], self.rest_off[lev], self.rest_phase[lev]) }
    }
}

/// Days of a line's own calendar kept around now (`Cal`): the clock worker sends from yesterday to
/// eight days ahead.
pub const CAL_DAYS: usize = 12;
/// A row of `Cal::rows` that follows the week (`params::row_of_day`).
pub const CAL_WEEK: u8 = u8::MAX;

/// A line's own calendar (holidays, its country's weekend, weekend days worked): the kind of day of
/// local days `day0 ..`, `CAL_WEEK` where the week decides; days outside follow the week. A plain
/// value so a `Lattice` stays one, and departures stay a function of it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cal {
    pub day0: i64,
    pub rows: [u8; CAL_DAYS],
}

impl Cal {
    pub const NONE: Cal = Cal { day0: 0, rows: [CAL_WEEK; CAL_DAYS] };
    /// Every day around local day `day` of kind `row`, as if the line ran that kind of day for a
    /// while (`Service::run_deps_as`).
    pub fn all(day: i64, row: usize) -> Cal {
        Cal { day0: day - 2, rows: [row.min(DAY_ROWS - 1) as u8; CAL_DAYS] }
    }
    /// The kind of local day `day` (`params::WEEKDAYS`, `WEEKEND`).
    pub fn row(&self, day: i64) -> usize {
        let k = day - self.day0;
        match (0..CAL_DAYS as i64).contains(&k).then(|| self.rows[k as usize]) {
            Some(r) if (r as usize) < DAY_ROWS => r as usize,
            _ => row_of_day(day),
        }
    }
    /// From `(day, row)` pairs (any order; rows past `DAY_ROWS` ignored), the window from the first.
    pub fn from_days(days: &[(i64, u8)]) -> Cal {
        let Some(day0) = days.iter().map(|d| d.0).min() else { return Cal::NONE };
        let mut c = Cal { day0, rows: [CAL_WEEK; CAL_DAYS] };
        for &(d, r) in days {
            let k = d - day0;
            if (0..CAL_DAYS as i64).contains(&k) && (r as usize) < DAY_ROWS {
                c.rows[k as usize] = r;
            }
        }
        c
    }
}

/// The most a period's departures lead its start (a run over four hours): half the shortest period,
/// so the periods stay in order.
pub(super) const LEAD_MAX_S: f64 = 2.0 * 3600.0;

/// A departure: game (or local) time, slot, headway, and its place in the day (`place_of`), the
/// key of a run's variant pattern (T-3346 stage 2), and the local day whose timetable it is of.
pub(crate) type Dep = (f64, u8, f64, u32, i64);

/// T-3346 stage 2: a departure's place in its day: the stretch (`day_stretches`' index) and its
/// number from the stretch's first point. Weekend stretches have none (`NO_PLACE`): their trains run
/// their slot's timetable.
fn place_of(stretch: usize, k: i64, weekend: bool) -> u32 {
    if weekend || !(0..1 << 16).contains(&k) { NO_PLACE } else { (stretch as u32) << 16 | k as u32 }
}
/// A place no variant pattern holds.
pub const NO_PLACE: u32 = u32::MAX;

// The lead can put a departure on the other side of midnight from its stretch.
pub(super) fn row_of_place(place: u32) -> usize {
    if place == NO_PLACE { WEEKEND } else { WEEKDAYS }
}

/// The longest a train stands at a terminal for its next departure before it leaves service.
pub const HANDOVER_MAX_S: f64 = 3600.0;
/// A train ready this little after a departure still takes it (a whole-line fleet's round trip is
/// solved to about 0.04 s of its trains times the headway).
pub(crate) const HANDOVER_TOL_S: f64 = 1.0;
/// The most a train of an exact daily timetable cuts from its turn to make its next departure (`LineSvc::exact_early_s`).
pub(super) const EXACT_EARLY_S: f64 = 30.0;
/// At a change of pattern (a new period, an edit), a departure closer than this share of its
/// headway after the last one of the old pattern is left out, so trains never leave in pairs.
pub(super) const MIN_GAP_SHARE: f64 = 0.5;
pub(super) const DAY_S: f64 = 86400.0;

/// The periods in the order of the day.
fn day_order() -> [usize; 5] {
    let mut o = [0, 1, 2, 3, 4];
    o.sort_by(|&a, &b| PERIOD_HOURS[a].0.total_cmp(&PERIOD_HOURS[b].0));
    o
}

/// The day's stretches of one level: runs of consecutive periods at the same level, as (first,
/// last) period, in day order. Departures are laid out per stretch, so a level that spans several
/// periods keeps one headway across their boundaries (T-1536).
/// `levels`: each period's slot on that day (`Lattice::levels_on`).
pub(crate) fn level_stretches(levels: &[usize; 5]) -> Vec<(usize, usize)> {
    let mut out: Vec<(usize, usize)> = vec![];
    for p in day_order() {
        match out.last_mut() {
            Some((_, last)) if levels[*last] == levels[p] && PERIOD_HOURS[*last].1 == PERIOD_HOURS[p].0 => *last = p,
            _ => out.push((p, p)),
        }
    }
    out
}

/// Local day `day`'s stretches of departures from midnight: runs of periods of one level
/// (`level_stretches`), or where the line's hours moved (`Lattice::hours`) runs of pieces of one
/// row, level and rate.
fn day_stretches(lat: &Lattice, day: i64) -> Vec<Stretch> {
    let levels = lat.levels_on(day);
    let h = &lat.hours;
    if h.n == 0 {
        return level_stretches(&levels).into_iter().map(|(first, last)| {
            let (tph, off, phase) = lat.slot(levels[first]);
            Stretch { h0: PERIOD_HOURS[first].0, h1: PERIOD_HOURS[last].1, lev: levels[first], tph, off, phase }
        }).collect();
    }
    let row = levels[0] / SLOTS;
    let mut out: Vec<(Stretch, u8)> = Vec::with_capacity(h.n as usize);
    for i in 0..h.n as usize {
        let p = h.pieces[i];
        let lev = levels[h.pieces[h.row_piece(i)].q as usize];
        let (tph, off, phase) = if h.own_on[i] { h.own[i][row] } else { lat.slot(lev) };
        match out.last_mut() {
            Some((x, k)) if *k == p.k && x.lev == lev && x.tph.to_bits() == tph.to_bits() && x.off.to_bits() == off.to_bits() && x.phase.to_bits() == phase.to_bits() => x.h1 = p.b as f64,
            _ => out.push((Stretch { h0: p.a as f64, h1: p.b as f64, lev, tph, off, phase }, p.k)),
        }
    }
    out.into_iter().map(|x| x.0).collect()
}

fn stretch_start(lat: &Lattice, day: i64, st: &Stretch) -> f64 {
    day as f64 * DAY_S + st.h0 * 3600.0 - lat.lead
}

impl Lattice {
    /// The middle, in game time, of each time the pattern's periods run no trains on local days `days` of the plain week (no
    /// calendar). A pause runs from the end of the period before it to `lead` before the next period (`stretch_points`), so the
    /// departures either side of its middle are the last of one and the first of the other.
    pub(crate) fn pauses(&self, days: std::ops::RangeInclusive<i64>) -> Vec<f64> {
        let lat = Lattice { cal: Cal::NONE, ..self.clone() };
        let mut out: Vec<(f64, f64)> = vec![];
        for day in days {
            let at = |h: f64| day as f64 * DAY_S + h * 3600.0;
            for st in day_stretches(&lat, day).iter().filter(|st| st.tph <= 0.0) {
                match out.last_mut() {
                    Some(p) if p.1 == at(st.h0) => p.1 = at(st.h1),
                    _ => out.push((at(st.h0), at(st.h1))),
                }
            }
        }
        out.into_iter().map(|(a, b)| 0.5 * (a + b - lat.lead) - lat.shift).collect()
    }
}

#[cfg(test)]
impl Lattice {
    pub(crate) fn stretch_starts(&self, day: i64) -> Vec<(f64, usize)> {
        day_stretches(self, day).iter().map(|st| (stretch_start(self, day, st) - self.shift, st.lev % SLOTS)).collect()
    }
}

/// A stretch (`day_stretches`) of `day` for run `r` of a pattern: (first departure, headway,
/// departures), or None without service.
/// `next`: the trains an hour of the stretch after (the next day's first for the day's last).
fn stretch_points(lat: &Lattice, r: usize, day: i64, st: &Stretch, next: f32) -> Option<(f64, f64, i64)> {
    let (tph, off, phase) = (st.tph as f64, st.off, st.phase);
    if tph <= 0.0 || (r == 1 && off.is_infinite()) {
        return None;
    }
    let hw = 3600.0 / tph;
    // a period followed by no service runs to its own end, so a line's last trains of the evening
    // or of a peak are not pulled early (T-835)
    let end_lead = if next > 0.0 { lat.lead } else { 0.0 };
    let (start, end) = (stretch_start(lat, day, st), day as f64 * DAY_S + st.h1 * 3600.0 - end_lead);
    let ps = start + phase + if r == 1 { off } else { 0.0 };
    // the points ps + k hw before the period's end
    let mut n = ((end - ps) / hw).ceil() as i64;
    while n > 0 && ps + (n - 1) as f64 * hw >= end {
        n -= 1;
    }
    while ps + n as f64 * hw < end {
        n += 1;
    }
    if n <= 0 { None } else { Some((ps, hw, n)) }
}

/// One run's departures from a pattern in `[a, b)` of game time, with level and headway: the
/// pattern's periods are laid out in the line's local time (T-309, `Lattice::shift`), and each
/// departure is the same game time from any window.
pub(crate) fn lattice_deps(lat: &Lattice, r: usize, a: f64, b: f64, out: &mut Vec<Dep>) {
    let s = lat.shift;
    if s == 0.0 {
        return lattice_deps_local(lat, r, a, b, out);
    }
    // a second either side, so rounding in `a + s` never loses a departure on the window's edge
    let start = out.len();
    lattice_deps_local(lat, r, a + s - 1.0, b + s + 1.0, out);
    let mut k = start;
    for i in start..out.len() {
        let (d, lev, hw, place, day) = out[i];
        let d = d - s;
        if d >= a && d < b {
            out[k] = (d, lev, hw, place, day);
            k += 1;
        }
    }
    out.truncate(k);
}

/// T-4547: the departure (as `lattice_deps` gives it, unmoved) that move `m` takes on weekday `day`: the one of its run whose
/// key is nearest, within half its headway. None: the move waits.
pub(crate) fn move_dep(lat: &Lattice, m: &Move, day: i64, buf: &mut Vec<Dep>) -> Option<Dep> {
    let lat = Lattice { cal: Cal::all(day, m.row as usize), ..lat.clone() };
    let ofs = lat.shift + lat.lead;
    let g = day as f64 * DAY_S + m.at - ofs;
    buf.clear();
    // (half a headway is at most two hours)
    lattice_deps(&lat, m.run as usize, g - 7200.0, g + 7200.0, buf);
    buf.iter()
        .filter_map(|d| {
            let dist = moves::apart(m.at, moves::key_of(d.0, ofs));
            (dist < 0.5 * d.2).then_some((dist, *d))
        })
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .map(|x| x.1)
}

/// `lattice_deps` with the line's moves applied (T-4544): each departure's time moved, those moved out of `[a, b)`
/// left out and those moved into it put in. No moves: `lattice_deps` to the bit.
pub(crate) fn lattice_deps_moved(lat: &Lattice, mv: &[Move], r: usize, a: f64, b: f64, out: &mut Vec<Dep>) {
    if mv.is_empty() || lat.daily.is_some() {
        return lattice_deps(lat, r, a, b, out);
    }
    let (earlier, later) = moves::reach(mv);
    let start = out.len();
    lattice_deps(lat, r, a - later, b + earlier, out);
    keep_moved(mv, r, 0.0, lat.shift + lat.lead, a, b, start, out, |g| lat.row_at(g));
}

/// `lattice_deps_local` with the moves applied: the departures in the line's local time (a move's `at` is game time).
pub(crate) fn lattice_deps_local_moved(lat: &Lattice, mv: &[Move], r: usize, a: f64, b: f64, out: &mut Vec<Dep>) {
    if mv.is_empty() || lat.daily.is_some() {
        return lattice_deps_local(lat, r, a, b, out);
    }
    let (earlier, later) = moves::reach(mv);
    let start = out.len();
    lattice_deps_local(lat, r, a - later, b + earlier, out);
    keep_moved(mv, r, lat.shift, lat.shift + lat.lead, a, b, start, out, |g| lat.row_at(g));
}

#[allow(clippy::too_many_arguments)]
fn keep_moved(mv: &[Move], r: usize, shift: f64, ofs: f64, a: f64, b: f64, start: usize, out: &mut Vec<Dep>, row_at: impl Fn(f64) -> usize) {
    let mut k = start;
    for i in start..out.len() {
        let (d, lev, hw, place, day) = out[i];
        let d2 = d + moves::secs(mv, r, d - shift, hw, ofs, row_at(d - shift));
        if d2 >= a && d2 < b {
            out[k] = (d2, lev, hw, place, day);
            k += 1;
        }
    }
    out.truncate(k);
}

/// One run's departures from a pattern in `[a, b)` of the line's local time, with level and
/// headway: per stretch of one level (`level_stretches`), `start - lead + off + k * headway`,
/// leaving out any closer than half a headway after the stretch before's last (MIN_GAP_SHARE). A
/// pure function of the pattern, so every window agrees.
pub(crate) fn lattice_deps_local(lat: &Lattice, r: usize, a: f64, b: f64, out: &mut Vec<Dep>) {
    if !(b > a) {
        return;
    }
    if let Some(daily) = &lat.daily {
        if r >= 2 || (r == 1 && lat.off[0].is_infinite()) {
            return;
        }
        let d0 = (a / DAY_S).floor() as i64;
        let d1 = (b / DAY_S).floor() as i64;
        for day in d0..=d1 {
            let row = if lat.rest_on { lat.cal.row(day) } else { WEEKDAYS };
            let list = &daily.deps_on(row)[r];
            let n = list.len();
            if n == 0 {
                continue;
            }
            let base = day as f64 * DAY_S;
            for (idx, &sec) in list.iter().enumerate() {
                let d = base + sec as f64;
                if d >= a && d < b {
                    let lev = DailySchedule::slot_of(sec, lat.lead, &lat.period_slot) as u8;
                    let hw = if n == 1 {
                        DAY_S
                    } else {
                        let next_sec = if idx + 1 < n { list[idx + 1] as f64 } else { list[0] as f64 + DAY_S };
                        (next_sec - sec as f64).clamp(60.0, DAY_S)
                    };
                    out.push((d, lev, hw, place_of(0, idx as i64, row == WEEKEND), day));
                }
            }
        }
        return;
    }
    let d0 = (a / DAY_S).floor() as i64;
    let d1 = (b / DAY_S).floor() as i64;
    // the last departure before day d0: the day before's last stretch with service
    let mut last: Option<f64> = None;
    let mut next_day = day_stretches(lat, d0);
    let after = |st: &[Stretch], i: usize, next: &[Stretch]| st.get(i + 1).or(next.first()).map_or(0.0, |x| x.tph);
    {
        let st = day_stretches(lat, d0 - 1);
        for (i, s) in st.iter().enumerate().rev() {
            if let Some((ps, hw, n)) = stretch_points(lat, r, d0 - 1, s, after(&st, i, &next_day)) {
                last = Some(ps + (n - 1) as f64 * hw);
                break;
            }
        }
    }
    // the next day's first stretch starts `lead` before it
    for day in d0..=d1 + 1 {
        let st = std::mem::replace(&mut next_day, day_stretches(lat, day + 1));
        for (i, s) in st.iter().enumerate() {
            let Some((ps, hw, n)) = stretch_points(lat, r, day, s, after(&st, i, &next_day)) else { continue };
            let mut k0 = 0i64;
            if let Some(l) = last {
                while k0 < n && ps + k0 as f64 * hw - l < MIN_GAP_SHARE * hw {
                    k0 += 1;
                }
            }
            if k0 >= n {
                continue;
            }
            let lev = (s.lev % SLOTS) as u8;
            let weekend = s.lev >= SLOTS;
            let mut k = k0.max(((a - ps) / hw).floor() as i64 - 1).max(k0);
            while k < n {
                let d = ps + k as f64 * hw;
                if d >= b {
                    break;
                }
                if d >= a {
                    out.push((d, lev, hw, place_of(i, k, weekend), day));
                }
                k += 1;
            }
            last = Some(ps + (n - 1) as f64 * hw);
        }
    }
}

impl Service {
    /// T-2607: the time a headway line's round trip leaves its trains at `lev`, stood at its ends
    /// (1e-3 trains: what a settle leaves of a round trip that is whole headways); 0 for a fleet set by count and a loop.
    pub fn spare(&self, net: &Network, l: usize, lev: usize) -> f64 {
        let t = net.line_tph.get(l).map_or(0.0, |x| x[lev] as f64);
        self.spare_with(l, lev, t, net.auto_at(l, lev))
    }
    /// `spare` at `t` trains an hour for a place keeping headway `auto` (T-3542: a row's own rate in
    /// a slot its hours share with another).
    pub fn spare_with(&self, l: usize, lev: usize, t: f64, auto: Option<u32>) -> f64 {
        let Some(ls) = self.lines.get(l) else { return 0.0 };
        if t <= 0.0 || ls.is_loop() || !auto.is_some_and(|a| a > 0) {
            return 0.0;
        }
        let h = 3600.0 / t;
        let trip = ls.trip_len(0, lev) + ls.trip_len(1, lev);
        ((trip / h - 1e-3).ceil() * h - trip).clamp(0.0, h)
    }

    /// T-3542: line `l`'s trains an hour in each demand period as demand reads them: its slot's
    /// rate, but in a period its hours share between rows (`Network::mixed`) the rate of the mean
    /// headway its riders meet there. Riders arrive by the period's shape (`span::period_cum`), each
    /// row's piece of the period waits its own headway, and a piece with no trains counts for
    /// nobody: those riders are the span's (`span::line_span`, the share with a train due).
    pub fn demand_tph(&self, net: &Network, l: usize) -> [f32; 5] {
        if let (Some(daily), Some(ls)) = (net.daily_of(l), self.lines.get(l)) {
            return daily.period_tph(WEEKDAYS, ls.one_way, ls.lead(net, l));
        }
        let ps = net.period_slot();
        let Some(t) = net.line_tph.get(l) else { return [0.0; 5] };
        let mut out: [f32; 5] = std::array::from_fn(|q| t[ps[q]]);
        let (Some(m), Some(ls)) = (net.mix(l), self.lines.get(l)) else { return out };
        for q in 0..5 {
            let s = ps[q];
            if !m.mixed[s] { continue; }
            let (mut riders, mut wait) = (0.0, 0.0);
            for p in m.pieces[..m.n_pieces].iter().filter(|p| p.q as usize == q) {
                let r = net.place_tph(l, s, p.k as usize, t[s], ls.round_trip[s]) as f64;
                let c = crate::track::span::period_cum(q, p.b as f64 * 3600.0) - crate::track::span::period_cum(q, p.a as f64 * 3600.0);
                if r > 0.0 && c > 0.0 {
                    riders += c;
                    wait += c * 3600.0 / r;
                }
            }
            out[q] = if riders > 0.0 && wait > 0.0 { (3600.0 * riders / wait) as f32 } else { 0.0 };
        }
        out
    }

    /// T-4227: line `l`'s fleet on kind of day `row` (`params::WEEKDAYS`, `WEEKEND`), as its
    /// departures share a slot its hours mix out by (`Network::place_tph_in`): on weekends the
    /// weekend fleet where it runs weekend rates of its own (`rest_fleet`), else the weekdays'.
    pub fn fleet_on(&self, net: &Network, l: usize, row: usize) -> Option<DayFleet> {
        if row == WEEKEND && net.runs_own_weekend(l) { self.rest_fleet(net, l) } else { net.fleet(l) }
    }

    /// Seconds from a departure of run `r` at local second `sec` until its train may leave again, on line `l`'s exact daily
    /// timetable, or on one it would switch to: its slot's unvaried trip (T-6278, so busy hours' longer trips count) and
    /// turn, less what the turn may be cut by (`LineSvc::exact_early_s`).
    pub(crate) fn exact_turn<'a>(&'a self, net: &'a Network, l: usize) -> impl Fn(usize, u32) -> f64 + 'a {
        let ls = &self.lines[l];
        let (lead, ps, early) = (ls.exact_lead(), net.period_slot(), ls.exact_early_s());
        move |r, sec| ls.trip_len_var(net, l as u32, r, DailySchedule::slot_of(sec, lead, &ps), 0) - early[r]
    }
    /// The trains an exact daily line `l` runs on kind of day `row` (`DailySchedule::fleet_needed`); 0 for a line not ok or
    /// not daily.
    pub fn daily_fleet(&self, net: &Network, l: usize, row: usize) -> u32 {
        net.daily_of(l).map_or(0, |daily| self.daily_fleet_for(net, l, daily, row))
    }
    fn daily_fleet_for(&self, net: &Network, l: usize, daily: &DailySchedule, row: usize) -> u32 {
        let Some(ls) = self.lines.get(l).filter(|ls| ls.ok) else { return 0 };
        daily.fleet_needed(row, self.exact_turn(net, l), ls.one_way, ls.is_loop())
    }
    /// T-6278: `daily_fleet` on whichever kind of day needs more (the trains bought and the timetable's figure).
    pub fn daily_fleet_most(&self, net: &Network, l: usize) -> u32 {
        net.daily_of(l).map_or(0, |daily| self.daily_fleet_most_for(net, l, daily))
    }
    pub(crate) fn daily_fleet_most_for(&self, net: &Network, l: usize, daily: &DailySchedule) -> u32 {
        let wk = self.daily_fleet_for(net, l, daily, WEEKDAYS);
        if daily.has_weekend() { wk.max(self.daily_fleet_for(net, l, daily, WEEKEND)) } else { wk }
    }

    /// A row needs enough trains for its longest slot, in both directions on a paired loop.
    pub(crate) fn weekend_trains(&self, net: &Network, l: usize) -> Option<[u32; 5]> {
        let ls = self.lines.get(l);
        net.weekend_places_by(l, |slots, h| {
            let ls = ls?;
            // A neighbor can bring this line into a settle before its saved end waits are timed.
            // An inactive line reserves its last fleet until the city is active again.
            if (net.end_k_old || ls.inactive()) && net.line_weekend[l].counts.is_some() { return None; }
            let each = if ls.paired() { 2 } else { 1 };
            use crate::track::world::{fleet_estimate, AUTO_SLACK};
            slots.iter().filter_map(|&s| fleet_estimate(ls.round_trip[s], each, h, AUTO_SLACK)).max()
        })
    }
    pub fn rest_fleet(&self, net: &Network, l: usize) -> Option<DayFleet> {
        let trains = self.weekend_trains(net, l)?;
        Some(DayFleet { trains, auto: net.weekend_auto(l), tph: std::array::from_fn(|s| net.line_tph_on(l, WEEKEND, s)) })
    }

    /// A running line's departure pattern now (None when it is not running).
    pub fn lattice(&self, net: &Network, l: usize) -> Option<Lattice> {
        let ls = self.lines.get(l)?;
        if !ls.running || l >= net.line_count() {
            return None;
        }
        let lead = ls.lead(net, l);
        let cal = self.cal.get(l).copied().unwrap_or(Cal::NONE);
        if let Some(daily) = net.daily_of(l) {
            let off = if ls.one_way { [f64::INFINITY; SLOTS] } else { [0.0; SLOTS] };
            let tph = net.line_tph[l];
            let rest_on = daily.has_weekend();
            let rest_tph = if rest_on && net.rest_solved { std::array::from_fn(|lev| net.line_tph_on(l, WEEKEND, lev)) } else { tph };
            return Some(Lattice {
                tph,
                off,
                lead,
                shift: ls.shift,
                phase: [0.0; SLOTS],
                rest_tph,
                rest_off: off,
                rest_phase: [0.0; SLOTS],
                rest_on,
                cal,
                period_slot: net.period_slot(),
                hours: Hours::NONE,
                daily: Some(daily.clone()),
            });
        }
        let tph = net.line_tph[l];
        // The reverse departure follows the forward trip's turnaround, so an odd whole-line fleet
        // stays evenly spaced around the complete circuit.
        let off_at = |lev: usize, t: f32, split: &[f32; SLOTS], spare: &dyn Fn(usize, f64) -> f64| {
            let t = t as f64;
            if ls.one_way {
                return f64::INFINITY;
            }
            if t <= 0.0 {
                return 0.0;
            }
            if ls.is_loop() {
                return ls.loop_offset(lev, 3600.0 / t);
            }
            if net.line_trains[l].is_none() {
                return 0.0;
            }
            let (h, there) = (3600.0 / t, ls.trip_len(0, lev));
            // T-2607, T-2972: a headway line's trains wait out the time its round trip leaves them,
            // the share the spacing chose at its last stop, the rest at its first
            (there + split[lev] as f64 * spare(lev, t)) % h
        };
        let split = net.line_split_of(l as u32);
        let off_of = |lev: usize, t: f32| off_at(lev, t, &split, &|lev, _| self.spare(net, l, lev));
        // (a slot no period uses keeps 0, as one read back from a save's eras)
        let off = std::array::from_fn(|lev| if net.slot_worked(lev) { off_of(lev, tph[lev]) } else { 0.0 });
        // T-1925: under a headway, whatever the headway has become since it was placed
        let phase_in = |p: &[f32; SLOTS], lev: usize, t: f32| if t > 0.0 { (p[lev] as f64).rem_euclid(3600.0 / t as f64) } else { 0.0 };
        let p = net.line_phase_of(l as u32);
        let phase = std::array::from_fn(|lev| phase_in(&p, lev, tph[lev]));
        // weekends at their own settled rates, which a line running its weekday counts then has too
        // where others' counts change what the shared track lets it run
        let rest_tph: [f32; SLOTS] = std::array::from_fn(|lev| if net.rest_solved { net.line_tph_on(l, WEEKEND, lev) } else { tph[lev] });
        // T-3735: a line running other rates on weekends lays its weekend departures out on its own
        // headways, spare time split and phases (`TrackWorld::place_weekend`), over the run
        // times its weekend trains are drawn on (the weekdays'); any other its weekday pattern
        let own = rest_tph != tph;
        let (split_r, p_r, auto_r) = if own {
            (net.line_split_rest_of(l as u32), net.weekend_phase_of(l as u32), net.weekend_auto(l))
        } else {
            // T-4510: its weekday ones, over the slots held on weekends
            (split, net.weekend_phase_of(l as u32), net.auto_of(l))
        };
        // T-4227: a slot its hours share between rows shares its weekend rate out by the weekend's
        // trains (`fleet_on`), so a row with none there on weekdays runs its weekend ones
        let fleet_r = net.mix(l).and_then(|_| self.fleet_on(net, l, WEEKEND));
        let spare_r = |lev: usize, t: f64| self.spare_with(l, lev, t, auto_r.map(|a| a[net.place(l, lev)]));
        // T-3542: pieces of a slot the line's hours share between rows run each row's own rate
        let hours_of = |rest: &[f32; SLOTS]| -> Hours {
            let Some(m) = net.mix(l) else { return Hours::NONE };
            let (auto, ps) = (net.auto_of(l), net.period_slot());
            let mut h = Hours { n: m.n_pieces as u8, pieces: m.pieces, ..Hours::NONE };
            for (i, pc) in m.pieces[..m.n_pieces].iter().enumerate() {
                h.own_on[i] = m.mixed[ps[pc.q as usize]];
            }
            for (i, pc) in m.pieces[..m.n_pieces].iter().enumerate() {
                if !h.own_on[i] { continue; }
                let s = ps[pc.q as usize];
                // T-3931: laid out on the slot whose timetable it runs (`Hours::row_piece`)
                let sr = ps[m.pieces[h.row_piece(i)].q as usize];
                let k = pc.k as usize;
                let (a, ar) = (auto.map(|a| a[k]), auto_r.map(|a| a[k]));
                let tk = net.place_tph(l, s, k, tph[s], ls.round_trip[s]);
                h.own[i][WEEKDAYS] = (tk, off_at(sr, tk, &split, &|lev, t| self.spare_with(l, lev, t, a)), phase_in(&p, sr, tk));
                let tk = fleet_r.as_ref().map_or(rest[s], |f| net.place_tph_in(l, s, k, rest[s], ls.round_trip[s], f));
                h.own[i][WEEKEND] = (tk, off_at(sr, tk, &split_r, &|lev, t| self.spare_with(l, lev, t, ar)), phase_in(&p_r, sr, tk));
            }
            h
        };
        let week = Lattice { tph, off, lead, shift: ls.shift, phase, rest_tph: tph, rest_off: off, rest_phase: phase, rest_on: false, cal, period_slot: net.period_slot(), hours: hours_of(&tph), daily: None };
        // T-3521: no line runs other trains on weekends: every day the weekdays' pattern, at no cost
        if !net.rest_solved && !net.any_offset_rest(l as u32) {
            return Some(self.joined(net, l, week));
        }
        let rest_off = std::array::from_fn(|lev| if net.slot_worked(lev) { off_at(lev, rest_tph[lev], &split_r, &spare_r) } else { 0.0 });
        let rest_phase: [f64; SLOTS] = std::array::from_fn(|lev| phase_in(&p_r, lev, rest_tph[lev]));
        // rates equal to the weekdays' run the weekdays' pattern, so they keep `rest_on` off and the
        // lattice equal to one read back from a save, whose eras keep no weekend rates
        if rest_tph == tph && rest_off == off && rest_phase == phase {
            return Some(self.joined(net, l, week));
        }
        Some(self.joined(net, l, Lattice { rest_tph, rest_off, rest_phase, rest_on: true, hours: hours_of(&rest_tph), ..week }))
    }

    /// T-3542: `lat` with the day's periods of one row of line `l` that run alike joined into one
    /// slot, so they lay out one stretch of departures with one headway (`level_stretches`): a line
    /// of three rows in a game of five keeps one high stretch 6-20 while its morning, midday and
    /// afternoon slots settle to the same rates, offsets, phases and round trips. Only consecutive
    /// periods of a row join (morning, midday, afternoon), never two rows.
    fn joined(&self, net: &Network, l: usize, mut lat: Lattice) -> Lattice {
        let Some(ls) = self.lines.get(l) else { return lat };
        let ps = &mut lat.period_slot;
        for (q, p) in [(0, 1), (1, 2)] {
            let (j, s) = (ps[q], ps[p]);
            let same = |a: &[f64; SLOTS]| a[j].to_bits() == a[s].to_bits();
            if s != j && net.mixed(l, s).is_none() && net.mixed(l, j).is_none() && net.place(l, s) == net.place(l, j) && lat.tph[j].to_bits() == lat.tph[s].to_bits() && lat.rest_tph[j].to_bits() == lat.rest_tph[s].to_bits()
                && same(&lat.off) && same(&lat.phase) && same(&lat.rest_off) && same(&lat.rest_phase) && same(&ls.round_trip) {
                ps[p] = j;
            }
        }
        lat
    }
}
