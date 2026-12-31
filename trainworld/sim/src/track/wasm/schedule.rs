//! Line schedules: train counts, headways, weekends, periods, hours, nudges and train moves.

use super::*;
use crate::track::daily::{DailySchedule, Spacing};
use crate::track::move_train::Why;
use crate::track::net::Extra;
use crate::track::runs::RunStop;

/// Numbers per row of `line_rows`; mirrored in `app/src/workers/infoRows.ts`.
pub(super) const ROW_FIGS_STRIDE: usize = 7;

fn headway_counts<const N: usize>(trip: [f64; N], h: [u32; N], old: Option<[u32; N]>) -> [u32; N] {
    use crate::track::world::{fleet_estimate, AUTO_SLACK};
    std::array::from_fn(|k| fleet_estimate(trip[k], 1, h[k], AUTO_SLACK).unwrap_or_else(|| old.map_or(0, |t| t[k])))
}

pub(super) fn weekend_share(share: u32) -> Weekend {
    Weekend { share: share.clamp(WEEKEND_SHARE_MIN, WEEKEND_SHARE_MAX) as u16, counts: None, headways: [0; 3] }
}

pub(super) fn placed_headways(n: usize, mut a: [u32; 5], headways: &[u32]) -> Option<[u32; 5]> {
    let rows = ROW_PLACES[n - ROWS_MIN];
    if headways.len() != rows.len() { return None; }
    for (&k, &h) in rows.iter().zip(headways) { a[k] = h; }
    Some(a)
}

/// Why a train can go no further, by name, in the order of `WHY_LIST` in `app/src/game/trainMove.ts`: `train_room` sends
/// a place in it.
pub(super) const WHYS: [&str; 8] = ["Leaves", "Arrives", "Close", "Gap", "Far", "Midnight", "NoTimetable", "NoTrain"];

/// `why` as the app reads it for a train of line `id`: its name, and the stop (a line for `Gap`, and for `Close` to another
/// line's train) and game time it names.
fn why_parts(why: Why, id: u32) -> (&'static str, Option<u32>, Option<f64>) {
    match why {
        Why::Leaves { node, at } => ("Leaves", Some(node), Some(at)),
        Why::Arrives { node, at } => ("Arrives", Some(node), Some(at)),
        Why::Close { line, at } => ("Close", (line != id).then_some(line), Some(at)),
        Why::Gap { line, at } => ("Gap", Some(line), Some(at)),
        Why::Far => ("Far", None, None),
        Why::Midnight => ("Midnight", None, None),
        Why::NoTimetable => ("NoTimetable", None, None),
        Why::NoTrain => ("NoTrain", None, None),
    }
}

/// T-3542: five hours as `params::Cuts` (None for another count or an hour past 255).
fn cuts_of(c: &[u32]) -> Option<Cuts> {
    let v: Vec<u8> = c.iter().map(|&h| u8::try_from(h).ok()).collect::<Option<_>>()?;
    v.try_into().ok()
}

#[wasm_bindgen]
impl TrackApi {
    /// Allocate whole trains to the entire line, across both directions.
    /// T-3333: a line run on both pairs takes the whole line's counts, half for each pair.
    pub fn set_train_counts(&mut self, id: u32, high: u32, medium: u32, low: u32) -> u32 {
        let Some(d) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        let x = self.high_rows(id, |x| x.trains = [high; 2]);
        self.run(self.train_counts_op(id, &d, Some([high, medium, low]), x))
    }
    fn train_counts_op(&self, id: u32, d: &LineData, trains: Option<[u32; 3]>, mut x: Extra) -> Op {
        let mut op = if d.auto.is_some() { Op::AutoTrains { id, auto: None, trains } } else { Op::TrainCounts { id, trains, tph: d.tph } };
        if d.auto.is_some() && d.weekend.counts.is_some() {
            let mut weekend = Weekend { counts: d.trains, headways: [0; 3], ..d.weekend };
            x.weekend_counts = d.x.trains;
            x.weekend_headways = [0; 2];
            if let Some(c) = self.w.weekend_places(id as usize) {
                let (m, extra) = unplace(c);
                weekend.counts = Some(m);
                x.weekend_counts = extra;
            }
            op = Op::Batch(vec![op, Op::Weekend { id, weekend }]);
        }
        self.with_extra(id, op, x)
    }
    /// T-3542: an edit of three rows (high, medium, low) on a line of four or five rows sets all
    /// its high periods' rows (`set`: midday's and afternoon's from high's) with it.
    fn high_rows(&self, id: u32, set: impl FnOnce(&mut Extra)) -> Extra {
        let net = &self.w.net;
        let mut x = net.line_x[id as usize];
        if net.rows(id as usize) > ROWS_MIN { set(&mut x); }
        x
    }
    /// T-6267: `main`, with line `id`'s midday and afternoon rows set to `x` in the same edit only where that changes
    /// them. A flat batch keeps the mode switch visible to `TrackWorld::ahead`.
    fn with_extra(&self, id: u32, main: Op, x: Extra) -> Op {
        if self.w.net.line_x.get(id as usize) == Some(&x) { return main; }
        let mut ops = match main { Op::Batch(ops) => ops, op => vec![op] };
        ops.push(Op::Extra { id, x });
        Op::Batch(ops)
    }

    /// T-3521: a line's weekends: its percent, 1 where its counts are set by hand (else 0), then its
    /// whole trains at high, medium and low demand on weekends (the weekdays' where it runs those),
    /// whole-line counts as `set_train_counts` takes them. Empty for no line.
    pub fn line_weekend(&self, id: u32) -> Vec<f64> {
        let (net, l) = (&self.w.net, id as usize);
        if !net.line_ok(id) { return vec![] }
        let (Some(w), Some(Some(t))) = (net.line_weekend.get(l).copied(), net.line_trains.get(l).copied()) else { return vec![] };
        let c = self.w.weekend_places(l).map(|c| crate::track::params::unplace(c).0).unwrap_or(t);
        let h = if w.counts.is_some() { w.headways } else { [0; 3] };
        vec![w.share as f64, w.counts.is_some() as u8 as f64, c[0] as f64, c[1] as f64, c[2] as f64, h[0] as f64, h[1] as f64, h[2] as f64]
    }
    /// T-3521: a line's trains an hour on weekends, high, medium, low (`Network::line_tph_on`). Where the line's
    /// hours mix slots, each row reads its own rate across the slots it covers.
    pub fn line_tph_rest(&self, id: u32) -> Vec<f32> {
        let (net, l) = (&self.w.net, id as usize);
        if net.mix(l).is_none() {
            return (0..ROWS).map(|row| net.line_tph_on(l, WEEKEND, net.row_slot(l, row))).collect();
        }
        let svc = self.svc_geom(id);
        let trip = |x: usize| svc.map_or(0.0, |s| s.round_trip[x]);
        let fleet = self.w.svc.fleet_on(net, l, WEEKEND);
        let rest_in = |x: usize, k: usize| {
            let tph = net.line_tph_on(l, WEEKEND, x);
            fleet.as_ref().map_or(tph, |f| net.place_tph_in(l, x, k, tph, trip(x), f))
        };
        (0..ROWS).map(|row| {
            let mut best = f32::INFINITY;
            for x in net.slots().filter(|&x| net.place_in(l, x, row)) {
                best = best.min(rest_in(x, row));
            }
            if best.is_finite() { best } else { 0.0 }
        }).collect()
    }
    /// T-3521: run a line's weekends at `share` percent of its weekdays (10 to 200), its counts set by
    /// hand dropped. One undoable edit, charged for the trains it makes the line need (`cars_needed`).
    pub fn set_line_weekend_share(&mut self, id: u32, share: u32) -> u32 {
        if !self.w.net.line_ok(id) { return self.refuse(Issue::NoSuchLine { line: id }) }
        let weekend = weekend_share(share);
        if self.w.net.line_weekend[id as usize] == weekend { return 0; }
        self.run(Op::Weekend { id, weekend })
    }
    /// T-3742: nudge row `row` of line `id` (its rows in the day's order) `by` seconds later, earlier when negative,
    /// within half its headway (`TrackWorld::nudge_op`), on weekends when `weekend` (T-4510): one undoable service edit that buys nothing. 0 when it went
    /// ahead or there was nothing to move.
    pub fn nudge_row(&mut self, id: u32, row: u32, by: f64, weekend: bool) -> u32 {
        match self.w.nudge_op(id, row as usize, by, weekend) {
            Ok(Some(op)) => self.run(op),
            Ok(None) => 0,
            Err(e) => self.refuse(e),
        }
    }
    /// T-4597: move line `id`'s train of run `run` leaving at `dep` in its pattern (`line_trips`' fifth number) `by` seconds
    /// later, earlier when negative, as far as it and the trains timed with it may go (`TrackWorld::move_op`): one undoable
    /// service edit. Exact changes the daily list and can buy vehicles. 0 when it went ahead or there was nothing to move; 1 refused, by the edit (`issue_kinds`)
    /// or at a limit (`move_refusal` says why).
    pub fn move_train(&mut self, id: u32, run: u32, dep: f64, by: f64) -> u32 {
        let l = id as usize;
        if let Some(daily) = self.w.net.daily_of(l) {
            let Some(lat) = self.w.svc.lattice(&self.w.net, l) else {
                return self.refuse(Issue::LineSchedule { line: id });
            };
            let weekend = daily.has_weekend() && lat.row_at(dep) == WEEKEND;
            let from = (dep + lat.shift).rem_euclid(86400.0).round() as u32 % 86400;
            let to = (from as i64 + by.round() as i64).rem_euclid(86400) as u32;
            return self.move_daily_train(id, run, from, to, weekend);
        }
        match self.w.move_op(id, u8::try_from(run).unwrap_or(u8::MAX), dep, by) {
            Ok(Some(op)) => self.run(op),
            Ok(None) => self.noop(),
            Err(_) => {
                self.issues.clear();
                self.money_short = None;
                1
            }
        }
    }
    /// T-4558: turn line `id`'s auto-space on or off, one undoable service edit. 0 when it went ahead or nothing changes.
    pub fn set_line_autospace(&mut self, id: u32, on: bool) -> u32 {
        if !self.w.net.line_ok(id) { return self.refuse(Issue::NoSuchLine { line: id }) }
        if self.w.net.autospace(id as usize) == on { return 0; }
        self.run(Op::AutoSpace { id, on })
    }
    /// T-4558: whether line `id` has auto-space on.
    pub fn line_autospace(&self, id: u32) -> bool {
        self.w.net.autospace(id as usize)
    }
    /// T-5223: after turning auto-space on for line `id`, empty if it moved at least one train,
    /// else a reason code (`"noTrains"`, `"noShared"`, `"allFixed"`, `"packed"`, `"even"`).
    pub fn autospace_noop_reason(&self, id: u32) -> String {
        self.w.autospace_noop_reason(id).to_string()
    }
    /// T-4612: take every train the player moved on line `id` back to its pattern, as one undoable
    /// service edit (`TrackWorld::reset_moves_op`). 0 when it went ahead or there was nothing to reset.
    pub fn reset_moves(&mut self, id: u32) -> u32 {
        match self.w.reset_moves_op(id) {
            Some(op) => self.run(op),
            None => 0,
        }
    }
    /// T-4612: how many trains of line `id` the player moved, waiting ones included (what `reset_moves` takes back).
    pub fn line_move_count(&self, id: u32) -> u32 {
        self.w.moved_count(id) as u32
    }
    /// [lo <= 0, hi >= 0] in seconds from where the train is now; for each of those ends why it goes no further, as its place
    /// in `WHYS`, then the stop or line and the game time it names (NaN where it names none); then the other timed lines in
    /// line order. Empty for a train without a move range, including an exact departure.
    pub fn train_room(&self, id: u32, run: u32, dep: f64) -> Vec<f64> {
        let Ok(room) = self.w.move_room(id, u8::try_from(run).unwrap_or(u8::MAX), dep) else { return vec![] };
        let mut out = vec![room.lo, room.hi];
        for why in [room.lo_why, room.hi_why] {
            let (name, node, at) = why_parts(why, id);
            let place = WHYS.iter().position(|&w| w == name).expect("every reason is in WHYS");
            out.extend([place as f64, node.map_or(f64::NAN, f64::from), at.unwrap_or(f64::NAN)]);
        }
        out.extend(room.partner_lines().into_iter().filter(|&l| l != id).map(f64::from));
        out
    }
    /// T-4597: why `move_train` with these arguments is refused at a limit, as `issue_kinds` words a refusal, empty when it is
    /// not: `TrainMove:<why>:<limit>:<node>:<at>`, `limit` the seconds the train may be moved that way in all (from where its
    /// pattern puts it), and why no further: `Leaves` (its train has to leave stop `node` again at game time `at`), `Arrives` (the
    /// train that runs it gets to `node` only at `at`), `Close` (too close to its line's train leaving at `at`, or to line `node`'s
    /// train when a timed partner's neighbour is the limit, T-4915), `Gap` (under 90 s from the train of line `node` leaving a stop they share at `at`, which cannot move aside), `Far` (the furthest
    /// any train moves), `Midnight` (the move would leave its own local day), `NoTimetable` (its line runs no timetable of its own) or `NoTrain` (no such train); `node` and `at`
    /// empty where the reason has none.
    pub fn move_refusal(&self, id: u32, run: u32, dep: f64, by: f64) -> String {
        if self.line_daily_mode(id) { return String::new() }
        let Err(e) = self.w.move_op(id, u8::try_from(run).unwrap_or(u8::MAX), dep, by) else { return String::new() };
        let (why, node, at) = why_parts(e.why, id);
        let node = node.map_or_else(String::new, |n| n.to_string());
        let at = at.map_or_else(String::new, |t| t.to_string());
        format!("TrainMove:{why}:{}:{node}:{at}", e.limit)
    }
    /// T-4553: the pairs of trains of different lines the 90 s gap could not clear at the last `retime` (for diagnostics); 0 with the gap off.
    pub fn gap_pairs_left(&self) -> u32 {
        self.w.gap_left as u32
    }
    /// T-3742: each row of line `id`'s offset as its schedule shows it (`TrackWorld::row_nudge`), in the day's order:
    /// per row the offset (s), half its headway (the range either way, s; 0 where it runs nothing), 1 if held, the
    /// count of other lines timed with it, then their ids; on weekends when `weekend` (T-4510). Empty for a line a nudge cannot move.
    pub fn line_nudges(&self, id: u32, weekend: bool) -> Vec<f64> {
        let mut out = vec![];
        if !self.w.net.line_ok(id) { return out }
        for row in 0..self.w.net.row_slots(id as usize).len() {
            let Some((offset, half, held, others)) = self.w.row_nudge(id, row, weekend) else { return vec![] };
            out.extend([offset, half, held as u8 as f64, others.len() as f64]);
            out.extend(others.iter().map(|&o| o as f64));
        }
        out
    }
    /// T-3521: run every line's weekends at `share` percent of its weekdays, counts set by hand
    /// dropped (`set_line_weekend_share`), as one undoable edit. A hidden twin follows its line.
    pub fn set_weekend_share_all(&mut self, share: u32) -> u32 {
        let weekend = weekend_share(share);
        let net = &self.w.net;
        let ops: Vec<Op> = (0..net.line_count() as u32)
            .filter(|&l| net.line_ok(l) && net.line_weekend[l as usize] != weekend)
            .map(|id| Op::Weekend { id, weekend })
            .collect();
        if ops.is_empty() { return 0; }
        self.run(Op::Batch(ops))
    }

    /// T-625: the line's counts follow a headway in seconds per level (0 = no service): the
    /// fewest trains that keep it over the round trip, worked out again after every edit. Switching
    /// to headways keeps the trains the line has (T-752).
    /// T-3333: a line run on both pairs takes the whole line's headways, each pair running twice as
    /// long.
    pub fn set_auto_headway(&mut self, id: u32, high: u32, medium: u32, low: u32) -> u32 {
        if !self.w.net.line_ok(id) { return self.refuse(Issue::NoSuchLine { line: id }) }
        let auto = [high, medium, low];
        let svc = self.w.svc.lines.get(id as usize);
        let trip = svc.map_or([0.0; ROWS], |s| slots_to_rows(s.round_trip));
        let trains = match (self.w.net.line_auto[id as usize], self.w.net.line_trains[id as usize]) {
            (None, Some(t)) => t,
            (None, None) => svc.map_or([0; ROWS], |s| slots_to_rows(s.trains)),
            (_, old) => headway_counts(trip, auto, old),
        };
        let x = self.high_rows(id, |x| (x.auto, x.trains) = ([auto[0]; 2], [trains[0]; 2]));
        let op = self.with_extra(id, Op::AutoTrains { id, auto: Some(auto), trains: Some(trains) }, x);
        self.run(op)
    }

    /// T-625: back to counts set by hand, as they stand.
    pub fn clear_auto_headway(&mut self, id: u32) -> u32 {
        let Some(d) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        self.run(self.train_counts_op(id, &d, d.trains, d.x))
    }

    /// T-3542: the rows (3, 4 or 5) a line following the game's sets its trains in.
    pub fn game_periods(&self) -> u32 {
        self.w.net.rows_default as u32
    }
    /// T-3542: the rows line `id` sets its trains in (3, 4 or 5), 0 for no line.
    pub fn line_period_count(&self, id: u32) -> u32 {
        if self.w.net.line_ok(id) { self.w.net.rows(id as usize) as u32 } else { 0 }
    }
    /// T-3542: line `id`'s own rows, 0 where it follows the game's.
    pub fn line_periods_own(&self, id: u32) -> u32 {
        if self.w.net.line_ok(id) { self.w.net.line_rows[id as usize] as u32 } else { 0 }
    }
    /// T-3542: the slot serving each period (`Network::period_slot`), five numbers.
    pub fn period_slots(&self) -> Vec<u32> {
        self.w.net.period_slot().iter().map(|&s| s as u32).collect()
    }
    /// T-3542: set the rows (3 to 5) the lines following the game's set their trains in, as one
    /// undoable edit; rows joined take the most trains of them (`TrackWorld::rows_ops`).
    pub fn set_game_periods(&mut self, rows: u32) -> u32 {
        if !(ROWS_MIN..=ROWS_MAX).contains(&(rows as usize)) { return self.refuse(Issue::LineSchedule { line: u32::MAX }) }
        match self.w.rows_ops(None, rows as u8) { Some(op) => self.run(op), None => 0 }
    }
    /// T-3542: set line `id`'s own rows (3 to 5; 0 to follow the game's) as `set_game_periods`.
    pub fn set_line_periods(&mut self, id: u32, rows: u32) -> u32 {
        let net = &self.w.net;
        if !net.line_ok(id) { return self.refuse(Issue::NoSuchLine { line: id }) }
        if rows != 0 && !(ROWS_MIN..=ROWS_MAX).contains(&(rows as usize)) { return self.refuse(Issue::LineSchedule { line: id }) }
        match self.w.rows_ops(Some(id), rows as u8) { Some(op) => self.run(op), None => 0 }
    }
    /// T-3542: line `id`'s whole trains per row in the day's order (`line_period_count` of them; rush or
    /// morning first), whole-line counts as `set_train_counts` takes them. Empty for none.
    pub fn line_row_trains(&self, id: u32) -> Vec<u32> {
        let net = &self.w.net;
        let Some(t) = net.line_ok(id).then(|| net.trains_of(id as usize)).flatten() else { return vec![] };
        ROW_PLACES[net.rows(id as usize) - ROWS_MIN].iter().map(|&p| t[p]).collect()
    }
    /// T-3542: line `id`'s headways in seconds per row as `line_row_trains`, empty for a line set by
    /// count.
    pub fn line_row_headways(&self, id: u32) -> Vec<u32> {
        let net = &self.w.net;
        let Some(a) = net.line_ok(id).then(|| net.auto_of(id as usize)).flatten() else { return vec![] };
        ROW_PLACES[net.rows(id as usize) - ROWS_MIN].iter().map(|&p| a[p]).collect()
    }
    /// T-3542: set line `id`'s whole trains per row (`line_row_trains`'s order and count), as
    /// `set_train_counts` does for three rows: one undoable edit.
    pub fn set_line_row_trains(&mut self, id: u32, trains: Vec<u32>) -> u32 {
        let Some(d) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        let (net, l) = (&self.w.net, id as usize);
        let rows = ROW_PLACES[net.rows(l) - ROWS_MIN];
        if trains.len() != rows.len() { return self.refuse(Issue::LineSchedule { line: id }) }
        let mut p = net.trains_of(l).unwrap_or([0; 5]);
        for (&k, &n) in rows.iter().zip(&trains) { p[k] = n; }
        let (m, x) = unplace(p);
        self.run(self.train_counts_op(id, &d, Some(m), Extra { trains: x, ..d.x }))
    }
    /// T-3542: line `id`'s trains follow a headway in seconds per row (`line_row_trains`'s order and
    /// count; 0 no service), as `set_auto_headway` does for three rows.
    pub fn set_line_row_headways(&mut self, id: u32, headways: Vec<u32>) -> u32 {
        self.row_headways(id, headways, true)
    }
    /// T-4104: `set_line_row_headways` as part of the player's edit before it (a line's kind changed and its
    /// headways follow): that edit's undo takes it back and its redo makes it again (`TrackWorld::apply_off_history`).
    pub fn set_line_row_headways_with_edit(&mut self, id: u32, headways: Vec<u32>) -> u32 {
        self.row_headways(id, headways, false)
    }
    fn row_headways(&mut self, id: u32, headways: Vec<u32>, recorded: bool) -> u32 {
        let Some(d) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        let (net, l) = (&self.w.net, id as usize);
        let Some(a) = placed_headways(net.rows(l), net.auto_of(l).unwrap_or([0; 5]), &headways) else {
            return self.refuse(Issue::LineSchedule { line: id });
        };
        // the trains it starts from: those it has (a switch to headways keeps them, T-752), or a
        // headway line's for the new headways over its round trip
        let trains = match (net.auto_of(l), net.trains_of(l)) {
            (None, Some(t)) => t,
            (None, None) => self.w.svc.lines.get(l).map_or([0; 5], |s| net.places_most(l, s.trains)),
            (_, old) => {
                let trip = self.w.svc.lines.get(l).map_or([0.0; 5], |s| net.places_most(l, s.round_trip));
                headway_counts(trip, a, old)
            }
        };
        let ((am, ax), (tm, tx)) = (unplace(a), unplace(trains));
        let op = self.with_extra(id, Op::AutoTrains { id, auto: Some(am), trains: Some(tm) }, Extra { auto: ax, trains: tx, ..d.x });
        if recorded { self.run(op) } else { self.commit(op, EditMode::off_history(true)) }
    }
    /// T-3542: line `id`'s settled trains an hour in each of the five periods (its slot's), on
    /// weekdays.
    pub fn line_tph_by_period(&self, id: u32) -> Vec<f32> {
        let net = &self.w.net;
        if !net.line_ok(id) { return vec![] }
        let slots = net.period_slot();
        match net.line_tph.get(id as usize) {
            Some(t) => slots.iter().map(|&s| t[s]).collect(),
            None => vec![0.0; slots.len()],
        }
    }

    /// T-3542: line `id`'s trains an hour in each of the five periods as demand reads them
    /// (`Service::demand_tph`: in a period its hours share between rows, the rate of the mean
    /// headway its riders meet), weekdays.
    pub fn line_demand_tph(&self, id: u32) -> Vec<f32> {
        if !self.w.net.line_ok(id) { return vec![] }
        self.w.svc.demand_tph(&self.w.net, id as usize).to_vec()
    }
    /// T-3542: the hours the lines following the game's split their day at (`params::Cuts`: where
    /// the morning, midday, afternoon, evening and night start, local whole hours, the later ones
    /// past 24 where they reach past midnight).
    pub fn game_hours(&self) -> Vec<u32> {
        self.w.net.hours_default.iter().map(|&c| c as u32).collect()
    }
    /// T-3542: the hours line `id` splits its day at (its own, else the game's), empty for no line.
    pub fn line_hours(&self, id: u32) -> Vec<u32> {
        if !self.w.net.line_ok(id) { return vec![] }
        self.w.net.hours(id as usize).iter().map(|&c| c as u32).collect()
    }
    /// T-3542: line `id`'s own hours, empty where it follows the game's.
    pub fn line_hours_own(&self, id: u32) -> Vec<u32> {
        let net = &self.w.net;
        match net.line_x.get(id as usize).filter(|_| net.line_ok(id) && net.line_rows[id as usize] != 0).map(|x| x.hours) {
            Some(c) if c != [0; 5] => c.iter().map(|&c| c as u32).collect(),
            _ => vec![],
        }
    }
    /// T-3542: set the game's hours (five, as `game_hours`), one undoable edit. Refused unless
    /// every stretch is at least two hours (`params::cuts_ok`).
    pub fn set_game_hours(&mut self, cuts: Vec<u32>) -> u32 {
        match cuts_of(&cuts) {
            Some(c) if cuts_ok(c) => if c == self.w.net.hours_default { 0 } else { self.run(Op::Hours { line: None, cuts: c }) },
            _ => self.refuse(Issue::LineSchedule { line: u32::MAX }),
        }
    }
    /// T-3542: set line `id`'s own hours as `set_game_hours` (empty: the game's).
    pub fn set_line_hours(&mut self, id: u32, cuts: Vec<u32>) -> u32 {
        let net = &self.w.net;
        if !net.line_ok(id) { return self.refuse(Issue::NoSuchLine { line: id }) }
        let c = if cuts.is_empty() { Some([0; 5]) } else { cuts_of(&cuts).filter(|&c| cuts_ok(c)) };
        match c {
            Some(c) => if c == net.line_x[id as usize].hours { 0 } else { self.run(Op::Hours { line: Some(id), cuts: c }) },
            _ => self.refuse(Issue::LineSchedule { line: id }),
        }
    }
    /// T-3542: line `id`'s figures per row in the day's order (`line_period_count` rows), `ROW_FIGS_STRIDE`
    /// numbers each: round trip s, trains the service runs, capacity delay over the round trip s,
    /// trains an hour on weekdays, and on weekends, then the parts of that round trip waited at the last stop
    /// and at the first for faster trains, s (`LineSvc::end_waits`). A row over several slots (rush; a row of three
    /// in a game of five) shows the longest round trip and that trip's end waits, the most trains and delay, and the
    /// fewest trains an hour (its longest headway) of them. Empty for no line.
    pub fn line_rows(&self, id: u32) -> Vec<f64> {
        let (net, l) = (&self.w.net, id as usize);
        if !net.line_ok(id) { return vec![] }
        let svc = self.svc_geom(id);
        let placed = net.trains_of(l).unwrap_or([0; 5]);
        // T-4227: a slot its hours share between rows shares a weekend rate out by the weekend's
        // trains, as its weekend departures do
        let fleet = net.mix(l).and_then(|_| self.w.svc.fleet_on(net, l, WEEKEND));
        let rows = net.row_slots(l);
        let mut out = Vec::with_capacity(rows.len() * ROW_FIGS_STRIDE);
        for (k, slots) in rows {
            let most = |f: &dyn Fn(usize) -> f64| slots.iter().map(|&s| f(s)).fold(f64::NEG_INFINITY, f64::max).max(0.0);
            let least = |f: &dyn Fn(usize) -> f64| slots.iter().map(|&s| f(s)).fold(f64::INFINITY, f64::min);
            match svc {
                // (a slot its hours share with another row: its own trains, not the slot's fleet)
                Some(s) => out.extend([most(&|x| s.round_trip[x]), most(&|x| if net.mixed(l, x).is_some() { placed[k] as f64 } else { s.trains[x] as f64 }), most(&|x| s.delay[x])]),
                None => out.extend([0.0, placed[k] as f64, 0.0]),
            }
            // T-3542: in a slot its hours share between rows, the row's own rate there
            let trip = |x: usize| svc.map_or(0.0, |s| s.round_trip[x]);
            let tph = least(&|x| net.place_tph(l, x, k, net.line_tph[l][x], trip(x)) as f64);
            let rest = least(&|x| {
                let t = net.line_tph_on(l, WEEKEND, x);
                fleet.as_ref().map_or(t, |f| net.place_tph_in(l, x, k, t, trip(x), f)) as f64
            });
            out.extend([if tph.is_finite() { tph } else { 0.0 }, if rest.is_finite() { rest } else { 0.0 }]);
            let longest = slots.iter().copied().max_by(|&a, &b| trip(a).total_cmp(&trip(b)));
            out.extend(svc.zip(longest).map_or([0.0; 2], |(s, x)| s.end_waits(net, l, x)));
        }
        out
    }
    /// T-3542: line `id`'s weekends per row as `line_weekend` gives them for three: its percent, 1
    /// where its counts are set by hand, then its whole trains per row on weekends (whole-line counts)
    /// and the headways stepped to per row (seconds, 0 none), rows in the day's order.
    pub fn line_row_weekend(&self, id: u32) -> Vec<f64> {
        let (net, l) = (&self.w.net, id as usize);
        if !net.line_ok(id) { return vec![] }
        let (Some(w), Some(t)) = (net.line_weekend.get(l).copied(), net.trains_of(l)) else { return vec![] };
        let c = self.w.weekend_places(l).unwrap_or(t);
        let h = if w.counts.is_some() { places(w.headways, net.line_x[l].weekend_headways) } else { [0; 5] };
        let rows = ROW_PLACES[net.rows(l) - ROWS_MIN];
        let mut out = vec![w.share as f64, w.counts.is_some() as u8 as f64];
        out.extend(rows.iter().map(|&p| c[p] as f64));
        out.extend(rows.iter().map(|&p| h[p] as f64));
        out
    }
    /// The numbers full track took off line `id` (`LostRows`), rows in the day's order: weekdays, then weekends, trains
    /// positive, headways negative (seconds) and 0 none; last the percent its weekends followed, 0 none. Empty for a line
    /// that lost none.
    pub fn line_rows_lost(&self, id: u32) -> Vec<i32> {
        let (net, l) = (&self.w.net, id as usize);
        let Some(lost) = net.line_lost.get(&id).filter(|_| net.line_ok(id)) else { return vec![] };
        let rows = ROW_PLACES[net.rows(l) - ROWS_MIN];
        let unit = if net.auto_of(l).is_some() { -1 } else { 1 };
        rows.iter().map(|&k| unit * lost.week[k] as i32)
            .chain(rows.iter().map(|&k| lost.rest[k] as i32 - lost.head[k] as i32))
            .chain([lost.share as i32]).collect()
    }
    /// T-4149: `line_weekend` then `line_row_weekend` of each line in `ids`, each as its length and its numbers.
    pub fn line_weekends(&self, ids: &[u32]) -> Vec<f64> {
        let mut out = vec![];
        for &id in ids {
            for v in [self.line_weekend(id), self.line_row_weekend(id)] {
                out.push(v.len() as f64);
                out.extend(v);
            }
        }
        out
    }
    /// T-3542: set line `id`'s whole trains on weekends per row by hand (`line_period_count` of them,
    /// the day's order). Give headways in seconds per row (0 for a row run by count), or none to keep only the
    /// headways of rows whose count did not change. One undoable edit.
    pub fn set_line_row_weekend(&mut self, id: u32, counts: Vec<u32>, headways: Vec<u32>) -> u32 {
        let Some(d) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        let (net, l) = (&self.w.net, id as usize);
        let rows = ROW_PLACES[net.rows(l) - ROWS_MIN];
        if counts.len() != rows.len() || !(headways.is_empty() || headways.len() == rows.len()) { return self.refuse(Issue::LineSchedule { line: id }) }
        let now = self.w.weekend_places(l).or(net.trains_of(l)).unwrap_or([0; 5]);
        let was_h = places(d.weekend.headways, d.x.weekend_headways);
        let (mut c, mut h) = (now, if d.weekend.counts.is_some() { was_h } else { [0; 5] });
        let cur = self.w.weekend_auto(l);
        for (i, &p) in rows.iter().enumerate() {
            c[p] = counts[i];
            if headways.is_empty() {
                // a headway stepped to stays only at a row whose count did not change
                if c[p] != now[p] { h[p] = 0; }
            } else {
                h[p] = headways[i];
                // a row not stepped keeps the headway the weekends ran there
                if h[p] == 0 && c[p] > 0 { if let Some(a) = cur { h[p] = a[p]; } }
            }
        }
        let ((cm, mut cx), (hm, mut hx)) = (unplace(c), unplace(h));
        // (T-6267: the places none of its rows use, a line of three's midday and afternoon, keep what they hold, as the
        // weekdays' setters leave them)
        for k in 0..2 {
            if !rows.contains(&(ROWS + k)) { (cx[k], hx[k]) = (d.x.weekend_counts[k], d.x.weekend_headways[k]); }
        }
        let weekend = Weekend { counts: Some(cm), headways: hm, ..d.weekend };
        let x = Extra { weekend_counts: cx, weekend_headways: hx, ..d.x };
        if weekend == d.weekend && x == d.x { return 0; }
        let op = self.with_extra(id, Op::Weekend { id, weekend }, x);
        self.run(op)
    }

    /// The line's headways in seconds per level when its counts follow them, else empty (T-625).
    pub fn line_auto(&self, id: u32) -> Vec<f64> {
        let net = &self.w.net;
        if !net.line_ok(id) { return vec![]; }
        net.line_auto[id as usize].map_or(vec![], |a| a.iter().map(|&s| s as f64).collect())
    }

    // ---------------------------------------------------------------- exact daily trains (T-5116)

    /// T-5116: whether line `id` is in Exact daily train count mode.
    pub fn line_daily_mode(&self, id: u32) -> bool {
        self.w.net.line_ok(id) && self.w.net.daily_of(id as usize).is_some()
    }

    /// Maximum seconds, then per editable arrival: run, circuit stop, timetable row, scheduled seconds.
    pub fn line_stop_times(&self, id: u32) -> Vec<u32> {
        if !self.w.net.stop_times_allowed(id) { return vec![]; }
        let Some(ls) = self.svc_line(id) else { return vec![] };
        let runs = self.w.net.line_runs(id);
        let calls = (0..ls.live_runs()).flat_map(|r| ls.stop_times(r)
            .filter(move |v| RunStop::arrival(&runs[r], v.call.stop as usize).is_some())
            .flat_map(move |v| [r as u32, v.call.stop, v.row as u32, v.call.seconds]));
        std::iter::once(crate::track::daily::MAX_STOP_S).chain(calls).collect()
    }

    pub fn set_stop_time(&mut self, id: u32, run: u32, stop: u32, seconds: u32) -> u32 {
        let r = run as usize;
        let Some(ls) = self.svc_line(id).filter(|ls| self.w.net.stop_times_allowed(id)
            && r < ls.live_runs() && ls.stop_times(r).any(|v| v.call.stop == stop)) else {
            return self.refuse(Issue::LineSchedule { line: id });
        };
        let Some(arrival) = RunStop::arrival(&self.w.net.line_runs(id)[r], stop as usize) else {
            return self.refuse(Issue::LineSchedule { line: id });
        };
        let normal = ls.stand.dwell_s as u32;
        if !(normal..=crate::track::daily::MAX_STOP_S).contains(&seconds) {
            return self.refuse(Issue::LineSchedule { line: id });
        }
        let stop_s = (seconds > normal).then_some(seconds);
        if arrival.stop_s == stop_s { return self.noop(); }
        self.run(Op::StopTime { id, run: r, stop: stop as usize, stop_s })
    }

    /// T-5116: line `id`'s exact daily schedule for `weekend` (false = weekdays, true = weekends):
    /// `[is_daily, has_weekend, fleet_needed, n0, ...run0_secs, n1, ...run1_secs]`.
    /// When not in exact daily mode returns `[0]`.
    pub fn line_daily_deps(&self, id: u32, weekend: bool) -> Vec<f64> {
        let (net, l) = (&self.w.net, id as usize);
        if !net.line_ok(id) {
            return vec![0.0];
        }
        let Some(daily) = net.daily_of(l) else {
            return vec![0.0];
        };
        let row = if weekend { WEEKEND } else { WEEKDAYS };
        let lists = daily.deps_on(row);
        let fleet = self.w.svc.daily_fleet_most(net, l);
        let mut out = Vec::with_capacity(5 + lists[0].len() + lists[1].len());
        out.push(1.0);
        out.push(daily.has_weekend() as u8 as f64);
        out.push(fleet as f64);
        out.push(lists[0].len() as f64);
        out.extend(lists[0].iter().map(|&s| s as f64));
        out.push(lists[1].len() as f64);
        out.extend(lists[1].iter().map(|&s| s as f64));
        out
    }

    /// T-5116: switch line `id` into (`on = true`, its current departures as its trains can run them: T-7586) or out of
    /// (`on = false`, returning to period mode) Exact daily train count mode. One undoable edit.
    pub fn set_line_daily_mode(&mut self, id: u32, on: bool) -> u32 {
        let net = &self.w.net;
        let l = id as usize;
        if !net.line_ok(id) || !net.line_holds_track(id) {
            return self.refuse(Issue::NoSuchLine { line: id });
        }
        if !on {
            if net.daily_of(l).is_none() {
                return self.noop();
            }
            return self.run(Op::DailySchedule { id, daily: None });
        }
        if net.daily_of(l).is_some() {
            return self.noop();
        }
        let svc = &self.w.svc;
        let daily = match svc.lattice(net, l) {
            Some(lat) => {
                let mv = crate::track::moves::player(&svc.moves_of(l));
                let weekend = self.w.weekend_own().into_iter().find(|x| x.0 == l).map(|x| x.1);
                let trains = super::money::trains_needed(&self.w, l, weekend);
                let ls = &svc.lines[l];
                DailySchedule::from_lattice(&lat, &mv, ls.one_way, ls.is_loop(), trains, svc.exact_turn(net, l))
            }
            None => DailySchedule::default(),
        };
        let op = self.enter_daily_op(id, daily);
        self.run(op)
    }

    /// T-5116: set line `id` to `count` daily trains on `run` (run 0 alone on a one-way loop; `DailySchedule::set_count`),
    /// on weekends' own list when `weekend`. Switches the line into Exact daily mode if not already. One undoable edit.
    pub fn set_line_daily_count(&mut self, id: u32, run: u32, count: u32, weekend: bool) -> u32 {
        self.edit_daily_count(id, run, weekend, |d, row, sp| d.set_count(row, run as usize, count, sp))
    }

    /// T-7587: `by` more daily trains on `run` on line `id` (fewer when negative; `DailySchedule::step`), as `set_line_daily_count`.
    pub fn step_line_daily_count(&mut self, id: u32, run: u32, by: i32, weekend: bool) -> u32 {
        let result = self.edit_daily_count(id, run, weekend, |d, row, sp| d.step(row, run as usize, by, sp));
        if by > 0 && result == 0 && self.last_noop() {
            return self.refuse(Issue::DailyFull { line: id });
        }
        result
    }

    /// T-5116: add a single departure at local second `sec` (`0..86400`) on `run` (0 or 1) of exact
    /// daily line `id`. One undoable edit; buys cars if the peak fleet grows.
    pub fn add_daily_train(&mut self, id: u32, run: u32, sec: u32, weekend: bool) -> u32 {
        let (net, l) = (&self.w.net, id as usize);
        let Some(daily) = net.daily_of(l) else {
            return self.refuse(Issue::LineSchedule { line: id });
        };
        let one_way = self.w.svc.lines.get(l).is_some_and(|ls| ls.one_way);
        if run > 1 || (run == 1 && one_way) {
            return self.refuse(Issue::LineSchedule { line: id });
        }
        let sec = sec % 86400;
        let row = if weekend { WEEKEND } else { WEEKDAYS };
        if daily.deps_on(row)[run as usize].len() >= crate::track::daily::MAX_DAILY_DEPS {
            return self.refuse(Issue::DailyFull { line: id });
        }
        if daily.find(row, run as usize, sec).is_some() {
            return self.refuse(Issue::DailyTaken { line: id, sec });
        }
        let mut next = (**daily).clone();
        next.deps_on_mut(row)[run as usize].push(sec);
        next.normalize(one_way);
        self.run(Op::DailySchedule { id, daily: Some(std::rc::Rc::new(next)) })
    }

    /// T-5116: remove the departure at `sec` on `run` of exact daily line `id`.
    /// One undoable edit.
    pub fn remove_daily_train(&mut self, id: u32, run: u32, sec: u32, weekend: bool) -> u32 {
        let (net, l) = (&self.w.net, id as usize);
        let Some(daily) = net.daily_of(l) else {
            return self.refuse(Issue::LineSchedule { line: id });
        };
        if run > 1 {
            return self.refuse(Issue::LineSchedule { line: id });
        }
        let sec = sec % 86400;
        let row = if weekend { WEEKEND } else { WEEKDAYS };
        let Some(idx) = daily.find(row, run as usize, sec) else {
            return self.refuse(Issue::DailyGone { line: id });
        };
        let one_way = self.w.svc.lines.get(l).is_some_and(|ls| ls.one_way);
        let mut next = (**daily).clone();
        next.deps_on_mut(row)[run as usize].remove(idx);
        next.normalize(one_way);
        self.run(Op::DailySchedule { id, daily: Some(std::rc::Rc::new(next)) })
    }

    /// T-5116: move a departure on `run` of exact daily line `id` from `from_sec` to `to_sec`
    /// (`0..86400`). One undoable edit.
    pub fn move_daily_train(&mut self, id: u32, run: u32, from_sec: u32, to_sec: u32, weekend: bool) -> u32 {
        let next = match self.moved_daily(id, run, from_sec, to_sec, weekend) {
            Ok(next) => next,
            Err(issue) => return self.refuse(issue),
        };
        if from_sec % 86400 == to_sec % 86400 {
            return self.noop();
        }
        self.run(Op::DailySchedule { id, daily: Some(std::rc::Rc::new(next)) })
    }

    pub fn moved_daily_fleet(&self, id: u32, run: u32, from_sec: u32, to_sec: u32, weekend: bool) -> Vec<f64> {
        let Ok(next) = self.moved_daily(id, run, from_sec, to_sec, weekend) else { return vec![] };
        let (svc, net, l) = (&self.w.svc, &self.w.net, id as usize);
        vec![svc.daily_fleet_most_for(net, l, &next) as f64, svc.daily_fleet_most(net, l) as f64]
    }

    /// T-5116: set whether exact daily line `id`'s weekends run the same departures as weekdays
    /// (`same = true`) or a custom weekend list (`same = false`, initialized from weekdays).
    pub fn set_daily_weekend_same(&mut self, id: u32, same: bool) -> u32 {
        let (net, l) = (&self.w.net, id as usize);
        let Some(daily) = net.daily_of(l) else {
            return self.refuse(Issue::LineSchedule { line: id });
        };
        if same == !daily.has_weekend() {
            return self.noop();
        }
        let mut next = (**daily).clone();
        next.set_weekend_same(same);
        self.run(Op::DailySchedule { id, daily: Some(std::rc::Rc::new(next)) })
    }
}

impl TrackApi {
    fn moved_daily(&self, id: u32, run: u32, from_sec: u32, to_sec: u32, weekend: bool) -> Result<DailySchedule, Issue> {
        let l = id as usize;
        let daily = self.w.net.daily_of(l).filter(|_| run <= 1).ok_or(Issue::LineSchedule { line: id })?;
        let row = if weekend { WEEKEND } else { WEEKDAYS };
        let (from_sec, to_sec) = (from_sec % 86400, to_sec % 86400);
        let idx = daily.find(row, run as usize, from_sec).ok_or(Issue::DailyGone { line: id })?;
        if from_sec == to_sec {
            return Ok((**daily).clone());
        }
        if daily.find(row, run as usize, to_sec).is_some() {
            return Err(Issue::DailyTaken { line: id, sec: to_sec });
        }
        let one_way = self.w.svc.lines.get(l).is_some_and(|ls| ls.one_way);
        let mut next = (**daily).clone();
        next.deps_on_mut(row)[run as usize][idx] = to_sec;
        next.normalize(one_way);
        Ok(next)
    }

    fn edit_daily_count(&mut self, id: u32, run: u32, weekend: bool, change: impl Fn(&mut DailySchedule, usize, &Spacing)) -> u32 {
        let net = &self.w.net;
        let l = id as usize;
        if !net.line_ok(id) || !net.line_holds_track(id) {
            return self.refuse(Issue::NoSuchLine { line: id });
        }
        let ls = self.w.svc.lines.get(l).filter(|ls| ls.ok);
        let sp = Spacing {
            trip0: ls.map_or(600.0, |ls| ls.trip_len(0, MEDIUM)),
            one_way: self.w.svc.lines.get(l).is_some_and(|ls| ls.one_way),
            loop_meet: ls.and_then(|ls| ls.loop_meet_times(MEDIUM)),
        };
        if run > 1 || (run == 1 && sp.one_way) {
            return self.refuse(Issue::LineSchedule { line: id });
        }
        let was = net.daily_of(l);
        let mut next = was.map(|d| (**d).clone()).unwrap_or_default();
        change(&mut next, if weekend { WEEKEND } else { WEEKDAYS }, &sp);
        let op = match was {
            Some(d) if **d == next => return self.noop(),
            Some(_) => Op::DailySchedule { id, daily: Some(std::rc::Rc::new(next)) },
            None => self.enter_daily_op(id, next),
        };
        self.run(op)
    }

    /// T-5116: enter Exact daily mode in one undoable batch, clearing stored Simple-mode moves and
    /// auto-space so they cannot shift Exact departures (and are restored on undo).
    fn enter_daily_op(&self, id: u32, daily: DailySchedule) -> Op {
        let l = id as usize;
        let mut ops = vec![Op::DailySchedule { id, daily: Some(std::rc::Rc::new(daily)) }];
        if !self.w.net.stored_moves(l).is_empty() {
            ops.push(Op::MoveTrain { line: id, moves: vec![] });
        }
        if self.w.net.autospace(l) {
            ops.push(Op::AutoSpace { id, on: false });
        }
        if ops.len() == 1 { ops.pop().unwrap() } else { Op::Batch(ops) }
    }
}
