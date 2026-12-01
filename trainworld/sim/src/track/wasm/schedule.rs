//! Line schedules: train counts, headways, weekends, periods, hours, nudges and train moves.

use super::*;
use crate::track::net::{DayFleet, Extra};

/// T-4149: every line's track limits (`Capacity::line_limits`), worked out once for the reads that share them while
/// the model stands still (`TrackWorld::weekend_counts_in`).
pub(super) type Limits = Option<Vec<[(f64, u32); crate::track::params::SLOTS]>>;

impl TrackApi {
    /// `line_weekend` with the track limits shared (`Limits`).
    pub(super) fn line_weekend_in(&self, id: u32, most: &mut Limits) -> Vec<f64> {
        let (net, l) = (&self.w.net, id as usize);
        if !net.line_ok(id) { return vec![] }
        let (Some(w), Some(Some(t))) = (net.line_weekend.get(l).copied(), net.line_trains.get(l).copied()) else { return vec![] };
        let k = if pairs_split(net, id) { 2 } else { 1 };
        let c = self.w.weekend_counts_in(l, most).map(|c| crate::track::params::unplace(c).0).unwrap_or(t);
        let h = if w.counts.is_some() { w.headways.map(|h| h / k) } else { [0; 3] };
        vec![w.share as f64, w.counts.is_some() as u8 as f64, (c[0] * k) as f64, (c[1] * k) as f64, (c[2] * k) as f64, h[0] as f64, h[1] as f64, h[2] as f64]
    }
    /// `line_row_weekend` with the track limits shared (`Limits`).
    pub(super) fn line_row_weekend_in(&self, id: u32, most: &mut Limits) -> Vec<f64> {
        let (net, l) = (&self.w.net, id as usize);
        if !net.line_ok(id) { return vec![] }
        let (Some(w), Some(t)) = (net.line_weekend.get(l).copied(), net.trains_of(l)) else { return vec![] };
        let k = if pairs_split(net, id) { 2 } else { 1 };
        let c = self.w.weekend_counts_in(l, most).unwrap_or(t);
        let h = if w.counts.is_some() { places(w.headways, net.line_x[l].weekend_headways).map(|h| h / k) } else { [0; 5] };
        let rows = ROW_PLACES[net.rows(l) - ROWS_MIN];
        let mut out = vec![w.share as f64, w.counts.is_some() as u8 as f64];
        out.extend(rows.iter().map(|&p| (c[p] * k) as f64));
        out.extend(rows.iter().map(|&p| h[p] as f64));
        out
    }
}

/// T-3542: the numbers `line_rows` gives per row (workers/clockClient.ts `rowFigsOf`).
const ROW_FIGS: usize = 5;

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
        self.train_counts(id, [high, medium, low], true)
    }
    /// T-3528: `set_train_counts` that stays off the undo and redo history, for the cap lowering a
    /// game load makes (the player never made that edit, so an undo must not take it back).
    pub fn set_train_counts_unrecorded(&mut self, id: u32, high: u32, medium: u32, low: u32) -> u32 {
        self.train_counts(id, [high, medium, low], false)
    }
    fn train_counts(&mut self, id: u32, counts: [u32; 3], recorded: bool) -> u32 {
        let Some(d) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        let [high, medium, low] = if pairs_split(&self.w.net, id) { counts.map(|x| x.div_ceil(2)) } else { counts };
        let op = if d.auto.is_some() { Op::AutoTrains { id, auto: None, trains: Some([high, medium, low]) } } else { Op::TrainCounts { id, trains: Some([high, medium, low]), tph: d.tph } };
        let op = self.high_rows(id, op, |x| x.trains = [high; 2]);
        // T-3646: an edit before it that is undone takes it back, and makes it again unless it set
        // this line (`TrackWorld::step`)
        if recorded { self.run(op) } else { self.run_off_history(op, true) }
    }
    /// T-3542: an edit of three rows (high, medium, low) on a line of four or five rows sets all
    /// its high periods' rows (`set`: midday's and afternoon's from high's) with it.
    fn high_rows(&self, id: u32, op: Op, set: impl FnOnce(&mut Extra)) -> Op {
        let net = &self.w.net;
        if !net.line_ok(id) || net.rows(id as usize) == ROWS_MIN { return op; }
        let mut x = net.line_x[id as usize];
        set(&mut x);
        if x == net.line_x[id as usize] { op } else { Op::Batch(vec![op, Op::Extra { id, x }]) }
    }

    /// T-3521: a line's weekends: its percent, 1 where its counts are set by hand (else 0), then its
    /// whole trains at high, medium and low demand on weekends (the weekdays' where it runs those),
    /// whole-line counts as `set_train_counts` takes them. Empty for no line.
    pub fn line_weekend(&self, id: u32) -> Vec<f64> {
        self.line_weekend_in(id, &mut None)
    }
    /// T-3521: a line's trains an hour at level `lev` (a row: high, medium, low) on kind of day
    /// `row` (0 weekdays, 1 weekends; `Network::line_tph_on`).
    pub fn line_tph_on(&self, id: u32, row: u32, lev: u32) -> f32 {
        if id as usize >= self.w.net.line_count() || lev as usize >= ROWS { return 0.0 }
        self.w.net.line_tph_on(id as usize, (row as usize).min(DAY_ROWS - 1), self.w.net.row_slot(id as usize, lev as usize))
    }
    /// T-3521: a line's trains an hour on weekends, high, medium, low (`line_tph_on`), with its hidden
    /// twin's for a line on both pairs, as its panel shows the weekdays' (T-3333). Where the line's
    /// hours mix slots, each row reads its own rate across the slots it covers (`line_rows_of`).
    pub fn line_tph_rest(&self, id: u32) -> Vec<f32> {
        let (net, l) = (&self.w.net, id as usize);
        let twin = net.twin_line(id);
        if net.mix(l).is_none() {
            return (0..ROWS).map(|row| net.line_tph_on(l, WEEKEND, net.row_slot(l, row)) + twin.map_or(0.0, |t| net.line_tph_on(t as usize, WEEKEND, net.row_slot(t as usize, row)))).collect();
        }
        let svc = self.svc_line(id);
        let trip = |x: usize| svc.map_or(0.0, |s| s.round_trip[x]);
        let rest_fleet = |m: usize| net.mix(m).and_then(|_| self.w.svc.fleet_on(net, m, WEEKEND));
        let fleets = (rest_fleet(l), twin.and_then(|t| rest_fleet(t as usize)));
        let rest_in = |m: usize, f: Option<&DayFleet>, x: usize, k: usize| {
            let tph = net.line_tph_on(m, WEEKEND, x);
            f.map_or(tph, |f| net.place_tph_in(m, x, k, tph, trip(x), f))
        };
        (0..ROWS).map(|row| {
            let mut best = f32::INFINITY;
            for x in net.slots().filter(|&x| net.place_in(l, x, row)) {
                let v = rest_in(l, fleets.0.as_ref(), x, row) + twin.map_or(0.0, |t| rest_in(t as usize, fleets.1.as_ref(), x, row));
                best = best.min(v);
            }
            if best.is_finite() { best } else { 0.0 }
        }).collect()
    }
    /// T-3521: run a line's weekends at `share` percent of its weekdays (10 to 200), its counts set by
    /// hand dropped. One undoable edit, charged for the trains it makes the line need (`cars_needed`).
    pub fn set_line_weekend_share(&mut self, id: u32, share: u32) -> u32 {
        if !self.w.net.line_ok(id) { return self.refuse(Issue::NoSuchLine { line: id }) }
        let weekend = Weekend { share: share.clamp(WEEKEND_SHARE_MIN, WEEKEND_SHARE_MAX) as u16, counts: None, headways: [0; 3] };
        if self.w.net.line_weekend[id as usize] == weekend { return 0; }
        self.run(Op::Weekend { id, weekend })
    }
    /// T-3521: set a line's whole trains at high, medium and low demand on weekends by hand (counts as
    /// `set_train_counts` takes them); its percent is kept for the panel. One undoable edit.
    pub fn set_line_weekend_counts(&mut self, id: u32, high: u32, medium: u32, low: u32) -> u32 {
        if !self.w.net.line_ok(id) { return self.refuse(Issue::NoSuchLine { line: id }) }
        let c = if pairs_split(&self.w.net, id) { [high, medium, low].map(|x| x.div_ceil(2)) } else { [high, medium, low] };
        let was = self.w.net.line_weekend[id as usize];
        // a headway stepped to stays only at a level whose count did not change
        let now = self.w.weekend_counts(id as usize).or(self.w.net.line_trains[id as usize]).unwrap_or([0; 3]);
        let headways = std::array::from_fn(|i| if c[i] == now[i] { was.headways[i] } else { 0 });
        let weekend = Weekend { counts: Some(c), headways, ..was };
        if was == weekend { return 0; }
        let op = self.high_rows(id, Op::Weekend { id, weekend }, |x| x.weekend_counts = [c[0]; 2]);
        self.run(op)
    }
    /// T-3557: set a headway line's weekend trains by hand as `set_line_weekend_counts`, and the
    /// headways in seconds they run (0 = a level run by count): the weekends then run that headway,
    /// as the weekdays' headway line does.
    pub fn set_line_weekend_headways(&mut self, id: u32, high: u32, medium: u32, low: u32, h_high: u32, h_medium: u32, h_low: u32) -> u32 {
        if !self.w.net.line_ok(id) { return self.refuse(Issue::NoSuchLine { line: id }) }
        let split = pairs_split(&self.w.net, id);
        let c = if split { [high, medium, low].map(|x| x.div_ceil(2)) } else { [high, medium, low] };
        let mut headways = if split { [h_high, h_medium, h_low].map(|h| h * 2) } else { [h_high, h_medium, h_low] };
        // a level not stepped keeps the headway the weekends ran there, or its trains would run
        // their own rate at it
        if let Some(cur) = self.w.weekend_auto(id as usize) {
            for i in 0..3 { if headways[i] == 0 && c[i] > 0 { headways[i] = cur[i]; } }
        }
        let was = self.w.net.line_weekend[id as usize];
        let weekend = Weekend { counts: Some(c), headways, ..was };
        if was == weekend { return 0; }
        let op = self.high_rows(id, Op::Weekend { id, weekend }, |x| (x.weekend_counts, x.weekend_headways) = ([c[0]; 2], [headways[0]; 2]));
        self.run(op)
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
    /// service edit that buys nothing. 0 when it went ahead or there was nothing to move; 1 refused, by the edit (`issue_kinds`)
    /// or at a limit (`move_refusal` says why).
    pub fn move_train(&mut self, id: u32, run: u32, dep: f64, by: f64) -> u32 {
        match self.w.move_op(id, u8::try_from(run).unwrap_or(u8::MAX), dep, by) {
            Ok(Some(op)) => self.run(op),
            Ok(None) => 0,
            Err(_) => {
                self.issues.clear();
                self.money_short = None;
                1
            }
        }
    }
    /// T-5002: `move_train` addressed by player line `id` and share index `share` (0 for the line itself, 1.. for its shares).
    pub fn move_train_share(&mut self, id: u32, share: u32, run: u32, dep: f64, by: f64) -> u32 {
        let Some(&slot) = self.w.net.line_shares(id).get(share as usize) else {
            self.issues.clear();
            self.money_short = None;
            return 1;
        };
        self.move_train(slot, run, dep, by)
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
    /// T-4612: take every train the player moved on line `id` (and its shares, T-5002) back to its pattern, as one undoable
    /// service edit (`TrackWorld::reset_moves_op`). 0 when it went ahead or there was nothing to reset.
    pub fn reset_moves(&mut self, id: u32) -> u32 {
        let mut ops: Vec<Op> = self.w.net.line_shares(id).into_iter().filter_map(|s| self.w.reset_moves_op(s)).collect();
        match ops.len() {
            0 => 0,
            1 => self.run(ops.pop().unwrap()),
            _ => self.run(Op::Batch(ops)),
        }
    }
    /// T-4612: how many trains of line `id` (and its shares, T-5002) the player moved, waiting ones included (what `reset_moves` takes back).
    pub fn line_move_count(&self, id: u32) -> u32 {
        self.w.net.line_shares(id).into_iter().map(|s| self.w.moved_count(s) as u32).sum()
    }
    /// T-4612: the lines whose trains move with the train of line `id` run `run` leaving at `dep` (`line_trips`' fifth number),
    /// by player line number: those `retime` timed directly with it on a weekday.
    pub fn train_partners(&self, id: u32, run: u32, dep: f64) -> Vec<u32> {
        let Ok(r) = self.w.move_range(id, u8::try_from(run).unwrap_or(u8::MAX), dep) else { return vec![] };
        let me = self.w.net.line_parent(id);
        let mut out: Vec<u32> = self.w.partner_lines(id, u8::try_from(run).unwrap_or(u8::MAX), dep, r)
            .into_iter()
            .map(|l| self.w.net.line_parent(l))
            .filter(|&l| l != me)
            .collect();
        out.sort_unstable();
        out.dedup();
        out
    }
    /// T-5002: `train_partners` addressed by player line `id` and share index `share`.
    pub fn train_partners_share(&self, id: u32, share: u32, run: u32, dep: f64) -> Vec<u32> {
        let Some(&slot) = self.w.net.line_shares(id).get(share as usize) else { return vec![] };
        self.train_partners(slot, run, dep)
    }
    /// T-4597: why `move_train` with these arguments is refused at a limit, as `issue_kinds` words a refusal, empty when it is
    /// not: `TrainMove:<why>:<limit>:<node>:<at>`, `limit` the seconds the train may be moved that way in all (from where its
    /// pattern puts it), and why no further: `Leaves` (its train has to leave stop `node` again at game time `at`), `Arrives` (the
    /// train that runs it gets to `node` only at `at`), `Close` (too close to its line's train leaving at `at`, or to line `node`'s
    /// train when a timed partner's neighbour is the limit, T-4915), `Gap` (under 90 s from the train of line `node` leaving a stop they share at `at`, which cannot move aside), `Far` (the furthest
    /// any train moves), `NoTimetable` (its line runs no timetable of its own) or `NoTrain` (no such train); `node` and `at`
    /// empty where the reason has none.
    pub fn move_refusal(&self, id: u32, run: u32, dep: f64, by: f64) -> String {
        use crate::track::move_train::Why;
        let Err(e) = self.w.move_op(id, u8::try_from(run).unwrap_or(u8::MAX), dep, by) else { return String::new() };
        let (why, node, at) = match e.why {
            Why::Leaves { node, at } => ("Leaves", node.to_string(), at.to_string()),
            Why::Arrives { node, at } => ("Arrives", node.to_string(), at.to_string()),
            Why::Close { line, at } => {
                let p = self.w.net.line_parent(line);
                let node = if p == self.w.net.line_parent(id) { String::new() } else { p.to_string() };
                ("Close", node, at.to_string())
            }
            Why::Gap { line, at } => ("Gap", self.w.net.line_parent(line).to_string(), at.to_string()),
            Why::Far => ("Far", String::new(), String::new()),
            Why::NoTimetable => ("NoTimetable", String::new(), String::new()),
            Why::NoTrain => ("NoTrain", String::new(), String::new()),
        };
        format!("TrainMove:{why}:{}:{node}:{at}", e.limit)
    }
    /// T-5002: `move_refusal` addressed by player line `id` and share index `share`.
    pub fn move_refusal_share(&self, id: u32, share: u32, run: u32, dep: f64, by: f64) -> String {
        let Some(&slot) = self.w.net.line_shares(id).get(share as usize) else { return "TrainMove:NoTrain:0::".into() };
        self.move_refusal(slot, run, dep, by)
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
        let weekend = Weekend { share: share.clamp(WEEKEND_SHARE_MIN, WEEKEND_SHARE_MAX) as u16, counts: None, headways: [0; 3] };
        let net = &self.w.net;
        let ops: Vec<Op> = (0..net.line_count() as u32)
            .filter(|&l| net.line_ok(l) && !net.is_twin(l) && net.line_weekend[l as usize] != weekend)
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
        let auto = if pairs_split(&self.w.net, id) { [high, medium, low].map(|h| h * 2) } else { [high, medium, low] };
        let svc = self.w.svc.lines.get(id as usize);
        let trip = svc.map_or([0.0; ROWS], |s| slots_to_rows(s.round_trip));
        let trains = match (self.w.net.line_auto[id as usize], self.w.net.line_trains[id as usize]) {
            (None, Some(t)) => t,
            (None, None) => svc.map_or([0; ROWS], |s| slots_to_rows(s.trains)),
            _ => std::array::from_fn(|lev| auto_trains(trip[lev], auto[lev])),
        };
        let op = self.high_rows(id, Op::AutoTrains { id, auto: Some(auto), trains: Some(trains) }, |x| (x.auto, x.trains) = ([auto[0]; 2], [trains[0]; 2]));
        self.run(op)
    }

    /// T-625: back to counts set by hand, as they stand.
    pub fn clear_auto_headway(&mut self, id: u32) -> u32 {
        let Some(d) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        self.run(Op::AutoTrains { id, auto: None, trains: d.trains })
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
        if !net.line_ok(id) || net.is_twin(id) { return self.refuse(Issue::NoSuchLine { line: id }) }
        if rows != 0 && !(ROWS_MIN..=ROWS_MAX).contains(&(rows as usize)) { return self.refuse(Issue::LineSchedule { line: id }) }
        match self.w.rows_ops(Some(id), rows as u8) { Some(op) => self.run(op), None => 0 }
    }
    /// T-3542: line `id`'s whole trains per row in the day's order (`line_period_count` of them; rush or
    /// morning first), whole-line counts as `set_train_counts` takes them. Empty for none.
    pub fn line_row_trains(&self, id: u32) -> Vec<u32> {
        let net = &self.w.net;
        let Some(t) = net.line_ok(id).then(|| net.trains_of(id as usize)).flatten() else { return vec![] };
        let k = if pairs_split(net, id) { 2 } else { 1 };
        ROW_PLACES[net.rows(id as usize) - ROWS_MIN].iter().map(|&p| t[p] * k).collect()
    }
    /// T-3542: line `id`'s headways in seconds per row as `line_row_trains`, empty for a line set by
    /// count.
    pub fn line_row_headways(&self, id: u32) -> Vec<u32> {
        let net = &self.w.net;
        let Some(a) = net.line_ok(id).then(|| net.auto_of(id as usize)).flatten() else { return vec![] };
        let k = if pairs_split(net, id) { 2 } else { 1 };
        ROW_PLACES[net.rows(id as usize) - ROWS_MIN].iter().map(|&p| a[p] / k).collect()
    }
    /// T-3542: set line `id`'s whole trains per row (`line_row_trains`'s order and count), as
    /// `set_train_counts` does for three rows: one undoable edit.
    pub fn set_line_row_trains(&mut self, id: u32, trains: Vec<u32>) -> u32 {
        let Some(d) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        let (net, l) = (&self.w.net, id as usize);
        let rows = ROW_PLACES[net.rows(l) - ROWS_MIN];
        if trains.len() != rows.len() { return self.refuse(Issue::LineSchedule { line: id }) }
        let split = pairs_split(net, id);
        let mut p = net.trains_of(l).unwrap_or([0; 5]);
        for (&k, &n) in rows.iter().zip(&trains) { p[k] = if split { n.div_ceil(2) } else { n }; }
        let (m, x) = unplace(p);
        let main = if d.auto.is_some() { Op::AutoTrains { id, auto: None, trains: Some(m) } } else { Op::TrainCounts { id, trains: Some(m), tph: d.tph } };
        self.run(Op::Batch(vec![main, Op::Extra { id, x: Extra { trains: x, ..d.x } }]))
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
        let rows = ROW_PLACES[net.rows(l) - ROWS_MIN];
        if headways.len() != rows.len() { return self.refuse(Issue::LineSchedule { line: id }) }
        let split = pairs_split(net, id);
        let mut a = net.auto_of(l).unwrap_or([0; 5]);
        for (&k, &h) in rows.iter().zip(&headways) { a[k] = if split { h * 2 } else { h }; }
        // the trains it starts from: those it has (a switch to headways keeps them, T-752), or a
        // headway line's for the new headways over its round trip
        let trains = match (net.auto_of(l), net.trains_of(l)) {
            (None, Some(t)) => t,
            (None, None) => self.w.svc.lines.get(l).map_or([0; 5], |s| net.places_most(l, s.trains)),
            _ => {
                let trip = self.w.svc.lines.get(l).map_or([0.0; 5], |s| net.places_most(l, s.round_trip));
                std::array::from_fn(|k| auto_trains(trip[k], a[k]))
            }
        };
        let ((am, ax), (tm, tx)) = (unplace(a), unplace(trains));
        let op = Op::Batch(vec![Op::AutoTrains { id, auto: Some(am), trains: Some(tm) }, Op::Extra { id, x: Extra { auto: ax, trains: tx, ..d.x } }]);
        if recorded { self.run(op) } else { self.run_off_history(op, true) }
    }
    /// T-3542: line `id`'s settled trains an hour in each of the five periods (its slot's), on
    /// weekdays, summed over its shares (T-5002).
    pub fn line_tph_by_period(&self, id: u32) -> Vec<f32> {
        let net = &self.w.net;
        if !net.line_ok(id) { return vec![] }
        let slots = net.period_slot();
        let mut out = vec![0.0_f32; slots.len()];
        for l in net.line_shares(id) {
            if let Some(t) = net.line_tph.get(l as usize) {
                for (o, &s) in out.iter_mut().zip(slots.iter()) { *o += t[s]; }
            }
        }
        out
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
        if !net.line_ok(id) || net.is_twin(id) { return self.refuse(Issue::NoSuchLine { line: id }) }
        let c = if cuts.is_empty() { Some([0; 5]) } else { cuts_of(&cuts).filter(|&c| cuts_ok(c)) };
        match c {
            Some(c) => if c == net.line_x[id as usize].hours { 0 } else { self.run(Op::Hours { line: Some(id), cuts: c }) },
            _ => self.refuse(Issue::LineSchedule { line: id }),
        }
    }
    /// T-3542: line `id`'s trains an hour in demand period `period` (0-4) on kind of day `row` (0
    /// weekdays, 1 weekends), its slot's (`line_tph_on`).
    pub fn line_tph_period_on(&self, id: u32, row: u32, period: u32) -> f32 {
        if id as usize >= self.w.net.line_count() { return 0.0 }
        self.w.net.line_tph_on(id as usize, (row as usize).min(DAY_ROWS - 1), self.w.net.period_slot()[(period as usize).min(4)])
    }
    /// T-3542: line `id`'s figures per row in the day's order (`line_period_count` rows), `ROW_FIGS`
    /// numbers each: round trip s, trains the service runs, capacity delay over the round trip s,
    /// trains an hour on weekdays, and on weekends. A row over several slots (rush; a row of three
    /// in a game of five) shows the longest round trip, the most trains and delay, and the fewest
    /// trains an hour (its longest headway) of them. A line on both pairs adds its hidden twin's
    /// trains and trains an hour to its own (T-5001). Empty for no line.
    pub fn line_rows(&self, id: u32) -> Vec<f64> {
        let mut out = self.line_rows_of(id);
        for t in self.w.net.line_shares(id).into_iter().skip(1) {
            let twin = self.line_rows_of(t);
            for (i, x) in out.iter_mut().enumerate() {
                // the trains and the weekdays' trains an hour; the weekends' already have the twin's (`line_tph_rest`)
                if matches!(i % ROW_FIGS, 1 | 3) { *x += twin.get(i).copied().unwrap_or(0.0); }
            }
        }
        out
    }
    /// `line_rows` of the line alone, a hidden twin's figures not added.
    fn line_rows_of(&self, id: u32) -> Vec<f64> {
        let (net, l) = (&self.w.net, id as usize);
        if !net.line_ok(id) { return vec![] }
        let svc = self.svc_line(l as u32);
        let twin = net.twin_line(id);
        let placed = net.trains_of(l).unwrap_or([0; 5]);
        // T-4227: a slot its hours share between rows shares a weekend rate out by the weekend's
        // trains, as its weekend departures do
        let rest_fleet = |m: usize| net.mix(m).and_then(|_| self.w.svc.fleet_on(net, m, WEEKEND));
        let fleets = (rest_fleet(l), twin.and_then(|t| rest_fleet(t as usize)));
        let mut out = vec![];
        for (k, slots) in net.row_slots(l) {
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
            let rest_in = |m: usize, f: Option<&DayFleet>, x: usize| {
                let tph = net.line_tph_on(m, WEEKEND, x);
                f.map_or(tph, |f| net.place_tph_in(m, x, k, tph, trip(x), f))
            };
            let rest = least(&|x| (rest_in(l, fleets.0.as_ref(), x) + twin.map_or(0.0, |t| rest_in(t as usize, fleets.1.as_ref(), x))) as f64);
            out.extend([if tph.is_finite() { tph } else { 0.0 }, if rest.is_finite() { rest } else { 0.0 }]);
        }
        out
    }
    /// T-3542: line `id`'s weekends per row as `line_weekend` gives them for three: its percent, 1
    /// where its counts are set by hand, then its whole trains per row on weekends (whole-line counts)
    /// and the headways stepped to per row (seconds, 0 none), rows in the day's order.
    pub fn line_row_weekend(&self, id: u32) -> Vec<f64> {
        self.line_row_weekend_in(id, &mut None)
    }
    /// T-4149: `line_weekend` then `line_row_weekend` of each line in `ids`, each as its length and its numbers. Each
    /// call alone works out every line's track limits (`Capacity::line_limits`, a pass over the whole network); here
    /// they are worked out once for all of them.
    pub fn line_weekends(&mut self, ids: &[u32]) -> Vec<f64> {
        // (T-4299: the limits of this model state, shared with the stamps and the fleets' needs)
        self.kept_now();
        let mut most = self.kept.take_limits();
        let mut out = vec![];
        for &id in ids {
            for v in [self.line_weekend_in(id, &mut most), self.line_row_weekend_in(id, &mut most)] {
                out.push(v.len() as f64);
                out.extend(v);
            }
        }
        self.kept.put_limits(most);
        out
    }
    /// T-3542: set line `id`'s whole trains on weekends per row by hand (`line_period_count` of them,
    /// the day's order), as `set_line_weekend_counts` does for three rows; `headways` per row in
    /// seconds (0 = a row run by count), as `set_line_weekend_headways`, or empty to keep only the
    /// headways of rows whose count did not change. One undoable edit.
    pub fn set_line_row_weekend(&mut self, id: u32, counts: Vec<u32>, headways: Vec<u32>) -> u32 {
        let Some(d) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        let (net, l) = (&self.w.net, id as usize);
        let rows = ROW_PLACES[net.rows(l) - ROWS_MIN];
        if counts.len() != rows.len() || !(headways.is_empty() || headways.len() == rows.len()) { return self.refuse(Issue::LineSchedule { line: id }) }
        let split = pairs_split(net, id);
        let now = self.w.weekend_places(l).or(net.trains_of(l)).unwrap_or([0; 5]);
        let was_h = places(d.weekend.headways, d.x.weekend_headways);
        let (mut c, mut h) = (now, if d.weekend.counts.is_some() { was_h } else { [0; 5] });
        let cur = self.w.weekend_auto(l);
        for (i, &p) in rows.iter().enumerate() {
            c[p] = if split { counts[i].div_ceil(2) } else { counts[i] };
            if headways.is_empty() {
                // a headway stepped to stays only at a row whose count did not change
                if c[p] != now[p] { h[p] = 0; }
            } else {
                h[p] = if split { headways[i] * 2 } else { headways[i] };
                // a row not stepped keeps the headway the weekends ran there (`set_line_weekend_headways`)
                if h[p] == 0 && c[p] > 0 { if let Some(a) = cur { h[p] = a[p]; } }
            }
        }
        let ((cm, cx), (hm, hx)) = (unplace(c), unplace(h));
        let weekend = Weekend { counts: Some(cm), headways: hm, ..d.weekend };
        let x = Extra { weekend_counts: cx, weekend_headways: hx, ..d.x };
        if weekend == d.weekend && x == d.x { return 0; }
        self.run(Op::Batch(vec![Op::Weekend { id, weekend }, Op::Extra { id, x }]))
    }

    /// The line's headways in seconds per level when its counts follow them, else empty (T-625). A line on both
    /// pairs gives the headway its two share (each pair runs twice as long; T-5001).
    pub fn line_auto(&self, id: u32) -> Vec<f64> {
        let net = &self.w.net;
        if !net.line_ok(id) { return vec![]; }
        let k = net.line_shares(id).len() as f64;
        net.line_auto[id as usize].map_or(vec![], |a| a.iter().map(|&s| s as f64 / k).collect())
    }

    // ---------------------------------------------------------------- exact daily trains (T-5116)

    /// T-5116: whether line `id` is in Exact daily train count mode.
    pub fn line_daily_mode(&self, id: u32) -> bool {
        self.w.net.line_ok(id) && self.w.net.daily_of(id as usize).is_some()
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
        let fleet = self.w.svc.lines.get(l).filter(|ls| ls.ok).map_or(0, |ls| {
            let trip_len = [ls.trip_len(net, id, 0, MEDIUM), ls.trip_len(net, id, 1, MEDIUM)];
            let wk = daily.fleet_needed(WEEKDAYS, trip_len, ls.one_way, ls.is_loop());
            let we = if daily.has_weekend() { daily.fleet_needed(WEEKEND, trip_len, ls.one_way, ls.is_loop()) } else { wk };
            wk.max(we)
        });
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

    /// T-5116: switch line `id` into (`on = true`, materializing its current departures) or out of
    /// (`on = false`, returning to period mode) Exact daily train count mode. One undoable edit.
    pub fn set_line_daily_mode(&mut self, id: u32, on: bool) -> u32 {
        let net = &self.w.net;
        let l = id as usize;
        if !net.line_ok(id) || net.line_twin_of(id) != crate::track::twin::Twin::None || net.is_bus(id) || net.is_ferry(id) {
            return self.refuse(Issue::NoSuchLine { line: id });
        }
        if !on {
            if net.daily_of(l).is_none() {
                return 0;
            }
            return self.run(Op::DailySchedule { id, daily: None });
        }
        if net.daily_of(l).is_some() {
            return 0;
        }
        let one_way = self.w.svc.lines.get(l).is_some_and(|ls| ls.one_way);
        let daily = match self.w.svc.lattice(net, l) {
            Some(lat) => {
                let mv = crate::track::moves::player(&self.w.svc.moves_of(l));
                crate::track::daily::DailySchedule::from_lattice(&lat, &mv, one_way)
            }
            None => crate::track::daily::DailySchedule::default(),
        };
        let op = self.enter_daily_op(id, daily);
        self.run(op)
    }

    /// T-5116: set line `id` to an exact count of `count` evenly spaced daily trains each way
    /// (run 0 alone on a one-way loop). Switches the line into Exact daily mode if not already.
    /// When `weekend` is true, sets the custom weekend list; otherwise sets weekdays. One undoable edit.
    pub fn set_line_daily_count(&mut self, id: u32, count: u32, weekend: bool) -> u32 {
        let net = &self.w.net;
        let l = id as usize;
        if !net.line_ok(id) || net.line_twin_of(id) != crate::track::twin::Twin::None || net.is_bus(id) || net.is_ferry(id) {
            return self.refuse(Issue::NoSuchLine { line: id });
        }
        let one_way = self.w.svc.lines.get(l).is_some_and(|ls| ls.one_way);
        let trip0 = self.w.svc.lines.get(l).filter(|ls| ls.ok).map_or(600.0, |ls| ls.trip_len(net, id, 0, MEDIUM));
        let spaced = crate::track::daily::DailySchedule::spaced(count, trip0, one_way);
        let was_daily = net.daily_of(l).is_some();
        let next = if weekend {
            let mut cur = net.daily_of(l).map(|d| (**d).clone()).unwrap_or_else(|| spaced.clone());
            cur.weekend = Some(spaced.deps);
            cur.normalize(one_way);
            cur
        } else {
            let mut cur = net.daily_of(l).map(|d| (**d).clone()).unwrap_or_default();
            cur.deps = spaced.deps;
            cur.normalize(one_way);
            cur
        };
        if net.daily_of(l).is_some_and(|d| **d == next) {
            return 0;
        }
        let op = if was_daily {
            Op::DailySchedule { id, daily: Some(std::rc::Rc::new(next)) }
        } else {
            self.enter_daily_op(id, next)
        };
        self.run(op)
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
        let cur_list = &daily.deps_on(row)[run as usize];
        if cur_list.len() >= crate::track::daily::MAX_DAILY_DEPS || cur_list.contains(&sec) {
            return self.refuse(Issue::LineSchedule { line: id });
        }
        let mut next = (**daily).clone();
        next.deps_on_mut(row)[run as usize].push(sec);
        next.normalize(one_way);
        self.run(Op::DailySchedule { id, daily: Some(std::rc::Rc::new(next)) })
    }

    /// T-5116: remove the departure nearest `sec` (within 2 s) on `run` of exact daily line `id`.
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
        let list = &daily.deps_on(row)[run as usize];
        let Some((idx, &found)) = list.iter().enumerate().min_by_key(|(_, &s)| {
            let d = (s as i64 - sec as i64).abs();
            d.min(86400 - d)
        }) else {
            return self.refuse(Issue::LineSchedule { line: id });
        };
        let diff = (found as i64 - sec as i64).abs();
        if diff.min(86400 - diff) > 2 {
            return self.refuse(Issue::LineSchedule { line: id });
        }
        let one_way = self.w.svc.lines.get(l).is_some_and(|ls| ls.one_way);
        let mut next = (**daily).clone();
        next.deps_on_mut(row)[run as usize].remove(idx);
        next.normalize(one_way);
        self.run(Op::DailySchedule { id, daily: Some(std::rc::Rc::new(next)) })
    }

    /// T-5116: move a departure on `run` of exact daily line `id` from `from_sec` to `to_sec`
    /// (`0..86400`). One undoable edit.
    pub fn move_daily_train(&mut self, id: u32, run: u32, from_sec: u32, to_sec: u32, weekend: bool) -> u32 {
        let (net, l) = (&self.w.net, id as usize);
        let Some(daily) = net.daily_of(l) else {
            return self.refuse(Issue::LineSchedule { line: id });
        };
        if run > 1 {
            return self.refuse(Issue::LineSchedule { line: id });
        }
        let (from_sec, to_sec) = (from_sec % 86400, to_sec % 86400);
        if from_sec == to_sec {
            return 0;
        }
        let row = if weekend { WEEKEND } else { WEEKDAYS };
        let list = &daily.deps_on(row)[run as usize];
        let Some((idx, &found)) = list.iter().enumerate().min_by_key(|(_, &s)| {
            let d = (s as i64 - from_sec as i64).abs();
            d.min(86400 - d)
        }) else {
            return self.refuse(Issue::LineSchedule { line: id });
        };
        let diff = (found as i64 - from_sec as i64).abs();
        if diff.min(86400 - diff) > 2 {
            return self.refuse(Issue::LineSchedule { line: id });
        }
        if list.iter().enumerate().any(|(i, &s)| i != idx && s == to_sec) {
            return self.refuse(Issue::LineSchedule { line: id });
        }
        let one_way = self.w.svc.lines.get(l).is_some_and(|ls| ls.one_way);
        let mut next = (**daily).clone();
        next.deps_on_mut(row)[run as usize][idx] = to_sec;
        next.normalize(one_way);
        self.run(Op::DailySchedule { id, daily: Some(std::rc::Rc::new(next)) })
    }

    /// T-5116: set whether exact daily line `id`'s weekends run the same departures as weekdays
    /// (`same = true`) or a custom weekend list (`same = false`, initialized from weekdays).
    pub fn set_daily_weekend_same(&mut self, id: u32, same: bool) -> u32 {
        let (net, l) = (&self.w.net, id as usize);
        let Some(daily) = net.daily_of(l) else {
            return self.refuse(Issue::LineSchedule { line: id });
        };
        if same == !daily.has_weekend() {
            return 0;
        }
        let mut next = (**daily).clone();
        next.weekend = if same { None } else { Some(next.deps.clone()) };
        self.run(Op::DailySchedule { id, daily: Some(std::rc::Rc::new(next)) })
    }
}

/// T-3333: line `l` runs on both pairs, so its stored counts and headways are one pair's.
fn pairs_split(net: &Network, l: u32) -> bool {
    net.line_twin_of(l) == (crate::track::twin::Twin::Parent { split: true })
}

impl TrackApi {
    /// T-5116: enter Exact daily mode in one undoable batch, clearing stored Simple-mode moves and
    /// auto-space so they cannot shift Exact departures (and are restored on undo).
    fn enter_daily_op(&self, id: u32, daily: crate::track::daily::DailySchedule) -> Op {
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
