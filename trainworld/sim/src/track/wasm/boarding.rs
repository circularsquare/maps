//! Boarding account exports (T-164): riders, arrivals, transfers, holidays, per-hour loads and stepping.

use super::*;
use crate::track::service::hour_window;

#[wasm_bindgen]
impl TrackApi {
    /// Demand's riders for the boarding account (T-164), as `Boarding::set_riders` reads them:
    /// 5 busiest-hour factors, then per line its id, run 0 and run 1 stop counts `n0`, `n1`, and
    /// per period boardings then alightings at each of its `n0 + n1` route nodes. One kind of day's
    /// (T-260, T-262: 0 weekday, 1 Saturday, 2 Sunday; a train reads the day whose timetable it runs, `Boarding::trip_kind`, a platform the hour's, `Boarding::kind_at`).
    pub fn set_riders(&mut self, packed: Vec<f32>, day: u32) {
        self.boarding.set_riders_day(&packed, day as usize);
    }
    /// The riders coming to each platform (T-1255, `Boarding::set_arrivals_day`), after
    /// `set_riders` for the same kind of day: per line its id, run 0 and run 1 stop counts `n0`,
    /// `n1`, and per period the riders at each of its `n0 + n1` route nodes.
    pub fn set_arrivals(&mut self, packed: Vec<f32>, day: u32) {
        self.boarding.set_arrivals_day(&packed, day as usize);
    }
    /// Demand's transfers between platforms (T-554, `Boarding::set_transfers`): per pair the
    /// line, run, stop and station node at each end in travel order, then riders a day. Only
    /// the timing of drawn platform crowds reads them.
    pub fn set_transfers(&mut self, packed: Vec<f32>) {
        self.boarding.set_transfers(&packed);
    }
    /// Each line's days that run as the other kind (T-872, T-262, `Boarding::set_holidays`): per
    /// line its id, a count, then that many pairs of a local game day and its kind. Replaces the
    /// last list.
    pub fn set_line_holidays(&mut self, packed: Vec<f64>) {
        self.boarding.set_holidays(&packed);
    }
    /// T-3521: each line's days whose kind is not the week's (`params::row_of_day`), so its weekend
    /// trains (`LineData::weekend`) run on its country's weekends and public holidays: per line its
    /// id, a count, then that many pairs of a local game day and its kind (0 weekdays, 1 weekends),
    /// within `service::CAL_DAYS` of each other. Replaces the last list; a line left out follows the
    /// week. Its departures read it (`service::Cal`).
    pub fn set_line_rows(&mut self, packed: Vec<f64>) {
        let mut cal = vec![crate::track::service::Cal::NONE; self.w.net.line_count()];
        let mut i = 0;
        while i + 1 < packed.len() {
            let (id, n) = (packed[i] as usize, packed[i + 1] as usize);
            i += 2;
            let Some(days) = packed.get(i..i + 2 * n) else { break };
            i += 2 * n;
            let pairs: Vec<(i64, u8)> = days.chunks_exact(2).map(|d| (d[0] as i64, d[1] as u8)).collect();
            if id < cal.len() {
                cal[id] = crate::track::service::Cal::from_days(&pairs);
            }
        }
        self.w.svc.set_cal(cal, self.w.net.rest_solved || self.w.net.any_rest_holds());
    }
    /// A line's day in the boarding account for its panel (T-230, `Boarding::line_summary`), on
    /// a kind of day (T-260); empty before riders.
    pub fn line_account(&self, line: u32, day: u32) -> Vec<f64> {
        self.boarding.line_summary_day(&self.w.svc, line as usize, day as usize)
    }
    /// A line's day by period (T-477, T-491, `Boarding::line_periods`), on a kind of day.
    pub fn line_periods(&self, line: u32, day: u32) -> Vec<f64> {
        self.boarding.line_periods(&self.w.svc, line as usize, day as usize)
    }
    /// T-4149: `line_periods` worked out with nothing kept (`Boarding::line_periods_whole`), for `?patch=check`.
    pub fn line_periods_whole(&self, line: u32, day: u32) -> Vec<f64> {
        self.boarding.line_periods_whole(&self.w.svc, line as usize, day as usize)
    }
    /// A line's boardings and alighting shares for its run `run`'s train leaving at `departure` (`Boarding::line_alight`).
    pub fn line_alight(&self, line: u32, run: u8, departure: f64) -> Vec<f64> {
        self.boarding.line_alight(&self.w.net, &self.w.svc, line as usize, run as usize, departure)
    }
    /// Every line's day so far at game time `t` (T-293, `Boarding::today` has the layout).
    pub fn today(&self, t: f64) -> Vec<f64> {
        self.boarding.today(&self.w.net, &self.w.svc, t)
    }
    /// Every line's past 24 hours at game time `t` (T-446, `Boarding::past_day`).
    pub fn past_day(&self, t: f64) -> Vec<f64> {
        self.boarding.past_day(&self.w.net, &self.w.svc, t)
    }
    /// T-4149: `past_day` with no line's block kept from an earlier read (`Boarding::past_day_whole`), for `?patch=check`.
    pub fn past_day_whole(&self, t: f64) -> Vec<f64> {
        self.boarding.past_day_whole(&self.w.net, &self.w.svc, t)
    }
    /// Forget the riders (a game was loaded: its demand comes later).
    pub fn clear_riders(&mut self) {
        self.boarding.clear();
    }
    pub fn has_riders(&self) -> bool {
        self.boarding.has_riders()
    }
    /// The hour at `epoch` of the boarding account, lined up with `trips(epoch)`
    /// (`Boarding::hour` has the layout). Brings the account up to date first.
    pub fn boarding_hour(&mut self, epoch: f64) -> Vec<f32> {
        let (trips, vers) = self.trip_memo.get_mut().hour_with_versions(&self.w.net, &self.w.svc, epoch);
        self.boarding.hour_with(&self.w.net, &self.w.svc, epoch, trips, vers)
    }
    /// T-4456: `boarding_hour_kept` in one walk with nothing kept per line, for `?patch=check`.
    pub fn boarding_hour_whole(&self, epoch: f64) -> Vec<f32> {
        let (t0, t1) = hour_window(epoch);
        self.boarding.hour_whole(&self.w.net, &self.w.svc, epoch, &self.w.svc.trips(&self.w.net, t0, t1))
    }
    /// Work out at most `max_lines` out-of-date lines of the account; true if more remain. The
    /// clock worker steps through new riders this way between messages (T-164).
    pub fn boarding_step(&mut self, max_lines: u32) -> bool {
        self.boarding.ensure_some(&self.w.net, &self.w.svc, max_lines as usize)
    }
    /// T-4240: `boarding_hour`, bringing up to date only the accounts of lines whose service changed (an edit's,
    /// `Boarding::hour_kept`): a line out of date for new riders alone gives its last loads until `boarding_step`
    /// reaches it, so an edit's trips never wait for every line's account after new riders.
    pub fn boarding_hour_kept(&mut self, epoch: f64) -> Vec<f32> {
        let t0 = crate::clock::now_ms();
        let (trips, vers) = self.trip_memo.get_mut().hour_with_versions(&self.w.net, &self.w.svc, epoch);
        self.boarding.lap[0] = crate::clock::now_ms() - t0;
        self.boarding.hour_kept_with(&self.w.net, &self.w.svc, epoch, trips, vers)
    }
    /// T-4456: the laps of the last `boarding_hour_kept`, ms and counts as `boarding::LAP_NAMES` names them (DEV timing)
    pub fn boarding_lap(&self) -> Vec<f64> {
        self.boarding.lap.to_vec()
    }
    /// T-4240: `boarding_step` for the lines whose service changed since their account (an edit's), leaving those
    /// out of date for new riders alone; T-3550: only the kinds of day the hour starting at `epoch` and the next read
    /// (`Boarding::ensure_hours_some`), what the drawn loads wait for. True if more such accounts are left.
    pub fn boarding_step_hours(&mut self, max_lines: u32, epoch: f64) -> bool {
        self.boarding.ensure_hours_some(&self.w.net, &self.w.svc, max_lines as usize, &[epoch, epoch + 3600.0])
    }
    /// `Boarding::typical_step`, the whole days owed after a change; never part of an edit.
    pub fn boarding_typical_step(&mut self, slice_ms: f64) -> bool {
        self.boarding.typical_step(&self.w.net, &self.w.svc, slice_ms)
    }
    /// Lines whose account was worked out again since the last call.
    pub fn boarding_redone(&mut self) -> u32 {
        self.boarding.take_redone() as u32
    }
}
