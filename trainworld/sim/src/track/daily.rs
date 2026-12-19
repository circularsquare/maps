//! T-5116: Exact daily train count schedules (pairing with T-3346 Exact mode).
//!
//! A rail line in exact daily mode stores explicit sorted departure times (seconds from local
//! midnight, `0..86400`) per direction (`run 0`, `run 1`), optionally with a separate weekend list.
//! Slot and demand period rates are derived from the departures falling in each period, and the
//! physical fleet needed is the peak simultaneous active trains across the 24-hour cycle.

use super::moves::Move;
use super::params::*;
use super::service::{lattice_deps_local_moved, Cal, Dep, Lattice};

/// Maximum departures per direction per day (one per minute all day).
pub const MAX_DAILY_DEPS: usize = 1440;
const DAY_U: u32 = 86400;
const DAY_F: f64 = 86400.0;

/// Exact daily departure lists for a rail line, in local seconds (`0..86400`), sorted ascending
/// and deduplicated per run. `weekend: None` means weekends run `deps`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DailySchedule {
    pub deps: [Vec<u32>; 2],
    pub weekend: Option<[Vec<u32>; 2]>,
}

impl DailySchedule {
    /// Normalize all departure lists: wrap into `0..86400`, sort, deduplicate, cap at
    /// `MAX_DAILY_DEPS`, and clear run 1 on a one-way loop.
    pub fn normalize(&mut self, one_way: bool) {
        for r in 0..2 {
            if one_way && r == 1 {
                self.deps[r].clear();
            } else {
                norm_vec(&mut self.deps[r]);
            }
        }
        if let Some(w) = &mut self.weekend {
            for r in 0..2 {
                if one_way && r == 1 {
                    w[r].clear();
                } else {
                    norm_vec(&mut w[r]);
                }
            }
        }
    }

    /// Departure lists for kind of day `row` (`WEEKDAYS` or `WEEKEND`).
    pub fn deps_on(&self, row: usize) -> &[Vec<u32>; 2] {
        if row == WEEKEND {
            self.weekend.as_ref().unwrap_or(&self.deps)
        } else {
            &self.deps
        }
    }

    /// Mutable departure lists for kind of day `row`; if `row == WEEKEND` and `weekend` is `None`,
    /// initializes `weekend` from `deps` first.
    pub fn deps_on_mut(&mut self, row: usize) -> &mut [Vec<u32>; 2] {
        if row == WEEKEND {
            if self.weekend.is_none() {
                self.weekend = Some(self.deps.clone());
            }
            self.weekend.as_mut().unwrap()
        } else {
            &mut self.deps
        }
    }

    /// Whether weekends differ from weekdays.
    pub fn has_weekend(&self) -> bool {
        self.weekend.is_some()
    }

    /// Demand period index `0..5` that a departure at local second `sec` belongs to (by middle of
    /// run `sec + lead`, matching `Lattice::lead`).
    pub fn period_of(sec: u32, lead: f64) -> usize {
        let h = ((sec as f64 + lead).rem_euclid(DAY_F)) / 3600.0;
        for (q, &(a, b)) in PERIOD_HOURS.iter().enumerate() {
            if h >= a && h < b {
                return q;
            }
        }
        4
    }

    /// The slot a departure at local second `sec` runs in: its period's (`period_of`).
    pub fn slot_of(sec: u32, lead: f64, period_slot: &[usize; 5]) -> usize {
        period_slot[Self::period_of(sec, lead)]
    }

    /// Trains per hour in each of the 5 demand periods on kind of day `row`.
    pub fn period_tph(&self, row: usize, one_way: bool, lead: f64) -> [f32; 5] {
        let lists = self.deps_on(row);
        let live_runs = if one_way { 1 } else { 2 };
        let mut counts = [0u32; 5];
        for r in 0..live_runs {
            for &sec in &lists[r] {
                counts[Self::period_of(sec, lead)] += 1;
            }
        }
        std::array::from_fn(|q| {
            let hours = PERIOD_HOURS[q].1 - PERIOD_HOURS[q].0;
            if counts[q] == 0 || hours <= 0.0 {
                0.0
            } else {
                (counts[q] as f64 / (live_runs as f64 * hours)) as f32
            }
        })
    }

    /// Trains per hour in each slot (`SLOTS`) on kind of day `row`, aggregating the periods that
    /// map to each slot (`period_slot`).
    pub fn slot_tph(&self, row: usize, one_way: bool, lead: f64, period_slot: &[usize; 5]) -> [f32; SLOTS] {
        let lists = self.deps_on(row);
        let live_runs = if one_way { 1 } else { 2 };
        let mut counts = [0u32; SLOTS];
        let mut hours = [0.0f64; SLOTS];
        for (q, &s) in period_slot.iter().enumerate() {
            if s < SLOTS {
                hours[s] += PERIOD_HOURS[q].1 - PERIOD_HOURS[q].0;
            }
        }
        for r in 0..live_runs {
            for &sec in &lists[r] {
                let s = Self::slot_of(sec, lead, period_slot);
                if s < SLOTS {
                    counts[s] += 1;
                }
            }
        }
        std::array::from_fn(|s| {
            if counts[s] == 0 || hours[s] <= 0.0 {
                0.0
            } else {
                (counts[s] as f64 / (live_runs as f64 * hours[s])) as f32
            }
        })
    }

    /// Physical trains needed on kind of day `row` over a repeating 24-hour cycle.
    /// Tracks terminal inventory at both ends so trains must reach a terminal before departing from
    /// it; on unbalanced two-way schedules, unmatched trips are charged as deadheading back
    /// immediately after arrival so removing return trips cannot halve the fleet bought.
    /// `len(run, sec)`: the trip of a departure (or deadhead) of `run` at local second `sec`.
    pub fn fleet_needed(&self, row: usize, len: impl Fn(usize, u32) -> f64, one_way: bool, is_loop: bool) -> u32 {
        let lists = self.deps_on(row);
        let len = |r: usize, t: f64| len(r, t as u32).max(60.0);
        if one_way || is_loop {
            let n0 = lists[0].len();
            let n1 = if one_way { 0 } else { lists[1].len() };
            if n0 + n1 == 0 {
                return 0;
            }
            let mut in_transit = 0i32;
            let mut ev: Vec<(f64, i32)> = Vec::with_capacity((n0 + n1) * 2);
            for r in 0..if one_way { 1 } else { 2 } {
                for &sec in &lists[r] {
                    let t0 = sec as f64;
                    let end = t0 + len(r, t0);
                    in_transit += (end / DAY_F).floor() as i32;
                    ev.push((t0, -1));
                    ev.push((end.rem_euclid(DAY_F), 1));
                }
            }
            return (in_transit + min_terminal_stock(&mut ev)).max(1) as u32;
        }
        let n0 = lists[0].len();
        let n1 = lists[1].len();
        if n0 + n1 == 0 {
            return 0;
        }
        let mut deps0: Vec<f64> = lists[0].iter().map(|&s| s as f64).collect();
        let mut deps1: Vec<f64> = lists[1].iter().map(|&s| s as f64).collect();
        if n0 > n1 {
            let arr_b: Vec<f64> = deps0.iter().map(|&t| (t + len(0, t)).rem_euclid(DAY_F)).collect();
            deps1.extend(unmatched_arrivals(&arr_b, &deps1));
        } else if n1 > n0 {
            let arr_a: Vec<f64> = deps1.iter().map(|&t| (t + len(1, t)).rem_euclid(DAY_F)).collect();
            deps0.extend(unmatched_arrivals(&arr_a, &deps0));
        }
        let mut in_transit = 0i32;
        let mut ev_a: Vec<(f64, i32)> = Vec::with_capacity(deps0.len() + deps1.len());
        let mut ev_b: Vec<(f64, i32)> = Vec::with_capacity(deps0.len() + deps1.len());
        for &t0 in &deps0 {
            let end = t0 + len(0, t0);
            in_transit += (end / DAY_F).floor() as i32;
            ev_a.push((t0, -1));
            ev_b.push((end.rem_euclid(DAY_F), 1));
        }
        for &t0 in &deps1 {
            let end = t0 + len(1, t0);
            in_transit += (end / DAY_F).floor() as i32;
            ev_b.push((t0, -1));
            ev_a.push((end.rem_euclid(DAY_F), 1));
        }
        (in_transit + min_terminal_stock(&mut ev_a) + min_terminal_stock(&mut ev_b)).max(1) as u32
    }

    /// Evenly spaced daily trains (`count` departures per direction, or run 0 alone if `one_way`).
    /// Run 1 departures are offset by `trip0` (run 0 duration + turnaround, rounded up to 60 s)
    /// so the returning train can turn around cleanly, or half a headway at `loop_meet` for a
    /// two-way loop whose laps share same-direction track.
    pub fn spaced(count: u32, trip0: f64, one_way: bool, loop_meet: Option<[f64; 2]>) -> DailySchedule {
        let n = (count as usize).min(MAX_DAILY_DEPS);
        if n == 0 {
            return DailySchedule::default();
        }
        let run0: Vec<u32> = match n {
            1 => vec![8 * 3600],
            2 => vec![8 * 3600, 17 * 3600],
            3..=16 => {
                // 06:00 to 22:00 inclusive
                let start = 6 * 3600;
                let span = 16 * 3600;
                (0..n).map(|i| snap60(start + (i * span) / (n - 1))).collect()
            }
            17..=36 => {
                // 05:00 to 23:00 inclusive
                let start = 5 * 3600;
                let span = 18 * 3600;
                (0..n).map(|i| snap60(start + (i * span) / (n - 1))).collect()
            }
            _ => {
                // Across full 24h
                (0..n).map(|i| snap60((i * DAY_U as usize) / n)).collect()
            }
        };
        let off = if let Some(meet) = loop_meet {
            let h = if run0.len() >= 2 { (run0[1] - run0[0]) as f64 } else { DAY_F };
            snap60(super::service::loop_meet_offset(meet, h).round() as usize)
        } else {
            ((trip0.max(600.0) / 60.0).ceil() as u32) * 60
        };
        let run1: Vec<u32> = if one_way {
            vec![]
        } else {
            run0.iter().map(|&t| (t + off) % DAY_U).collect()
        };
        let mut out = DailySchedule { deps: [run0, run1], weekend: None };
        out.normalize(one_way);
        out
    }

    /// Materialize a line's current timetable (`lat`, with player moves `mv`) into exact daily
    /// departure lists (snapped to 15 s).
    pub fn from_lattice(lat: &Lattice, mv: &[Move], one_way: bool) -> DailySchedule {
        let sample = |row: usize| -> [Vec<u32>; 2] {
            let day = super::timing::DAY_REF;
            let l = Lattice { cal: Cal::all(day, row), ..lat.clone() };
            let a = day as f64 * DAY_F;
            let b = a + DAY_F;
            let mut out = [vec![], vec![]];
            let mut buf: Vec<Dep> = vec![];
            for r in 0..if one_way { 1 } else { 2 } {
                buf.clear();
                lattice_deps_local_moved(&l, mv, r, a, b, &mut buf);
                out[r] = buf
                    .iter()
                    .map(|&(d, ..)| {
                        let s = (d - a).rem_euclid(DAY_F);
                        (((s / 15.0).round() as u32) * 15) % DAY_U
                    })
                    .collect();
            }
            out
        };
        let deps = sample(WEEKDAYS);
        let weekend = if lat.rest_on {
            let w = sample(WEEKEND);
            (w != deps).then_some(w)
        } else {
            None
        };
        let mut out = DailySchedule { deps, weekend };
        out.normalize(one_way);
        out
    }

    /// Deterministic hash words for cache/timing keys.
    pub fn words(&self, out: &mut Vec<u64>) {
        out.push(0xDA11_0001);
        for r in 0..2 {
            out.push(self.deps[r].len() as u64);
            for &s in &self.deps[r] {
                out.push(s as u64);
            }
        }
        if let Some(w) = &self.weekend {
            out.push(0xDA11_0002);
            for r in 0..2 {
                out.push(w[r].len() as u64);
                for &s in &w[r] {
                    out.push(s as u64);
                }
            }
        }
    }
}

fn snap60(s: usize) -> u32 {
    (((s + 30) / 60) * 60) as u32 % DAY_U
}

/// Minimum trains parked at a terminal at midnight so inventory never goes negative over `[0, 86400)`.
/// Arrivals (`+1`) sort before departures (`-1`) at the same timestamp so a train finishing at `t`
/// can immediately take a departure at `t`.
fn min_terminal_stock(ev: &mut [(f64, i32)]) -> i32 {
    ev.sort_by(|a, b| a.0.total_cmp(&b.0).then(b.1.cmp(&a.1)));
    let (mut cur, mut min) = (0i32, 0i32);
    for &(_, d) in ev.iter() {
        cur += d;
        if cur < min {
            min = cur;
        }
    }
    -min
}

/// Given `arrivals` at a terminal (`arrivals.len() > departures.len()`), greedily match each
/// departure to the latest unmatched arrival at or before it (wrapping modulo 24 h), and return
/// the unmatched arrival times that must deadhead back.
fn unmatched_arrivals(arrivals: &[f64], departures: &[f64]) -> Vec<f64> {
    let mut avail: Vec<f64> = arrivals.to_vec();
    avail.sort_by(|a, b| a.total_cmp(b));
    let mut deps: Vec<f64> = departures.to_vec();
    deps.sort_by(|a, b| a.total_cmp(b));
    let mut used = vec![false; avail.len()];
    for d in deps {
        let pos = avail.partition_point(|&a| a <= d);
        let pick = (0..pos).rev().find(|&i| !used[i]).or_else(|| (pos..avail.len()).rev().find(|&i| !used[i]));
        if let Some(i) = pick {
            used[i] = true;
        }
    }
    avail.into_iter().enumerate().filter_map(|(i, a)| (!used[i]).then_some(a)).collect()
}

fn norm_vec(v: &mut Vec<u32>) {
    for x in v.iter_mut() {
        *x %= DAY_U;
    }
    v.sort_unstable();
    v.dedup();
    if v.len() > MAX_DAILY_DEPS {
        v.truncate(MAX_DAILY_DEPS);
    }
}

#[cfg(test)]
mod tests {
    use crate::track::tests::{edge, node, station, world};
    use crate::track::wasm::TrackApi;

    fn test_api() -> (TrackApi, u32) {
        let mut w = world();
        let a = node(&mut w, 0.0, 0.0, 0);
        let b = node(&mut w, 10000.0, 0.0, 0);
        edge(&mut w, a, b, &[], 0).unwrap();
        station(&mut w, a, 200);
        station(&mut w, b, 200);
        let mut api = TrackApi::new(-73.985, 40.758, true);
        api.set_auto_crossovers(false);
        api.set_cash(1e9);
        api.w = w;
        let l = api.new_line_id();
        assert_eq!(api.set_line_with_trains(l, &[a, b], 2, 1, 0, 30.0, 180.0, 0, 0, "L".into()), 0);
        assert_eq!(api.construct_all(), 0);
        (api, l)
    }

    #[test]
    fn exact_daily_count_places_and_nudges_freely() {
        let (mut api, l) = test_api();
        assert!(!api.line_daily_mode(l));
        // Set exact count of 2 trains/day each way
        assert_eq!(api.set_line_daily_count(l, 2, false), 0);
        assert!(api.line_daily_mode(l));
        let deps = api.line_daily_deps(l, false);
        assert_eq!(deps[0], 1.0, "in exact daily mode");
        assert_eq!(deps[1], 0.0, "weekends same as weekdays");
        assert_eq!(deps[2], 1.0, "1 physical train needed for 2 widely spaced round trips");
        assert_eq!(deps[3], 2.0, "2 outbound departures");
        let t0 = deps[4] as u32;
        let t1 = deps[5] as u32;
        assert_eq!((t0, t1), (8 * 3600, 17 * 3600));
        // Demand sees service in morning (08:00) and afternoon (17:00), 0 in midday/evening/night
        let dem = api.line_demand_tph(l);
        assert!(dem[0] > 0.0 && dem[2] > 0.0, "morning and afternoon have service: {dem:?}");
        assert_eq!((dem[1], dem[3], dem[4]), (0.0, 0.0, 0.0), "other periods have 0: {dem:?}");
        // Nudge the 08:00 train freely by +2 hours (way beyond simple mode's MAX_MOVE_S)
        assert_eq!(api.move_daily_train(l, 0, t0, t0 + 7200, false), 0);
        let after = api.line_daily_deps(l, false);
        assert_eq!(after[4] as u32, 10 * 3600);
        // Add a 3rd outbound train at 07:30 and remove it
        assert_eq!(api.add_daily_train(l, 0, 7 * 3600 + 1800, false), 0);
        assert_eq!(api.line_daily_deps(l, false)[3], 3.0);
        assert_eq!(api.remove_daily_train(l, 0, 7 * 3600 + 1800, false), 0);
        assert_eq!(api.line_daily_deps(l, false)[3], 2.0);
        // Undo brings it back
        assert_eq!(api.undo(), 0);
        assert_eq!(api.line_daily_deps(l, false)[3], 3.0);
    }

    #[test]
    fn exact_daily_save_roundtrip_and_fleet() {
        let (mut api, l) = test_api();
        // Two simultaneous departures at 08:00 and 08:01 need 2 trains
        assert_eq!(api.set_line_daily_count(l, 1, false), 0);
        assert_eq!(api.line_daily_deps(l, false)[2], 1.0, "1 train for 1 round trip");
        assert_eq!(api.add_daily_train(l, 0, 8 * 3600 + 60, false), 0);
        assert_eq!(api.line_daily_deps(l, false)[2], 2.0, "2 trains when two overlap");
        // Custom weekend schedule
        assert_eq!(api.set_daily_weekend_same(l, false), 0);
        assert_eq!(api.set_line_daily_count(l, 3, true), 0);
        assert_eq!(api.line_daily_deps(l, true)[1], 1.0, "has custom weekend");
        assert_eq!(api.line_daily_deps(l, true)[3], 3.0, "3 weekend outbound trains");
        // Save and reload
        let bytes = api.save();
        assert!(bytes.windows(4).any(|w| w == b"LEX1"), "LEX1 block written");
        let mut api2 = TrackApi::new(-73.985, 40.758, true);
        assert!(api2.load(&bytes));
        assert!(api2.line_daily_mode(l));
        assert_eq!(api2.line_daily_deps(l, false), api.line_daily_deps(l, false));
        assert_eq!(api2.line_daily_deps(l, true), api.line_daily_deps(l, true));
        assert_eq!(api2.save(), bytes, "save roundtrips byte-for-byte");
        // Returning to Simple mode drops LEX1
        assert_eq!(api2.set_line_daily_mode(l, false), 0);
        assert!(!api2.line_daily_mode(l));
        assert!(!api2.save().windows(4).any(|w| w == b"LEX1"), "no LEX1 when no line is in daily mode");
    }

    #[test]
    fn exact_daily_ignores_gap_pass_and_clears_simple_moves() {
        let mut w = world();
        let a = node(&mut w, 0.0, 0.0, 0);
        let b = node(&mut w, 10000.0, 0.0, 0);
        edge(&mut w, a, b, &[], 0).unwrap();
        station(&mut w, a, 200);
        station(&mut w, b, 200);
        let mut api = TrackApi::new(-73.985, 40.758, true);
        api.set_auto_crossovers(false);
        api.set_cash(1e9);
        api.w = w;
        let l1 = api.new_line_id();
        let l2 = api.new_line_id();
        assert_eq!(api.set_line_with_trains(l1, &[a, b], 2, 1, 0, 30.0, 180.0, 0, 0, "L1".into()), 0);
        assert_eq!(api.set_line_with_trains(l2, &[a, b], 2, 1, 0, 30.0, 180.0, 0, 0, "L2".into()), 0);
        assert_eq!(api.construct_all(), 0);
        // Turn on auto-space and make a player move on l1 in Simple mode
        assert_eq!(api.set_line_autospace(l1, true), 0);
        assert!(api.line_autospace(l1));
        let first_at = api
            .w
            .svc
            .line_trips(&api.w.net, l1 as usize, 0.0, 86400.0)
            .into_iter()
            .find(|t| t.run == 0)
            .expect("at least one run-0 trip")
            .dep;
        assert_eq!(api.move_train(l1, 0, first_at, 30.0), 0);
        assert!(api.line_move_count(l1) > 0);
        // Switching to Exact clears stored moves and auto-space (no double-apply), and gap pass never moves l1
        assert_eq!(api.set_line_daily_mode(l1, true), 0);
        assert_eq!(api.line_move_count(l1), 0);
        assert!(!api.line_autospace(l1));
        assert!(api.w.svc.moves_of(l1 as usize).is_empty(), "gap pass must not move Exact trains");
        // Set l1 to exact 08:00 matching a shared-track neighbour; l1 stays at 08:00 unmoved
        assert_eq!(api.set_line_daily_count(l1, 1, false), 0);
        assert!(api.w.svc.moves_of(l1 as usize).is_empty());
        // Undo back to Simple restores stored moves and auto-space
        assert_eq!(api.undo(), 0);
        assert_eq!(api.undo(), 0);
        assert!(!api.line_daily_mode(l1));
        assert!(api.line_autospace(l1));
        assert!(api.line_move_count(l1) > 0);
    }

    #[test]
    fn exact_daily_weekend_cost_and_undo_delete() {
        let mut w = world();
        let a = node(&mut w, 0.0, 0.0, 0);
        let b = node(&mut w, 10000.0, 0.0, 0);
        edge(&mut w, a, b, &[], 0).unwrap();
        station(&mut w, a, 200);
        station(&mut w, b, 200);
        let mut api = TrackApi::new(-73.985, 40.758, true);
        api.set_cash(1e9);
        api.w = w;
        let l = api.new_line_id();
        let l2 = api.new_line_id();
        assert_eq!(api.set_line_with_trains(l, &[a, b], 2, 1, 0, 30.0, 180.0, 0, 0, "L".into()), 0);
        assert_eq!(api.set_line_with_trains(l2, &[a, b], 2, 1, 0, 30.0, 180.0, 0, 0, "L2".into()), 0);
        // Give both lines a Simple weekend setting (50%), then switch l to Exact (1 train/day, Same as weekdays)
        assert_eq!(api.set_line_weekend_share(l, 50), 0);
        assert_eq!(api.set_line_weekend_share(l2, 50), 0);
        assert!(api.w.net.rest_solved);
        assert_eq!(api.set_line_daily_count(l, 1, false), 0);
        // Even with l2 keeping rest_solved true, l's weekend slot rates must match its Exact weekday rates
        assert!(api.w.net.rest_solved);
        for s in 0..crate::track::params::SLOTS {
            assert_eq!(
                api.w.net.line_tph_on(l as usize, crate::track::params::WEEKEND, s),
                api.w.net.line_tph_on(l as usize, crate::track::params::WEEKDAYS, s),
                "weekend slot {s} rate must match weekday rate"
            );
        }
        // Delete the line and undo: Exact timetable must survive intact
        let before = api.line_daily_deps(l, false);
        assert_eq!(api.remove_line(l), 0);
        assert!(!api.line_daily_mode(l));
        assert_eq!(api.undo(), 0);
        assert!(api.line_daily_mode(l));
        assert_eq!(api.line_daily_deps(l, false), before);
        // Train count in svc stays synced after undo
        let expected_fleet = before[2] as u32;
        assert!(api.w.svc.lines[l as usize].trains.iter().any(|&t| t == expected_fleet));
    }

    #[test]
    fn exact_daily_fleet_tracks_terminals_and_unbalanced_deadheads() {
        use super::DailySchedule;
        let len = |_: usize, _: u32| 1800.0; // 30 min each way -> 60 min round trip
        // Balanced: 08:00 & 10:00 out, 18:00 & 18:30 back -> both leave A before either returns -> 2 trains
        let d = DailySchedule { deps: [vec![8 * 3600, 10 * 3600], vec![18 * 3600, 18 * 3600 + 1800]], weekend: None };
        assert_eq!(d.fleet_needed(0, len, false, false), 2);
        // Unbalanced: 08:00 & 08:40 out, no return -> 08:00 deadhead gets back at 09:00 (after 08:40) -> 2 trains
        let d2 = DailySchedule { deps: [vec![8 * 3600, 8 * 3600 + 2400], vec![]], weekend: None };
        assert_eq!(d2.fleet_needed(0, len, false, false), 2);
        // Unbalanced: 08:00 & 10:00 out, no return -> 08:00 deadhead gets back at 09:00 (before 10:00) -> 1 train
        let d3 = DailySchedule { deps: [vec![8 * 3600, 10 * 3600], vec![]], weekend: None };
        assert_eq!(d3.fleet_needed(0, len, false, false), 1);
        // Unbalanced: 10 outbound trips every 30 min, 0 returns -> needs 2 trains (matching 60 min round trip)
        let d4 = DailySchedule { deps: [(0..10).map(|i| 8 * 3600 + i * 1800).collect(), vec![]], weekend: None };
        assert_eq!(d4.fleet_needed(0, len, false, false), 2);
        // Two-way circle running one direction only: returns to the same terminal, no deadhead lap back
        assert_eq!(d2.fleet_needed(0, len, false, true), 1);
        assert_eq!(d4.fleet_needed(0, len, false, true), 1);
    }

    #[test]
    fn exact_daily_fleet_counts_each_slot_trip() {
        use super::DailySchedule;
        // morning trips (before 10:00) take 20 min, later ones 10 min
        let by_time = |_: usize, sec: u32| if sec < 10 * 3600 { 1200.0 } else { 600.0 };
        let medium = |_: usize, _: u32| 600.0;
        // 08:00 out, 08:15 back: a 10-min train makes the return, a 20-min one misses it
        let d = DailySchedule { deps: [vec![8 * 3600, 12 * 3600], vec![8 * 3600 + 900, 12 * 3600 + 900]], weekend: None };
        assert_eq!(d.fleet_needed(0, medium, false, false), 1);
        assert_eq!(d.fleet_needed(0, by_time, false, false), 2, "the morning's longer trips need one train more");
        // 09:45 and 10:15 out, no return: the 09:45 reaches B at 10:05 and deadheads back on a 10:05 trip (10 min),
        // in time for the 10:15; at the morning's 20 min it would be back at 10:25
        let d2 = DailySchedule { deps: [vec![9 * 3600 + 2700, 10 * 3600 + 900], vec![]], weekend: None };
        assert_eq!(d2.fleet_needed(0, by_time, false, false), 1, "the deadhead takes its own time's trip");
        assert_eq!(d2.fleet_needed(0, |_: usize, _: u32| 1200.0, false, false), 2);
    }

    #[test]
    fn exact_daily_draws_no_more_than_it_bought() {
        use crate::track::params::{HIGH, MEDIUM, WEEKDAYS};
        let mut w = world();
        let a = node(&mut w, 0.0, 0.0, 0);
        let b = node(&mut w, 10000.0, 0.0, 0);
        edge(&mut w, a, b, &[], 0).unwrap();
        station(&mut w, a, 200);
        station(&mut w, b, 200);
        let mut api = TrackApi::new(-73.985, 40.758, true);
        api.set_auto_crossovers(false);
        api.set_cash(1e9);
        api.w = w;
        let simple = api.new_line_id();
        let exact = api.new_line_id();
        assert_eq!(api.set_line_with_trains(simple, &[a, b], 6, 1, 0, 30.0, 180.0, 0, 0, "S".into()), 0);
        assert_eq!(api.set_line_with_trains(exact, &[a, b], 4, 1, 0, 30.0, 180.0, 0, 0, "E".into()), 0);
        assert_eq!(api.construct_all(), 0);
        assert_eq!(api.set_line_daily_mode(exact, true), 0);
        let (net, svc, l) = (&api.w.net, &api.w.svc, exact as usize);
        let ls = &svc.lines[l];
        let (high, medium) = (ls.trip_len(net, exact, 0, HIGH), ls.trip_len(net, exact, 0, MEDIUM));
        assert!(high > medium, "E's busy-hour trip ({high} s) runs longer than its evening one ({medium} s)");
        let day = crate::track::timing::DAY_REF as f64 * 86400.0;
        let trips = svc.line_trips(net, l, day - 86400.0, day + 2.0 * 86400.0);
        let most = trips
            .iter()
            .filter(|t| t.draw >= day && t.draw < day + 86400.0)
            .map(|t| trips.iter().filter(|u| u.draw <= t.draw && t.draw < u.end).count())
            .max()
            .unwrap_or(0);
        let bought = api.line_daily_deps(exact, false)[2] as usize;
        assert!(most <= bought, "E draws {most} trains at once but bought {bought}");
        // the fixture has the fault: every trip at the evening's length buys too few
        let daily = net.daily_of(l).unwrap();
        let evening = daily.fleet_needed(WEEKDAYS, |r, _| ls.trip_len(net, exact, r, MEDIUM), ls.one_way, ls.is_loop()) as usize;
        assert!(evening < most, "evening-length fleet {evening}, drawn at once {most}");
    }

    #[test]
    fn exact_daily_keeps_busy_line_above_288() {
        let (mut api, l) = test_api();
        crate::track::tests::terminals_at_dead_ends(&mut api.w);
        // 10 trains in every row on a ~14-min round trip -> > 288 trains/day each way
        assert_eq!(api.set_line_row_trains(l, vec![10, 10, 10]), 0);
        assert_eq!(api.set_line_daily_mode(l, true), 0);
        let deps = api.line_daily_deps(l, false);
        let n0 = deps[3] as usize;
        assert!(n0 > 288 && n0 <= super::MAX_DAILY_DEPS, "expected > 288 departures/day, got {n0}");
        // Evening/late-day departures are preserved, not truncated at 288
        let last_sec = deps[4 + n0 - 1] as u32;
        assert!(last_sec > 22 * 3600, "late-day departures must be kept, last={last_sec}");
    }

    #[test]
    fn exact_daily_ignores_timed_partner_and_stored_moves() {
        let mut w = world();
        let a = node(&mut w, 0.0, 0.0, 0);
        let b = node(&mut w, 10000.0, 0.0, 0);
        edge(&mut w, a, b, &[], 0).unwrap();
        station(&mut w, a, 200);
        station(&mut w, b, 200);
        let mut api = TrackApi::new(-73.985, 40.758, true);
        api.set_auto_crossovers(false);
        api.set_cash(1e9);
        api.w = w;
        let simple = api.new_line_id();
        let exact = api.new_line_id();
        assert_eq!(api.set_line_with_trains(simple, &[a, b], 2, 1, 0, 30.0, 180.0, 0, 0, "S".into()), 0);
        assert_eq!(api.set_line_with_trains(exact, &[a, b], 2, 1, 0, 30.0, 180.0, 0, 0, "E".into()), 0);
        assert_eq!(api.construct_all(), 0);
        assert_eq!(api.set_line_daily_mode(exact, true), 0);
        // Moving a Simple train on shared track must never create With moves on the Exact line
        let simple_dep = api
            .w
            .svc
            .line_trips(&api.w.net, simple as usize, 0.0, 86400.0)
            .into_iter()
            .find(|t| t.run == 0)
            .expect("simple trip")
            .dep;
        assert_eq!(api.move_train(simple, 0, simple_dep, 30.0), 0);
        assert!(api.w.net.stored_moves(exact as usize).is_empty(), "Exact line must not receive With moves");
        assert!(api.w.svc.moves_of(exact as usize).is_empty());
        // Even if a stored move were forced onto the Exact line, run_deps_with and clamp_moves ignore it
        let exact_trips_before = api.w.svc.line_trips(&api.w.net, exact as usize, 0.0, 86400.0);
        api.w.set_moves(
            exact as usize,
            vec![crate::track::moves::Move {
                row: 0,
                run: 0,
                at: 0.0,
                secs: 120.0,
                kind: crate::track::moves::MoveKind::With,
                other_line: simple,
                other_at: 0.0,
            }],
        );
        let exact_trips_after = api.w.svc.line_trips(&api.w.net, exact as usize, 0.0, 86400.0);
        assert_eq!(exact_trips_before.len(), exact_trips_after.len());
        for (b, a) in exact_trips_before.iter().zip(exact_trips_after.iter()) {
            assert_eq!(a.moved, 0.0, "Exact trip must have moved == 0");
            assert!((a.draw - b.draw).abs() < 1e-6, "Exact trip draw time must not shift");
        }
        assert!(api.w.move_range(exact, 0, exact_trips_before[0].dep).is_err(), "move_range refuses Exact lines");
    }
}
