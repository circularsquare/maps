//! Line crowding and upgrades panel queries (T-3456, T-2198): per-direction hourly crowding & left-behind counts,
//! and per-segment lost time behind slower trains.

use super::*;
use crate::track::capacity::User;

#[wasm_bindgen]
impl TrackApi {
    /// T-3456: per-direction, per-stretch, per-hour loads and left-behind counts for `line` on day kind `day`
    /// (`0..DAY_KINDS`; falls back via `Boarding::kind`).
    ///
    /// Wire layout (empty when the line has no account or `< 2` stops):
    /// - Header (4 floats): `[runs, stops, rated, crush]` (`runs` is 1 for one-way / one-way loop, 2 for two-way).
    /// - For each run `r` in `0..runs`, in **run 0's stretch order** (`t` in `0..stops - 1`, `h` in `0..24`):
    ///   - `hour_load` (`(stops - 1) * 24` floats): mean riders aboard leaving stretch `t`'s departing stop in hour `h`.
    ///   - `left_h` (`(stops - 1) * 24` floats): riders left behind at stretch `t`'s departing stop in hour `h`.
    pub fn line_crowding_detail(&self, line: u32, day: u32) -> Vec<f64> {
        let l = line as usize;
        let kind = self.boarding.kind(day as usize);
        let Some(Some(acc)) = self.boarding.accounts[kind].get(l) else { return vec![] };
        let Some(ls) = self.w.svc.lines.get(l).filter(|_| acc.has_whole()) else { return vec![] };
        let n = acc.typical()[0].n;
        let runs = ls.live_runs().min(2);
        if n < 2 || runs == 0 {
            return vec![];
        }
        let s = n - 1;
        let mut out = Vec::with_capacity(4 + runs * s * 48);
        out.extend([runs as f64, n as f64, ls.rated(), ls.crush()]);
        for r in 0..runs {
            let ra = &acc.typical()[r];
            let base = out.len();
            out.resize(base + s * 48, 0.0);
            let rs = ra.n.saturating_sub(1);
            let has_load = ra.hour_load.len() == rs * 24;
            let has_left = ra.left_h.len() == ra.n * 24;
            for (k, range) in ls.stretch_cover(r, ra.n).into_iter().enumerate() {
                for t in range.start..range.end.min(s) {
                    if has_load {
                        for h in 0..24 {
                            let v = ra.hour_load[k * 24 + h] as f64;
                            let slot = &mut out[base + t * 24 + h];
                            if v > *slot {
                                *slot = v;
                            }
                        }
                    }
                    if has_left {
                        for h in 0..24 {
                            let v = ra.left_h[k * 24 + h] as f64;
                            let slot = &mut out[base + s * 24 + t * 24 + h];
                            if v > *slot {
                                *slot = v;
                            }
                        }
                    }
                }
            }
        }
        out
    }

    /// T-2198 / T-3456: lost time behind slower trains mapped to stop-to-stop segments (in run 0's stretch order)
    /// for rail/tram line `line` in demand period `period` (`0..5`) on weekdays or weekends.
    ///
    /// Returns flat 5-tuples `[run, t_min, t_max, leader_parent_or_neg1, delay_s]` (empty for buses, ferries,
    /// unshared lines, or periods with no following loss).
    pub fn line_follow_segments(&self, line: u32, period: usize, weekend: bool) -> Vec<f64> {
        let net = &self.w.net;
        let svc = self.w.service_for(weekend);
        let cap = &svc.cap;
        let lev = net.period_slot()[period.min(4)];
        let Some(ls) = svc.lines.get(line as usize).filter(|l| self.svc_live(line, l) && !l.is_bus()) else { return vec![] };
        let mut out = Vec::new();
        for r in 0..cap.res.len() {
            if cap.wire_kind(r) != 11 {
                continue;
            }
            let d = cap.delay[r][lev];
            if d <= 0.0 {
                continue;
            }
            let users = cap.users_of(r);
            let Some(u) = users.iter().find(|u| u.owner && u.line == line) else { continue };
            let fr = u.run as usize;
            if fr >= ls.live_runs() {
                continue;
            }
            let stop_s = &ls.runs[fr].stop_s;
            let n = stop_s.len();
            if n < 2 {
                continue;
            }
            let (a, b) = (u.at, u.occ);
            let mut k_min = usize::MAX;
            let mut k_max = 0usize;
            for k in 0..(n - 1) {
                if stop_s[k + 1] > a + 1.0 && stop_s[k] < b - 1.0 {
                    if k < k_min {
                        k_min = k;
                    }
                    k_max = k;
                }
            }
            if k_min == usize::MAX {
                continue;
            }
            let (t_min, t_max) = if fr == 0 { (k_min, k_max) } else { (n - 2 - k_max, n - 2 - k_min) };
            let leader = if weekend && net.rest_solved {
                // `cap.follow_leader` reads weekday `net.line_tph`; on weekends with settled
                // weekend rates, attribute only when one slower line runs on weekends.
                single_slow_parent(net, users, lev).map_or(-1.0, |l| l as f64)
            } else {
                cap.follow_leader(net, r, lev).map_or(-1.0, |l| l as f64)
            };
            out.extend([fr as f64, t_min as f64, t_max as f64, leader, d]);
        }
        out
    }
}

fn single_slow_parent(net: &Network, users: &[User], lev: usize) -> Option<u32> {
    let mut only: Option<u32> = None;
    for u in users.iter().filter(|u| !u.owner && net.line_tph_on(u.line as usize, crate::track::params::WEEKEND, lev) > 0.0) {
        let lp = u.line;
        match only {
            None => only = Some(lp),
            Some(prev) if prev != lp => return None,
            _ => {}
        }
    }
    only
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::track::boarding::PERIODS;
    use crate::track::overtake::tests::shinkansen;
    use crate::track::tests::{edge, headway_line, node, station, world};

    /// Build a 3-stop two-way rail line `A (0) - B (1) - C (2)`.
    fn three_stop_api(tph: f32) -> (TrackApi, u32) {
        let mut w = world();
        let (a, b, c) = (node(&mut w, 0.0, 0.0, 0), node(&mut w, 3000.0, 0.0, 0), node(&mut w, 6000.0, 0.0, 0));
        edge(&mut w, a, b, &[], 0).unwrap();
        edge(&mut w, b, c, &[], 0).unwrap();
        for n in [a, b, c] {
            station(&mut w, n, 200);
        }
        let l = headway_line(&mut w, &[a, b, c], [tph, tph, tph]);
        (TrackApi::of_world(w), l)
    }

    /// Pack asymmetric riders for a 3-stop line:
    /// - Run 0: `r0_ab` riders/hr board at A (stop 0) and alight at B (stop 1) -> stretch 0 only.
    /// - Run 1: `r1_cb` riders/hr board at C (run 1 stop 0) and alight at B (run 1 stop 1) -> run 0's stretch 1 only.
    fn asymmetric_riders(l: u32, r0_ab: f32, r1_cb: f32) -> Vec<f32> {
        let mut v = vec![1.0; PERIODS];
        v.extend([l as f32, 3.0, 3.0]);
        v.extend([0.0; 2 * PERIODS]);
        for p in 0..PERIODS {
            let (h0, h1) = PERIOD_HOURS[p];
            let dur = (h1 - h0) as f32;
            let x0 = r0_ab * dur;
            let x1 = r1_cb * dur;
            v.extend([x0, 0.0, 0.0, x1, 0.0, 0.0]); // board: run 0 at A, run 1 at C
            v.extend([0.0, x0, 0.0, 0.0, x1, 0.0]); // alight: run 0 at B, run 1 at B
        }
        v
    }

    #[test]
    fn crowding_detail_two_way_reverses_run1_reports_left_behind_and_day_fallback() {
        let (mut a, l) = three_stop_api(4.0);
        // No account yet -> empty
        assert!(a.line_crowding_detail(l, 0).is_empty());

        // 4 tph * 10 cars * 240 crush = 9,600 riders/hr max capacity; use 15,000/hr on run 0 A->B so riders are left behind,
        // and 1,600/hr on run 1 C->B (run 0 stretch 1) with no left behind.
        a.set_riders(asymmetric_riders(l, 15_000.0, 1_600.0), 0);
        while a.boarding_step(16) {}

        let d = a.line_crowding_detail(l, 0);
        let s = 2usize; // 3 stops -> 2 stretches
        assert_eq!(d.len(), 4 + 2 * s * 48);
        assert_eq!(d[0], 2.0, "two-way line has 2 runs");
        assert_eq!(d[1], 3.0, "3 stops");
        assert!(d[2] > 0.0 && d[3] > d[2], "rated < crush: {} / {}", d[2], d[3]);

        let load = |r: usize, t: usize, h: usize| d[4 + r * (s * 48) + t * 24 + h];
        let left = |r: usize, t: usize, h: usize| d[4 + r * (s * 48) + s * 24 + t * 24 + h];

        // Run 0: stretch 0 (A->B) is packed to crush and leaves riders behind; stretch 1 (B->C) is empty.
        assert!(load(0, 0, 8) > d[2], "run 0 stretch 0 should be overloaded: {}", load(0, 0, 8));
        assert!(left(0, 0, 8) > 0.0, "run 0 stretch 0 should have left-behind riders: {}", left(0, 0, 8));
        assert_eq!(load(0, 1, 8), 0.0, "run 0 stretch 1 should be empty");
        assert_eq!(left(0, 1, 8), 0.0);

        // Run 1: C->B is run 1's stretch 0, which must appear at run 0's stretch t = 1 (flipped!).
        assert_eq!(load(1, 0, 8), 0.0, "run 1 at run 0 stretch 0 (B->A) should be empty");
        assert!(load(1, 1, 8) > 200.0 && load(1, 1, 8) < d[2], "run 1 at run 0 stretch 1 (C->B) should carry ~400/train: {}", load(1, 1, 8));
        assert_eq!(left(1, 1, 8), 0.0);

        // Saturday (day 1) falls back to weekday when Saturday has no riders yet.
        assert_eq!(a.line_crowding_detail(l, 1), d);

        // Once Saturday has its own lighter riders, day 1 reflects Saturday while day 0 stays weekday.
        a.set_riders(asymmetric_riders(l, 800.0, 400.0), 1);
        while a.boarding_step(16) {}
        let sat = a.line_crowding_detail(l, 1);
        let sat_load = |r: usize, t: usize, h: usize| sat[4 + r * (s * 48) + t * 24 + h];
        assert!(sat_load(0, 0, 8) > 0.0 && sat_load(0, 0, 8) < load(0, 0, 8) * 0.25);
        assert_eq!(a.line_crowding_detail(l, 0), d);
    }

    #[test]
    fn crowding_detail_one_way_loop_returns_one_run() {
        let mut w = world();
        let a = node(&mut w, 0.0, 0.0, 0);
        let b = node(&mut w, 3000.0, 0.0, 0);
        let c = node(&mut w, 1500.0, 3000.0, 0);
        edge(&mut w, a, b, &[], 0).unwrap();
        edge(&mut w, b, c, &[(5000.0, 0.0), (5000.0, 3000.0)], 0).unwrap();
        edge(&mut w, c, a, &[(-2000.0, 3000.0), (-2000.0, 0.0)], 0).unwrap();
        for n in [a, b, c] {
            station(&mut w, n, 200);
        }
        let l = headway_line(&mut w, &[a, b, c, a], [6.0, 6.0, 6.0]);
        let mut api = TrackApi::of_world(w);
        assert_eq!(api.set_line_one_way(l, true), 0, "{}", api.issues());

        let mut v = vec![1.0; PERIODS];
        v.extend([l as f32, 4.0, 4.0]);
        v.extend([0.0; 2 * PERIODS]);
        for p in 0..PERIODS {
            let (h0, h1) = PERIOD_HOURS[p];
            let x = 600.0 * (h1 - h0) as f32;
            v.extend([x, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
            v.extend([0.0, x, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        }
        api.set_riders(v, 0);
        while api.boarding_step(16) {}

        let d = api.line_crowding_detail(l, 0);
        assert_eq!(d[0], 1.0, "one-way loop returns 1 run");
        assert_eq!(d[1], 4.0, "4 stops (A-B-C-A)");
        assert_eq!(d.len(), 4 + 3 * 48);
        assert!(d[4 + 8] > 0.0, "stretch 0 (A->B) carries riders at 08:00");
    }

    #[test]
    fn follow_segments_maps_shinkansen_loss_to_shared_segments_and_weekend() {
        let (mut w, _nodes, local, express) = shinkansen();
        w.apply(Op::Weekend { id: express, weekend: Weekend { share: 50, ..Weekend::default() } }).unwrap();
        let a = TrackApi::of_world(w);

        // Slower local never loses time behind faster express.
        assert!(a.line_follow_segments(local, 0, false).is_empty());

        let segs = a.line_follow_segments(express, 0, false);
        assert!(!segs.is_empty(), "express should lose time behind slower local");
        assert_eq!(segs.len() % 5, 0);

        let n_stops = a.w.net.line_stops(express).len();
        let mut seen_run = [false; 2];
        let mut total_delay = 0.0;
        for row in segs.chunks_exact(5) {
            let (fr, t_min, t_max, leader, delay) = (row[0] as usize, row[1] as usize, row[2] as usize, row[3], row[4]);
            assert!(fr < 2);
            seen_run[fr] = true;
            assert!(t_min <= t_max && t_max < n_stops - 1, "segment range {t_min}..={t_max} out of bounds for {n_stops} stops");
            assert_eq!(leader, local as f64, "leader should be the slower local line");
            assert!(delay > 0.0);
            total_delay += delay;
        }
        assert!(seen_run[0] && seen_run[1], "both directions should report following loss");

        // Total following delay across both directions matches `line_delays_in` kind 11 entries.
        let delays = a.line_delays_in(express, 0);
        let expected_follow: f64 = delays.chunks_exact(5).filter(|r| r[0] == 11.0).map(|r| r[4]).sum();
        assert!((total_delay - expected_follow).abs() < 1e-6, "segment total {total_delay} != line_delays_in {expected_follow}");

        // Weekend query reads `svc_rest` cleanly and still attributes the local as leader.
        let wknd = a.line_follow_segments(express, 0, true);
        assert!(!wknd.is_empty(), "weekend express still follows local");
        assert_eq!(wknd.len() % 5, 0);
        for row in wknd.chunks_exact(5) {
            assert_eq!(row[3], local as f64);
            assert!(row[4] > 0.0);
        }
    }
}
