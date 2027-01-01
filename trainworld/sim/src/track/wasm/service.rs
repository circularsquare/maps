//! Service: stop times, profiles, trips, junctions, delays and markers.

use super::*;
use crate::track::net::EndWhy;
use crate::track::service::{hour_window, LATE_MAX_S};
use crate::track::timing::PROFILE_VARS;

#[cfg(test)]
mod rows_take_tests;

/// Row layout for `line_held`, `line_row_held` and `line_row_limits_rest`; mirrored by `HELD_COL` in `app/src/workers/infoRows.ts`.
pub(super) const HELD_STRIDE: usize = 14;
pub(super) const HELD_LIMIT: usize = 8;
pub(super) const HELD_CAP: usize = 13;
/// Numbers per row of `markers`, `markers_in` and `flat_loads_in`; mirrored by `MARKER_STRIDE` in `app/src/workers/infoRows.ts`.
pub(super) const MARKER_STRIDE: usize = 8;

#[wasm_bindgen]
impl TrackApi {
    pub fn take_counts_lowered(&mut self) -> bool {
        std::mem::take(&mut self.w.counts_lowered)
    }

    // ---- service
    /// Time of each stop from the start of the line (SPEC 6.3), seconds: arrival times, at row
    /// `level` (high, medium, low).
    pub fn stop_times(&self, line: u32, run: usize, level: usize) -> Vec<f64> {
        let lev = self.w.net.row_slot(line as usize, level.min(ROWS - 1));
        self.svc_line(line).map_or(vec![], |l| l.cumulative(run, lev).to_vec())
    }
    /// Departure time from each stop, seconds from the start of the trip, at row `level`.
    pub fn stop_departures(&self, line: u32, run: usize, level: usize) -> Vec<f64> {
        let lev = self.w.net.row_slot(line as usize, level.min(ROWS - 1));
        self.svc_line(line).map_or(vec![], |l| l.runs[run].prof[lev].dep.clone())
    }
    /// T-3542: `stop_times` in demand period `period` (0-4, `PERIOD_HOURS`): its slot's.
    pub fn stop_times_in(&self, line: u32, run: usize, period: usize) -> Vec<f64> {
        let lev = self.w.net.period_slot()[period.min(4)];
        self.svc_line(line).map_or(vec![], |l| l.cumulative(run, lev).to_vec())
    }
    /// T-3542: `stop_departures` in demand period `period`.
    pub fn stop_departures_in(&self, line: u32, run: usize, period: usize) -> Vec<f64> {
        let lev = self.w.net.period_slot()[period.min(4)];
        self.svc_line(line).map_or(vec![], |l| l.runs[run].prof[lev].dep.clone())
    }
    /// T-842: the share of each period's riders at each stop with a train due within their
    /// tolerance (`span::line_span`), `[(period * 2 + run) * n + stop]`, each run's stops in its
    /// travel order; empty when the line is not running. Worked out again only when the line's
    /// steady departures change.
    pub fn line_span(&mut self, line: u32) -> Vec<f32> {
        let l = line as usize;
        let (net, svc) = (&self.w.net, &self.w.svc);
        let Some(lat) = svc.lattice(net, l) else { return vec![] };
        let ls = &svc.lines[l];
        let mv = svc.moves_of(l);
        let key = crate::track::span::span_key(ls, &lat, &mv);
        if self.spans.len() <= l {
            self.spans.resize(l + 1, None);
        }
        match &self.spans[l] {
            Some((k, v)) if *k == key => v.clone(),
            _ => {
                let v = crate::track::span::line_span(ls, &lat, &mv);
                self.spans[l] = Some((key, v.clone()));
                v
            }
        }
    }
    /// T-4514: the running train and tram lines' shared stretches as demand takes them (`span::gaps`): per stop whose
    /// factor on the evenly spaced wait is past 1, the line, `[(period * 2 + run) * n + stop]` (`line_span`'s layout)
    /// and the factor. Kept as what demand was sent, which `dirty_demand_lines` measures a moved wait from.
    pub fn shared_gaps(&mut self) -> Vec<f32> {
        if !self.w.gap_on {
            self.gaps = Default::default();
            return vec![];
        }
        let sent = crate::track::span::gaps::Sent::of(crate::track::span::gaps::groups(&self.w.net, &self.w.svc));
        let out = sent.triples(&self.w.svc);
        self.gaps = sent;
        out
    }
    /// T-4515: the departures board's readout for line `line` leaving station node `node` in demand period `q`: per shared
    /// stretch it leaves on, `[run, mean wait s, wait s if evenly spaced, other line count, their lines...]`. Empty
    /// while the real-gap waits are off (what it shows is what demand takes), and where the stop is on no shared stretch.
    pub fn station_wait(&self, line: u32, node: u32, q: u32) -> Vec<f64> {
        if !self.w.gap_on {
            return vec![];
        }
        let mut out = vec![];
        for w in crate::track::span::gaps::station_waits(&self.w.net, &self.w.svc, line, node, q as usize) {
            out.extend([w.run as f64, w.wait, w.even, w.lines.len() as f64]);
            out.extend(w.lines.iter().map(|&l| l as f64));
        }
        out
    }
    /// All phase tables: 4 floats per phase (t, s, v, a). notes/T-040.md "Keyframes".
    pub fn phases(&self) -> Vec<f32> {
        let mut out = vec![];
        for l in 0..self.w.svc.lines.len() {
            self.push_phases(l, &mut out);
        }
        out
    }
    /// One line's part of `phases`, for the clock worker to read only the lines an edit changed
    /// (T-1540): its tables laid end to end in the same order, empty when it is not ok.
    pub fn line_phases(&self, line: u32) -> Vec<f32> {
        let mut out = vec![];
        self.push_phases(line as usize, &mut out);
        out
    }
    /// T-4291: a stamp of `line_phases(line)`, hashed from the profiles in place (a long line's tables are about 1 MB):
    /// the clock worker reads a line's tables again only when its stamp moved
    pub fn line_phase_stamp(&self, line: u32) -> f64 {
        self.phase_stamp(line)
    }
    /// T-3542: profiles a run has (`params::SLOTS`), the stride of a trip's profile index; the app's
    /// copy is map/profiles.ts `SLOTS`.
    pub fn profile_slots(&self) -> u32 {
        SLOTS as u32
    }
    /// T-3346 stage 2: the numbers a profile index keeps per (line, run, slot), the slot's and its train-by-train
    /// variants': the innermost stride of a trip's profile index; the app's copy is map/profiles.ts `PROFILE_VARS`.
    pub fn profile_vars(&self) -> u32 {
        PROFILE_VARS as u32
    }
    /// The profiles' table, rows of 4 numbers. One per line: its first profile's row, how many profiles its fullest slot
    /// has (`width`), and how many lines there are. Then a row of zeros, which stands for every profile a line has not (all
    /// of an absent line's, whose `width` is 0). Then per line its profiles, `width` for each run and slot in turn: first
    /// phase, phase count, trip seconds (run plus turnaround), path length m; count 0 for one it has not. Read only
    /// through the app's `metaAt` (map/profiles.ts), its shader twin `trainDist`, and the tests' `meta_row`.
    pub fn profile_meta(&mut self) -> Vec<f32> {
        // (T-4299: each line's rows kept, `wasm/kept.rs`)
        self.kept_now();
        self.kept.meta()
    }
    /// The trips of the hour at `epoch` (`hour_window`): per trip, profile index, departure relative to
    /// `epoch` (may be negative: from before) and when it stops being drawn by the timetable,
    /// relative to `epoch` (its train leaves service or takes its next departure, T-206), and the
    /// profile index of the trip its train runs next, which leaves at that end (NaN when it leaves
    /// service there, T-245). Running lines only.
    pub fn trips(&self, epoch: f64) -> Vec<f32> {
        // (T-4456: per line, a line's again only when its service changed)
        let mut memo = self.trip_memo.borrow_mut();
        memo.hour(&self.w.net, &self.w.svc, epoch).iter().flat_map(|t| trip_row(t, epoch)).collect()
    }
    /// T-4456: per line, how many times its trips' key changed since the model began: the lines whose number moved since
    /// the page last read it are the ones whose `trips` rows may differ.
    pub fn trip_versions(&self) -> Vec<u32> {
        self.trip_memo.borrow_mut().versions(&self.w.net, &self.w.svc)
    }
    /// T-4810: the running rail lines whose trains no timetable places (`LineSvc::untimed`): drawn they would vanish or
    /// jump. Never expected; the clock worker reports any as an error, and the edit fuzz fails on one.
    pub fn untimed_lines(&self) -> Vec<u32> {
        (0..self.w.svc.lines.len() as u32).filter(|&l| self.svc_line(l).is_some_and(|s| s.untimed())).collect()
    }
    /// `trips` worked out whole, with nothing kept, for `?patch=check` and the tests.
    pub fn trips_whole(&self, epoch: f64) -> Vec<f32> {
        let (t0, t1) = hour_window(epoch);
        self.w.svc.trips(&self.w.net, t0, t1).iter().flat_map(|t| trip_row(t, epoch)).collect()
    }
    /// The latest a train is drawn behind its timetable (`LATE_MAX_S`), which the page's train guard must match.
    pub fn late_max_s(&self) -> f64 {
        LATE_MAX_S
    }
    /// T-2603: line `line`'s trips (all shares, T-3335) drawn in `[t0, t1)`, game seconds, in absolute time, `line_trip_stride` numbers a trip: the
    /// profile index, departure and end as `trips` gives them, and the time of its train's next departure (NaN for none); T-4597: its departure in the line's
    /// pattern (`Trip::dep`, which `move_train` names a train by), the seconds it is moved off it, and who moved it (`moved_info`);
    /// T-4915: for a 90 s gap move, the other line's id and its departure time at the shared stop (game seconds of day; NaN for none);
    /// then the seconds its departure is moved now, which the arrows show (a trip that left before an edit ran another).
    pub fn line_trips(&self, line: u32, t0: f64, t1: f64) -> Vec<f64> {
        let (net, svc) = (&self.w.net, &self.w.svc);
        let mv = svc.moves_of(line as usize);
        let (trips, edited) = self.schedule_trips(line as usize, t0, t1);
        // the trips that left before an edit are read on this one; with no moves each reads 0
        let lat = edited.filter(|_| !mv.is_empty()).and_then(|_| svc.lattice(net, line as usize));
        trips.iter()
            .flat_map(|t| {
                let (by, oline, oat) = moved_info(svc, net, t);
                let set = if edited.is_some_and(|until| t.dep < until) { lat.as_ref().map_or(0.0, |lat| lat.secs_now(&mv, t, None)) } else { t.moved as f64 };
                [profile_index(t.line, (t.run, t.level, t.var)) as f64, t.draw, t.end, t.next.unwrap_or(f64::NAN), t.dep, t.moved as f64, by as f64, oline, oat, set]
            })
            .collect()
    }
    /// T-4597: the numbers a trip of `line_trips` takes; the app's copy is ui/inspector/lineTrips.ts `TRIP_STRIDE`.
    pub fn line_trip_stride(&self) -> u32 {
        LINE_TRIP_STRIDE
    }
    /// T-7791: the stations line `line`'s trains stop at or go through, visit by visit, per run `[count, per visit: m along the
    /// run (where it stands, if it stops), the station's id, its stop node there, the ids of the tracks it comes in on and
    /// leaves on (the same one twice at an end)]`. Two trains there have a track each where none is on both their lists.
    pub fn run_visits(&self, line: u32) -> Vec<f64> {
        let Some(ls) = self.svc_line(line) else { return vec![] };
        let net = &self.w.net;
        let mut out = vec![];
        for run in ls.runs.iter().take(ls.live_runs()) {
            let at = out.len();
            out.push(0.0);
            // (a run worked out for its stops alone has no lengths)
            for (k, (&n, &s)) in run.nodes.iter().zip(&run.node_s).enumerate() {
                let Some(station) = net.station_of(n) else { continue };
                let stop = run.stop_idx.iter().position(|&i| i as usize == k).filter(|&j| !run.passes(j)).map(|j| run.stop_s[j]);
                let s = stop.or_else(|| run.revisits.iter().find(|v| v.idx as usize == k).map(|v| v.s)).unwrap_or(s);
                let track = |i: usize| run.segs.get(i).map(|x| net.d_track(x.edge()).0 as f64);
                let (came, goes) = (k.checked_sub(1).and_then(track), track(k));
                let Some(any) = came.or(goes) else { continue };
                out.extend([s, station.0 as f64, n as f64, came.unwrap_or(any), goes.unwrap_or(any)]);
                out[at] += 1.0;
            }
        }
        out
    }
    /// T-7791: the slots an exact line's departures run in: first whether its trains can have times of their own there
    /// (`timing::timed_together`: another departure can then change them), then `[local second it starts at, slot]` through
    /// the day, in no order.
    pub fn exact_slots(&self, line: u32) -> Vec<f64> {
        let (net, svc) = (&self.w.net, &self.w.svc);
        let Some(lat) = svc.lattice(net, line as usize).filter(|lat| lat.daily.is_some()) else { return vec![] };
        let starts = PERIOD_HOURS.iter().flat_map(|&(from, _)| {
            let sec = (from * 3600.0 - lat.lead).rem_euclid(86400.0).ceil() as u32 % 86400;
            [sec as f64, crate::track::daily::DailySchedule::slot_of(sec, lat.lead, &lat.period_slot) as f64]
        });
        std::iter::once(crate::track::timing::timed_together(svc, line) as u8 as f64).chain(starts).collect()
    }
    /// T-6480: samples `k0..=k1` (clamped to the run's) with their sideways distances, then the bend points of
    /// intervals touching them (`b0..b1`, `b0 = k0.saturating_sub(1)`, `b1 = (k1 + 1).min(n)`). Layout:
    /// `[sample_count, (x, y, side) * sample_count, (interval, count, (x, y, side) * count)...]`.
    /// On a paired piece (`paired_partner`, not reversing on its own track): middle of the two lead-moved rails, and
    /// `side` in ground metres left of this run's travel direction to its own rail. Everywhere else (and buses/ferries):
    /// own rail, 0.
    pub fn run_samples(&self, line: u32, run: usize, step: f64, tol: f64, k0: usize, k1: usize) -> Vec<f64> {
        use crate::track::service::bends::bends_sided_in;
        if !(step > 0.0) {
            return vec![];
        }
        let Some(ls) = self.drawn_geom(line, run) else { return vec![] };
        let len = ls.runs[run].len;
        let n = (len / step).ceil() as usize;
        if k0 > n {
            return vec![];
        }
        let k1 = k1.min(n);
        let b0 = k0.saturating_sub(1);
        let b1 = (k1 + 1).min(n);
        let sampler = self.run_sampler(line, run, b0 as f64 * step, (b1 as f64 * step).min(len));
        let samples: Vec<_> = (b0..=b1).map(|i| sampler.sample((i as f64 * step).min(len))).collect();
        let count = k1 - k0 + 1;
        let mut out = Vec::with_capacity(1 + count * 3);
        out.push(count as f64);
        for pt in &samples[k0 - b0..=k1 - b0] {
            out.extend([pt.x, pt.y, pt.side]);
        }
        out.extend(bends_sided_in(len, step, tol, b0, b1, &samples, |s| sampler.sample(s)));
        out
    }
    /// T-3346: the departures board. Line `line`'s trains leaving station node `node` in
    /// `[t0, t1)`, game seconds: per departure its run, the stop's index in that run and the time
    /// it leaves (its trip's `draw` plus its profile's `dep` there), sorted by time. A run's last
    /// stop is never a departure; a stop the run passes twice is two.
    pub fn station_departures(&self, line: u32, node: u32, t0: f64, t1: f64) -> Vec<f64> {
        let Some(ls) = self.svc_line(line) else { return vec![] };
        let (trips, _) = self.schedule_trips(line as usize, t0, t1);
        let mut out: Vec<(f64, u8, usize)> = vec![];
        // the one place this reads a trip's timetable: its own (T-3346 stage 2)
        let prof = |t: &crate::track::service::Trip| ls.prof_of(t.run as usize, t.level as usize, t.var);
        if let Some(plan) = ls.bus.as_ref() {
            let n = plan.stops.len();
            for t in trips {
                let p = prof(&t);
                for k in 0..n.saturating_sub(1) {
                    let idx = if t.run == 0 { k } else { n - 1 - k };
                    if plan.stops[idx].id != node || ls.runs[t.run as usize].passes(k) {
                        continue;
                    }
                    let at = t.draw + p.dep.get(k).copied().unwrap_or(0.0);
                    if at >= t0 && at < t1 {
                        out.push((at, t.run, k));
                    }
                }
            }
        } else {
            for t in trips {
                let p = prof(&t);
                let n = ls.runs[t.run as usize].stop_idx.len();
                for k in 0..n.saturating_sub(1) {
                    // T-3565: nor where the run passes a one-way station on the other track
                    if ls.stop_node(t.run as usize, k) != Some(node) || ls.runs[t.run as usize].away.iter().any(|x| x.0 as usize == k) {
                        continue;
                    }
                    let at = t.draw + p.dep.get(k).copied().unwrap_or(0.0);
                    if at >= t0 && at < t1 {
                        out.push((at, t.run, k));
                    }
                }
            }
        }
        out.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        out.iter().flat_map(|&(at, r, k)| [r as f64, k as f64, at]).collect()
    }
    /// T-3780: station or complex departures board across all running lines (rail, tram, bus, ferry)
    /// stopping at any node in `nodes` in `[t0, t1)`, game seconds.
    /// Flat: `[axis, (at, parent_line, run, stop_k, dir, node, trip_dep)...]`, sorted by `(at, parent_line, run)`.
    pub fn station_timetable(&self, nodes: &[u32], t0: f64, t1: f64) -> Vec<f64> {
        let mut rows: Vec<(f64, u32, u8, usize, f64, u32, f64)> = vec![];
        self.for_station_departures(nodes, t0, t1, true, |at, parent, run, k, theta, node, dep, _| {
            rows.push((at, parent, run, k, theta, node, dep));
        });
        let axis = departures_axis(&self.w.net, nodes, &rows);
        rows.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
        let mut out = Vec::with_capacity(1 + rows.len() * 7);
        out.push(axis);
        for (at, parent, run, k, theta, node, dep) in rows {
            out.extend([at, parent as f64, run as f64, k as f64, dir_against(theta, axis) as f64, node as f64, dep]);
        }
        out
    }
    /// T-3780: scheduled departure counts at `nodes` in `[t0, t1)`: one place per `TrainType` (boats among them), then
    /// one for buses.
    pub fn station_departure_counts(&self, nodes: &[u32], t0: f64, t1: f64) -> Vec<f64> {
        let mut counts = [0.0f64; TrainType::ALL.len() + 1];
        self.for_station_departures(nodes, t0, t1, false, |_, _, _, _, _, _, _, slot| {
            counts[slot] += 1.0;
        });
        counts.to_vec()
    }
    /// The junction inspector (T-031): a junction's edge ends and the moves running lines make
    /// through it, a move per way through and per junction wait its lines own (or own none of). Flat:`[ports, then per port: edge, end (0 a, 1 b), dx, dy (unit vector from the
    /// node to the track 1 km out, or its far end), moves, then per move: in port, out port, trains an hour x3
    /// (high, medium, low), delay per train s x3, utilisation x3, line count, lines..., crossing
    /// count, indices of the moves it crosses...]`. Delay and utilisation are the conflict
    /// resource's (0 for a move that crosses nothing, or at a flying junction).
    pub fn junction_info(&self, node: u32) -> Vec<f64> {
        let n = &self.w.net;
        let svc = &self.w.svc;
        if !n.node_ok(node) {
            return vec![0.0, 0.0];
        }
        let (nx, ny) = (n.node_x[node as usize], n.node_y[node as usize]);
        let mut ports: Vec<(u32, u32)> = vec![];
        let mut out = vec![0.0];
        for &c in n.ports_at(node).ends() {
            let (e, end) = (c >> 1, c & 1);
            let start = n.port_s(node, c);
            let s = if end == 0 { (start + 1000.0).min(n.edge_len[e as usize]) } else { (start - 1000.0).max(0.0) };
            let (x, y, _) = geom::pos_at(n.edge_pieces(e), s);
            let d = (x - nx).hypot(y - ny).max(1e-9);
            ports.push((e, end));
            out.extend([e as f64, end as f64, (x - nx) / d, (y - ny) / d]);
        }
        out[0] = ports.len() as f64;
        let cap = &svc.cap;
        let waits: Vec<usize> = (0..cap.res.len())
            .filter(|&r| cap.res[r].kind == crate::track::capacity::ResKind::Junction && cap.res[r].node == node)
            .collect();
        // moves: (in port, out port, wait) -> line directions through it
        let mut moves: Vec<((usize, usize, Option<usize>), Vec<(u32, u8)>)> = vec![];
        for (l, ls) in svc.lines.iter().enumerate() {
            if !self.svc_live(l as u32, ls) || !ls.running {
                continue;
            }
            for (r, run) in ls.runs.iter().enumerate().take(ls.live_runs()) {
                for k in 1..run.nodes.len().saturating_sub(1) {
                    if run.nodes[k] != node {
                        continue;
                    }
                    let (p, q) = (n.d_pentry(run.segs[k - 1]), n.d_pentry(run.segs[k]));
                    let pin = (crate::track::net::path_edge(p), if crate::track::net::path_dir(p) == 0 { 1 } else { 0 });
                    let pout = (crate::track::net::path_edge(q), if crate::track::net::path_dir(q) == 0 { 0 } else { 1 });
                    let (Some(i), Some(o)) = (ports.iter().position(|&x| x == pin), ports.iter().position(|&x| x == pout)) else { continue };
                    let user = (l as u32, r as u8);
                    let wait = waits.iter().copied().find(|&w| cap.users_of(w).iter().any(|u| u.owner && (u.line, u.run) == user));
                    match moves.iter_mut().find(|m| m.0 == (i, o, wait)) {
                        Some(m) => m.1.push(user),
                        None => moves.push(((i, o, wait), vec![user])),
                    }
                }
            }
        }
        out.push(moves.len() as f64);
        for (k, &((i, o, r), ref users)) in moves.iter().enumerate() {
            let mut tph = [0.0f64; ROWS];
            let mut lines: Vec<u32> = vec![];
            for &(l, _) in users {
                for (row, t) in tph.iter_mut().enumerate() {
                    *t += n.line_tph[l as usize][n.row_slot(l as usize, row)] as f64;
                }
                if !lines.contains(&l) {
                    lines.push(l);
                }
            }
            out.extend([i as f64, o as f64]);
            out.extend(tph);
            out.extend(r.map_or([0.0; ROWS], |r| slots_to_rows(cap.delay[r])));
            out.extend(r.map_or([0.0; ROWS], |r| slots_to_rows(cap.rho[r])));
            out.push(lines.len() as f64);
            out.extend(lines.iter().map(|&l| l as f64));
            let crossing: Vec<usize> = match r {
                Some(r) => (0..moves.len())
                    .filter(|&j| j != k && cap.users_of(r).iter().any(|u| !u.owner && moves[j].1.contains(&(u.line, u.run))))
                    .collect(),
                None => vec![],
            };
            out.push(crossing.len() as f64);
            out.extend(crossing.iter().map(|&j| j as f64));
        }
        out
    }

    /// Where a line loses time to capacity in demand period `period` (0-4, T-3542), at the slot serving it (T-031).
    pub fn line_delays_in(&self, line: u32, period: usize) -> Vec<f64> {
        self.line_delays_at(line, self.w.net.period_slot()[period.min(4)])
    }
    /// Per resource the line waits at at slot `lev`, largest first,
    /// `[kind (ResKind as u8), node (or -1), x, y, delay per round trip s]`; delay counts each of its directions that
    /// waits there. Behind slower trains (kind 11, T-1924) the second number is the slower line it follows (or -1),
    /// and the delay its one direction's loss on that stretch.
    fn line_delays_at(&self, line: u32, lev: usize) -> Vec<f64> {
        let (net, cap) = (&self.w.net, &self.w.svc.cap);
        let mut v: Vec<(usize, f64)> = vec![];
        // A picked turn loads both its platform and the whole station; take the worst per (node, run, at), then sum at one node.
        let mut term: Vec<(u32, u8, u64, usize, f64)> = vec![];
        for r in 0..cap.res.len() {
            let d = cap.delay[r][lev];
            if d <= 0.0 {
                continue;
            }
            if cap.res[r].kind == crate::track::capacity::ResKind::Terminus {
                let n = cap.res[r].node;
                for u in cap.users_of(r).iter().filter(|u| u.owner && u.line == line) {
                    let at = u.at.to_bits();
                    match term.iter_mut().find(|t| t.0 == n && t.1 == u.run && t.2 == at) {
                        Some(t) if d > t.4 => { t.3 = r; t.4 = d; }
                        Some(_) => {}
                        None => term.push((n, u.run, at, r, d)),
                    }
                }
                continue;
            }
            let k = cap.users_of(r).iter().filter(|u| u.owner && u.line == line).count();
            if k > 0 {
                // a following loss is one direction's, however many places it waits at
                let sum = if cap.wire_kind(r) == 11 { d } else { d * k as f64 };
                v.push((r, sum));
            }
        }
        term.sort_unstable_by_key(|t| t.0);
        for g in term.chunk_by(|a, b| a.0 == b.0) {
            v.push((g[0].3, g.iter().map(|t| t.4).sum()));
        }
        v.sort_by(|a, b| b.1.total_cmp(&a.1));
        v.iter()
            .flat_map(|&(r, d)| {
                let x = &cap.res[r];
                let node = match cap.follow_leader(net, r, lev) {
                    Some(l) => l as f64,
                    None if cap.wire_kind(r) == 11 || x.node == u32::MAX => -1.0,
                    None => x.node as f64,
                };
                [cap.display_kind(net, r) as f64, node, x.x, x.y, d]
            })
            .collect()
    }


    /// Capacity markers for a level (SPEC 6.2 shows 75% and up): x, y, utilisation, delay s, kind,
    /// trains an hour through it, 1 when it is full and holds back some line's trains (T-517), and why its trains turn on
    /// one platform (`EndWhy::code`). f64: x and y are world metres, which f32 holds only to a metre or two far from the
    /// frame's origin (T-2262).
    pub fn markers(&self, level: usize) -> Vec<f64> {
        // `level` is a row (high, medium, low); every line of three rows keeps it in one slot
        self.markers_at(ROW_SLOT[level.min(ROWS - 1)])
    }
    fn markers_at(&self, level: usize) -> Vec<f64> {
        self.marker_rows(level, self.w.busy(level).iter().map(|b| b.0))
    }

    /// Track at capacity at a level (T-819, `FULL_RHO`): per edge of a full section or flat
    /// crossing (`Capacity::track_edges`), `[edge, utilisation, trains an hour through it]`, the
    /// fullest resource where several are.
    pub fn full_track(&self, level: usize) -> Vec<f64> {
        self.full_track_at(ROW_SLOT[level.min(ROWS - 1)])
    }
    fn full_track_at(&self, level: usize) -> Vec<f64> {
        let (cap, net) = (&self.w.svc.cap, &self.w.net);
        let mut by: std::collections::HashMap<u32, (f64, f64)> = std::collections::HashMap::new();
        for r in 0..cap.res.len() {
            let rho = cap.rho[r][level];
            if rho < FULL_RHO {
                continue;
            }
            let edges = cap.track_edges(net, r);
            if edges.is_empty() {
                continue;
            }
            let tph = cap.trains(net, r, level);
            for k in edges {
                let e = by.entry(k).or_insert((0.0, 0.0));
                if rho > e.0 {
                    *e = (rho, tph);
                }
            }
        }
        let mut v: Vec<(u32, (f64, f64))> = by.into_iter().collect();
        v.sort_unstable_by_key(|x| x.0);
        v.into_iter().flat_map(|(e, (rho, tph))| [e as f64, rho, tph]).collect()
    }

    /// Trains of a whole-line fleet that full track keeps from running at a level (T-517), or 0.
    pub(super) fn waiting(&self, line: u32, level: usize) -> f64 {
        let (n, svc) = (&self.w.net, &self.w.svc);
        let (Some(Some(_)), Some(ls)) = (n.line_trains.get(line as usize), svc.lines.get(line as usize)) else { return 0.0 };
        let short = n.running_trains(line as usize, level, ls.round_trip[level])
            - ls.busy_trains(n, line as usize, level, ls.round_trip[level], n.line_tph[line as usize][level] as f64);
        if short > 0.01 { short } else { 0.0 }
    }

    /// What limits a line at slot `lev` (`Capacity::line_limits`'s resource `r`): wire kind, node or -1, x, y.
    fn limit_place(&self, r: u32) -> (f64, f64, f64, f64) {
        let cap = &self.w.svc.cap;
        let res = &cap.res[r as usize];
        (cap.display_kind(&self.w.net, r as usize) as f64, if res.node == u32::MAX { -1.0 } else { res.node as f64 }, res.x, res.y)
    }

    /// Per level (high, medium, low), `HELD_STRIDE` numbers each: held `[wait, kind, node or -1,
    /// x, y, capacity tph, cross-turn flag, `EndWhy::code`]` (0 when nothing waits), limit `[the shortest
    /// headway the row's box takes with other lines as they run, s (inf when full), kind, node or -1, x, y]` (0 when unblocked),
    /// and cap in whole trains (single-track margin included for a lone train too; 0 when unblocked).
    pub fn line_held(&self, line: u32) -> Vec<f64> {
        let net = &self.w.net;
        if !net.line_ok(line) {
            return vec![0.0; ROWS * HELD_STRIDE];
        }
        let l = line as usize;
        let rows: Vec<_> = (0..ROWS).map(|r| (r, vec![net.row_slot(l, r)])).collect();
        self.held_rows(line, &rows)
    }

    /// T-3542: `line_held` per row of the line in the day's order (`line_period_count` rows). A row
    /// over several slots takes the slot that holds the most trains back, and the tightest limit.
    pub fn line_row_held(&self, line: u32) -> Vec<f64> {
        let net = &self.w.net;
        if !net.line_ok(line) { return vec![] }
        self.held_rows(line, &net.row_slots(line as usize))
    }

    fn held_rows(&self, line: u32, rows: &[(usize, Vec<usize>)]) -> Vec<f64> {
        let (net, cap) = (&self.w.net, &self.w.svc.cap);
        let l = line as usize;
        let mut out = vec![0.0; HELD_STRIDE * rows.len()];
        let most = self.w.with_max_tph(l, cap.line_limits(net)[l]);
        // the lone case only differs for a line with one train or none
        let lone = self.w.lone_level(l);
        let paired = if lone { self.w.with_max_tph(l, cap.line_limits_lone(net, false)[l]) } else { most };
        self.row_limits(l, WEEKDAYS, rows, &most, &paired, &mut out);
        let worst = cap.bottlenecks(net.line_count());
        for (row, (_, slots)) in rows.iter().enumerate() {
            let held = slots.iter().copied().filter_map(|s| {
                let (rho, r) = worst[l][s];
                let w = self.waiting(line, s);
                (rho >= FULL_RHO && r != u32::MAX && w > 0.0).then_some((s, w, rho, r))
            }).max_by(|a, b| a.1.total_cmp(&b.1));
            if let Some((lev, wait, rho, r)) = held {
                let (kind, node, x, y) = self.limit_place(r);
                let tph = cap.trains(net, r as usize, lev);
                let base = row * HELD_STRIDE;
                out[base..base + HELD_LIMIT].copy_from_slice(&[wait, kind, node, x, y, tph / rho, cap.cross_turn(r as usize) as u8 as f64, EndWhy::code(cap.end_why(r as usize))]);
            }
        }
        out
    }

    /// T-4728: `line_row_held`'s limit and cap in whole trains on weekends, with every other line's
    /// weekend rate (`TrackWorld::weekend_limits`), held numbers 0. What a weekend count is capped by.
    pub fn line_row_limits_rest(&self, line: u32) -> Vec<f64> {
        let net = &self.w.net;
        if !net.line_ok(line) { return vec![] }
        let l = line as usize;
        let rows = net.row_slots(l);
        let mut out = vec![0.0; HELD_STRIDE * rows.len()];
        let most = self.w.weekend_limits(true)[l];
        let paired = self.w.weekend_limits(false)[l];
        self.row_limits(l, WEEKEND, &rows, &most, &paired, &mut out);
        out
    }

    /// Writes the limit (the shortest headway the row's box takes, infinite on full track) and cap in whole trains of
    /// each row (`Network::row_slots`) into `out`. A row over several slots takes the tightest. Kind -1: no track, but the
    /// gap the line's type keeps (`LineSvc::max_tph`).
    fn row_limits(&self, l: usize, day: usize, rows: &[(usize, Vec<usize>)], most: &[(f64, u32); SLOTS], paired: &[(f64, u32); SLOTS], out: &mut [f64]) {
        let limit_s = TrackWorld::limit_s;
        let caps = self.w.count_caps(l, day, rows, most, paired);
        for (row, (_, slots)) in rows.iter().enumerate() {
            let base = row * HELD_STRIDE;
            out[base + HELD_CAP] = caps[row].unwrap_or(0) as f64;
            if let Some(s) = slots.iter().copied().filter(|&s| most[s].0.is_finite()).max_by(|&a, &b| limit_s(most[a].0).total_cmp(&limit_s(most[b].0))) {
                let (tph, r) = most[s];
                let (kind, node, x, y) = if r == u32::MAX { (-1.0, -1.0, 0.0, 0.0) } else { self.limit_place(r) };
                let box_s = match crate::track::world::shown_headway(limit_s(tph), self.w.net.line_tph_on(l, day, s) > 0.0) { 0 => f64::INFINITY, h => h as f64 };
                out[base + HELD_LIMIT..base + HELD_CAP].copy_from_slice(&[box_s, kind, node, x, y]);
            }
        }
    }

    /// T-3542: `markers` in demand period `period` (0-4): at the slot serving it.
    pub fn markers_in(&self, period: usize) -> Vec<f64> {
        self.markers_at(self.w.net.period_slot()[period.min(4)])
    }
    /// T-4794: `markers_in`'s rows for every flat junction and crossing with trains through it, at any utilisation (the
    /// markers only from 75%), for the hover of their marks.
    pub fn flat_loads_in(&self, period: usize) -> Vec<f64> {
        let (cap, level) = (&self.w.svc.cap, self.w.net.period_slot()[period.min(4)]);
        let flat = |r: &usize| matches!(cap.res[*r].kind, crate::track::capacity::ResKind::Junction | crate::track::capacity::ResKind::Crossing) && cap.rho[*r][level] > 0.0;
        self.marker_rows(level, (0..cap.res.len()).filter(flat))
    }
    /// T-4178: the turns partway that limit their line (`Capacity::turn_limits`): `[line, node, the most trains an
    /// hour the turn lets the line run]` for each.
    pub fn turn_limits(&self) -> Vec<f64> {
        let lines = &self.w.svc.lines;
        // a line's own end is the last node of the run turning there; any other turn is partway
        let partway = |l: u32, r: u8, n: u32| lines.get(l as usize).and_then(|ls| ls.runs.get(r as usize)).is_some_and(|run| run.nodes.last() != Some(&n));
        self.w.svc.cap.turn_limits(&self.w.net, partway).into_iter().flat_map(|(l, n, t)| [l as f64, n as f64, t]).collect()
    }
    /// T-3542: `full_track` in demand period `period` (0-4).
    pub fn full_track_in(&self, period: usize) -> Vec<f64> {
        self.full_track_at(self.w.net.period_slot()[period.min(4)])
    }

    /// T-1966: the conflicts the map's train guard holds trains at: `[flat crossings, per crossing:
    /// edge 1, where it is along edge 1 from its node a (0..1), edge 2, along edge 2; junction
    /// pairs, per pair: node, one move's arriving and leaving path entries, the other's]`.
    pub fn guard_conflicts(&mut self) -> Vec<f64> {
        // (T-4299: the junction pairs kept per node, `wasm/kept.rs`)
        self.kept_now();
        self.kept.conflicts(&self.w)
    }

    /// T-3202: the two-way single-track stretches between passing points (the capacity's single-track
    /// sections) the map's train guard keeps trains of opposite directions off together: `[count, per
    /// stretch: number of edges, its edges]`.
    pub fn guard_singles(&self) -> Vec<f64> {
        let cap = &self.w.svc.cap;
        let mut out = vec![0.0];
        for r in 0..cap.res.len() {
            if cap.res[r].kind != crate::track::capacity::ResKind::SingleTrack {
                continue;
            }
            let mut es = cap.track_edges(&self.w.net, r);
            es.sort_unstable();
            es.dedup();
            out.push(es.len() as f64);
            out.extend(es.iter().map(|&e| e as f64));
            out[0] += 1.0;
        }
        out
    }

    /// T-5801: each running rail line's platform spans along its live runs, for the map's train guard:
    /// `[rows, per (line, run) row (line * 2 + run): span count, from, to, ...]` in that run's offsets (m).
    pub fn guard_platforms(&mut self) -> Vec<f64> {
        self.kept_now();
        self.kept.platforms()
    }

    /// The flat junctions (no flyover, no station) and flat crossings a line's route passes, in
    /// route order (T-629): per mark `[4 junction | 5 crossing, the stop it follows, how far on
    /// to the next stop 0..1, x, y, number of other lines there, those lines' numbers]`. Other
    /// lines: those through the junction's node, or on the crossing edge.
    pub fn line_marks(&self, line: u32) -> Vec<f64> {
        let (net, svc) = (&self.w.net, &self.w.svc);
        let Some(ls) = self.svc_line(line) else { return vec![] };
        let run = &ls.runs[0];
        if run.stop_idx.len() < 2 {
            return vec![];
        }
        let stop_s: Vec<f64> = run.stop_idx.iter().map(|&k| run.node_s[k as usize]).collect();
        let place = |s: f64| -> (usize, f64) {
            let g = stop_s.partition_point(|&a| a <= s).saturating_sub(1).min(stop_s.len() - 2);
            (g, ((s - stop_s[g]) / (stop_s[g + 1] - stop_s[g]).max(1e-9)).clamp(0.0, 1.0))
        };
        let others = |uses: &dyn Fn(&crate::track::service::Run) -> bool| -> Vec<f64> {
            (0..svc.lines.len()).filter(|&o| o != line as usize && self.svc_live(o as u32, &svc.lines[o]) && uses(&svc.lines[o].runs[0])).map(|o| o as f64).collect()
        };
        // T-3745: only where something could hold this line's trains: a junction move of its own that
        // crosses another move some line runs, a crossing with a line on its other edge
        let pairs = crate::track::capacity::move_conflicts(net, &svc.lines);
        let used = crate::track::capacity::edges_in_use(net, &svc.lines);
        // its moves through junctions over every run, so its other direction's crossing counts too
        let mut mine = std::collections::HashSet::new();
        for r in ls.runs.iter().take(ls.live_runs()) {
            for k in 1..r.nodes.len().saturating_sub(1) {
                mine.insert((r.nodes[k], net.d_pentry(r.segs[k - 1]), net.d_pentry(r.segs[k])));
            }
        }
        let mut marks: Vec<(f64, [f64; 5], Vec<f64>)> = vec![];
        // a looped route passes a junction or crossing twice: drawn once, at its first pass
        let mut seen_nodes = std::collections::HashSet::new();
        for k in 1..run.nodes.len().saturating_sub(1) {
            let n = run.nodes[k];
            let i = n as usize;
            if net.port_count(n) < 3 || net.node_flying[i] || net.platform_len(i as u32) > 0 {
                continue;
            }
            let s = run.node_s[k];
            if !pairs.iter().any(|(c0, c)| *c0 == n && [[c[0], c[1]], [c[2], c[3]]].iter().any(|m| mine.contains(&(n, m[0], m[1])))) {
                continue;
            }
            if s <= stop_s[0] || s >= stop_s[stop_s.len() - 1] || !seen_nodes.insert(n) {
                continue;
            }
            let (g, f) = place(s);
            marks.push((s, [4.0, g as f64, f, net.node_x[i], net.node_y[i]], others(&|r| r.nodes.contains(&n))));
        }
        for c in net.crossings.iter().filter(|c| matches!(c.kind, CrossKind::Flat(_))) {
            let mut best: Option<(f64, Vec<f64>)> = None;
            for (own, s_own, other) in [(c.e1, c.s1, c.e2), (c.e2, c.s2, c.e1)] {
                // (of a track cut inside its piece, the part the crossing lies on)
                let Some((j, a)) = run.segs.iter().enumerate().find_map(|(j, &p)| if net.d_piece(p.edge()) == own { run.along(net, j, s_own).map(|a| (j, a)) } else { None }) else { continue };
                if used.binary_search(&other).is_err() {
                    continue;
                }
                let s = run.seg_off[j] + a;
                if s <= stop_s[0] || s >= stop_s[stop_s.len() - 1] || best.as_ref().is_some_and(|b| b.0 <= s) {
                    continue;
                }
                best = Some((s, others(&|r| r.segs.iter().any(|&p| net.d_piece(p.edge()) == other))));
            }
            if let Some((s, lines)) = best {
                let (g, f) = place(s);
                marks.push((s, [5.0, g as f64, f, c.x, c.y], lines));
            }
        }
        for d in crate::track::capacity::crossover_diamonds(net) {
            let mut best: Option<(f64, Vec<f64>)> = None;
            for (own, s_own, t_own, other, t_other) in [
                (d.e1, d.s1, d.track1, d.e2, d.track2),
                (d.e2, d.s2, d.track2, d.e1, d.track1),
            ] {
                let Some((j, a)) = run.segs.iter().enumerate().find_map(|(j, &p)| {
                    if net.d_piece(p.edge()) == own && net.d_track(p.edge()) == t_own {
                        run.along(net, j, s_own).map(|a| (j, a))
                    } else {
                        None
                    }
                }) else {
                    continue;
                };
                if !crate::track::capacity::track_in_use(net, &svc.lines, other, t_other) {
                    continue;
                }
                let s = run.seg_off[j] + a;
                if s <= stop_s[0] || s >= stop_s[stop_s.len() - 1] || best.as_ref().is_some_and(|b| b.0 <= s) {
                    continue;
                }
                best = Some((s, others(&|r| r.segs.iter().any(|&p| net.d_live(p.edge()) && net.d_track(p.edge()) == t_other))));
            }
            if let Some((s, lines)) = best {
                let (g, f) = place(s);
                marks.push((s, [5.0, g as f64, f, d.x, d.y], lines));
            }
        }
        marks.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut out = vec![];
        for (_, head, lines) in marks {
            out.extend_from_slice(&head);
            out.push(lines.len() as f64);
            out.extend(lines);
        }
        out
    }
}

impl TrackApi {
    /// `line_delays_in` at a demand level.
    #[cfg(test)]
    pub fn line_delays(&self, line: u32, level: usize) -> Vec<f64> {
        self.line_delays_at(line, self.w.net.row_slot(line as usize, level.min(ROWS - 1)))
    }

    // The board and chart must name the same editable departures, even in past hours.
    fn schedule_trips(&self, l: usize, t0: f64, t1: f64) -> (Vec<crate::track::service::Trip>, Option<f64>) {
        let (net, svc) = (&self.w.net, &self.w.svc);
        if net.daily_of(l).is_some() {
            (svc.line_trips_stored(net, l, t0, t1), None)
        } else {
            (svc.line_trips(net, l, t0, t1), svc.eras_of(l).last().map(|e| e.until))
        }
    }

    /// Rail-aware sampler over `[s_lo, s_hi]` of `(line, run)`, building each entry's lead-moved rail(s) once.
    pub(super) fn run_sampler(&self, line: u32, run: usize, s_lo: f64, s_hi: f64) -> RunSampler<'_> {
        let net = &self.w.net;
        let ls = &self.w.svc.lines[line as usize];
        let r = &ls.runs[run];
        if (net.route_points(line).is_some() && ls.bus.is_some()) || r.segs.is_empty() {
            return RunSampler { net, svc: &self.w.svc, line, run, len: r.len, seg_lo: 0, seg_hi: 0, last: std::cell::Cell::new(0), pairs: vec![] };
        }
        let seg_lo = r.seg_off.partition_point(|&o| o <= s_lo).saturating_sub(1).min(r.segs.len() - 1).saturating_sub(1);
        let seg_hi = (r.seg_off.partition_point(|&o| o <= s_hi).saturating_sub(1) + 1).min(r.segs.len() - 1);
        let mut pieces: Vec<u32> = (seg_lo..=seg_hi).map(|k| net.d_piece(r.segs[k].edge())).collect();
        pieces.sort_unstable();
        pieces.dedup();
        let leads = net.leads_at(&pieces);
        let pairs = (seg_lo..=seg_hi).map(|k| super::polylines::line_entry_pair(net, ls, run, k, &leads)).collect();
        RunSampler { net, svc: &self.w.svc, line, run, len: r.len, seg_lo, seg_hi, last: std::cell::Cell::new(seg_lo), pairs }
    }

    /// `markers`' rows for resources `rs` at slot `level`.
    fn marker_rows(&self, level: usize, rs: impl Iterator<Item = usize>) -> Vec<f64> {
        let (cap, net) = (&self.w.svc.cap, &self.w.net);
        rs.flat_map(|r| -> [f64; MARKER_STRIDE] {
            let (res, rho, d) = (&cap.res[r], cap.rho[r][level], cap.delay[r][level]);
            // T-2935: a whole train, as the line panel counts them; a part train still runs some of the time
            let held = rho >= FULL_RHO && cap.limits(r) && cap.users_of(r).iter().any(|u| cap.caps(r, u) && self.waiting(u.line, level) >= 0.99);
            [res.x, res.y, rho, d, cap.display_kind(net, r) as f64, cap.trains(net, r, level), held as u8 as f64, EndWhy::code(cap.end_why(r))]
        })
        .collect()
    }
    fn push_phases(&self, line: usize, out: &mut Vec<f32>) {
        let Some(l) = self.svc_geom(line as u32) else { return };
        let mut push = |r: usize, p| out.extend(l.drawn_phases(r, p).iter().flat_map(|p| [p.t as f32, p.s as f32, p.v as f32, p.a as f32]));
        for r in 0..2 {
            for k in 0..SLOTS {
                push(r, &l.runs[r].prof[k]);
                // T-3346 stage 2: its variants after it, as `profile_meta` counts them
                if self.w.net.slot_worked(k) {
                    for x in l.runs[r].vars[k].iter() {
                        push(r, &x.prof);
                    }
                }
            }
        }
    }
}

/// Cached rail sampler for `TrackApi::run_samples` and its tests.
pub(super) struct RunSampler<'a> {
    net: &'a Network,
    svc: &'a crate::track::service::Service,
    line: u32,
    run: usize,
    len: f64,
    seg_lo: usize,
    seg_hi: usize,
    last: std::cell::Cell<usize>,
    pairs: Vec<(super::polylines::EntryAt<'a>, Option<crate::track::drawn::Rail<'a>>)>,
}

impl RunSampler<'_> {
    pub(super) fn sample(&self, s: f64) -> crate::track::service::bends::SamplePt {
        self.sample_with_heading(s).0
    }

    /// `(SamplePt, travel_heading)` at distance `s` along the run (`travel_heading` is the piece's heading in the
    /// entry's travel direction; 0 for bus/ferry).
    pub(super) fn sample_with_heading(&self, s: f64) -> (crate::track::service::bends::SamplePt, f64) {
        use crate::track::service::bends::SamplePt;
        let s = s.min(self.len);
        if self.pairs.is_empty() {
            return (SamplePt::plain(self.svc.position(self.net, self.line, self.run, s)), 0.0);
        }
        let r = &self.svc.lines[self.line as usize].runs[self.run];
        let mut i = self.last.get();
        while i < self.seg_hi && r.seg_off[i + 1] <= s {
            i += 1;
        }
        while i > self.seg_lo && r.seg_off[i] > s {
            i -= 1;
        }
        self.last.set(i);
        let d = (s - r.seg_off[i]).clamp(0.0, r.seg_len(i));
        let (entry, other) = &self.pairs[i - self.seg_lo];
        let cs = entry.piece_s(d).clamp(0.0, entry.rail.len());
        if let Some(partner) = other {
            let sgn = if entry.dir == 0 { 1.0 } else { -1.0 };
            let (x, y, th, ox, oy, side) = if partner.e == entry.rail.e {
                let c = entry.rail.centre_at(cs);
                let o1 = entry.rail.off_at(cs);
                let o2 = partner.off_at(cs);
                let (x, y, th) = c.at_off(o1);
                let (ox, oy, _) = c.at_off(o2);
                (x, y, th, ox, oy, sgn * 0.5 * o1.gap(o2))
            } else {
                let (x, y, th) = entry.rail.pos_at(cs);
                let (ox, oy, _) = partner.pos_at(cs);
                // two pieces' lines may run apart, so the gap comes from where the rails lie
                let (dx, dy) = (crate::track::frame::wrap_dx(x - ox), y - oy);
                (x, y, th, ox, oy, sgn * 0.5 * (dy * th.cos() - dx * th.sin()) / self.net.k_at(y))
            };
            let travel_th = if entry.dir == 0 { th } else { th + std::f64::consts::PI };
            (SamplePt { x: 0.5 * (x + ox), y: 0.5 * (y + oy), side, own: (x, y), other: Some((ox, oy)) }, travel_th)
        } else {
            let (x, y, th) = entry.pos_at(d);
            let travel_th = if entry.dir == 0 { th } else { th + std::f64::consts::PI };
            let other = (self.net.edge_tracks[entry.rail.e as usize] == 1).then_some((x, y));
            (SamplePt { x, y, side: 0.0, own: (x, y), other }, travel_th)
        }
    }
}

/// Sample a path list's own rail at uniform spacing (`<= step` m) into flat `[x0, y0, ...]` plane coordinates,
/// reusing `EntryAt::pos_at` and `polylines::path_entries` (with `ends = [before_first, after_last]` for leads).
pub(super) fn sample_path_points(
    net: &Network,
    entries: &[crate::track::net::PathEntry],
    windows: &[[f64; 2]],
    ends: [Option<crate::track::compile::TrackId>; 2],
    step: f64,
) -> Vec<f64> {
    if entries.is_empty() || !(step > 0.0) {
        return vec![];
    }
    let mut pieces: Vec<u32> = entries.iter().map(|&p| crate::track::net::path_edge(p)).collect();
    pieces.sort_unstable();
    pieces.dedup();
    let leads = net.leads_at(&pieces);
    let drawn = super::polylines::path_entries(net, entries, windows, ends, &leads);
    if drawn.is_empty() {
        return vec![];
    }
    let mut offs = Vec::with_capacity(drawn.len() + 1);
    offs.push(0.0);
    for e in &drawn {
        let len = (e.window[1] - e.window[0]).max(0.0);
        offs.push(offs.last().unwrap() + len);
    }
    let total = *offs.last().unwrap();
    let n = ((total / step).ceil() as usize).max(1) + 1;
    let mut pts = Vec::with_capacity(n * 2);
    let mut seg = 0usize;
    for i in 0..n {
        let s = total * (i as f64 / (n - 1) as f64);
        while seg + 1 < drawn.len() && offs[seg + 1] <= s {
            seg += 1;
        }
        let seg_len = (offs[seg + 1] - offs[seg]).max(0.0);
        let (x, y, _) = drawn[seg].pos_at((s - offs[seg]).clamp(0.0, seg_len));
        pts.push(x);
        pts.push(y);
    }
    pts
}

/// The profile index of a trip of `line` on this run, slot and variant (T-3346 stage 2).
fn profile_index(line: u32, (run, slot, var): (u8, u8, u8)) -> u32 {
    ((line * 2 + run as u32) * SLOTS as u32 + slot as u32) * PROFILE_VARS as u32 + var as u32
}

/// A trip as `TrackApi::trips` gives it.
fn trip_row(t: &crate::track::service::Trip, epoch: f64) -> [f32; 4] {
    let next = t.next.map_or(f32::NAN, |_| profile_index(t.line, t.next_prof) as f32);
    [profile_index(t.line, (t.run, t.level, t.var)) as f32, (t.draw - epoch) as f32, (t.end - epoch) as f32, next]
}

const LINE_TRIP_STRIDE: u32 = 10;

/// T-4597/T-4915: who moved trip `t`, as `line_trips` gives it: 0 nobody, 1 the player (`MoveKind::Own`), 2 with a train timed to it
/// (`With`), 3 the 90 s gap (`Gap`), 4 auto-space (`Auto`), plus for a gap move the other line's parent id and its departure time
/// at the shared stop (game seconds of day; NaN for none). The move is the one `moves::secs` took for it, from the moves of
/// the pattern it ran (the era's it left in, else the line's now): of its run, the nearest its key within half its headway.
fn moved_info(svc: &crate::track::service::Service, net: &Network, t: &crate::track::service::Trip) -> (u8, f64, f64) {
    use crate::track::moves::{self, MoveKind};
    if t.moved == 0.0 {
        return (0, f64::NAN, f64::NAN);
    }
    let l = t.line as usize;
    let (mv, lat) = match svc.eras_of(l).iter().find(|e| t.dep < e.until) {
        Some(e) => (e.moves.clone(), e.lat.clone()),
        None => match svc.lattice(net, l) {
            Some(lat) => (svc.moves_of(l), lat),
            None => return (0, f64::NAN, f64::NAN),
        },
    };
    let k = moves::key_of(t.dep, lat.shift + lat.lead);
    mv.iter()
        .filter(|m| m.run == t.run && m.row as usize == lat.row_at(t.dep) && moves::apart(m.at, k) < 0.5 * t.hw)
        .min_by(|a, b| moves::apart(a.at, k).total_cmp(&moves::apart(b.at, k)))
        .map_or((0, f64::NAN, f64::NAN), |m| {
            let by = match m.kind {
                MoveKind::Own => 1,
                MoveKind::With => 2,
                MoveKind::Gap => 3,
                MoveKind::Auto => 4,
            };
            if m.kind == MoveKind::Gap && m.other_line != u32::MAX {
                (by, m.other_line as f64, m.other_at as f64)
            } else {
                (by, f64::NAN, f64::NAN)
            }
        })
}

/// T-4116: what bin/edit_fuzz checks after every edit (native builds only, not in the WASM interface).
#[cfg(not(target_arch = "wasm32"))]
impl TrackApi {
    /// Per running line whose live runs name a dead derived edge (`d_live`: no live track, or a cut part gone): the line,
    /// the run and the entry's index.
    pub fn stale_runs(&self) -> Vec<(u32, usize, usize)> {
        let n = &self.w.net;
        let mut out = vec![];
        for (l, ls) in self.w.svc.lines.iter().enumerate() {
            if !ls.ok || ls.is_bus() {
                continue;
            }
            for (r, run) in ls.runs.iter().take(ls.live_runs()).enumerate() {
                if let Some(k) = run.segs.iter().position(|x| !n.d_live(x.edge())) {
                    out.push((l as u32, r, k));
                }
            }
        }
        out
    }

    /// Per line the network has (not broken) whose path names a track or part its piece does not have: the line, 9 and
    /// the entry's index (a colour change re-checks the path and is refused then).
    pub fn bad_paths(&self) -> Vec<(u32, usize, usize)> {
        let n = &self.w.net;
        (0..n.line_count() as u32)
            .filter(|&l| n.line_ok(l) && !n.line_broken[l as usize] && !n.is_bus(l) && !n.is_ferry(l))
            .filter_map(|l| n.line_path(l).iter().position(|&p| n.d_entry(p).is_none()).map(|k| (l, 9, k)))
            .collect()
    }
}

impl TrackWorld {
    pub(super) fn line_broken(&self, id: u32) -> bool {
        self.net.line_ok(id) && self.net.line_broken[id as usize]
    }

    /// Stored service can predate a removal, a break or a cut to fewer than two stops. Buses store stops separately.
    pub(super) fn svc_any(&self, l: u32) -> Option<&crate::track::service::LineSvc> {
        (self.net.line_ok(l) && !self.net.line_broken[l as usize] && (self.net.is_bus(l) || self.net.line_stops(l).len() >= 2))
            .then(|| self.svc.lines.get(l as usize)).flatten()
    }

    /// Phase counts and phase data must describe the same service even before an answered edit settles.
    pub(super) fn svc_geom(&self, l: u32) -> Option<&crate::track::service::LineSvc> {
        self.svc_any(l).filter(|s| s.ok && !(self.owes() && s.stale(&self.net)))
    }
}

impl TrackApi {
    /// A line's service as the readers answer it: none for a line not running, nor while it is owed by an answered
    /// edit or its runs name track an answered edit took away (T-4272, T-6460) until rebuilt: no reader pairs new
    /// stops with old times or looks up a piece under a dead entry.
    pub(super) fn svc_line(&self, l: u32) -> Option<&crate::track::service::LineSvc> {
        self.w.svc.lines.get(l as usize).filter(|s| self.svc_live(l, s))
    }

    /// While the old track segments are live, keep phases, service figures, loop direction and
    /// drawing (`line_polylines_in`, `line_run_rows`) aligned with the trains still sampled by `run_samples`.
    pub(super) fn svc_geom(&self, l: u32) -> Option<&crate::track::service::LineSvc> {
        self.w.svc_geom(l)
    }

    /// A line's service where run `run` is drawn: a one-way line's return run is not kept up to date (T-4116: its entries
    /// can name track an edit removed), so it is none. A bus or ferry line has no track segments and samples its drawn route.
    pub(super) fn drawn_run(&self, l: u32, run: usize) -> Option<&crate::track::service::LineSvc> {
        self.svc_line(l).filter(|s| run < s.live_runs() && if s.is_bus() { self.w.net.route_points(l).is_some() } else { !s.runs[run].segs.is_empty() })
    }

    /// `drawn_run` backed by `svc_geom`, for train-position sampling (`run_samples`) and `terminal_alt_ends` while a line is owed.
    pub(super) fn drawn_geom(&self, l: u32, run: usize) -> Option<&crate::track::service::LineSvc> {
        self.svc_geom(l).filter(|s| run < s.live_runs() && if s.is_bus() { self.w.net.route_points(l).is_some() } else { !s.runs[run].segs.is_empty() })
    }

    /// `svc_line`'s test, for the readers going over every line's service.
    pub(super) fn svc_live(&self, l: u32, s: &crate::track::service::LineSvc) -> bool {
        !self.line_broken(l) && s.ok && !(self.w.owes() && (self.w.owed_line(l) || s.stale(&self.w.net)))
    }

    /// T-3780: shared iterator over every scheduled departure of every running line (rail, tram,
    /// bus, ferry) stopping at any node in `nodes` in `[t0, t1)`. One copy per rule so
    /// `station_timetable` and `station_departure_counts` never drift.
    #[allow(clippy::too_many_arguments)]
    fn for_station_departures(
        &self,
        nodes: &[u32],
        t0: f64,
        t1: f64,
        need_bearing: bool,
        mut f: impl FnMut(f64, u32, u8, usize, f64, u32, f64, usize),
    ) {
        if nodes.is_empty() {
            return;
        }
        let (net, svc) = (&self.w.net, &self.w.svc);
        let mut stops: Vec<(usize, usize, u32, f64)> = vec![];
        for l in 0..svc.lines.len() as u32 {
            let Some(ls) = self.svc_line(l).filter(|s| s.running) else { continue };
            stops.clear();
            for r in 0..ls.live_runs() {
                if let Some(plan) = ls.bus.as_ref() {
                    let n = plan.stops.len();
                    for k in (0..n.saturating_sub(1)).filter(|&k| !ls.runs[r].passes(k)) {
                        let idx = if r == 0 { k } else { n - 1 - k };
                        let Some(nd) = plan.stops[idx].station.filter(|nd| nodes.contains(nd)) else { continue };
                        let theta = if !need_bearing {
                            0.0
                        } else {
                            let nxt = if r == 0 { k + 1 } else { n - 2 - k };
                            // Mid-line bus/ferry uses prev -> next so opposite runs stay exact opposites;
                            // terminals use stop -> next stop (the actual departure bearing).
                            let through = (k > 0).then(|| {
                                let prev = if r == 0 { k - 1 } else { n - k };
                                let (a, b) = (&plan.stops[prev], &plan.stops[nxt]);
                                (crate::track::frame::wrap_dx(b.x - a.x), b.y - a.y)
                            }).filter(|&(dx, dy)| dx.hypot(dy) > 1e-6);
                            let (dx, dy) = through.unwrap_or_else(|| {
                                let (a, b) = (&plan.stops[idx], &plan.stops[nxt]);
                                (crate::track::frame::wrap_dx(b.x - a.x), b.y - a.y)
                            });
                            if dx.hypot(dy) > 1e-6 { dy.atan2(dx) } else if r == 0 { 0.0 } else { std::f64::consts::PI }
                        };
                        stops.push((r, k, nd, theta));
                    }
                } else {
                    let run = &ls.runs[r];
                    let n = run.stop_idx.len();
                    for k in 0..n.saturating_sub(1) {
                        if run.passes(k) || run.away.iter().any(|x| x.0 as usize == k) {
                            continue;
                        }
                        let Some(nd) = ls.stop_node(r, k).filter(|nd| nodes.contains(nd)) else { continue };
                        let theta = if !need_bearing {
                            0.0
                        } else {
                            // T-5131: terminal stops infer direction from the bearing toward the next stop
                            // rather than a short/curved platform stub tangent; mid-line stops keep local
                            // track tangent so opposite runs always land in opposite columns.
                            let terminal_bearing = (!ls.is_loop() && k == 0)
                                .then(|| ls.stop_node(r, k + 1))
                                .flatten()
                                .filter(|&nxt| net.node_ok(nxt))
                                .map(|nxt| (crate::track::frame::wrap_dx(net.node_x[nxt as usize] - net.node_x[nd as usize]), net.node_y[nxt as usize] - net.node_y[nd as usize]))
                                .filter(|&(dx, dy)| dx.hypot(dy) > 1e-6)
                                .map(|(dx, dy)| dy.atan2(dx));
                            terminal_bearing.unwrap_or_else(|| {
                                if run.segs.is_empty() {
                                    return if r == 0 { 0.0 } else { std::f64::consts::PI };
                                }
                                let out_s = run.stop_s.get(k).copied().unwrap_or(0.0) + run.jump.get(k).copied().unwrap_or(0.0);
                                let (e, seg_dir, d) = svc.segment_at(net, l, r, (out_s + 0.5).min(run.len));
                                let th = geom::pos_at(net.edge_pieces(e), d).2;
                                if seg_dir == 0 { th } else { th + std::f64::consts::PI }
                            })
                        };
                        stops.push((r, k, nd, theta));
                    }
                }
            }
            if stops.is_empty() {
                continue;
            }
            let slot = count_slot(net, ls, l);
            for t in svc.line_trips(net, l as usize, t0, t1) {
                let p = ls.prof_of(t.run as usize, t.level as usize, t.var);
                for &(r, k, nd, theta) in &stops {
                    if r != t.run as usize {
                        continue;
                    }
                    let at = t.draw + p.dep.get(k).copied().unwrap_or(0.0);
                    if at >= t0 && at < t1 {
                        f(at, l, t.run, k, theta, nd, t.draw, slot);
                    }
                }
            }
        }
    }
}

/// T-5131: primary axis (radians, normalized with `right_of`) inferred from actual departure
/// bearings (handles ferry ports whose `node_heading` is 0 and curved/stub terminal approaches),
/// falling back to `nodes[0]`'s departure bearing on an exact perpendicular tie and to `station_axis`
/// when there are no departures.
fn departures_axis(net: &Network, nodes: &[u32], rows: &[(f64, u32, u8, usize, f64, u32, f64)]) -> f64 {
    let mut c = 0.0;
    let mut s = 0.0;
    for &(_, _, _, _, theta, _, _) in rows {
        c += (2.0 * theta).cos();
        s += (2.0 * theta).sin();
    }
    if c.hypot(s) > 1e-6 {
        return platpic::right_of(0.5 * s.atan2(c));
    }
    if let Some(&lead) = nodes.first() {
        if let Some(&(_, _, _, _, theta, _, _)) = rows.iter().find(|r| r.5 == lead) {
            return platpic::right_of(theta);
        }
    }
    station_axis(net, nodes)
}

/// Primary axis (radians, normalized with `right_of`) for a station or complex's stop nodes:
/// platform-weighted axial circular mean over rail/tram nodes (falling back to all valid nodes
/// when none are rail/tram, and to `nodes[0]` on an exact perpendicular tie).
fn station_axis(net: &Network, nodes: &[u32]) -> f64 {
    let mut c = 0.0;
    let mut s = 0.0;
    let mut any_rail = false;
    for &m in nodes {
        if !net.node_ok(m) || net.station_berth(m).is_some() || net.station_road(m).is_some() {
            continue;
        }
        any_rail = true;
        let w = net.node_platforms(m).count().max(1) as f64;
        let h = net.node_heading[m as usize];
        c += w * (2.0 * h).cos();
        s += w * (2.0 * h).sin();
    }
    if !any_rail {
        for &m in nodes {
            if !net.node_ok(m) {
                continue;
            }
            let h = net.node_heading[m as usize];
            c += (2.0 * h).cos();
            s += (2.0 * h).sin();
        }
    }
    if c.hypot(s) > 1e-6 {
        platpic::right_of(0.5 * s.atan2(c))
    } else {
        nodes.iter().copied().find(|&m| net.node_ok(m)).map_or(0.0, |m| platpic::right_of(net.node_heading[m as usize]))
    }
}

/// Map outgoing heading `theta` to column 0 (aligned with `axis`) or 1 (opposite). Exact 90°
/// perpendiculars split deterministically by `sin` so opposite runs always land in opposite columns.
fn dir_against(theta: f64, axis: f64) -> u8 {
    let d = theta - axis;
    let c = d.cos();
    if c.abs() > 1e-6 {
        if c >= 0.0 { 0 } else { 1 }
    } else if d.sin() >= 0.0 {
        0
    } else {
        1
    }
}

/// A line's place in `station_departure_counts`.
fn count_slot(net: &Network, ls: &crate::track::service::LineSvc, parent: u32) -> usize {
    if ls.is_bus() && !ls.ferry {
        TrainType::ALL.len()
    } else {
        net.line_type(parent) as usize
    }
}

#[cfg(test)]
mod station_timetable_tests {
    use super::*;
    use crate::track::wasm::test_util::tool_station;

    fn mk_api() -> TrackApi {
        let mut a = TrackApi::new(-74.0, 40.7, true);
        a.set_cash(1e6);
        a
    }

    #[test]
    fn single_station_and_complex_perpendicular_axis() {
        let mut a = mk_api();
        // East-west line: 3 stations at x = 0, 2000, 4000 (y = 0)
        let mut ew = vec![];
        for i in 0..2 {
            let from = if i == 0 { [0.0, 0.0, 0.0, 0.0, -1.0] } else { [1.0, ew[i] as f64, 0.0, 0.0, 0.0] };
            let ends: Vec<f64> = from.iter().chain([0.0, 0.0, (i + 1) as f64 * 2000.0, 0.0, -1.0].iter()).copied().collect();
            assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
            if i == 0 {
                ew.push(a.nodes_info()[0] as u32);
            }
            ew.push(a.route_end());
        }
        let ew: Vec<u32> = ew.iter().enumerate().map(|(i, &n)| tool_station(&mut a, n, 200, &format!("EW{i}"))).collect();
        // North-south line at level -2 (under EW): 3 stations at x = 2000, y = -1900, 100, 2100 (middle near EW1; spaced
        // as EW's so both run the same timetable and the complex's departures tie exactly)
        let mut ns = vec![];
        for (i, y) in [-1900.0, 100.0, 2100.0].iter().enumerate() {
            if i == 0 {
                continue;
            }
            let from = if i == 1 { [0.0, 0.0, 2000.0, -1900.0, -2.0] } else { [1.0, ns[i - 1] as f64, 0.0, 0.0, 0.0] };
            let ends: Vec<f64> = from.iter().chain([0.0, 0.0, 2000.0, *y, -2.0].iter()).copied().collect();
            assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
            if i == 1 {
                ns.push(a.route_end() - 1);
            }
            ns.push(a.route_end());
        }
        let ns: Vec<u32> = ns.iter().enumerate().map(|(i, &n)| tool_station(&mut a, n, 200, &format!("NS{i}"))).collect();

        let l_ew = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l_ew, &ew, 2, 2, 1, 0, 0, "EW".into()), 0, "{}", a.issues());
        let l_ns = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l_ns, &ns, 2, 2, 1, 0, 0, "NS".into()), 0, "{}", a.issues());
        assert_eq!(a.construct_all(), 0, "{}", a.issues());

        let t0 = 4.0 * 3600.0;
        let t1 = t0 + 86400.0;

        // Single middle station EW1: both directions present, totals == board rows
        let tt_mid = a.station_timetable(&[ew[1]], t0, t1);
        let cnt_mid = a.station_departure_counts(&[ew[1]], t0, t1);
        let n_mid = (tt_mid.len() - 1) / 7;
        assert!(n_mid > 0);
        assert_eq!(cnt_mid[TrainType::Train as usize] as usize, n_mid);
        assert_eq!(cnt_mid.iter().sum::<f64>() as usize, n_mid);
        let dirs: std::collections::HashSet<u8> = (0..n_mid).map(|i| tt_mid[1 + i * 7 + 4] as u8).collect();
        assert_eq!(dirs.len(), 2, "middle station should have both directions");

        // Terminus EW0: only 1 direction
        let tt_end = a.station_timetable(&[ew[0]], t0, t1);
        let n_end = (tt_end.len() - 1) / 7;
        assert!(n_end > 0);
        let end_dirs: std::collections::HashSet<u8> = (0..n_end).map(|i| tt_end[1 + i * 7 + 4] as u8).collect();
        assert_eq!(end_dirs.len(), 1, "terminus should have only 1 direction");

        // Complex [EW1, NS1]: exact perpendicular equal-platform tie falls back to nodes[0] (east-west, axis ~ 0)
        let tt_cx = a.station_timetable(&[ew[1], ns[1]], t0, t1);
        let cnt_cx = a.station_departure_counts(&[ew[1], ns[1]], t0, t1);
        let n_cx = (tt_cx.len() - 1) / 7;
        assert_eq!(cnt_cx[TrainType::Train as usize] as usize, n_cx);
        assert!(tt_cx[0].abs() < 0.1 || (tt_cx[0] - std::f64::consts::TAU).abs() < 0.1, "tie-break uses nodes[0] EW axis, got {}", tt_cx[0]);
        // Perpendicular NS line's opposite runs must still land in opposite columns (0 and 1)
        let ns_dirs: std::collections::HashSet<u8> = (0..n_cx)
            .filter(|&i| tt_cx[1 + i * 7 + 1] as u32 == l_ns)
            .map(|i| tt_cx[1 + i * 7 + 4] as u8)
            .collect();
        assert_eq!(ns_dirs.len(), 2, "perpendicular line's opposite runs must land in opposite columns");
    }

    #[test]
    fn bus_line_at_station_counted_and_listed() {
        let mut a = mk_api();
        let ends = [0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 2000.0, 0.0, -1.0];
        assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
        let (n0, n1) = (a.nodes_info()[0] as u32, a.route_end());
        let s0 = tool_station(&mut a, n0, 200, "A");
        tool_station(&mut a, n1, 200, "B");
        assert_eq!(a.construct_all(), 0, "{}", a.issues());

        let bus = a.new_line_id();
        assert_eq!(a.set_bus_line(bus, &[0.0, 0.0, 1.0, 2000.0, 0.0, 1.0], 480, 600, 1200, 0, "Bus1".into()), 0, "{}", a.issues());
        assert_eq!(a.construct_all(), 0, "{}", a.issues());

        let t0 = 4.0 * 3600.0;
        let t1 = t0 + 86400.0;
        let tt = a.station_timetable(&[s0], t0, t1);
        let cnt = a.station_departure_counts(&[s0], t0, t1);
        let n = (tt.len() - 1) / 7;
        assert!(n > 0, "bus line at station A should have departures");
        assert_eq!(cnt[TrainType::ALL.len()] as usize, n, "bus count should match timetable rows");
        assert_eq!(cnt.iter().sum::<f64>() as usize, n);

        // T-4245: line's own departures board works for bus station stops and street stops
        let deps_s0 = a.station_departures(bus, s0, t0, t1);
        assert_eq!(deps_s0.len() / 3, n, "bus station_departures at start station should match station_timetable");
        assert!(deps_s0.chunks_exact(3).all(|c| c[0] == 0.0 && c[1] == 0.0), "start station departures should all be run 0, k 0");
        let bus_stops = a.line_stops(bus);
        assert!(bus_stops.len() >= 3, "2 km bus route should have intermediate street stops");
        let mid_stop = bus_stops[1];
        let deps_mid = a.station_departures(bus, mid_stop, t0, t1);
        let mid_runs: std::collections::HashSet<u8> = deps_mid.chunks_exact(3).map(|c| c[0] as u8).collect();
        assert_eq!(mid_runs, std::collections::HashSet::from([0, 1]), "intermediate bus street stop should depart both ways");
        assert!(!a.line_trips(bus, t0, t1).is_empty(), "bus line_trips should return trips");

        // The question before the station goes names the line, which stops on the street there after.
        assert_eq!(a.removal_report(&[], &[], &[], &[s0], 0), [0.0, bus as f64, 1.0, 0.0, 0.0, 1.0, s0 as f64]);
        assert_eq!(a.delete_pieces(&[], &[s0]), 0, "{}", a.issues());
        a.settle_owed();
        assert!(a.line_stops(bus)[0] >= crate::track::bus::STOP_ID_BASE && !a.line_broken(bus));
        assert_eq!(a.bus_stops(bus)[1..3], [0.0, 0.0]);
    }

    #[test]
    fn terminal_bearing_infers_north_south_for_ferry_and_curved_tram() {
        use crate::track::ferry::K_PORT;
        let mut a = mk_api();
        // Ferry port at (0, 0) going straight north to (0, 2000).
        // Ports have node_heading == 0.0 (east), so axis must come from the ferry's northward bearing.
        assert_eq!(a.add_port(0.0, 0.0, 0.0, 0.0, "SouthPort".into()), 0, "{}", a.issues());
        let p0 = a.last_port();
        assert_eq!(a.add_port(0.0, 2000.0, 0.0, 2000.0, "NorthPort".into()), 0, "{}", a.issues());
        let p1 = a.last_port();
        assert_eq!(a.construct_all(), 0, "{}", a.issues());

        let ferry = a.new_line_id();
        let route = [0.0, 0.0, K_PORT as f64, 3.0, 0.0, 2000.0, K_PORT as f64, 3.0];
        assert_eq!(a.set_ferry_line(ferry, &[p0, p1], &route, 1200, 1200, 1200, 0x1f77b4, "F1".into()), 0, "{}", a.issues());
        assert_eq!(a.construct_all(), 0, "{}", a.issues());

        let t0 = 4.0 * 3600.0;
        let t1 = t0 + 86400.0;
        let tt_port = a.station_timetable(&[p0], t0, t1);
        let deps_port = a.station_departures(ferry, p0, t0, t1);
        assert_eq!(deps_port.len() / 3, (tt_port.len() - 1) / 7, "ferry station_departures should match station_timetable");
        assert!(!a.line_trips(ferry, t0, t1).is_empty(), "ferry line_trips should return trips");
        let ax_port = tt_port[0];
        assert!(
            ax_port >= std::f64::consts::FRAC_PI_4 && ax_port < 3.0 * std::f64::consts::FRAC_PI_4,
            "standalone north-going ferry port should infer north-south axis, got {ax_port}"
        );

        // Tram terminal at (50, 0) whose track leaves heading west for a curve and ends SSW at (-800, -2000).
        // Even if node_heading at the terminal is east-west, its terminal bearing to the next stop is SSW.
        let ends = [0.0, 0.0, 50.0, 0.0, 0.0, 0.0, 0.0, -800.0, -2000.0, 0.0];
        assert_eq!(a.add_route(&ends, &[-400.0, 0.0], 2, false), 0, "{}", a.issues());
        let n_end = a.route_end();
        let n_start = n_end - 1;
        let n_start = tool_station(&mut a, n_start, 100, "TramTerm");
        let n_end = tool_station(&mut a, n_end, 100, "TramSouth");
        let tram = a.new_line_id();
        assert_eq!(a.set_line_with_trains(tram, &[n_start, n_end], 2, 2, 1, 1, 0, "T1".into()), 0, "{}", a.issues());
        assert_eq!(a.construct_all(), 0, "{}", a.issues());

        // Complex [p0, n_start]: ferry goes north (dir 0 = Northbound), tram departs SSW (dir 1 = Southbound).
        let tt_cx = a.station_timetable(&[p0, n_start], t0, t1);
        let ax_cx = tt_cx[0];
        assert!(
            ax_cx >= std::f64::consts::FRAC_PI_4 && ax_cx < 3.0 * std::f64::consts::FRAC_PI_4,
            "complex of north ferry + SSW tram should infer north-south axis, got {ax_cx}"
        );
        let n_cx = (tt_cx.len() - 1) / 7;
        let ferry_dirs: std::collections::HashSet<u8> = (0..n_cx)
            .filter(|&i| tt_cx[1 + i * 7 + 1] as u32 == ferry)
            .map(|i| tt_cx[1 + i * 7 + 4] as u8)
            .collect();
        let tram_dirs: std::collections::HashSet<u8> = (0..n_cx)
            .filter(|&i| tt_cx[1 + i * 7 + 1] as u32 == tram)
            .map(|i| tt_cx[1 + i * 7 + 4] as u8)
            .collect();
        assert_eq!(ferry_dirs, [0].into_iter().collect(), "northbound ferry should be in dir 0 (Northbound)");
        assert_eq!(tram_dirs, [1].into_iter().collect(), "SSW-bound tram should be in dir 1 (Southbound)");
    }
}
