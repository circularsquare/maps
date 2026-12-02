//! Passing tracks (T-2231, notes/T-2228.md 5): where a slower line stops at a station with passing
//! tracks inside a stretch of track a faster line shares with it (`capacity::stretches`), the
//! timetable has its trains wait there for every faster train that would otherwise catch them before
//! the next such station. Worked out train by train over one cycle of both lines' departures, at the
//! relative phase with the least waiting, loss and time held behind faster trains an hour, at the
//! headways the lines keep (`pattern_tph`, `Plan::outcome`): the slower line's mean
//! wait at each passing station becomes a hold at that stop (resource kind 13), the faster line's
//! remaining loss its following loss (kind 11).

use std::sync::{Arc, Mutex};

use super::capacity::{self, active_node_tracks, leave_at, reach_at};
use super::derived::DEntry;
use super::net::Network;
use super::params::SLOTS;
use super::service::{LineSvc, Run};
use super::world::AUTO_SLACK;

/// A slower train standing at a passing station leaves this long after a faster one has passed (s):
/// the faster one clears the far turnout. Behind a slower train stepping aside there, a faster one
/// keeps only this, not the full spacing.
pub const PASS_CLEAR_S: f64 = 60.0;
/// Relative phases tried, per faster headway.
const PHASES: usize = 24;
/// The longest cycle of departures worked out (s), and the most slower headways one may span.
const CYCLE_MAX_S: f64 = 7200.0;
const CYCLE_MAX_K: usize = 12;
/// A line running less often than this is timetabled as if it ran this often (s): a sweep's trains
/// number the longer headway over the shorter, so a rate near zero would take it minutes (T-3238).
/// Its shortest row where that is shorter (T-3542: rows from two hours).
const HEADWAY_MAX_S: f64 = 4.0 * 3600.0;
/// T-4590: the share of each hour the two lines' trains take at the spacing from which a sweep starts trains over the
/// slower run's whole stretch and two headways each side, as all did before: near it a queue clears slowly or never, and
/// the outcome depends on how many trains come first.
const CROWDED: f64 = 0.9;
/// Results kept per plan, by the two lines' rates: room for a settle's last rates on weekdays and on weekends,
/// the weekend service sharing the weekdays' plans (T-4431).
const MEMO: usize = 16;

/// T-3972: a train arriving at station `n` on path entry `x` and stopping there can be passed (`Network::passes_beside`:
/// another track its way parts from its own before the station and meets it after, so a train that does not stop takes
/// it). Overtakes read the tracks; nothing is marked.
pub fn passing_at(net: &Network, n: u32, x: DEntry) -> bool {
    passing_at_for(net, n, x, None)
}

/// T-4858: `passing_at` for a specific faster line `fast` (checking T-3973 track purpose on the bypass track).
pub fn passing_at_for(net: &Network, n: u32, x: DEntry, fast: Option<u32>) -> bool {
    net.platform_len(n) > 0 && active_node_tracks(net, n) > 1 && net.passes_beside_for(x, fast)
}

/// A place along a stretch where either run stops, or its end.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Point {
    /// Free times from reaching the stretch's start: arrival and departure (the same where the
    /// run does not stop), the slower run's and the faster run's.
    pub slow: [f64; 2],
    pub fast: [f64; 2],
    /// A passing station the slower run stops at (never the stretch's end).
    pub passing: bool,
    /// The slower run's stop index here, or -1.
    pub stop: i32,
    pub node: u32,
    /// Offset in the slower run, and in the faster run.
    pub at: f64,
    pub fat: f64,
}

/// What a plan comes to at one pair of rates.
#[derive(Clone, Debug, PartialEq)]
pub struct Outcome {
    /// The faster run's mean loss over the stretch per train (s).
    pub loss: f64,
    /// The slower run's mean wait at each point per train (s).
    pub waits: Vec<f64>,
    /// The slower run's mean loss per train over the stretch besides its waits (s): keeping the
    /// spacing behind a train ahead.
    pub behind: f64,
    /// How long after a slower train a faster one reaches the stretch's start (s, under its headway).
    pub offset: f64,
    /// T-3929: what each of the `PHASES` relative phases tried costs (`Plan::best`'s waiting, loss
    /// and time held an hour, s), from an offset of 0 in steps of a `PHASES`th of the faster
    /// headway `hf`: departure spacing reads it to place a pair whose two directions can't both run
    /// at the best (`spacing::place`). Empty where either line does not run.
    pub costs: Vec<f64>,
    /// Per relative phase tried, the longest any slower train waits and is held (s).
    pub slow: Vec<f64>,
    pub hf: f64,
}

impl Outcome {
    /// `v`, one value per relative phase tried, at an offset of `x` (s), taken as a curve.
    fn curve_at(&self, v: &[f64], x: f64) -> f64 {
        let n = v.len();
        let k = x.rem_euclid(self.hf) / self.hf * n as f64;
        let (i, f) = (k.floor() as usize % n, k - k.floor());
        v[i] * (1.0 - f) + v[(i + 1) % n] * f
    }

    /// How much worse than the best an offset of `x` (s) is, as a share of the worst there is
    /// (0 to 1): 0 where nothing differs.
    pub fn worse_at(&self, x: f64) -> f64 {
        if self.costs.is_empty() || self.hf <= 0.0 {
            return 0.0;
        }
        let (lo, hi) = self.costs.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &c| (a.min(c), b.max(c)));
        if hi - lo < 1e-9 {
            return 0.0;
        }
        (self.curve_at(&self.costs, x) - lo) / (hi - lo)
    }

    /// How much longer the slower train that waits longest at an offset of `x` (s) waits and is
    /// held than the mean at the best, which the round trip is sized on (s).
    pub fn slow_over_at(&self, x: f64) -> f64 {
        if self.slow.is_empty() || self.hf <= 0.0 {
            return 0.0;
        }
        self.curve_at(&self.slow, x) - (self.waits.iter().sum::<f64>() + self.behind)
    }
}

/// One faster run behind one slower run over a shared stretch with a passing station inside.
#[derive(Debug)]
pub struct Plan {
    pub fast: (u32, u8),
    pub slow: (u32, u8),
    /// Each run's stand at the stretch's start (s): slower, faster.
    pub start: [f64; 2],
    /// Where the stretch starts in each run (m): slower, faster.
    pub at: [f64; 2],
    pub points: Vec<Point>,
    /// Per point: the next passing point, or the end.
    next: Vec<usize>,
    /// What a train keeps behind the one ahead (s), at the faster run's speed.
    pub spacing: f64,
    memo: Mutex<Vec<([u32; 3], Arc<Outcome>)>>,
}

/// The plan for path entries `i0..=i1` of the faster run `fr`, shared with the slower run `sr` on
/// `j0..=j1` (bridging any passing `detours` where the two runs parted onto separate tracks or
/// sidings and rejoined), or None where the slower run stops at no passing station strictly inside.
#[allow(clippy::too_many_arguments)]
pub(super) fn plan(net: &Network, fast: (u32, u8), fr: &Run, slow: (u32, u8), sr: &Run, i0: usize, i1: usize, j0: usize, j1: usize, detours: &[capacity::Detour], spacing: f64) -> Option<Plan> {
    let stops = |run: &Run, k: usize| run.stop_idx.iter().position(|&x| x as usize == k).filter(|&j| !run.passes(j));
    let (fa, fb, sa, sb) = (fr.seg_off[i0], fr.node_s[i1 + 1], sr.seg_off[j0], sr.node_s[j1 + 1]);
    let (f0, s0) = (reach_at(fr, fa), reach_at(sr, sa));
    let times = |run: &Run, x: f64, t0: f64, stops: bool| {
        let leave = leave_at(run, x) - t0;
        [if stops { reach_at(run, x) - t0 } else { leave }, leave]
    };
    let mut points = vec![];
    let (mut k, mut j, mut di) = (i0, j0, 0usize);
    while k < i1 {
        if let Some(&d) = detours.get(di).filter(|d| d.f0 == k + 1) {
            // node where the two runs part (end of shared entry k / j)
            let (ss, fs) = (stops(sr, j + 1), stops(fr, k + 1));
            if ss.is_some() || fs.is_some() {
                let node = fr.nodes[k + 1];
                points.push(Point {
                    slow: times(sr, sr.node_s[j + 1], s0, ss.is_some()),
                    fast: times(fr, fr.node_s[k + 1], f0, fs.is_some()),
                    passing: ss.is_some() && passing_at_for(net, node, sr.segs[j], Some(fast.0)),
                    stop: ss.map_or(-1, |x| x as i32),
                    node,
                    at: sr.node_s[j + 1],
                    fat: fr.node_s[k + 1],
                });
            }
            // interior of the passing detour: same-piece 1-to-1 nodes, or a separate-piece siding / two-piece quad
            if d.f1 - d.f0 == d.s1 - d.s0 && (1..d.f1 - d.f0).all(|o| fr.nodes[d.f0 + o] == sr.nodes[d.s0 + o]) {
                for o in 1..d.f1 - d.f0 {
                    let (kk, jj) = (d.f0 + o, d.s0 + o);
                    let (ss, fs) = (stops(sr, jj), stops(fr, kk));
                    if ss.is_none() && fs.is_none() {
                        continue;
                    }
                    let node = fr.nodes[kk];
                    points.push(Point {
                        slow: times(sr, sr.node_s[jj], s0, ss.is_some()),
                        fast: times(fr, fr.node_s[kk], f0, fs.is_some()),
                        passing: ss.is_some(),
                        stop: ss.map_or(-1, |x| x as i32),
                        node,
                        at: sr.node_s[jj],
                        fat: fr.node_s[kk],
                    });
                }
            } else {
                let (fa0, fa1) = (fr.seg_off[d.f0], fr.node_s[d.f1]);
                let (sa0, sa1) = (sr.seg_off[d.s0], sr.node_s[d.s1]);
                let (flen, slen) = ((fa1 - fa0).max(1.0), (sa1 - sa0).max(1.0));
                let mut f_stops: Vec<(f64, usize, bool)> = (d.f0 + 1..d.f1)
                    .filter(|&kk| stops(fr, kk).is_some())
                    .map(|kk| (((fr.node_s[kk] - fa0) / flen).clamp(0.0, 1.0), kk, false))
                    .collect();
                let mut inner: Vec<(f64, Point)> = vec![];
                for jj in d.s0 + 1..d.s1 {
                    if let Some(ss) = stops(sr, jj) {
                        let frac = ((sr.node_s[jj] - sa0) / slen).clamp(0.0, 1.0);
                        let sn = sr.nodes[jj];
                        // pair with a faster stop at the same complex or position on the parallel piece
                        let matched = f_stops.iter_mut().find(|fs| {
                            !fs.2 && ((net.station_of(sn).is_some() && net.station_of(sn) == net.station_of(fr.nodes[fs.1])) || (fs.0 - frac).abs() < 0.05)
                        });
                        let (fat, fast_t) = match matched {
                            Some(fs) => {
                                fs.2 = true;
                                (fr.node_s[fs.1], times(fr, fr.node_s[fs.1], f0, true))
                            }
                            None => {
                                let fat = fa0 + frac * (fa1 - fa0);
                                (fat, times(fr, fat, f0, false))
                            }
                        };
                        inner.push((frac, Point {
                            slow: times(sr, sr.node_s[jj], s0, true),
                            fast: fast_t,
                            passing: true,
                            stop: ss as i32,
                            node: sn,
                            at: sr.node_s[jj],
                            fat,
                        }));
                    }
                }
                for (frac, kk, used) in f_stops {
                    if used {
                        continue;
                    }
                    let sat = sa0 + frac * (sa1 - sa0);
                    inner.push((frac, Point {
                        slow: times(sr, sat, s0, false),
                        fast: times(fr, fr.node_s[kk], f0, true),
                        passing: false,
                        stop: -1,
                        node: fr.nodes[kk],
                        at: sat,
                        fat: fr.node_s[kk],
                    }));
                }
                inner.sort_by(|a, b| a.0.total_cmp(&b.0));
                points.extend(inner.into_iter().map(|x| x.1));
            }
            // node where they rejoin (start of shared entry d.f1 / d.s1)
            let (ss, fs) = (stops(sr, d.s1), stops(fr, d.f1));
            if ss.is_some() || fs.is_some() {
                let node = fr.nodes[d.f1];
                points.push(Point {
                    slow: times(sr, sr.node_s[d.s1], s0, ss.is_some()),
                    fast: times(fr, fr.node_s[d.f1], f0, fs.is_some()),
                    passing: ss.is_some() && passing_at_for(net, node, sr.segs[d.s1 - 1], Some(fast.0)),
                    stop: ss.map_or(-1, |x| x as i32),
                    node,
                    at: sr.node_s[d.s1],
                    fat: fr.node_s[d.f1],
                });
            }
            k = d.f1;
            j = d.s1;
            di += 1;
            continue;
        }
        k += 1;
        j += 1;
        let (ss, fs) = (stops(sr, j), stops(fr, k));
        if ss.is_none() && fs.is_none() {
            continue;
        }
        let node = fr.nodes[k];
        points.push(Point {
            slow: times(sr, sr.node_s[j], s0, ss.is_some()),
            fast: times(fr, fr.node_s[k], f0, fs.is_some()),
            passing: ss.is_some() && passing_at_for(net, node, sr.segs[j - 1], Some(fast.0)),
            stop: ss.map_or(-1, |x| x as i32),
            node,
            at: sr.node_s[j],
            fat: fr.node_s[k],
        });
    }
    if !points.iter().any(|p| p.passing) {
        return None;
    }
    points.push(Point { slow: [reach_at(sr, sb) - s0; 2], fast: [reach_at(fr, fb) - f0; 2], passing: false, stop: -1, node: fr.nodes[i1 + 1], at: sb, fat: fb });
    let n = points.len();
    let next = (0..n).map(|p| (p + 1..n).find(|&q| points[q].passing).unwrap_or(n - 1)).collect();
    Some(Plan { fast, slow, start: [leave_at(sr, sa) - s0, leave_at(fr, fa) - f0], at: [sa, fa], points, next, spacing, memo: Mutex::new(vec![]) })
}

/// T-2245: the rate a line's overtakes are timetabled at: the headway the player set where the line
/// keeps one, though its whole trains may run up to `AUTO_SLACK` over it (T-2607), else its rate. Two
/// lines both set to 10 minutes then meet at the same stations every trip rather than drift apart.
pub fn pattern_tph(net: &Network, l: u32, lev: usize) -> f32 {
    let tph = net.line_tph[l as usize][lev];
    match net.auto_at(l as usize, lev) {
        Some(a) if a > 0 && tph as f64 * a as f64 * AUTO_SLACK >= 3600.0 - 1e-6 => (3600.0 / a as f64) as f32,
        _ => tph,
    }
}

/// T-5039: per line and slot, whether it is timed with another running line at passing stations, so
/// stretching its headway by `AUTO_SLACK` would make the two drift apart over the day.
pub fn passing_timed(net: &Network, cap: &capacity::Capacity) -> Vec<[bool; SLOTS]> {
    let n = net.line_count();
    let mut out = vec![[false; SLOTS]; n];
    let active = |o: usize, lev: usize| {
        if o >= n || !net.line_ok(o as u32) {
            return false;
        }
        match net.auto_at(o, lev) {
            Some(a) if net.mixed(o, lev).is_none() => a > 0,
            _ => net.trains_in(o, lev) > 0.0 || net.line_tph[o][lev] > 0.0,
        }
    };
    for r in 0..cap.res.len() {
        for p in cap.plans_of(r) {
            let (f, s) = (p.fast.0 as usize, p.slow.0 as usize);
            if f < n && s < n {
                for lev in net.slots() {
                    if active(f, lev) && active(s, lev) {
                        out[f][lev] = true;
                        out[s][lev] = true;
                    }
                }
            }
        }
    }
    out
}

/// The cycle the two headways repeat over: the shortest whole number of slower headways that is a
/// whole number of faster ones (`true`), or as many slower headways as fit `CYCLE_MAX_S` (`false`,
/// when the two lines drift through every relative phase over the day).
fn cycle(hs: f64, hf: f64) -> (f64, bool) {
    for k in 1..=CYCLE_MAX_K {
        let c = k as f64 * hs;
        if c > CYCLE_MAX_S {
            break;
        }
        let m = (c / hf).round();
        if m >= 1.0 && (c - m * hf).abs() < 0.5 {
            return (c, true);
        }
    }
    ((CYCLE_MAX_S / hs).floor().max(1.0) * hs, false)
}

impl Plan {
    /// T-4132: what `timing` reads of the plan, as bits (its cluster's key).
    pub fn key_into(&self, net: &Network, key: &mut Vec<u64>) {
        key.extend([self.fast.0 as u64, self.fast.1 as u64, self.slow.0 as u64, self.slow.1 as u64, self.spacing.to_bits(), self.headway_cap(net).to_bits()]);
        key.extend(self.start.iter().chain(&self.at).map(|x| x.to_bits()));
        for p in &self.points {
            key.extend(p.slow.iter().chain(&p.fast).chain([&p.at, &p.fat]).map(|x| x.to_bits()));
            key.extend([p.passing as u64, p.stop as u64, p.node as u64]);
        }
        key.extend(self.next.iter().map(|&x| x as u64));
    }

    /// T-4444: the same two runs over the same stretch, at the same times, so every outcome is the other plan's.
    pub fn same_as(&self, o: &Plan) -> bool {
        self.fast == o.fast && self.slow == o.slow && self.start == o.start && self.at == o.at && self.spacing == o.spacing && self.points == o.points && self.next == o.next
    }

    /// T-4431: the outcomes an equal plan (`same_as`) worked out that this one has not, taken over.
    pub fn absorb(&self, o: &Plan) {
        if std::ptr::eq(self, o) {
            return;
        }
        let theirs = o.memo.lock().unwrap().clone();
        let mut m = self.memo.lock().unwrap();
        for (key, x) in theirs {
            if !m.iter().any(|e| e.0 == key) {
                if m.len() >= MEMO {
                    m.remove(0);
                }
                m.push((key, x));
            }
        }
    }

    /// The next passing point after point `p`, or the stretch's end.
    pub fn next_passing(&self, p: usize) -> usize {
        self.next[p]
    }

    /// T-3542's headway cap for a sweep of these two lines (`outcome`), for `timing`'s.
    pub fn headway_cap(&self, net: &Network) -> f64 {
        [self.fast.0, self.slow.0].iter().map(|&l| net.mix(l as usize).map_or(HEADWAY_MAX_S, |m| (2.0 * m.lead_max_s).min(HEADWAY_MAX_S))).fold(HEADWAY_MAX_S, f64::min)
    }

    /// The outcome at level `lev`, at the headways the lines keep now (`pattern_tph`).
    pub fn outcome(&self, net: &Network, lev: usize) -> Arc<Outcome> {
        let (tf, ts) = (pattern_tph(net, self.fast.0, lev), pattern_tph(net, self.slow.0, lev));
        // T-3542: a line with rows shorter than four hours caps its headway at its shortest row
        let cap = self.headway_cap(net);
        let key = [tf.to_bits(), ts.to_bits(), cap as u32];
        if let Some(o) = self.memo.lock().unwrap().iter().find(|m| m.0 == key) {
            return o.1.clone();
        }
        let o = Arc::new(self.best(tf as f64, ts as f64, cap));
        let mut m = self.memo.lock().unwrap();
        if m.len() >= MEMO {
            m.remove(0);
        }
        m.push((key, o.clone()));
        o
    }

    /// The relative phase (of `PHASES` a faster headway) with the least waiting, loss and time the
    /// slower trains are held behind faster ones (`Outcome::behind`) an hour.
    fn best(&self, tf: f64, ts: f64, cap: f64) -> Outcome {
        let n = self.points.len();
        if !(tf > 0.0 && ts > 0.0) {
            return Outcome { loss: 0.0, waits: vec![0.0; n], behind: 0.0, offset: 0.0, costs: vec![], slow: vec![], hf: 0.0 };
        }
        let (hf, hs) = ((3600.0 / tf).min(cap), (3600.0 / ts).min(cap));
        let (c, exact) = cycle(hs, hf);
        let (mut best, mut wide): (Option<(f64, Outcome)>, f64) = (None, 0.0);
        let (mut costs, mut slow) = (Vec::with_capacity(PHASES), Vec::with_capacity(PHASES));
        let mut outs = Vec::with_capacity(if exact { 0 } else { PHASES });
        let mut tr = Trains::default();
        for k in 0..PHASES {
            let (o, most) = self.sweep_held(&mut tr, hs, hf, hf * k as f64 / PHASES as f64, c, &mut wide);
            let held = o.waits.iter().sum::<f64>() + o.behind;
            let cost = o.loss * tf + held * ts;
            costs.push(cost);
            // the slower train that waits longest, held as the mean is
            slow.push(most + o.behind);
            if exact {
                if best.as_ref().map_or(true, |b| cost < b.0 - 1e-9) {
                    best = Some((cost, o));
                }
            } else {
                outs.push(o);
            }
        }
        if exact {
            return Outcome { costs, slow, hf, ..best.unwrap().1 };
        }
        // T-3972: when the headways do not repeat within `CYCLE_MAX_S`, average only over the phases the day's drift
        // actually covers (`n_win` consecutive windows of length `c` across the day), picking the starting phase with
        // the lowest day-average cost: lines that drift through a whole beat get the beat average, while lines whose
        // headways nearly repeat only average over the narrow arc of phases they visit.
        let n_win = (86400.0 / c).round().max(1.0) as usize;
        let step = (c / hf) * PHASES as f64;
        let idx = |k: usize, m: usize| ((k as f64 - m as f64 * step).round() as isize).rem_euclid(PHASES as isize) as usize;
        let (mut best_k, mut best_cost) = (0, f64::INFINITY);
        for k in 0..PHASES {
            let day_cost = (0..n_win).map(|m| costs[idx(k, m)]).sum::<f64>() / n_win as f64;
            if day_cost < best_cost - 1e-9 {
                (best_k, best_cost) = (k, day_cost);
            }
        }
        let (mut loss, mut behind, mut waits) = (0.0, 0.0, vec![0.0; n]);
        for m in 0..n_win {
            let o = &outs[idx(best_k, m)];
            loss += o.loss;
            behind += o.behind;
            for (a, &b) in waits.iter_mut().zip(&o.waits) {
                *a += b;
            }
        }
        let w = n_win as f64;
        Outcome { loss: loss / w, waits: waits.into_iter().map(|x| x / w).collect(), behind: behind / w, offset: outs[best_k].offset, costs, slow, hf }
    }

    /// The best relative phase at these headways (s) and, per slower train of an hour or more of
    /// whole cycles, its wait at each point: for checks.
    pub fn trains_at(&self, hs: f64, hf: f64) -> (Outcome, Vec<Vec<f64>>) {
        let (hs, hf) = (hs.min(HEADWAY_MAX_S), hf.min(HEADWAY_MAX_S));
        let o = self.best(3600.0 / hf, 3600.0 / hs, HEADWAY_MAX_S);
        let (c, _) = cycle(hs, hf);
        let mut tr = Trains::default();
        let (o, _) = self.sweep_held(&mut tr, hs, hf, o.offset, (3600.0 / c).ceil().max(1.0) * c, &mut 0.0);
        let n = self.points.len();
        (o, (0..tr.ns).filter(|&i| tr.measured[i]).map(|i| tr.wait[i * n..(i + 1) * n].to_vec()).collect())
    }

    /// T-4590: `sweep` with trains reaching the stretch far enough before and after the ones it measures (the slower
    /// ones from 0, the faster ones from `x`, for `c`) to meet every one of them: two trains meet only where they reach
    /// it closer together than what one run gains on the other by some point of the stretch, plus the slower one's holds
    /// or the faster one's loss, plus the longer headway (a slower train waits less than one for a faster one, and a
    /// train ahead holds one a spacing). The holds are known only after: `wide` (s) is the most allowed for, widened and
    /// the phase swept again when a train it measures was held or lost more. Never more trains than the whole stretch
    /// and two headways each side, which every sweep took before.
    fn sweep_held(&self, tr: &mut Trains, hs: f64, hf: f64, x: f64, c: f64, wide: &mut f64) -> (Outcome, f64) {
        let p0 = (self.start[0] - self.start[1]).abs();
        let gain = self.points.iter().map(|p| (p.slow[0] - p.fast[0]).abs().max((p.slow[1] - p.fast[1]).abs())).fold(p0, f64::max);
        let most = self.points[self.points.len() - 1].slow[0] + 2.0 * hs.max(hf);
        let full = (-most, c + most);
        let crowded = self.spacing * (1.0 / hs + 1.0 / hf) >= CROWDED;
        loop {
            let w = gain + hs.max(hf) + *wide;
            let span = if crowded || w + x >= most { full } else { (-w, c + x + w) };
            let (o, longest, held) = self.sweep(tr, hs, hf, x, c, span);
            if held <= *wide || span == full {
                return (o, longest);
            }
            *wide = held;
        }
    }

    /// One cycle of departures, the faster trains reaching the start `x` after the slower ones:
    /// point by point, every train keeps the spacing behind the one ahead (only `PASS_CLEAR_S` behind
    /// a slower one stepping aside at a passing station), and at each passing station a slower train
    /// waits for each faster one that would come within the spacing of it before its next passing
    /// point, unless that would hold it past its own headway minus the spacing (it would block the
    /// next one) or past one faster headway and the lead (T-3238: the next faster train then catches
    /// it as surely as this one did, so waiting longer only grows the round trip with the slower
    /// headway, and a line with fewer trains than such waits never settled, its rate halving each
    /// round toward zero). The outcome over the trains reaching the start in `[0, c)`, of trains reaching it in `span`
    /// (s), the most any of those slower trains waits in all, and the most any of them is held or any faster one loses
    /// (s); their waits stay in `tr`.
    fn sweep(&self, tr: &mut Trains, hs: f64, hf: f64, x: f64, c: f64, span: (f64, f64)) -> (Outcome, f64, f64) {
        let n = self.points.len();
        tr.clear();
        for (slow, h, x0, stand) in [(true, hs, 0.0, self.start[0]), (false, hf, x, self.start[1])] {
            let first = ((span.0 - x0) / h).floor() as i64;
            let last = ((span.1 - x0) / h).ceil() as i64;
            for i in first..last {
                let t0 = x0 + i as f64 * h;
                tr.t0.push(t0);
                tr.arr.push(t0);
                tr.dep.push(t0 + stand);
                tr.measured.push(i >= 0 && (i as f64) * h < c - 1e-6);
            }
            if slow {
                tr.ns = tr.t0.len();
            }
        }
        let ns = tr.ns;
        tr.wait.resize(ns * n, 0.0);
        tr.order.extend(0..tr.t0.len() as u32);
        let (mut prev_s, mut prev_f) = (self.start[0], self.start[1]);
        for p in 0..n {
            let pt = self.points[p];
            tr.sort(p == 0);
            let (dep, arr) = (&mut tr.dep, &mut tr.arr);
            let (stand_s, stand_f) = (pt.slow[1] - pt.slow[0], pt.fast[1] - pt.fast[0]);
            let (fast, slows) = (&mut tr.fast, &mut tr.slows);
            fast.clear();
            slows.clear();
            let mut sorted = true;
            let mut ahead: Option<(f64, f64, bool)> = None;
            for &i in &tr.order {
                let i = i as usize;
                let slow = i < ns;
                let free = if slow { dep[i] + pt.slow[0] - prev_s } else { dep[i] + pt.fast[0] - prev_f };
                let a = match ahead {
                    // at a passing station a faster train clears the slower one's arrival; at a non-passing stop
                    // it cannot pass while the slower train is standing there, matching `timing::lead_in` (T-3972)
                    Some((a, d, s)) => free.max(if s && !slow && pt.passing { a + PASS_CLEAR_S } else { d + self.spacing }),
                    None => free,
                };
                arr[i] = a;
                let d = a + if slow { stand_s } else { stand_f };
                dep[i] = d;
                ahead = Some((a, d, slow));
                if pt.passing {
                    if slow {
                        slows.push(i as u32);
                    } else {
                        sorted &= fast.last().map_or(true, |l| l.total_cmp(&d).is_le());
                        fast.push(d);
                    }
                }
            }
            if pt.passing {
                let (b, q) = (self.points[self.next[p]], self.points[p + 1]);
                let (run_s, run_f) = (b.slow[0] - pt.slow[1], b.fast[0] - pt.fast[1]);
                // T-2245: a slower train stepping out behind a faster one leaves late enough to be the
                // spacing behind it at the next point, where it would otherwise be held on the line
                let lead = PASS_CLEAR_S.max(q.fast[0] - pt.fast[1] + self.spacing - (q.slow[0] - pt.slow[1]));
                // T-4858: clear the passing platform before the next slower train arrives (`stand_s + 30 s`,
                // at least `PASS_CLEAR_S`), rather than subtracting full mainline spacing (which prevented
                // any passing at 3-5 min rush-hour headways).
                let clear = (stand_s + 30.0).max(PASS_CLEAR_S);
                let limit = (hs - clear).max(0.0).min(hf + lead);
                // (each train keeps at least the spacing behind the one ahead, so the faster ones leave in
                // the order run, and so do the slower ones: the first faster one a slower train could wait
                // for only moves on)
                if !sorted {
                    fast.sort_by(f64::total_cmp);
                }
                let (mut k, mut last) = (0, f64::NEG_INFINITY);
                for &t in slows.iter() {
                    let t = t as usize;
                    let normal = dep[t];
                    if !(normal >= last) {
                        k = 0;
                    }
                    while k < fast.len() && fast[k] + lead <= normal {
                        k += 1;
                    }
                    last = normal;
                    let mut d = normal;
                    for &xa in &fast[k..] {
                        if xa + lead <= d {
                            continue;
                        }
                        if xa + run_f >= d + run_s + self.spacing || xa + lead - normal > limit {
                            break;
                        }
                        d = xa + lead;
                    }
                    dep[t] = d;
                    tr.wait[t * n + p] = d - normal;
                }
            }
            (prev_s, prev_f) = (pt.slow[1], pt.fast[1]);
        }
        let (end, end_s) = (self.points[n - 1].fast[0], self.points[n - 1].slow[0]);
        let (mut loss, mut nf) = (0.0f64, 0.0f64);
        let (mut waits, mut nsm, mut behind, mut most, mut held) = (vec![0.0f64; n], 0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for i in (0..tr.t0.len()).filter(|&i| tr.measured[i]) {
            if i < ns {
                let w = &tr.wait[i * n..(i + 1) * n];
                nsm += 1.0;
                waits.iter_mut().zip(w).for_each(|(a, w)| *a += w);
                let sum = w.iter().sum::<f64>();
                let late = tr.arr[i] - tr.t0[i] - end_s;
                behind += late - sum;
                most = most.max(sum);
                held = held.max(late);
            } else {
                nf += 1.0;
                let late = tr.arr[i] - tr.t0[i] - end;
                loss += late;
                held = held.max(late);
            }
        }
        waits.iter_mut().for_each(|w| *w /= nsm.max(1.0));
        (Outcome { loss: loss / nf.max(1.0), waits, behind: behind / nsm.max(1.0), offset: x, costs: vec![], slow: vec![], hf }, most, held)
    }
}

/// One sweep's trains, numbered as built (the slower ones first), in flat lists a `best` reuses over its
/// phases.
#[derive(Default)]
struct Trains {
    t0: Vec<f64>,
    arr: Vec<f64>,
    dep: Vec<f64>,
    measured: Vec<bool>,
    /// How many are slower; each one's wait at each point (s, a row of points each).
    ns: usize,
    wait: Vec<f64>,
    /// By departure from the last point, slower ones first at the same time, then by start.
    order: Vec<u32>,
    /// At a passing point, the faster trains' departures, in order, and the slower trains in the order they leave.
    fast: Vec<f64>,
    slows: Vec<u32>,
}

impl Trains {
    fn clear(&mut self) {
        for v in [&mut self.t0, &mut self.arr, &mut self.dep, &mut self.wait, &mut self.fast] {
            v.clear();
        }
        self.measured.clear();
        self.order.clear();
        self.slows.clear();
        self.ns = 0;
    }

    /// Puts `order` in departure order. A stable sort, so the same as any other: the first point merges the
    /// two lists of trains as built; after that a train moves past only the few it waits for or that stand
    /// longer than it, a step or two.
    fn sort(&mut self, first: bool) {
        let (dep, t0, ns) = (&self.dep, &self.t0, self.ns as u32);
        let cmp = |a: u32, b: u32| dep[a as usize].total_cmp(&dep[b as usize]).then_with(|| (b < ns).cmp(&(a < ns))).then_with(|| t0[a as usize].total_cmp(&t0[b as usize]));
        if first {
            self.order.sort_by(|&a, &b| cmp(a, b));
            return;
        }
        let o = &mut self.order;
        for i in 1..o.len() {
            let x = o[i];
            let mut j = i;
            let dx = dep[x as usize];
            // (a plain comparison where it settles the order: the same as `cmp` there)
            while j > 0 && {
                let d = dep[o[j - 1] as usize];
                dx < d || !(dx > d) && cmp(x, o[j - 1]).is_lt()
            } {
                o[j] = o[j - 1];
                j -= 1;
            }
            o[j] = x;
        }
    }
}

/// T-2231: where line `l`'s trains get passed or would pass: the slower line's stops strictly inside
/// each stretch `l` shares with a slower line, or a faster line shares with it, on double track or more where the
/// slower one cannot be passed yet (`passing_at`), in `l`'s order (the line panel's button, T-2232). Lines that are
/// planned count as well as running ones. A station is named once, by the first of its stop nodes met, and none with a
/// one-track stop node or on a passing loop is named, as passing tracks there are refused.
pub fn passing_spots(net: &Network, lines: &[LineSvc], l: u32) -> Vec<u32> {
    let Some(ls) = lines.get(l as usize).filter(|x| x.ok && !x.is_bus()) else { return vec![] };
    // the stretches look up the piece under each shared entry, which a line still owed its services may have lost
    if lines.iter().any(|x| x.ok && x.stale(net)) {
        return vec![];
    }
    let live = |x: &LineSvc| x.ok;
    let mut out: Vec<u32> = vec![];
    // (single track has no passing tracks: a loop station's are T-4796's middle track, not built yet)
    let barred = |m: u32| net.one_track(m) || crate::track::loops::on_loop(net, m, false);
    let barred = |n: u32| net.station_of(n).map_or_else(|| barred(n), |s| net.station_nodes(s).iter().any(|&m| barred(m)));
    let same = |a: u32, b: u32| a == b || net.station_of(a).is_some_and(|s| net.station_of(b) == Some(s));
    let mut add = |fr: &Run, s: &capacity::Stretch| {
        let sr = &lines[s.line as usize].runs[s.run as usize];
        for (k, j) in s.shared_nodes() {
            let n = fr.nodes[k];
            if sr.stop_idx.iter().position(|&x| x == j as u32).is_some_and(|q| !sr.passes(q)) && !out.iter().any(|&m| same(m, n)) && net.is_station(n) && net.node_tracks(n) > 1 && !barred(n) && !passing_at(net, n, sr.segs[j - 1]) && net.station_passing_state(n) == 0 {
                out.push(n);
            }
        }
    };
    for (fr, ss) in capacity::stretches(net, lines, l, &live, false).iter().enumerate() {
        ss.iter().for_each(|s| add(&ls.runs[fr], s));
    }
    let mut others: Vec<u32> = vec![];
    for &p in &ls.runs[0].segs {
        others.extend(net.lines_on_edge(net.d_piece(p.edge())).iter().filter(|&&o| o != l));
    }
    others.sort_unstable();
    others.dedup();
    for f in others {
        for (fr, ss) in capacity::stretches(net, lines, f, &live, false).iter().enumerate() {
            ss.iter().filter(|s| s.line == l).for_each(|s| add(&lines[f as usize].runs[fr], s));
        }
    }
    let at = |n: u32| ls.runs[0].nodes.iter().position(|&x| x == n).unwrap_or(usize::MAX);
    out.sort_by_key(|&n| at(n));
    out
}

/// A faster train at a passing station, as the timetable runs it (T-3346 stage 2): when it leaves
/// or passes the station (game time, s); how long after that a slower train stepping out behind it
/// leaves; how long it and the slower train take from there to the next passing point; the
/// spacing; and one faster headway and the lead, the longest a slower train waits for it on that
/// side (T-3238).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pass {
    pub at: f64,
    pub lead: f64,
    pub run_f: f64,
    pub run_s: f64,
    pub spacing: f64,
    /// Platform clearance before the next slower train arrives (`(dwell + 30 s).max(PASS_CLEAR_S)`).
    pub clear: f64,
    pub most: f64,
}

/// T-3346 stage 2: each slower train's own waits at its passing stations, as `Plan::sweep` has a
/// slower train wait, against the faster trains as the timetable runs them. `deps`: the slower
/// trains' departures (game time, any list: a day's, or a cycle's) and each one's headway.
/// `stations`, in run order: the stop, when a train with no waits leaves it after its departure
/// (s), and the faster trains there by `at`. A train waits at most its headway less `Pass::clear`
/// (T-4858) and `Pass::most` (T-3238). Per departure, per station, its wait (s).
pub fn train_waits(deps: &[(f64, f64)], stations: &[(usize, f64, Vec<Pass>)]) -> Vec<Vec<f64>> {
    let leads: Vec<f64> = stations.iter().map(|s| s.2.iter().map(|p| p.lead).fold(0.0, f64::max)).collect();
    deps.iter()
        .map(|&(d, hs)| {
            let mut acc = 0.0;
            stations
                .iter()
                .zip(&leads)
                .map(|((_, off, passes), &most_lead)| {
                    let normal = d + off + acc;
                    let mut dep = normal;
                    let i = passes.partition_point(|p| p.at + most_lead <= dep);
                    for p in &passes[i..] {
                        if p.at + p.lead <= dep {
                            continue;
                        }
                        if p.at + p.run_f >= dep + p.run_s + p.spacing || p.at + p.lead - normal > (hs - p.clear).max(0.0).min(p.most) {
                            break;
                        }
                        dep = p.at + p.lead;
                    }
                    acc += dep - normal;
                    dep - normal
                })
                .collect()
        })
        .collect()
}

/// T-3931: at which of `stations` (as `train_waits` takes them; bits, the 64th standing for
/// every one from there on) a slower train leaving at `d` and waiting `waits` (s) there would
/// leave with a faster train less than its lead behind that catches it before the next passing
/// point: a timetable of waits merged from several trains' can wait longer at one station than
/// this train needs, and leave just in front of the next faster train. (A train's own waits have
/// such a station where the wait it needs is past its cap.)
pub fn conflicts(d: f64, stations: &[(usize, f64, Vec<Pass>)], waits: &[f64]) -> u64 {
    let mut acc = 0.0;
    let mut n = 0;
    for (j, ((_, off, passes), &w)) in stations.iter().zip(waits).enumerate() {
        acc += w;
        let dep = d + off + acc;
        // (a lead is a minute or two: none reaches back an hour)
        let i = passes.partition_point(|p| p.at < dep - 3600.0);
        if passes[i..].iter().find(|p| p.at + p.lead > dep).is_some_and(|p| p.at + p.run_f < dep + p.run_s + p.spacing) {
            n |= 1 << j.min(63);
        }
    }
    n
}

#[cfg(test)]
pub(crate) mod tests;
