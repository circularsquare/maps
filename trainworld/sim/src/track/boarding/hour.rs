//! T-4456: the boarding hour (`Boarding::hour`) kept per line. A line's share of the hour's array (its trips' loads, its
//! platforms' queues, events and pulses, its crowded stretches) is worked out again only when what it reads changed: its
//! trips (`trips_key`, as a number per line from the trip memo), its account, the line's stops and where they stand, and
//! the lines that feed its platforms. The whole array is then put together from the shares, with the offsets into the
//! loads, events and pulses counted again. `hour_whole` builds the same shares with nothing kept, for checks.

use super::*;

/// hours kept: this one and the next, the two the page asks for
const KEEP_HOURS: usize = 2;

/// A hash of what a line's share reads, folded a word at a time
struct Mix(u64);
impl Mix {
    fn u(&mut self, v: u64) {
        self.0 = (self.0 ^ v).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        self.0 ^= self.0 >> 32;
    }
    fn f(&mut self, v: f64) {
        self.u(v.to_bits());
    }
}

/// One line's share of an hour's array. Its queue rows count events and pulses from its own first, and its trips' loads
/// from its own start.
#[derive(Clone, Debug, Default)]
pub(super) struct LineHour {
    key: u64,
    /// the line's trips in the hour: the number this was made for
    trips: usize,
    /// per trip of the line, in the hour's order: where its loads start in `loads` (-1 with none), how many, and its duration
    tr: Vec<(i32, u32, f32)>,
    loads: Vec<f32>,
    queues: Vec<f32>,
    events: Vec<f32>,
    arrive: Vec<f32>,
    pulses: Vec<(f32, f32, f32, f32)>,
    full: Vec<f32>,
    peaks: Vec<f32>,
    hours: Vec<f32>,
}

/// A line's local day at the start of an hour, its kind, and the line's service key now (`Boarding::key`), worked out only
/// for a line with a trip of another kind of day.
struct HourDay {
    day: i64,
    kind: usize,
    service: Option<u64>,
}

#[derive(Clone, Debug, Default)]
pub(super) struct HourKept {
    epoch: f64,
    used: u64,
    lines: Vec<Option<LineHour>>,
}

/// T-5903: the riders on a platform when the hour at `local` starts, as the account has them: when its last train left
/// before the hour (`ev`, the platform's events), what that train left plus the account's arrivals since; else none.
/// The hour's steady rate then grows the drawn crowd only inside the hour, so a night without trains is not drawn at
/// the rate of the hour that ends it.
pub(super) fn waiting_at_start(arr: &Arrivals, local: f64, ev: &[f32]) -> f64 {
    let t0 = ev[0] as f64;
    if t0 < 0.0 { ev[1] as f64 + (arr.cum(local) - arr.cum(local + t0)).max(0.0) } else { 0.0 }
}

/// T-1793: a platform's pulses scaled so the crowd a train finds is what the account boards. Between two departures (cut
/// at the hour's two ends too, so either hour's array draws the same crowd there) the account has `arr.cum` riders
/// arrive, and the drawn crowd gains the steady rate plus the pulses, which land as the feeding trains do. A window whose
/// feeding trains brought more than the account's share drew a crowd the next train could not take; one that brought
/// fewer, a train that filled from nobody. Each window's pulses are scaled to what the steady rate leaves of the account's
/// arrivals, keeping their timing and proportions. `ps` is one platform's, in time order; `ev` its events.
pub(super) fn fit_pulses(arr: &Arrivals, local: f64, ev: &[f32], steady: f64, ps: &mut [(f32, f32, f32, f32)]) {
    let times = ev.chunks_exact(2).map(|c| c[0] as f64);
    let (Some(lo), Some(hi)) = (times.clone().next(), times.clone().last()) else { return };
    let mut cuts: Vec<f64> = times.chain([0.0, 3600.0]).filter(|&t| t >= lo && t <= hi).collect();
    cuts.sort_by(f64::total_cmp);
    cuts.dedup();
    for w in cuts.windows(2) {
        let (a, b) = (ps.partition_point(|p| p.0 as f64 <= w[0]), ps.partition_point(|p| p.0 as f64 <= w[1]));
        let sum: f64 = ps[a..b].iter().map(|p| p.1 as f64).sum();
        if sum <= 0.0 {
            continue;
        }
        let want = (arr.cum(local + w[1]) - arr.cum(local + w[0]) - steady * (w[1] - w[0])).max(0.0);
        for p in &mut ps[a..b] {
            p.1 = (p.1 as f64 * want / sum) as f32;
        }
    }
}

impl Boarding {
    /// What a line's platforms and trips read of the account, the line and the network apart from its trips: the account it
    /// reads this hour (by its number: one is made anew whenever it is worked out), the kind of day, the line's stops
    /// and where they stand, its stand at the ends and its rated load.
    fn share_key(&self, net: &Network, svc: &Service, epoch: f64, l: usize) -> u64 {
        let mut h = Mix(0x2545_F491_4F6C_DD1D);
        let Some(ls) = svc.lines.get(l) else { return h.0 };
        let day = self.kind_at(epoch + ls.shift, l);
        h.u(day as u64);
        h.f(ls.shift);
        h.u(ls.is_bus() as u64 | (ls.ferry as u64) << 1);
        let Some(Some(acc)) = self.accounts[day].get(l) else { return h.0 };
        h.u(acc.id);
        h.f(ls.rated());
        for stand in ls.close_stands(net, l as u32) { h.f(stand); }
        for (r, ra) in acc.runs.iter().enumerate() {
            h.u(ra.n as u64);
            for k in 0..ra.n {
                match ls.stop_node(r, k) {
                    Some(nd) => {
                        h.u(nd as u64);
                        h.f(net.node_x[nd as usize]);
                        h.f(net.node_y[nd as usize]);
                    }
                    None => h.u(u64::MAX),
                }
            }
        }
        for &s in &ls.runs[0].stop_s {
            h.f(s);
        }
        h.0
    }

    /// Per line, the `HourDay` of the hour at `epoch`.
    fn hour_days(&self, svc: &Service, epoch: f64, nb: usize) -> Vec<HourDay> {
        (0..nb)
            .map(|l| {
                let local = epoch + svc.lines.get(l).map_or(0.0, |ls| ls.shift);
                HourDay { day: (local / DAY).floor() as i64, kind: self.kind_at(local, l), service: None }
            })
            .collect()
    }

    /// The kind of day whose account trip `t` reads (`trip_kind`; `hour`: its line's `hour_days`). After an edit only the
    /// hour's kind is made again first (`ensure_hours_some`): None while another kind's account is of an older service.
    /// Looked up only for a trip of another day's timetable.
    fn account_kind(&self, net: &Network, svc: &Service, t: &Trip, hour: &mut HourDay) -> Option<usize> {
        let l = t.line as usize;
        if t.day == hour.day {
            return Some(hour.kind);
        }
        let kind = self.trip_kind(l, t.day);
        if kind == hour.kind {
            return Some(kind);
        }
        let service = *hour.service.get_or_insert_with(|| Self::key(net, svc, l));
        self.accounts[kind].get(l)?.as_ref().filter(|a| a.base == service).map(|_| kind)
    }

    /// Per line, the key its share is kept by: its trips (`vers`), `share_key`, the accounts its trips of another kind of
    /// day read (`others`), and its platforms' feeders (`xfer`) with the same of the lines they come from.
    fn share_keys(&self, net: &Network, svc: &Service, epoch: f64, vers: &[u32], others: &[Mix], nb: usize) -> Vec<u64> {
        let own: Vec<u64> = (0..nb).map(|l| self.share_key(net, svc, epoch, l)).collect();
        let ver = |l: usize| vers.get(l).copied().unwrap_or(0) as u64;
        let mut feed = vec![0u64; nb];
        for (&(l, r, k), fs) in &self.xfer {
            let Some(slot) = feed.get_mut(l as usize) else { continue };
            let mut h = Mix(0x1B87_3593);
            h.u(r as u64);
            h.u(k as u64);
            for f in fs {
                h.u(f.line as u64 | (f.run as u64) << 32 | (f.stop as u64) << 40);
                h.u(f.from_node as u64 | (f.to_node as u64) << 32);
                h.f(f.riders);
                h.u(own.get(f.line as usize).copied().unwrap_or(0));
                h.u(ver(f.line as usize));
            }
            // (the map is walked in no fixed order)
            *slot = slot.wrapping_add(h.0);
        }
        (0..nb)
            .map(|l| {
                let mut h = Mix(0x6A09_E667);
                h.u(ver(l));
                h.u(own[l]);
                h.u(others[l].0);
                h.u(feed[l]);
                h.0
            })
            .collect()
    }

    /// Line `l`'s share of the hour at `game`: its platforms' crowds and its crowded stretches. Its trips' loads are put
    /// in by the caller.
    fn line_hour(&self, net: &Network, svc: &Service, game: f64, l: usize) -> LineHour {
        let (queues, events, arrive, pulses) = self.line_platforms(net, svc, game, l);
        let mut b = LineHour { queues, events, arrive, pulses, ..Default::default() };
        // T-2236: the crowded stretches, in run 0's numbering: those whose busiest hour's trains
        // run at `CROWDED_FROM` of the rated load or more, either way; that load as a share of the
        // rated, and the hour of the day it is in (the line's local time)
        let day = self.kind_at(game + svc.lines.get(l).map_or(0.0, |ls| ls.shift), l);
        if let (Some(Some(acc)), Some(ls)) = (self.accounts[day].get(l), svc.lines.get(l)) {
            let sh = Self::stretch_hours(acc, ls);
            for (s, by_hour) in sh.chunks(24).enumerate() {
                let (h, &v) = by_hour.iter().enumerate().fold((0, &0.0), |b, x| if *x.1 > *b.1 { x } else { b });
                if v >= CROWDED_FROM {
                    b.full.extend([l as f32, s as f32]);
                    b.peaks.push(v as f32);
                    b.hours.push(h as f32);
                }
            }
        }
        b
    }

    /// The platforms of line `l` for the hour at `epoch` (game time): queue rows, events, arrivals and pulses, each counted
    /// from the line's own first.
    #[allow(clippy::type_complexity)]
    fn line_platforms(&self, net: &Network, svc: &Service, epoch: f64, l: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<(f32, f32, f32, f32)>) {
        let game = epoch;
        let shift = |l: usize| svc.lines.get(l).map_or(0.0, |ls| ls.shift);
        let mut pulses: Vec<(f32, f32, f32, f32)> = vec![];
        let mut queues: Vec<f32> = vec![];
        let mut events: Vec<f32> = vec![];
        let mut arrive: Vec<f32> = vec![];
        // the hour in the line's local time
        let epoch = epoch + shift(l);
        let day = self.kind_at(epoch, l);
        let Some(Some(acc)) = self.accounts[day].get(l) else { return Default::default() };
        let h0 = epoch.rem_euclid(DAY);
        let hour = ((h0 / 3600.0).floor() as usize).min(23);
        let ls = &svc.lines[l];
        // a bus stop has no platform (T-1464); a port has (T-2193)
        if ls.is_bus() && !ls.ferry {
            return Default::default();
        }
        for (r, ra) in acc.runs.iter().enumerate() {
            let m = ra.trains.deps.len();
            if m == 0 {
                continue;
            }
            let stop_map = (r == 1 && ls.asymmetric).then(|| ls.run0_stops(1, ra.n));
            for k in 0..ra.n {
                let arr = &ra.arrivals[k];
                if arr.day <= 0.0 {
                    continue;
                }
                let ts = ra.stop_times(k);
                let first = ts.partition_point(|t| t < h0);
                let end = ts.partition_point(|t| t < h0 + 3600.0);
                let start = events.len() / 2;
                // the last train before the hour, the hour's, and the first after it
                let at = |j: isize| -> (f64, usize) {
                    let jj = j.rem_euclid(m as isize) as usize;
                    let wrap = j.div_euclid(m as isize) as f64 * DAY;
                    (ts.at(jj) + wrap - h0, ts.ord.get(jj))
                };
                // T-1123: each train's arrival too, when its riders get off and on: its stand
                // there before it leaves (the closing stand at a first stop), never before
                // the train ahead left
                let close = ls.close_stand(net, l as u32, ls.after(r));
                let a0 = arrive.len();
                for j in first as isize - 1..=end as isize {
                    let (t, i) = at(j);
                    events.push(t as f32);
                    events.push(ra.queues.q_after(i * ra.n + k));
                    let stand = if k == 0 { close } else { Some(ls.prof_of(r, ra.trains.levels[i] as usize, ra.trains.vars[i])).and_then(|p| Some(p.dep.get(k)? - p.arr.get(k)?)).unwrap_or(0.0) };
                    arrive.push((t - stand.max(0.0)) as f32);
                }
                // T-680: empty when the line's trains started, and no train before then
                let open_k = ra.stop_open.get(k).copied().unwrap_or(ra.open);
                let open = open_k - epoch;
                if (events[start * 2] as f64) < open {
                    let after = (start..events.len() / 2).find(|&e| events[e * 2] as f64 >= open).unwrap_or(events.len() / 2);
                    events.splice(start * 2..after * 2, [open as f32, 0.0]);
                    arrive.splice(a0..a0 + (after - start), [open as f32]);
                }
                for e in a0 + 1..arrive.len() {
                    arrive[e] = arrive[e].max(events[(e - 1) * 2]).min(events[e * 2]);
                }
                let Some(node) = ls.stop_node(r, k) else { continue };
                let idx = match &stop_map {
                    Some(m) => m[k],
                    None => ls.stop_index(r, k),
                };
                let d0 = idx.and_then(|i| ls.runs[0].stop_s.get(i).copied()).unwrap_or(-1.0);
                let mid = epoch + 1800.0;
                let p0 = pulses.len();
                let carried = self.pulses(net, svc, game, (l, r, k), arr, node, &mut pulses);
                let steady = arr.rate(mid) * (1.0 - carried);
                fit_pulses(arr, epoch, &events[start * 2..], steady, &mut pulses[p0..]);
                // before the hour, only those still waiting when it starts
                let since = events[start * 2];
                let kept = p0 + pulses[p0..].partition_point(|p| p.0 <= since);
                pulses.drain(p0..kept);
                queues.extend_from_slice(&[
                    node as f32,
                    l as f32,
                    r as f32,
                    d0 as f32,
                    steady as f32,
                    ra.left_h[k * 24 + hour],
                    ra.wait_h[k * 24 + hour],
                    (arr.cum(epoch + 3600.0) - arr.cum(epoch.max(open_k).min(epoch + 3600.0))) as f32,
                    start as f32,
                    (events.len() / 2 - start) as f32,
                    p0 as f32,
                    (pulses.len() - p0) as f32,
                    waiting_at_start(arr, epoch, &events[start * 2..]) as f32,
                ]);
            }
        }
        (queues, events, arrive, pulses)
    }

    /// The hour from the accounts as they are, with no line's share kept: what `hour_blocks` must equal to the bit
    /// (the check, the fuzz and the tests compare them).
    pub fn hour_whole(&self, net: &Network, svc: &Service, epoch: f64, trips: &[Trip]) -> Vec<f32> {
        let nb = self.accounts.iter().map(|a| a.len()).max().unwrap_or(0).max(svc.lines.len());
        let mut count = vec![0usize; nb];
        for t in trips {
            count[t.line as usize] += 1;
        }
        let mut fresh: Vec<Option<LineHour>> = (0..nb)
            .map(|l| {
                let mut b = self.line_hour(net, svc, epoch, l);
                b.trips = count[l];
                b.tr.reserve(count[l]);
                Some(b)
            })
            .collect();
        self.fill_trip_loads(net, svc, &mut self.hour_days(svc, epoch, nb), trips, &mut fresh);
        Self::assemble(trips, &fresh)
    }

    /// Each trip's loads from the account it reads (`account_kind`; `days`: `hour_days`).
    fn fill_trip_loads(&self, net: &Network, svc: &Service, days: &mut [HourDay], trips: &[Trip], fresh: &mut [Option<LineHour>]) {
        let mut r1_covers: Vec<Option<Vec<std::ops::Range<usize>>>> = vec![None; fresh.len()];
        for t in trips {
            let l = t.line as usize;
            let Some(b) = fresh[l].as_mut() else { continue };
            let kind = self.account_kind(net, svc, t, &mut days[l]);
            let r1_cover = if t.run == 1 {
                Some(r1_covers[l].get_or_insert_with(|| {
                    let ls = &svc.lines[l];
                    ls.stretch_cover(1, ls.run_stop_count(1))
                }).as_slice())
            } else {
                None
            };
            let from = b.loads.len();
            let off = kind.map_or(-1.0, |kind| self.trip_loads(t, kind, r1_cover, &mut b.loads));
            b.tr.push((if off < 0.0 { -1 } else { from as i32 }, (b.loads.len() - from) as u32, svc.lines[l].prof_of(t.run as usize, t.level as usize, t.var).duration as f32));
        }
    }

    /// `hour_as_is` from the lines' shares, those kept (`vers`: each line's trips number, from the trip memo; None keeps nothing)
    /// and those worked out again. The layout is `hour`'s.
    pub(super) fn hour_blocks(&mut self, net: &Network, svc: &Service, epoch: f64, trips: &[Trip], vers: Option<&[u32]>) -> Vec<f32> {
        let nb = self.accounts.iter().map(|a| a.len()).max().unwrap_or(0).max(svc.lines.len());
        let mut days = self.hour_days(svc, epoch, nb);
        let mut count = vec![0usize; nb];
        let mut others: Vec<Mix> = (0..nb).map(|_| Mix(0x3C6E_F372)).collect();
        for t in trips {
            let l = t.line as usize;
            count[l] += 1;
            let kind = self.account_kind(net, svc, t, &mut days[l]);
            if kind != Some(days[l].kind) {
                others[l].u(kind.and_then(|kind| self.accounts[kind][l].as_ref()).map_or(0, |a| a.id));
            }
        }
        let mut cache = std::mem::take(&mut self.kept_hours);
        let at = vers.map(|_| {
            self.hour_clock += 1;
            match cache.iter().position(|h| h.epoch == epoch) {
                Some(i) => i,
                None => {
                    if cache.len() >= KEEP_HOURS {
                        let old = (0..cache.len()).min_by_key(|&i| cache[i].used).unwrap();
                        cache.swap_remove(old);
                    }
                    cache.push(HourKept { epoch, ..Default::default() });
                    cache.len() - 1
                }
            }
        });
        let t0 = now_ms();
        let keys = vers.map(|v| self.share_keys(net, svc, epoch, v, &others, nb));
        let t1 = now_ms();
        let mut fresh: Vec<Option<LineHour>> = (0..nb).map(|_| None).collect();
        let mut fresh_n = 0;
        for l in 0..nb {
            let held = at.and_then(|i| cache[i].lines.get(l)?.as_ref());
            let key = keys.as_ref().map_or(0, |k| k[l]);
            if held.map_or(false, |b| b.key == key && b.trips == count[l]) {
                continue;
            }
            let mut b = self.line_hour(net, svc, epoch, l);
            b.key = key;
            b.trips = count[l];
            b.tr.reserve(count[l]);
            fresh[l] = Some(b);
            fresh_n += 1;
        }
        // the loads of the trips of the lines worked out again, in the hour's order
        if fresh_n > 0 {
            self.fill_trip_loads(net, svc, &mut days, trips, &mut fresh);
        }
        let t2 = now_ms();
        let lines: &Vec<Option<LineHour>> = match at {
            Some(i) => {
                let hk = &mut cache[i];
                hk.used = self.hour_clock;
                hk.lines.resize(nb, None);
                for (l, b) in fresh.iter_mut().enumerate() {
                    if b.is_some() {
                        hk.lines[l] = b.take();
                    }
                }
                &hk.lines
            }
            None => &fresh,
        };
        let out = Self::assemble(trips, lines);
        self.kept_hours = cache;
        self.lap[2..6].copy_from_slice(&[t1 - t0, t2 - t1, now_ms() - t2, fresh_n as f64]);
        out
    }

    fn assemble(trips: &[Trip], lines: &[Option<LineHour>]) -> Vec<f32> {
        let share = |l: usize| lines[l].as_ref().expect("every line has its share");
        let mut offs: Vec<f32> = Vec::with_capacity(trips.len() * 2);
        let mut loads: Vec<f32> = vec![];
        let mut next = vec![0usize; lines.len()];
        for t in trips {
            let l = t.line as usize;
            let b = share(l);
            let (off, len, dur) = b.tr[next[l]];
            next[l] += 1;
            if off < 0 {
                offs.push(-1.0);
            } else {
                offs.push(loads.len() as f32);
                loads.extend_from_slice(&b.loads[off as usize..off as usize + len as usize]);
            }
            offs.push(dur);
        }
        let (mut queues, mut events, mut arrive) = (vec![], vec![], vec![]);
        let mut pulses: Vec<(f32, f32, f32, f32)> = vec![];
        let (mut full, mut peaks, mut hours): (Vec<f32>, Vec<f32>, Vec<f32>) = (vec![], vec![], vec![]);
        for b in lines.iter().flatten() {
            let (e0, p0) = (events.len() / 2, pulses.len());
            for row in b.queues.chunks_exact(QUEUE_STRIDE) {
                let at = queues.len();
                queues.extend_from_slice(row);
                queues[at + 8] = (row[8] as usize + e0) as f32;
                queues[at + 10] = (row[10] as usize + p0) as f32;
            }
            events.extend_from_slice(&b.events);
            arrive.extend_from_slice(&b.arrive);
            pulses.extend_from_slice(&b.pulses);
            full.extend_from_slice(&b.full);
            peaks.extend_from_slice(&b.peaks);
            hours.extend_from_slice(&b.hours);
        }
        let mut out = Vec::with_capacity(6 + offs.len() + loads.len() + queues.len() + events.len() + arrive.len() + pulses.len() * 4 + full.len());
        out.extend_from_slice(&[trips.len() as f32, loads.len() as f32, (queues.len() / QUEUE_STRIDE) as f32, (events.len() / 2) as f32, pulses.len() as f32]);
        out.extend_from_slice(&offs);
        out.extend_from_slice(&loads);
        out.extend_from_slice(&queues);
        out.extend_from_slice(&events);
        for p in &pulses {
            out.extend([p.0, p.1]);
        }
        out.extend_from_slice(&arrive);
        for p in &pulses {
            out.extend([p.2, p.3]);
        }
        out.push((full.len() / 2) as f32);
        out.extend_from_slice(&full);
        out.extend_from_slice(&peaks);
        out.extend_from_slice(&hours);
        out
    }
}
