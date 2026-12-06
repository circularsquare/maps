//! Solving a period, the crowding rounds, and the per-route-node results.

use super::*;

#[wasm_bindgen]
impl DemandApi {
    /// Run one solve and one crowding round on a small cross of two lines at the pack origin,
    /// then forget it. V8 runs a wasm function's first calls in its baseline compiler and swaps
    /// in optimised code only for later calls, so the first real solve took 3x as long as the
    /// next ones (notes/T-026.md); a worker calls this once after opening the city. Returns ms.
    pub fn warm_up(&mut self) -> f64 {
        let t0 = now_ms();
        let mut xy = vec![];
        for i in -6..=6 {
            xy.extend([i as f32 * 1000.0, 0.0]);
        }
        let mut b = vec![];
        for i in -6..=6i32 {
            if i == 0 {
                b.push(6u32);
            } else {
                b.push((xy.len() / 2) as u32);
                xy.extend([0.0, i as f32 * 1000.0]);
            }
        }
        let stops: Vec<u32> = (0..13).chain(b).collect();
        let times: Vec<f32> = (0..2).flat_map(|_| (0..6).flat_map(|r| (0..13).map(move |k| if (r < 3 && k == 12) || (r >= 3 && k == 0) { 0.0 } else { 90.0 }))).collect();
        if self.set_network(&xy, &[13, 13], &stops, &times, &[12.0, 6.0, 3.0, 12.0, 6.0, 3.0], &[8.0, 8.0]).is_ok() {
            self.solve(0);
            self.crowd(0);
        }
        self.per.iter_mut().for_each(|p| *p = None);
        self.svc = None;
        self.sz = None;
        self.want.clear();
        self.od_st.clear();
        self.od_at.clear();
        clear_skim_cache();
        now_ms() - t0
    }

    /// The free-flow first estimate for period `q` (SPEC 4.4). False if there is no network.
    pub fn solve(&mut self, q: usize) -> bool {
        let t0 = now_ms();
        let Some(svc) = &self.svc else { return false };
        if q >= PERIODS {
            return false;
        }
        let p = self.params(q);
        let trips = self.gr.total * p.period_share as f64;
        let walk0 = self.walk_all * p.period_share as f64;
        let net = Self::period_net(svc, q);
        let mut g = build_graph(&net, &p);
        put_fares(&mut g, &self.fare_curve, &self.fare_zones, &self.fare_km, &self.fare_mul, &self.base_mul, self.base.fare_min, self.fare_per_km, self.base.fare_w);
        let no_crowding = vec![1.0; g.rn_ride.len()];
        set_crowding(&mut g, &no_crowding);
        let xi = xfer_index(&g);
        let mut xfer = vec![0.0; xi.len];
        let (rail, rail_walk, avg, pairs, sub, rail_d, len) = if self.sz.is_some() {
            self.pass(&g, &p, q, Some((&xi, &mut xfer)))
        } else {
            (0.0, 0.0, Loads::zero(g.n_st, g.n - g.n_st), 0, SubOut::empty(), FareSense::default(), LenOut::zero())
        };
        let walk0 = if self.part.0 == 0 { walk0 } else { 0.0 };
        let unr0 = if self.part.0 == 0 { self.unr_all * p.period_share as f64 } else { 0.0 };
        let unr = unr0 - sub.unr_rail();
        self.per[q] = Some(Period { net, p, g, avg, rail, rail_d, len, walk: walk0 - rail_walk, unr, trips, round: 0, ms: now_ms() - t0, pairs, sub, fac: no_crowding, uniform: true, seen: vec![], xi, xfer, part: self.part });
        true
    }

    /// T-1538: a first estimate of period `to` from period `from`'s free-flow solve, in a few ms:
    /// `to`'s own network and graph, `from`'s mode choice, loads and places scaled by the two
    /// periods' trips (each a share of the day's). Only for figures shown before `to` is solved;
    /// `solve(to)` replaces it whole. False unless `from` is solved at free flow.
    pub fn estimate(&mut self, from: usize, to: usize) -> bool {
        let Some(svc) = &self.svc else { return false };
        let Some(Some(src)) = self.per.get(from) else { return false };
        if to >= PERIODS || to == from || src.round != 0 {
            return false;
        }
        let p = self.params(to);
        let trips = self.gr.total * p.period_share as f64;
        let k = if src.trips > 0.0 { trips / src.trips } else { 0.0 };
        let net = Self::period_net(svc, to);
        let mut g = build_graph(&net, &p);
        if g.rn_ride.len() != src.g.rn_ride.len() || g.n != src.g.n {
            return false;
        }
        put_fares(&mut g, &self.fare_curve, &self.fare_zones, &self.fare_km, &self.fare_mul, &self.base_mul, self.base.fare_min, self.fare_per_km, self.base.fare_w);
        let no_crowding = vec![1.0; g.rn_ride.len()];
        set_crowding(&mut g, &no_crowding);
        let xi = xfer_index(&g);
        let xfer = if xi.len == src.xi.len { src.xfer.iter().map(|x| x * k as f32).collect() } else { vec![0.0; xi.len] };
        let mut rail_d = src.rail_d.clone();
        rail_d.scale(k);
        let mut len = src.len.clone();
        len.scale(k, k, k);
        let est = Period { avg: src.avg.scaled(k as f32), rail: src.rail * k, rail_d, len, walk: src.walk * k, unr: src.unr * k, trips, round: 0, ms: 0.0, pairs: src.pairs, sub: src.sub.scaled(k as f32), fac: no_crowding, uniform: true, seen: vec![], net, p, g, xi, xfer, part: src.part };
        self.per[to] = Some(est);
        true
    }

    /// T-1543: the next `solve`s cover part `k` of `n` of the origins (`kernel::mode_choice_part`),
    /// so that copies in `n` workers solve one period together, the page adding their figures up;
    /// `set_part(0, 1)` all of them again. Such a period is for figures shown before the period is
    /// solved whole (it is never crowded on), as `estimate`'s.
    pub fn set_part(&mut self, k: u32, n: u32) {
        self.part = if n > 1 && k < n { (k, n) } else { (0, 1) };
    }

    /// T-1543: drop period `q`'s result (a part's, held for a period this worker does not solve).
    pub fn forget_period(&mut self, q: usize) {
        if let Some(p) = self.per.get_mut(q) {
            *p = None;
        }
    }

    /// One crowding round for period `q` (a penalty per segment from the averaged loads, then
    /// search, mode choice and assignment again, averaged in). False if `q` has no solve yet.
    pub fn crowd(&mut self, q: usize) -> bool {
        let Some(Some(st)) = self.per.get(q) else { return false };
        let total = [&st.avg.seg[..], &st.avg.rn_board[..], &st.avg.rn_alight[..]].concat();
        self.crowd_in(q, &total)
    }

    /// One population's assignment under the complete shared-world loads. `total` includes this
    /// population; it is frozen before ANY population advances its round. It is the segment loads
    /// per route node, then the boardings and then the alightings per route node (riders left
    /// behind, T-188, `kernel::round_costs`); the segment loads alone price crowding only.
    pub fn crowd_with_external(&mut self, q: usize, total: &[f32]) -> bool {
        let t = self.svc.as_ref().and_then(|s| s.fold.as_ref()).map(|f| f.in_total(total));
        self.crowd_in(q, t.as_deref().unwrap_or(total))
    }
    /// `crowd_with_external` on totals in the demand network's route nodes (T-4094).
    pub(crate) fn crowd_in(&mut self, q: usize, total: &[f32]) -> bool {
        let Some(Some(st)) = self.per.get(q) else { return false };
        let Some((fac, left)) = round_costs(&st.g, &st.net, &st.p, total) else { return false };
        let t0 = now_ms();
        let Some(mut st) = self.per.get_mut(q).and_then(|p| p.take()) else { return false };
        if self.sz.is_some() {
            if settled(&mut st.seen, &total[..st.g.rn_line.len()]) || (st.uniform && fac == st.fac && left == st.g.rn_left) {
                // The period's loads have settled (T-434), or nothing is crowded enough to change a
                // cost, so this round would solve what the round before did (T-119).
                st.round += 1;
                st.ms = now_ms() - t0;
                self.per[q] = Some(st);
                return true;
            }
            set_crowding(&mut st.g, &fac);
            st.g.rn_left = left.into();
            st.uniform = false;
            st.fac = fac;
            let mut xfer = vec![0.0; st.xi.len];
            let (rail, rail_walk, l, _, sub, rail_d, len) = self.pass(&st.g, &st.p, q, Some((&st.xi, &mut xfer)));
            st.round += 1;
            let r = st.round;
            msa(&mut st.xfer, &xfer, r);
            msa(&mut st.avg.seg, &l.seg, r);
            msa(&mut st.avg.board, &l.board, r);
            msa(&mut st.avg.alight, &l.alight, r);
            msa(&mut st.avg.rn_board, &l.rn_board, r);
            msa(&mut st.avg.rn_alight, &l.rn_alight, r);
            msa(&mut st.avg.entry, &l.entry, r);
            msa(&mut st.avg.exit, &l.exit, r);
            msa(&mut st.avg.rn_fare_x, &l.rn_fare_x, r);
            msa(&mut st.avg.rn_base_x, &l.rn_base_x, r);
            st.sub.msa(&sub, r);
            let w = 1.0 / (r as f64 + 1.0);
            st.avg.dropped += (l.dropped - st.avg.dropped) * w;
            st.rail += (rail - st.rail) * w;
            st.rail_d.toward(rail_d, w);
            st.len.toward(&len, w);
            let walk = self.walk_all * st.p.period_share as f64 - rail_walk;
            st.walk += (walk - st.walk) * w;
            if !self.unr_home.is_empty() {
                st.unr = self.unr_all * st.p.period_share as f64 - st.sub.unr_rail();
            }
        } else {
            st.round += 1;
        }
        st.ms = now_ms() - t0;
        self.per[q] = Some(st);
        true
    }

    /// After the last crowding round (T-1070, T-1255): period `q`'s riders held to those who wait
    /// for a train with room no longer than `WAIT_FOR_ROOM_S` (`kernel::capacity_fit`) from
    /// `total`, every population's final loads as `crowd_with_external` takes them, then optionally
    /// the riders coming to each platform; those turned away go by car or on foot as the pair's
    /// other riders do. False if `q` has no solve or `total` another layout.
    pub fn cap_with_external(&mut self, q: usize, total: &[f32]) -> bool {
        let t = self.svc.as_ref().and_then(|s| s.fold.as_ref()).map(|f| f.in_total(total));
        self.cap_in(q, t.as_deref().unwrap_or(total))
    }
    /// `cap_with_external` on totals in the demand network's route nodes (T-4094).
    pub(crate) fn cap_in(&mut self, q: usize, total: &[f32]) -> bool {
        let Some(Some(st)) = self.per.get_mut(q) else { return false };
        let Some(fit) = capacity_fit(&st.g, &st.net, &st.p, total) else { return false };
        let Some(sz) = self.sz.as_ref() else { return true };
        if !fit.any {
            return true;
        }
        let (keep, all) = cap_loads(&st.g, &fit, &st.xi, &mut st.avg, &mut st.xfer);
        // a period's commutes run both ways: to work entering at the home end, home at the work end
        let (w, h) = (TO_WORK[q], TO_HOME[q]);
        let (fw, fh) = (w / (w + h), h / (w + h));
        let all = all as f32;
        let sub = &mut st.sub;
        let (mut lost0, mut lost1) = (0f64, 0f64);
        for u in 0..sz.n {
            let ks = sz.acc_off[u] as usize..sz.acc_off[u + 1] as usize;
            let (mut h0, mut h1, mut w0, mut w1) = (0f32, 0f32, 0f32, 0f32);
            for k in ks {
                let k_st = keep[sz.acc_st[k] as usize];
                if let Some(v) = sub.acc_home.get_mut(k) {
                    h0 += *v;
                    *v *= fw * k_st + fh * all;
                    h1 += *v;
                }
                if let Some(v) = sub.acc_work.get_mut(k) {
                    w0 += *v;
                    *v *= fw * all + fh * k_st;
                    w1 += *v;
                }
            }
            let (fh_u, fw_u) = (if h0 > 0.0 { h1 / h0 } else { all }, if w0 > 0.0 { w1 / w0 } else { all });
            if let Some(v) = sub.rail_home.get_mut(u) {
                *v *= fh_u;
            }
            if let Some(v) = sub.walk_lost_home.get_mut(u) {
                lost0 += *v as f64;
                *v *= fh_u;
                lost1 += *v as f64;
            }
            if let Some(v) = sub.rail_work.get_mut(u) {
                *v *= fw_u;
            }
            if let Some(v) = sub.walk_lost_work.get_mut(u) {
                *v *= fw_u;
            }
            // T-2214: those turned away between two land parts stay home
            if let Some(v) = sub.unr_lost_home.get_mut(u) {
                *v *= fh_u;
            }
            if let Some(v) = sub.unr_lost_work.get_mut(u) {
                *v *= fw_u;
            }
        }
        let m = self.od_st.len();
        if sub.od.len() == m * m {
            let od = &sub.od;
            let kept = HalfTable::build(m * m, |x| od.get(x) * (fw * keep[self.od_st[x / m] as usize] + fh * keep[self.od_st[x % m] as usize]));
            sub.od = kept;
        }
        st.rail *= all as f64;
        st.rail_d.scale(all as f64);
        let rail_walk = self.walk_all * st.p.period_share as f64 - st.walk;
        let kw = if lost0 > 0.0 { lost1 / lost0 } else { all as f64 };
        st.walk += rail_walk * (1.0 - kw);
        // T-2365: the bins follow, the trips between land parts by what their subzones kept
        let unr_before: f64 = st.len.unr[..N_LEN].iter().sum();
        if !self.unr_home.is_empty() {
            st.unr = self.unr_all * st.p.period_share as f64 - st.sub.unr_rail();
        }
        let ku = if unr_before > 0.0 { st.sub.unr_rail() / unr_before } else { all as f64 };
        st.len.scale(all as f64, kw, ku);
        true
    }

    /// Period `q`: round (0 = free flow), trips, rail trips, walked trips, ms of the last stage,
    /// subzone pairs, segments over seats at the busiest hour, worst load as a share of crush,
    /// rider-weighted p50 and p90 crowding penalty, (T-1300) the fare sensitivity
    /// (`FareSense`: d, d_km, km) and (T-2214) the trips no way serves (between two land parts,
    /// not by rail; driving is trips less rail, walking and these). Empty if `q` has no solve. A part of the origins (T-1543) has
    /// the trips only in its first part and no crowding figures, which would not add up.
    pub fn summary(&self, q: usize) -> Vec<f64> {
        let Some(Some(st)) = self.per.get(q) else { return vec![] };
        let (_, cs) = if st.part.1 > 1 { (vec![], CrowdStats { segs_over_seats: 0, segs: 0, max_load_of_crush: 0.0, p50: 0.0, p90: 0.0 }) } else { crowd_factors(&st.g, &st.net, &st.avg, &st.p) };
        vec![
            st.round as f64,
            if st.part.0 == 0 { st.trips } else { 0.0 },
            st.rail,
            st.walk,
            st.ms,
            st.pairs as f64,
            cs.segs_over_seats as f64,
            cs.max_load_of_crush as f64,
            cs.p50 as f64,
            cs.p90 as f64,
            st.rail_d.d,
            st.rail_d.d_km,
            st.rail_d.km,
            st.unr,
        ]
    }

    /// T-3923: trips in period `q` taken towards a station the strategy search never reached, so
    /// walked nowhere (0 when none; they are still in the entries and exits). 0 if `q` has no solve.
    pub fn dropped(&self, q: usize) -> f64 {
        self.per.get(q).and_then(|p| p.as_ref()).map_or(0.0, |st| st.avg.dropped)
    }

    /// Riders in period `q` on the segment leaving each route node (0 at a run's last stop).
    pub fn seg(&self, q: usize) -> Vec<f32> {
        self.per.get(q).and_then(|p| p.as_ref()).map_or(vec![], |st| self.svc().out_load(st.avg.seg.clone()))
    }
    /// Riders in period `q` boarding at each route node.
    pub fn board(&self, q: usize) -> Vec<f32> {
        self.per.get(q).and_then(|p| p.as_ref()).map_or(vec![], |st| self.svc().out_split(st.avg.rn_board.clone()))
    }
    /// Riders in period `q` leaving the train at each route node.
    pub fn alight(&self, q: usize) -> Vec<f32> {
        self.per.get(q).and_then(|p| p.as_ref()).map_or(vec![], |st| self.svc().out_split(st.avg.rn_alight.clone()))
    }
    /// The fare curve's extra in period `q` (T-1143), US$, at each route node where the trips paying
    /// it first board: what the trips pay beyond the base and the first stretch's rate per km; with
    /// the transfer fares (T-1801) at the route nodes riders board after changing.
    pub fn fare_extra(&self, q: usize) -> Vec<f32> {
        self.per.get(q).and_then(|p| p.as_ref()).map_or(vec![], |st| self.svc().out_split(fare_extra_usd(&st.avg.rn_fare_x, &st.p, &st.g, &st.xi, &st.xfer)))
    }
    /// T-3578: what the base's own multiples add past one base in period `q`, US$ (below 0 under 1), on the km
    /// ridden from each route node; all 0 while no line has one. Income adds it to the base fares it shares out.
    pub fn base_extra(&self, q: usize) -> Vec<f32> {
        self.per.get(q).and_then(|p| p.as_ref()).map_or(vec![], |st| self.svc().out_split(fare_x_usd(&st.avg.rn_base_x, st.p.fare_w)))
    }
    /// Riders in period `q` boarding at each route node after changing lines (T-1530); empty when
    /// the period has no result.
    pub fn transfers_in(&self, q: usize) -> Vec<f32> {
        self.per.get(q).and_then(|p| p.as_ref()).map_or(vec![], |st| self.svc().out_split(transfers_in(&st.g, &st.xi, &st.xfer)))
    }
    /// `transfers` on a kind of day (T-260): each period's riders times the commute's load factor.
    pub fn transfers_day(&self, sel: &[u8], day: u32) -> Vec<f32> {
        let Some(svc) = self.svc.as_ref() else { return vec![] };
        let dsel = svc.in_any(sel);
        let mut out = vec![];
        for (q, st) in self.per.iter().enumerate() {
            let Some(st) = st else { continue };
            let at = out.len();
            transfer_pairs(&st.g, &st.xi, &st.xfer, &dsel, &mut out);
            scale_triples(&mut out[at..], load_factor(day as usize, WORK, q));
        }
        svc.out_pairs(out, sel)
    }
    /// Load at the period's busiest hour on the segment leaving each route node, as a share of
    /// the crush capacity of the trains running then (0 where none run).
    pub fn load_of_crush(&self, q: usize) -> Vec<f32> {
        let Some(Some(st)) = self.per.get(q) else { return vec![] };
        self.svc().out_load(
            (0..st.avg.seg.len())
                .map(|r| {
                    let l = st.g.rn_line[r] as usize;
                    let tph = 60.0 / st.net.line_headway_min[l][q];
                    let crush = tph * st.net.line_crush[l];
                    if crush > 0.0 { st.avg.seg[r] / st.p.period_hours * st.p.peak_hour_factor / crush } else { 0.0 }
                })
                .collect(),
        )
    }
}
