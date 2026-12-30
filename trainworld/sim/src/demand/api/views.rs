use super::*;

#[wasm_bindgen]
impl DemandApi {
    // --- Demand views (T-078 for T-084; notes/T-078.md). A worker holds only its own periods,
    // so each answers for the periods it has solved and the main thread adds them up.

    /// Periods this worker has a result for, as a bit mask (bit q = period q).
    pub fn solved_mask(&self) -> u32 {
        (0..PERIODS).filter(|&q| self.period(q).is_some()).fold(0, |m, q| m | 1 << q)
    }

    /// Selected commute trip legs: outward then return, each mode-major, five periods.
    /// Same endpoint allocation as cell_modes_day; this is a period-specific mode query.
    /// Each period's legs use the commute load factor and the day's outward and return shares.
    pub fn purpose_timing_day(&self, end: u32, cells: &[u32], day: u32) -> Vec<f32> {
        self.purpose_timing_in(self.selection_view(None), end, cells, day, u32::MAX)
    }

    /// `purpose_timing_day` over the solved periods in `mask` alone (bit q = period q; T-336): a
    /// zone no station reaches, held by the auxiliary worker alone, answers for each solving
    /// worker's periods in turn, so a selection's figures add up as a solve's would.
    pub fn purpose_timing_mask_day(&self, end: u32, cells: &[u32], mask: u32, day: u32) -> Vec<f32> {
        self.purpose_timing_in(self.selection_view(None), end, cells, day, mask)
    }

    pub fn shown_purpose_timing_day(&self, end: u32, cells: &[u32], day: u32) -> Vec<f32> {
        self.shown.as_ref().map_or_else(Vec::new, |h| self.purpose_timing_in(self.selection_view(Some(h)), end, cells, day, u32::MAX))
    }

    fn purpose_timing_in(&self, view: SelectionView<'_>, end: u32, cells: &[u32], day: u32, mask: u32) -> Vec<f32> {
        let day = day as usize;
        let n = self.city.len();
        let mut out = vec![0.0; 30];
        for q in 0..PERIODS {
            if mask >> q & 1 == 0 { continue; }
            let Some(sub) = view.sub[q] else { continue };
            let mut sums = vec![0.0; 6 * view.sz.map_or(0, |s| s.n)];
            let ns = sums.len() / 6;
            if ns > 0 {
                sums[..ns].copy_from_slice(&sub.rail_home);
                sums[ns..2*ns].copy_from_slice(&sub.rail_work);
                sums[2*ns..3*ns].copy_from_slice(&sub.walk_lost_home);
                sums[3*ns..4*ns].copy_from_slice(&sub.walk_lost_work);
                if !sub.unr_lost_home.is_empty() {
                    sums[4*ns..5*ns].copy_from_slice(&sub.unr_lost_home);
                    sums[5*ns..].copy_from_slice(&sub.unr_lost_work);
                }
            }
            let modes = self.modes_cells(view.sz, &sums, WEEKDAY as u32);
            let share = TO_WORK[q] + TO_HOME[q];
            for &c in cells {
                let c = c as usize;
                if c >= n { continue; }
                let base = (end.min(1) as usize * 3) * n + c;
                let rail = 2.0 * modes[base];
                // cell_modes_day includes all-day walking/driving baselines: take this period's
                // baseline and subtract its actual rail diversion, rather than scaling daily rail.
                let z = self.z.cell_zone[c] as usize;
                let daily_total = if end == 0 { self.city.pop[c] * self.home_k[z] } else { self.city.jobs[c] * self.work_k[z] };
                let s = self.slot(c);
                let (mass, zmass, walkz) = if end == 0 { (self.city.pop[c], self.slot_w(s, true), self.walk_home_zone[s]) }
                    else { (self.city.jobs[c], self.slot_w(s, false), self.walk_work_zone[s]) };
                let (lost, unr_lost) = if let Some(sz) = view.sz {
                    let u = sz.cell[c];
                    if u == u32::MAX { (0.0, 0.0) } else {
                        let u = u as usize;
                        let denom = if end == 0 { sz.pop[u] } else { sz.jobs[u] };
                        let v = if end == 0 { sub.walk_lost_home[u] } else { sub.walk_lost_work[u] };
                        if denom > 0.0 { (v * mass / denom, sub.unr_lost(end == 0, u) * mass / denom) } else { (0.0, 0.0) }
                    }
                } else { (0.0, 0.0) };
                let walk = ((walkz / zmass.max(1e-9)) as f32 * mass * share - lost).max(0.0);
                // T-2214: the trips no way serves are in no mode here
                let unr = (self.unr_per(c, end == 0) * mass * share - unr_lost).max(0.0);
                let drive = (daily_total * share - rail - walk - unr).max(0.0);
                let f = load_factor(day, WORK, q);
                let (tw, th) = (share_out(day, WORK, q), share_ret(day, WORK, q));
                let sh = tw + th;
                for (m, v) in [rail, walk, drive].into_iter().enumerate() {
                    out[m*5+q] += v * f * tw / sh;
                    out[15+m*5+q] += v * f * th / sh;
                }
            }
        }
        out
    }


    /// Rail trips by subzone summed over this worker's solved periods, six blocks of
    /// `n_subzones`: rail by home/work, the walkers rail takes by home/work, then (T-2214) the rail
    /// trips between two land parts by home/work (0 with no parts). Add the blocks of every
    /// worker and pass the sum to `cell_modes_day`.
    pub fn sub_sums(&self) -> Vec<f32> {
        self.sub_sums_day(WEEKDAY as u32)
    }

    /// `sub_sums` on a kind of day (T-260, `days.rs`): each period's rail weighed by the commute's
    /// load factor that day (exactly 1 on a weekday).
    pub fn sub_sums_day(&self, day: u32) -> Vec<f32> {
        self.sub_sums_in(self.selection_view(None), day)
    }

    pub fn shown_sub_sums_day(&self, day: u32) -> Vec<f32> {
        self.shown.as_ref().map_or_else(Vec::new, |h| self.sub_sums_in(self.selection_view(Some(h)), day))
    }

    fn sub_sums_in(&self, view: SelectionView<'_>, day: u32) -> Vec<f32> {
        let ns = view.sz.map_or(0, |s| s.n);
        let mut out = vec![0f32; 6 * ns];
        for q in 0..PERIODS {
            let Some(sub) = view.sub[q] else { continue };
            if sub.rail_home.len() != ns {
                continue;
            }
            let f = load_factor(day as usize, WORK, q);
            for (b, v) in [&sub.rail_home, &sub.rail_work, &sub.walk_lost_home, &sub.walk_lost_work, &sub.unr_lost_home, &sub.unr_lost_work].into_iter().enumerate() {
                for (o, &x) in out[b * ns..(b + 1) * ns].iter_mut().zip(v) {
                    *o += x * f;
                }
            }
        }
        out
    }

    /// Commuters a day per cell by how they travel, from the day's `sub_sums` of every worker:
    /// six blocks of one value per cell (pack order), at the home end rail, walk, drive, then at
    /// the work end rail, walk, drive. Empty if `sums` does not fit the current network. A
    /// commuter is one person making a trip to work and one home.
    pub fn cell_modes_day(&self, sums: &[f32], day: u32) -> Vec<f32> {
        let mut out = self.modes_cells(self.sz.as_ref(), sums, day);
        out.truncate(6 * self.city.len());
        out
    }

    /// `cell_modes_day`'s six blocks and `cell_unreach_day`'s two, on the kept final's subzones.
    pub fn shown_cell_modes_day(&self, sums: &[f32], day: u32) -> Vec<f32> {
        self.shown.as_ref().map_or_else(Vec::new, |h| self.modes_cells(self.selection_view(Some(h)).sz, sums, day))
    }

    /// T-2365: the commutes a day on `day` by straight-line length, over this worker's solved
    /// periods in `mask` (bit q = period q): eight blocks of one value per bin
    /// (`lengths::trip_length_edges`): trips, rail, walking, no way (T-2214), then the km of each.
    /// Driving is the trips less the other three. Each block adds up to the periods' `summary` as
    /// the day weighs it (`days::load_factor`).
    pub fn trip_lengths_day(&self, day: u32, mask: u32) -> Vec<f64> {
        let b = self.len_base();
        let mut out = vec![0f64; 8 * N_LEN];
        for q in 0..PERIODS {
            if mask >> q & 1 == 0 {
                continue;
            }
            let Some(st) = self.period(q) else { continue };
            let f = load_factor(day as usize, WORK, q) as f64;
            let lead = if st.part.0 == 0 { st.p.period_share as f64 } else { 0.0 };
            for x in 0..2 {
                for k in 0..N_LEN {
                    let i = x * N_LEN + k;
                    out[4 * x * N_LEN + k] += f * lead * b.trips[i];
                    out[(4 * x + 1) * N_LEN + k] += f * st.len.rail[i];
                    out[(4 * x + 2) * N_LEN + k] += f * (lead * b.walk[i] - st.len.walk[i]);
                    out[(4 * x + 3) * N_LEN + k] += f * (lead * b.unr[i] - st.len.unr[i]);
                }
            }
        }
        out
    }

    /// T-2214: commuters a day per cell that no way serves (between two land parts, not by rail),
    /// from the day's `sub_sums_day` as `cell_modes_day` counts its modes: two blocks of one value
    /// per cell, at the home end and at the work end (0 everywhere in a pack with one land part).
    /// `cell_modes_day`'s drive leaves them out.
    pub fn cell_unreach_day(&self, sums: &[f32], day: u32) -> Vec<f32> {
        let mut out = self.modes_cells(self.sz.as_ref(), sums, day);
        if out.is_empty() {
            return out;
        }
        out.split_off(6 * self.city.len())
    }

    /// `cell_modes_day`'s six blocks, then `cell_unreach_day`'s two.
    pub(super) fn modes_cells(&self, sz: Option<&Subzones>, sums: &[f32], day: u32) -> Vec<f32> {
        let r = day_rate(day as usize, WORK);
        let n = self.city.len();
        // No subzones (a network with no running line): nobody by rail, everyone walks or drives.
        // An empty answer would leave the demand views on the previous network's (T-099).
        let ns = sz.map_or(0, |s| s.n);
        if sums.len() != 6 * ns {
            return vec![];
        }
        let (scell, spop, sjobs): (&[u32], &[f32], &[f32]) = match sz {
            Some(s) => (&s.cell, &s.pop, &s.jobs),
            None => (&[], &[], &[]),
        };
        let mut out = vec![0f32; 8 * n];
        for c in 0..n {
            let zc = self.z.cell_zone[c] as usize;
            let sc = self.slot(c);
            let (pop, jobs) = (self.city.pop[c], self.city.jobs[c]);
            let u = scell.get(c).copied().unwrap_or(u32::MAX);
            // home end
            let total = pop * self.home_k[zc] * r;
            let mut walk = if self.slot_w(sc, true) > 0.0 { (self.walk_home_zone[sc] / self.slot_w(sc, true)) as f32 * pop * r } else { 0.0 };
            let mut unr = self.unr_per(c, true) * pop * r;
            let mut rail = 0.0;
            if u != u32::MAX && spop[u as usize] > 0.0 {
                let f = pop / spop[u as usize] / 2.0;
                rail = sums[u as usize] * f;
                walk -= sums[2 * ns + u as usize] * f;
                unr -= sums[4 * ns + u as usize] * f;
            }
            let (walk, unr) = (walk.max(0.0), unr.max(0.0));
            out[c] = rail;
            out[n + c] = walk;
            out[2 * n + c] = (total - rail - walk - unr).max(0.0);
            out[6 * n + c] = unr;
            // work end
            let total = jobs * self.work_k[zc] * r;
            let mut walk = if self.slot_w(sc, false) > 0.0 { (self.walk_work_zone[sc] / self.slot_w(sc, false)) as f32 * jobs * r } else { 0.0 };
            let mut unr = self.unr_per(c, false) * jobs * r;
            let mut rail = 0.0;
            if u != u32::MAX && sjobs[u as usize] > 0.0 {
                let f = jobs / sjobs[u as usize] / 2.0;
                rail = sums[ns + u as usize] * f;
                walk -= sums[3 * ns + u as usize] * f;
                unr -= sums[5 * ns + u as usize] * f;
            }
            let (walk, unr) = (walk.max(0.0), unr.max(0.0));
            out[3 * n + c] = rail;
            out[4 * n + c] = walk;
            out[5 * n + c] = (total - rail - walk - unr).max(0.0);
            out[7 * n + c] = unr;
        }
        out
    }


    /// One station's riders over this worker's solved periods, commuters a day, packed (`station`
    /// is an index into `set_network`'s station list; stations merged for demand answer as one):
    /// `[n_home, n_work, walked, rode, home cells.., their riders.., work cells.., their riders..,
    /// work zones of the home riders (one per zone).., home zones of the work riders (one per
    /// zone)..]`. Home riders live in those cells and use this station at the home end of their
    /// commute, `walked` of them on foot and `rode` by a ride (T-371, T-374; commutes only, the
    /// same unit as the riders); work riders work there and use it at the work end. Cell and zone indices are exact in f32
    /// (under 2^24). Empty if there is no network or no such station.
    pub fn station_riders_day(&self, station: u32, day: u32) -> Vec<f32> {
        let (Some(sz), Some(svc)) = (self.sz.as_ref(), self.svc.as_ref()) else { return vec![] };
        let Some(&a) = svc.st_map.get(station as usize) else { return vec![] };
        let a = a as usize;
        let view = self.selection_view(None);
        let s = svc.st_x.len();
        let nz = self.z.n;
        let (mut home_r, mut work_r) = (vec![0f32; sz.n], vec![0f32; sz.n]);
        let (mut to_zone, mut from_zone) = (vec![0f32; nz], vec![0f32; nz]);
        let (mut dep, mut arr) = (vec![0f32; s], vec![0f32; s]);
        let (mut walked, mut rode) = (0f32, 0f32);
        for q in 0..PERIODS {
            let Some(st) = self.period(q) else { continue };
            let sub = &st.sub;
            if sub.acc_home.len() != sz.acc_st.len() || sub.od.len() != self.od_st.len() * self.od_st.len() {
                continue;
            }
            dep.iter_mut().for_each(|v| *v = 0.0);
            arr.iter_mut().for_each(|v| *v = 0.0);
            let f = load_factor(day as usize, WORK, q);
            for (k, &t) in sz.acc_st.iter().enumerate() {
                dep[t as usize] += sub.acc_home[k];
                arr[t as usize] += sub.acc_work[k];
            }
            for u in 0..sz.n {
                for k in sz.acc_off[u] as usize..sz.acc_off[u + 1] as usize {
                    let t = sz.acc_st[k] as usize;
                    if t == a {
                        home_r[u] += sub.acc_home[k] * f;
                        work_r[u] += sub.acc_work[k] * f;
                        if k < sz.acc_mid[u] as usize {
                            walked += sub.acc_home[k] * f;
                        } else {
                            rode += sub.acc_home[k] * f;
                        }
                    }
                    // where this station's home riders work: their trips to station t, spread
                    // over the subzones arriving at t; and where its work riders live
                    let zu = sz.zone[u] as usize;
                    if arr[t] > 0.0 {
                        to_zone[zu] += view.sub_od(sub, a, t) * sub.acc_work[k] / arr[t] * f;
                    }
                    if dep[t] > 0.0 {
                        from_zone[zu] += view.sub_od(sub, t, a) * sub.acc_home[k] / dep[t] * f;
                    }
                }
            }
        }
        let cells = |r: &[f32], w: &[f32], wsub: &[f32]| -> (Vec<f32>, Vec<f32>) {
            let (mut c, mut v) = (vec![], vec![]);
            for u in 0..sz.n {
                if r[u] <= 0.0 || wsub[u] <= 0.0 {
                    continue;
                }
                for &m in &sz.mem[sz.mem_off[u] as usize..sz.mem_off[u + 1] as usize] {
                    let x = r[u] / 2.0 * w[m as usize] / wsub[u];
                    if x > 0.0 {
                        c.push(m as f32);
                        v.push(x);
                    }
                }
            }
            (c, v)
        };
        let (mut hc, mut hv) = cells(&home_r, &self.city.pop, &sz.pop);
        let (mut wc, mut wv) = cells(&work_r, &self.city.jobs, &sz.jobs);
        // T-4094: a stop of a merged group answers for the riders of the cells near it, each cell's
        // shared among the group's stops by nearness (`Fold::near_share`)
        let (mut kh, mut kw) = (1f32, 1f32);
        if let Some(f) = svc.fold.as_ref().filter(|f| f.members(a).len() > 1) {
            let m = f.members(a);
            let keep = |cs: &[f32], vs: &mut [f32]| -> f32 {
                let (mut all, mut kept) = (0f32, 0f32);
                for (c, v) in cs.iter().zip(vs.iter_mut()) {
                    all += *v;
                    *v *= f.near_share(m, station, self.city.x[*c as usize], self.city.y[*c as usize]);
                    kept += *v;
                }
                if all > 0.0 { kept / all } else { f.share(station as usize) }
            };
            kh = keep(&hc, &mut hv);
            kw = keep(&wc, &mut wv);
            let _ = (&mut hc, &mut wc);
        }
        let (walked, rode) = (walked * kh, rode * kh);
        to_zone.iter_mut().for_each(|v| *v *= kh);
        from_zone.iter_mut().for_each(|v| *v *= kw);
        let mut out = Vec::with_capacity(4 + 2 * (hc.len() + wc.len()) + 2 * nz);
        out.extend([hc.len() as f32, wc.len() as f32, walked / 2.0, rode / 2.0]);
        out.extend(hc);
        out.extend(hv);
        out.extend(wc);
        out.extend(wv);
        out.extend(to_zone.iter().map(|&v| v / 2.0));
        out.extend(from_zone.iter().map(|&v| v / 2.0));
        out
    }
}
