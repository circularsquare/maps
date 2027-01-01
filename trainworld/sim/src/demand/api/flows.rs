use super::*;

/// Which of a city's `n` cells a selection holds; unknown cells are ignored.
pub(in crate::demand) fn chosen_cells(n: usize, cells: &[u32]) -> Vec<bool> {
    let mut chosen = vec![false; n];
    for &c in cells {
        if let Some(v) = chosen.get_mut(c as usize) {
            *v = true;
        }
    }
    chosen
}

/// Of a selection's `far` cells and their rail, walking, driving and no-way legs, the legs whose far cell is
/// selected too: a Total selection has them from its homes and again from its destinations.
pub(in crate::demand) fn inside_legs(chosen: &[bool], far: impl Iterator<Item = (u32, [f32; 4])>) -> [f32; 4] {
    let sum = far.filter(|&(c, _)| chosen[c as usize]).fold([0f64; 4], |a, (_, l)| std::array::from_fn(|m| a[m] + l[m] as f64));
    sum.map(|v| v as f32)
}

#[wasm_bindgen]
impl DemandApi {
    // --- Flows (T-098 for T-097's bubbles; notes/T-098.md): for a set of cells at one end of the
    // commute (homes, or jobs), all their commuters by mode spread over the other end. Two steps,
    // like `sub_sums` and `cell_modes_day`: every worker gives the rail part of its periods
    // (`flow_rail_day`), the main thread adds them up, one worker spreads everything (`flows_day`).

    /// The selection's share of each subzone at its end (`end` 0: homes, 1: jobs), by the
    /// commuters living or working in the selected cells. Repeated or unknown cells are ignored.
    pub(super) fn selection(&self, sz: &Subzones, end: u32, cells: &[u32]) -> Vec<f32> {
        let (w, wsub) = if end == 0 { (&self.city.pop, &sz.pop) } else { (&self.city.jobs, &sz.jobs) };
        let mut seen = vec![false; self.city.len()];
        let mut su = vec![0f32; sz.n];
        for &c in cells {
            let c = c as usize;
            if c >= seen.len() || seen[c] {
                continue;
            }
            seen[c] = true;
            let u = sz.cell[c];
            if u != u32::MAX && wsub[u as usize] > 0.0 {
                su[u as usize] += w[c] / wsub[u as usize];
            }
        }
        su
    }


    /// Step 1, every worker: the selected cells' rail trips over this worker's solved periods,
    /// three blocks of `n_subzones`: by subzone at the far end; and for the selected subzones at
    /// their own end, rail trips and the walkers rail takes (whole subzones, not
    /// scaled to the selection; `flows_day` does that per cell, as `cell_modes_day` does). Trips, both
    /// directions: add every worker's blocks and pass the sum to `flows_day`. Riders boarding at a
    /// station are assumed to spread over the stations they ride to like all its riders, and
    /// riders leaving at a station over the places they walk to like all of them (as
    /// `station_riders_day`): exact at the near end, a little blurred at the far end. Empty with no
    /// network.
    pub fn flow_rail_day(&self, end: u32, cells: &[u32], day: u32) -> Vec<f32> {
        self.flow_rail_in(self.selection_view(None), end, cells, day)
    }

    pub fn shown_flow_rail_day(&self, end: u32, cells: &[u32], day: u32) -> Vec<f32> {
        self.shown.as_ref().map_or_else(Vec::new, |h| self.flow_rail_in(self.selection_view(Some(h)), end, cells, day))
    }

    fn flow_rail_in(&self, view: SelectionView<'_>, end: u32, cells: &[u32], day: u32) -> Vec<f32> {
        let Some(sz) = view.sz else { return vec![] };
        let su = self.selection(sz, end, cells);
        let (ns, s) = (sz.n, view.stations);
        let mut out = vec![0f32; 4 * ns];
        let (mut dep, mut arr, mut q) = (vec![0f32; s], vec![0f32; s], vec![0f32; s]);
        let mut far_st = vec![0f32; s];
        for p in 0..PERIODS {
            let Some(sub) = view.sub[p] else { continue };
            if sub.acc_home.len() != sz.acc_st.len() || sub.od.len() != view.od_st.len() * view.od_st.len() {
                continue;
            }
            let (near_rail, near_lost) = if end == 0 { (&sub.rail_home, &sub.walk_lost_home) } else { (&sub.rail_work, &sub.walk_lost_work) };
            let f = load_factor(day as usize, WORK, p);
            for u in 0..ns {
                if su[u] > 0.0 {
                    out[ns + u] += near_rail[u] * f;
                    out[2 * ns + u] += near_lost[u] * f;
                    out[3 * ns + u] += sub.unr_lost(end == 0, u) * f;
                }
            }
            dep.iter_mut().for_each(|v| *v = 0.0);
            arr.iter_mut().for_each(|v| *v = 0.0);
            q.iter_mut().for_each(|v| *v = 0.0);
            far_st.iter_mut().for_each(|v| *v = 0.0);
            // stations used at the near end by the selection, and by everyone
            let near_acc = if end == 0 { &sub.acc_home } else { &sub.acc_work };
            for u in 0..ns {
                for k in sz.acc_off[u] as usize..sz.acc_off[u + 1] as usize {
                    let t = sz.acc_st[k] as usize;
                    dep[t] += sub.acc_home[k];
                    arr[t] += sub.acc_work[k];
                    if su[u] > 0.0 {
                        q[t] += su[u] * near_acc[k];
                    }
                }
            }
            // over the station pairs to the stations used at the far end
            for a in 0..s {
                if q[a] <= 0.0 {
                    continue;
                }
                if end == 0 {
                    let f = q[a] / dep[a];
                    let k = view.od_st.len();
                    let i = view.od_at[a] as usize;
                    for (&t, x) in view.od_st.iter().zip(sub.od.range(i * k, (i + 1) * k)) {
                        far_st[t as usize] += f * x;
                    }
                } else {
                    let f = q[a] / arr[a];
                    for (b, o) in far_st.iter_mut().enumerate() {
                        *o += f * view.sub_od(sub, b, a);
                    }
                }
            }
            // and over the places around them
            let (far_acc, far_tot) = if end == 0 { (&sub.acc_work, &arr) } else { (&sub.acc_home, &dep) };
            for v in 0..ns {
                let mut x = 0.0f32;
                for k in sz.acc_off[v] as usize..sz.acc_off[v + 1] as usize {
                    let t = sz.acc_st[k] as usize;
                    if far_st[t] > 0.0 {
                        x += far_st[t] * far_acc[k] / far_tot[t];
                    }
                }
                out[v] += x * f;
            }
        }
        out
    }

    /// Step 2, one worker: the selected cells' commuters a day by mode, from `sums` (every
    /// worker's `flow_rail_day` added up), packed: `[rail, walk, drive, cut rail, cut walk, cut drive,
    /// n, n far cells (pack order).., their rail.., walk.., drive.., no-way, cut no-way,
    /// their no-way.., inside rail, walk, drive, no-way]` (inside: legs whose far cell is selected too). The first three and `no-way` are the selection's totals and match
    /// `cell_modes_day` and `cell_unreach_day` summed over the selected cells. Far cells are
    /// every cell at the other end with commuters from (or to) the selection, rail included;
    /// cells that together hold the last `FLOW_CUT` of them, the smallest, are left out and
    /// their commuters added to the cut totals, so the far cells plus the cut add up to the
    /// totals. Cell indices are exact in f32. Empty if `sums` does not fit the current network.
    pub fn flows_day(&self, end: u32, cells: &[u32], sums: &[f32], day: u32) -> Vec<f32> {
        self.flows_in(self.selection_view(None), end, cells, sums, day)
    }

    pub fn shown_flows_day(&self, end: u32, cells: &[u32], sums: &[f32], day: u32) -> Vec<f32> {
        self.shown.as_ref().map_or_else(Vec::new, |h| self.flows_in(self.selection_view(Some(h)), end, cells, sums, day))
    }

    fn flows_in(&self, view: SelectionView<'_>, end: u32, cells: &[u32], sums: &[f32], day: u32) -> Vec<f32> {
        let rate = day_rate(day as usize, WORK);
        // No subzones (no running line): no rail, everyone walks or drives (T-099; this answered
        // empty before, and a selection's far end never came after a new game).
        let (scell, szone, spart, spop, sjobs, ns): (&[u32], &[u32], &[u16], &[f32], &[f32], usize) = match view.sz {
            Some(s) => (&s.cell, &s.zone, &s.part, &s.pop, &s.jobs, s.n),
            None => (&[], &[], &[], &[], &[], 0),
        };
        let (n, nz) = (self.city.len(), self.z.n);
        if sums.len() != 4 * ns {
            return vec![];
        }
        let home = end == 0;
        let pp = self.base.parts.as_deref();
        let nslots = pp.map_or(nz, |pp| pp.s_part.len());
        let (w, wsub, wzone, walk_zone) = if home { (&self.city.pop, spop, &self.z.pop, &self.walk_home_zone) } else { (&self.city.jobs, sjobs, &self.z.jobs, &self.walk_work_zone) };
        // T-2214: the near end's trips no way serves, left out of its drive
        let mut unr_near = 0f64;
        let (fw, fwsub, fzone) = if home { (&self.city.jobs, sjobs, &self.z.jobs) } else { (&self.city.pop, spop, &self.z.pop) };
        // T-276: each zone's trips kept in the pack per unit of weight
        let kz = if home { &self.home_k } else { &self.work_k };
        // the near end, cell by cell as `cell_modes_day` does
        let (mut rail, mut walk, mut drive, mut lost) = (0f64, 0f64, 0f64, 0f64);
        let mut ws = vec![0f64; nslots];
        let mut seen = vec![false; n];
        for &c in cells {
            let c = c as usize;
            if c >= n || seen[c] || w[c] <= 0.0 {
                continue;
            }
            seen[c] = true;
            let zc = self.z.cell_zone[c] as usize;
            if wzone[zc] <= 0.0 {
                continue;
            }
            let sc = self.slot(c);
            ws[sc] += w[c] as f64 / wzone[zc];
            let total = w[c] * kz[zc] * rate;
            let mut wk = (walk_zone[sc] / self.slot_w(sc, home)) as f32 * w[c] * rate;
            let mut un = self.unr_per(c, home) * w[c] * rate;
            let mut r = 0.0;
            let u = scell.get(c).copied().unwrap_or(u32::MAX);
            if u != u32::MAX && wsub[u as usize] > 0.0 {
                let f = w[c] / wsub[u as usize] / 2.0;
                r = sums[ns + u as usize] * f;
                wk -= sums[2 * ns + u as usize] * f;
                lost += (sums[2 * ns + u as usize] * f) as f64;
                un -= sums[3 * ns + u as usize] * f;
            }
            let (wk, un) = (wk.max(0.0), un.max(0.0));
            rail += r as f64;
            walk += wk as f64;
            unr_near += un as f64;
            drive += (total - r - wk - un).max(0.0) as f64;
        }
        // the far end by slot (zone on one land part, T-2256; zone with no parts): commuters on
        // the same part, commuters across parts, walkers with no rail (same part only), and rail
        let (mut t_same, mut t_apart, mut w_s, mut r_s) = (vec![0f64; nslots], vec![0f64; nslots], vec![0f64; nslots], vec![0f64; nslots]);
        let wt = self.gr.walk_set;
        let nr = &self.nr;
        for a in 0..nz {
            let has = match pp {
                Some(pp) => pp.slots(a).any(|sa| ws[sa] > 0.0),
                None => ws[a] > 0.0,
            };
            if !has {
                continue;
            }
            for b in 0..nz {
                // home end: a is the home zone; job end: a is the work zone
                let (i, j) = if home { (a, b) } else { (b, a) };
                let idx = (self.gr.base(&self.z, i) + self.gr.key(&self.z, j)) as usize;
                let base_t = self.gr.row[i] * self.gr.col[j] * (self.gr.ftab[idx] * self.gr.k(&self.z, i, j)) as f64 * rate as f64;
                let wf = if wt && self.gr.walk_c(idx) < NO_WALK { nr.split(&self.gr, &self.base, i, j, idx) as f64 } else { 0.0 };
                match pp {
                    None => {
                        let t = ws[a] * base_t;
                        t_same[b] += t;
                        if wf > 0.0 {
                            w_s[b] += t * wf;
                        }
                    }
                    Some(pp) => {
                        if fzone[b] <= 0.0 {
                            continue;
                        }
                        for sa in pp.slots(a) {
                            if ws[sa] <= 0.0 {
                                continue;
                            }
                            let pa = pp.s_part[sa];
                            let t_sa = ws[sa] * base_t;
                            for sb in pp.slots(b) {
                                let x = t_sa * (self.slot_w(sb, !home) / fzone[b]);
                                if pp.s_part[sb] == pa {
                                    t_same[sb] += x;
                                    if wf > 0.0 {
                                        w_s[sb] += x * wf;
                                    }
                                } else {
                                    t_apart[sb] += x;
                                }
                            }
                        }
                    }
                }
            }
        }
        for v in 0..ns {
            let z = szone[v] as usize;
            let sb = match pp {
                Some(pp) => pp.slots(z).find(|&s| pp.s_part[s] == spart[v]).unwrap_or(pp.z_off[z] as usize),
                None => z,
            };
            r_s[sb] += sums[v] as f64 / 2.0;
        }
        // the near end counted the walkers rail takes exactly (`lost`); the far end's estimate, from
        // same-part rail by slot, is scaled to match
        let lost_w: f64 = (0..nslots)
            .filter(|&sb| t_same[sb] > 0.0)
            .map(|sb| {
                let rs = r_s[sb] * (t_same[sb] / (t_same[sb] + t_apart[sb]));
                rs * w_s[sb] / t_same[sb]
            })
            .sum();
        let lf = if lost_w > 0.0 { lost / lost_w } else { 0.0 };
        // per far cell: its slot's commuters by its people, rail from its subzone over its cells
        // the selection reaches (T-1920), same-part non-rail split as walk and drive, across-part
        // non-rail as no way
        let (reach, win) = self.far_reach(view.sz, home, cells);
        let mut fc: Vec<(u32, f32, f32, f32, f32)> = vec![];
        for c in 0..n {
            let sb = self.slot(c);
            let fw_s = self.slot_w(sb, !home);
            let t_sb = t_same[sb] + t_apart[sb];
            if fw[c] <= 0.0 || t_sb <= 0.0 || fw_s <= 0.0 {
                continue;
            }
            let tot_same = (t_same[sb] * fw[c] as f64 / fw_s) as f32;
            let tot_apart = (t_apart[sb] * fw[c] as f64 / fw_s) as f32;
            let tot = tot_same + tot_apart;
            let v = scell.get(c).copied().unwrap_or(u32::MAX) as usize;
            let r = if v != u32::MAX as usize && fwsub[v] > 0.0 {
                let wv = win.get(v).copied().unwrap_or(0.0);
                let share = if wv <= 0.0 { fw[c] / fwsub[v] } else if reach[c] { fw[c] / wv } else { 0.0 };
                sums[v] / 2.0 * share
            } else {
                0.0
            };
            let (r_same, r_apart) = if t_apart[sb] <= 0.0 {
                (r, 0.0)
            } else if t_same[sb] <= 0.0 {
                (0.0, r)
            } else {
                let fa = (t_apart[sb] / t_sb) as f32;
                (r * (1.0 - fa), r * fa)
            };
            let (wk_c, dr_c) = if t_same[sb] > 0.0 {
                let rs = r_s[sb] * (t_same[sb] / t_sb);
                let non_s = (t_same[sb] - rs).max(1e-12);
                let walk_s = (w_s[sb] - rs * w_s[sb] / t_same[sb] * lf).max(0.0);
                let share = (walk_s / non_s).min(1.0) as f32;
                let non = (tot_same - r_same).max(0.0);
                (non * share, non * (1.0 - share))
            } else {
                (0.0, 0.0)
            };
            let un_c = (tot_apart - r_apart).max(0.0);
            if tot > 0.0 || r > 0.0 {
                fc.push((c as u32, r, wk_c, dr_c, un_c));
            }
        }
        // The rail chain is exact in total but blurred per place, so a far cell can get more rail
        // than the gravity sends it commuters (its non-rail goes to 0, and the far end adds up to
        // more than the near end: 1.7% at a line's end on the test network). Scale walk, drive and
        // no-way to the near end's totals, so every total is exact.
        let (sw, sd, sn) = fc.iter().fold((0f64, 0f64, 0f64), |a, e| (a.0 + e.2 as f64, a.1 + e.3 as f64, a.2 + e.4 as f64));
        let (kw, kd, kn) = ((if sw > 0.0 { walk / sw } else { 0.0 }) as f32, (if sd > 0.0 { drive / sd } else { 0.0 }) as f32, (if sn > 0.0 { unr_near / sn } else { 0.0 }) as f32);
        for e in fc.iter_mut() {
            e.2 *= kw;
            e.3 *= kd;
            e.4 *= kn;
        }
        // before any cell is cut
        let inside = inside_legs(&chosen_cells(n, cells), fc.iter().map(|e| (e.0, [e.1, e.2, e.3, e.4])));
        // leave out the smallest far cells holding the last FLOW_CUT of the commuters: a
        // histogram on log2 of each cell's commuters, from the top down
        let mass: f64 = fc.iter().map(|e| (e.1 + e.2 + e.3 + e.4) as f64).sum();
        const BINS: usize = 512;
        let top = fc.iter().map(|e| e.1 + e.2 + e.3 + e.4).fold(0f32, f32::max).max(1e-30);
        let (hi, lo) = (top.log2() + 1e-3, top.log2() - 40.0);
        let bin = |x: f32| if x <= 0.0 { 0 } else { (((x.log2() - lo) / (hi - lo) * BINS as f32) as isize).clamp(0, BINS as isize - 1) as usize };
        let mut hist = vec![0f64; BINS];
        for e in &fc {
            let s = e.1 + e.2 + e.3 + e.4;
            hist[bin(s)] += s as f64;
        }
        let (mut cum, mut keep_from) = (0f64, 0usize);
        for b in (0..BINS).rev() {
            cum += hist[b];
            keep_from = b;
            if cum >= (1.0 - FLOW_CUT) * mass {
                break;
            }
        }
        let mut kept = vec![];
        for e in fc {
            if bin(e.1 + e.2 + e.3 + e.4) >= keep_from {
                kept.push(e);
            }
        }
        // the cut is what the kept cells leave of the totals (the same as adding up the cells left
        // out, but free of rounding)
        let far = |m: usize| kept.iter().map(|e| [e.1, e.2, e.3, e.4][m] as f64).sum::<f64>();
        let cut = [(rail - far(0)).max(0.0), (walk - far(1)).max(0.0), (drive - far(2)).max(0.0), (unr_near - far(3)).max(0.0)];
        let mut out = Vec::with_capacity(9 + 5 * kept.len());
        out.extend([rail as f32, walk as f32, drive as f32, cut[0] as f32, cut[1] as f32, cut[2] as f32, kept.len() as f32]);
        out.extend(kept.iter().map(|e| e.0 as f32));
        out.extend(kept.iter().map(|e| e.1));
        out.extend(kept.iter().map(|e| e.2));
        out.extend(kept.iter().map(|e| e.3));
        // T-2214, T-2256: no-way total, cut and per far cell
        out.push(unr_near as f32);
        out.push(cut[3] as f32);
        out.extend(kept.iter().map(|e| e.4));
        out.extend(inside);
        out
    }

    /// T-1920: which cells at the far end of a selection (`cells`; `home`: its homes) its own trips
    /// reach, as the trip explorer's cells have it: the far cell's cheapest walk (a home's ride
    /// where the two zones are far enough apart for one) and the selection's cheapest end
    /// together within `Params::pair_walk_max`. Then per subzone the far end's weight in reach.
    pub(super) fn far_reach(&self, sz: Option<&Subzones>, home: bool, cells: &[u32]) -> (Vec<bool>, Vec<f32>) {
        let Some(sz) = sz.filter(|s| s.walk_c.len() == self.city.len()) else { return (vec![], vec![]) };
        let p = &self.base;
        let (w, fw) = if home { (&self.city.pop, &self.city.jobs) } else { (&self.city.jobs, &self.city.pop) };
        // the selection's cheapest walk, and per zone its homes' cheapest ride
        let mut walk = f32::INFINITY;
        let mut zones: Vec<(usize, f32)> = vec![];
        for &c in cells {
            let c = c as usize;
            if c >= w.len() || w[c] <= 0.0 || sz.cell[c] == u32::MAX {
                continue;
            }
            let u = sz.cell[c] as usize;
            walk = walk.min(sz.walk_c[c]);
            let ride = if home { sz.ride_min(p, u) } else { f32::INFINITY };
            match zones.iter_mut().find(|e| e.0 == sz.zone[u] as usize) {
                Some(e) => e.1 = e.1.min(ride),
                None => zones.push((sz.zone[u] as usize, ride)),
            }
        }
        let mut reach = vec![false; fw.len()];
        let mut win = vec![0f32; sz.n];
        for c in 0..fw.len() {
            let v = sz.cell[c];
            if fw[c] <= 0.0 || v == u32::MAX {
                continue;
            }
            let (v, j) = (v as usize, sz.zone[v as usize] as usize);
            let (near, far) = if home {
                (zones.iter().filter(|e| ride_offered(&self.z, p, e.0, j)).fold(walk, |m, e| m.min(e.1)), sz.walk_c[c])
            } else {
                let ride = if zones.iter().any(|e| ride_offered(&self.z, p, j, e.0)) { sz.ride_min(p, v) } else { f32::INFINITY };
                (walk, sz.walk_c[c].min(ride))
            };
            if near + far <= p.pair_walk_max {
                reach[c] = true;
                win[v] += fw[c];
            }
        }
        (reach, win)
    }

    /// The city's cells: x, y per cell (metres east and north of the pack origin, pack order, then
    /// the attractions').
    pub fn cell_xy(&self) -> Vec<f32> {
        self.city.x.iter().zip(&self.city.y).flat_map(|(&x, &y)| [x, y]).collect()
    }
    /// How many of the cells are the pack's own; the rest are the attractions'.
    pub fn real_cells(&self) -> u32 {
        self.city.real_cells() as u32
    }
    /// For each cell after the pack's own, its attraction's index in the list the city was opened with.
    pub fn attractions(&self) -> Vec<u32> {
        self.city.attractions.iter().map(|a| a.i).collect()
    }
    /// H3 index of each cell (resolution 9; an attraction's is its nearest cell's).
    pub fn cell_h3(&self) -> Vec<u64> {
        self.city.h3.clone()
    }
    /// The weights of local commuting per cell: commuters living there, then commuters working
    /// there (T-118: a selection's share of a 600 m square of the longer-trip market).
    pub fn cell_commuters(&self) -> Vec<f32> {
        self.city.pop.iter().chain(self.city.jobs.iter()).copied().collect()
    }
    /// Gravity zone of each cell.
    pub fn cell_zone(&self) -> Vec<u32> {
        self.z.cell_zone.clone()
    }
    /// The zones: side in metres, then the centre x, y of each zone (metres from the pack origin).
    /// A square a region border cuts holds a zone per region (T-162): those are placed at the
    /// mean of their own cells instead, so they do not sit on top of each other.
    pub fn zone_xy(&self) -> Vec<f32> {
        let zm = self.z.zone_m;
        let (off, _) = self.z.by_square();
        let shared = |i: usize| {
            let s = (self.z.gx[i] * self.z.h + self.z.gy[i]) as usize;
            off[s + 1] - off[s] > 1
        };
        let (mut sx, mut sy, mut sn) = (vec![0f64; self.z.n], vec![0f64; self.z.n], vec![0u32; self.z.n]);
        for c in 0..self.city.real_cells() {
            let i = self.z.cell_zone[c] as usize;
            if shared(i) {
                sx[i] += self.city.x[c] as f64;
                sy[i] += self.city.y[c] as f64;
                sn[i] += 1;
            }
        }
        let mut out = vec![zm];
        for i in 0..self.z.n {
            if sn[i] > 0 {
                out.push((sx[i] / sn[i] as f64) as f32);
                out.push((sy[i] / sn[i] as f64) as f32);
            } else {
                out.push(self.z.x0 + self.z.hx(i) as f32 * 0.5 * zm);
                out.push(self.z.y0 + self.z.hy(i) as f32 * 0.5 * zm);
            }
        }
        out
    }
}
