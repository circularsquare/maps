//! Readers of a solved period, and the same city on other weights (`with_weights`).

use super::*;

/// Readers of a solved period for tests and the bins; not exported to the app.
impl DemandApi {
    pub(super) fn selection_view<'a>(&'a self, shown: Option<&'a Shown>) -> SelectionView<'a> {
        let (sz, od_st, od_at, stations) = match shown.and_then(|h| h.layout.as_deref()) {
            Some(l) => (l.sz.as_ref(), &l.od_st, &l.od_at, l.stations),
            None => (self.sz.as_ref(), &self.od_st, &self.od_at, self.svc.as_ref().map_or(0, |s| s.st_x.len())),
        };
        let sub = std::array::from_fn(|q| match shown {
            Some(h) => h.sub[q].as_deref(),
            None => self.period(q).map(|p| p.sub.as_ref()),
        });
        SelectionView { sz, od_st, od_at, stations, sub }
    }
    /// The network solved on; a period's result implies one.
    pub(crate) fn svc(&self) -> &Service {
        self.svc.as_ref().expect("a solved period has a network")
    }
    pub(crate) fn period(&self, q: usize) -> Option<&Period> {
        self.per.get(q).and_then(|p| p.as_ref())
    }

    /// T-2365: the day's commutes by length with no network, each block scaled to its total
    /// (`gr.total`, `walk_all`, `unr_all`): the zone pairs' sums differ from those by rounding only.
    pub(super) fn len_base(&self) -> &LenBase {
        self.len_base.get_or_init(|| {
            let mut b = self.len_base_raw();
            scale_to(&mut b.trips, self.gr.total);
            scale_to(&mut b.walk, self.walk_all);
            scale_to(&mut b.unr, self.unr_all);
            b
        })
    }

    /// `len_base` before scaling: every zone pair's trips (`Gravity::t`) spread by length, those
    /// walking with no rail as `Gravity::no_rail_by_slot` has them, and (T-2214) those between two
    /// land parts by the pair's slots.
    pub(super) fn len_base_raw(&self) -> LenBase {
        let (z, gr, p) = (&*self.z, &*self.gr, &self.base);
        let lk = len_kernel(z.zone_m);
        let (mut trips, mut walk, mut unr) = (len_zero(), len_zero(), len_zero());
        let pp = p.parts.as_deref();
        // the share of a pair's trips with both ends on one part
        let same = |i: usize, j: usize| -> f64 {
            let Some(pp) = pp else { return 1.0 };
            if z.pop[i] <= 0.0 || z.jobs[j] <= 0.0 {
                return 1.0;
            }
            let mut s = 0.0;
            for a in pp.slots(i) {
                for b in pp.slots(j) {
                    if pp.s_part[a] == pp.s_part[b] {
                        s += pp.s_pop[a] / z.pop[i] * pp.s_jobs[b] / z.jobs[j];
                    }
                }
            }
            s
        };
        // the trips by decay table index (one zone offset and pair of sides each), spread once
        // each after; the walking and the trips between parts pair by pair
        let mut by_k = vec![0f64; gr.ftab.len()];
        let cols: Vec<(u32, i32, i32, f64, u8)> = (0..z.n).filter(|&j| gr.col[j] > 0.0).map(|j| (j as u32, gr.key(z, j), z.gx[j], gr.col[j], z.region[j])).collect();
        let r = (WALK_REACH_KM * 1000.0 / z.zone_m).ceil() as i32 + 2;
        for i in 0..z.n {
            if gr.row[i] == 0.0 {
                continue;
            }
            let (base, ri, gxi) = (gr.base(z, i), z.region[i], z.gx[i]);
            let rb = gr.row[i] * gr.border as f64;
            for &(j, key, gxj, col, rj) in &cols {
                let k = (base + key) as usize;
                let t = (if rj == ri { gr.row[i] } else { rb }) * col * gr.ftab[k] as f64;
                by_k[k] += t;
                if (gxj - gxi).abs() > r || !(t > 0.0) {
                    continue;
                }
                let j = j as usize;
                let near = gr.walk_set && (z.gy[j] - z.gy[i]).abs() <= r && gr.walk_c(k) < NO_WALK;
                if !near && pp.is_none() {
                    continue;
                }
                let (hdx, hdy, si, sj) = (z.hx(j) - z.hx(i), z.hy(j) - z.hy(i), z.side(i), z.side(j));
                let one = same(i, j);
                if one < 1.0 {
                    lk.add(hdx, hdy, si, sj, t * (1.0 - one), &mut unr);
                }
                if near {
                    let w = self.nr.split(gr, p, i, j, k);
                    if w > 0.0 {
                        lk.add(hdx, hdy, si, sj, t * w as f64 * one, &mut walk);
                    }
                }
            }
        }
        for (k, &t) in by_k.iter().enumerate() {
            if t > 0.0 {
                let (hdx, hdy, si, sj) = gr.half_offset(k);
                lk.add(hdx, hdy, si, sj, t, &mut trips);
            }
        }
        LenBase { trips, walk, unr }
    }
    /// Rail trips starting at each station (first boarding) in period `q`.
    pub fn entries(&self, q: usize) -> Vec<f32> {
        self.period(q).map_or(vec![], |st| st.avg.entry.clone())
    }
    /// Rail trips ending at each station (last alighting) in period `q`.
    pub fn exits(&self, q: usize) -> Vec<f32> {
        self.period(q).map_or(vec![], |st| st.avg.exit.clone())
    }
    /// Rail trips in period `q` by home cell (each subzone's spread over its cells by commuters).
    pub fn rail_by_cell(&self, q: usize) -> Vec<f32> {
        let (Some(st), Some(sz)) = (self.period(q), self.sz.as_ref()) else { return vec![] };
        sz.cell
            .iter()
            .enumerate()
            .map(|(c, &u)| if u == u32::MAX || sz.pop[u as usize] <= 0.0 || st.sub.rail_home.is_empty() { 0.0 } else { st.sub.rail_home[u as usize] * self.city.pop[c] / sz.pop[u as usize] })
            .collect()
    }
    /// All trips (both directions) in period `q` by home cell.
    pub fn trips_by_cell(&self, q: usize) -> Vec<f32> {
        let share = self.params(q).period_share;
        self.city.pop.iter().zip(&self.z.cell_zone).map(|(&v, &z)| v * self.home_k[z as usize] * share).collect()
    }
    /// Trips walking the whole way in period `q` by home cell: the home zone's walking with no
    /// rail spread by people, less what rail takes from each subzone (T-621's calibration).
    pub fn walk_by_cell(&self, q: usize) -> Vec<f32> {
        let Some(st) = self.period(q) else { return vec![] };
        let share = self.params(q).period_share;
        (0..self.city.len())
            .map(|c| {
                let z = self.slot(c);
                let walk = (self.walk_home_zone[z] / self.slot_w(z, true).max(1e-9)) as f32 * self.city.pop[c] * share;
                let lost = match self.sz.as_ref().map(|sz| (sz, sz.cell[c])) {
                    Some((sz, u)) if u != u32::MAX && sz.pop[u as usize] > 0.0 && !st.sub.walk_lost_home.is_empty() => st.sub.walk_lost_home[u as usize] * self.city.pop[c] / sz.pop[u as usize],
                    _ => 0.0,
                };
                (walk - lost).max(0.0)
            })
            .collect()
    }
    /// T-2214: cell c's slot (`kernel::Parts`: its zone's cells on its land part), its zone with
    /// no parts: what `walk_home_zone` and the like are indexed by.
    #[inline]
    pub(crate) fn slot(&self, c: usize) -> usize {
        self.base.parts.as_ref().map_or(self.z.cell_zone[c] as usize, |pp| pp.cell_slot[c] as usize)
    }
    /// Slot s's home (or work) weight.
    #[inline]
    pub(crate) fn slot_w(&self, s: usize, home: bool) -> f64 {
        match self.base.parts.as_deref() {
            Some(pp) => if home { pp.s_pop[s] } else { pp.s_jobs[s] },
            None => if home { self.z.pop[s] } else { self.z.jobs[s] },
        }
    }
    /// T-2214: the day's trips between two land parts at cell c's end (home or work) per unit of
    /// its weight; 0 with no parts.
    #[inline]
    pub(super) fn unr_per(&self, c: usize, home: bool) -> f32 {
        let v = if home { &self.unr_home } else { &self.unr_work };
        if v.is_empty() {
            return 0.0;
        }
        let s = self.slot(c);
        let w = self.slot_w(s, home);
        if w > 0.0 { (v[s] / w) as f32 } else { 0.0 }
    }
    /// The route-node layout: per route node, its station and line (kernel order).
    pub fn route_nodes(&self, q: usize) -> (Vec<u32>, Vec<u32>) {
        self.period(q).map_or((vec![], vec![]), |st| (self.svc().out_copy(st.g.rn_station.to_vec()), self.svc().out_copy(st.g.rn_line.to_vec())))
    }
    /// Snapshot station -> demand station (stations within `station_merge_m` are one).
    pub fn station_map(&self) -> Vec<u32> {
        self.svc.as_ref().map_or(vec![], |s| s.st_map.clone())
    }
    /// The parameters every period starts from (to change before `set_network`, which then
    /// keeps nothing).
    pub fn params_mut(&mut self) -> &mut Params {
        self.reusable = false;
        &mut self.base
    }
    /// Rebuild the walk's costs and the trips walking with no rail after changing
    /// their parameters through `params_mut` (the gravity holds them from `new`); before
    /// `EverydayApi::beside`.
    pub fn refresh_walk(&mut self) {
        let mut gr = (*self.gr).clone();
        gr.set_walk(&self.z, &self.base);
        self.nr = Arc::new(NoRail::new(&self.z, &self.base));
        gr.set_walk_fine(&self.city, &self.z, &self.base, &self.nr);
        let ns = no_rail_trips(&self.z, &gr, &self.base, &self.nr);
        self.walk_all = ns.walk_home.iter().sum();
        self.walk_home_zone = ns.walk_home;
        self.walk_work_zone = ns.walk_work;
        self.unr_all = ns.unr_home.iter().sum();
        self.unr_home = ns.unr_home;
        self.unr_work = ns.unr_work;
        self.gr = Arc::new(gr);
        self.reusable = false;
        self.len_base = std::cell::OnceCell::new();
    }
    /// Commutes with no rail between zones within `WALK_FINE_R` squares, by the straight-line
    /// distance of six cell pairs a zone pair (`walk_points`; bands `WALK_BANDS_KM`, then beyond):
    /// trips, then those walking: each cell pair's own share when the pair walks between cells
    /// (`Params::walk_samples`), the pair's when between centres (T-587's check).
    pub fn commute_walk_bands(&self) -> Vec<f64> {
        let (z, gr, p) = (&*self.z, &*self.gr, &self.base);
        let nb = WALK_BANDS_KM.len() + 1;
        let mut out = vec![0f64; 2 * nb];
        let ns = 6;
        let (home, work) = walk_points(&self.city, z, ns);
        let fine = !gr.wf_off.is_empty();
        let sq = z.by_square();
        let (mut d, mut e) = (vec![0f32; ns * ns], vec![0f32; ns * ns]);
        for i in 0..z.n {
            if gr.row[i] == 0.0 || home[i * ns] == u32::MAX {
                continue;
            }
            z.near(&sq, i, WALK_FINE_R, |j| {
                if work[j * ns] == u32::MAX {
                    return;
                }
                let k = (gr.base(z, i) + gr.key(z, j)) as usize;
                let w = self.nr.split(gr, p, i, j, k);
                let (road, paid, free) = self.nr.road(gr, p, i, j, k);
                for (n, (&a, &b)) in home[i * ns..(i + 1) * ns].iter().flat_map(|a| work[j * ns..(j + 1) * ns].iter().map(move |b| (a, b))).enumerate() {
                    d[n] = cell_walk_m(&self.city, a, b) / 1000.0;
                    let f = gr.walk_factor_cells(z, a as usize, b as usize);
                    e[n] = if fine { p.walk_no_rail(road, paid, free, gr.wcost.at(d[n] * f)) } else { w };
                }
                // T-5980: the pair's trips are those at the cut or more, carried by such cell
                // pairs; with none, by the zone centres, as `Gravity::set_walk_fine` falls back
                let long = d.iter().filter(|&&km| km >= MIN_TRIP_KM).count();
                if long == 0 {
                    let (t, band) = (gr.t(z, i, j), WALK_BANDS_KM.partition_point(|&b| b <= gr.dist_km(k)));
                    out[band] += t;
                    out[nb + band] += t * w as f64;
                    return;
                }
                let t = gr.t(z, i, j) / long as f64;
                for n in 0..ns * ns {
                    if d[n] < MIN_TRIP_KM {
                        continue;
                    }
                    let band = WALK_BANDS_KM.partition_point(|&b| b <= d[n]);
                    out[band] += t;
                    out[nb + band] += t * e[n] as f64;
                }
            });
        }
        out
    }
    /// The same city on other home and work weights (the everyday layer's residents and jobs,
    /// T-399): the cells, zone grid, gravity and routes are shared, the zones' sums are its own,
    /// and station access and subzones are built on these weights. Its network starts unset.
    pub(crate) fn with_weights(&self, pop: Vec<f32>, jobs: Vec<f32>) -> DemandApi {
        let mut z = (*self.z).clone();
        z.pop.fill(0.0);
        z.jobs.fill(0.0);
        for c in 0..self.city.len() {
            let zi = z.cell_zone[c] as usize;
            z.pop[zi] += pop[c] as f64;
            z.jobs[zi] += jobs[c] as f64;
        }
        DemandApi {
            shown: None,
            city: self.city.clone(),
            residents: self.residents,
            z: Arc::new(z),
            gr: self.gr.clone(),
            weights: Some((pop, jobs)),
            base: self.base.clone(),
            nr: self.nr.clone(),
            walk_all: self.walk_all,
            walk_home_zone: self.walk_home_zone.clone(),
            walk_work_zone: self.walk_work_zone.clone(),
            unr_all: self.unr_all,
            unr_home: self.unr_home.clone(),
            unr_work: self.unr_work.clone(),
            home_k: self.home_k.clone(),
            work_k: self.work_k.clone(),
            svc: None,
            sz: None,
            want: vec![],
            od_st: vec![],
            od_at: vec![],
            per: (0..PERIODS).map(|_| None).collect(),
            fare_per_km: 0.0,
            fare_km: vec![],
            fare_mul: vec![],
            base_mul: vec![],
            base_at: vec![],
            fare_zones: FareZones::default(),
            fare_curve: vec![],
            fare_limit: None,
            open_ms: 0.0,
            complex_in: vec![],
            ups_in: vec![],
            passages_in: vec![],
            apart_in: vec![],
            span_in: vec![],
            gaps_in: vec![],
            islands_in: vec![],
            bus_in: (vec![], vec![]),
            tram_in: vec![],
            back_in: vec![],
            on_in: vec![],
            pier_in: (vec![], vec![]),
            ferry: vec![],
            same: 0,
            layout_same: false,
            reusable: false,
            lod: self.lod,
            part: (0, 1),
            len_base: std::cell::OnceCell::new(),
        }
    }
    /// The home weights access and subzones are built on (`with_weights`).
    pub(crate) fn pop(&self) -> &[f32] {
        self.weights.as_ref().map_or(&self.city.pop, |w| &w.0)
    }
    pub(crate) fn jobs(&self) -> &[f32] {
        self.weights.as_ref().map_or(&self.city.jobs, |w| &w.1)
    }
    /// Subzones of the current network (0 with none).
    pub fn n_subzones(&self) -> u32 {
        self.sz.as_ref().map_or(0, |sz| sz.n as u32)
    }
    /// Transfers over this worker's periods (T-176) with either end at a route node marked in
    /// `sel` (one byte per route node): triples (route node in, route node out, riders), each
    /// period's in turn, not added up (the caller sums them by pair). Riders arriving at the
    /// first and boarding the second, walking between stations included; averaged over the
    /// crowding rounds like the loads.
    pub fn transfers(&self, sel: &[u8]) -> Vec<f32> {
        let Some(svc) = self.svc.as_ref() else { return vec![] };
        let dsel = svc.in_any(sel);
        let mut out = vec![];
        for st in self.per.iter().flatten() {
            transfer_pairs(&st.g, &st.xi, &st.xfer, &dsel, &mut out);
        }
        svc.out_pairs(out, sel)
    }
    /// Step 1, every worker: the selected cells' rail trips over this worker's solved periods,
    /// three blocks of `n_subzones`: by subzone at the far end; and for the selected subzones at
    /// their own end, rail trips and the walkers rail takes (whole subzones, not
    /// scaled to the selection; `flows` does that per cell, as `cell_modes` does). Trips, both
    /// directions: add every worker's blocks and pass the sum to `flows`. Riders boarding at a
    /// station are assumed to spread over the stations they ride to like all its riders, and
    /// riders leaving at a station over the places they walk to like all of them (as
    /// `station_riders`): exact at the near end, a little blurred at the far end. Empty with no
    /// network.
    pub fn flow_rail(&self, end: u32, cells: &[u32]) -> Vec<f32> {
        self.flow_rail_day(end, cells, WEEKDAY as u32)
    }
    /// One station's riders over this worker's solved periods, commuters a day, packed (`station`
    /// is an index into `set_network`'s station list; stations merged for demand answer as one):
    /// `[n_home, n_work, walked, rode, home cells.., their riders.., work cells.., their riders..,
    /// work zones of the home riders (one per zone).., home zones of the work riders (one per
    /// zone)..]`. Home riders live in those cells and use this station at the home end of their
    /// commute, `walked` of them on foot and `rode` by a ride (T-371, T-374; commutes only, the
    /// same unit as the riders); work riders work there and use it at the work end. Cell and zone indices are exact in f32
    /// (under 2^24). Empty if there is no network or no such station.
    pub fn station_riders(&self, station: u32) -> Vec<f32> {
        self.station_riders_day(station, WEEKDAY as u32)
    }
    /// Total residents of the pack (the pack's `pop` array, not `city.pop` which holds
    /// `commute_home` when present).
    pub fn total_pop(&self) -> f64 {
        self.residents
    }
    /// T-5849: commute legs a day kept in the pack, folded into `lengths::SURVEY_BAND_EDGES_KM`
    /// (`2.0 * day_rate(day, WORK)` times `len_base().trips`).
    pub fn commute_lengths(&self, day: usize) -> [f64; super::super::lengths::N_SURVEY_BANDS] {
        let mut out = [0.0; super::super::lengths::N_SURVEY_BANDS];
        super::super::lengths::fold_to_survey_bands(&self.len_base().trips, 2.0 * day_rate(day, WORK) as f64, &mut out);
        out
    }
}
