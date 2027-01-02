//! Opening a city, and the network and fare inputs a worker is given before it solves.

use super::*;
use crate::demand::routes::{Routes, WalkGrid};

impl Service {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_snapshot(p: &Params, st_xy: &[f32], line_n: &[u32], stops: &[u32], times: &[f32], tph: &[f32], cars: &[f32], net_in: &NetIn) -> Result<Self, String> {
        Self::on_plane(Default::default(), p, st_xy, line_n, stops, times, tph, cars, net_in)
    }

    /// `from_snapshot` with the stations in `plane`'s metres.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn on_plane(plane: crate::demand::network::Plane, p: &Params, st_xy: &[f32], line_n: &[u32], stops: &[u32], times: &[f32], tph: &[f32], cars: &[f32], net_in: &NetIn) -> Result<Self, String> {
        let ns = st_xy.len() / 2;
        let nl = line_n.len();
        let mut line_off = vec![0u32];
        for &n in line_n {
            line_off.push(line_off.last().unwrap().checked_add(n).ok_or("too many stops")?);
        }
        let nstops = *line_off.last().unwrap() as usize;
        let per = per_period(&line_off, times, tph);
        let Some((times, tph)) = per.filter(|_| stops.len() == nstops && cars.len() == nl) else {
            return Err(format!("network arrays disagree: {nl} lines, {nstops} stops, {} stop entries, {} times, {} tph, {} cars", stops.len(), times.len(), tph.len(), cars.len()));
        };
        if stops.iter().any(|&s| s as usize >= ns) {
            return Err("a stop names a station that is not in the list".into());
        }
        let bus_pts: Vec<f32> = net_in.bus_pts.iter().map(|&v| v as f32).collect();
        Service::build(plane, st_xy, line_off, stops, times, tph, cars, net_in, &bus_pts, (p.station_merge_m, p.bus_merge_m))
    }
}

#[wasm_bindgen]
impl DemandApi {
    pub fn keep_shown(&mut self, sig: String) {
        self.shown = Some(Shown {
            sig, mask: self.solved_mask(), layout: None,
            sub: std::array::from_fn(|q| self.period(q).map(|p| p.sub.clone())),
        });
    }

    pub fn drop_shown(&mut self) {
        self.shown = None;
    }

    pub fn shown_sig(&self) -> String {
        self.shown.as_ref().map_or_else(String::new, |h| h.sig.clone())
    }

    pub fn shown_mask(&self) -> u32 {
        self.shown.as_ref().map_or(0, |h| h.mask)
    }

    pub(super) fn clear_layout(&mut self) {
        if let Some(h) = self.shown.as_mut().filter(|h| h.layout.is_none()) {
            h.layout = Some(Box::new(ShownLayout {
                sz: self.sz.take(),
                od_st: std::mem::take(&mut self.od_st),
                od_at: std::mem::take(&mut self.od_at),
                stations: self.svc.as_ref().map_or(0, |s| s.st_x.len()),
            }));
        }
        self.sz = None;
        self.want.clear();
        self.od_st.clear();
        self.od_at.clear();
    }

    /// Parse a city pack (header text and .bin bytes), give each attraction near it a cell of its own
    /// (`City::add_attractions`) and rebuild its zone gravity. `level`: its level of detail (T-1222,
    /// `lod::FINE` or `lod::COARSE`): the commute chunks here, the everyday samples of the layer opened
    /// beside it (`EverydayApi::beside`). A level is kept for good; another level is a new opening.
    pub fn at_level(header: &str, bin: &[u8], level: u32, attractions: &[f32]) -> Result<DemandApi, String> {
        let t0 = now_ms();
        let lod = Lod::of(level)?;
        let mut city = pack::parse(header, bin)?;
        city.add_attractions(attractions);
        // T-2214: the pack's land parts (T-2213): one where it has none
        let mut part: Vec<u16> = pack::cell_weights(header, bin, "part", city.real_cells())?.map_or(vec![0; city.real_cells()], |v| v.iter().map(|&v| v as u16).collect());
        city.near_too(&mut part);
        let mut walk = WalkGrid::from_pack(header, bin)?;
        let islands = walk.as_mut().map_or(vec![], |w| crate::demand::islands::parts(&mut city, w, &mut part));
        let mut base = Params { asc_rail: ASC_RAIL, ..Params::default() };
        // the pack ships its own distance curve; the default serves only a city with no gravity
        // block, so take the pack's rather than re-solve with that
        if let Some(pg) = &city.gravity {
            if (pg.zone_m - base.zone_m).abs() < 0.5 {
                base.decay_km = pg.decay_km;
                base.decay_pow = pg.decay_pow;
                base.decay_flat_km = pg.flat_km;
            }
        }
        let (z, mut gr, gravity_from_pack) = city_gravity(&city, &base);
        // T-5980: the factors read the uncut total; each zone then loses its trips under the cut
        let (mut home_k, mut work_k) = zone_trip_factors(&city, &z, &gr, gravity_from_pack);
        let [lost_home, lost_work] = gr.drop_short(&z);
        for (k, lost, w) in [(&mut home_k, &lost_home, &z.pop), (&mut work_k, &lost_work, &z.jobs)] {
            for i in 0..z.n {
                if w[i] > 0.0 {
                    k[i] = (k[i] - (lost[i] / w[i]) as f32).max(0.0);
                }
            }
        }
        let h: serde_json::Value = serde_json::from_str(header).map_err(|e| e.to_string())?;
        if let (Some(lon), Some(lat)) = (h["origin"]["lon"].as_f64(), h["origin"]["lat"].as_f64()) {
            base.cordon = cordon_by_zone(&city, &z, (lon, lat)).map(Arc::new);
        }
        // T-275: the pack's routed walks and drives, if it has them for these zones
        if let Some(r) = Routes::from_pack(header, bin, &city, &z, walk)? {
            base.routes = Some(Arc::new(r));
            gr.set_walk(&z, &base);
        }
        // T-854: residents per km² by zone, for parking at the home end (the pack's `nocar` is
        // not read)
        let residents = if let Some(pop) = city.weights(header, bin, "pop")? {
            base.home_dens = Some(Arc::new(z.home_density(&pop)));
            pop.iter().map(|&p| p as f64).sum()
        } else {
            city.pop.iter().map(|&p| p as f64).sum()
        };
        // T-509 stage 4: the everyday rates of the pack's country; an older block's `decay_m` is
        // ignored, the decay lengths being one worldwide set (T-637)
        for (kind, v) in h["everyday"]["rate"].as_object().into_iter().flatten() {
            if let Some(x) = v.as_f64() {
                base.set_extra(&format!("rate_{kind}"), x as f32)?;
            }
        }
        // the pack's country: the header's own, else the one its everyday block was written for
        let country = h["country"].as_str().or_else(|| h["everyday"]["country"].as_str()).unwrap_or("");
        base.set_extra("country_asc_rail", country_asc_rail(country))?;
        base.park_income = crate::demand::kernel::park_income_of(country_gdp_usd(country));
        base.parts = Parts::of(part, &city, &z).map(|pp| Arc::new(Parts { islands, ..pp }));
        let nr = Arc::new(NoRail::new(&z, &base));
        gr.set_walk_fine(&city, &z, &base, &nr);
        let ns = no_rail_trips(&z, &gr, &base, &nr);
        let walk_all = ns.walk_home.iter().sum();
        let unr_all = ns.unr_home.iter().sum();
        // read only above; z and gr hold what the solves need of it (T-1611)
        city.gravity = None;
        base.commute_chunk = lod.chunk;
        Ok(DemandApi { city: Arc::new(city), residents, z: Arc::new(z), gr: Arc::new(gr), weights: None, base, nr, walk_all, walk_home_zone: ns.walk_home, walk_work_zone: ns.walk_work, unr_all, unr_home: ns.unr_home, unr_work: ns.unr_work, home_k, work_k, shown: None, svc: None, sz: None, want: vec![], od_st: vec![], od_at: vec![], per: (0..PERIODS).map(|_| None).collect(), fares: FareInputs::default(), open_ms: now_ms() - t0, same: 0, layout_same: false, reusable: false, lod, len_base: std::cell::OnceCell::new() })
    }

    /// A second set of the same people with no network yet, for one of its own, on the parameters as they stand:
    /// what opening worked out from the pack is shared, but for the small sums by zone.
    pub fn twin(&self) -> DemandApi {
        DemandApi {
            shown: None,
            city: self.city.clone(),
            residents: self.residents,
            z: self.z.clone(),
            gr: self.gr.clone(),
            weights: self.weights.clone(),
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
            fares: FareInputs::default(),
            open_ms: 0.0,
            same: 0,
            layout_same: false,
            reusable: false,
            lod: self.lod,
            len_base: self.len_base.clone(),
        }
    }

    pub fn level(&self) -> u32 {
        self.lod.level
    }

    /// Cells, zones, home -> work trips a day, the walk share of all trips with no rail at all,
    /// the ms the constructor took, and (T-2214) the home -> work trips a day between two land
    /// parts, which no way but rail serves.
    pub fn info(&self) -> Vec<f64> {
        vec![self.city.len() as f64, self.z.n as f64, self.gr.total, self.walk_all / self.gr.total, self.open_ms, self.unr_all]
    }

    /// The network to solve on, packed: station x, y pairs (metres in the pack's frame); stops
    /// per line; the stops (station indices) line after line; 10 times per stop (seconds, see
    /// `Service::times`); trains an hour, 5 per line (a period each); cars per line. Times and
    /// trains an hour per row (6 and 3) are taken too (`per_period`).
    /// Rebuilds station access and subzones (shared by every period) unless stations, lines,
    /// stops, cars and complexes are unchanged, and forgets the results of every period whose
    /// level's run times or trains an hour changed (T-124; all of them with a new layout).
    /// Returns the ms it took.
    #[allow(clippy::too_many_arguments)]
    pub fn set_network(&mut self, st_xy: &[f32], line_n: &[u32], stops: &[u32], times: &[f32], tph: &[f32], cars: &[f32], net_in: NetIn) -> Result<f64, String> {
        let t0 = now_ms();
        let mut svc = Service::from_snapshot(&self.base, st_xy, line_n, stops, times, tph, cars, &net_in)?;
        if let Some(f) = svc.fold.as_mut() {
            let mass: Vec<f32> = self.city.pop.iter().zip(&self.city.jobs).map(|(a, b)| a + b).collect();
            f.weigh(&self.city.x, &self.city.y, &mass);
        }
        let old = self.svc.as_ref().filter(|_| self.reusable);
        self.reusable = true;
        self.layout_same = old.is_some_and(|o| svc.same_layout(o));
        self.same = old.map_or(0, |o| svc.same_periods(o));
        for (q, p) in self.per.iter_mut().enumerate() {
            match p {
                Some(st) if self.same >> q & 1 == 1 => st.net = Self::period_net(&svc, q),
                _ => *p = None,
            }
        }
        if !self.layout_same {
            self.fares.clear_layout();
            self.clear_layout();
            if !svc.st_map.is_empty() && !line_n.is_empty() {
                let net = Self::period_net(&svc, 0);
                let acc = build_access(&self.city, &net, &self.base);
                let sz = build_subzones_on(&self.city, self.pop(), self.jobs(), &self.z, &acc, &net, &self.base);
                self.want = egress_stations(&sz, svc.st_x.len());
                let mut reached = vec![false; svc.st_x.len()];
                for &a in &sz.acc_st {
                    reached[a as usize] = true;
                }
                let pl = Places::of(&reached);
                (self.od_st, self.od_at) = (pl.st.into_owned(), pl.at.into_owned());
                self.sz = Some(sz);
            }
        }
        self.svc = Some(svc);
        Ok(now_ms() - t0)
    }

    /// T-4265: the last `set_network` kept the layout (`Service::same_layout`), so station access and the subzones
    /// are the network's before it: bubble sums worked out on that one map onto this one's cells as they did there.
    pub fn layout_kept(&self) -> bool {
        self.layout_same
    }

    /// Drops the periods, solved at other fares, when `changed` (`FareInputs`' setters).
    fn refare(&mut self, changed: bool) {
        if changed {
            self.per.iter_mut().for_each(|p| *p = None);
            self.same = 0;
        }
    }

    pub fn set_fare_inputs(&mut self, input: FareIn) -> Result<(), String> {
        let mut changed = false;
        let result = self.fares.apply(&mut self.base, self.svc.as_ref(), input, &mut changed);
        self.refare(changed);
        result
    }
}

impl DemandApi {
    /// At the fine level, with no attractions (tests and tools).
    pub fn new(header: &str, bin: &[u8]) -> Result<DemandApi, String> {
        DemandApi::at_level(header, bin, lod::FINE, &[])
    }
}

#[cfg(test)]
impl DemandApi {
    pub(super) fn set_fare_mul(&mut self, mul: &[f32]) -> Result<(), String> {
        self.fares.set_mul(self.svc.as_ref(), mul).map(|c| self.refare(c))
    }
    pub(super) fn set_base_mul(&mut self, mul: &[f32]) -> Result<(), String> {
        self.fares.set_base_mul(self.svc.as_ref(), mul).map(|c| self.refare(c))
    }
    pub(super) fn set_transfer_fare(&mut self, usd: f32) -> Result<(), String> {
        FareInputs::set_transfer(&mut self.base, usd).map(|c| self.refare(c))
    }
}

#[cfg(test)]
crate::demand::api::test_fares!(DemandApi);
