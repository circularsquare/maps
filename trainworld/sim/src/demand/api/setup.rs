//! Opening a city, and the network and fare inputs a worker is given before it solves.

use super::*;

impl Service {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_snapshot(p: &Params, st_xy: &[f32], line_n: &[u32], stops: &[u32], times: &[f32], tph: &[f32], cars: &[f32], net_in: &NetIn) -> Result<Self, String> {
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
        Service::build(Default::default(), st_xy, line_off, stops, times, tph, cars, net_in, &bus_pts, (p.station_merge_m, p.bus_merge_m))
    }
}

impl FareInputs {
    pub(crate) fn set_transfer(p: &mut Params, usd: f32) -> Result<bool, String> {
        if !(usd.is_finite() && usd >= 0.0) {
            return Err("invalid transfer fare".into());
        }
        let v = usd * p.fare_w;
        let changed = v.to_bits() != p.xfer_fare.to_bits();
        p.xfer_fare = v;
        Ok(changed)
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

    /// Parse a city pack (header text and .bin bytes) and rebuild its zone gravity.
    #[wasm_bindgen(constructor)]
    pub fn new(header: &str, bin: &[u8]) -> Result<DemandApi, String> {
        let t0 = now_ms();
        let mut city = pack::parse(header, bin)?;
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
        if let Some(r) = crate::demand::routes::Routes::from_pack(header, bin, &z)? {
            base.routes = Some(Arc::new(r));
            gr.set_walk(&z, &base);
        }
        // T-854: residents per km² by zone, for parking at the home end (the pack's `nocar` is
        // not read)
        let residents = if let Some(pop) = pack::cell_weights(header, bin, "pop", city.len())? {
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
        // T-2214: the pack's land parts (T-2213), if it has two or more
        if let Some(part) = pack::cell_weights(header, bin, "part", city.len())? {
            base.parts = Parts::of(part.iter().map(|&v| v as u16).collect(), &city, &z).map(Arc::new);
        }
        let nr = Arc::new(NoRail::new(&z, &base));
        gr.set_walk_fine(&city, &z, &base, &nr);
        let ns = no_rail_trips(&z, &gr, &base, &nr);
        let walk_all = ns.walk_home.iter().sum();
        let unr_all = ns.unr_home.iter().sum();
        // read only above; z and gr hold what the solves need of it (T-1611)
        city.gravity = None;
        Ok(DemandApi { city: Arc::new(city), residents, z: Arc::new(z), gr: Arc::new(gr), weights: None, base, nr, walk_all, walk_home_zone: ns.walk_home, walk_work_zone: ns.walk_work, unr_all, unr_home: ns.unr_home, unr_work: ns.unr_work, home_k, work_k, shown: None, svc: None, sz: None, want: vec![], od_st: vec![], od_at: vec![], per: (0..PERIODS).map(|_| None).collect(), fares: FareInputs::default(), open_ms: now_ms() - t0, ferry: vec![], same: 0, layout_same: false, reusable: false, lod: Lod::of(lod::FINE)?, part: (0, 1), len_base: std::cell::OnceCell::new() })
    }

    /// `new` at a level of detail (T-1222, `lod::FINE` or `lod::COARSE`): the commute chunks
    /// here, the everyday samples of the layer opened beside it (`EverydayApi::beside_with`).
    /// A level is kept for good; another level is a new opening.
    pub fn at_level(header: &str, bin: &[u8], level: u32) -> Result<DemandApi, String> {
        let mut a = DemandApi::new(header, bin)?;
        a.lod = Lod::of(level)?;
        a.base.commute_chunk = a.lod.chunk;
        Ok(a)
    }

    pub fn level(&self) -> u32 {
        self.lod.level
    }

    /// T-3892: which lines are ferries, a byte a line in `set_network`'s order (1 a ferry), after
    /// it; empty with none. Their fans ride them (`purpose::WORK_ROW`'s `fan_share`), as the outings' do
    /// (`EverydayApi::set_ferry`).
    pub fn set_ferry(&mut self, lines: &[u8]) -> Result<(), String> {
        let nl = self.svc.as_ref().map_or(0, |s| s.line_off.len() - 1);
        if !lines.is_empty() && lines.len() != nl {
            return Err(format!("{} ferry flags for {nl} lines", lines.len()));
        }
        let ferry: Vec<bool> = if lines.iter().any(|&v| v != 0) { lines.iter().map(|&v| v != 0).collect() } else { vec![] };
        if ferry != self.ferry {
            self.ferry = ferry;
            self.per.iter_mut().for_each(|v| *v = None);
        }
        Ok(())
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

    /// Set the player's price. Base is paid once per trip, including transfers; distance is
    /// charged on ride edges, so route choice and mode choice both see the actual route's fare.
    /// `hop_km` follows route nodes: each line's forward stops then reverse stops, 0 at ends.
    pub fn set_fares(&mut self, base_usd: f32, per_km_usd: f32, hop_km: &[f32]) -> Result<(), String> {
        self.fares.set_fares(&mut self.base, self.svc.as_ref(), base_usd, per_km_usd, hop_km).map(|c| self.refare(c))
    }

    /// T-1626: each route node's fare multiplier, in `set_fares`' layout (a high-speed line's
    /// nodes its multiplier, the rest 1); empty when every one is 1.
    pub fn set_fare_mul(&mut self, mul: &[f32]) -> Result<(), String> {
        self.fares.set_mul(self.svc.as_ref(), mul).map(|c| self.refare(c))
    }

    /// T-3578: each route node's base multiplier, in `set_fares`' layout (its line's own fare
    /// multiplier, the high-speed, bus and ferry ones left out); empty when every one is 1. A trip
    /// pays the base times the largest of the lines it rides.
    pub fn set_base_mul(&mut self, mul: &[f32]) -> Result<(), String> {
        self.fares.set_base_mul(self.svc.as_ref(), mul).map(|c| self.refare(c))
    }

    /// Per-station base fare multiplier (in `set_network`'s station order), relative to this
    /// population's own base; empty when every station's is 1.
    pub fn set_base_at(&mut self, mul: &[f32]) -> Result<(), String> {
        self.fares.set_base_at(self.svc.as_ref(), mul).map(|c| self.refare(c))
    }

    /// T-3740: the player's fare zones, after `set_network`: per station it was given 0 for none,
    /// else (area index + 1) << 8 | zone number (1-255); per area its prices for 1, 2, ... zones,
    /// US$ as this population pays them, `usd[off[a]..off[a + 1]]`. All empty: none. T-3758: per
    /// route node in `set_fares`' layout 1 where its line pays the distance fare (`dist`, empty for
    /// none), and the codes of the stations its trains pass to the next stop without stopping
    /// (`pass[pass_off[r]..pass_off[r + 1]]`, both empty for none). Zone rides in one area pay one
    /// price, for the zones from the lowest to the highest they touch (`kernel::ZoneWork`).
    #[allow(clippy::too_many_arguments)]
    pub fn set_fare_zones(&mut self, st: &[u32], off: &[u32], usd: &[f32], dist: &[u8], pass_off: &[u32], pass: &[u32]) -> Result<(), String> {
        self.fares.set_zones(self.svc.as_ref(), st, off, usd, dist, pass_off, pass).map(|c| self.refare(c))
    }

    /// T-1277: perceived minutes a fare dollar costs this population's riders (their country's,
    /// `Params::fare_w`); before `set_fares`, which reads it.
    pub fn set_fare_weight(&mut self, w: f32) -> Result<(), String> {
        FareInputs::set_weight(&mut self.base, w).map(|c| self.refare(c))
    }

    /// The player's fare curve (T-883, T-1143) over `set_fares`' straight line: trip km and US$ in
    /// pairs, km rising and fares never falling; empty when the curve is that line.
    pub fn set_fare_curve(&mut self, knots: &[f32]) -> Result<(), String> {
        self.fares.set_curve(knots).map(|c| self.refare(c))
    }

    pub fn set_per_stop(&mut self, usd: f32, at: &[f32]) -> Result<(), String> {
        self.fares.set_per_stop(self.svc.as_ref(), usd, at).map(|c| self.refare(c))
    }
    pub fn set_fare_limit(&mut self, usd: f32, usd_per_km: f32) {
        let changed = self.fares.set_limit(usd, usd_per_km);
        self.refare(changed);
    }
    /// T-1801: the transfer fare, US$, paid on each boarding after a trip's first; after
    /// `set_fare_weight`, which it is weighed at.
    pub fn set_transfer_fare(&mut self, usd: f32) -> Result<(), String> {
        let changed = FareInputs::set_transfer(&mut self.base, usd)?;
        self.refare(changed);
        Ok(())
    }
}
