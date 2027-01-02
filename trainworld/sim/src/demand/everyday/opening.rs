//! What opening a zone's outings works out from its pack, and a second set on it.

use super::*;

/// What opening a zone's outings works out from its pack, never changed after: every set of them on a
/// network of its own reads this one (`EverydayApi::twin`).
pub(crate) struct EverydayPack {
    pub(super) destinations: Vec<u32>,
    pub(crate) sums: Sums,
    /// The everyday layer's parameters as at opening (`Params::everyday`), and per zone its
    /// streets' and main roads' minutes a km and its parking: the samples' choice with no rail.
    pub(super) ep: Params,
    pub(super) wplace: Vec<(f32, f32)>,
    pub(super) wpark: Vec<(f32, f32, f32)>,
    /// Optional enrollment budgets: school generation samples homes FROM each activity site.
    pub(super) school_enrollment: Vec<f32>,
    pub(super) university_enrollment: Vec<f32>,
    /// T-142, airports: each cell's share of the ground trips' home and visitor ends (sums to
    /// 1), and per origin zone the airports' normalised draw from there (`airport_draw`), so a
    /// cell's airport trips are `airport_origin[c] x airport_scale[zone]`. Empty without airports.
    pub(super) airport_origin: Vec<f32>,
    /// T-4658: the share of each origin cell's airport trips whose home end is a visitor's (jobs and leisure
    /// jobs of the mix, not residents): shown with the terminal as home and the cell as destination
    /// (`modes_flow`, `selection_parts`); 0 where `airport_origin` is. Empty without airports.
    pub(super) airport_visitor: Vec<f32>,
    pub(super) airport_scale: Vec<f64>,
    /// T-3502: per zone, an airport's reach there (`fade_to`); empty while every airport's is
    /// `AIR_REACH_M` (`local_share`)
    pub(super) airport_reach: Vec<f32>,
    /// T-263, attractions, as the airports': visitors' home and lodging ends, and the draw.
    pub(super) attraction_origin: Vec<f32>,
    pub(super) attraction_scale: Vec<f64>,
    /// Where each purpose's samples start in `destinations` (one more entry than purposes),
    /// purpose by purpose.
    pub(super) start: Vec<usize>,
    /// Per purpose, the cells with a budget for it (ascending), the only ones holding samples
    /// (T-395: about half of all cells x purposes have none).
    pub(super) live: Vec<Vec<u32>>,
    /// Per purpose, where each `live` cell's samples start in `destinations`, and one more entry
    /// (`Sampling::count` of them, T-397).
    pub(super) first: Vec<Vec<u32>>,
    /// Per destination sample, its share of its fixed cell's trips (`Sampler::sample`): a cell's
    /// samples keep the total equal shares gave them on average (exactly where not weighed).
    pub(super) share: Vec<f32>,
    /// `Params::everyday_rate` as at opening: the samples and totals were drawn with it.
    pub(super) rate: [f32; KIND_COUNT],
    /// T-1175: per purpose, each zone's share of its outings that stay in the pack (the pack's
    /// `everyday_kept_<purpose>`; the rest cross a zone line in the regional layer), by the zone
    /// of the sample's fixed end. Empty: all of them.
    pub(super) kept: Vec<Vec<f32>>,
}

/// A day's outings over every sample, by purpose (`EverydayApi::add_totals`).
pub(crate) struct Sums {
    pub(crate) totals: Vec<f64>,
    /// Trips walking the whole way with no rail (T-558), on `EverydayPack::ep`.
    pub(super) walks: Vec<f64>,
    /// T-2214: trips between two land parts (`Params::parts`), which nothing but rail serves.
    pub(super) unrs: Vec<f64>,
    /// trip kilometres, for `info`
    pub(super) km: Vec<f64>,
    /// T-2365: `totals`, `walks` and `unrs` by length (`lengths::LenSums` each), purpose by purpose.
    pub(crate) lens: Vec<f64>,
}

impl Sums {
    fn zero(kinds: usize) -> Sums {
        let v = || vec![0.0; kinds];
        Sums { totals: v(), walks: v(), unrs: v(), km: v(), lens: vec![0.0; kinds * 6 * N_LEN] }
    }
}

#[wasm_bindgen]
impl EverydayApi {
    #[wasm_bindgen(constructor)]
    pub fn new(header: &str, bin: &[u8]) -> Result<EverydayApi, String> {
        Self::beside(&DemandApi::new(header, bin)?, header, bin)
    }
    /// The everyday layer of the city whose commutes `commutes` holds (opened from the same
    /// pack), sharing its cells (the attractions' too), zones, gravity and routes (T-399).
    pub fn beside(commutes: &DemandApi, header: &str, bin: &[u8]) -> Result<EverydayApi, String> {
        let city = &commutes.city;
        let n = city.len();
        let weights = |name: &str| city.weights(header, bin, name);
        let pop = weights("pop")?.ok_or("missing resident population")?;
        let retail = weights("errand_jobs")?.ok_or("missing errand attractors")?;
        let leisure = weights("leisure_jobs")?.ok_or("missing leisure attractors")?;
        let sum = |v: &[f32]| v.iter().map(|&x| x as f64).sum::<f64>();
        let (tp, tl) = (sum(&pop), sum(&leisure));
        if tp <= 0.0 {
            return Err("empty everyday weights".into());
        }
        // T-582: a purpose with no sites in the pack (no retail, no leisure, no school or
        // university, no airport, no medical) is an empty slot, not an error.
        let nonzero = |v: Option<Vec<f32>>| v.filter(|v| sum(v) > 0.0);
        let pair = |a: Option<Vec<f32>>, b: Option<Vec<f32>>, what: &str| -> Result<(Option<Vec<f32>>, Option<Vec<f32>>), String> {
            if a.is_some() != b.is_some() {
                return Err(format!("incomplete {what} inputs"));
            }
            Ok(match (a, b) {
                (Some(a), Some(b)) if sum(&a) > 0.0 && sum(&b) > 0.0 => (Some(a), Some(b)),
                _ => (None, None),
            })
        };
        // T-196: parks, where the pack has them, take PARK_SHARE of the social attraction
        let parks = weights("park_draw")?.filter(|v| sum(v) > 0.0);
        let park_share = if parks.is_some() { PARK_SHARE } else { 0.0 };
        let (half_pop, half_leisure) = if tl > 0.0 { (0.5 * (1.0 - park_share), 0.5 * (1.0 - park_share)) } else { (1.0 - park_share, 0.0) };
        let tk = parks.as_ref().map_or(1.0, |p| sum(p));
        let outing_leisure = social_leisure(city, &leisure);
        let ts = sum(&outing_leisure);
        let social: Vec<f32> = (0..n)
            .map(|c| {
                let leisure_part = if ts > 0.0 { half_leisure * outing_leisure[c] as f64 / ts } else { 0.0 };
                let park_part = parks.as_ref().map_or(0.0, |p| park_share * p[c] as f64 / tk);
                (half_pop * pop[c] as f64 / tp + leisure_part + park_part) as f32
            })
            .collect();
        let (children, school_enrollment) = pair(weights("school_children")?, weights("school_enrollment")?, "school")?;
        let (adults, university_enrollment) = pair(weights("university_adults")?, weights("university_enrollment")?, "university")?;
        // T-142: airport ground trips per terminal cell and medical visit sizes per cell. A pack
        // without them (or with no airport, Springfield) leaves the purpose empty.
        let airport_trips = nonzero(weights("airport_trips")?);
        let medical = nonzero(weights("medical_visits")?);
        // Access centroids and road density use real residents/employment, not commuter weights.
        let jobs = weights("jobs")?.ok_or("missing jobs")?;
        let engine = commutes.with_weights(pop, jobs);
        let sampling = engine.lod.sampling;
        let (rate, decay) = (engine.base.everyday_rate, engine.base.everyday_decay_m);
        let nz = engine.z.n;
        let mut members = vec![vec![]; nz];
        for c in 0..n {
            members[engine.z.cell_zone[c] as usize].push(c);
        }
        // T-3502: each airport zone's decay and reach multiplier (`air_far`), 1 elsewhere; the
        // reaches only where some airport's goes past `AIR_REACH_M`
        let air_m: Vec<f32> = match &airport_trips {
            Some(trips) => {
                let m = airport_multipliers(&engine.city.x, &engine.city.y, trips, &air_sites(header)?);
                let mut zm = vec![1.0f32; nz];
                for c in 0..n {
                    let k = engine.z.cell_zone[c] as usize;
                    zm[k] = zm[k].max(m[c]);
                }
                zm
            }
            None => vec![],
        };
        let air_decay = |k: usize| decay[AIRPORT] * air_m.get(k).copied().unwrap_or(1.0);
        let airport_reach: Vec<f32> = if air_m.iter().any(|&m| m > 1.0) { air_m.iter().map(|&m| air_reach_m(m)).collect() } else { vec![] };
        // Airports: the home and visitor ends are `AIRPORT_RESIDENTS` residents (half), then equal shares of jobs (business
        // visitors) and leisure jobs (hotels, restaurants, attractions), each normalised.
        // Each airport keeps its own total: its trips are divided by its draw over every origin
        // (`airport_draw`), so an origin cell's sampled destinations pick airports by that
        // normalised mass times the decay, and the cell sends its weight times their sum.
        let (airport_origin, airport_visitor, airport_mass) = match &airport_trips {
            Some(trips) => {
                let tj = sum(engine.jobs()).max(1e-9);
                let each = (1.0 - AIRPORT_RESIDENTS) / 2.0;
                let mut origin: Vec<f32> = (0..n)
                    .map(|c| (AIRPORT_RESIDENTS * engine.pop()[c] as f64 / tp + each * engine.jobs()[c] as f64 / tj + each * leisure[c] as f64 / tl.max(1e-9)) as f32)
                    .collect();
                // the airport's own jobs are not where its passengers come from (a terminal's
                // block holds tens of thousands of airport jobs): no ends within 1.5 km of one
                let sites: Vec<usize> = (0..n).filter(|&c| trips[c] > 0.0).collect();
                for (c, o) in origin.iter_mut().enumerate() {
                    let (x, y) = (engine.city.x[c], engine.city.y[c]);
                    if sites.iter().any(|&a| (engine.city.x[a] - x).powi(2) + (engine.city.y[a] - y).powi(2) < AIRPORT_CLEAR_M * AIRPORT_CLEAR_M) {
                        *o = 0.0;
                    }
                }
                let mass = airport_draw(&engine.z, &members, &origin, trips, air_decay);
                let visitor = (0..n).map(|c| if origin[c] > 0.0 { (1.0 - (AIRPORT_RESIDENTS * engine.pop()[c] as f64 / tp) / origin[c] as f64).clamp(0.0, 1.0) as f32 } else { 0.0 }).collect();
                (origin, visitor, Some(mass))
            }
            None => (vec![], vec![], None),
        };
        // T-263, attractions: visitors' other ends half residents and half leisure jobs (where
        // they eat and stay), each normalised, every attraction keeping its own visits as an
        // airport does. No clearance as round a terminal: an attraction's own leisure jobs are
        // few, and with dozens of attractions in a centre it would take the centre's hotels out.
        let (attraction_origin, attraction_mass) = if city.attractions.is_empty() {
            (vec![], None)
        } else {
            let origin: Vec<f32> = (0..n)
                .map(|c| {
                    let lodging = if tl > 0.0 { 0.5 * leisure[c] as f64 / tl } else { 0.0 };
                    ((if tl > 0.0 { 0.5 } else { 1.0 }) * engine.pop()[c] as f64 / tp + lodging) as f32
                })
                .collect();
            let mass = airport_draw(&engine.z, &members, &origin, &attraction_visits(city), |_| decay[ATTRACTION]);
            (origin, Some(mass))
        };
        // Purpose indices stay stable: a missing purpose before a present one is an empty slot.
        let zeros = vec![0.0f32; n];
        let optional = [children.as_ref(), adults.as_ref(), airport_mass.as_ref(), medical.as_ref(), attraction_mass.as_ref()];
        let mut weights = vec![&retail, &social];
        if let Some(last) = optional.iter().rposition(|o| o.is_some()) {
            weights.extend(optional[..=last].iter().map(|o| o.unwrap_or(&zeros)));
        }
        let kinds = weights.len();
        let mut airport_scale = vec![0.0f64; if airport_mass.is_some() { nz } else { 0 }];
        let mut attraction_scale = vec![0.0f64; if attraction_mass.is_some() { nz } else { 0 }];
        // trips sent from each cell: residents, or a school's or university's enrollment
        let budget_of = |kind: usize| -> &[f32] {
            match kind {
                SCHOOL => school_enrollment.as_deref().unwrap_or(&[]),
                UNIVERSITY => university_enrollment.as_deref().unwrap_or(&[]),
                AIRPORT => &airport_origin,
                ATTRACTION => &attraction_origin,
                _ => engine.pop(),
            }
        };
        let mut start = vec![0usize];
        let mut live: Vec<Vec<u32>> = vec![];
        let mut first: Vec<Vec<u32>> = vec![];
        for kind in 0..kinds {
            let budget = budget_of(kind);
            let mut l: Vec<u32> = (0..n as u32).filter(|&c| budget.get(c as usize).is_some_and(|&b| !(b <= 0.0))).collect();
            l.shrink_to_fit();
            live.push(l);
            let mut f = Vec::with_capacity(live[kind].len() + 1);
            let mut at = start[kind];
            f.push(at as u32);
            for &c in &live[kind] {
                at += sampling.count(ev(kind).few, ev(kind).draw == Draw::Site, budget[c as usize] * rate[kind]);
                f.push(at as u32);
            }
            first.push(f);
            start.push(at);
        }
        let mut destinations = vec![NONE; start[kinds]];
        let mut share = vec![0.0f32; start[kinds]];
        let mut row = vec![NONE; n];
        for (kind, weights) in weights.into_iter().enumerate() {
            let mut mass = vec![0.0; nz];
            let mut cell_cdf = vec![vec![]; nz];
            for z in 0..nz {
                for &c in &members[z] {
                    mass[z] += weights[c] as f64;
                    cell_cdf[z].push(mass[z]);
                }
            }
            let zones: Vec<usize> = (0..nz).filter(|&z| mass[z] > 0.0).collect();
            // T-172: zone centres sit on the zone grid, so the decay between two zones depends
            // only on their grid offset: one table per purpose instead of a square root and an
            // exp for every zone pair (5 s for New York's four purposes, now a fraction of that).
            let zmass: Vec<f64> = zones.iter().map(|&z| mass[z]).collect();
            let table = DecayTable::new(&engine.z, decay[kind]);
            let (zx, zy) = table.places(&engine.z, &zones);
            // T-3502: with a big airport, each airport zone's own decay (one table per length)
            let far = kind == AIRPORT && !airport_reach.is_empty();
            let mut each: (Vec<DecayTable>, Vec<u8>) = (vec![], vec![]);
            if far {
                let mut lengths: Vec<f32> = vec![];
                for &k in &zones {
                    let d = air_decay(k);
                    let i = lengths.iter().position(|&e| e == d).unwrap_or_else(|| {
                        lengths.push(d);
                        each.0.push(DecayTable::new(&engine.z, d));
                        lengths.len() - 1
                    });
                    each.1.push(i as u8);
                }
            }
            let q = if ev(kind).central { engine.base.everyday_central_share.clamp(0.0, 1.0) as f64 } else { 0.0 };
            let ctable = (q > 0.0).then(|| DecayTable::new(&engine.z, engine.base.everyday_central_m));
            let mut central = (q > 0.0).then(|| {
                let z = &engine.z;
                let land = |k: usize| (z.ncell[k].max(1) as f32 * CELL_KM2).min(z.square_km2(k)) as f64;
                let cmass: Vec<f64> = zones.iter().map(|&k| mass[k] * mass[k] / land(k)).collect();
                (cmass, Vec::with_capacity(zones.len()))
            });
            let weighed = ev(kind).draw != Draw::Spread;
            let budget = budget_of(kind);
            row.fill(NONE);
            for (i, &c) in live[kind].iter().enumerate() {
                row[c as usize] = i as u32;
            }
            let s = Sampler {
                salt: sampling.salt,
                kind,
                row: &row,
                first: &first[kind],
                base: start[kind],
                city: &engine.city,
                zones: &zones,
                mass: &mass,
                cell_cdf: &cell_cdf,
                members: &members,
                reach: if far { &airport_reach } else { &[] },
                z: &engine.z,
                zx: &zx,
                zy: &zy,
                local: weighed.then_some(&table),
                central: if weighed { ctable.as_ref() } else { None },
            };
            let out = &mut destinations[start[kind]..start[kind + 1]];
            let out_share = &mut share[start[kind]..start[kind + 1]];
            let mut cdf = Vec::with_capacity(zones.len());
            for oz in 0..nz {
                // a zone with nothing to send needs no destinations
                if !members[oz].iter().any(|&c| budget.get(c).copied().unwrap_or(0.0) > 0.0) {
                    continue;
                }
                let mut total = if far { cdf_each(&each.0, &each.1, &engine.z, oz, &zx, &zy, &zmass, &mut cdf) } else { table.cdf(&engine.z, oz, &zx, &zy, &zmass, &mut cdf) };
                if let (Some(ct), Some((cmass, ccdf))) = (&ctable, central.as_mut()) {
                    let tc = ct.cdf(&engine.z, oz, &zx, &zy, cmass, ccdf);
                    total = mix_central(&mut cdf, total, ccdf, tc, q);
                }
                match kind {
                    AIRPORT => airport_scale[oz] = total,
                    ATTRACTION => attraction_scale[oz] = total,
                    _ => {}
                }
                if total > 0.0 {
                    s.sample(oz, &members[oz], &cdf, total, out, out_share);
                }
            }
        }
        let kept = (0..kinds)
            .map(|k| pack::zone_shares(header, bin, &format!("everyday_kept_{}", KINDS[k]), nz).map(Option::unwrap_or_default))
            .collect::<Result<Vec<_>, _>>()?;
        let ep = engine.base.everyday();
        let wplace = engine.z.density().iter().map(|&d| ep.place_min_per_km(d)).collect();
        let wpark = (0..engine.z.n).map(|j| ep.park_parts(&engine.z, j)).collect();
        let mut api = Self::on(engine, Arc::new(EverydayPack {
            ep,
            wplace,
            wpark,
            destinations,
            sums: Sums::zero(kinds),
            school_enrollment: school_enrollment.unwrap_or_default(),
            university_enrollment: university_enrollment.unwrap_or_default(),
            airport_origin,
            airport_visitor,
            airport_scale,
            airport_reach,
            attraction_origin,
            attraction_scale,
            start,
            live,
            first,
            share,
            rate,
            kept,
        }));
        let mut sums = Sums::zero(kinds);
        for r in chunks(api.pack.destinations.len()) {
            api.add_totals(r, &mut sums);
        }
        Arc::get_mut(&mut api.pack).expect("held by this layer alone while it opens").sums = sums;
        Ok(api)
    }
    /// `DemandApi::twin`: a second set of the same outings with no network yet, its samples shared.
    pub fn twin(&self) -> EverydayApi {
        Self::on(self.engine.twin(), self.pack.clone())
    }
}

impl EverydayApi {
    /// The outings of `pack`, with no network yet.
    fn on(engine: DemandApi, pack: Arc<EverydayPack>) -> EverydayApi {
        EverydayApi {
            shown: None,
            engine,
            pack,
            edge_pair: Arc::default(),
            pairs: vec![],
            sz_part: vec![],
            per: (0..PERIODS).map(|_| None).collect(),
            at: std::cell::Cell::new((0, 0)),
        }
    }
    /// Adds destination samples `r` to `sums` (see `chunks`).
    #[inline(never)]
    fn add_totals(&self, r: std::ops::Range<usize>, sums: &mut Sums) {
        for k in r {
            let Some((kind, c, d, share)) = self.ends(k) else { continue };
            let distance = self.distance(c, d);
            let (w, walk) = self.weight(kind, share, c, d, distance);
            sums.totals[kind] += w as f64;
            sums.walks[kind] += (w * walk) as f64;
            if self.apart(c, d) {
                sums.unrs[kind] += w as f64;
            }
            sums.km[kind] += distance as f64 * w as f64 / 1000.0;
            let (km, o) = (distance / 1000.0, kind * 6 * N_LEN);
            add_in(km, w as f64, &mut sums.lens[o..o + 2 * N_LEN]);
            add_in(km, (w * walk) as f64, &mut sums.lens[o + 2 * N_LEN..o + 4 * N_LEN]);
            if self.apart(c, d) {
                add_in(km, w as f64, &mut sums.lens[o + 4 * N_LEN..o + 6 * N_LEN]);
            }
        }
    }
}
