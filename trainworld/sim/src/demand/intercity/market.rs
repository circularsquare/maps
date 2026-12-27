use super::*;

impl Market {
    /// T-378: corridor (a, b)'s shares of its longer trips not by rail that fly and that drive
    /// (`IntercityApi::corridor_modes`). A pair of open places from the table; the others' modes
    /// alone worked out (T-1204), what the two ways share once (`pair_ways`, T-1849), the direct
    /// flights from `directs`. T-1277: a plane's fare weighs the departing country's, so the two ways
    /// can differ; the split is their mean.
    pub(super) fn corridor_mode(&self, directs: &Directs, a: usize, b: usize) -> [f32; 2] {
        self.corridor_mode_with(directs, a, b, true)
    }
    /// `corridor_mode`, with the zones on two lands (`apart`) or without (T-4199: as the market's corridor
    /// file has it, made with no zone open).
    pub(super) fn corridor_mode_with(&self, directs: &Directs, a: usize, b: usize, lands: bool) -> [f32; 2] {
        let (car, x, y) = if self.rules.slot[a] != u32::MAX && self.rules.slot[b] != u32::MAX {
            let r = self.pr(a, b);
            (r.car, r.air, self.pr(b, a).air)
        } else {
            let (p, q) = (&self.places[a], &self.places[b]);
            let km = if a == b {
                0.
            } else if self.ground {
                chord_km(&p.u, &q.u)
            } else {
                ((p.x - q.x).hypot(p.y - q.y) / 1000.) as f64
            };
            let near = km < self.rule.near_km;
            let direct = |x: usize, y: usize| directs.has(a, x, b) || directs.has(b, y, a);
            let r = pair_ways(&self.places, &self.countries, &self.drives, a, b, near, km, PairRule { near, km, ..PairRule::default() }, direct);
            (r.car, r.flown(p, q), r.flown(q, p))
        };
        let air = 0.5 * (x + y);
        if !car {
            return [air, 0.];
        }
        // T-2216 stage 3: the share of the trips between zones on two lands has no car: it flies where
        // the places have a plane, and otherwise has no way but rail
        let f = if a == b || !lands { 0. } else { self.apart().cross.get(&(self.corridor(a, b) as u32)).copied().unwrap_or(0.) };
        if f > 0. {
            let rest = 1. - air;
            return [if air > 0. { air + rest * f } else { 0. }, rest * (1. - f)];
        }
        [air, 1. - air]
    }
    /// T-2216 stage 3: where zones on two lands (`zone_land`) take the car away from places that have
    /// one: each corridor's share of its longer trips, and each place's share of its own row. The zones
    /// off their place's landmass are counted by their share of the place's departures and attraction
    /// (`zone_place_eachway`), so a place that is not open is counted as well; a pair with an off-land
    /// zone at each end is counted from both, held at 1.
    pub(super) fn apart(&self) -> &Apart {
        self.apart.get_or_init(|| {
            let mut out = Apart::default();
            if !zone_lands_on() {
                return out;
            }
            let np = self.places.len();
            let mut cross: HashMap<u32, f64> = HashMap::new();
            for (p, lo, hi) in self.place_spans() {
                let off: Vec<usize> = (lo..hi).filter(|&z| self.zone_land(&self.zones[z]) != self.places[p].road).collect();
                if off.is_empty() {
                    continue;
                }
                let pl = &self.places[p];
                let sums = off.iter().fold(PairRates::default(), |s, &z| s.plus(self.zones[z].pair_rates()));
                for q in 0..np {
                    if q == p || !self.places[q].has || self.places[q].road != pl.road {
                        continue;
                    }
                    let r = self.pr(p, q);
                    let here = &sums;
                    let x = if r.near {
                        self.place_eachway(p, q) * here.share_in(&pl.pair_rates())
                    } else {
                        let there = &self.places[q].pair_rates();
                        0.5 * (self.directed_by(&r, here, there, r.km) + self.directed_by(&self.pr(q, p), there, here, r.km))
                    };
                    if x > 0. {
                        *cross.entry(self.corridor(p, q) as u32).or_default() += x;
                    }
                }
                // its own row: the zone pairs on two lands, over the row's
                let mut own = 0.;
                for &z in &off {
                    let zl = self.zone_land(&self.zones[z]);
                    for b in lo..hi {
                        if b == z || (off.binary_search(&b).is_ok() && b < z) || self.zone_land(&self.zones[b]) == zl {
                            continue;
                        }
                        let t = self.eachway(&self.zones[z], &self.zones[b]);
                        if t >= self.rule.min_trips {
                            own += t;
                        }
                    }
                }
                if let Some(&row) = self.near.get(&(p as u32, p as u32)) {
                    if row > 0. && own > 0. {
                        out.own.insert(p as u32, (own / row).min(1.) as f32);
                    }
                }
            }
            for (c, x) in cross {
                let (a, b) = self.corridor_ends(c as usize);
                let whole = self.place_eachway(a, b);
                if whole > 0. {
                    out.cross.insert(c, (x / whole).min(1.) as f32);
                }
            }
            out
        })
    }
    /// T-3987: whether the trips between zones `a` and `b` have no car (on two landmasses, T-2216) and no plane
    /// (their places are the same or near, so no flight), so what rail does not carry has no way at all.
    pub(super) fn zone_pair_noway(&self, a: &Zone, b: &Zone) -> bool {
        islands() && (a.place == b.place || self.pr(a.place, b.place).near) && !self.zone_rule(a, b).car
    }
    /// T-2216: whether an outing from home zone `h` (here) to activity zone `a` (global) is between two
    /// landmasses, or two zones' lands (an activity zone not open here on its place's): no car, no walking.
    pub(super) fn everyday_apart(&self, h: u32, a: u32) -> bool {
        let zh = &self.zones[h as usize];
        let ca = self.comp_of_gid[a as usize];
        let off_land = ca != u32::MAX && zone_lands_on() && self.zone_land(zh) != self.zone_land(&self.zones[ca as usize]);
        islands() && (off_land || self.places[zh.place].road != self.places[self.gid_place[a as usize] as usize].road)
    }
    /// The two places of corridor `c` (`corridor`'s numbering).
    pub(super) fn corridor_ends(&self, c: usize) -> (usize, usize) {
        let np = self.places.len();
        let (mut lo, mut hi) = (0, np);
        while hi - lo > 1 {
            let mid = (lo + hi) / 2;
            if tri(np, mid, mid) <= c { lo = mid } else { hi = mid }
        }
        (lo, lo + c - tri(np, lo, lo))
    }
    /// T-1373: the lean of trips from place `i` to place `j` on a going-out day: positive from the
    /// larger to the smaller (`Place::lean_size`), the opposite of `j` to `i`'s; their trips are
    /// times `1 + lean` going out and `1 - lean` coming back, so a pair's trips in all are kept.
    #[inline]
    pub(super) fn lean(&self, i: usize, j: usize) -> f32 {
        let (a, b) = (self.places[i].lean_size(), self.places[j].lean_size());
        if a + b > 0. { LEAN * ((a - b) / (a + b)) as f32 } else { 0. }
    }
    /// T-1374: the rush's whole lean of trips from place `i`, touristy `ti`, to place `j`, touristy
    /// `tj`: the places' (`lean`) and towards the more touristy end; still the opposite of the way
    /// back's, so a pair's trips in all are kept.
    #[inline]
    pub(super) fn rush_lean(&self, i: usize, ti: f32, j: usize, tj: f32) -> f32 {
        (self.lean(i, j) + TOUR_LEAN * (tj - ti)).clamp(-LEAN_MAX, LEAN_MAX)
    }
    /// `rush_lean` from zone `a` to zone `b`.
    #[inline]
    pub(super) fn zone_lean(&self, a: &Zone, b: &Zone) -> f32 {
        self.rush_lean(a.place, a.tour, b.place, b.tour)
    }
    /// `rush_lean` from zone `a` to place `p` (a place with no pack open counts as not touristy).
    #[inline]
    pub(super) fn zone_place_lean(&self, a: &Zone, p: usize) -> f32 {
        self.rush_lean(a.place, a.tour, p, self.places[p].tour)
    }
    /// T-5958: the touristy half of `day_weight`, the same both ways: `day`'s longer trips between
    /// ends touristy `ta` and `tb` are times `1 + tilt`, on top of `day_rate`.
    #[inline]
    pub(super) fn tilt(day: usize, ta: f32, tb: f32) -> f32 {
        tour_tilt(day, LONGER) * (ta + tb)
    }
    /// T-5958: what `tilt` weighs a pair's longer trips by, per unit of the day's tilt.
    #[inline]
    pub(super) fn pair_tour(a: &Zone, b: &Zone) -> f32 {
        a.tour + b.tour
    }
    /// T-1373, T-1374, T-5958: `day`'s weight on the longer trips between zone `here` and the far
    /// end, from here (`dir` 0) or to here (1), the far end a zone (`Some`) or place `p` with no pack
    /// open: 1, plus the rush day's lean (`zone_lean`, signed by the day and the way), plus the
    /// weekend's touristy `tilt`. Exactly 1 on a weekday.
    #[inline]
    pub(super) fn day_weight(&self, day: usize, dir: usize, here: &Zone, there: Option<&Zone>, p: usize) -> f64 {
        let sign = lean_sign(day);
        if sign == 0. && tour_tilt(day, LONGER) == 0. {
            return 1.;
        }
        let (l, t) = match there {
            Some(b) => (if sign != 0. { self.zone_lean(here, b) } else { 0. }, b.tour),
            None => (if sign != 0. { self.zone_place_lean(here, p) } else { 0. }, self.places[p].tour),
        };
        1. + (sign * if dir == 0 { l } else { -l } + Self::tilt(day, here.tour, t)) as f64
    }
    /// T-1374: each open zone's and place's touristiness from the attractions (longitude, latitude,
    /// visitors a year): an attraction's visitors go to the zone of the nearest site within
    /// `TOUR_REACH` squares of it, of any open place; one with none is in no open place. T-6048: plus
    /// each zone's holiday visits a year (`resort`, by zone; zones past its end have none).
    pub(super) fn set_tourism(&mut self, attractions: &[[f64; 3]], resort: &[f64]) {
        if (attractions.is_empty() && resort.is_empty()) || !self.ground {
            return;
        }
        let pad = (TOUR_REACH as f64 + 1.) * SITE_M as f64;
        // the nearest site so far of each attraction: squared metres, global site
        let mut best = vec![(f32::INFINITY, u32::MAX); attractions.len()];
        for g in &self.groups {
            let (Some(f), Some(&s0)) = (&g.frame, self.cell_zone.get(g.lo)) else { continue };
            if g.city.x.is_empty() {
                continue;
            }
            let place = self.zones[s0].place;
            let lo = |v: &[f32]| v.iter().fold(f32::INFINITY, |a, &b| a.min(b)) as f64 - pad;
            let hi = |v: &[f32]| v.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b)) as f64 + pad;
            let (x0, x1, y0, y1) = (lo(&g.city.x), hi(&g.city.x), lo(&g.city.y), hi(&g.city.y));
            for (k, a) in attractions.iter().enumerate() {
                let (x, y) = f.from_lonlat(a[0], a[1]);
                if !(x >= x0 && x <= x1 && y >= y0 && y <= y1) {
                    continue;
                }
                let (cx, cy) = ((x / SITE_M as f64).floor() as i32, (y / SITE_M as f64).floor() as i32);
                for dx in -TOUR_REACH..=TOUR_REACH {
                    for dy in -TOUR_REACH..=TOUR_REACH {
                        let Some(s) = self.site_at((cx + dx, cy + dy, place)) else { continue };
                        let (sg, i) = self.site(s);
                        let d = ((sg.city.x[i] as f64 - x).powi(2) + (sg.city.y[i] as f64 - y).powi(2)) as f32;
                        if d < best[k].0 {
                            best[k] = (d, s as u32);
                        }
                    }
                }
            }
        }
        let mut visits = resort.to_vec();
        visits.resize(self.zones.len(), 0.);
        for (k, &(_, s)) in best.iter().enumerate() {
            if s != u32::MAX && attractions[k][2].is_finite() && attractions[k][2] > 0. {
                visits[self.cell_zone[s as usize]] += attractions[k][2];
            }
        }
        let mut by_place: HashMap<usize, (f64, f64)> = HashMap::new();
        for (z, zz) in self.zones.iter_mut().enumerate() {
            zz.tour = touristy(visits[z], zz.pop);
            let e = by_place.entry(zz.place).or_default();
            e.0 += visits[z];
            e.1 += zz.pop;
        }
        for (p, (v, pop)) in by_place {
            self.places[p].tour = touristy(v, pop);
        }
    }
    #[inline(always)]
    pub(super) fn zone_km(&self, a: &Zone, b: &Zone) -> f64 {
        if self.ground {
            chord_km(&a.u, &b.u)
        } else {
            ((a.x - b.x).hypot(a.y - b.y) / 1000.) as f64
        }
    }
    /// T-2424: zone pair (a, b)'s routed ratios (minutes, road km): its places' (`r`, their pair
    /// rule), times a's own detour towards b's place and b's towards a's, so zones round a lake's
    /// end or across its widest part drive their own road.
    pub(super) fn zone_ratios(&self, r: &PairRule, a: &Zone, b: &Zone) -> (f32, f32) {
        if !r.car || a.place == b.place {
            return (r.rt, r.rk);
        }
        let k = |z: &Zone| z.gid - self.places[z.place].off;
        let (ta, ka) = self.drives.zone(a.place, k(a), b.place);
        let (tb, kb) = self.drives.zone(b.place, k(b), a.place);
        (r.rt * ta * tb, r.rk * ka * kb)
    }
    /// The ordered pair (i, j)'s rule: from the table when both places are open, else worked out
    /// (T-1204, T-1558).
    #[inline(always)]
    pub(super) fn pr(&self, i: usize, j: usize) -> PairRule {
        let r = &self.rules;
        let (si, sj) = (r.slot[i], r.slot[j]);
        if si != u32::MAX && sj != u32::MAX {
            r.out[si as usize * r.open.len() + sj as usize]
        } else {
            pair_rule(&self.places, &self.countries, &self.rule, &self.borders, self.ground, &self.drives, i, j)
        }
    }
    /// T-2216 stage 2: zone `z`'s land (`Zone::land`), its place's landmass on its pack's main part.
    #[inline(always)]
    pub(super) fn zone_land(&self, z: &Zone) -> i64 {
        if z.land == MAIN_LAND { self.places[z.place].road } else { z.land }
    }
    /// T-2216 stage 2: site `s`'s (global) land, its own part's, as `zone_land`.
    #[inline]
    pub(super) fn site_land_of(&self, s: usize) -> i64 {
        let l = self.site_land.binary_search_by_key(&(s as u32), |e| e.0).map_or(MAIN_LAND, |k| self.land_codes[self.site_land[k].1 as usize]);
        if l == MAIN_LAND { self.places[self.zones[self.cell_zone[s]].place].road } else { l }
    }
    /// T-2216 stage 2: each of `net`'s stations' land, its nearest site's (a ferry port's, its own
    /// shore's: the local layer's rule, T-2214), as `zone_land`; `None` with no site within 20 km
    /// (open to every zone: only a long ride reaches it, and its land is not known).
    pub(super) fn station_lands(&self, net: &crate::demand::network::Network) -> Vec<Option<i64>> {
        const B: f32 = 2000.;
        const FAR: f32 = 20000.;
        let ns = net.n_stations();
        let mut best = vec![(FAR * FAR, usize::MAX); ns];
        for g in &self.groups {
            let c = &g.city;
            if c.x.is_empty() {
                continue;
            }
            let (x0, y0) = (c.x.iter().cloned().fold(f32::INFINITY, f32::min), c.y.iter().cloned().fold(f32::INFINITY, f32::min));
            let (x1, y1) = (c.x.iter().cloned().fold(f32::NEG_INFINITY, f32::max), c.y.iter().cloned().fold(f32::NEG_INFINITY, f32::max));
            let (w, h) = (((x1 - x0) / B) as i32 + 1, ((y1 - y0) / B) as i32 + 1);
            let mut off = vec![0u32; (w * h + 1) as usize];
            let bucket = |x: f32, y: f32| ((((x - x0) / B) as i32).clamp(0, w - 1) * h + (((y - y0) / B) as i32).clamp(0, h - 1)) as usize;
            for i in 0..c.len() {
                off[bucket(c.x[i], c.y[i]) + 1] += 1;
            }
            for i in 0..(w * h) as usize {
                off[i + 1] += off[i];
            }
            let mut fill = off.clone();
            let mut cells = vec![0u32; c.len()];
            for i in 0..c.len() {
                let b = bucket(c.x[i], c.y[i]);
                cells[fill[b] as usize] = i as u32;
                fill[b] += 1;
            }
            for s in 0..ns {
                let (sx, sy) = match (&self.anchor, &g.frame) {
                    (Some(a), Some(f)) if a != f => {
                        let (lon, lat) = a.to_lonlat(net.st_x[s] as f64, net.st_y[s] as f64);
                        let (x, y) = f.from_lonlat(lon, lat);
                        (x as f32, y as f32)
                    }
                    _ => (net.st_x[s], net.st_y[s]),
                };
                // (no nearer site here than the best so far: the box is farther)
                let (dx, dy) = ((x0 - sx).max(sx - x1).max(0.), (y0 - sy).max(sy - y1).max(0.));
                if dx * dx + dy * dy >= best[s].0 {
                    continue;
                }
                let (bx, by) = ((((sx - x0) / B).floor() as i32).clamp(0, w - 1), (((sy - y0) / B).floor() as i32).clamp(0, h - 1));
                for r in 0..(w.max(h) + 1) {
                    // ring r's buckets are at least (r - 1) buckets off
                    let near = (r - 1).max(0) as f32 * B;
                    if near * near + dx * dx + dy * dy >= best[s].0 {
                        break;
                    }
                    for gx in (bx - r).max(0)..=(bx + r).min(w - 1) {
                        for gy in (by - r).max(0)..=(by + r).min(h - 1) {
                            if (gx - bx).abs() != r && (gy - by).abs() != r {
                                continue;
                            }
                            let k = (gx * h + gy) as usize;
                            for &i in &cells[off[k] as usize..off[k + 1] as usize] {
                                let d2 = (c.x[i as usize] - sx).powi(2) + (c.y[i as usize] - sy).powi(2);
                                if d2 < best[s].0 {
                                    best[s] = (d2, g.lo + i as usize);
                                }
                            }
                        }
                    }
                }
            }
        }
        best.iter().map(|&(_, site)| (site != usize::MAX).then(|| self.site_land_of(site))).collect()
    }
    /// The modes of the zone pair (a, b): its places' rule (`pr`), but with no car where the two
    /// zones are on two lands (`zone_land`, T-2216 stage 2), and then, as between two landmasses, the
    /// imagined drive over a bridge that is not there: the rule's, no ferry. A plane stays.
    #[inline(always)]
    pub(super) fn zone_rule(&self, a: &Zone, b: &Zone) -> PairRule {
        let mut r = self.pr(a.place, b.place);
        if r.car && zone_lands_on() && self.zone_land(a) != self.zone_land(b) {
            r.car = false;
            r.cross = Cost::default();
            (r.rt, r.rk) = (Drive::RULE.rt, Drive::RULE.rk);
        }
        r
    }
    /// Trips a day from `from` at place `i` to `to` at place `j` (each the pair's, `pair_rates`), `d` km.
    #[inline(always)]
    pub(super) fn directed(&self, i: usize, j: usize, from: &PairRates, to: &PairRates, d: f64) -> f64 {
        self.directed_by(&self.pr(i, j), from, to, d)
    }
    /// `directed` with the pair's rule given.
    #[inline(always)]
    pub(super) fn directed_by(&self, r: &PairRule, from: &PairRates, to: &PairRates, d: f64) -> f64 {
        let ground = if from.g > 0. { r.bg * from.g * self.rule.ground(d) * to.a } else { 0. };
        let tail = if from.t > 0. { r.bt * from.t * self.rule.tail(d) * to.ta } else { 0. };
        ground + tail
    }
    /// `directed_by` with the pair's factors (ground, far) and the ground and tail curves at its
    /// distance given (`curves`): the same figure to the bit.
    #[inline(always)]
    pub(super) fn directed_with((bg, bt): (f64, f64), from: &PairRates, to: &PairRates, (gc, tc): (f64, f64)) -> f64 {
        let ground = if from.g > 0. { bg * from.g * gc * to.a } else { 0. };
        let tail = if from.t > 0. { bt * from.t * tc * to.ta } else { 0. };
        ground + tail
    }
    /// A 6 km zone pair's trips a day each way: the mean of the two directions. Near places' zones
    /// at their own distance, far places' at their centres' (so their pairs add up to the places').
    #[inline(always)]
    pub(super) fn eachway(&self, a: &Zone, b: &Zone) -> f64 {
        let (ab, ba) = self.both_ways(a, b);
        (ab + ba) * 0.5
    }
    /// The trips a day of zone a's residents to b, and of b's to a.
    #[inline(always)]
    fn both_ways(&self, a: &Zone, b: &Zone) -> (f64, f64) {
        let r = self.pr(a.place, b.place);
        let d = if r.near { self.zone_km(a, b) } else { r.km };
        let (za, zb) = (a.pair_rates(), b.pair_rates());
        (self.directed_by(&r, &za, &zb, d), self.directed(b.place, a.place, &zb, &za, d))
    }
    /// Of zones a and b's trips each way (`eachway`), the share a's residents make; the rest are b's. A
    /// selection's homes take the residents' and its destinations the visitors', so no trip is in both.
    pub(super) fn residents(&self, a: &Zone, b: &Zone) -> f64 {
        self.eachway_split(a, b).1
    }
    /// `eachway` and `residents` together.
    #[inline(always)]
    pub(super) fn eachway_split(&self, a: &Zone, b: &Zone) -> (f64, f64) {
        let (ab, ba) = self.both_ways(a, b);
        ((ab + ba) * 0.5, share_of(ab, ba))
    }
    /// `both_ways` of zone z and place j as a whole, `r` the rule from z's place, at the places' distance.
    fn both_ways_place(&self, z: &Zone, j: usize, r: &PairRule) -> (f64, f64) {
        let (here, there) = (z.pair_rates(), self.places[j].pair_rates());
        (self.directed_by(r, &here, &there, r.km), self.directed(j, z.place, &there, &here, r.km))
    }
    /// `residents` of zone z's trips with place j as a whole (`zone_place_eachway`).
    pub(super) fn place_residents(&self, z: &Zone, j: usize) -> f64 {
        let (zj, jz) = self.both_ways_place(z, j, &self.pr(z.place, j));
        share_of(zj, jz)
    }
    /// The holiday share of the trips from `a` to `b` and of those from `b` to `a`, and of the two together:
    /// `HOLIDAY_B` of a trip's ordinary draw and all of its destination's holiday extra (`holiday_rates`).
    pub(super) fn holiday_parts(&self, a: PairEnd, b: PairEnd) -> ([f64; 2], f64) {
        let (i, j) = (a.place(), b.place());
        let (r, back) = (self.pr(i, j), self.pr(j, i));
        // near ends have ground trips alone, so the curve, the same for the whole and the extra, drops out
        let curves = if r.near { (1., 0.) } else { (self.rule.ground(r.km), self.rule.tail(r.km)) };
        let abroad = self.abroad(i, j);
        let ((za, ha), (zb, hb)) = (self.end_rates(a, abroad), self.end_rates(b, abroad));
        let (ab, out) = Self::holiday_way(abroad, (r.bg, r.bt), &za, (&zb, &hb), curves);
        let (ba, home) = Self::holiday_way(abroad, (back.bg, back.bt), &zb, (&za, &ha), curves);
        let [x, y] = end_shares(share_of(ab, ba));
        ([out, home], x * out + y * home)
    }
    /// `directed_with` to an end's `pair_rates`, and the holiday share by its `holiday_rates`.
    #[inline(always)]
    pub(super) fn holiday_way(abroad: bool, factors: (f64, f64), from: &PairRates, (to, extra): (&PairRates, &PairRates), curves: (f64, f64)) -> (f64, f64) {
        let whole = Self::directed_with(factors, from, to, curves);
        (whole, holiday_share(abroad, whole, Self::directed_with(factors, from, extra, curves)))
    }
    /// An end's `pair_rates` and `holiday_rates`.
    #[inline(always)]
    pub(super) fn end_rates(&self, e: PairEnd, abroad: bool) -> (PairRates, PairRates) {
        match e {
            PairEnd::Zone(z) => (z.pair_rates(), z.holiday_rates(abroad, self.places[z.place].hx)),
            PairEnd::Place(p) => (self.places[p].pair_rates(), self.places[p].holiday_rates(abroad)),
        }
    }
    /// Whether places `i` and `j` are in two countries.
    #[inline(always)]
    pub(super) fn abroad(&self, i: usize, j: usize) -> bool {
        self.places[i].country != self.places[j].country
    }
    /// T-4720, T-4759: whether zones a and b's trips each way `t`, under `min_trips` and so never solved, still count
    /// beside the solve as a lump with no rail: a far place pair's corridor is counted centre to centre
    /// (`place_eachway`), every zone pair in, and a near one's is its pairs at or over the cut (`near`).
    #[inline]
    pub(super) fn lumped(&self, a: &Zone, b: &Zone, t: f64) -> bool {
        t > 0. && t < self.rule.min_trips && !self.pr(a.place, b.place).near
    }
    /// `eachway` with the curves at the pair's distance given (`curves`), so a run of far zones works
    /// them out once (T-780): the same figure to the bit.
    #[inline(always)]
    pub(super) fn eachway_with(&self, a: &Zone, b: &Zone, curves: (f64, f64)) -> f64 {
        let (r, back) = (self.pr(a.place, b.place), self.pr(b.place, a.place));
        let (za, zb) = (a.pair_rates(), b.pair_rates());
        let one = |r: &PairRule, from: &PairRates, to: &PairRates| Self::directed_with((r.bg, r.bt), from, to, curves);
        (one(&r, &za, &zb) + one(&back, &zb, &za)) * 0.5
    }
    /// The ground and tail curves of zones a and b (`eachway_with`).
    #[inline(always)]
    pub(super) fn curves(&self, a: &Zone, b: &Zone) -> (f64, f64) {
        let r = self.pr(a.place, b.place);
        let d = if r.near { self.zone_km(a, b) } else { r.km };
        (self.rule.ground(d), self.rule.tail(d))
    }
    /// Two places' trips a day each way: near ones from the rows (every zone pair added up),
    /// far ones from their centres.
    pub(super) fn place_eachway(&self, i: usize, j: usize) -> f64 {
        let r = self.pr(i, j);
        if r.near {
            return self.near.get(&(i.min(j) as u32, i.max(j) as u32)).copied().unwrap_or(0.);
        }
        let (p, q) = (self.places[i].pair_rates(), self.places[j].pair_rates());
        (self.directed_by(&r, &p, &q, r.km) + self.directed(j, i, &q, &p, r.km)) * 0.5
    }
    /// A zone's trips a day each way with a place that is not open: far ones exactly; near ones
    /// the places' trips by the zone's share of its place's departures and attraction (judgement,
    /// T-377: the place's zones are not known here).
    pub(super) fn zone_place_eachway(&self, z: &Zone, j: usize) -> f64 {
        let r = self.pr(z.place, j);
        if r.near {
            return self.place_eachway(z.place, j) * self.place_share(z);
        }
        let (zj, jz) = self.both_ways_place(z, j, &r);
        (zj + jz) * 0.5
    }
    pub(super) fn place_share(&self, z: &Zone) -> f64 {
        z.pair_rates().share_in(&self.places[z.place].pair_rates())
    }
    /// The corridor of places i and j (either order): pairs a <= b numbered a then b.
    pub(super) fn corridor(&self, i: usize, j: usize) -> usize {
        tri(self.places.len(), i.min(j), i.max(j))
    }
    pub(super) fn n_corridors(&self) -> usize {
        let np = self.places.len();
        np * (np + 1) / 2
    }
    /// T-1204: the corridor of two open places among the open places' corridors (the periods'
    /// rail figures are kept for those alone), in the same order as `corridor`.
    #[inline]
    pub(super) fn open_corridor(&self, i: usize, j: usize) -> usize {
        let (a, b) = (self.rules.slot[i] as usize, self.rules.slot[j] as usize);
        tri(self.rules.open.len(), a.min(b), a.max(b))
    }
    pub(super) fn n_open_corridors(&self) -> usize {
        let k = self.rules.open.len();
        k * (k + 1) / 2
    }
    /// The open places' corridors: (index among them, corridor), in corridor order.
    pub(super) fn open_corridors(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        let (np, open) = (self.places.len(), &self.rules.open);
        (0..open.len()).flat_map(move |a| (a..open.len()).map(move |b| tri(np, open[a], open[b]))).enumerate()
    }
    /// Every corridor's two places, in corridor order.
    pub(super) fn each_corridor(&self) -> impl Iterator<Item = (usize, usize)> {
        let np = self.places.len();
        (0..np).flat_map(move |a| (a..np).map(move |b| (a, b)))
    }
    /// Site `s` (global): its group's city and its index there.
    #[inline(always)]
    pub(super) fn site(&self, s: usize) -> (&Group, usize) {
        let g = match self.groups.binary_search_by(|g| g.lo.cmp(&s)) {
            Ok(i) => i,
            Err(i) => i - 1,
        };
        (&self.groups[g], s - self.groups[g].lo)
    }
    pub(super) fn n_sites(&self) -> usize {
        self.cell_zone.len()
    }
    /// Site `s`'s 600 m square and place (`site_at`'s key).
    pub(super) fn site_key_of(&self, s: usize) -> (i32, i32, usize) {
        let (g, i) = self.site(s);
        ((g.city.x[i] / SITE_M).floor() as i32, (g.city.y[i] / SITE_M).floor() as i32, self.zones[self.cell_zone[s]].place)
    }
    /// The first site in a 600 m square (x, y) of a place.
    pub(super) fn site_at(&self, key: (i32, i32, usize)) -> Option<usize> {
        let v = &self.site_key.0;
        let i = v.partition_point(|&s| self.site_key_of(s as usize) < key);
        v.get(i).map(|&s| s as usize).filter(|&s| self.site_key_of(s) == key)
    }
    /// The part `f` of site `s`'s share of its zone's arriving longer trips, `share` being that part by people plus
    /// twice the jobs: the zone's `hotel` part goes by hotel rooms instead.
    #[inline]
    pub(super) fn arriving(&self, s: usize, share: f64, f: f64) -> f64 {
        let x = self.zones[self.cell_zone[s]].hotel;
        if x <= 0. {
            return share;
        }
        let rooms = self.hotels.binary_search_by_key(&(s as u32), |h| h.0).map_or(0., |i| self.hotels[i].1 as f64);
        (1. - x) * share + x * f * rooms
    }
    /// The part `f` of site `s`'s shares of its zone.
    pub(super) fn square_shares(&self, s: usize, f: f64) -> Shares {
        let zz = &self.zones[self.cell_zone[s]];
        let (g, i) = self.site(s);
        let (pop, attr) = (g.city.pop[i], g.city.jobs[i]);
        let visits = f * attr as f64 / zz.w_attr.max(1e-12);
        Shares {
            people: f * pop as f64 / zz.pop.max(1e-12),
            visits,
            jobs: if zz.jobs > 0. { f * ((attr - pop) as f64 / 2.).max(0.) / zz.jobs } else { 0. },
            arriving: self.arriving(s, visits, f),
        }
    }
    /// T-1204: the corridors' figures (`Corridors`): each corridor's longer trips a day (as
    /// `place_eachway` gives them, its pair factors worked out here rather than kept), the
    /// commutes on it from the rows (`commute_rows`, by place) or else from the composition's.
    pub(super) fn corridors_of(&self, commute_rows: Option<&[Vec<(u32, f64)>]>) -> Corridors {
        let (commute, commuters) = self.corridor_commutes(commute_rows);
        let (table, daily, pairs) = self.corridor_table();
        Corridors { id: next_corridors_id(), daily, table: table.into(), book: None, commute, commuters, place_pairs: pairs, rows: Default::default() }
    }
    /// The commutes on each corridor, both ways (corridor ascending), and the commuters: `corridors_of`'s.
    pub(super) fn corridor_commutes(&self, commute_rows: Option<&[Vec<(u32, f64)>]>) -> (Vec<(u32, f64)>, f64) {
        let np = self.places.len();
        let mut commute: BTreeMap<u32, f64> = BTreeMap::new();
        let mut commuters = 0.;
        match commute_rows {
            Some(rows) => {
                for (p, list) in rows.iter().enumerate() {
                    for &(j, n) in list {
                        if (j as usize) < np && n.is_finite() && n >= 0. {
                            *commute.entry(self.corridor(p, j as usize) as u32).or_insert(0.) += 2. * n;
                            commuters += n;
                        }
                    }
                }
            }
            None => {
                for &(h, w, n) in &self.commutes {
                    let c = self.corridor(self.zones[h as usize].place, self.gid_place[w as usize] as usize);
                    *commute.entry(c as u32).or_insert(0.) += 2. * n as f64;
                    commuters += n as f64;
                }
            }
        }
        (commute.into_iter().collect(), commuters)
    }
    /// Every corridor's longer trips (`Table`), their sum a day both ways and the directed place pairs with trips.
    pub(super) fn corridor_table(&self) -> (Table, f64, usize) {
        let np = self.places.len();
        // (corridor order is this loop's order, so the lists come sorted; sized for every pair of places
        // with zones, nearly all of which have trips, so they never grow by doubling)
        let has = self.places.iter().filter(|p| p.has).count();
        let mut at = vec![0u64; (np * (np + 1) / 2).div_ceil(64)];
        let mut ct: Vec<f32> = Vec::with_capacity(has * (has + 1) / 2);
        let mut daily = 0f64;
        let mut pairs = 0usize;
        for i in 0..np {
            if !self.places[i].has {
                continue;
            }
            for j in i..np {
                if !self.places[j].has {
                    continue;
                }
                let t = self.corridor_eachway(i, j);
                if t > 0. {
                    let c = tri(np, i, j);
                    at[c / 64] |= 1 << (c % 64);
                    ct.push((2. * t) as f32);
                    daily += 2. * t;
                    pairs += if i == j { 1 } else { 2 };
                }
            }
        }
        ct.shrink_to_fit();
        (Table { has_trips: at, trips: ct, rank: Default::default() }, daily, pairs)
    }
    /// T-4199: every corridor's longer trips, worked out now if the corridors came from the market's
    /// corridor file.
    pub(super) fn table(&self) -> &Table {
        self.cw.table.get_or_init(|| self.corridor_table().0)
    }
    /// T-4199: corridor `c` (places `a` <= `b`)'s longer trips a day as `Table::trips_of` gives them,
    /// from the table if it is made, else worked out alone (the same bits).
    pub(super) fn trips_at(&self, c: usize, a: usize, b: usize) -> f64 {
        match self.cw.table.get() {
            Some(t) => t.trips_of(c),
            None => self.trips_alone(a, b),
        }
    }
    /// Corridor (a <= b)'s longer trips a day both ways, worked out alone as `corridor_table` does.
    pub(super) fn trips_alone(&self, a: usize, b: usize) -> f64 {
        if !self.places[a].has || !self.places[b].has {
            return 0.;
        }
        let t = self.corridor_eachway(a, b);
        if t > 0. { (2. * t) as f32 as f64 } else { 0. }
    }
    /// Each open place's run of zones (zones are laid out place by place): (place, first, end).
    pub(super) fn place_spans(&self) -> Vec<(usize, usize, usize)> {
        let mut spans: Vec<(usize, usize, usize)> = vec![];
        for (z, zz) in self.zones.iter().enumerate() {
            match spans.last_mut() {
                Some(s) if s.0 == zz.place => s.2 = z + 1,
                _ => spans.push((zz.place, z, z + 1)),
            }
        }
        spans
    }
    /// Every global zone's position (x, y in the output frame) and place: open ones their own,
    /// others their place's centre.
    pub(super) fn write_zone_xy(&self, out: &mut [f64]) {
        for g in 0..self.n_gid {
            out[3 * g..3 * g + 3].copy_from_slice(&self.gid_xy(g));
        }
    }
    /// `write_zone_xy` of one global zone.
    pub(super) fn gid_xy(&self, g: usize) -> [f64; 3] {
        let c = self.comp_of_gid[g];
        let (x, y) = if c != u32::MAX {
            let z = &self.zones[c as usize];
            (z.x, z.y)
        } else {
            let p = &self.places[self.gid_place[g] as usize];
            (p.x, p.y)
        };
        [x as f64, y as f64, self.gid_place[g] as f64]
    }
    /// Zone `z`'s pairs with every other open zone, partner ascending: `on_zone(b, trips, residents, holidays, kept)`, `holidays`
    /// the share of the trips from `z` and of those to it (`holiday_parts`), for each
    /// pair at or over `min_trips` (`kept = true`) and each far-place pair under it (`lumped`, `kept = false`), and
    /// `on_lump(place, trips)` once per far open place with lumped pairs. Far places share one distance and curve
    /// evaluation across all their zones (`eachway_with`).
    pub(super) fn zone_row_each(&self, z: usize, mut on_zone: impl FnMut(usize, f64, f64, [f64; 2], bool), mut on_lump: impl FnMut(usize, f64)) {
        let (a, min) = (&self.zones[z], self.rule.min_trips);
        let nz = self.zones.len();
        let mut b = 0;
        while b < nz {
            let p = self.zones[b].place;
            let lo = b;
            while b < nz && self.zones[b].place == p {
                b += 1;
            }
            let r = self.pr(a.place, p);
            if r.near {
                for i in lo..b {
                    if i == z {
                        continue;
                    }
                    let (t, res) = self.eachway_split(a, &self.zones[i]);
                    if t >= min {
                        on_zone(i, t, res, self.holiday_parts(PairEnd::Zone(a), PairEnd::Zone(&self.zones[i])).0, true);
                    }
                }
            } else {
                let bk = self.pr(p, a.place);
                let d = r.km;
                let (gc, tc) = (self.rule.ground(d), self.rule.tail(d));
                let (bg_ab, bt_ab) = (r.bg, r.bt);
                let (bg_ba, bt_ba) = (bk.bg, bk.bt);
                if (gc == 0. && tc == 0.) || (bg_ab == 0. && bt_ab == 0. && bg_ba == 0. && bt_ba == 0.) {
                    continue;
                }
                let abroad = self.abroad(a.place, p);
                let (here, here_x) = self.end_rates(PairEnd::Zone(a), abroad);
                let ab_g = if here.g > 0. { bg_ab * here.g * gc } else { 0. };
                let ab_t = if here.t > 0. { bt_ab * here.t * tc } else { 0. };
                let mut lump = 0.;
                for i in lo..b {
                    if i == z {
                        continue;
                    }
                    let (there, there_x) = self.end_rates(PairEnd::Zone(&self.zones[i]), abroad);
                    let ab = ab_g * there.a + ab_t * there.ta;
                    let ba_g = if there.g > 0. { bg_ba * there.g * gc } else { 0. };
                    let ba_t = if there.t > 0. { bt_ba * there.t * tc } else { 0. };
                    let ba = ba_g * here.a + ba_t * here.ta;
                    let t = (ab + ba) * 0.5;
                    if t >= min || t > 0. {
                        let hol = [holiday_share(abroad, ab, ab_g * there_x.a + ab_t * there_x.ta), holiday_share(abroad, ba, ba_g * here_x.a + ba_t * here_x.ta)];
                        on_zone(i, t, share_of(ab, ba), hol, t >= min);
                        if t < min {
                            lump += t;
                        }
                    }
                }
                if lump > 0. {
                    on_lump(p, lump);
                }
            }
        }
    }
    /// Zone `z`'s pairs with every other open zone (the zone, trips each way, `residents`, each way's holiday share),
    /// partner ascending; then
    /// (T-4759) per far place its zone pairs under `min_trips` (`lumped`) added up, one figure a place as the zones run
    /// by place; `each` is also given each such pair (the same four) for the far zone bubbles.
    #[inline(never)]
    pub(super) fn zone_row(&self, z: usize, mut each: impl FnMut(usize, f64, f64, [f64; 2])) -> (Vec<(usize, f64, f64, [f64; 2])>, Vec<(usize, f64)>) {
        let (mut out, mut lumps) = (vec![], vec![]);
        self.zone_row_each(
            z,
            |b, t, res, hol, kept| {
                if kept {
                    out.push((b, t, res, hol));
                } else {
                    each(b, t, res, hol);
                }
            },
            |p, t| lumps.push((p, t)),
        );
        (out, lumps)
    }
    /// Trip rules from `market` to each closed place in `closed`, worked out once per selection without `pair_mode_rule`
    /// (`zone_place_eachway` uses only the trip rule).
    pub(super) fn closed_places(&self, market: usize, closed: &[usize]) -> Vec<ClosedPlace> {
        let mut out = Vec::with_capacity(closed.len());
        for &p in closed {
            let r = pair_trip_rule(&self.places, &self.rule, &self.borders, self.ground, market, p);
            if r.near {
                let ew = self.near.get(&(market.min(p) as u32, market.max(p) as u32)).copied().unwrap_or(0.);
                if ew > 0. {
                    out.push(ClosedPlace::Near { p, ew });
                }
            } else {
                let (gc, tc) = (self.rule.ground(r.km), self.rule.tail(r.km));
                if gc == 0. && tc == 0. {
                    continue;
                }
                let bk = pair_trip_rule(&self.places, &self.rule, &self.borders, self.ground, p, market);
                let (bg_ab, bt_ab) = (r.bg, r.bt);
                let (bg_ba, bt_ba) = (bk.bg, bk.bt);
                if bg_ab == 0. && bt_ab == 0. && bg_ba == 0. && bt_ba == 0. {
                    continue;
                }
                out.push(ClosedPlace::Far { p, bg_ab, bt_ab, bg_ba, bt_ba, gc, tc });
            }
        }
        out
    }
}

/// Precomputed trip rule from a selection's place to one closed place (`Market::closed_places`).
pub(super) enum ClosedPlace {
    Near { p: usize, ew: f64 },
    Far { p: usize, bg_ab: f64, bt_ab: f64, bg_ba: f64, bt_ba: f64, gc: f64, tc: f64 },
}
impl ClosedPlace {
    /// Same figure as `Market::zone_place_eachway(z, p)` for a zone `z` of the selection's place, with
    /// `Market::place_residents` and each way's holiday share (`Market::holiday_parts`).
    #[inline(always)]
    pub(super) fn eachway(&self, m: &Market, z: &Zone) -> (usize, f64, f64, [f64; 2]) {
        match *self {
            ClosedPlace::Near { p, ew } => (p, ew * m.place_share(z), m.place_residents(z, p), m.holiday_parts(PairEnd::Zone(z), PairEnd::Place(p)).0),
            ClosedPlace::Far { p, bg_ab, bt_ab, bg_ba, bt_ba, gc, tc } => {
                let abroad = m.abroad(z.place, p);
                let ((z, z_x), (q, q_x)) = (m.end_rates(PairEnd::Zone(z), abroad), m.end_rates(PairEnd::Place(p), abroad));
                let (ab, out) = Market::holiday_way(abroad, (bg_ab, bt_ab), &z, (&q, &q_x), (gc, tc));
                let (ba, home) = Market::holiday_way(abroad, (bg_ba, bt_ba), &q, (&z, &z_x), (gc, tc));
                (p, (ab + ba) * 0.5, share_of(ab, ba), [out, home])
            }
        }
    }
}

/// What some squares hold of their zone's trips: of its people, of the outings coming to it (by people plus twice
/// the jobs), of its jobs and of the longer trips arriving (`Market::arriving`). Each kind of trip goes by two of
/// them: at the end its people live, and at the other end.
#[derive(Clone, Copy, Default)]
pub(super) struct Shares {
    pub(super) people: f64,
    pub(super) visits: f64,
    pub(super) jobs: f64,
    pub(super) arriving: f64,
}
impl Shares {
    pub(super) fn plus(self, o: Shares) -> Shares {
        Shares { people: self.people + o.people, visits: self.visits + o.visits, jobs: self.jobs + o.jobs, arriving: self.arriving + o.arriving }
    }
    pub(super) fn any(&self) -> bool {
        [self.people, self.visits, self.jobs, self.arriving].iter().any(|&w| w > 0.)
    }
    pub(super) fn longer(&self) -> [f64; 2] {
        [self.people, self.arriving]
    }
    pub(super) fn commutes(&self) -> [f64; 2] {
        [self.people, self.jobs]
    }
    pub(super) fn outings(&self) -> [f64; 2] {
        [self.people, self.visits]
    }
}

/// One end of a pair: a zone, or a place as a whole.
#[derive(Clone, Copy)]
pub(super) enum PairEnd<'a> {
    Zone(&'a Zone),
    Place(usize),
}
impl PairEnd<'_> {
    fn place(&self) -> usize {
        match *self {
            PairEnd::Zone(z) => z.place,
            PairEnd::Place(p) => p,
        }
    }
}

/// The holiday share of `whole` trips one way, `extra` of them drawn by the destination's holiday extra;
/// `HOLIDAY_B` with no trips.
#[inline(always)]
pub(super) fn holiday_share(abroad: bool, whole: f64, extra: f64) -> f64 {
    let b = HOLIDAY_B[abroad as usize];
    if whole > 0. { b + (1. - b) * (extra / whole) } else { b }
}

/// The parts of a pair's trips at a selection's starting and ending ends, `res` being `Market::residents`.
#[inline(always)]
pub(super) fn end_shares(res: f64) -> [f64; 2] {
    [res, 1. - res]
}

/// `a`'s share of the two, half with neither.
#[inline(always)]
fn share_of(a: f64, b: f64) -> f64 {
    if a + b > 0. { a / (a + b) } else { 0.5 }
}
