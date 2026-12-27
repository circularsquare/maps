//! T-866: the trip explorer between zones. The longer trips between a selection of local cells
//! and a far place (or one of its 6 km zones), as the market chooses them in one solved period:
//! each 6 km zone pair's choice computed with `IntercityApi::demand`'s expressions (the zones'
//! access lists, the station pairs' logsum, the logit against the pair's car or plane), every
//! solvable pair whether the sampled solve carries it or not (T-780), added up by the pair's trips;
//! then the station pairs and the routes the rail riders take through the period's strategies
//! (`trip::routes`). Nothing here changes any state.

use super::market::PairEnd;
use super::*;
use crate::demand::trip::routes;

/// Numbers in the answer's head and per station pair (`IntercityApi::market_trip`); a leg is
/// `trip::LEG_LEN` numbers.
pub const MT_HEAD: usize = 30;
#[allow(dead_code)]
pub const MT_PAIR_LEN: usize = 7;
/// Station pairs under this share of the rail riders are not walked for routes, and routes under
/// it are left out (as `trip.rs`).
const PAIR_MIN: f64 = 0.005;
const ROUTE_MIN: f32 = 0.005;
const MAX_ROUTES: usize = 8;
const MAX_PAIRS: usize = 40;

/// Why rail is not offered (head slot 14).
const OK: f64 = 0.;
const FAR_NOT_OPEN: f64 = 1.;
const NO_RAIL: f64 = 2.;
const NOT_MATCHED: f64 = 3.;
/// T-3632: lines join the two ends' stations, but none runs a train between them this period
const NO_TRAIN: f64 = 4.;
/// T-3632: no road or flight joins the two places, so their pairs are never solved (only with
/// T-2216's rule off in a test)
const NO_ALT: f64 = 5.;

/// Under this share of its pair's riders a route is not walked when no pair gave one at the usual
/// bars (T-3724).
const ROUTE_FLOOR: f32 = 1e-4;

/// The routes listed, biggest first, as (pair index, share of the rail riders, legs): every route
/// of the pairs from the biggest down to `PAIR_MIN` carrying `ROUTE_MIN` of the riders, at most
/// `MAX_ROUTES`; and always one while any rail rides (T-1500: riders spread thin over many station
/// pairs, big networks at both ends). The bar `ROUTE_MIN / share` turns away every route of a pair
/// a little over `PAIR_MIN` whose riders split (T-3724), so with none gathered the pairs are walked
/// again in order at `ROUTE_FLOOR` and the first one's biggest route kept. `shares`:
/// each pair's share of the rail riders, biggest first; `walk(pair, min)` its routes carrying
/// `min` of the pair's riders, biggest first.
pub(crate) fn pick_routes<L>(shares: &[f32], mut walk: impl FnMut(usize, f32) -> Vec<(f32, L)>) -> Vec<(usize, f32, L)> {
    let mut all: Vec<(usize, f32, L)> = vec![];
    for (pi, &share) in shares.iter().enumerate() {
        if pi > 0 && (share as f64) < PAIR_MIN {
            break;
        }
        let min = if (share as f64) < PAIR_MIN { ROUTE_MIN } else { ROUTE_MIN / share };
        for (rs, legs) in walk(pi, min) {
            all.push((pi, rs * share, legs));
        }
    }
    if all.is_empty() {
        for (pi, &share) in shares.iter().enumerate() {
            if let Some((rs, legs)) = walk(pi, ROUTE_FLOOR).into_iter().next() {
                all.push((pi, rs * share, legs));
                break;
            }
        }
    }
    all.sort_by(|x, y| y.1.total_cmp(&x.1));
    let kept = all.iter().take_while(|r| r.1 >= ROUTE_MIN).count().clamp(1, MAX_ROUTES);
    all.truncate(kept);
    all
}

/// T-5906: what a trip lists where a path exists and nobody rides: the route riders would favour most, of
/// `pick_routes`' (the station pairs weighted as if they rode), at share 0.
pub(crate) fn unridden<L>(routes: Vec<(usize, f32, L)>) -> Vec<(usize, f32, L)> {
    routes.into_iter().take(1).map(|(pair, _, legs)| (pair, 0., legs)).collect()
}

impl IntercityApi {
    /// The selection's zone weights (`selection`'s): by people (`dir` 0) or attraction (1).
    fn trip_weights(&self, market: u32, xy: &[f32], share: &[f32], dir: u32) -> Vec<f64> {
        let m = &self.m;
        let mut w = vec![0f64; m.zones.len()];
        if xy.len() != 2 * share.len() || market as usize >= m.places.len() {
            return w;
        }
        for (i, &f) in share.iter().enumerate() {
            let key = ((xy[2 * i] / SITE_M).floor() as i32, (xy[2 * i + 1] / SITE_M).floor() as i32, market as usize);
            let Some(c) = m.site_at(key) else { continue };
            let f = (f as f64).clamp(0., 1.);
            let z = m.cell_zone[c];
            let (g, ci) = m.site(c);
            let zz = &m.zones[z];
            w[z] += if dir == 0 { f * g.city.pop[ci] as f64 / zz.pop.max(1e-12) } else { f * g.city.jobs[ci] as f64 / zz.w_attr.max(1e-12) };
        }
        w
    }

    /// T-880: the selection's zone weights for the commutes between zones, as `selection`'s: by
    /// people (`dir` 0), or by the jobs over the people (1).
    fn commute_weights(&self, market: u32, xy: &[f32], share: &[f32], dir: u32) -> Vec<f64> {
        if dir == 0 {
            return self.trip_weights(market, xy, share, 0);
        }
        let m = &self.m;
        let mut w = vec![0f64; m.zones.len()];
        if xy.len() != 2 * share.len() || market as usize >= m.places.len() {
            return w;
        }
        for (i, &f) in share.iter().enumerate() {
            let key = ((xy[2 * i] / SITE_M).floor() as i32, (xy[2 * i + 1] / SITE_M).floor() as i32, market as usize);
            let Some(c) = m.site_at(key) else { continue };
            let z = m.cell_zone[c];
            let (g, ci) = m.site(c);
            let zz = &m.zones[z];
            if zz.jobs > 0. {
                w[z] += (f as f64).clamp(0., 1.) * ((g.city.jobs[ci] - g.city.pop[ci]) as f64 / 2.).max(0.) / zz.jobs;
            }
        }
        w
    }

    /// The zones of place `place`, or only its 6 km zone `gid` (global id; -1 the whole place).
    fn zones_of(&self, place: u32, gid: i32) -> Vec<usize> {
        let m = &self.m;
        if gid >= 0 {
            m.comp_of_gid.get(gid as usize).filter(|&&c| c != u32::MAX).map(|&c| vec![c as usize]).unwrap_or_default()
        } else {
            (0..m.zones.len()).filter(|&z| m.zones[z].place == place as usize).collect()
        }
    }
}

#[wasm_bindgen]
impl IntercityApi {
    /// T-885: `market_trip` between two places of the market, or 6 km zones of them (global ids;
    /// -1 the whole place), every zone of the near end counted whole: the trips from `near` to
    /// `far` (`dir` 0) or from `far` to `near` (1). The same answer, but the everyday outings
    /// are those between the two in both directions.
    pub fn market_trip_between(&self, q: usize, day: u32, near: u32, near_gid: i32, dir: u32, far: u32, far_gid: i32) -> Vec<f64> {
        let mut w = vec![0f64; self.m.zones.len()];
        for z in self.zones_of(near, near_gid) {
            w[z] = 1.;
        }
        self.market_trip_w(q, day, w.clone(), w, near, dir, far, far_gid, true)
    }

    /// The trip explorer between zones (T-866) in solved period `q` on kind of day `day`: the
    /// longer trips of a selection (`xy`, `share`: 600 m squares of place `market`, as
    /// `selection_flows`) starting there (`dir` 0) or ending there (1), with far place `far`, or
    /// only its 6 km zone `far_gid` (global id; -1 the whole place). Packed, f64:
    ///
    /// `MT_HEAD` numbers: status (1 answered, 0 period not solved here), the period's crowding
    /// round; the period's trips, rail, plane and car trips; rail's perceived cost (the pairs'
    /// logsums, trip weighted over the pairs rail can serve; -1 none); the car's perceived minutes
    /// (trip weighted, money at the travellers' mean weight, `Place::trip_w`; -1 no car); the zone
    /// pairs' mean distance, km; the base fare (perceived
    /// minutes) and perceived minutes per dollar; station pairs, routes; the rail riders' share on
    /// routes not listed; why rail is not offered (0 offered, 1 the far place is not open here, 2
    /// no zone pair rail can serve, 3 no square matched a site, 4 the ends' stations are on one
    /// network but no path joins them this period, 5 no car or plane joins the two places, so the
    /// pairs are never solved (only in a test with T-2216's rule off); the app's worker adds 6 and 7,
    /// `trip.ts`); the share of the trips on pairs
    /// rail can serve; the reference mode's perceived minutes (the car's, or the plane's where no
    /// car goes), trip weighted; zone pairs counted; then (T-1229) the everyday outings across a
    /// zone line between the two ends, as the pairs choose them: legs a day, rail legs and walking
    /// legs (the rest go by car); then (T-880) the commutes between zones with homes at the
    /// commuting end and work at the other, as `selection` counts them: legs a day and rail legs
    /// (the rest drive); then (T-1902) the modes but rail as rail's choice weighs them together
    /// (the reference less ln(rest) over the scale), trip weighted over the same pairs and income
    /// groups as rail's cost (-1 none); then (T-4742) the car's real minutes on the road and its road km, each zone
    /// pair's own detour included, trip weighted (-1 no car); then (T-5906) the commutes' and the outings' legs with no
    /// way to go (`everyday_apart`, not by rail); then the holiday share of the longer trips counted
    /// (`Market::holiday_parts`, theirs this way, or both ways' between two places; where a place has no zones here,
    /// the two places' from their rows; else -1 with none). The trips, rail, plane and car above are the longer trips alone; so
    /// are the station pairs and routes while any longer trip goes by rail, else they carry the
    /// commutes' and everyday outings' rail riders (T-3374). Where nobody rides and a path exists, the station pairs
    /// are weighted by every kind's trips and one route is listed, at share 0 (T-5906, `unridden`).
    ///
    /// Then per station pair, most rail riders first, `MT_PAIR_LEN` numbers: a route node at the
    /// access station and at the egress one (-1 none), the perceived minutes to the first and from
    /// the second (their access weights' mean cost), the station-to-station strategy cost
    /// (perceived, the base fare not included), the pair's share of the rail riders, 0.
    ///
    /// Then per route, biggest first, as `DemandApi::trip`'s: its station pair's index, its share
    /// of the rail riders, its legs, and `trip::LEG_LEN` numbers a leg.
    pub fn market_trip(&self, q: usize, day: u32, market: u32, xy: &[f32], share: &[f32], dir: u32, far: u32, far_gid: i32) -> Vec<f64> {
        let w = self.trip_weights(market, xy, share, dir);
        let wc = self.commute_weights(market, xy, share, dir);
        self.market_trip_w(q, day, w, wc, market, dir, far, far_gid, false)
    }
}

impl IntercityApi {
    /// The head's distance (slot 8), car minutes (7) and reference minutes (17) between two places
    /// from their rows alone, centre to centre; left as they are where either has no row.
    fn head_from_rows(&self, h: &mut [f64], near: u32, far: u32, dir: u32) {
        let (m, a, b) = (&self.m, near as usize, far as usize);
        if a == b || a >= m.places.len() || b >= m.places.len() || !m.places[a].has || !m.places[b].has {
            return;
        }
        let r = m.pr(a, b);
        h[8] = r.km;
        h[29] = m.holiday_parts(PairEnd::Place(a), PairEnd::Place(b)).1;
        h[17] = r.refm(&m.places[a], &m.places[b]) as f64;
        if r.car {
            let (from, to) = if dir == 0 { (a, b) } else { (b, a) };
            h[7] = r.car_cost(r.km as f32, m.places[to].park as f32).at(m.places[from].trip_w()) as f64;
            h[25] = (drive_min(r.km as f32) * r.rt) as f64;
            h[26] = r.km * (ROAD_DETOUR * r.rk) as f64;
        }
    }

    /// `market_trip` for near zone weights `w` of place `near_place`, and `wc` for the commutes.
    /// The longer trips are the same each way; the everyday outings and commutes are those of
    /// `dir` (homes at the near end for 0, activities or work there for 1), or with `both` of both.
    fn market_trip_w(&self, q: usize, day: u32, w: Vec<f64>, wc: Vec<f64>, near_place: u32, dir: u32, far: u32, far_gid: i32, both: bool) -> Vec<f64> {
        let mut h = vec![0f64; MT_HEAD];
        let Some(per) = self.per(q) else { return h };
        h[0] = 1.;
        h[1] = per.round as f64;
        let (g, p) = (&per.g, &per.p);
        h[9] = p.fare_min as f64;
        h[10] = p.fare_w as f64;
        h[6] = -1.;
        h[7] = -1.;
        h[24] = -1.;
        h[25] = -1.;
        h[26] = -1.;
        h[29] = -1.;
        let m = &self.m;
        let near: Vec<usize> = (0..w.len()).filter(|&z| w[z] > 0.).collect();
        let fars = self.zones_of(far, far_gid);
        if near.is_empty() || fars.is_empty() {
            // T-991: a place with no zones here still has its row: the distance and the car's
            // minutes are known, the train's are not
            self.head_from_rows(&mut h, near_place, far, dir);
            let closed = |p: u32| !self.m.zones.iter().any(|z| z.place == p as usize);
            h[14] = if fars.is_empty() || closed(near_place) { FAR_NOT_OPEN } else { NOT_MATCHED };
            return h;
        }
        // T-1229: the everyday outings across a zone line between the two ends: the pairs whose
        // home zone (`dir` 0) or activity zone (1) is a near zone and the other end a far zone
        let mut is_far = vec![false; m.zones.len()];
        for &b in &fars {
            is_far[b] = true;
        }
        let mut e_hits: Vec<(usize, f64)> = vec![];
        for end in if both { 0..2 } else { dir..dir + 1 } {
            let (off, items) = if end == 0 { &m.e_home } else { &m.e_act };
            for &z in &near {
                for &i in &items[off[z] as usize..off[z + 1] as usize] {
                    let pair = &m.everyday[i as usize];
                    let other = if end == 0 { m.comp_of_gid[pair.a as usize] as usize } else { pair.h as usize };
                    if other < is_far.len() && is_far[other] {
                        e_hits.push((i as usize, w[z]));
                    }
                }
            }
        }
        // T-880: the commutes between zones with home (`dir` 0) or work (1) in a near zone and the
        // other end in a far zone, by the near zone's commute weight
        let mut c_hits: Vec<(usize, f64)> = vec![];
        for end in if both { 0..2 } else { dir..dir + 1 } {
            let (off, items) = if end == 0 { &m.c_home } else { &m.c_work };
            for z in (0..wc.len().min(m.zones.len())).filter(|&z| wc[z] > 0.) {
                for &c in &items[off[z] as usize..off[z + 1] as usize] {
                    let (h, wg, _) = m.commutes[c as usize];
                    let other = if end == 0 { m.comp_of_gid[wg as usize] as usize } else { h as usize };
                    if other < is_far.len() && is_far[other] {
                        c_hits.push((c as usize, wc[z]));
                    }
                }
            }
        }
        // strategies towards the egress stations of the pairs' destinations
        let s = g.n_st;
        let mut want = vec![false; s];
        for &(c, _) in &c_hits {
            if self.cpair_of(c) != u32::MAX {
                for &(st, _) in &self.access_cw[m.comp_of_gid[m.commutes[c].1 as usize] as usize] {
                    want[st] = true;
                }
            }
        }
        for &z in if dir == 0 { &fars } else { &near } {
            for &(st, _) in &self.access_work[z] {
                want[st] = true;
            }
        }
        for &(i, _) in &e_hits {
            let ei = self.epair_of(i);
            if ei != u32::MAX {
                for &(st, _) in &self.access_ew[self.epair_zones(&self.epairs[ei as usize]).1] {
                    want[st] = true;
                }
            }
        }
        let sk = skims_for(g, p, &want);
        let re = sk.entry_r();
        let km = self.pair_km(g, &want, |dst| (sk.slot[dst] != u32::MAX).then(|| sk.strategy(sk.slot[dst] as usize)));
        let fx = self.fare_x(p, &km);
        let sh = share_out(day as usize, LONGER, q) as f64;
        let (mut all, mut rail, mut air, mut car) = (0f64, 0f64, 0f64, 0f64);
        let (mut rc, mut rc_w, mut cc, mut cc_w, mut ref_c, mut km, mut served, mut n) = (0f64, 0f64, 0f64, 0f64, 0f64, 0f64, 0f64, 0f64);
        let (mut drive_m, mut road_km) = (0f64, 0f64);
        let mut holidays = 0f64;
        // (access, egress) -> rail trips, rail trips x access minutes, x egress minutes: the longer
        // trips' in `by`, the commutes' and everyday outings' in `by_o`; and every kind's trips where
        // none of them ride in `by_idle`, listed only when nobody rides at all
        let mut by: HashMap<(u32, u32), (f64, f64, f64)> = HashMap::new();
        let mut by_o: HashMap<(u32, u32), (f64, f64, f64)> = HashMap::new();
        let mut by_idle: HashMap<(u32, u32), (f64, f64, f64)> = HashMap::new();
        let mut terms: Vec<(u32, u32, f64)> = vec![];
        let mut fares: Vec<f32> = vec![];
        let beta = p.beta as f64;
        let mut oc = 0f64;
        // T-3632: why no rail, for the answer with none: some pair with no car or plane, some
        // pair joined by lines with no path this period
        let (mut no_alt, mut no_train) = (false, false);
        // one zone pair's longer trips `t` (a ordered from, bb to), `d` km apart on its rule `r` and its car's
        // ratios and parking; rail only where `try_rail`
        let mut tally = |a: usize, bb: usize, t: f64, r: PairRule, d: f32, (rt, rk): (f32, f32), park: f32, try_rail: bool| {
            let (from, to) = (&m.places[m.zones[a].place], &m.places[m.zones[bb].place]);
            let split = r.split_car(from, to);
            let car_cost = r.zone_car(d, park, (rt, rk));
            // T-1431: each income group of the place the trip starts from, as the pass
            // (T-1520: one logsum at the groups' mean)
            let gs = from.groups();
            let fm: f32 = gs.iter().map(|g| g.0 * g.1).sum();
            // the reference for a rider of average income, as the place pair's rule; the car's
            // minutes at the travellers' mean weight on money (T-1902: what the choice weighs)
            all += t;
            km += t * d as f64;
            ref_c += t * r.alt(car_cost, split, from.w()).drive as f64;
            if r.car {
                cc += t * car_cost.at(from.w() * fm) as f64;
                cc_w += t;
                drive_m += t * (drive_min(d) * rt) as f64;
                road_km += t * (d * ROAD_DETOUR * rk) as f64;
            }
            let solvable = try_rail && self.solvable(a, bb);
            let mut offered = false;
            let th0 = p.band_unsoftened(self.base.band_of_d2(d * d * 1e6));
            let (ra, rb) = (&self.access[a], &self.access_work[bb]);
            let mix = solvable.then(|| rail_mix_x(&re, s, p.fare_min, ra, rb, p.beta, p.soften(th0, r.alt(car_cost, split, from.w() * fm).car), fx.as_ref(), self.fare_d(a, fm), &mut terms, &mut fares));
            for &(share, f) in gs {
                let tg = t * share as f64;
                let alt = r.alt(car_cost, split, from.w() * f);
                let mut frac = 0f64;
                if let Some(mix) = mix {
                    let (rail_c, sum) = (mix.at(self.fare_d(a, f), p.soften(th0, alt.car)), mix.sum);
                    if sum > 0. {
                        frac = r.rail_share(&alt, rail_c, p);
                        offered = true;
                        rc += tg * rail_c as f64;
                        rc_w += tg;
                        oc += tg * alt.others();
                        let (n, by) = if frac > 0. { (tg * frac, &mut by) } else { (tg, &mut by_idle) };
                        let cost = |list: &[(usize, f32)], st: u32| list.iter().find(|e| e.0 == st as usize).map_or(0., |e| -(e.1.max(1e-30) as f64).ln() / beta);
                        for &(sa, sb, v) in &terms {
                            let x = n * v / sum;
                            let e = by.entry((sa, sb)).or_default();
                            e.0 += x;
                            e.1 += x * cost(ra, sa);
                            e.2 += x * cost(rb, sb);
                        }
                    }
                }
                rail += tg * frac;
                let rest = tg * (1. - frac);
                air += rest * alt.air as f64;
                car += rest * if r.car { 1. - alt.air as f64 } else { 0. };
            }
            if offered {
                served += t;
            } else if mix.is_some_and(|x| x.sum <= 0.) {
                no_train = true;
            }
        };
        for &z in &near {
            // T-4720: a far place pair's zone pairs under `min_trips` (`Market::lumped`) join as one lump with no
            // rail, on the places' rule at their distance
            let (mut lump, mut lump_at) = (0f64, None);
            for &b in &fars {
                if z == b {
                    continue;
                }
                let (a, bb) = if dir == 0 { (z, b) } else { (b, z) };
                let (za, zb) = (&m.zones[a], &m.zones[bb]);
                let trips = m.eachway(za, zb);
                let pr = m.pr(za.place, zb.place);
                if !pr.solved() {
                    no_alt = true;
                }
                // T-1373, T-1374, T-5958: a day's trips lean by their places and zones; a selection's
                // are those of the residents of the end they start at, as `selection` counts them
                let theirs = || if both { 1. } else { m.residents(za, zb) };
                let t = || w[z] * trips * theirs() * sh * m.day_weight(day as usize, 0, za, Some(zb), zb.place);
                let share = || {
                    let ([out, _], both_ways) = m.holiday_parts(PairEnd::Zone(za), PairEnd::Zone(zb));
                    if both { both_ways } else { out }
                };
                if trips < m.rule.min_trips {
                    if m.lumped(za, zb, trips) {
                        let t = t();
                        holidays += t * share();
                        lump += t;
                        lump_at.get_or_insert((a, bb));
                        n += 1.;
                    }
                    continue;
                }
                n += 1.;
                let (r, t) = (m.zone_rule(za, zb), t());
                holidays += t * share();
                tally(a, bb, t, r, m.zone_km(za, zb) as f32, m.zone_ratios(&r, za, zb), zb.park, true);
            }
            if let Some((a, bb)) = lump_at.filter(|_| lump > 0.) {
                let (i, j) = (m.zones[a].place, m.zones[bb].place);
                let r = m.pr(i, j);
                tally(a, bb, lump, r, r.km as f32, (r.rt, r.rk), m.places[j].park as f32, false);
            }
        }
        // T-1229: each everyday pair's legs this period, its rail legs from the solve's share and the
        // walkers rail leaves; its riders join the station pairs
        let pc = commute_params();
        let weigh = |list: &[(usize, f32)], st: u32| list.iter().find(|e| e.0 == st as usize).map_or(0., |e| -(e.1.max(1e-30) as f64).ln() / pc.beta as f64);
        // a commute's or outing's rail legs over the station pairs, as the pass spreads them; all its
        // legs where none go by rail
        let mut spread = |trip: &LineTrip, hz: usize, far: &[(usize, f32)], legs: f64, rail_legs: f64| {
            let (n, by) = if rail_legs > 0. { (rail_legs, &mut by_o) } else { (legs, &mut by_idle) };
            let home = if trip.ride { &self.access_c[hz] } else { &self.access_c_walk[hz] };
            let (_, sum) = rail_logsum_x(&sk.r, s, p.fare_min, home, far, pc.beta, trip.theta(&pc), self.fx_of(&fx, hz, 1.), &mut terms);
            if sum > 0. {
                for &(sa, sb, v) in &terms {
                    let x = n * v / sum;
                    let e = by.entry((sa, sb)).or_default();
                    e.0 += x;
                    e.1 += x * weigh(home, sa);
                    e.2 += x * weigh(far, sb);
                }
            }
        };
        let (mut e_all, mut e_rail, mut e_walk, mut e_none) = (0f64, 0f64, 0f64, 0f64);
        for &(i, wz) in &e_hits {
            let pair = &m.everyday[i];
            let k = pair.kind as usize;
            let purpose = everyday_purpose(k);
            let n = wz * pair.trips as f64;
            let legs = n * (share_out(day as usize, purpose, q) + share_ret(day as usize, purpose, q)) as f64;
            let ei = self.epair_of(i);
            let frac = if ei == u32::MAX { 0. } else { per.e_frac.get(ei as usize).copied().unwrap_or(0.) as f64 };
            let rail_legs = n * (OUTWARD[k][q] + RETURN[k][q]) as f64 * load_factor(day as usize, purpose, q) as f64 * frac;
            e_all += legs;
            e_rail += rail_legs;
            e_walk += pair.walk as f64 * (legs - rail_legs).max(0.);
            if m.everyday_apart(pair.h, pair.a) {
                e_none += (legs - rail_legs).max(0.);
            }
            if ei == u32::MAX {
                continue;
            }
            let ep = &self.epairs[ei as usize];
            let (hz, az) = self.epair_zones(ep);
            spread(&ep.trip, hz, &self.access_ew[az], legs, rail_legs);
        }
        // T-880: each commute's legs this period, its rail legs from the solve's share; its riders
        // join the station pairs, chosen home to work as the pass chooses them
        let legs_sh = (share_out(day as usize, WORK, q) + share_ret(day as usize, WORK, q)) as f64;
        let rail_sh = (TO_WORK[q] + TO_HOME[q]) as f64 * load_factor(day as usize, WORK, q) as f64;
        let (mut c_all, mut c_rail, mut c_none) = (0f64, 0f64, 0f64);
        for &(c, wz) in &c_hits {
            let (hz, wg, n) = m.commutes[c];
            let n = wz * n as f64;
            let legs = n * legs_sh;
            c_all += legs;
            let ci = self.cpair_of(c);
            let frac = if ci == u32::MAX { 0. } else { per.c_frac.get(ci as usize).copied().unwrap_or(0.) as f64 };
            let rail_legs = n * rail_sh * frac;
            c_rail += rail_legs;
            if m.everyday_apart(hz, wg) {
                c_none += (legs - rail_legs).max(0.);
            }
            if ci == u32::MAX {
                continue;
            }
            let wz = m.comp_of_gid[wg as usize] as usize;
            spread(&self.cpairs[ci as usize].trip, hz as usize, &self.access_cw[wz], legs, rail_legs);
        }
        h[19] = e_all;
        h[20] = e_rail;
        h[21] = e_walk;
        h[22] = c_all;
        h[23] = c_rail;
        h[27] = c_none;
        h[28] = e_none;
        // T-3374: the station pairs and routes are the longer trips' whenever any of them ride, as
        // the rows beside them (effective time, the car on the same trips) are; short commutes
        // across a zone line otherwise outnumber them and show as the cities' route. With no
        // longer trip by rail, every kind's; with nobody by rail, everyone's who has a path (T-5906).
        let rail_all = if rail > 0. {
            rail
        } else {
            for (k, v) in by_o {
                let e = by.entry(k).or_default();
                e.0 += v.0;
                e.1 += v.1;
                e.2 += v.2;
            }
            rail + e_rail + c_rail
        };
        h[2] = all;
        h[3] = rail;
        h[4] = air;
        h[5] = car;
        if rc_w > 0. {
            h[6] = rc / rc_w;
            h[24] = oc / rc_w;
        }
        if cc_w > 0. {
            h[7] = cc / cc_w;
            h[25] = drive_m / cc_w;
            h[26] = road_km / cc_w;
        }
        if all > 0. {
            h[8] = km / all;
            h[15] = served / all;
            h[17] = ref_c / all;
            h[29] = holidays / all;
        }
        h[18] = n;
        let rides = rail_all > 0.;
        let (by, of) = if rides { (by, rail_all) } else { let n = by_idle.values().map(|v| v.0).sum(); (by_idle, n) };
        let mut pairs: Vec<((u32, u32), (f64, f64, f64))> = by.into_iter().filter(|e| e.1 .0 > 0.).collect();
        if pairs.is_empty() {
            h[14] = if no_alt { NO_ALT } else if no_train { NO_TRAIN } else { NO_RAIL };
            h[13] = 1.;
            return h;
        }
        pairs.sort_by(|x, y| y.1 .0.total_cmp(&x.1 .0).then(x.0.cmp(&y.0)));
        pairs.truncate(MAX_PAIRS);
        let mut rep = vec![-1f64; s];
        for (r, &stn) in g.rn_station.iter().enumerate().rev() {
            rep[stn as usize] = r as f64;
        }
        let mut body = vec![];
        // T-4094: a merged group's stops by its centre (a market trip has no cells of its own)
        let fold = self.svc.as_ref().and_then(|v| v.fold.as_ref().map(|f| (f, v)));
        let centre = |st: u32| fold.map_or((0., 0.), |(_, v)| (v.st_x[st as usize], v.st_y[st as usize]));
        let real = |r: f64, st: u32| match fold {
            Some((f, _)) if r >= 0. => f.nearest(r as usize, centre(st).0, centre(st).1) as f64,
            _ => r,
        };
        for &((sa, sb), (x, xa, xb)) in &pairs {
            body.extend([real(rep[sa as usize], sa), real(rep[sb as usize], sb), xa / x, xb / x, sk.r[sa as usize * s + sb as usize] as f64, x / of, 0.]);
        }
        let shares: Vec<f32> = pairs.iter().map(|&(_, (x, _, _))| (x / of) as f32).collect();
        let mut all_routes = pick_routes(&shares, |pi, min| {
            let (sa, sb) = pairs[pi].0;
            routes(g, &sk, p, sa as usize, sb as usize, min)
        });
        if !rides {
            all_routes = unridden(all_routes);
        }
        if let Some((f, _)) = fold {
            for (pi, _, legs) in all_routes.iter_mut() {
                let (sa, sb) = pairs[*pi].0;
                f.map_legs(legs, centre(sa), centre(sb));
            }
        }
        h[11] = pairs.len() as f64;
        h[12] = all_routes.len() as f64;
        h[13] = if rides { (1. - all_routes.iter().map(|r| r.1 as f64).sum::<f64>()).max(0.) } else { 0. };
        h[14] = OK;
        let mut out = h;
        out.extend(body);
        for (pi, share, legs) in &all_routes {
            out.extend([*pi as f64, *share as f64, legs.len() as f64]);
            for l in legs {
                out.extend(l.numbers());
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A pair's riders split evenly over `n` routes; the routes carrying `min` of the pair returned.
    fn split(n: usize) -> impl FnMut(usize, f32) -> Vec<(f32, usize)> {
        move |pi, min| (0..n).map(|k| (1. / n as f32, 10 * pi + k)).filter(|r| r.0 >= min).collect()
    }

    /// T-3724: riders spread over many station pairs, the biggest a little over `PAIR_MIN` and split
    /// two ways (New York to Philadelphia, a player's save, evening): a route is still listed.
    #[test]
    fn rail_riders_always_list_a_route() {
        let thin = [0.0062f32, 0.0049, 0.004, 0.003];
        let r = pick_routes(&thin, split(2));
        assert_eq!(r.len(), 1, "{:?}", r.iter().map(|x| (x.0, x.1)).collect::<Vec<_>>());
        assert_eq!((r[0].0, r[0].2), (0, 0), "the biggest pair's biggest route");
        // a four-way split of a bigger pair, each route just under its bar
        assert_eq!(pick_routes(&[0.019f32, 0.004], split(4)).len(), 1);
        // the biggest pair yields nothing (its two ends one station): the next one's route
        let r = pick_routes(&thin, |pi, min| if pi == 0 { vec![] } else { split(2)(pi, min) });
        assert_eq!((r.len(), r[0].0), (1, 1));
        // no pair yields any: none
        assert!(pick_routes(&thin, |_, _| Vec::<(f32, usize)>::new()).is_empty());
        // riders on few pairs: every route over `ROUTE_MIN`, as before
        let r = pick_routes(&[0.7f32, 0.3], split(2));
        assert_eq!(r.iter().map(|x| x.2).collect::<Vec<_>>(), vec![0, 1, 10, 11]);
    }
}
