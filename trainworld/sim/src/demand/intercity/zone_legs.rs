use super::*;
use super::market::{holiday_share, PairEnd, Shares};
use super::selection::{RailView, LEGS_OF_LONG};

/// `zone_legs`' kinds, past the everyday ones: of the longer trips the holidays alone, or the rest alone
/// (neither or both: all of them).
pub(super) const LONG_HOLIDAYS: u32 = 1 << (2 + KIND_COUNT);
pub(super) const LONG_REST: u32 = LONG_HOLIDAYS << 1;
/// Of `whole` longer trips, `holidays` of them holidays, those `kinds` asks for.
fn long_part(kinds: u32, whole: f64, holidays: impl FnOnce() -> f64) -> f64 {
    match (kinds & LONG_HOLIDAYS != 0, kinds & LONG_REST != 0) {
        (true, false) => holidays(),
        (false, true) => whole - holidays(),
        _ => whole,
    }
}

impl IntercityApi {
    /// T-1229: everyday pair `i`'s legs in period `q` of a kind of day at weight `w`: legs, rail
    /// legs and walking legs. Without `share` (all modes) the walking legs are the pair's own with no
    /// rail; with it (the pair's by rail) the walking legs are the walkers rail takes, negative.
    fn e_legs(&self, i: usize, w: f64, day: usize, q: usize, share: Option<f64>) -> [f64; 3] {
        let pair = &self.m.everyday[i];
        let k = pair.kind as usize;
        let n = w * pair.trips as f64;
        let legs = n * (share_out(day, everyday_purpose(k), q) + share_ret(day, everyday_purpose(k), q)) as f64;
        match share {
            None => [legs, 0., legs * pair.walk as f64],
            Some(frac) => {
                let rail = n * (OUTWARD[k][q] + RETURN[k][q]) as f64 * load_factor(day, everyday_purpose(k), q) as f64 * frac;
                [legs, rail, -(rail * pair.walk as f64)]
            }
        }
    }
    /// T-3500: the airport trips across zone lines at points `xy` (market metres) of place
    /// `market`, at end `end` (0 the homes, 1 the airports), on a kind of day over the periods of
    /// `mask`: each point's zone's legs, rail legs and walking legs (as `selection_all` / `selection_rail`'s blocks: all
    /// modes without `rail`, its rail with it, its legs then zero) times the point's
    /// weight `w` over its zone's points'. Three numbers a point.
    #[allow(clippy::too_many_arguments)]
    fn airport_legs(&self, market: u32, end: u32, xy: &[f32], w: &[f32], day: u32, mask: u32, rail: Option<&RailView<'_>>) -> Vec<f64> {
        let m = &self.m;
        let (n, day) = (w.len(), day as usize);
        let mut out = vec![0.; 3 * n];
        if xy.len() != 2 * n || market as usize >= m.places.len() || end > 1 {
            return out;
        }
        let zone: Vec<Option<usize>> = (0..n)
            .map(|i| {
                let key = ((xy[2 * i] / SITE_M).floor() as i32, (xy[2 * i + 1] / SITE_M).floor() as i32, market as usize);
                m.site_at(key).map(|c| m.cell_zone[c]).filter(|_| w[i] > 0.)
            })
            .collect();
        let mut by: HashMap<usize, (f64, [f64; 3])> = HashMap::new();
        for (i, z) in zone.iter().enumerate() {
            if let Some(z) = z {
                by.entry(*z).or_default().0 += w[i] as f64;
            }
        }
        let (off, items) = if end == 0 { &m.e_home } else { &m.e_act };
        for (&z, (_, e)) in by.iter_mut() {
            for q in (0..PERIODS).filter(|&q| mask >> q & 1 == 1) {
                if rail.is_some_and(|v| v.periods[q].is_none()) {
                    continue;
                }
                for &i in &items[off[z] as usize..off[z + 1] as usize] {
                    if m.everyday[i as usize].kind as usize != E_AIRPORT {
                        continue;
                    }
                    let v = self.e_legs(i as usize, 1., day, q, rail.and_then(|v| Some(v.e_share(v.periods[q]?, i as usize))));
                    e[0] += v[0];
                    e[1] += v[1];
                    e[2] += v[2];
                }
            }
        }
        for (i, z) in zone.iter().enumerate() {
            let Some(z) = z else { continue };
            let (t, e) = by[z];
            let f = w[i] as f64 / t;
            out[3 * i] = if rail.is_some() { 0. } else { e[0] * f };
            out[3 * i + 1] = e[1] * f;
            out[3 * i + 2] = e[2] * f;
        }
        out
    }
    /// T-3503: the regional layer's legs at 600 m squares `xy` (market metres) of place `market` on a
    /// kind of day over the periods of `mask`, as the zone figures count them: with other places, and
    /// (T-3509) the longer trips and long commutes between the place's own zones. Eight numbers a square: at
    /// the home end (longer trips, commutes and everyday outings of the
    /// people living there, there and back) legs, rail legs and walking legs, then the same at the destination end
    /// (other zones' people's longer trips there, commutes of the people working there, outings coming there; airports'
    /// left out, spread by their terminals instead, `airport_legs`). T-3987: eight numbers a square, a fourth at each
    /// end: the legs with no way at all, between zones with no car (on two landmasses, T-2216) and no plane, which
    /// the rest of the figures count as driving (rail's, negative, takes back what rail carries of them). A square takes its zone's legs by
    /// its site's shares of the zone (`Market::square_shares`), as `selection_all` weighs them. `kinds`:
    /// bit 0 longer trips (with `LONG_HOLIDAYS` or `LONG_REST` only that part of them), bit 1 commutes, bit 2 + k
    /// everyday kind k. Without `rail` all modes and
    /// the walking with no rail; with it its rail legs and the walkers rail takes
    /// (negative), the legs zero.
    #[allow(clippy::too_many_arguments)]
    fn zone_legs(&self, market: u32, xy: &[f32], day: u32, mask: u32, kinds: u32, rail: Option<&RailView<'_>>) -> Vec<f64> {
        let m = &self.m;
        let (n, day) = (xy.len() / 2, day as usize);
        let mut out = vec![0f64; 8 * n];
        if market as usize >= m.places.len() {
            return out;
        }
        let nz = m.zones.len();
        // each square's zone and its shares of it
        let sq: Vec<Option<(usize, Shares)>> = (0..n)
            .map(|i| {
                let key = ((xy[2 * i] / SITE_M).floor() as i32, (xy[2 * i + 1] / SITE_M).floor() as i32, market as usize);
                let c = m.site_at(key)?;
                Some((m.cell_zone[c], m.square_shares(c, 1.)))
            })
            .collect();
        let mut need = vec![false; nz];
        for &(z, _) in sq.iter().flatten() {
            need[z] = true;
        }
        // per zone: longer leaving, longer arriving, commutes of residents, of workers, outings of
        // residents, to here; four numbers each (legs, rail, walking, no way)
        let mut zl = vec![[0f64; 24]; nz];
        let add = |zl: &mut Vec<[f64; 24]>, z: usize, cat: usize, v: [f64; 4]| {
            for (e, x) in zl[z][4 * cat..4 * cat + 4].iter_mut().zip(v) {
                *e += x;
            }
        };
        let periods: Vec<usize> = (0..PERIODS).filter(|&q| mask >> q & 1 == 1 && rail.is_none_or(|v| v.periods[q].is_some())).collect();
        if kinds & 1 != 0 {
            if rail.is_none() {
                let sh: f64 = periods.iter().map(|&q| share_out(day, LONGER, q) as f64).sum();
                self.zone_longer_all(&need, sh, day, |z, dir, [v, nw], [hol, hol_nw]| {
                    add(&mut zl, z, dir, [long_part(kinds, v, || hol), 0., 0., long_part(kinds, nw, || hol_nw)])
                });
            } else if let Some(view) = rail {
                for &q in &periods {
                    let per = view.periods[q].unwrap();
                    let f = load_factor(day, LONGER, q) as f64;
                    for p in 0..view.pairs.len() {
                        let r = per.pair_rail.get(p).copied().unwrap_or(0.) as f64;
                        if r <= 0. {
                            continue;
                        }
                        let base = &view.pairs[p & !1];
                        let (a, b) = if p & 1 == 0 { (base.a as usize, base.b as usize) } else { (base.b as usize, base.a as usize) };
                        let (za, zb) = (&m.zones[a], &m.zones[b]);
                        if !need[a] && !need[b] {
                            continue;
                        }
                        let none = m.zone_pair_noway(za, zb);
                        // a's residents' trips among these, there and back: at their home and at the other end
                        let theirs = LEGS_OF_LONG * m.residents(za, zb) * r * f;
                        let theirs = long_part(kinds, theirs, || theirs * m.holiday_parts(PairEnd::Zone(za), PairEnd::Zone(zb)).0[0]);
                        for (end, z, here, there) in [(0, a, za, zb), (1, b, zb, za)] {
                            if need[z] {
                                let v = theirs * m.day_weight(day, end, here, Some(there), there.place);
                                add(&mut zl, z, end, [0., v, 0., if none { -v } else { 0. }]);
                            }
                        }
                    }
                }
            }
        }
        if kinds & 2 != 0 {
            for &q in &periods {
                let legs = (share_out(day, WORK, q) + share_ret(day, WORK, q)) as f64;
                let rail_legs = (TO_WORK[q] + TO_HOME[q]) as f64 * load_factor(day, WORK, q) as f64;
                if let Some(view) = rail {
                    let per = view.periods[q].unwrap();
                    for (i, cp) in view.cpairs.iter().enumerate() {
                        let (h, wg, nc) = m.commutes[cp.c as usize];
                        let (h, w) = (h as usize, m.comp_of_gid[wg as usize]);
                        if w == u32::MAX {
                            continue;
                        }
                        let r = nc as f64 * rail_legs * per.c_frac.get(i).copied().unwrap_or(0.) as f64;
                        let none = if cp.trip.apart { -r } else { 0. };
                        if need[h] {
                            add(&mut zl, h, 2, [0., r, 0., none]);
                        }
                        if need[w as usize] {
                            add(&mut zl, w as usize, 3, [0., r, 0., none]);
                        }
                    }
                } else {
                    for (end, (off, items)) in [(0usize, &m.c_home), (1, &m.c_work)] {
                        for z in (0..nz).filter(|&z| need[z]) {
                            for &c in &items[off[z] as usize..off[z + 1] as usize] {
                                let (h, wg, nc) = m.commutes[c as usize];
                                let v = nc as f64 * legs;
                                add(&mut zl, z, 2 + end, [v, 0., 0., if m.everyday_apart(h as u32, wg as u32) { v } else { 0. }]);
                            }
                        }
                    }
                }
            }
        }
        if (kinds & !(LONG_HOLIDAYS | LONG_REST)) >> 2 != 0 {
            let want = |k: usize| kinds >> (2 + k) & 1 == 1;
            let same = |pair: &EPair| m.gid_place[pair.a as usize] as usize == m.zones[pair.h as usize].place;
            for &q in &periods {
                if let Some(view) = rail {
                    let per = view.periods[q].unwrap();
                    for ep in view.epairs {
                        let pair = &m.everyday[ep.e as usize];
                        let k = pair.kind as usize;
                        if !want(k) || same(pair) {
                            continue;
                        }
                        let v = self.e_legs(ep.e as usize, 1., day, q, Some(view.e_share(per, ep.e as usize)));
                        let (h, a) = (pair.h as usize, m.comp_of_gid[pair.a as usize]);
                        let none = if ep.trip.apart { -v[1] } else { 0. };
                        if need[h] {
                            add(&mut zl, h, 4, [0., v[1], v[2], none]);
                        }
                        if a != u32::MAX && need[a as usize] && k != E_AIRPORT {
                            add(&mut zl, a as usize, 5, [0., v[1], v[2], none]);
                        }
                    }
                } else {
                    for (end, (off, items)) in [(0usize, &m.e_home), (1, &m.e_act)] {
                        for z in (0..nz).filter(|&z| need[z]) {
                            for &i in &items[off[z] as usize..off[z + 1] as usize] {
                                let pair = &m.everyday[i as usize];
                                let k = pair.kind as usize;
                                if !want(k) || same(pair) || (end == 1 && k == E_AIRPORT) {
                                    continue;
                                }
                                let v = self.e_legs(i as usize, 1., day, q, None);
                                add(&mut zl, z, 4 + end, [v[0], v[1], v[2], if m.everyday_apart(pair.h, pair.a) { v[0] } else { 0. }]);
                            }
                        }
                    }
                }
            }
        }
        for (i, s) in sq.iter().enumerate() {
            let Some((z, w)) = *s else { continue };
            let v = &zl[z];
            for j in 0..4 {
                out[8 * i + j] = w.people * (v[j] + v[8 + j] + v[16 + j]);
                // (the longer trips as the outings, then what `arriving` moves: to the bit the same with no hotels)
                out[8 * i + 4 + j] = w.visits * (v[4 + j] + v[20 + j]) + (w.arriving - w.visits) * v[4 + j] + w.jobs * v[12 + j];
            }
            if rail.is_some() {
                out[8 * i] = 0.;
                out[8 * i + 4] = 0.;
            }
        }
        out
    }
    /// T-3503: every zone in `need`'s longer trips a day with its own place's other zones (T-3509)
    /// and other places' zones, all modes, at
    /// `sh` (the periods' outward shares summed), in legs: `f(zone, 0, its residents')` and
    /// `f(zone, 1, others' to it)` (`Market::residents`), each as all of them and those with no way, then the
    /// holidays among the two; the no way part (T-3987) those with zones it pairs one to one (`zone_pair_noway`).
    /// Its own and near places' open zones pair zone to zone as `zone_row_each`; every other place by the zone's share
    /// (`zone_place_eachway`), which for far places is linear in the zone's normalisers, so off a
    /// rush day their sum is worked out once for the zone's place (T-5958: the touristy tilt is
    /// linear in each end's touristiness, so a second sum weighted by the far places' takes it).
    fn zone_longer_all(&self, need: &[bool], sh: f64, day: usize, mut f: impl FnMut(usize, usize, [f64; 2], [f64; 2])) {
        let m = &self.m;
        let np = m.places.len();
        let spans = m.place_spans();
        let mut span_of = vec![None; np];
        for &(p, a, b) in &spans {
            span_of[p] = Some((a, b));
        }
        let rush = lean_sign(day) != 0.;
        let tilt = tour_tilt(day, LONGER) as f64;
        // per own place, once: its near places, its far places' rules both ways, and their sums, then the same
        // weighted by each far place's touristiness. A sum is the coefficients of a zone's rates (`pair_rates`):
        // out by `g` and `t`, back by `a` and `ta`; the holidays out by `g` and `t`; and the part of the two back
        // from abroad, where the holidays among them have another `HOLIDAY_B` and draw
        struct Own {
            near: Vec<usize>,
            far: Vec<(usize, PairRule, PairRule)>,
            sums: [[f64; 8]; 2],
        }
        let mut own: HashMap<usize, Own> = HashMap::new();
        for (z, zz) in m.zones.iter().enumerate().filter(|(z, _)| need[*z]) {
            let i = zz.place;
            let o = own.entry(i).or_insert_with(|| {
                let mut o = Own { near: vec![], far: vec![], sums: [[0.; 8]; 2] };
                for j in (0..np).filter(|&j| j != i && m.places[j].has) {
                    let r = m.pr(i, j);
                    if r.near {
                        o.near.push(j);
                        continue;
                    }
                    let (q, bk) = (&m.places[j], m.pr(j, i));
                    let (g, t) = (m.rule.ground(r.km), m.rule.tail(r.km));
                    let (wg, wt) = (r.bg, r.bt);
                    let (wbg, wbt) = (bk.bg, bk.bt);
                    let there = q.pair_rates();
                    let (abroad, extra) = (m.abroad(i, j), q.holiday_rates(m.abroad(i, j)));
                    let hol = |whole: f64, extra: f64| whole * holiday_share(abroad, whole, extra);
                    let (out_g, out_t, back_g, back_t) = (wg * g * there.a, wt * t * there.ta, wbg * g * there.g, wbt * t * there.t);
                    let from_abroad = if abroad { [back_g, back_t] } else { [0.; 2] };
                    let s = [out_g, out_t, back_g, back_t, hol(out_g, wg * g * extra.a), hol(out_t, wt * t * extra.ta), from_abroad[0], from_abroad[1]];
                    let [sums, toured] = &mut o.sums;
                    for k in 0..8 {
                        sums[k] += s[k];
                        toured[k] += s[k] * q.tour as f64;
                    }
                    if rush {
                        o.far.push((j, r, bk));
                    }
                }
                o
            });
            let (mut out, mut back, mut nw_out, mut nw_back) = (0f64, 0f64, 0f64, 0f64);
            // (the holidays among each)
            let (mut h_out, mut h_back, mut h_nw_out, mut h_nw_back) = (0f64, 0f64, 0f64, 0f64);
            // the zone's own place's other zones (T-3509: they count in its figures too), then near places'
            for (a, b) in span_of[i].into_iter().chain(o.near.iter().filter_map(|&j| span_of[j])) {
                for w in (a..b).filter(|&w| w != z) {
                    let zb = &m.zones[w];
                    let (t, res) = m.eachway_split(zz, zb);
                    if t >= m.rule.min_trips {
                        let (go, come) = (LEGS_OF_LONG * t * res * m.day_weight(day, 0, zz, Some(zb), zb.place), LEGS_OF_LONG * t * (1. - res) * m.day_weight(day, 1, zz, Some(zb), zb.place));
                        let [h_go, h_come] = m.holiday_parts(PairEnd::Zone(zz), PairEnd::Zone(zb)).0;
                        out += go;
                        back += come;
                        h_out += go * h_go;
                        h_back += come * h_come;
                        if m.zone_pair_noway(zz, zb) {
                            nw_out += go;
                            nw_back += come;
                            h_nw_out += go * h_go;
                            h_nw_back += come * h_come;
                        }
                    }
                }
            }
            for &j in o.near.iter().filter(|&&j| span_of[j].is_none()) {
                let (t, res) = (m.zone_place_eachway(zz, j), m.place_residents(zz, j));
                let (go, come) = (LEGS_OF_LONG * t * res * m.day_weight(day, 0, zz, None, j), LEGS_OF_LONG * t * (1. - res) * m.day_weight(day, 1, zz, None, j));
                let [h_go, h_come] = m.holiday_parts(PairEnd::Zone(zz), PairEnd::Place(j)).0;
                out += go;
                back += come;
                h_out += go * h_go;
                h_back += come * h_come;
            }
            // a far place's: the trips of the zone's residents there, and of its residents here, are the two
            // `directed` figures whose mean is `zone_place_eachway`
            if rush {
                for (j, r, bk) in &o.far {
                    let abroad = m.abroad(i, *j);
                    let ((here, here_x), (there, there_x)) = (m.end_rates(PairEnd::Zone(zz), abroad), m.end_rates(PairEnd::Place(*j), abroad));
                    let curves = (m.rule.ground(r.km), m.rule.tail(r.km));
                    let (go, h_go) = Market::holiday_way(abroad, (r.bg, r.bt), &here, (&there, &there_x), curves);
                    let (come, h_come) = Market::holiday_way(abroad, (bk.bg, bk.bt), &there, (&here, &here_x), curves);
                    let (go, come) = (go * m.day_weight(day, 0, zz, None, *j), come * m.day_weight(day, 1, zz, None, *j));
                    out += go;
                    back += come;
                    h_out += go * h_go;
                    h_back += come * h_come;
                }
            } else {
                let w = zz.pair_rates();
                // out, back, and the holidays among each
                let of = |s: &[f64; 8]| {
                    let come = |abroad: bool, g: f64, t: f64| {
                        let (whole, extra) = (w.a * g + w.ta * t, zz.holiday_rates(abroad, m.places[i].hx));
                        whole * holiday_share(abroad, whole, extra.a * g + extra.ta * t)
                    };
                    [w.g * s[0] + w.t * s[1], w.a * s[2] + w.ta * s[3], w.g * s[4] + w.t * s[5], come(false, s[2] - s[6], s[3] - s[7]) + come(true, s[6], s[7])]
                };
                let (plain, toured) = (of(&o.sums[0]), of(&o.sums[1]));
                let here = 1. + tilt * zz.tour as f64;
                for (k, to) in [&mut out, &mut back, &mut h_out, &mut h_back].into_iter().enumerate() {
                    *to += if tilt == 0. { plain[k] } else { here * plain[k] + tilt * toured[k] };
                }
            }
            f(z, 0, [out * sh, nw_out * sh], [h_out * sh, h_nw_out * sh]);
            f(z, 1, [back * sh, nw_back * sh], [h_back * sh, h_nw_back * sh]);
        }
    }
    fn place_legs_on(&self, q: usize, s: Option<&Period>) -> Vec<f64> {
        let mut by = vec![[0f64; 6]; self.m.places.len() * KIND_COUNT];
        self.each_everyday(q, s, |h, a, k, d| {
            for p in [h, a] {
                for (x, y) in by[p * KIND_COUNT + k].iter_mut().zip(d) {
                    *x += y;
                }
            }
        });
        Self::pack_everyday(by.iter().enumerate())
    }
    fn partner_legs_on(&self, q: usize, s: Option<&Period>, place: u32) -> Vec<f64> {
        let mut by = std::collections::BTreeMap::<usize, [f64; 6]>::new();
        self.each_everyday(q, s, |h, a, k, d| {
            let other = if h == place as usize { a } else if a == place as usize { h } else { return };
            for (x, y) in by.entry(other * KIND_COUNT + k).or_default().iter_mut().zip(d) {
                *x += y;
            }
        });
        Self::pack_everyday(by.iter().map(|(p, v)| (*p, v)))
    }
    /// Each everyday outing across a zone line in period `q` (places `h`, `a`, kind `k`) as what it adds to the numbers
    /// of both its places (`everyday_place_legs`' six, in its order): once for its legs, then once for the rail's
    /// share of them on the period `s` (none: no rail, T-4192).
    fn each_everyday(&self, q: usize, s: Option<&Period>, mut add: impl FnMut(usize, usize, usize, [f64; 6])) {
        let m = &self.m;
        let ends = |pair: &EPair| (m.zones[pair.h as usize].place, m.gid_place[pair.a as usize] as usize);
        for pair in &m.everyday {
            let (h, a) = ends(pair);
            if h == a {
                continue;
            }
            let k = pair.kind as usize;
            let legs = pair.trips as f64 * (OUTWARD[k][q] + RETURN[k][q]) as f64;
            let apart = m.everyday_apart(pair.h, pair.a);
            let walk = legs * pair.walk as f64;
            add(h, a, k, [legs, 0., walk, walk, if apart { legs } else { 0. }, 0.]);
        }
        let Some(s) = s else { return };
        for (ei, ep) in self.epairs.iter().enumerate() {
            let pair = &m.everyday[ep.e as usize];
            let (h, a) = ends(pair);
            if h == a {
                continue;
            }
            let k = pair.kind as usize;
            let rail = pair.trips as f64 * (OUTWARD[k][q] + RETURN[k][q]) as f64 * s.e_frac.get(ei).copied().unwrap_or(0.) as f64;
            let apart = m.everyday_apart(pair.h, pair.a);
            add(h, a, k, [0., rail, -rail * pair.walk as f64, 0., 0., if apart { rail } else { 0. }]);
        }
    }
    /// `by`: each index (place x `KIND_COUNT` + kind) with its six numbers.
    fn pack_everyday<'a>(by: impl Iterator<Item = (usize, &'a [f64; 6])>) -> Vec<f64> {
        let mut out = vec![];
        for (i, v) in by.filter(|(_, v)| v[0] > 0.) {
            out.extend([(i / KIND_COUNT) as f64, everyday_purpose(i % KIND_COUNT) as f64, v[0], v[1], v[2].max(0.), v[3], v[4], v[5]]);
        }
        out
    }
}
#[wasm_bindgen]
impl IntercityApi {
    /// T-3500: `airport_legs` (the airport trips across zone lines at points of a place, one end).
    pub fn airport_legs_day(&self, market: u32, end: u32, xy: &[f32], w: &[f32], day: u32, mask: u32, rail: bool) -> Vec<f64> {
        self.airport_legs(market, end, xy, w, day, mask, rail.then(|| self.rail_view(None)).as_ref())
    }
    /// The kept final's rail part of `airport_legs_day`.
    pub fn shown_airport_legs_day(&self, market: u32, end: u32, xy: &[f32], w: &[f32], day: u32) -> Vec<f64> {
        let Some(h) = &self.shown else { return vec![] };
        self.airport_legs(market, end, xy, w, day, h.mask, Some(&self.rail_view(Some(h))))
    }
    /// T-3503: `zone_legs` (the regional layer's legs at a place's squares, both ends).
    pub fn zone_legs_day(&self, market: u32, xy: &[f32], day: u32, mask: u32, kinds: u32, rail: bool) -> Vec<f64> {
        self.zone_legs(market, xy, day, mask, kinds, rail.then(|| self.rail_view(None)).as_ref())
    }
    /// The kept final's rail part of `zone_legs_day`.
    pub fn shown_zone_legs_day(&self, market: u32, xy: &[f32], day: u32, kinds: u32) -> Vec<f64> {
        let Some(h) = &self.shown else { return vec![] };
        self.zone_legs(market, xy, day, h.mask, kinds, Some(&self.rail_view(Some(h))))
    }
    /// T-3503: the everyday outings across a zone line with another place, by place and purpose, in period `q`
    /// (a weekday): for each with any, the place's index, the purpose's, then the legs with an end there (both ends
    /// counted, all modes, the same in every part of the market), this network's rail legs, the
    /// walking legs (the walkers this network's rail takes out), the walking legs with no rail and (T-2216) the
    /// legs between two landmasses or two zones' lands (no car, no walking) and this network's rail legs of them.
    /// Empty before the period is solved.
    pub fn everyday_place_legs(&self, q: usize) -> Vec<f64> {
        self.per(q).map_or(vec![], |s| self.place_legs_on(q, Some(s)))
    }
    /// T-4192: `everyday_place_legs` as on no network (`bare_summary`).
    pub fn bare_everyday_place_legs(&self, q: usize) -> Vec<f64> {
        if q >= PERIODS {
            return vec![];
        }
        self.place_legs_on(q, None)
    }
    /// T-4610: `everyday_place_legs` for the outings of one place alone, by the place at their other end
    /// (the same eight numbers, `place` being the partner), so a zone's bubbles can count each pair's.
    pub fn everyday_partner_legs(&self, q: usize, place: u32) -> Vec<f64> {
        self.per(q).map_or(vec![], |s| self.partner_legs_on(q, Some(s), place))
    }
    /// T-4192: `everyday_partner_legs` as on no network (`bare_summary`).
    pub fn bare_everyday_partner_legs(&self, q: usize, place: u32) -> Vec<f64> {
        if q >= PERIODS {
            return vec![];
        }
        self.partner_legs_on(q, None, place)
    }
}
