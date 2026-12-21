//! Fare inputs: checks, and the fare curve, zones and multipliers laid onto a period's graph.

use super::*;

/// Checks a fare curve's knots (T-883): pairs of trip km and US$, km rising, fares never falling;
/// fewer than two pairs is the straight line of `set_fares`.
pub(crate) fn check_fare_curve(knots: &[f32]) -> Result<(), String> {
    let ok = knots.len() % 2 == 0
        && knots.iter().all(|v| v.is_finite() && *v >= 0.0)
        && knots.chunks(2).zip(knots.chunks(2).skip(1)).all(|(a, b)| b[0] > a[0] && b[1] >= a[1]);
    if ok { Ok(()) } else { Err("invalid fare curve".into()) }
}

/// Gives `g` the fare curve `knots` (US$, `check_fare_curve`) over the straight line the ride
/// edges and base fare already charge (perceived minutes, `fare_w` a dollar), with each route
/// node's fare km.
pub(crate) fn put_fare_curve(g: &mut Graph, knots: &[f32], zones: &FareZones, hop_km: &[f32], fare_min: f32, per_km: f32, fare_w: f32) {
    if knots.len() < 4 && zones.is_empty() {
        return;
    }
    g.fare_curve = FareCurve {
        km: if knots.len() < 4 { vec![] } else { knots.iter().step_by(2).copied().collect() },
        min: if knots.len() < 4 { vec![] } else { knots.iter().skip(1).step_by(2).map(|v| v * fare_w).collect() },
        base: fare_min,
        rate: per_km,
        limit: None,
        // T-3740: a zone price is never below the base fare charged
        zones: FareZones { min: zones.min.iter().map(|v| (v * fare_w).max(fare_min)).collect(), ..zones.clone() },
    };
    g.rn_km = (0..g.rn_fare.len()).map(|r| hop_km.get(r).copied().unwrap_or(0.0)).collect();
}

/// T-3740: the fare zones of the demand stations, from `st` (one code per station given to
/// `set_network`, `FareZones::st`) through the stations' merge `st_map`: a demand station takes
/// the zone of the first given station merged into it that has one. Empty when `st` does not
/// match or names no zone. T-3758: the route nodes' `dist` and `pass_off`/`pass` as given (route
/// nodes are never merged), none while every line zones and none passes a station with a zone.
#[allow(clippy::too_many_arguments)]
pub(crate) fn demand_fare_zones(st_map: &[u32], n: usize, st: &[u32], off: &[u32], usd: &[f32], dist: &[u8], pass_off: &[u32], pass: &[u32]) -> FareZones {
    if st.len() != st_map.len() || st.iter().all(|&c| c == 0) || off.is_empty() {
        return FareZones::default();
    }
    let dist: Vec<bool> = if dist.iter().any(|&d| d != 0) { dist.iter().map(|&d| d != 0).collect() } else { vec![] };
    let (pass_off, pass) = if pass.is_empty() { (vec![], vec![]) } else { (pass_off.to_vec(), pass.to_vec()) };
    let mut out = vec![0u32; n];
    for (i, &c) in st.iter().enumerate() {
        let d = &mut out[st_map[i] as usize];
        if *d == 0 {
            *d = c;
        }
    }
    FareZones { st: out, off: off.to_vec(), min: usd.to_vec(), dist, pass_off, pass }
}

/// T-3740: checks fare zones (`set_fare_zones`): areas' price offsets rising from 0 to the prices'
/// count, prices finite and not below 0, each code's area among them and its zone from 1. T-3758:
/// `dist` one per route node (`routes` of them) or none; `pass_off` one more than the route nodes,
/// rising from 0 to the codes' count, or none with no codes; each passed code as a station's.
pub(crate) fn check_fare_zones(st: &[u32], off: &[u32], usd: &[f32], dist: &[u8], pass_off: &[u32], pass: &[u32], routes: usize) -> Result<(), String> {
    let areas = off.len().saturating_sub(1);
    let code_ok = |c: u32| c == 0 || ((c >> 8) as usize >= 1 && (c >> 8) as usize <= areas && c & 255 >= 1);
    let ok = (off.is_empty() || (off[0] == 0 && *off.last().unwrap() as usize == usd.len() && off.windows(2).all(|w| w[0] <= w[1])))
        && usd.iter().all(|v| v.is_finite() && *v >= 0.0)
        && st.iter().all(|&c| code_ok(c))
        && (dist.is_empty() || dist.len() == routes)
        && (if pass.is_empty() { pass_off.is_empty() || pass_off.iter().all(|&o| o == 0) } else { pass_off.len() == routes + 1 && pass_off[0] == 0 && *pass_off.last().unwrap() as usize == pass.len() && pass_off.windows(2).all(|w| w[0] <= w[1]) })
        && pass.iter().all(|&c| c != 0 && code_ok(c));
    if ok { Ok(()) } else { Err("invalid fare zones".into()) }
}

/// Per-station base fare multiplier mapped through `st_map` (as `demand_fare_zones`); empty when
/// `mul` does not match or every value is 1.
pub(crate) fn demand_base_at(st_map: &[u32], n: usize, mul: &[f32]) -> Vec<f32> {
    if mul.len() != st_map.len() || mul.iter().all(|&v| v == 1.0) {
        return vec![];
    }
    let mut out = vec![1.0f32; n];
    let mut set = vec![false; n];
    for (i, &v) in mul.iter().enumerate() {
        let d = st_map[i] as usize;
        if !set[d] {
            out[d] = v;
            set[d] = true;
        }
    }
    if out.iter().all(|&v| v == 1.0) { vec![] } else { out }
}

/// Each ride edge's distance fare (`per_km` a fare km, perceived minutes) times its route node's
/// multiplier in `mul` (T-1626; empty: all 1), the fare curve and fare zones (`put_fare_curve`),
/// the base's multiplier per route node in `base_mul` (T-3578, each line's own; empty: all 1), and
/// the base's multiplier per station in `base_at` (empty: all 1).
#[allow(clippy::too_many_arguments)]
pub(crate) fn put_fares(g: &mut Graph, knots: &[f32], zones: &FareZones, hop_km: &[f32], mul: &[f32], base_mul: &[f32], base_at: &[f32], fare_min: f32, per_km: f32, fare_w: f32, limit: Option<(f32, f32)>) {
    let km = |r: usize| hop_km.get(r).copied().unwrap_or(0.0);
    let m = |r: usize| mul.get(r).copied().unwrap_or(1.0);
    g.rn_fare = (0..g.rn_fare.len()).map(|r| km(r) * per_km * m(r)).collect();
    put_fare_curve(g, knots, zones, hop_km, fare_min, per_km, fare_w);
    let n = g.rn_fare.len();
    if mul.iter().any(|&v| v != 1.0) {
        g.rn_fare_mul = (0..n).map(m).collect();
        g.rn_kmw = (0..n).map(|r| km(r) * m(r)).collect();
    }
    if base_mul.iter().any(|&v| v != 1.0) {
        g.rn_base_mul = (0..n).map(|r| base_mul.get(r).copied().unwrap_or(1.0)).collect();
        g.base_min = fare_min;
    }
    if base_at.iter().any(|&v| v != 1.0) {
        g.st_base_at = (0..g.n_st).map(|s| base_at.get(s).copied().unwrap_or(1.0)).collect();
        g.base_min = fare_min;
    }
    if let Some((usd, rate)) = limit {
        let bound = (usd * fare_w, rate * fare_w);
        if limit_on(g, hop_km, fare_min, per_km, bound) {
            g.fare_curve.limit = Some(bound);
            g.fare_curve.base = fare_min;
            g.fare_curve.rate = per_km;
        }
    }
    if g.rn_km.is_empty() && (!g.rn_base_mul.is_empty() || g.fare_curve.limit.is_some()) {
        g.rn_km = (0..n).map(km).collect();
    }
}

// Between knots the bound and limit are linear. A strategy cannot ride more than all the hops.
fn limit_on(g: &Graph, hops: &[f32], base: f32, rate: f32, (at, slope): (f32, f32)) -> bool {
    let c = &g.fare_curve;
    if !c.zones.is_empty() {
        return true;
    }
    let highest = |v: &[f32]| v.iter().copied().fold(1.0, f32::max);
    let fixed = base * highest(&g.st_base_at) * highest(&g.rn_base_mul);
    let mul = highest(&g.rn_fare_mul);
    let end = hops.iter().sum::<f32>();
    let passes = |k| fixed + mul * (rate * k + c.extra(k)) > at + slope * k;
    passes(0.0) || passes(end) || c.km.iter().take_while(|&&k| k < end).any(|&k| passes(k))
}

/// T-1626: checks a fare multiplier per route node (`count` of them, or none).
pub(crate) fn check_fare_mul(mul: &[f32], count: usize) -> Result<(), String> {
    if (mul.is_empty() || mul.len() == count) && mul.iter().all(|v| v.is_finite() && *v >= 0.0) {
        Ok(())
    } else {
        Err("invalid fare multipliers".into())
    }
}

/// `Loads::rn_fare_x` in US$, at `fare_w` perceived minutes a dollar.
pub(crate) fn fare_x_usd(v: &[f32], fare_w: f32) -> Vec<f32> {
    v.iter().map(|x| x / fare_w).collect()
}

/// `fare_x_usd` plus the transfer fare (T-1801) on each rider boarding a route node after a change
/// (`transfers_in`), all at `p`'s weight.
pub(crate) fn fare_extra_usd(v: &[f32], p: &Params, g: &Graph, xi: &XferIndex, xfer: &[f32]) -> Vec<f32> {
    let mut out = fare_x_usd(v, p.fare_w);
    if p.xfer_fare > 0.0 {
        let usd = p.xfer_fare / p.fare_w;
        for (o, x) in out.iter_mut().zip(transfers_in(g, xi, xfer)) {
            *o += x * usd;
        }
    }
    out
}
