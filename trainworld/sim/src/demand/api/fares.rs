//! Fare inputs: checks, and the fare curve, zones and multipliers laid onto a period's graph.

use super::*;

/// In snapshot order, `km`, `mul`, `base_mul` and `dist` are per route node, `base_at`, `stop_at`
/// and `st` per station. Zone codes in `st` and `pass` pack `((area + 1) << 8) | zone` (zone 1–255,
/// code 0 for no zone). `pass_off` indexes passed codes by route node, `off` indexes `usd` by area.
#[wasm_bindgen(getter_with_clone)]
#[derive(Default, Clone)]
pub struct FareIn {
    pub weight: f32,
    pub base: f32,
    pub per_km: f32,
    /// Omit to keep calibration's transfer cost in minutes.
    pub transfer: Option<f32>,
    pub km: Vec<f32>,
    pub per_stop: f32,
    /// Dollars and dollars per km. Empty means uncapped.
    pub limit: Vec<f32>,
    pub mul: Vec<f32>,
    pub base_mul: Vec<f32>,
    pub base_at: Vec<f32>,
    pub stop_at: Vec<f32>,
    pub curve: Vec<f32>,
    pub st: Vec<u32>,
    pub off: Vec<u32>,
    pub usd: Vec<f32>,
    pub dist: Vec<u8>,
    pub pass_off: Vec<u32>,
    pub pass: Vec<u32>,
}

#[wasm_bindgen]
impl FareIn {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self::default()
    }
}

impl FareIn {
    #[cfg(not(target_arch = "wasm32"))]
    pub fn linear(base: f32, per_km: f32, km: &[f32]) -> Self {
        Self { weight: FARE_MIN_PER_USD, base, per_km, km: km.to_vec(), ..Self::default() }
    }
}

impl FareInputs {
    // Keep earlier changes visible to period invalidation even if a later field fails validation.
    pub(crate) fn apply(&mut self, p: &mut Params, svc: Option<&Service>, input: FareIn, changed: &mut bool) -> Result<(), String> {
        let limit = match input.limit.as_slice() {
            [] => None,
            &[usd, rate] => Some((usd, rate)),
            _ => return Err("fare arrays disagree".into()),
        };
        // Prices are converted to minutes at the new weight. Every field must run even after a change.
        *changed = Self::set_weight(p, input.weight)?;
        *changed |= self.limit != limit;
        self.limit = limit;
        *changed |= self.set_fares(p, svc, input.base, input.per_km, &input.km)?;
        *changed |= self.set_mul(svc, &input.mul)?;
        *changed |= self.set_base_mul(svc, &input.base_mul)?;
        *changed |= self.set_base_at(svc, &input.base_at)?;
        *changed |= self.set_curve(&input.curve)?;
        *changed |= self.set_zones(svc, &input.st, &input.off, &input.usd, &input.dist, &input.pass_off, &input.pass)?;
        *changed |= self.set_per_stop(svc, input.per_stop, &input.stop_at)?;
        if let Some(usd) = input.transfer {
            *changed |= Self::set_transfer(p, usd)?;
        }
        Ok(())
    }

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

/// The player's fares as one population pays them (`DemandApi`, its everyday layer and `IntercityApi` each hold one),
/// the base fare and the fare weight apart, which are `Params`' (`fare_min`, `fare_w`). A setter takes figures as the
/// page numbers route nodes and stations, `svc` the network they are for, and says whether anything changed: the
/// caller then drops what it solved.
#[derive(Default)]
pub(crate) struct FareInputs {
    /// Perceived minutes a fare km.
    pub(crate) per_km: f32,
    pub(crate) per_stop: f32,
    pub(crate) stop_at: Vec<f32>,
    /// Each route node's fare km to the next stop.
    pub(crate) km: Vec<f32>,
    /// T-1626: each route node's fare multiplier; empty: all 1.
    pub(crate) mul: Vec<f32>,
    /// T-3578: each route node's base multiplier; empty: all 1.
    pub(crate) base_mul: Vec<f32>,
    /// Per-station base fare multiplier; empty: all 1.
    pub(crate) base_at: Vec<f32>,
    /// T-3740: the fare zones of the demand stations, US$; empty: none.
    pub(crate) zones: FareZones,
    /// The fare curve's knots, km and US$ in pairs (T-883); empty for the straight line.
    pub(crate) curve: Vec<f32>,
    /// The most a trip pays: US$, and US$ a km.
    pub(crate) limit: Option<(f32, f32)>,
}

/// Puts `v` in `at`; whether it differs.
fn put_new(at: &mut Vec<f32>, v: Vec<f32>) -> bool {
    let new = !same_bits(&v, at);
    *at = v;
    new
}

/// A multiplier per route node, on `svc`'s; empty when every one is 1.
fn route_mul(svc: Option<&Service>, mul: &[f32]) -> Result<Vec<f32>, String> {
    check_fare_mul(mul, svc.map_or(0, |s| s.real_rn()))?;
    let mul = svc.map_or(mul.to_vec(), |s| s.in_first(mul));
    Ok(if mul.iter().all(|&v| v == 1.0) { vec![] } else { mul })
}

fn station_mul(svc: Option<&Service>, mul: &[f32]) -> Result<Vec<f32>, String> {
    check_fare_mul(mul, svc.map_or(0, |s| s.st_map.len()))?;
    Ok(svc.map_or_else(Vec::new, |s| demand_base_at(&s.st_map, s.st_x.len(), mul)))
}

impl FareInputs {
    /// Empties what is numbered by the network's route nodes and stations, for a network of another layout: the
    /// caller sets them again after it.
    pub(crate) fn clear_layout(&mut self) {
        *self = FareInputs { per_km: self.per_km, per_stop: self.per_stop, curve: std::mem::take(&mut self.curve), limit: self.limit, ..FareInputs::default() };
    }

    pub(crate) fn set_fares(&mut self, p: &mut Params, svc: Option<&Service>, base_usd: f32, per_km_usd: f32, hop_km: &[f32]) -> Result<bool, String> {
        if !base_usd.is_finite() || base_usd < 0.0 || !per_km_usd.is_finite() || per_km_usd < 0.0
            || hop_km.len() != svc.map_or(0, |s| s.real_rn()) || hop_km.iter().any(|v| !v.is_finite() || *v < 0.0) {
            return Err("invalid fare or segment distances".into());
        }
        let (fare_min, per_km) = (base_usd * p.fare_w, per_km_usd * p.fare_w);
        let priced = fare_min.to_bits() != p.fare_min.to_bits() || per_km.to_bits() != self.per_km.to_bits();
        (p.fare_min, self.per_km) = (fare_min, per_km);
        Ok(put_new(&mut self.km, svc.map_or(hop_km.to_vec(), |s| s.in_hop(hop_km))) || priced)
    }

    pub(crate) fn set_mul(&mut self, svc: Option<&Service>, mul: &[f32]) -> Result<bool, String> {
        Ok(put_new(&mut self.mul, route_mul(svc, mul)?))
    }

    pub(crate) fn set_base_mul(&mut self, svc: Option<&Service>, mul: &[f32]) -> Result<bool, String> {
        Ok(put_new(&mut self.base_mul, route_mul(svc, mul)?))
    }

    pub(crate) fn set_base_at(&mut self, svc: Option<&Service>, mul: &[f32]) -> Result<bool, String> {
        Ok(put_new(&mut self.base_at, station_mul(svc, mul)?))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn set_zones(&mut self, svc: Option<&Service>, st: &[u32], off: &[u32], usd: &[f32], dist: &[u8], pass_off: &[u32], pass: &[u32]) -> Result<bool, String> {
        check_fare_zones(st, off, usd, dist, pass_off, pass, svc.map_or(0, |s| s.real_rn()))?;
        let z = svc.map_or_else(FareZones::default, |s| {
            let (pass_off, pass) = s.in_pass(pass_off, pass);
            demand_fare_zones(&s.st_map, s.st_x.len(), st, off, usd, &s.in_any(dist), &pass_off, &pass)
        });
        let new = z != self.zones;
        self.zones = z;
        Ok(new)
    }

    pub(crate) fn set_weight(p: &mut Params, w: f32) -> Result<bool, String> {
        if !(w.is_finite() && w > 0.0) {
            return Err("invalid fare weight".into());
        }
        let new = w.to_bits() != p.fare_w.to_bits();
        p.fare_w = w;
        Ok(new)
    }

    pub(crate) fn set_curve(&mut self, knots: &[f32]) -> Result<bool, String> {
        check_fare_curve(knots)?;
        Ok(put_new(&mut self.curve, knots.to_vec()))
    }

    pub(crate) fn set_per_stop(&mut self, svc: Option<&Service>, usd: f32, at: &[f32]) -> Result<bool, String> {
        let mul = station_mul(svc, at)?;
        let changed = self.per_stop != usd;
        self.per_stop = usd;
        Ok(put_new(&mut self.stop_at, mul) || changed)
    }

    pub(crate) fn graph(&self, net: &Network, p: &Params, svc: &Service) -> Graph {
        service_graph(net, p, self.per_stop != 0.0, svc.fold.as_ref())
    }

    pub(crate) fn free_flow(&self, svc: &Service, p: &Params, base: &Params) -> (Network, Graph, Vec<f32>) {
        let net = DemandApi::period_net(svc, p.period);
        let mut g = self.graph(&net, p, svc);
        self.put(&mut g, base);
        let fac = vec![1.0; g.rn_ride.len()];
        set_crowding(&mut g, &fac);
        (net, g, fac)
    }

    /// Lays the fares onto `g`, at `p`'s base fare and weight: each ride edge's distance fare times its route node's
    /// multiplier, the fare curve and zones over that straight line, the base's multipliers and the limit.
    pub(crate) fn put(&self, g: &mut Graph, p: &Params) {
        let (fare_min, fare_w, per_km) = (p.fare_min, p.fare_w, self.per_km);
        let n = g.rn_fare.len();
        let km = |r: usize| self.km.get(r).copied().unwrap_or(0.0);
        let m = |r: usize| self.mul.get(r).copied().unwrap_or(1.0);
        g.rn_fare = (0..n).map(|r| km(r) * per_km * m(r)).collect();
        let knots = if self.curve.len() < 4 { &[][..] } else { &self.curve[..] };
        if !knots.is_empty() || !self.zones.is_empty() || self.per_stop != 0.0 {
            g.fare_curve = FareCurve {
                per_stop: self.per_stop * fare_w,
                discount_rate: (self.per_stop < 0.0 && !knots.is_empty()).then(|| {
                    let i = knots.len() - 2;
                    crate::shared::stop_discount_rate(knots[0], knots[1], knots[i], knots[i + 1]) * fare_w
                }),
                stop_at: self.stop_at.clone().into(),
                calls: std::mem::take(&mut g.fare_curve.calls),
                folded: std::mem::take(&mut g.fare_curve.folded),
                km: knots.iter().step_by(2).copied().collect(),
                min: knots.iter().skip(1).step_by(2).map(|v| v * fare_w).collect(),
                base: fare_min,
                rate: per_km,
                limit: None,
                // T-3740: a zone price is never below the base fare charged
                zones: FareZones { min: self.zones.min.iter().map(|v| (v * fare_w).max(fare_min)).collect(), ..self.zones.clone() },
            };
            g.rn_km = (0..n).map(km).collect();
        }
        if self.mul.iter().any(|&v| v != 1.0) {
            g.rn_fare_mul = (0..n).map(m).collect();
            g.rn_kmw = (0..n).map(|r| km(r) * m(r)).collect();
        }
        if self.base_mul.iter().any(|&v| v != 1.0) {
            g.rn_base_mul = (0..n).map(|r| self.base_mul.get(r).copied().unwrap_or(1.0)).collect();
            g.base_min = fare_min;
        }
        if self.base_at.iter().any(|&v| v != 1.0) {
            g.st_base_at = (0..g.n_st).map(|s| self.base_at.get(s).copied().unwrap_or(1.0)).collect();
            g.base_min = fare_min;
        }
        if let Some((usd, rate)) = self.limit {
            let bound = (usd * fare_w, rate * fare_w);
            if limit_on(g, &self.km, fare_min, per_km, bound) {
                g.fare_curve.limit = Some(bound);
                g.fare_curve.base = fare_min;
                g.fare_curve.rate = per_km;
            }
        }
        if g.rn_km.is_empty() && (!g.rn_base_mul.is_empty() || g.fare_curve.limit.is_some()) {
            g.rn_km = (0..n).map(km).collect();
        }
    }
}

/// Checks a fare curve's knots (T-883): pairs of trip km and US$, km rising, fares never falling;
/// fewer than two pairs is the straight line of `set_fares`.
pub(crate) fn check_fare_curve(knots: &[f32]) -> Result<(), String> {
    let ok = knots.len() % 2 == 0
        && knots.iter().all(|v| v.is_finite() && *v >= 0.0)
        && knots.chunks(2).zip(knots.chunks(2).skip(1)).all(|(a, b)| b[0] > a[0] && b[1] >= a[1]);
    if ok { Ok(()) } else { Err("invalid fare curve".into()) }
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

/// T-3740: checks fare zones (`FareIn`): areas' price offsets rising from 0 to the prices'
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

// Between knots the bound and limit are linear. A strategy cannot ride more than all the hops.
fn limit_on(g: &Graph, hops: &[f32], base: f32, rate: f32, (at, slope): (f32, f32)) -> bool {
    let c = &g.fare_curve;
    if !c.zones.is_empty() {
        return true;
    }
    let highest = |v: &[f32]| v.iter().copied().fold(1.0, f32::max);
    let mut fixed = base * highest(&g.st_base_at) * highest(&g.rn_base_mul);
    if c.per_stop > 0.0 {
        fixed += (0..g.rn_next.len()).filter(|&r| g.rn_next[r] != u32::MAX).map(|r| g.stop_charge(r, true)).sum::<f32>();
    }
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

#[cfg(test)]
macro_rules! test_fares {
    ($api:ident) => {
        impl $api {
            pub(crate) fn set_fares(&mut self, base: f32, per_km: f32, km: &[f32]) -> Result<(), String> {
                self.fares.set_fares(&mut self.base, self.svc.as_ref(), base, per_km, km).map(|c| self.refare(c))
            }
            pub(super) fn set_base_at(&mut self, mul: &[f32]) -> Result<(), String> {
                self.fares.set_base_at(self.svc.as_ref(), mul).map(|c| self.refare(c))
            }
            pub(super) fn set_fare_curve(&mut self, knots: &[f32]) -> Result<(), String> {
                self.fares.set_curve(knots).map(|c| self.refare(c))
            }
            pub(super) fn set_per_stop(&mut self, usd: f32, at: &[f32]) -> Result<(), String> {
                self.fares.set_per_stop(self.svc.as_ref(), usd, at).map(|c| self.refare(c))
            }
            pub(super) fn set_fare_limit(&mut self, usd: f32, rate: f32) {
                let limit = Some((usd, rate));
                let changed = self.fares.limit != limit;
                self.fares.limit = limit;
                self.refare(changed);
            }
        }
    };
}
#[cfg(test)]
pub(crate) use test_fares;
