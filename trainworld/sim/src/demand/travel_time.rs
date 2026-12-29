//! Travel time to here (docs/ui-demand-views.md). Snapshot indices cross the
//! worker boundary because each population merges its own demand stations.

use super::api::{DemandApi, FareInputs, NetIn, Service};
use super::intercity::MIDDAY;
use super::kernel::*;
use std::collections::HashMap;
use wasm_bindgen::prelude::*;

/// popFares on the current whole cluster, in the pin city's prices.
#[wasm_bindgen(getter_with_clone)]
#[derive(Default)]
pub struct TravelFares {
    pub weight: f32,
    pub base: f32,
    pub per_km: f32,
    pub transfer: f32,
    pub per_stop: f32,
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
impl TravelFares {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self::default()
    }
}

impl TravelFares {
    fn on(self, p: &mut Params, svc: &Service, km: &[f32]) -> Result<FareInputs, String> {
        let mut f = FareInputs::default();
        if self.limit.len() != 2 || (!self.st.is_empty() && self.st.len() != svc.st_map.len())
            || (!self.pass_off.is_empty() && self.pass_off.len() != svc.real_rn() + 1) {
            return Err("fare arrays disagree".into());
        }
        let svc = Some(svc);
        FareInputs::set_weight(p, self.weight)?;
        FareInputs::set_transfer(p, self.transfer)?;
        f.set_limit(self.limit[0], self.limit[1]);
        f.set_fares(p, svc, self.base, self.per_km, km)?;
        f.set_mul(svc, &self.mul)?;
        f.set_base_mul(svc, &self.base_mul)?;
        f.set_base_at(svc, &self.base_at)?;
        f.set_curve(&self.curve)?;
        f.set_per_stop(svc, self.per_stop, &self.stop_at)?;
        f.set_zones(svc, &self.st, &self.off, &self.usd, &self.dist, &self.pass_off, &self.pass)?;
        Ok(f)
    }
}

fn merged_times(svc: &Service, times: impl Iterator<Item = (usize, f32)>) -> Option<Vec<f32>> {
    let mut best = vec![f32::INFINITY; svc.st_x.len()];
    for (snapshot, minutes) in times {
        let s = *svc.st_map.get(snapshot)? as usize;
        best[s] = best[s].min(minutes);
    }
    Some(best)
}

fn station_times(svc: &Service, p: &Params, g: &Graph, ends: &[f32]) -> Vec<f32> {
    let mut search = DestSearch::new(g, p);
    let (mut wm, mut dep) = (vec![], vec![]);
    let mut best = vec![f32::INFINITY; g.n_st];
    for (dst, &walk) in ends.iter().enumerate().filter(|(_, w)| w.is_finite()) {
        let strategy = search.run_for(dst, false);
        station_minutes(g, p, strategy.view(), dst, &mut wm, &mut dep);
        for (a, t) in best.iter_mut().enumerate() {
            if a != dst {
                *t = t.min(wm[a] + walk);
            }
        }
    }
    svc.st_map.iter().map(|&s| best[s as usize]).collect()
}

impl DemandApi {
    fn travel_walks(&self, sz: &Subzones, svc: &Service, c: usize, mut take: impl FnMut(usize, f32)) {
        let u = sz.cell[c];
        if u != u32::MAX {
            for k in sz.walk(u as usize) {
                take(sz.acc_st[k] as usize, sz.acc_t[k]);
            }
        } else if sz.walk_c[c].is_finite() {
            // Zero commute weight can leave a reachable cell out of every subzone.
            for (_, s, m) in self.cell_walks(&self.base, sz, svc, c) {
                take(s as usize, self.base.walk_min(m));
            }
        }
    }
}

#[wasm_bindgen]
impl DemandApi {
    /// Pairs of cluster snapshot station and final walk minutes. The installed
    /// market may still be on the previous edit, and the city omits distant lines.
    #[allow(clippy::too_many_arguments)]
    pub fn travel_stations(&self, entries: &[f64], st_xy: &[f32], line_n: &[u32], stops: &[u32], times: &[f32],
        tph: &[f32], cars: &[f32], net: NetIn, km: &[f32], prices: TravelFares) -> Vec<f32> {
        if entries.len() % 2 != 0 || !entries.chunks_exact(2).any(|e| e[1].is_finite())
            || entries.chunks_exact(2).any(|e| e[0] < 0. || e[0].fract() != 0.)
            || st_xy.len() % 2 != 0 || stops.is_empty() || line_n.contains(&0)
            || net.apart.len() % 2 != 0 || net.passages.len() % 2 != 0
            || net.bus_n.iter().map(|&n| n as u64).sum::<u64>() * 2 != net.bus_pts.len() as u64 {
            return vec![];
        }
        let mut p = self.params(MIDDAY);
        let Ok(svc) = Service::from_snapshot(&p, st_xy, line_n, stops, times, tph, cars, &net) else { return vec![] };
        let Some(ends) = merged_times(&svc, entries.chunks_exact(2).map(|e| (e[0] as usize, e[1] as f32))) else { return vec![] };
        let Ok(fares) = prices.on(&mut p, &svc, km) else { return vec![] };
        let (_, g, _) = fares.free_flow(&svc, &p, &p);
        station_times(&svc, &p, &g, &ends)
    }

    /// Pack coordinates in. Cell index and centre x,y, then pairs of local
    /// snapshot station and final walk minutes. Empty outside the pack.
    pub fn travel_pin(&self, x: f32, y: f32) -> Vec<f64> {
        let Some(d) = self.nearest_cell(x, y) else { return vec![] };
        let mut out = vec![d as f64, self.city.x[d] as f64, self.city.y[d] as f64];
        if let (Some(sz), Some(svc)) = (&self.sz, &self.svc) {
            let mut walks = HashMap::new();
            self.travel_walks(sz, svc, d, |s, t| {
                walks.entry(s).and_modify(|best: &mut f32| *best = best.min(t)).or_insert(t);
            });
            if !walks.is_empty() {
                for (i, &s) in svc.st_map.iter().enumerate() {
                    if let Some(&t) = walks.get(&(s as usize)) {
                        out.extend([i as f64, t as f64]);
                    }
                }
            }
        }
        out
    }

    /// Visible cells in drawing order. Times in local snapshot station order
    /// (empty for walks alone). For a foreign pin, pass its centre in this
    /// frame and travel_walkable flags parallel to cells.
    pub fn travel_cells(&self, cells: &[u32], times: &[f32], pin: Option<u32>, x: f32, y: f32, walkable: &[u8]) -> Vec<f32> {
        let n = self.city.len();
        if cells.iter().any(|&c| c as usize >= n) || pin.map_or(walkable.len() != cells.len(), |d| d as usize >= n) {
            return vec![];
        }
        let transit = if times.is_empty() {
            None
        } else {
            let (Some(svc), Some(sz)) = (&self.svc, &self.sz) else { return vec![] };
            if times.len() != svc.st_map.len() {
                return vec![];
            }
            merged_times(svc, times.iter().copied().enumerate()).map(|t| (svc, sz, t))
        };
        let mut via = HashMap::new();
        let p = &self.base;
        cells.iter().enumerate().map(|(i, &cell)| {
            let o = cell as usize;
            let (distance, factor, apart) = match pin {
                Some(d) => self.cell_walk(p, o, d as usize),
                None => (self.cell_distance(o, x, y), 1.0, walkable[i] == 0),
            };
            let m = distance * factor;
            let mut best = if !apart && p.walk_trip_cost(m / 1000.0) < NO_WALK { p.walk_min(m) } else { f32::INFINITY };
            if let Some((svc, sz, t)) = &transit {
                let by_rail = || {
                    let mut v = f32::INFINITY;
                    self.travel_walks(sz, svc, o, |s, w| v = v.min(w + t[s]));
                    v
                };
                let u = sz.cell[o];
                best = best.min(if u == u32::MAX { by_rail() } else { *via.entry(u).or_insert_with(by_rail) });
            }
            best
        }).collect()
    }
}

#[cfg(test)]
mod tests;
