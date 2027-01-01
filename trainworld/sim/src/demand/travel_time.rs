//! Travel time to here (docs/ui-demand-views.md). Snapshot indices cross the
//! worker boundary because each population merges its own demand stations.

use super::api::{DemandApi, FareIn, FareInputs, NetIn, Service};
use super::intercity::MIDDAY;
use super::kernel::*;
use super::trip::zone_density;
use std::collections::HashMap;
use wasm_bindgen::prelude::*;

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
    fn travel_access(&self, svc: &Service) -> Access {
        build_access(&self.city, &Self::period_net(svc, 0), &self.base)
    }
}

#[wasm_bindgen]
impl DemandApi {
    /// Pairs of cluster snapshot station and final walk minutes. The installed
    /// market may still be on the previous edit, and the city omits distant lines.
    #[allow(clippy::too_many_arguments)]
    pub fn travel_stations(&self, entries: &[f64], st_xy: &[f32], line_n: &[u32], stops: &[u32], times: &[f32],
        tph: &[f32], cars: &[f32], net: NetIn, prices: FareIn) -> Vec<f32> {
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
        if prices.limit.len() != 2 || (!prices.st.is_empty() && prices.st.len() != svc.st_map.len())
            || (!prices.pass_off.is_empty() && prices.pass_off.len() != svc.real_rn() + 1) {
            return vec![];
        }
        let mut fares = FareInputs::default();
        if fares.apply(&mut p, Some(&svc), prices, &mut false).is_err() { return vec![] }
        let (_, g, _) = fares.free_flow(&svc, &p, &p);
        station_times(&svc, &p, &g, &ends)
    }

    /// Pack coordinates in. Cell index and centre x,y, then pairs of local
    /// snapshot station and final walk minutes. Empty outside the pack.
    pub fn travel_pin(&self, x: f32, y: f32) -> Vec<f64> {
        let Some(d) = self.nearest_cell(x, y) else { return vec![] };
        let mut out = vec![d as f64, self.city.x[d] as f64, self.city.y[d] as f64];
        if let Some(svc) = &self.svc {
            let acc = self.travel_access(svc);
            let mut walks = HashMap::new();
            for k in acc.of(d) {
                let t = acc.walk[k];
                walks.entry(acc.st[k]).and_modify(|best: &mut f32| *best = best.min(t)).or_insert(t);
            }
            if !walks.is_empty() {
                for (i, s) in svc.st_map.iter().enumerate() {
                    if let Some(&t) = walks.get(s) {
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
            let Some(svc) = &self.svc else { return vec![] };
            if times.len() != svc.st_map.len() {
                return vec![];
            }
            merged_times(svc, times.iter().copied().enumerate()).map(|t| (self.travel_access(svc), t))
        };
        let p = &self.base;
        cells.iter().enumerate().map(|(i, &cell)| {
            let o = cell as usize;
            let (distance, factor, apart) = match pin {
                Some(d) => self.cell_walk(p, o, d as usize),
                None => (self.cell_distance(o, x, y), 1.0, walkable[i] == 0),
            };
            let m = distance * factor;
            let mut best = if !apart && p.walk_trip_cost(m / 1000.0) < NO_WALK { p.walk_min(m) } else { f32::INFINITY };
            if let Some((acc, t)) = &transit {
                for k in acc.of(o) {
                    best = best.min(acc.walk[k] + t[acc.st[k] as usize]);
                }
            }
            best
        }).collect()
    }

    /// Minutes by car from each of `cells` to cell `pin`: the trip explorer's drive and its Parking together, infinite on another
    /// land part. Empty outside the pack.
    pub fn travel_drives(&self, cells: &[u32], pin: u32) -> Vec<f32> {
        let (n, d, p) = (self.city.len(), pin as usize, &self.base);
        if d >= n || cells.iter().any(|&c| c as usize >= n) {
            return vec![];
        }
        let j = self.z.cell_zone[d] as usize;
        let (there, park) = (p.place_min_per_km(zone_density(&self.z, j)), self.travel_park(pin));
        cells.iter().map(|&cell| {
            let (distance, _, apart) = self.cell_walk(p, cell as usize, d);
            if apart {
                return f32::INFINITY;
            }
            let i = self.z.cell_zone[cell as usize] as usize;
            let here = p.place_min_per_km(zone_density(&self.z, i));
            p.drive_min_f(distance, p.drive_factor(i, j), here, there) + park + self.cell_home_park(p, cell as usize)
        }).collect()
    }

    /// The part of that Parking paid at cell `pin`, whatever the trip's start, in perceived minutes. 0 outside the pack.
    pub fn travel_park(&self, pin: u32) -> f32 {
        let zone = self.z.cell_zone.get(pin as usize);
        zone.map_or(0.0, |&j| self.base.park_mean(&self.z, j as usize) - self.base.car_own_min())
    }
}

#[cfg(test)]
mod tests;
