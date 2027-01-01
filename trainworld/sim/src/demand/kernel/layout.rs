//! What a network's graphs are built from: its route nodes, and the walks between its stations.

use super::*;

/// The route nodes in the kernel's order: each line's stops, then its stops reversed.
pub(crate) struct RouteStops {
    pub(crate) station: Vec<u32>,
    pub(crate) line: Vec<u32>,
    /// The route node its trains ride on to, `NONE` where they turn back.
    pub(crate) next: Vec<u32>,
    /// Where a train carries on into another run's first stop (T-6632): nobody boards there, since the target's first
    /// route node has the same trains.
    pub(crate) on: Vec<bool>,
    /// Its stop, an index into `line_stops`.
    pub(crate) stop: Vec<u32>,
}

pub(crate) fn route_stops(net: &Network) -> RouteStops {
    let nr = 2 * net.line_stops.len();
    let mut out = RouteStops { station: Vec::with_capacity(nr), line: Vec::with_capacity(nr), next: Vec::with_capacity(nr), on: Vec::with_capacity(nr), stop: Vec::with_capacity(nr) };
    for l in 0..net.n_lines() {
        let (a, b) = (net.line_off[l] as usize, net.line_off[l + 1] as usize);
        let on = net.line_on.get(l).copied().unwrap_or([NONE; 2]);
        for (dir, &to) in on.iter().enumerate() {
            let next_on = if to == NONE { NONE } else {
                let (tl, td) = ((to >> 1) as usize, to & 1);
                2 * net.line_off[tl] + td * (net.line_off[tl + 1] - net.line_off[tl])
            };
            for i in 0..b - a {
                let k = if dir == 0 { a + i } else { b - 1 - i };
                let last = i + 1 == b - a;
                // T-3348: the reverse run may stop at a platform beside the listed stop, its own
                // station's (so at that station's position)
                out.station.push(if dir == 0 { net.line_stops[k] } else { net.back_stop(k) });
                out.next.push(if last { next_on } else { out.line.len() as u32 + 1 });
                out.line.push(l as u32);
                out.on.push(last && next_on != NONE);
                out.stop.push(k as u32);
            }
        }
    }
    out
}

/// Per station, the stations riders walk to from it, to change or before their first train: those nearby, and every
/// other station of its complex however far (T-161).
pub(crate) fn station_walks(net: &Network, p: &Params) -> Vec<Vec<u32>> {
    let s = net.n_stations();
    // T-4079: a bus stop's walks reach less far
    let cut2 = |a: usize, b: usize| net.walk_reach_m(a, b, p.xfer_walk_m).powi(2);
    let bw = net.bus_walks.as_deref();
    let merged = |a: usize| bw.is_some_and(|w| w.merged(a));
    let d2 = |a, b| net.walk_d2(a, b, (0., 0.));
    let mut near: Vec<Vec<u32>> = vec![vec![]; s];
    // T-4048: two stations the player separated are no walk apart
    let apart = |a: usize, b: u32| !net.st_apart.is_empty() && net.st_apart.binary_search(&[(a as u32).min(b), (a as u32).max(b)]).is_ok();
    if p.xfer_walk_m > 0.0 && s > 1 {
        let grid = StationGrid::new(net, p.xfer_walk_m, p.xfer_walk_m);
        for a in 0..s {
            grid.near(net.plane, net.st_x[a], net.st_y[a], |b| {
                if b as usize != a && !merged(a) && !merged(b as usize) && d2(a, b as usize) <= cut2(a, b as usize) && !apart(a, b) {
                    near[a].push(b);
                }
            });
        }
        for (a, b) in bw.into_iter().flat_map(|w| w.pairs()) {
            if d2(a as usize, b as usize) <= cut2(a as usize, b as usize) && !apart(a as usize, b) {
                near[a as usize].push(b);
            }
        }
    }
    if net.st_group.len() == s {
        for members in complex_members(&net.st_group) {
            for &a in &members {
                for &b in &members {
                    // any two of a complex walk once: the walk limit's edge where it gave one, else this one (T-4048:
                    // a separated pair that a passage, a building or a third station joins again has none from it)
                    if a != b && !near[a as usize].contains(&b) {
                        near[a as usize].push(b);
                    }
                }
            }
        }
    }
    near
}

/// Whether riders who ride from `a` to `b` can ride back at some time of the day, or `b` to `a`: the two stations share
/// a group of `way_back` (`Service::way_back`; empty where every station does).
#[inline(always)]
pub fn rides_back(way_back: &[u32], a: usize, b: usize) -> bool {
    way_back.is_empty() || way_back[a] == way_back[b]
}

/// The stations of each complex with more than one (`Network::st_group`), in station order.
pub fn complex_members(group: &[u32]) -> Vec<Vec<u32>> {
    let mut by: HashMap<u32, Vec<u32>> = HashMap::new();
    for (st, &g) in group.iter().enumerate() {
        by.entry(g).or_default().push(st as u32);
    }
    let mut out: Vec<Vec<u32>> = by.into_values().filter(|m| m.len() > 1).collect();
    out.sort_unstable_by_key(|m| m[0]);
    out
}
