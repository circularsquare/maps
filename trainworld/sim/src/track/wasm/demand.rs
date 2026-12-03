//! The stations demand's snapshot is made of (T-3962, notes/T-3444-design/06-demand.md section 2): one row per stop
//! node of a constructed station, with its complex from the one rule (`Network::complexes`).

use super::*;
use crate::track::building;
use crate::track::complexes::Complexes;
use crate::track::net::{path_dir, path_edge, spread_face_swap, LoopKind, PlatformAt, PlatformId, FACE_LEFT, FACE_RIGHT, FACE_SIDES};
use std::collections::HashMap;

/// Numbers per row of `demand_stations`.
pub const DEMAND_ROW: usize = 7;
/// A row's flag: the stop node's platform touches a station building (a change there is quicker, T-2220).
pub const ROW_IN_BUILDING: u32 = 1;

impl Network {
    /// The stop nodes demand's snapshot rows are, in id order, and their complexes. While stations are nodes
    /// (T-3959) a stop node is its station's node and its id the station's; its point is the node.
    pub fn demand_rows(&self) -> (Complexes, Vec<u32>) {
        let cx = self.complexes(|m| self.station_built(m));
        let mut flags = vec![0u32; cx.stations.len()];
        for b in self.buildings.iter().flatten() {
            for m in building::members(self, &b.corners) {
                if let Ok(j) = cx.stations.binary_search(&m) {
                    flags[j] |= ROW_IN_BUILDING;
                }
            }
        }
        (cx, flags)
    }
}

#[wasm_bindgen]
impl TrackApi {
    /// Demand's station rows, `DEMAND_ROW` numbers each: id, x, y, level, platform length (m), complex (numbered by
    /// its first row), flags (`ROW_IN_BUILDING`).
    pub fn demand_stations(&self) -> Vec<f64> {
        let n = &self.w.net;
        let (cx, flags) = n.demand_rows();
        let mut out = Vec::with_capacity(DEMAND_ROW * cx.stations.len());
        for (j, &s) in cx.stations.iter().enumerate() {
            let i = s as usize;
            out.extend([s as f64, n.node_x[i], n.node_y[i], n.node_level[i].levels(), n.platform_len(s) as f64, cx.of[j] as f64, flags[j] as f64]);
        }
        out
    }

    /// T-3978 (decision 23): per running rail line and route node (`run * n + k`, as `line_span` numbers stops) that
    /// stops at an island platform edge, flat triples `[line, place, island_id]`. Two tracks facing each other across
    /// one island (adjacent lanes on a piece or side-by-side pieces, or a wedge pair) share a non-zero `island_id`.
    /// Empty when no constructed station has an island platform.
    pub fn demand_islands(&self) -> Vec<u32> {
        let net = &self.w.net;
        let any_faced = (0..net.node_count() as u32).any(|n| {
            net.node_ok(n)
                && net.station_built(n)
                && net.node_platforms(n).any(|(_, p)| matches!(p.at(), Some(PlatformAt::On { face, .. }) if face & FACE_SIDES != 0))
        });
        if !any_faced {
            return vec![];
        }
        let mut plat_island: HashMap<PlatformId, u32> = HashMap::new();
        let mut next_id = 1u32;
        for n in 0..net.node_count() as u32 {
            if !net.node_ok(n) || !net.station_built(n) || net.anchor_of(n).is_none() || net.spread_node(n) != n {
                continue;
            }
            let Some(sid) = net.station_of(n) else { continue };
            let mut plats: Vec<(PlatformId, u32, u8, u16)> = vec![];
            let mut anchors: Vec<(u32, f64, f64)> = vec![];
            for &m in net.station_nodes(sid) {
                if !net.station_built(m) {
                    continue;
                }
                let Some((e, mid)) = net.anchor_of(m) else { continue };
                if !net.edge_ok(e) {
                    continue;
                }
                anchors.push((e, mid, net.platform_len(m) as f64));
                for (pid, p) in net.node_platforms(m) {
                    let Some(PlatformAt::On { piece, key, mid: pm, face }) = p.at() else { continue };
                    if piece == e && face & FACE_SIDES != 0 {
                        plats.push((pid, piece, key, net.face_on_piece(piece, pm, face) & FACE_SIDES));
                    }
                }
            }
            if plats.is_empty() {
                continue;
            }
            let mut seen_edges: Vec<u32> = vec![];
            for (e, mid, plen) in anchors {
                if seen_edges.contains(&e) {
                    continue;
                }
                let (lanes, _) = net.lanes_around(e, mid, plen);
                for l in &lanes {
                    if !seen_edges.contains(&l.piece) {
                        seen_edges.push(l.piece);
                    }
                }
                let lane_p: Vec<Option<(PlatformId, u16)>> = lanes
                    .iter()
                    .map(|l| {
                        plats
                            .iter()
                            .find(|p| p.1 == l.piece && p.2 == l.key)
                            .map(|&(pid, _, _, f)| (pid, if l.turned { spread_face_swap(f) } else { f }))
                    })
                    .collect();
                for g in 0..lane_p.len().saturating_sub(1) {
                    if let (Some((pid_l, fl)), Some((pid_r, fr))) = (lane_p[g], lane_p[g + 1]) {
                        if fl & FACE_RIGHT != 0 && fr & FACE_LEFT != 0 {
                            let id = next_id;
                            next_id += 1;
                            plat_island.entry(pid_l).or_insert(id);
                            plat_island.entry(pid_r).or_insert(id);
                        }
                    }
                }
            }
        }
        let slot_plat = |node: u32, slot: u32| -> Option<PlatformId> {
            let (e, _) = net.anchor_of(node)?;
            let key = net.edge_recs.get(e as usize)?.recs().get(slot as usize)?.key;
            net.node_platforms(node)
                .find(|(_, p)| matches!(p.at(), Some(PlatformAt::On { piece, key: k, face, .. }) if piece == e && k == key && face & FACE_SIDES != 0))
                .map(|(pid, _)| pid)
        };
        for (na, nb, _, sa, sb, _, _, _, _) in self.station_islands_list() {
            if !net.station_built(na) || !net.station_built(nb) {
                continue;
            }
            if let (Some(pa), Some(pb)) = (slot_plat(na, sa), slot_plat(nb, sb)) {
                let id = plat_island.get(&pa).or_else(|| plat_island.get(&pb)).copied().unwrap_or_else(|| {
                    let id = next_id;
                    next_id += 1;
                    id
                });
                plat_island.entry(pa).or_insert(id);
                plat_island.entry(pb).or_insert(id);
            }
        }
        if plat_island.is_empty() {
            return vec![];
        }
        let mut out = vec![];
        for (l, ls) in self.w.svc.lines.iter().enumerate() {
            if !ls.running || ls.is_bus() || ls.stale(net) {
                continue;
            }
            let n0 = ls.run_stop_count(0);
            let circle = ls.kind == LoopKind::Circle;
            for r in 0..2 {
                if r == 1 && ls.one_way {
                    continue;
                }
                let run = &ls.runs[r];
                if run.segs.is_empty() {
                    continue;
                }
                let nr = ls.run_stop_count(r);
                let last = *run.segs.last().unwrap();
                for (k, &idx) in run.stop_idx.iter().enumerate().take(nr) {
                    if run.passes(k) {
                        continue;
                    }
                    let i = idx as usize;
                    let Some(&node) = run.nodes.get(i) else { continue };
                    let (side, x) = if i > 0 {
                        (net.d_arrive_side(run.segs[i - 1]), run.segs[i - 1])
                    } else if circle {
                        (net.d_arrive_side(last), last)
                    } else {
                        let p = net.d_pentry(run.segs[0]);
                        (net.port_side(path_edge(p), path_dir(p)), run.segs[0])
                    };
                    let side = if net.d_inner_to(x) { Some(0) } else { side };
                    let sp = if i == 0 && !circle {
                        net.first_stop_point(node, net.d_path_entry(x))
                    } else {
                        side.and_then(|sd| net.stop_point(node, sd, net.d_track(x.edge())))
                    };
                    if let Some(sp) = sp {
                        if let Some(&isl) = plat_island.get(&sp.platform) {
                            let place = if r == 0 { k } else { n0 + k };
                            out.extend([l as u32, place as u32, isl]);
                        }
                    }
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn route(a: &mut TrackApi, y: f64) {
        let ends = [0.0, 0.0, 0.0, y, 0.0, 0.0, 0.0, 2000.0, y, 0.0];
        assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    }
    fn station(a: &mut TrackApi, x: f64, y: f64) -> u32 {
        let n = &a.w.net;
        let e = (0..n.edge_count() as u32).filter(|&e| n.edge_ok(e)).min_by(|&p, &q| n.project(p, x, y).1.total_cmp(&n.project(q, x, y).1)).unwrap();
        assert_eq!(a.add_station(2, e, x, y, 200, "s".into()), 0, "{}", a.issues());
        let n = &a.w.net;
        (0..n.node_count() as u32).filter(|&k| n.is_station(k)).min_by(|&p, &q| {
            let d = |k: u32| (n.node_x[k as usize] - x).hypot(n.node_y[k as usize] - y);
            d(p).total_cmp(&d(q))
        }).unwrap()
    }

    /// T-3962: the partition demand reads and `complex_of` agree, by distance, by a link and by a building; a
    /// blueprint station joins nothing in demand's.
    #[test]
    fn t3962_partition_by_distance_link_and_building() {
        let mut a = TrackApi::new(-73.985, 40.758, true);
        a.set_cash(1e9);
        for y in [0.0, 400.0, 800.0, 1600.0] {
            route(&mut a, y);
        }
        let s1 = station(&mut a, 500.0, 0.0);
        let s2 = station(&mut a, 730.0, 0.0);
        let s3 = station(&mut a, 500.0, 400.0);
        let s4 = station(&mut a, 500.0, 800.0);
        let s5 = station(&mut a, 500.0, 1600.0);
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        let s6 = station(&mut a, 950.0, 0.0);
        assert_eq!(a.link_stations(s1, s3), 0, "{}", a.issues());
        assert_eq!(a.add_building(&[350.0, 780.0, 650.0, 780.0, 650.0, 1620.0, 350.0, 1620.0], String::new()), 0, "{}", a.issues());
        let net = &a.w.net;
        let all = net.complexes(|_| true);
        let of = |cx: &Complexes, s: u32| cx.of[cx.stations.binary_search(&s).unwrap()];
        assert_eq!(all.of, vec![0, 0, 0, 1, 1, 0], "s1 s2 s3 s6 one, s4 s5 one: {:?}", all.stations);
        for &s in &all.stations {
            let mut want: Vec<u32> = all.stations.iter().copied().filter(|&m| of(&all, m) == of(&all, s)).collect();
            let mut got = net.complex_of(s);
            assert_eq!(got[0], s);
            (want.sort(), got.sort());
            assert_eq!(got, want, "complex_of({s})");
        }
        let built = net.complexes(|m| net.station_built(m));
        assert!(!built.stations.contains(&s6));
        assert_eq!(built.of, vec![0, 0, 0, 1, 1]);
        let (rows, flags) = net.demand_rows();
        assert_eq!(rows.stations, vec![s1, s2, s3, s4, s5]);
        assert_eq!(flags, vec![0, 0, 0, 1, 1], "s4 and s5 touch the building");
        let flat = a.demand_stations();
        assert_eq!(flat.len(), 5 * DEMAND_ROW);
        assert_eq!(flat[0], s1 as f64);
    }

    /// T-3978: `demand_islands` gives both tracks of an island the same non-zero id, gives side platforms none,
    /// and gives a 4-track two-island station two distinct ids.
    #[test]
    fn t3978_demand_islands_for_island_and_side() {
        use crate::track::wasm::draw::{TEMPLATE_ISLAND, TEMPLATE_SIDE};
        let mut a = TrackApi::new(-73.985, 40.758, true);
        a.set_cash(1e9);
        let ends = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4000.0, 0.0, 0.0];
        assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
        let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
        assert_eq!(a.add_station_as(2, e, 1000.0, 0.0, 200, "Side".into(), TEMPLATE_SIDE, 2, 1000.0, 0.0), 0, "{}", a.issues());
        let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && a.w.net.project(e, 2500.0, 0.0).1 < 10.0).unwrap();
        assert_eq!(a.add_station_as(2, e, 2500.0, 0.0, 200, "Island".into(), TEMPLATE_ISLAND, 2, 2500.0, 0.0), 0, "{}", a.issues());
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        let sts: Vec<u32> = (0..a.w.net.node_count() as u32).filter(|&n| a.w.net.is_station(n)).collect();
        assert_eq!(sts.len(), 2);
        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, &sts, 6, 4, 2, 30.0, 180.0, 4, 0xff0000, "L1".into()), 0, "{}", a.issues());
        let isl = a.demand_islands();
        // Side is stop 0 (fwd 0, rev 3 -> no island); Island is stop 1 (fwd 1, rev 2 -> same non-zero id)
        assert_eq!(isl.len(), 6, "expected two island route nodes: {isl:?}");
        assert_eq!((isl[0], isl[1], isl[3], isl[4]), (l, 1, l, 2));
        assert!(isl[2] != 0 && isl[2] == isl[5], "both edges of the island share one non-zero id: {isl:?}");
    }
}

/// T-3962: how long demand's rows take on a real network: `TW_NET=<network bytes> cargo test t3962_rows_time -- --ignored`.
#[cfg(test)]
#[test]
#[ignore]
fn t3962_rows_time() {
    let bytes = std::fs::read(std::env::var("TW_NET").unwrap()).unwrap();
    let mut a = TrackApi::new(0.0, 0.0, true);
    assert!(a.load(&bytes));
    let t = std::time::Instant::now();
    let rows = a.demand_stations();
    let first = t.elapsed().as_secs_f64() * 1e3;
    let t = std::time::Instant::now();
    for _ in 0..10 {
        assert_eq!(a.demand_stations(), rows);
    }
    eprintln!("{} rows, {first:.1} ms first, {:.2} ms each after", rows.len() / DEMAND_ROW, t.elapsed().as_secs_f64() * 1e2);
}
