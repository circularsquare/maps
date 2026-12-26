//! The stations demand's snapshot is made of (T-3962, notes/T-3444-design/06-demand.md section 2): one row per stop
//! node of a constructed station, with its complex from the one rule (`Network::complexes`).

use super::*;
use crate::track::building;
use crate::track::complexes::Complexes;
use crate::track::net::{face_blueprint, path_dir, path_edge, spread_face_swap, LoopKind, PlatformAt, PlatformId, FACE_LEFT, FACE_RIGHT, FACE_SIDES};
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
                && net.node_platforms(n).any(|(_, p)| matches!(p.at(), Some(PlatformAt::On { face, .. }) if !face_blueprint(face) && face & FACE_SIDES != 0))
        });
        if !any_faced {
            return vec![];
        }
        // Key union-find by `(PlatformId, piece-local face)` so a two-sided middle track never transitively merges
        // two separate islands into one.
        type EdgeKey = (PlatformId, u16);
        let mut parent: HashMap<EdgeKey, EdgeKey> = HashMap::new();
        let find = |p: &mut HashMap<EdgeKey, EdgeKey>, mut x: EdgeKey| -> EdgeKey {
            let mut root = x;
            while let Some(&q) = p.get(&root) {
                if q == root {
                    break;
                }
                root = q;
            }
            while let Some(&q) = p.get(&x) {
                if q == root {
                    break;
                }
                p.insert(x, root);
                x = q;
            }
            root
        };
        let union = |p: &mut HashMap<EdgeKey, EdgeKey>, a: EdgeKey, b: EdgeKey| {
            p.entry(a).or_insert(a);
            p.entry(b).or_insert(b);
            let ra = find(p, a);
            let rb = find(p, b);
            if ra != rb {
                p.insert(rb, ra);
            }
        };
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
                    let Some(PlatformAt::On { piece, key, face, .. }) = p.at() else { continue };
                    if piece == e && !face_blueprint(face) && face & FACE_SIDES != 0 {
                        plats.push((pid, piece, key, face & FACE_SIDES));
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
                let lane_p: Vec<Option<(PlatformId, u16, bool)>> = lanes
                    .iter()
                    .map(|l| {
                        plats
                            .iter()
                            .find(|p| p.1 == l.piece && p.2 == l.key)
                            .map(|&(pid, _, _, f)| (pid, if l.turned { spread_face_swap(f) } else { f }, l.turned))
                    })
                    .collect();
                for g in 0..lane_p.len().saturating_sub(1) {
                    if let (Some((pid_l, fl, tl)), Some((pid_r, fr, tr))) = (lane_p[g], lane_p[g + 1]) {
                        if fl & FACE_RIGHT != 0 && fr & FACE_LEFT != 0 {
                            let side_l = if tl { FACE_LEFT } else { FACE_RIGHT };
                            let side_r = if tr { FACE_RIGHT } else { FACE_LEFT };
                            union(&mut parent, (pid_l, side_l), (pid_r, side_r));
                        }
                    }
                }
            }
        }
        let slot_plat = |node: u32, slot: u32| -> Option<PlatformId> {
            let (e, _) = net.anchor_of(node)?;
            let key = net.edge_recs.get(e as usize)?.recs().get(slot as usize)?.key;
            net.node_platforms(node)
                .find(|(_, p)| matches!(p.at(), Some(PlatformAt::On { piece, key: k, face, .. }) if piece == e && k == key && !face_blueprint(face) && face & FACE_SIDES != 0))
                .map(|(pid, _)| pid)
        };
        for (na, nb, _, sa, sb, _, _, _, _, fa, fb) in self.station_islands_list() {
            if !net.station_built(na) || !net.station_built(nb) {
                continue;
            }
            if let (Some(pa), Some(pb)) = (slot_plat(na, sa), slot_plat(nb, sb)) {
                union(&mut parent, (pa, fa), (pb, fb));
            }
        }
        if parent.is_empty() {
            return vec![];
        }
        let mut root_id: HashMap<EdgeKey, u32> = HashMap::new();
        let mut next_id = 1u32;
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
                        if let Some(side) = [FACE_LEFT, FACE_RIGHT].into_iter().find(|&s| parent.contains_key(&(sp.platform, s))) {
                            let root = find(&mut parent, (sp.platform, side));
                            let isl = *root_id.entry(root).or_insert_with(|| {
                                let id = next_id;
                                next_id += 1;
                                id
                            });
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
    use crate::track::tests;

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

    #[test]
    fn t7290_facing_buffers_need_a_saved_passage() {
        let mut a = TrackApi::new(0.0, 0.0, true);
        let [l, p, q, r] = [-1000.0, 0.0, 230.0, 1230.0].map(|x| tests::node(&mut a.w, x, 0.0, 0));
        tests::edge(&mut a.w, l, p, &[], 0).unwrap();
        tests::edge(&mut a.w, q, r, &[], 0).unwrap();
        for n in [p, q] {
            tests::station(&mut a.w, n, 200);
        }
        let mut b = TrackApi::new(0.0, 0.0, true);
        assert!(b.load(&a.save()), "{}", b.issues());
        assert_eq!(b.w.net.demand_rows().0.of, [0, 1]);
        assert!(b.station_links().is_empty());

        b.set_cash(1e9);
        assert_eq!(b.link_stations(p, q), 0, "{}", b.issues());
        assert!(a.load(&b.save()), "{}", a.issues());
        assert_eq!(a.station_links(), [p, q]);
        assert_eq!(a.w.net.demand_rows().0.of, [0, 0]);
    }

    fn curved_anchor() -> (TrackApi, u32) {
        let mut a = TrackApi::new(0.0, 0.0, true);
        let ends = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4000.0, 4000.0, 0.0];
        assert_eq!(a.add_route(&ends, &[4000.0, 0.0, 1000.0, 0.0], 2, false), 0, "{}", a.issues());
        let n = station(&mut a, 3707.1, 292.9);
        (a, n)
    }

    #[test]
    fn t7290_anchor_across_a_joint() {
        let (mut a, n) = curved_anchor();
        let (edge, mid) = a.w.net.anchor_of(n).unwrap();
        let node = a.w.net.alloc_node();
        let new_edge = a.w.net.alloc_edge();
        a.w.apply(Op::Split { edge, s: mid + 40.0, node, new_edge }).unwrap();
        let net = &a.w.net;
        let (piece, mid) = net.anchor_of(n).unwrap();
        assert_eq!(piece, edge);
        let past = mid + 100.0 - net.edge_len[edge as usize];
        assert!(past > 0.0);
        let (x, y, _) = crate::track::geom::pos_at(net.edge_pieces(new_edge), past);
        let line = building::platform_line(net, n);
        let tip = line.last().unwrap();
        assert!((tip[0] - x).hypot(tip[1] - y) < 1e-6);
    }

    #[test]
    fn t7290_anchor_follows_its_curve() {
        let (mut a, n) = curved_anchor();
        let net = &a.w.net;
        let (piece, mid) = net.anchor_of(n).unwrap();
        let line = building::platform_line(net, n);
        for (p, s) in [(line[0], mid - 100.0), (*line.last().unwrap(), mid + 100.0)] {
            let (x, y, _) = crate::track::geom::pos_at(net.edge_pieces(piece), s);
            assert!((p[0] - x).hypot(p[1] - y) < 1e-6);
        }
        // The other platform starts 48 m outside the tangent's tip, over 50 m outside the curve.
        let (x, y, th) = crate::track::geom::pos_at(net.edge_pieces(piece), mid);
        let [p, q] = [100.0, 1100.0].map(|d| {
            tests::node(&mut a.w, x + d * th.cos() + 48.0 * th.sin(), y + d * th.sin() - 48.0 * th.cos(), 0)
        });
        tests::edge(&mut a.w, p, q, &[], 0).unwrap();
        tests::station(&mut a.w, p, 200);
        assert!(!a.w.net.complexes(|_| true).same(n, p));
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
        a.set_auto_crossovers(true);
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
        // (its turnbacks are laid as blueprints: built, the line runs)
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        let isl = a.demand_islands();
        // Side is stop 0 (fwd 0, rev 3 -> no island); Island is stop 1 (fwd 1, rev 2 -> same non-zero id)
        assert_eq!(isl.len(), 6, "expected two island route nodes: {isl:?}");
        assert_eq!((isl[0], isl[1], isl[3], isl[4]), (l, 1, l, 2));
        assert!(isl[2] != 0 && isl[2] == isl[5], "both edges of the island share one non-zero id: {isl:?}");
    }

    /// T-5166: side-keyed union-find in `demand_islands` keeps separate islands distinct across a two-sided middle
    /// track (3-track double-island and two joined 2-track island stations) and on a 4-track two-island station,
    /// while giving two joined facing side-platform tracks one shared island id.
    #[test]
    fn t5166_demand_islands_union_find() {
        use crate::track::wasm::draw::{TEMPLATE_ISLAND, TEMPLATE_SIDE};
        // 1. 3-track double-island: lane 0 (right) - island A - lane 1 (both sides) - island B - lane 2 (left)
        let mut a = TrackApi::new(-73.985, 40.758, true);
        a.set_auto_crossovers(true);
        a.set_cash(1e9);
        let ends = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4000.0, 0.0, 0.0];
        assert_eq!(a.add_route(&ends, &[], 3, false), 0, "{}", a.issues());
        let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
        assert_eq!(a.set_tracks_way(&[e], &[0], &[3]), 0, "{}", a.issues());
        assert_eq!(a.add_station_as(2, e, 1000.0, 0.0, 200, "A".into(), TEMPLATE_ISLAND, 3, 1000.0, 0.0), 0, "{}", a.issues());
        let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && a.w.net.project(e, 2500.0, 0.0).1 < 10.0).unwrap();
        assert_eq!(a.add_station_as(2, e, 2500.0, 0.0, 200, "B".into(), TEMPLATE_ISLAND, 3, 2500.0, 0.0), 0, "{}", a.issues());
        let sts: Vec<u32> = (0..a.w.net.node_count() as u32).filter(|&n| a.w.net.is_station(n)).collect();
        assert_eq!(sts.len(), 2);
        let plat_id_for = |api: &TrackApi, node: u32, key: u8| -> u32 {
            api.w.net.node_platforms(node)
                .find_map(|(pid, p)| matches!(p.at(), Some(PlatformAt::On { key: k, .. }) if k == key).then_some(pid.0))
                .expect("platform id for key")
        };
        // On station B, put platforms on both sides of the middle lane (1) and facing left on the far lane (2).
        let (eb, midb) = a.w.net.anchor_of(sts[1]).unwrap();
        let (lanes, _) = a.w.net.lanes_around(eb, midb, 200.0);
        assert_eq!(lanes.len(), 3);
        let p1 = plat_id_for(&a, sts[1], lanes[1].key);
        let p2 = plat_id_for(&a, sts[1], lanes[2].key);
        assert_eq!(a.set_platform_edges(sts[1], p1, 0.0, 1, 1), 0, "{}", a.issues());
        assert_eq!(a.set_platform_edges(sts[1], p2, 0.0, 1, 0), 0, "{}", a.issues());
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        let l0 = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l0, &sts, 6, 4, 2, 30.0, 180.0, 4, 0xff0000, "L0".into()), 0, "{}", a.issues());
        let l1 = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l1, &sts, 6, 4, 2, 30.0, 180.0, 4, 0x00ff00, "L1".into()), 0, "{}", a.issues());
        let l2 = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l2, &sts, 6, 4, 2, 30.0, 180.0, 4, 0x0000ff, "L2".into()), 0, "{}", a.issues());
        // Pin each line to a distinct lane (0, 1, 2) at station B so all three lanes are exercised.
        let side_b = a.w.net.arrive_side(*a.w.net.line_path(l0).last().unwrap()).unwrap() as u32;
        for (l, k) in [(l0, lanes[0].key), (l1, lanes[1].key), (l2, lanes[2].key)] {
            if crate::track::net::path_key(*a.w.net.line_path(l).last().unwrap()) != k {
                assert_eq!(a.platform_stop(l, sts[1], side_b, k as u32), 0, "platform_stop({l}, lane key {k}): {}", a.issues());
            }
            assert_eq!(a.set_line_exact(l, true), 0, "{}", a.issues());
        }
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        let isl = a.demand_islands();
        let id_at = |line: u32, place: u32| -> Option<u32> {
            isl.chunks_exact(3).find(|c| c[0] == line && c[1] == place).map(|c| c[2])
        };
        let b_lane0 = id_at(l0, 1).expect("lane 0 at B");
        let b_lane1 = id_at(l1, 1).expect("lane 1 at B");
        let b_lane2 = id_at(l2, 1).expect("lane 2 at B");
        assert!(b_lane0 != 0 && b_lane2 != 0 && b_lane0 != b_lane2,
            "outer tracks across a two-sided middle track stay on separate islands: {:?}", (b_lane0, b_lane1, b_lane2));
        assert!(b_lane1 == b_lane0 || b_lane1 == b_lane2,
            "middle track shares one of its adjacent islands: {:?}", (b_lane0, b_lane1, b_lane2));

        // 2. 4-track two-island: lanes 0-1 and lanes 2-3 have two separate islands (no shared middle platform).
        let mut q = TrackApi::new(-73.985, 40.758, true);
        q.set_auto_crossovers(true);
        q.set_quad_by_direction(true);
        q.set_cash(1e9);
        assert_eq!(q.add_route(&ends, &[], 4, false), 0, "{}", q.issues());
        let eq = (0..q.w.net.edge_count() as u32).find(|&e| q.w.net.edge_ok(e)).unwrap();
        assert_eq!(q.set_tracks_way(&[eq, eq], &[0, 1], &[3, 3]), 0, "{}", q.issues());
        assert_eq!(q.add_station_as(2, eq, 1000.0, 0.0, 200, "QA".into(), TEMPLATE_ISLAND, 4, 1000.0, 0.0), 0, "{}", q.issues());
        let eq = (0..q.w.net.edge_count() as u32).find(|&e| q.w.net.edge_ok(e) && q.w.net.project(e, 2500.0, 0.0).1 < 10.0).unwrap();
        assert_eq!(q.add_station_as(2, eq, 2500.0, 0.0, 200, "QB".into(), TEMPLATE_ISLAND, 4, 2500.0, 0.0), 0, "{}", q.issues());
        assert_eq!(q.construct_all(), 0, "{}", q.issues());
        let qsts: Vec<u32> = (0..q.w.net.node_count() as u32).filter(|&n| q.w.net.is_station(n)).collect();
        let (eqb, qmid) = q.w.net.anchor_of(qsts[1]).unwrap();
        let (qlanes, _) = q.w.net.lanes_around(eqb, qmid, 200.0);
        assert_eq!(qlanes.len(), 4);
        let mut ql = [0u32; 4];
        for i in 0..4 {
            ql[i] = q.new_line_id();
            assert_eq!(q.set_line_with_trains(ql[i], &qsts, 6, 4, 2, 30.0, 180.0, 4, 0x111111 * (i as u32 + 1), format!("QL{i}")), 0, "{}", q.issues());
        }
        let qside = q.w.net.arrive_side(*q.w.net.line_path(ql[0]).last().unwrap()).unwrap() as u32;
        for i in 0..4 {
            if crate::track::net::path_key(*q.w.net.line_path(ql[i]).last().unwrap()) != qlanes[i].key {
                assert_eq!(q.platform_stop(ql[i], qsts[1], qside, qlanes[i].key as u32), 0, "platform_stop(ql[{i}]): {}", q.issues());
            }
            assert_eq!(q.set_line_exact(ql[i], true), 0, "{}", q.issues());
        }
        assert_eq!(q.construct_all(), 0, "{}", q.issues());
        let qisl = q.demand_islands();
        let qid = |line: u32, place: u32| -> Option<u32> {
            qisl.chunks_exact(3).find(|c| c[0] == line && c[1] == place).map(|c| c[2])
        };
        let (i0, i1, i2, i3) = (qid(ql[0], 1).unwrap(), qid(ql[1], 1).unwrap(), qid(ql[2], 1).unwrap(), qid(ql[3], 1).unwrap());
        assert_eq!(i0, i1, "first island pair shares id");
        assert_eq!(i2, i3, "second island pair shares id");
        assert_ne!(i0, i2, "two separate islands on a 4-track station keep distinct ids");

        // 3. Two joined 2-track island stations facing across a joined island merge their island roots.
        let mut j = TrackApi::new(-73.985, 40.758, true);
        j.set_auto_crossovers(true);
        j.set_cash(1e9);
        let k = j.w.net.k_at(0.0);
        let y1 = 24.0 * k;
        let ends0 = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4000.0, 0.0, 0.0];
        let ends1 = [0.0, 0.0, 0.0, y1, 0.0, 0.0, 0.0, 4000.0, y1, 0.0];
        assert_eq!(j.add_route(&ends0, &[], 2, false), 0, "{}", j.issues());
        assert_eq!(j.add_route(&ends1, &[], 2, false), 0, "{}", j.issues());
        let e0 = (0..j.w.net.edge_count() as u32).find(|&e| j.w.net.edge_ok(e) && j.w.net.project(e, 1500.0, 0.0).1 < 2.0).unwrap();
        let e1 = (0..j.w.net.edge_count() as u32).find(|&e| j.w.net.edge_ok(e) && j.w.net.project(e, 1500.0, y1).1 < 2.0).unwrap();
        assert_eq!(j.add_station_as(2, e0, 800.0, 0.0, 200, "S0A".into(), TEMPLATE_ISLAND, 2, 800.0, 0.0), 0, "{}", j.issues());
        assert_eq!(j.add_station_as(2, e0, 2000.0, 0.0, 200, "S0B".into(), TEMPLATE_ISLAND, 2, 2000.0, 0.0), 0, "{}", j.issues());
        assert_eq!(j.add_station_as(2, e1, 800.0, y1, 200, "S1A".into(), TEMPLATE_ISLAND, 2, 800.0, y1), 0, "{}", j.issues());
        assert_eq!(j.add_station_as(2, e1, 2000.0, y1, 200, "S1B".into(), TEMPLATE_ISLAND, 2, 2000.0, y1), 0, "{}", j.issues());
        let jsts: Vec<u32> = (0..j.w.net.node_count() as u32).filter(|&n| j.w.net.is_station(n)).collect();
        let s0b = *jsts.iter().find(|&&n| (j.w.net.node_x[n as usize] - 2000.0).abs() < 20.0 && j.w.net.node_y[n as usize].abs() < 5.0).unwrap();
        let s1b = *jsts.iter().find(|&&n| (j.w.net.node_x[n as usize] - 2000.0).abs() < 20.0 && (j.w.net.node_y[n as usize] - y1).abs() < 5.0).unwrap();
        let s0a = *jsts.iter().find(|&&n| (j.w.net.node_x[n as usize] - 800.0).abs() < 20.0 && j.w.net.node_y[n as usize].abs() < 5.0).unwrap();
        let s1a = *jsts.iter().find(|&&n| (j.w.net.node_x[n as usize] - 800.0).abs() < 20.0 && (j.w.net.node_y[n as usize] - y1).abs() < 5.0).unwrap();
        // Give the two facing outer tracks (slot 0 of y=0 and slot 1 of y=y1) platforms on both sides so each
        // station keeps its internal island AND they face each other across the joined island.
        let (es0, ms0) = j.w.net.anchor_of(s0b).unwrap();
        let (l0, _) = j.w.net.lanes_around(es0, ms0, 200.0);
        let (es1, ms1) = j.w.net.anchor_of(s1b).unwrap();
        let (l1j, _) = j.w.net.lanes_around(es1, ms1, 200.0);
        let jp0 = plat_id_for(&j, s0b, l0[0].key);
        let jp1 = plat_id_for(&j, s1b, l1j[1].key);
        assert_eq!(j.set_platform_edges(s0b, jp0, 0.0, 1, 1), 0, "{}", j.issues());
        assert_eq!(j.set_platform_edges(s1b, jp1, 0.0, 1, 1), 0, "{}", j.issues());
        assert_eq!(j.construct_all(), 0, "{}", j.issues());
        assert_eq!(j.join_station(s1b, s0b), 0, "{}", j.issues());
        assert!(!j.station_islands().is_empty(), "joined facing stations should form a joined island");
        let jl0 = j.new_line_id();
        assert_eq!(j.set_line_with_trains(jl0, &[s0a, s0b], 6, 4, 2, 30.0, 180.0, 4, 0xff0000, "JL0".into()), 0, "{}", j.issues());
        let jl1 = j.new_line_id();
        assert_eq!(j.set_line_with_trains(jl1, &[s1a, s1b], 6, 4, 2, 30.0, 180.0, 4, 0x00ff00, "JL1".into()), 0, "{}", j.issues());
        assert_eq!(j.construct_all(), 0, "{}", j.issues());
        let jisl = j.demand_islands();
        let jid = |line: u32, place: u32| -> Option<u32> {
            jisl.chunks_exact(3).find(|c| c[0] == line && c[1] == place).map(|c| c[2])
        };
        let (j0_fwd, j0_rev) = (jid(jl0, 1).unwrap(), jid(jl0, 2).unwrap());
        let (j1_fwd, j1_rev) = (jid(jl1, 1).unwrap(), jid(jl1, 2).unwrap());
        assert!(j0_fwd != 0 && j0_rev != 0 && j1_fwd != 0 && j1_rev != 0,
            "all stops on joined island stations have non-zero ids: {:?}", (j0_fwd, j0_rev, j1_fwd, j1_rev));
        // The two far outer tracks (each on only its station's internal island) must not merge across the middle.
        assert!(j0_fwd != j1_rev || j0_rev != j1_fwd,
            "separate internal islands of joined stations must not all collapse into one id: {:?}", (j0_fwd, j0_rev, j1_fwd, j1_rev));
        assert!(!(j0_fwd == j0_rev && j0_rev == j1_fwd && j1_fwd == j1_rev),
            "joined 2-track island stations must not collapse all 4 tracks into one island: {:?}", (j0_fwd, j0_rev, j1_fwd, j1_rev));

        // 4. Two joined 2-track side-platform through stations facing across a joined island share that island on the
        // facing outer tracks while keeping the non-facing outer tracks off any island.
        let mut s = TrackApi::new(-73.985, 40.758, true);
        s.set_auto_crossovers(true);
        s.set_cash(1e9);
        assert_eq!(s.add_route(&ends0, &[], 2, false), 0, "{}", s.issues());
        assert_eq!(s.add_route(&ends1, &[], 2, false), 0, "{}", s.issues());
        let se0 = (0..s.w.net.edge_count() as u32).find(|&e| s.w.net.edge_ok(e) && s.w.net.project(e, 1500.0, 0.0).1 < 2.0).unwrap();
        let se1 = (0..s.w.net.edge_count() as u32).find(|&e| s.w.net.edge_ok(e) && s.w.net.project(e, 1500.0, y1).1 < 2.0).unwrap();
        for (x, nm) in [(800.0, "S0A"), (2000.0, "S0B"), (3200.0, "S0C")] {
            assert_eq!(s.add_station_as(2, se0, x, 0.0, 200, nm.into(), TEMPLATE_SIDE, 2, x, 0.0), 0, "{}", s.issues());
        }
        for (x, nm) in [(800.0, "S1A"), (2000.0, "S1B"), (3200.0, "S1C")] {
            assert_eq!(s.add_station_as(2, se1, x, y1, 200, nm.into(), TEMPLATE_SIDE, 2, x, y1), 0, "{}", s.issues());
        }
        assert_eq!(s.construct_all(), 0, "{}", s.issues());
        let ssts: Vec<u32> = (0..s.w.net.node_count() as u32).filter(|&n| s.w.net.is_station(n)).collect();
        let find_st = |x: f64, y: f64| -> u32 {
            *ssts.iter().find(|&&n| (s.w.net.node_x[n as usize] - x).abs() < 20.0 && (s.w.net.node_y[n as usize] - y).abs() < 5.0).unwrap()
        };
        let (ss0a, ss0b, ss0c) = (find_st(800.0, 0.0), find_st(2000.0, 0.0), find_st(3200.0, 0.0));
        let (ss1a, ss1b, ss1c) = (find_st(800.0, y1), find_st(2000.0, y1), find_st(3200.0, y1));
        if s.w.net.station_of(ss0b) != s.w.net.station_of(ss1b) {
            assert_eq!(s.join_station(ss1b, ss0b), 0, "{}", s.issues());
        }
        assert!(!s.station_islands().is_empty(), "joined facing side stations should form a joined island");
        let sl0 = s.new_line_id();
        assert_eq!(s.set_line_with_trains(sl0, &[ss0a, ss0b, ss0c], 6, 4, 2, 30.0, 180.0, 4, 0xff0000, "SL0".into()), 0, "{}", s.issues());
        let sl1 = s.new_line_id();
        assert_eq!(s.set_line_with_trains(sl1, &[ss1a, ss1b, ss1c], 6, 4, 2, 30.0, 180.0, 4, 0x00ff00, "SL1".into()), 0, "{}", s.issues());
        assert_eq!(s.construct_all(), 0, "{}", s.issues());
        let sisl = s.demand_islands();
        let sid = |line: u32, place: u32| -> Option<u32> {
            sisl.chunks_exact(3).find(|c| c[0] == line && c[1] == place).map(|c| c[2])
        };
        // At middle station B (places 1 fwd and 4 rev), each line stops on the facing track in one direction only.
        let s0_ids: Vec<u32> = [sid(sl0, 1), sid(sl0, 4)].into_iter().flatten().collect();
        let s1_ids: Vec<u32> = [sid(sl1, 1), sid(sl1, 4)].into_iter().flatten().collect();
        assert_eq!(s0_ids.len(), 1, "only facing outer track of S0B is on the joined island: {sisl:?}");
        assert_eq!(s1_ids.len(), 1, "only facing outer track of S1B is on the joined island: {sisl:?}");
        assert!(s0_ids[0] != 0 && s0_ids[0] == s1_ids[0],
            "facing outer tracks of joined side-platform stations share one island id: {:?}", (s0_ids, s1_ids));
    }
}
