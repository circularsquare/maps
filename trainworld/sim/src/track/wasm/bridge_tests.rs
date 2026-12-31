use super::*;
use crate::track::geom::{height_at, pos_at};
use crate::track::wasm::test_util::{api_bare as api, tool_station};

/// A world frame (Mercator) network at the same place: plane metres are not ground metres.
fn merc() -> TrackApi {
    let mut a = api();
    a.w = TrackWorld::new(Network::new(-73.985, 40.758, true));
    a
}
fn base(a: &TrackApi) -> (f64, f64) {
    let p = a.from_lonlat(-73.985, 40.758);
    (p[0], p[1])
}
/// Water where x (from `base`) lies in any of the bands.
fn water(a: &mut TrackApi, bands: &[(f64, f64)]) {
    let (bx, _) = base(a);
    let bands = bands.to_vec();
    a.w.net.set_water_mask(Box::new(move |x: f64, _y: f64| bands.iter().any(|b| x > bx + b.0 && x < bx + b.1)));
    a.w.reload();
}
fn ends(a: &TrackApi, from: (f64, f64), to: (f64, f64)) -> [f64; 10] {
    let (bx, by) = base(a);
    [0.0, 0.0, bx + from.0, by + from.1, 0.0, 0.0, 0.0, bx + to.0, by + to.1, 0.0]
}
fn alive(a: &TrackApi) -> Vec<u32> {
    (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e)).collect()
}
fn height(a: &TrackApi, e: u32, s: f64) -> f64 {
    height_at(a.w.net.edge_vert(e), s)
}
/// Every sample over water is on the bridge and none of a ramp is over water.
fn bridge_ok(a: &TrackApi, e: u32) {
    let net = &a.w.net;
    let (pieces, len) = (net.edge_pieces(e), net.edge_len[e as usize]);
    let (mut s, mut wet, mut ramp) = (0.0, 0, 0);
    while s <= len {
        let (x, y, _) = pos_at(pieces, s);
        let h = height(a, e, s);
        if net.water_mask.is_water(x, y) {
            wet += 1;
            assert!(h > 7.99, "edge {e} s {s}: {h} m over water");
        }
        if h > 0.01 && h < 7.99 {
            ramp += 1;
            assert!(!net.water_mask.is_water(x, y), "edge {e} s {s}: a ramp at {h} m over water");
        }
        s += 2.0;
    }
    assert!(wet > 0 && ramp > 0, "water {wet}, ramp {ramp}");
}
fn problems(a: &TrackApi) -> Vec<Issue> {
    let nodes: Vec<u32> = (0..a.w.net.node_count() as u32).filter(|&n| a.w.net.node_ok(n)).collect();
    a.w.net.validate(&alive(a), &nodes, &[])
}
fn first_edge_cost(a: &TrackApi) -> f64 {
    alive(a).iter().map(|&e| a.w.net.edge_cost[e as usize]).sum()
}

#[test]
fn a_river_gets_a_bridge_and_the_preview_agrees() {
    for world in [false, true] {
        let mut a = if world { merc() } else { api() };
        water(&mut a, &[(1000.0, 1500.0)]);
        let e = ends(&a, (0.0, 0.0), (3000.0, 0.0));
        let pv = a.preview_route(&e, &[], 2, false);
        assert_eq!(pv[0], 1.0, "world {world}: {}", a.issue_kinds());
        assert_eq!(a.add_route(&e, &[], 2, false), 0, "{}", a.issue_kinds());
        let edges = alive(&a);
        assert_eq!(edges.len(), 1, "one piece");
        bridge_ok(&a, edges[0]);
        assert!((pv[1] - first_edge_cost(&a)).abs() < 1e-6, "{} against {}", pv[1], first_edge_cost(&a));
        // the ends stay on the ground; the same segment without water costs less
        let len = a.w.net.edge_len[edges[0] as usize];
        assert_eq!((height(&a, edges[0], 0.0), height(&a, edges[0], len)), (0.0, 0.0));
        let mut dry = if world { merc() } else { api() };
        assert_eq!(dry.add_route(&e, &[], 2, false), 0);
        assert!(pv[1] > 1.5 * first_edge_cost(&dry), "bridge and water cost more: {} against {}", pv[1], first_edge_cost(&dry));
        // one undo takes it all back
        assert_eq!(a.undo(), 0);
        assert!(alive(&a).is_empty());
        assert_eq!(a.redo(), 0);
        assert_eq!(alive(&a).len(), 1);
    }
}

/// T-667, T-727: a route through clicked corners at ground level is bridged over water too, the
/// bridge cut into pieces with the corners, all high over the water and one undo.
#[test]
fn clicked_corners_over_a_river_get_a_bridge() {
    for world in [false, true] {
        let mut a = if world { merc() } else { api() };
        water(&mut a, &[(1000.0, 1500.0)]);
        let (bx, by) = base(&a);
        let e = ends(&a, (0.0, 0.0), (6000.0, 0.0));
        let pis = [bx + 1250.0, by + 150.0, 0.0, 0.0, bx + 3000.0, by - 300.0, 0.0, 0.0, bx + 4500.0, by + 200.0, 0.0, 0.0];
        let pv = a.preview_route(&e, &pis, 2, false);
        assert_eq!(pv[0], 1.0, "world {world}: {}", a.issue_kinds());
        assert_eq!(a.add_route(&e, &pis, 2, false), 0, "{}", a.issue_kinds());
        let edges = alive(&a);
        // a leg that ramps, or that a bridge's curve fills, is not cut
        assert!(edges.len() >= 2, "pieces {}", edges.len());
        let mut over = 0;
        for &ed in &edges {
            let len = a.w.net.edge_len[ed as usize];
            let mut s = 0.0;
            while s <= len {
                let (x, _, _) = pos_at(a.w.net.edge_pieces(ed), s);
                if x > bx + 1000.0 && x < bx + 1500.0 {
                    over += 1;
                    assert!(height(&a, ed, s) >= LEVEL_H - 1e-6, "world {world}: low over water at x {}", x - bx);
                }
                s += 10.0;
            }
        }
        assert!(over > 25, "{over} samples over the water");
        assert!((pv[1] - first_edge_cost(&a)).abs() < 1e-6, "{} against {}", pv[1], first_edge_cost(&a));
        assert_eq!(a.undo(), 0);
        assert!(alive(&a).is_empty());
    }
}

/// T-727: a real line traced into corners goes in as one route, double or quad.
#[test]
fn a_traced_line_goes_in_as_one_route() {
    for tracks in [2u8, 4] {
        let mut a = merc();
        let (bx, by) = base(&a);
        // a straight, a 400 m curve through 120 degrees, a straight, sampled every 5 m
        let mut xy: Vec<(f64, f64)> = (0..=300).map(|i| (bx + i as f64 * 5.0, by)).collect();
        let r = 400.0;
        for i in 1..=167 {
            let t = i as f64 * 5.0 / r;
            xy.push((bx + 1500.0 + r * t.sin(), by + r - r * t.cos()));
        }
        let (ex, ey) = *xy.last().unwrap();
        let h = 2.0 * PI / 3.0;
        for i in 1..=300 {
            xy.push((ex + i as f64 * 5.0 * h.cos(), ey + i as f64 * 5.0 * h.sin()));
        }
        let lonlat: Vec<f64> = xy.iter().flat_map(|&(x, y)| a.to_lonlat(x, y)).collect();
        let t = a.trace_route(&lonlat, 25.0, tracks, 0.0);
        assert!(!t.is_empty());
        assert!(t[0] <= 25.0, "worst {}", t[0]);
        let n = t[2] as usize;
        assert!(n >= 1 && n <= 8, "{n} corners");
        let (sx, sy) = xy[0];
        let (fx, fy) = *xy.last().unwrap();
        let e = [0.0, 0.0, sx, sy, 0.0, 0.0, 0.0, fx, fy, 0.0];
        assert_eq!(a.add_route(&e, &t[3..], tracks, false), 0, "{}", a.issue_kinds());
    }
}

/// T-1290: a real high-speed line traced at a design speed of 320 keeps its 7,500 m curve for
/// over 300 km/h, previewed and built; at 160 every curve is capped at 1,796 m as before.
#[test]
fn a_traced_line_keeps_its_wide_curves_at_a_high_design_speed() {
    for kmh in [160.0, 320.0] {
        let mut a = merc();
        a.set_design_speed(kmh);
        a.set_route_hsr(true);
        let (bx, by) = base(&a);
        let k = crate::track::frame::merc_k(by);
        // 3 km straight, a 7,500 m curve through 40 degrees, 3 km straight, every 10 ground m
        let mut xy: Vec<(f64, f64)> = (0..=300).map(|i| (bx + i as f64 * 10.0 * k, by)).collect();
        let (r, turn) = (7500.0, 40f64.to_radians());
        for i in 1..=(r * turn / 10.0) as usize {
            let t = i as f64 * 10.0 / r;
            xy.push((bx + (3000.0 + r * t.sin()) * k, by + (r - r * t.cos()) * k));
        }
        let (ex, ey) = *xy.last().unwrap();
        for i in 1..=300 {
            xy.push((ex + i as f64 * 10.0 * k * turn.cos(), ey + i as f64 * 10.0 * k * turn.sin()));
        }
        let lonlat: Vec<f64> = xy.iter().flat_map(|&(x, y)| a.to_lonlat(x, y)).collect();
        let t = a.trace_route(&lonlat, 25.0, 2, 0.0);
        assert!(!t.is_empty() && t[0] <= 25.0, "{kmh}: worst {:?}", t.first());
        let (sx, sy) = xy[0];
        let (fx, fy) = *xy.last().unwrap();
        let e = [0.0, 0.0, sx, sy, 0.0, 0.0, 0.0, fx, fy, 0.0];
        assert_eq!(a.preview_route(&e, &t[3..], 2, false)[0], 1.0, "{kmh}: {}", a.issue_kinds());
        let slowest = a.preview_render_speeds().iter().copied().fold(f32::INFINITY, f32::min);
        assert_eq!(a.add_route(&e, &t[3..], 2, false), 0, "{kmh}: {}", a.issue_kinds());
        let edges = alive(&a);
        assert_eq!(a.hsr_edges(), edges, "{kmh}: high-speed track");
        let radii: Vec<f64> = edges.iter().flat_map(|&e| a.w.net.edge_pieces(e).iter().filter(|p| p.k != 0.0).map(|p| p.ground_radius()).collect::<Vec<_>>()).collect();
        assert!(!radii.is_empty());
        if kmh == 160.0 {
            assert!(radii.iter().all(|&r| r <= R_CAP + 1.0), "{kmh}: {radii:?}");
            assert!(slowest < 160.5, "{kmh}: {slowest}");
        } else {
            assert!(radii.iter().all(|&r| r > design_radius(300.0) && r <= design_radius(320.0) + 1.0), "{kmh}: {radii:?}");
            assert!(slowest > 300.0, "{kmh}: slowest {slowest} km/h");
        }
    }
}

#[test]
fn a_long_route_bridges_each_river_on_its_own() {
    // a gentle zigzag with a corner every km; then corners 10 km apart, a river mid-leg
    for (step, rivers, positions) in [
        (1000.0, [(10_000.0, 10_200.0), (40_000.0, 40_300.0)], 55_030),
        (10_000.0, [(55_000.0, 55_300.0), (125_000.0, 125_200.0)], 413_759),
    ] {
        let mut a = merc();
        water(&mut a, &rivers);
        let (bx, by) = base(&a);
        let e = ends(&a, (0.0, 0.0), (step * 60.0, 0.0));
        let pis: Vec<f64> = (1..60).flat_map(|i| [bx + i as f64 * step, by + if i % 2 == 0 { 30.0 } else { -30.0 }, 0.0, 0.0]).collect();
        use crate::track::geom::POSITIONS;
        POSITIONS.take();
        let pv = a.preview_route(&e, &pis, 2, false);
        assert_eq!(pv[0], 1.0, "{}", a.issue_kinds());
        crate::track::tests::assert_work("bridge preview positions", POSITIONS.take(), positions);
        assert_eq!(a.add_route(&e, &pis, 2, false), 0, "{}", a.issue_kinds());
        let edges = alive(&a);
        // every sample over either river is up on a bridge
        let mut wet = [0, 0];
        for &e in &edges {
            let (pieces, len) = (a.w.net.edge_pieces(e), a.w.net.edge_len[e as usize]);
            let mut s = 0.0;
            while s <= len {
                let (x, y, _) = pos_at(pieces, s);
                if a.w.net.water_mask.is_water(x, y) {
                    wet[usize::from(x > bx + rivers[0].1 + 1000.0)] += 1;
                    assert!(height(&a, e, s) > 7.99, "edge {e} s {s} over water");
                }
                s += 5.0;
            }
        }
        assert!(wet[0] > 0 && wet[1] > 0, "both rivers crossed: {wet:?}");
    }
}

/// A zigzag with a corner every 600 m (plane), each auto radius held by half its legs.
fn zigzag(a: &TrackApi, n: usize) -> ([f64; 10], Vec<f64>) {
    let (bx, by) = base(a);
    let pis = (1..n).flat_map(|i| [bx + i as f64 * 600.0, by + if i % 2 == 0 { 60.0 } else { -60.0 }, 0.0, 0.0]).collect();
    (ends(a, (0.0, 0.0), (n as f64 * 600.0, 0.0)), pis)
}

#[test]
fn a_long_route_keeps_its_radii_beside_each_bridge() {
    // T-1187: alone, a river's window let the corner next to each of its ends take the whole end
    // leg, and the bridge set that wider radius, which did not fit in the route
    let mut a = merc();
    // legs 300 and 900 m (plane) in turn, so a corner's curve is held by its short leg; rivers at
    // four phases of the pattern, so windows start and end on short legs and on long ones
    water(&mut a, &[(15_000.0, 15_200.0), (31_000.0, 31_150.0), (47_300.0, 47_450.0), (63_900.0, 64_050.0)]);
    let (bx, by) = base(&a);
    let pis: Vec<f64> = (1..120).flat_map(|i| [bx + (i / 2) as f64 * 1200.0 + if i % 2 == 1 { 300.0 } else { 0.0 }, by + if i % 2 == 0 { 60.0 } else { -60.0 }, 0.0, 0.0]).collect();
    let e = ends(&a, (0.0, 0.0), (72_000.0, 0.0));
    let pv = a.preview_route(&e, &pis, 2, false);
    assert_eq!(pv[0], 1.0, "{}", a.issue_kinds());
    assert_eq!(a.add_route(&e, &pis, 2, false), 0, "{}", a.issue_kinds());
    assert!(problems(&a).is_empty());
}

#[test]
fn a_long_route_from_a_river_bank_starts_up() {
    // T-1187: a river 110 m from the first click leaves no room for the ramp up; T-2414: the
    // route's start, a new node, stays up
    let mut a = merc();
    water(&mut a, &[(150.0, 350.0)]);
    let (e, pis) = zigzag(&a, 100);
    let pv = a.preview_route(&e, &pis, 2, false);
    assert_eq!(pv[0], 1.0, "{}", a.issue_kinds());
    assert_eq!(a.add_route(&e, &pis, 2, false), 0, "{}", a.issue_kinds());
    assert_eq!(level_at_x(&a, 0.0), 1);
    assert!(problems(&a).is_empty(), "{:?}", problems(&a));
}

fn ground_metres_api() -> TrackApi {
    let mut a = api();
    a.w.net.set_frame(FrameKind::Equirect);
    a
}

#[test]
fn t8272_raised_end_clears_the_remaining_water() {
    a_ramp_high_enough_at_the_bank_is_built();
    lifting_an_end_keeps_a_separate_creek_flat();
    for back in [false, true] {
        for (half, leg) in [(90.0, 140.0), (30.0, 60.0), (90.0, 3000.0)] {
            let mut a = ground_metres_api();
            water(&mut a, &[(1000.0 - half, 1000.0 + half)]);
            assert_eq!(a.add_route(&ends(&a, (0.0, 0.0), (1000.0, 0.0)), &[], 2, false), 0);
            let first = alive(&a)[0];
            let mid = a.w.net.end_node(first, 1);
            assert_eq!(level_at_x(&a, 1000.0), 1);
            let (x, y) = base(&a);
            let raised = [1.0, mid as f64, 0.0, 0.0, 0.0];
            let bank = [0.0, 0.0, x + 1000.0 + leg, y, 0.0];
            let on = if back { [bank, raised] } else { [raised, bank] }.concat();
            let pv = a.preview_route(&on, &[], 2, false);
            assert_eq!(pv[0], 1.0, "{leg} back {back}: {}", a.issue_kinds());
            assert_eq!(a.add_route(&on, &[], 2, false), 0, "{}", a.issue_kinds());
            let e = alive(&a).into_iter().find(|&e| e != first).unwrap();
            let at = |s: f64| height(&a, e, a.w.net.project(e, x + 1000.0 + s, y).0);
            assert_eq!(at(half), LEVEL_H);
            if leg == 3000.0 {
                assert_eq!(at(350.0), 0.0);
            } else {
                assert_eq!(at(leg), LEVEL_H);
            }
        }
    }

    let mut a = ground_metres_api();
    water(&mut a, &[(910.0, 1090.0)]);
    for (from, to) in [((0.0, 0.0), (1000.0, 0.0)), ((1125.0, -600.0), (1125.0, 600.0))] {
        let mut tunnel = ends(&a, from, to);
        tunnel[4] = -1.0;
        tunnel[9] = -1.0;
        assert_eq!(a.add_route(&tunnel, &[], 2, false), 0, "{}", a.issue_kinds());
    }
    let mid = a.w.net.end_node(alive(&a)[0], 1);
    let on = [1.0, mid as f64, 0.0, 0.0, 0.0, 0.0, 0.0, 1300.0, 0.0, 0.0];
    assert_eq!(a.preview_route(&on, &[], 2, false)[0], 1.0, "{}", a.issue_kinds());
    assert_eq!(a.add_route(&on, &[], 2, false), 0, "{}", a.issue_kinds());
    assert_eq!(height(&a, a.route_pieces[0], 125.0), -LEVEL_H);
}

/// Track along x from `from` to `to` m, built.
fn built_track(a: &mut TrackApi, from: (f64, f64), to: (f64, f64)) {
    assert_eq!(a.add_route(&ends(a, from, to), &[], 2, false), 0, "{}", a.issue_kinds());
    assert_eq!(a.construct_all(), 0, "{}", a.issue_kinds());
}
fn end_at(a: &TrackApi, x: f64) -> [f64; 5] {
    let net = &a.w.net;
    let (bx, by) = base(a);
    let n = (0..net.node_count() as u32).find(|&n| net.node_ok(n) && (net.node_x[n as usize] - bx - x).hypot(net.node_y[n as usize] - by) < 1.0).unwrap();
    [1.0, n as f64, 0.0, 0.0, 0.0]
}
/// The preview and the placement both refuse `e` for `why`, and nothing is laid.
fn both_refuse(a: &mut TrackApi, e: &[f64], why: &str, tag: &str) {
    let before = alive(a);
    assert_eq!(a.preview_route(e, &[], 2, false)[0], 0.0, "{tag}");
    assert_eq!(a.issue_kinds(), why, "{tag}");
    assert_ne!(a.add_route(e, &[], 2, false), 0, "{tag}");
    assert_eq!(a.issue_kinds(), why, "{tag}");
    assert_eq!(alive(a), before, "{tag}");
}

/// 160 m down from an end left up in a river to built track on the ground: no bridge has room for its ramp there, but
/// the drawing's own ramp is over half a level up at the bank.
fn a_ramp_high_enough_at_the_bank_is_built() {
    for back in [false, true] {
        for (wet, accepted) in [(50.0, true), (90.0, false)] {
            let mut a = ground_metres_api();
            built_track(&mut a, (1160.0, 0.0), (2160.0, 0.0));
            water(&mut a, &[(800.0, 1000.0 + wet)]);
            assert_eq!(a.add_route(&ends(&a, (0.0, 0.0), (1000.0, 0.0)), &[], 2, false), 0, "{}", a.issue_kinds());
            assert_eq!(level_at_x(&a, 1000.0), 1);
            let before = alive(&a);
            let on = [end_at(&a, 1000.0), end_at(&a, 1160.0)];
            let e = if back { [on[1], on[0]] } else { on }.concat();
            let tag = format!("back {back} wet {wet}");
            if !accepted {
                both_refuse(&mut a, &e, "BridgeNoRoomBuilt", &tag);
                continue;
            }
            assert_eq!(a.preview_route(&e, &[], 2, false)[0], 1.0, "{tag}: {}", a.issue_kinds());
            assert_eq!(a.add_route(&e, &[], 2, false), 0, "{tag}: {}", a.issue_kinds());
            assert!(problems(&a).is_empty(), "{tag}: {:?}", problems(&a));
            let new = alive(&a).into_iter().find(|e| !before.contains(e)).unwrap();
            let (x, y) = base(&a);
            let h = height(&a, new, a.w.net.project(new, x + 1000.0 + wet, y).0);
            assert!((LEVEL_H / 2.0..LEVEL_H).contains(&h), "{tag}: {h} m up at the bank");
        }
    }
}

/// 110 m of water with no room for a bridge, where the drawing also dips: under track farther on, or to a tunnel's end.
fn water_is_not_crossed_flat_on_the_way_down() {
    for back in [false, true] {
        for crossing in [false, true] {
            let mut a = ground_metres_api();
            built_track(&mut a, (-1000.0, 0.0), (0.0, 0.0));
            if crossing {
                built_track(&mut a, (1000.0, -500.0), (1000.0, 500.0));
            }
            // nine cells of 12.5 m
            water(&mut a, &[(15.0, 125.0)]);
            a.set_route_ramp(true);
            let (x, y) = base(&a);
            let far = [0.0, 0.0, x + 2000.0, y, 0.0];
            let on = [end_at(&a, 0.0), far];
            let e = if back { [on[1], on[0]] } else { on }.concat();
            both_refuse(&mut a, &e, "BridgeNoRoomBuilt", &format!("back {back} crossing {crossing}"));
        }
        // a blueprint end is lifted for a bridge instead
        let mut a = ground_metres_api();
        built_track(&mut a, (1000.0, -500.0), (1000.0, 500.0));
        assert_eq!(a.add_route(&ends(&a, (-1000.0, 0.0), (0.0, 0.0)), &[], 2, false), 0, "{}", a.issue_kinds());
        water(&mut a, &[(15.0, 125.0)]);
        a.set_route_ramp(true);
        let (x, y) = base(&a);
        let on = [end_at(&a, 0.0), [0.0, 0.0, x + 2000.0, y, 0.0]];
        let e = if back { [on[1], on[0]] } else { on }.concat();
        assert_eq!(a.preview_route(&e, &[], 2, false)[0], 1.0, "back {back}: {}", a.issue_kinds());
        assert_eq!(a.add_route(&e, &[], 2, false), 0, "back {back}: {}", a.issue_kinds());
        assert_eq!(level_at_x(&a, 0.0), 1, "back {back}");
        assert!(problems(&a).is_empty(), "back {back}: {:?}", problems(&a));
        let mut a = ground_metres_api();
        water(&mut a, &[(300.0, 410.0)]);
        let mut e = ends(&a, (0.0, 0.0), (3000.0, 0.0));
        e[9] = -1.0;
        if back {
            e.rotate_left(5);
        }
        both_refuse(&mut a, &e, "GroundOverWater", &format!("back {back} to a tunnel"));
    }
}

fn wet_branch(inland: f64, built: bool) -> (TrackApi, [f64; 10]) {
    let mut a = ground_metres_api();
    // The host is an older flat crossing, legal to keep but too wide to draw now.
    assert_eq!(a.add_route(&ends(&a, (0.0, 0.0), (3000.0, 0.0)), &[], 2, false), 0);
    let at = 1000.0 + inland;
    // The branch curves away from the host, so measure its bank from the joint.
    a.w.net.set_water_mask(Box::new(move |px: f64, py: f64| {
        if py == 0.0 { px > 1000.0 && px < 1100.0 } else { (px - at).hypot(py) < 88.0 }
    }));
    a.w.reload();
    if built {
        assert_eq!(a.construct_all(), 0);
    }
    let host = alive(&a)[0];
    assert!(a.w.net.laid_ramps(host).is_empty());
    (a, [2.0, host as f64, at, 0.0, 0.0, 0.0, 0.0, at + 800.0, 600.0, 0.0])
}

#[test]
fn t8272_wet_branch_counts_only_the_approach() {
    cut_and_build_a_flat_crossing();
    for built in [true, false] {
        let (mut a, branch) = wet_branch(10.0, built);
        assert_eq!(a.preview_route(&branch, &[], 2, false)[0], 1.0, "{}", a.issue_kinds());
        assert_eq!(a.add_route(&branch, &[], 2, false), 0, "{}", a.issue_kinds());
        assert_eq!(a.construct_all(), 0, "{}", a.issue_kinds());
        assert!(problems(&a).is_empty(), "{:?}", problems(&a));
    }
}

#[test]
fn t8272_long_wet_branch_refused_before_construct() {
    water_is_not_crossed_flat_on_the_way_down();
    let (mut a, branch) = wet_branch(90.0, true);
    assert_eq!(a.preview_route(&branch, &[], 2, false)[0], 0.0);
    assert_eq!(a.issue_kinds(), "GroundOverWater");
    assert_ne!(a.add_route(&branch, &[], 2, false), 0);
    assert_eq!(a.issue_kinds(), "GroundOverWater");
}

#[test]
fn t8272_crossover_in_small_water() {
    let mut a = ground_metres_api();
    water(&mut a, &[(1462.0, 1538.0)]);
    assert_eq!(a.add_route(&ends(&a, (0.0, 0.0), (3000.0, 0.0)), &[], 2, false), 0);
    let e = alive(&a)[0];
    assert_eq!(a.set_tracks_way(&[e, e], &[0, 1], &[3, 3]), 0);
    assert_eq!(a.construct_all(), 0);
    let (x, y) = base(&a);
    let join = [x + 1475.0, y + 2.0, x + 1525.0, y - 2.0];
    let on = [2.0, e as f64, join[0], join[1], 0.0, 2.0, e as f64, join[2], join[3], 0.0];
    a.set_route_join(&join);
    assert_eq!(a.preview_route(&on, &[], 1, false)[0], 1.0, "{}", a.issue_kinds());
    a.set_route_join(&join);
    assert_eq!(a.add_route(&on, &[], 1, false), 0, "{}", a.issue_kinds());
    assert_eq!(a.construct_all(), 0, "{}", a.issue_kinds());
    assert!(problems(&a).is_empty(), "{:?}", problems(&a));

    let mut a = ground_metres_api();
    a.set_cash(1e9);
    water(&mut a, &[(-1.0, 22000.0)]);
    // Two planned junctions per crossover would exceed one host's 15-node limit.
    let mut hosts = vec![];
    let mut start = [0.0, 0.0, 0.0, 0.0, 1.0];
    for x in [6000.0, 12000.0, 20000.0] {
        let sea = [start, [0.0, 0.0, x, 0.0, 1.0]].concat();
        assert_eq!(a.add_route(&sea, &[], 2, false), 0, "{}", a.issue_kinds());
        let e = a.route_pieces[0];
        hosts.push(e);
        start = [1.0, a.w.net.end_node(e, 1) as f64, 0.0, 0.0, 1.0];
    }
    for &e in &hosts {
        assert_eq!(a.set_tracks_way(&[e, e], &[0, 1], &[3, 3]), 0);
    }
    assert_eq!(a.construct_all(), 0, "{}", a.issue_kinds());
    for i in 0..15 {
        let e = hosts[i / 5];
        let x = (i + i / 5 + 1) as f64 * 1000.0;
        a.set_route_join(&[x, 2.0, x + 50.0, -2.0]);
        let cross = [2.0, e as f64, x, 2.0, 1.0, 2.0, e as f64, x + 50.0, -2.0, 1.0];
        assert_eq!(a.add_route(&cross, &[], 1, false), 0, "{i}: {}", a.issue_kinds());
    }
    let on = [start, [0.0, 0.0, 21000.0, 0.0, 1.0]].concat();
    assert_eq!(a.add_route(&on, &[], 2, false), 0, "{}", a.issue_kinds());
    let steps = a.w.net.bridge_walk_steps(a.route_pieces[0]);
    assert!((31..1000).contains(&steps), "{steps} steps across 15 planned crossovers");
}

#[test]
fn t8272_small_water_is_crossed_flat() {
    fn draw(a: &mut TrackApi, e: &[f64; 10], pis: &[f64]) -> f64 {
        let pv = a.preview_route(e, pis, 2, false);
        assert_eq!(pv[0], 1.0, "{}", a.issue_kinds());
        assert_eq!(a.add_route(e, pis, 2, false), 0, "{}", a.issue_kinds());
        assert!(problems(a).is_empty(), "{:?}", problems(a));
        pv[1]
    }
    fn crossing(kind: u8, end: f64, bands: &[(f64, f64)], level: f64) -> TrackApi {
        let mut a = merc();
        let k = a.w.net.k_at(base(&a).1);
        water(&mut a, &bands.iter().map(|&(l, r)| (l * k, r * k)).collect::<Vec<_>>());
        a.set_route_kind(kind);
        let mut e = ends(&a, (0.0, 0.0), (end * k, 0.0));
        e[4] = level;
        e[9] = level;
        let price = draw(&mut a, &e, &[]);
        assert!((price - first_edge_cost(&a)).abs() < 1e-6, "{bands:?}: {price} vs {}", first_edge_cost(&a));
        a
    }
    let small = [(1000.0, 1060.0)];
    for kind in [0, 3] {
        let a = crossing(kind, 3000.0, &small, 0.0);
        let dry = crossing(kind, 3000.0, &[], 0.0);
        let e = alive(&a)[0];
        assert!(a.w.net.laid_ramps(e).is_empty());
        assert_eq!(height(&a, e, 1030.0), 0.0);
        let wet = a.w.net.edge_water(e)[0];
        let extra = (wet[1] - wet[0]) / 1000.0 * BASE_COST_PER_KM * WATER_SURCHARGE * a.w.net.edge_kind[e as usize].spec().water_mult;
        assert!((first_edge_cost(&a) - first_edge_cost(&dry) - extra).abs() < 1e-6);
    }
    for bands in [vec![(1800.0, 2000.0)], vec![small[0], (1800.0, 2000.0)]] {
        let a = crossing(0, 3000.0, &bands, 0.0);
        let e = alive(&a)[0];
        assert_eq!(height(&a, e, 1030.0), 0.0);
        assert_eq!(height(&a, e, 1900.0), LEVEL_H);
    }
    let a = crossing(0, 1060.0, &small, 0.0);
    assert_eq!(height(&a, alive(&a)[0], 1060.0), LEVEL_H);

    for phase in 0..5 {
        for (cells, expected) in [(4, 0.0), (5, LEVEL_H)] {
            let mut a = ground_metres_api();
            let (x, y) = base(&a);
            let mask = crate::track::cost::RunMask::pack(25.0, x, y - 12.5, 120, 1, vec![0, 2], vec![40, 40 + cells]);
            a.w.net.set_water_mask(Box::new(mask));
            a.w.reload();
            let start = phase as f64 * 2.3;
            let route = ends(&a, (start, 0.0), (start + 3000.0, 0.0));
            draw(&mut a, &route, &[]);
            assert_eq!(height(&a, alive(&a)[0], 1050.0 - start), expected, "{cells} cells, start {start}");
        }

        let x = 1000.0 + phase as f64 * 2.5;
        let a = crossing(0, 3000.0, &[(x, x + 60.0), (x + 66.0, x + 126.0)], 0.0);
        let e = alive(&a)[0];
        assert_eq!(a.w.net.laid_ramps(e).len(), 2);
        for s in [x + 30.0, x + 63.0, x + 96.0] {
            assert_eq!(height(&a, e, s), LEVEL_H);
        }

        let mut a = merc();
        let at = 15_414.4 + 7.3 * phase as f64;
        water(&mut a, &[(15_000.0, 15_200.0), (at, at + 6.0)]);
        let (e, pis) = zigzag(&a, 100);
        draw(&mut a, &e, &pis);
        let (bx, by) = base(&a);
        let (edge, s, _) = alive(&a).into_iter().map(|e| {
            let (s, d) = a.w.net.project(e, bx + 15_100.0, by);
            (e, s, d)
        }).min_by(|a, b| a.2.total_cmp(&b.2)).unwrap();
        assert_eq!(height(&a, edge, s), LEVEL_H);
    }

    // A mask update puts a joint in water. Each 1499 m piece samples just under 100 m of the wider band.
    let mut a = crossing(0, 1499.0, &[], 0.0);
    let k = a.w.net.k_at(base(&a).1);
    let joint = a.w.net.end_node(alive(&a)[0], 1);
    water(&mut a, &[(1469.0 * k, 1529.0 * k)]);
    a.reset_kept();
    let (bx, by) = base(&a);
    draw(&mut a, &[1.0, joint as f64, 0.0, 0.0, 0.0, 0.0, 0.0, bx + 2998.0 * k, by, 0.0], &[]);
    assert!(alive(&a).iter().all(|&e| a.w.net.laid_ramps(e).is_empty()));
    water(&mut a, &[(1399.0 * k, 1599.0 * k)]);
    for e in alive(&a) {
        let [l, r] = a.w.net.edge_water(e)[0];
        assert!(r - l < SMALL_WATER_M);
        assert!(problems(&a).iter().any(|i| matches!(i, Issue::GroundOverWater { edge, .. } if *edge == e)));
    }

    let mut a = crossing(0, 3000.0, &small, 0.0);
    let e = alive(&a)[0];
    for (x, accepted) in [(950.0, false), (1030.0, false), (800.0, true)] {
        let x = bx + x * k;
        let code = a.add_station_as(2, e, x, by, 200, "Lake".into(), crate::track::wasm::draw::TEMPLATE_SIDE, 2, x, by);
        assert_eq!(code == 0, accepted, "{}", a.issue_kinds());
        if !accepted {
            assert_eq!(code, 1);
            assert_eq!(a.issue_kinds(), "StationGroundOverWater");
        }
    }

    let mut a = crossing(0, 3000.0, &small, 1.0);
    assert_eq!(a.construct_all(), 0, "{}", a.issue_kinds());
    let edges = alive(&a);
    assert_eq!(a.rebuild_pieces(&edges, &[], 0.0, 0, &[]), 0, "{}", a.issue_kinds());
    assert_eq!(height(&a, edges[0], 1030.0), 0.0);
}

#[test]
fn each_crossing_gets_its_own_bridge_and_close_ones_share() {
    let mut a = api();
    let k = a.w.net.k_at(base(&a).1);
    water(&mut a, &[(1000.0 * k, 1120.0 * k), (3000.0 * k, 3200.0 * k)]);
    let e = ends(&a, (0.0, 0.0), (5000.0 * k, 0.0));
    assert_eq!(a.add_route(&e, &[], 2, false), 0, "{}", a.issue_kinds());
    let edges = alive(&a);
    bridge_ok(&a, edges[0]);
    assert_eq!(height(&a, edges[0], 2000.0), 0.0, "ground between the rivers");
    assert_eq!(height(&a, edges[0], 1050.0), 8.0);
    assert_eq!(height(&a, edges[0], 3100.0), 8.0);
    // two rivers 180 m apart have no room for a ramp down and up: one bridge
    let mut b = api();
    let k = b.w.net.k_at(base(&b).1);
    water(&mut b, &[(1000.0 * k, 1120.0 * k), (1300.0 * k, 1420.0 * k)]);
    let e = ends(&b, (0.0, 0.0), (3000.0 * k, 0.0));
    assert_eq!(b.add_route(&e, &[], 2, false), 0, "{}", b.issue_kinds());
    let edge = alive(&b)[0];
    bridge_ok(&b, edge);
    assert_eq!(height(&b, edge, 1200.0), 8.0, "level between the two");
}

/// T-2414: a new end on land with no room for a ramp before the water stays up (it was refused).
#[test]
fn a_new_end_near_water_stays_up() {
    for world in [false, true] {
        // water 100 m from the start, then 100 m before the end
        for (w, up) in [((100.0, 300.0), (1, 0)), ((2600.0, 2900.0), (0, 1))] {
            let mut a = if world { merc() } else { api() };
            water(&mut a, &[w]);
            let e = ends(&a, (0.0, 0.0), (3000.0, 0.0));
            let pv = a.preview_route(&e, &[], 2, false);
            assert_eq!(pv[0], 1.0, "{}", a.issue_kinds());
            assert_eq!(a.add_route(&e, &[], 2, false), 0, "{}", a.issue_kinds());
            assert!((pv[1] - first_edge_cost(&a)).abs() < 1e-6);
            assert_eq!((level_at_x(&a, 0.0), level_at_x(&a, 3000.0)), up, "world {world}, water {w:?}");
            bridge_ok(&a, alive(&a)[0]);
            assert!(problems(&a).is_empty(), "{:?}", problems(&a));
        }
    }
    // just enough: 300 m of land each side
    let mut c = ground_metres_api();
    water(&mut c, &[(300.0, 420.0)]);
    let e = ends(&c, (0.0, 0.0), (720.0, 0.0));
    assert_eq!(c.add_route(&e, &[], 2, false), 0, "{}", c.issue_kinds());
    bridge_ok(&c, alive(&c)[0]);
    assert_eq!((level_at_x(&c, 0.0), level_at_x(&c, 720.0)), (0, 0));
}

/// The level of the node at x from `base`.
fn level_at_x(a: &TrackApi, x: f64) -> i8 {
    let n = (0..a.w.net.node_count()).find(|&n| a.w.net.node_ok(n as u32) && (a.w.net.node_x[n] - base(a).0 - x).abs() < 1.0).unwrap();
    a.w.net.node_level[n].whole()
}

/// T-1269: a new end over water stays up on the bridge, with the one ramp on the land side.
#[test]
fn an_end_over_water_stays_up() {
    for world in [false, true] {
        for tracks in [2u8, 4] {
            for (from, to) in [(0.0, 2700.0), (2700.0, 0.0)] {
                let mut a = if world { merc() } else { api() };
                water(&mut a, &[(2600.0, 2900.0)]);
                let e = ends(&a, (from, 0.0), (to, 0.0));
                let name = format!("world {world}, {tracks} tracks, {from} to {to}");
                let pv = a.preview_route(&e, &[], tracks, false);
                assert_eq!(pv[0], 1.0, "{name}: {}", a.issue_kinds());
                assert_eq!(a.add_route(&e, &[], tracks, false), 0, "{name}: {}", a.issue_kinds());
                assert!((pv[1] - first_edge_cost(&a)).abs() < 1e-6, "{name}: {} against {}", pv[1], first_edge_cost(&a));
                assert_eq!((level_at_x(&a, 0.0), level_at_x(&a, 2700.0)), (0, 1), "{name}");
                for e in alive(&a) {
                    bridge_ok(&a, e);
                }
                assert!(problems(&a).is_empty(), "{name}: {:?}", problems(&a));
            }
        }
    }
    // both ends over the water: all of it up, no ramp
    let mut a = api();
    water(&mut a, &[(1000.0, 1500.0)]);
    assert_eq!(a.add_route(&ends(&a, (1100.0, 0.0), (1400.0, 0.0)), &[], 2, false), 0, "{}", a.issue_kinds());
    let edge = alive(&a)[0];
    assert!(a.w.net.edge_vert(edge).iter().all(|p| p[1] == LEVEL_H));
    // a long route (the real-network snap's) ending in a lake
    let mut l = merc();
    water(&mut l, &[(59_500.0, 61_000.0)]);
    let (e, pis) = zigzag(&l, 100);
    assert_eq!(l.add_route(&e, &pis, 2, false), 0, "{}", l.issue_kinds());
    assert_eq!(level_at_x(&l, 60_000.0), 1);
    assert!(problems(&l).is_empty(), "{:?}", problems(&l));
}

/// T-1269: drawing on at ground level from an end left up over the water stays up across it, and
/// drawing back into it from the far bank ramps up on the land side only; from an end up on land
/// with room before the water, the track comes down and goes up again.
#[test]
fn drawing_on_from_an_end_left_up() {
    for world in [false, true] {
        for back in [false, true] {
            let name = if back { "back" } else { "on" };
            let mut b = if world { merc() } else { api() };
            water(&mut b, &[(2600.0, 2900.0)]);
            assert_eq!(b.add_route(&ends(&b, (0.0, 0.0), (2700.0, 0.0)), &[], 2, false), 0, "{}", b.issue_kinds());
            let mid = (0..b.w.net.node_count() as u32).find(|&n| b.w.net.node_ok(n) && (b.w.net.node_x[n as usize] - base(&b).0 - 2700.0).abs() < 1.0).unwrap();
            let (bx, by) = base(&b);
            let on = if back { [0.0, 0.0, bx + 3500.0, by, 0.0, 1.0, mid as f64, 0.0, 0.0, 0.0] } else { [1.0, mid as f64, 0.0, 0.0, 0.0, 0.0, 0.0, bx + 3500.0, by, 0.0] };
            let pv = b.preview_route(&on, &[], 2, false);
            assert_eq!(pv[0], 1.0, "world {world} {name}: {}", b.issue_kinds());
            assert_eq!(b.add_route(&on, &[], 2, false), 0, "world {world} {name}: {}", b.issue_kinds());
            assert_eq!(level_at_x(&b, 3500.0), 0);
            for e in alive(&b) {
                bridge_ok(&b, e);
            }
            assert!(problems(&b).is_empty(), "world {world} {name}: {:?}", problems(&b));
        }
    }
    // an end up on land, 1.5 km short of the water
    let mut a = api();
    let (bx, by) = base(&a);
    let k = a.w.net.k_at(by);
    let mut e = ends(&a, (-1000.0 * k, 0.0), (0.0, 0.0));
    (e[4], e[9]) = (1.0, 1.0);
    assert_eq!(a.add_route(&e, &[], 2, false), 0);
    water(&mut a, &[(1500.0 * k, 1800.0 * k)]);
    let node = (0..a.w.net.node_count() as u32).find(|&n| a.w.net.node_ok(n) && (a.w.net.node_x[n as usize] - bx).abs() < 1.0).unwrap();
    assert_eq!(a.add_route(&[1.0, node as f64, 0.0, 0.0, 0.0, 0.0, 0.0, bx + 3000.0 * k, by, 0.0], &[], 2, false), 0, "{}", a.issue_kinds());
    let new = *alive(&a).iter().max_by(|&&p, &&q| a.w.net.edge_len[p as usize].total_cmp(&a.w.net.edge_len[q as usize])).unwrap();
    assert_eq!((height(&a, new, 0.0), height(&a, new, 700.0), height(&a, new, 1650.0)), (8.0, 0.0, 8.0));
    assert!(problems(&a).is_empty(), "{:?}", problems(&a));
}

fn cut_and_build_a_flat_crossing() {
    let mut a = ground_metres_api();
    assert_eq!(a.add_route(&ends(&a, (0.0, 0.0), (3000.0, 0.0)), &[], 2, false), 0);
    water(&mut a, &[(1000.0, 1112.5)]);
    let host = alive(&a)[0];
    let branch = [2.0, host as f64, 1500.0, 0.0, 0.0, 0.0, 0.0, 2300.0, 600.0, 0.0];
    assert_eq!(a.add_route(&branch, &[], 2, false), 0, "{}", a.issue_kinds());
    assert_eq!(a.construct_all(), 0, "{}", a.issue_kinds());
    let pieces = alive(&a);
    assert_eq!(pieces.len(), 3);
    let crossing = pieces.into_iter().find(|&e| !a.w.net.edge_water(e).is_empty()).unwrap();
    let [l, r] = a.w.net.edge_water(crossing)[0];
    assert!(110.0 < r - l && r - l < 125.0);
    assert!(a.w.net.edge_built[crossing as usize]);
    assert!(a.w.net.laid_ramps(crossing).is_empty());
}

fn lifting_an_end_keeps_a_separate_creek_flat() {
    let mut a = ground_metres_api();
    assert_eq!(a.add_route(&ends(&a, (0.0, 0.0), (1999.0, 0.0)), &[], 2, false), 0);
    water(&mut a, &[(700.0, 800.0), (1900.0, 2500.0)]);
    let first = alive(&a)[0];
    let [l, r] = a.w.net.edge_water(first)[0];
    assert!(SMALL_WATER_COUNTED < r - l && r - l < SMALL_WATER_M);
    let on = [end_at(&a, 1999.0), [0.0, 0.0, 4000.0, 0.0, 0.0]].concat();
    assert_eq!(a.add_route(&on, &[], 2, false), 0, "{}", a.issue_kinds());
    assert_eq!(height(&a, first, 750.0), 0.0);
    assert_eq!(height(&a, first, 1900.0), LEVEL_H);
}

/// T-1269: built track keeps its level, so water at its end still leaves no room; T-2414: a
/// blueprint end goes up, its track ramping up before the water, in the same edit.
#[test]
fn an_end_on_track_over_water() {
    for built in [true, false] {
        let mut a = api();
        assert_eq!(a.add_route(&ends(&a, (0.0, 0.0), (1000.0, 0.0)), &[], 2, false), 0);
        if built {
            assert_eq!(a.construct_all(), 0, "{}", a.issue_kinds());
        }
        // a newer water mask puts the track's end in a river
        water(&mut a, &[(900.0, 1500.0)]);
        let node = (0..a.w.net.node_count() as u32).find(|&n| a.w.net.node_ok(n) && (a.w.net.node_x[n as usize] - base(&a).0 - 1000.0).abs() < 1.0).unwrap();
        let (bx, by) = base(&a);
        let e = [1.0, node as f64, 0.0, 0.0, 0.0, 0.0, 0.0, bx + 3000.0, by, 0.0];
        let pv = a.preview_route(&e, &[], 2, false);
        if built {
            assert_eq!(pv[0], 0.0);
            assert_eq!(a.issue_kinds(), "BridgeNoRoomBuilt");
            assert_ne!(a.add_route(&e, &[], 2, false), 0);
            assert_eq!(a.issue_kinds(), "BridgeNoRoomBuilt");
            continue;
        }
        assert_eq!(pv[0], 1.0, "{}", a.issue_kinds());
        assert_eq!(a.add_route(&e, &[], 2, false), 0, "{}", a.issue_kinds());
        assert_eq!(level_at_x(&a, 1000.0), 1);
        for e in alive(&a) {
            bridge_ok(&a, e);
        }
        assert!(problems(&a).is_empty(), "{:?}", problems(&a));
        // one undo puts the old track back as it was
        assert_eq!(a.undo(), 0);
        assert_eq!(level_at_x(&a, 1000.0), 0);
        assert_eq!(alive(&a).len(), 1);
    }
    // a 160 m gap to built track: with the blueprint end up, the leg is too short for the one ramp down it needs
    let mut a = ground_metres_api();
    assert_eq!(a.add_route(&ends(&a, (1160.0, 0.0), (2160.0, 0.0)), &[], 2, false), 0);
    assert_eq!(a.construct_all(), 0, "{}", a.issue_kinds());
    assert_eq!(a.add_route(&ends(&a, (0.0, 0.0), (1000.0, 0.0)), &[], 2, false), 0);
    water(&mut a, &[(1020.0, 1140.0)]);
    let at = |x: f64| (0..a.w.net.node_count() as u32).find(|&n| a.w.net.node_ok(n) && (a.w.net.node_x[n as usize] - base(&a).0 - x).abs() < 1.0).unwrap() as f64;
    let e = [1.0, at(1000.0), 0.0, 0.0, 0.0, 1.0, at(1160.0), 0.0, 0.0, 0.0];
    // Nine of thirteen cells are wet (110.8 m), within the resampling allowance for cut pieces.
    let before = alive(&a);
    assert_eq!(a.preview_route(&e, &[], 2, false)[0], 0.0);
    assert!(a.issue_kinds().starts_with("BridgeNoRoom"), "{}", a.issue_kinds());
    assert_eq!(a.issue_kinds(), "BridgeNoRoomBuilt");
    assert_ne!(a.add_route(&e, &[], 2, false), 0);
    assert_eq!(a.issue_kinds(), "BridgeNoRoomBuilt");
    assert_eq!(alive(&a), before);
    assert_eq!(level_at_x(&a, 1000.0), 0);

    // T-8158, T-8159: a blueprint loose end whose lifted stub would hit a +1 station stays at
    // ground level and the drawn piece shortens its first ramp down to the floor (or refuses with
    // BridgeNoRoom where even the floor has no room); without the station the stub is lifted.
    for (kind, kmh) in [(TrackKind::Maglev, 600.0), (TrackKind::HighSpeed, 320.0)] {
        for blocked in [true, false] {
            for &d in &[60.0, 170.0, 300.0, 385.0] {
                for &far in &[619.0 + d + 150.0 + 100.0, 619.0 + 3000.0] {
                    if !blocked && d != 385.0 {
                        continue;
                    }
                    let mut a = api();
                    let (bx, by) = base(&a);
                    let k = a.w.net.k_at(by);
                    if blocked {
                        let mut cross = ends(&a, (310.0 * k, -500.0 * k), (310.0 * k, 500.0 * k));
                        (cross[4], cross[9]) = (1.0, 1.0);
                        assert_eq!(a.add_route(&cross, &[], 2, false), 0, "{}", a.issue_kinds());
                        let ce = alive(&a)[0];
                        assert_eq!(a.add_station(0, ce, bx + 310.0 * k, by, 200, "Over".into()), 0, "{}", a.issues());
                    }
                    a.set_route_hsr(kind == TrackKind::HighSpeed);
                    a.set_route_kind(kind as u8);
                    a.set_design_speed(kmh);
                    assert_eq!(a.add_route(&ends(&a, (0.0, 0.0), (619.0 * k, 0.0)), &[], 2, false), 0, "{}", a.issue_kinds());
                    let before = alive(&a);
                    water(&mut a, &[((619.0 + d) * k, (619.0 + d + 150.0) * k)]);
                    let end = (0..a.w.net.node_count() as u32)
                        .find(|&n| a.w.net.node_ok(n) && (a.w.net.node_x[n as usize] - bx - 619.0 * k).abs() < 1.0 && (a.w.net.node_y[n as usize] - by).abs() < 1.0)
                        .unwrap();
                    let e = [1.0, end as f64, 0.0, 0.0, 0.0, 0.0, 0.0, bx + far * k, by, 0.0];
                    let tag = format!("{kind:?} blocked={blocked} d={d} far={far}");
                    let pv = a.preview_route(&e, &[], 2, false);
                    if blocked && d == 60.0 {
                        assert_eq!(pv[0], 0.0, "{tag}: {}", a.issue_kinds());
                        assert_eq!(a.issue_kinds(), "BridgeNoRoom", "{tag}");
                        assert_ne!(a.add_route(&e, &[], 2, false), 0, "{tag}");
                        assert_eq!(a.issue_kinds(), "BridgeNoRoom", "{tag}");
                        assert_eq!(level_at_x(&a, 619.0 * k), 0, "{tag}");
                        continue;
                    }
                    assert_eq!(pv[0], 1.0, "{tag}: {}", a.issue_kinds());
                    assert_eq!(a.add_route(&e, &[], 2, false), 0, "{tag}: {}", a.issue_kinds());
                    assert!(problems(&a).is_empty(), "{tag}: {:?}", problems(&a));
                    if !blocked {
                        assert_eq!(level_at_x(&a, 619.0 * k), 1, "{tag}");
                        continue;
                    }
                    assert_eq!(level_at_x(&a, 619.0 * k), 0, "{tag}");
                    let new_e = alive(&a).into_iter().find(|id| !before.contains(id)).unwrap();
                    bridge_ok(&a, new_e);
                    let (s0, s1) = a.w.net.edge_data(new_e).unwrap().ramps[0].span();
                    let rlen = s1 - s0;
                    let want = d - bridge::SHORE;
                    assert!((rlen - want).abs() <= WATER_STEP, "{tag}: first ramp {rlen} vs {want}");
                }
            }
        }
    }
}

#[test]
fn water_near_a_station_leaves_no_room() {
    let mut a = api();
    water(&mut a, &[(2100.0, 2300.0)]);
    assert_eq!(a.add_route(&ends(&a, (0.0, 0.0), (2000.0, 0.0)), &[], 2, false), 0);
    let end = a.w.net.node_count() as u32;
    let end = (0..end).find(|&n| a.w.net.node_ok(n) && (a.w.net.node_x[n as usize] - base(&a).0 - 2000.0).abs() < 1.0).unwrap();
    tool_station(&mut a, end, 100, "River");
    let e = [1.0, end as f64, 0.0, 0.0, 0.0, 0.0, 0.0, base(&a).0 + 4000.0, base(&a).1, 0.0];
    assert_eq!(a.preview_route(&e, &[], 2, false)[0], 0.0);
    assert_eq!(a.issue_kinds(), "BridgeNoRoomStation");
    assert_ne!(a.add_route(&e, &[], 2, false), 0);
    // water further out leaves the room, and the platform stays off the ramp
    water(&mut a, &[(2400.0, 2600.0)]);
    assert_eq!(a.add_route(&e, &[], 2, false), 0, "{}", a.issue_kinds());
    assert!(problems(&a).is_empty(), "{:?}", problems(&a));
}

#[test]
fn other_levels_are_left_alone() {
    // a viaduct is drawn as it is, a tunnel too, and neither gets ramps
    for level in [1.0, -1.0] {
        let mut a = api();
        water(&mut a, &[(1000.0, 1500.0)]);
        let mut e = ends(&a, (0.0, 0.0), (3000.0, 0.0));
        (e[4], e[9]) = (level, level);
        assert_eq!(a.add_route(&e, &[], 2, false), 0, "{}", a.issue_kinds());
        let edges = alive(&a);
        assert_eq!(edges.len(), 1);
        assert_eq!(height(&a, edges[0], 1250.0), level * 8.0);
        assert!(a.w.net.edge_vert(edges[0]).iter().all(|p| p[1] == level * 8.0), "flat at the level drawn");
    }
}

#[test]
fn a_curve_keeps_its_shape_with_a_bridge_on_it() {
    for world in [false, true] {
        // track going east, then a tangent arc turning north-east across the river
        let draw = |water_on: bool| {
            let mut a = if world { merc() } else { api() };
            if water_on {
                water(&mut a, &[(1300.0, 1450.0)]);
            }
            assert_eq!(a.add_route(&ends(&a, (0.0, 0.0), (600.0, 0.0)), &[], 2, false), 0);
            let node = (0..a.w.net.node_count() as u32).find(|&n| a.w.net.node_ok(n) && (a.w.net.node_x[n as usize] - base(&a).0 - 600.0).abs() < 1.0).unwrap();
            a.set_route_tangent(true);
            let (bx, by) = base(&a);
            let e = [1.0, node as f64, 0.0, 0.0, 0.0, 0.0, 0.0, bx + 2100.0, by + 1000.0, 0.0];
            let pv = a.preview_route(&e, &[], 2, false);
            assert_eq!(pv[0], 1.0, "world {world} water {water_on}: {}", a.issue_kinds());
            assert_eq!(a.add_route(&e, &[], 2, false), 0, "{}", a.issue_kinds());
            (a, pv)
        };
        let (dry, _) = draw(false);
        let (wet, pv) = draw(true);
        let edge = |a: &TrackApi| *alive(a).iter().max_by(|&&p, &&q| a.w.net.edge_len[p as usize].total_cmp(&a.w.net.edge_len[q as usize])).unwrap();
        let (d, w) = (edge(&dry), edge(&wet));
        bridge_ok(&wet, w);
        let (len_d, len_w) = (dry.w.net.edge_len[d as usize], wet.w.net.edge_len[w as usize]);
        assert!((len_d - len_w).abs() < 0.05, "same length: {len_d} {len_w}");
        let mut s = 0.0;
        while s < len_d {
            let (p, q) = (pos_at(dry.w.net.edge_pieces(d), s), pos_at(wet.w.net.edge_pieces(w), s));
            assert!((p.0 - q.0).hypot(p.1 - q.1) < 0.3, "world {world}: shape differs at {s}");
            s += 20.0;
        }
        // the ghost showed the same thing: the same length, the ramps laid (R36), and a price above the dry one
        assert!((pv[2] - len_w).abs() < 0.05);
        let highs = |p: &[f64]| p.chunks_exact(3).map(|p| (p[2] * 100.0).round() as i64).collect::<Vec<_>>();
        assert_eq!(highs(&pv[5 + 4 * pv[3] as usize..]), highs(&wet.edge_render(w)), "world {world}: the preview's ramps are the laid ones");
        assert!(pv[1] > first_edge_cost(&dry) * 0.99);
        assert!(problems(&wet).is_empty());
    }
}

/// T-817: a wide curve drawn at 320 km/h bridges a river like any other.
#[test]
fn a_design_speed_curve_bridges_a_river() {
    for world in [false, true] {
        for (tx, ty, from) in [(4000.0, 1000.0, 2000.0), (6000.0, 2500.0, 3000.0), (3000.0, 1500.0, 1500.0)] {
            let mut a = if world { merc() } else { api() };
            let width = 200.0 * a.w.net.k_at(base(&a).1);
            water(&mut a, &[(from, from + width)]);
            assert_eq!(a.add_route(&ends(&a, (0.0, 0.0), (600.0, 0.0)), &[], 2, false), 0);
            let node = (0..a.w.net.node_count() as u32).find(|&n| a.w.net.node_ok(n) && (a.w.net.node_x[n as usize] - base(&a).0 - 600.0).abs() < 1.0).unwrap();
            a.set_route_tangent(true);
            a.set_design_speed(320.0);
            let (bx, by) = base(&a);
            let e = [1.0, node as f64, 0.0, 0.0, 0.0, 0.0, 0.0, bx + tx, by + ty, 0.0];
            let r = a.add_route(&e, &[], 2, false);
            assert_eq!(r, 0, "world {world} to ({tx}, {ty}), water {from} + {width}: {}", a.issue_kinds());
            let w = *alive(&a).iter().max_by(|&&p, &&q| a.w.net.edge_len[p as usize].total_cmp(&a.w.net.edge_len[q as usize])).unwrap();
            assert!(!a.w.net.edge_water(w).is_empty(), "the curve crosses the water");
            bridge_ok(&a, w);
        }
    }
}

/// Curves in both frames against many rivers: a bridge keeps the shape and the ramps stay on
/// land, or the segment is refused for want of room on land and nothing else.
#[test]
fn bridges_on_curves_hold_the_shape_wherever_the_water_is() {
    let targets = [(2100.0, 1000.0), (1500.0, -1200.0), (2600.0, 300.0), (1100.0, 2400.0), (-300.0, 1800.0)];
    let (mut built, mut refused) = (0, vec![]);
    for world in [false, true] {
        for &(tx, ty) in &targets {
            let dry = {
                let mut a = if world { merc() } else { api() };
                assert_eq!(a.add_route(&ends(&a, (0.0, 0.0), (600.0, 0.0)), &[], 2, false), 0);
                let node = (0..a.w.net.node_count() as u32).find(|&n| a.w.net.node_ok(n) && (a.w.net.node_x[n as usize] - base(&a).0 - 600.0).abs() < 1.0).unwrap();
                a.set_route_tangent(true);
                let (bx, by) = base(&a);
                assert_eq!(a.add_route(&[1.0, node as f64, 0.0, 0.0, 0.0, 0.0, 0.0, bx + tx, by + ty, 0.0], &[], 2, false), 0, "{}", a.issue_kinds());
                a
            };
            let longest = |a: &TrackApi| *alive(a).iter().max_by(|&&p, &&q| a.w.net.edge_len[p as usize].total_cmp(&a.w.net.edge_len[q as usize])).unwrap();
            let d = longest(&dry);
            for from in (700..2400).step_by(130) {
                for width in [200.0 * dry.w.net.k_at(base(&dry).1), 200.0, 420.0] {
                    let mut a = if world { merc() } else { api() };
                    water(&mut a, &[(from as f64, from as f64 + width)]);
                    assert_eq!(a.add_route(&ends(&a, (0.0, 0.0), (600.0, 0.0)), &[], 2, false), 0);
                    let node = (0..a.w.net.node_count() as u32).find(|&n| a.w.net.node_ok(n) && (a.w.net.node_x[n as usize] - base(&a).0 - 600.0).abs() < 1.0).unwrap();
                    a.set_route_tangent(true);
                    let (bx, by) = base(&a);
                    let e = [1.0, node as f64, 0.0, 0.0, 0.0, 0.0, 0.0, bx + tx, by + ty, 0.0];
                    let pv = a.preview_route(&e, &[], 2, false);
                    let r = a.add_route(&e, &[], 2, false);
                    assert_eq!(pv[0] == 1.0, r == 0, "preview and edit agree");
                    let name = format!("world {world} to ({tx}, {ty}), water {from} + {width}");
                    if r != 0 {
                        assert_eq!(a.issue_kinds(), "BridgeNoRoom", "{name}");
                        refused.push(name);
                        continue;
                    }
                    let w = longest(&a);
                    if a.w.net.edge_water(w).is_empty() {
                        continue; // the curve never reaches this water
                    }
                    built += 1;
                    bridge_ok(&a, w);
                    assert!(problems(&a).is_empty(), "{name}: {:?}", problems(&a));
                    let len = dry.w.net.edge_len[d as usize];
                    assert!((len - a.w.net.edge_len[w as usize]).abs() < 0.05, "{name}: length");
                    let mut s = 0.0;
                    while s < len {
                        let (p, q) = (pos_at(dry.w.net.edge_pieces(d), s), pos_at(a.w.net.edge_pieces(w), s));
                        assert!((p.0 - q.0).hypot(p.1 - q.1) < 0.3, "{name}: shape differs at {s}");
                        s += 20.0;
                    }
                }
            }
        }
    }
    // a curve cut short of room for its ramps (a short arc, a tight turn) is refused; most are built
    assert!(built > 120 && built > refused.len(), "built {built}, refused {}", refused.len());
}

#[test]
fn a_bridge_off_constructed_track_and_quad_track() {
    let mut a = api();
    water(&mut a, &[(1200.0, 1500.0)]);
    assert_eq!(a.add_route(&ends(&a, (0.0, 0.0), (800.0, 0.0)), &[], 2, false), 0);
    assert_eq!(a.construct_all(), 0, "{}", a.issue_kinds());
    let built = alive(&a)[0];
    assert!(a.w.net.edge_built[built as usize]);
    let node = (0..a.w.net.node_count() as u32).find(|&n| a.w.net.node_ok(n) && (a.w.net.node_x[n as usize] - base(&a).0 - 800.0).abs() < 1.0).unwrap();
    let (bx, by) = base(&a);
    let e = [1.0, node as f64, 0.0, 0.0, 0.0, 0.0, 0.0, bx + 3000.0, by, 0.0];
    assert_eq!(a.add_route(&e, &[], 2, false), 0, "{}", a.issue_kinds());
    let new = *alive(&a).iter().find(|&&x| x != built).unwrap();
    assert!(!a.w.net.edge_built[new as usize], "the bridge is blueprint");
    assert!(a.w.net.edge_built[built as usize]);
    bridge_ok(&a, new);
    // quad track: both pairs cross on a bridge
    let mut q = api();
    q.old_quads = true;
    water(&mut q, &[(1000.0, 1300.0)]);
    let e = ends(&q, (0.0, 0.0), (3000.0, 0.0));
    let pv = q.preview_route(&e, &[], 4, false);
    assert_eq!(pv[0], 1.0, "{}", q.issue_kinds());
    assert_eq!(q.add_route(&e, &[], 4, false), 0, "{}", q.issue_kinds());
    let edges = alive(&q);
    assert!(edges.len() >= 2);
    for &x in &edges {
        if q.w.net.edge_water(x).is_empty() {
            continue;
        }
        bridge_ok(&q, x);
    }
    assert!(problems(&q).is_empty());
}

/// T-1895: a long snapped-style route through many close corners (a traced real line) across a
/// river in its middle, where no single leg near the water is long enough for a ramp: the ramps
/// spread over several legs (refused as "Not enough space for bridge ramps" before). The same
/// across a track at its level, ramped over.
#[test]
fn long_route_through_close_corners_bridges_mid_route() {
    for over_track in [false, true] {
        for (step, amp, wave) in [(150.0, 30.0, 400.0), (120.0, 40.0, 300.0), (100.0, 25.0, 250.0), (180.0, 60.0, 500.0), (90.0, 15.0, 200.0)] {
            let mut a = api();
            a.set_route_tangent(true);
            let (bx, by) = base(&a);
            if over_track {
                a.set_route_ramp(true);
                assert_eq!(a.add_route(&[0.0, 0.0, bx + 6150.0, by - 1500.0, 0.0, 0.0, 0.0, bx + 6150.0, by + 1500.0, 0.0], &[], 2, false), 0, "{}", a.issue_kinds());
            } else {
                water(&mut a, &[(6000.0, 6300.0)]);
            }
            let before = alive(&a);
            let mut pis = vec![];
            let mut x = step;
            while x < 12000.0 - step / 2.0 {
                pis.extend([bx + x, by + amp * (x / wave).sin(), 0.0, 0.0]);
                x += step;
            }
            let e = [0.0, 0.0, bx, by, 0.0, 0.0, 0.0, bx + 12000.0, by + amp * (12000.0 / wave).sin(), 0.0];
            assert_eq!(a.add_route(&e, &pis, 2, false), 0, "track {over_track} step {step}: {}", a.issue_kinds());
            assert!(problems(&a).is_empty(), "{:?}", problems(&a));
            // up at x = 6150 (the river's middle, or the track crossed)
            let new: Vec<u32> = alive(&a).into_iter().filter(|e| !before.contains(e)).collect();
            let (cx, cy) = (bx + 6150.0, by + amp * (6150.0f64 / wave).sin());
            let e = *new.iter().min_by(|&&p, &&q| a.w.net.project(p, cx, cy).1.total_cmp(&a.w.net.project(q, cx, cy).1)).unwrap();
            let top = height(&a, e, a.w.net.project(e, cx, cy).0);
            assert!((top - LEVEL_H).abs() < 1e-6, "track {over_track} step {step}: {top} m at the crossing");
        }
    }
}

/// T-3106: street tram track stays at ground level over water, with no ramps and no refusal; off-street
/// tram track and rail over the same river are raised on a bridge; street track reshaped by hand becomes
/// tram track and is refused at ground level; rebuilt as tram it is refused, rebuilt as itself it is not.
#[test]
fn street_tram_crosses_water_at_ground_level_and_others_are_raised() {
    for kind in [0u8, 3] {
        let mut a = api();
        water(&mut a, &[(1000.0, 1500.0)]);
        a.set_route_kind(kind);
        let e = ends(&a, (0.0, 0.0), (3000.0, 0.0));
        assert_eq!(a.add_route(&e, &[], 2, false), 0, "kind {kind}: {}", a.issue_kinds());
        let edges = alive(&a);
        assert!(edges.iter().any(|&e| a.w.net.laid_ramps(e).iter().any(|r| r.to == 1)), "kind {kind} is raised");
        assert!(problems(&a).is_empty(), "kind {kind}: {:?}", problems(&a));
    }
    let mut a = api();
    a.set_cash(1e6);
    water(&mut a, &[(1000.0, 1500.0)]);
    a.set_route_kind(2);
    let e = ends(&a, (0.0, 0.0), (3000.0, 0.0));
    let pv = a.preview_route(&e, &[], 2, false);
    assert_eq!(pv[0], 1.0, "{}", a.issue_kinds());
    assert_eq!(a.add_route(&e, &[], 2, false), 0, "{}", a.issue_kinds());
    let edges = alive(&a);
    assert_eq!(edges.len(), 1);
    let (s, len) = (edges[0], a.w.net.edge_len[edges[0] as usize]);
    assert_eq!(a.w.net.edge_kind[s as usize], TrackKind::StreetTram);
    assert!(!a.w.net.edge_water(s).is_empty());
    let mut x = 0.0;
    while x <= len {
        assert_eq!(height(&a, s, x), 0.0, "ramp at {x}");
        x += 5.0;
    }
    assert!(problems(&a).is_empty(), "{:?}", problems(&a));
    // shaped by hand it is tram track and may not stay on the ground
    assert_ne!(a.set_edge_pis(s, &[bx_of(&a) + 1250.0, base(&a).1 + 30.0, 0.0]), 0);
    // rebuilt as tram track it would have the same problem, as itself it has none
    assert_eq!(a.construct_all(), 0, "{}", a.issue_kinds());
    let q = a.rebuild_quote(&edges, &[], 99.0, 4, &[]);
    assert_eq!((q[1], q[3]), (0.0, 1.0), "{q:?} {}", a.issue_kinds());
    assert!(a.issue_kinds().contains("GroundOverWater"), "{}", a.issue_kinds());
    assert_eq!(a.w.net.edge_kind[s as usize], TrackKind::StreetTram);
}

/// T-3130: a street route's corner over water, the curve that would be cut out as tram track (it leaves
/// the street by more than `OFF_STREET_M`), stays street track at ground level instead of being refused.
#[test]
fn a_street_corner_over_water_stays_street_track() {
    let mut a = api();
    a.set_cash(1e6);
    // the right angle's 30 m curve runs from x 470 to 500
    water(&mut a, &[(460.0, 510.0)]);
    a.set_route_kind(2);
    let (bx, by) = base(&a);
    let e = ends(&a, (0.0, 0.0), (500.0, 500.0));
    let pis = [bx + 500.0, by, 30.0, 0.0];
    let pv = a.preview_route(&e, &pis, 2, false);
    assert_eq!(pv[0], 1.0, "{}", a.issue_kinds());
    assert_eq!(a.add_route(&e, &pis, 2, false), 0, "{}", a.issue_kinds());
    let net = &a.w.net;
    let edges = alive(&a);
    assert!(edges.iter().all(|&e| net.edge_kind[e as usize] == TrackKind::StreetTram), "{:?}", edges.iter().map(|&e| net.edge_kind[e as usize]).collect::<Vec<_>>());
    assert!(edges.iter().any(|&e| !net.edge_water(e).is_empty()));
    assert!(edges.iter().all(|&e| (0..=net.edge_len[e as usize] as usize).step_by(5).all(|s| height(&a, e, s as f64) == 0.0)));
    assert!(problems(&a).is_empty(), "{:?}", problems(&a));
}

fn bx_of(a: &TrackApi) -> f64 {
    base(a).0
}

/// T-3421: high-speed track drawn at 320 over water keeps its speed over the bridge's ramps.
#[test]
fn a_high_speed_bridge_keeps_its_design_speed() {
    for (tx, ty, from, width) in [(4000.0, 0.0, 2000.0, 200.0), (6000.0, 2500.0, 3000.0, 200.0), (3000.0, 1500.0, 1500.0, 200.0), (9000.0, 0.0, 4000.0, 600.0)] {
        let mut a = ground_metres_api();
        water(&mut a, &[(from, from + width)]);
        a.set_design_speed(320.0);
        a.set_route_hsr(true);
        let e = ends(&a, (0.0, 0.0), (tx, ty));
        assert_eq!(a.preview_route(&e, &[], 2, false)[0], 1.0, "{}", a.issue_kinds());
        let slowest = a.preview_render_speeds().iter().copied().fold(f32::INFINITY, f32::min);
        assert_eq!(a.add_route(&e, &[], 2, false), 0, "{}", a.issue_kinds());
        let radii: Vec<f64> = alive(&a).iter().flat_map(|&e| a.w.net.edge_pieces(e).iter().filter(|p| p.k != 0.0).map(|p| p.ground_radius()).collect::<Vec<_>>()).collect();
        let wet = alive(&a).iter().any(|&e| !a.w.net.edge_water(e).is_empty());
        assert!(wet, "crosses the water");
        assert!(slowest > 319.0, "to ({tx}, {ty}) water {from}+{width}: slowest {slowest} km/h, radii {radii:?}");
    }
}

#[test]
fn a_high_speed_bridge_with_clicked_corners_keeps_its_design_speed() {
    // T-3421: clicked corners over 160 get the target's radius (2,806 m at 200, 4,385 at 250, 7,183 at 320)
    for kmh in [200.0, 250.0, 320.0] {
        for (w0, w1) in [(1000.0, 1300.0), (5000.0, 5500.0)] {
            let mut a = api();
            water(&mut a, &[(w0, w1)]);
            a.set_design_speed(kmh);
            a.set_route_hsr(true);
            let (bx, by) = base(&a);
            let e = ends(&a, (0.0, 0.0), (12000.0, 0.0));
            let pis = [bx + 3000.0, by + 40.0, 0.0, 0.0, bx + 6000.0, by - 40.0, 0.0, 0.0, bx + 9000.0, by + 40.0, 0.0, 0.0];
            assert_eq!(a.preview_route(&e, &pis, 2, false)[0], 1.0, "{}", a.issue_kinds());
            let slowest = a.preview_render_speeds().iter().copied().fold(f32::INFINITY, f32::min) as f64;
            assert_eq!(a.add_route(&e, &pis, 2, false), 0, "{}", a.issue_kinds());
            let radii: Vec<f64> = alive(&a).iter().flat_map(|&e| a.w.net.edge_pieces(e).iter().filter(|p| p.k != 0.0).map(|p| p.ground_radius()).collect::<Vec<_>>()).collect();
            assert!(slowest > kmh - 0.6, "{kmh}, water {w0}: slowest {slowest} km/h, radii {radii:?}");
        }
    }
}

#[test]
fn a_traced_high_speed_line_over_water_keeps_its_speed() {
    for bands in [vec![(1000.0, 1400.0)], vec![(3200.0, 3500.0)], vec![(500.0, 700.0), (2900.0, 3300.0), (3800.0, 4000.0)]] {
        let mut a = merc();
        water(&mut a, &bands);
        a.set_design_speed(320.0);
        a.set_route_hsr(true);
        let (bx, by) = base(&a);
        let k = crate::track::frame::merc_k(by);
        let mut xy: Vec<(f64, f64)> = (0..=300).map(|i| (bx + i as f64 * 10.0 * k, by)).collect();
        let (r, turn) = (7500.0, 40f64.to_radians());
        for i in 1..=(r * turn / 10.0) as usize {
            let t = i as f64 * 10.0 / r;
            xy.push((bx + (3000.0 + r * t.sin()) * k, by + (r - r * t.cos()) * k));
        }
        let (ex, ey) = *xy.last().unwrap();
        for i in 1..=300 {
            xy.push((ex + i as f64 * 10.0 * k * turn.cos(), ey + i as f64 * 10.0 * k * turn.sin()));
        }
        let lonlat: Vec<f64> = xy.iter().flat_map(|&(x, y)| a.to_lonlat(x, y)).collect();
        let t = a.trace_route(&lonlat, 25.0, 2, 0.0);
        let (sx, sy) = xy[0];
        let (fx, fy) = *xy.last().unwrap();
        let e = [0.0, 0.0, sx, sy, 0.0, 0.0, 0.0, fx, fy, 0.0];
        assert_eq!(a.preview_route(&e, &t[3..], 2, false)[0], 1.0, "{bands:?}: {}", a.issue_kinds());
        let slowest = a.preview_render_speeds().iter().copied().fold(f32::INFINITY, f32::min);
        assert_eq!(a.add_route(&e, &t[3..], 2, false), 0, "{bands:?}: {}", a.issue_kinds());
        let radii: Vec<f64> = alive(&a).iter().flat_map(|&e| a.w.net.edge_pieces(e).iter().filter(|p| p.k != 0.0).map(|p| p.ground_radius()).collect::<Vec<_>>()).collect();
        assert!(slowest > 300.0, "{bands:?}: slowest {slowest} km/h, radii {radii:?}");
    }
}
