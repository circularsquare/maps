use super::*;
use crate::track::capacity::{crossover_diamonds, update_is_whole, ResKind};
use crate::track::wasm::test_util::{ends, free};

fn api() -> TrackApi {
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_cash(1e5);
    a.set_route_tangent(true);
    a
}

fn on_edge(e: u32, x: f64, y: f64) -> [f64; 5] {
    [2.0, e as f64, x, y, 0.0]
}

fn on_node(n: u32) -> [f64; 5] {
    [1.0, n as f64, 0.0, 0.0, 0.0]
}

fn edge_over(a: &TrackApi, x: f64) -> u32 {
    let n = &a.w.net;
    (0..n.edge_count() as u32)
        .find(|&e| {
            if !n.edge_ok(e) || n.edge_recs[e as usize].n() < 2 {
                return false;
            }
            let (xa, xb) = (n.node_x[n.edge_a[e as usize] as usize], n.node_x[n.edge_b[e as usize] as usize]);
            xa.min(xb) <= x && xa.max(xb) >= x
        })
        .unwrap()
}

fn add_crossover(a: &mut TrackApi, end_a: [f64; 5], join_a: (f64, f64), end_b: [f64; 5], join_b: (f64, f64)) -> u32 {
    let before = a.w.net.edge_count() as u32;
    a.set_route_join(&[join_a.0, join_a.1, join_b.0, join_b.1]);
    assert_eq!(a.add_route(&ends(end_a, end_b), &[], 1, false), 0, "{}", a.issues());
    a.set_route_join(&[]);
    (before..a.w.net.edge_count() as u32)
        .find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_recs[e as usize].n() == 1)
        .expect("expected new crossover single")
}

fn construct_all(a: &mut TrackApi) {
    let es: Vec<u32> = (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e) && !a.w.net.edge_built[e as usize]).collect();
    let ns: Vec<u32> = (0..a.w.net.node_count() as u32).filter(|&n| a.w.net.node_ok(n) && a.w.net.platform_len(n) > 0 && !a.w.net.station_built(n)).collect();
    if !es.is_empty() || !ns.is_empty() {
        assert_eq!(a.construct(&es, &ns), 0, "{}", a.issues());
    }
}

fn add_line(a: &mut TrackApi, name: &str, stops: &[u32], trains: u32) -> u32 {
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, stops, trains, trains, trains, 30.0, 120.0, 6, 0xe00000, name.into()), 0, "{}", a.issues());
    id
}

fn add_station_at(a: &mut TrackApi, x: f64, name: &str) -> u32 {
    let e = edge_over(a, x);
    let n_before = a.w.net.node_count() as u32;
    assert_eq!(a.add_station(2, e, x, 0.0, 200, name.into()), 0, "{}", a.issues());
    (n_before..a.w.net.node_count() as u32)
        .find(|&n| a.w.net.node_ok(n) && a.w.net.platform_len(n) > 0)
        .unwrap()
}

fn kept_ok(a: &mut TrackApi) {
    let diff = a.kept_check(&[4.0, 6.0, 4.0, 6.0, 4.0]);
    assert!(diff.is_empty(), "kept_check failed: {diff}");
}

#[test]
fn t5121_s4_adjacent_crossover_has_no_diamond() {
    let mut a = api();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1000.0, 0.0)), &[], 4, false), 0, "{}", a.issues());
    let e = edge_over(&a, 500.0);
    // Slot 0 (+6 m) to slot 1 (+2 m) is adjacent: no intermediate track crossed.
    let _xo = add_crossover(&mut a, on_edge(e, 400.0, 0.0), (400.0, 6.0), on_edge(e, 560.0, 0.0), (560.0, 2.0));
    assert!(crossover_diamonds(&a.w.net).is_empty(), "adjacent crossover must not create a diamond");
    assert!(a.crossings_info().is_empty(), "adjacent crossover must not emit an X mark");
    kept_ok(&mut a);
}

#[test]
fn t5121_s4_non_adjacent_crossover_conflicts_only_crossed_slot() {
    let mut a = api();
    // 4-track straight bundle 0..2000 m: slots 0..3 at +6, +2, -2, -6 m.
    // Make slots 0, 1, 2, 3 all two-way so test lines can run on any chosen slot via set_line_slot_ways / paths.
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 4, false), 0, "{}", a.issues());
    let e0 = edge_over(&a, 1000.0);
    // Draw a non-adjacent crossover from slot 0 (+6 m) at x=900 to slot 2 (-2 m) at x=1100.
    // This crosses ONLY slot 1 (+2 m) at x=1000; slot 3 (-6 m) is untouched.
    let xo = add_crossover(&mut a, on_edge(e0, 900.0, 0.0), (900.0, 6.0), on_edge(e0, 1100.0, 0.0), (1100.0, -2.0));
    let diamonds = crossover_diamonds(&a.w.net);
    assert_eq!(diamonds.len(), 1, "0->2 crossover must cross exactly slot 1: {diamonds:?}");
    let d = diamonds[0];
    assert_eq!(d.e1, xo);
    assert!((d.x - 1000.0).abs() < 1.0, "diamond x near 1000: {}", d.x);
    assert!((d.y - 2.0 * a.w.net.k_at(0.0)).abs() < 0.5, "diamond y on slot 1 (+2 m): {}", d.y);

    // T-5204: blueprint diamond emits no X mark until active running lines use both crossed tracks.
    assert!(a.crossings_info().is_empty(), "blueprint diamond mark is hidden");
    kept_ok(&mut a);

    // Construct track: with no lines, built diamond mark is hidden.
    construct_all(&mut a);
    assert!(a.crossings_info().is_empty(), "built unused diamond mark is hidden");
    kept_ok(&mut a);

    // Add two stations on the outer ends (200 m, 1800 m) and branches off slot 0 and slot 2 so the
    // North->South line MUST take slot 0 -> xo -> slot 2!
    let st_w = add_station_at(&mut a, 200.0, "West");
    let st_e = add_station_at(&mut a, 1800.0, "East");
    construct_all(&mut a);

    let e_w = edge_over(&a, 600.0);
    a.set_route_join(&[600.0, 6.0, f64::NAN, f64::NAN]);
    assert_eq!(a.add_route(&ends(on_edge(e_w, 600.0, 0.0), free(300.0, 400.0)), &[], 1, false), 0, "{}", a.issues());
    a.set_route_join(&[]);
    let e_n = (0..a.w.net.edge_count() as u32)
        .find(|&e| a.w.net.edge_ok(e) && a.w.net.node_y[a.w.net.edge_b[e as usize] as usize] > 300.0)
        .unwrap();
    let st_n = a.w.net.edge_b[e_n as usize];
    assert_eq!(a.add_station(1, st_n, 0.0, 0.0, 200, "North".into()), 0, "{}", a.issues());

    let e_e = edge_over(&a, 1400.0);
    a.set_route_join(&[1400.0, -2.0, f64::NAN, f64::NAN]);
    assert_eq!(a.add_route(&ends(on_edge(e_e, 1400.0, 0.0), free(1700.0, -400.0)), &[], 1, false), 0, "{}", a.issues());
    a.set_route_join(&[]);
    let e_s = (0..a.w.net.edge_count() as u32)
        .find(|&e| a.w.net.edge_ok(e) && a.w.net.node_y[a.w.net.edge_b[e as usize] as usize] < -300.0)
        .unwrap();
    let st_s = a.w.net.edge_b[e_s as usize];
    assert_eq!(a.add_station(1, st_s, 0.0, 0.0, 200, "South".into()), 0, "{}", a.issues());
    construct_all(&mut a);

    // Make all 4-track pieces and crossover two-way so both lines route cleanly regardless of direction.
    let multi: Vec<u32> = (0..a.w.net.edge_count() as u32)
        .filter(|&e| a.w.net.edge_ok(e) && a.w.net.edge_recs[e as usize].n() == 4)
        .collect();
    for e in multi {
        assert_eq!(a.set_tracks_way(&[e, e, e, e], &[0, 1, 2, 3], &[3, 3, 3, 3]), 0, "{}", a.issues());
    }
    assert_eq!(a.set_tracks_way(&[xo], &[0], &[3]), 0, "{}", a.issues());

    // Line 0: North -> South (must use crossover `xo`).
    let l_xo = add_line(&mut a, "XO", &[st_n, st_s], 6);
    let uses_xo = a.w.svc.lines[l_xo as usize].runs[0].segs.iter().any(|&p| a.w.net.d_piece(p.edge()) == xo);
    assert!(uses_xo, "North-South line must use crossover single {xo}");

    // T-5204: with only the crossover line running (no line on slot 1), diamond mark is hidden,
    // and there is NO Crossing capacity resource yet.
    assert!(a.crossings_info().is_empty(), "single-side diamond mark is hidden");
    assert!(!a.w.svc.cap.res.iter().any(|r| r.kind == ResKind::Crossing), "no crossing resource with only one side used");
    kept_ok(&mut a);

    // T-6111: no track change without a crossover — lay crossovers between slot 1 (+2 m) and slot 2 (-2 m) outside the
    // branches so Mid can run eastbound on slot 1 and return westbound on slot 2 (and prevent Mid from bypassing slot 1
    // via slot 0 -> xo on the unused west stub).
    let e_xw = edge_over(&a, 400.0);
    let xo_w = add_crossover(&mut a, on_edge(e_xw, 350.0, 0.0), (350.0, 2.0), on_edge(e_xw, 450.0, 0.0), (450.0, -2.0));
    let e_xe = edge_over(&a, 1600.0);
    let xo_e = add_crossover(&mut a, on_edge(e_xe, 1550.0, 0.0), (1550.0, -2.0), on_edge(e_xe, 1650.0, 0.0), (1650.0, 2.0));
    assert_eq!(a.set_tracks_way(&[xo_w, xo_e], &[0, 0], &[3, 3]), 0, "{}", a.issues());
    construct_all(&mut a);

    // Re-read the diamond after adding stations and branches (splitting edges recompiles TrackIds).
    let d = crossover_diamonds(&a.w.net)[0];
    // Pin slot 1 as the only way W->E on the middle host piece `d.e2` so Line 1 (West -> East) MUST
    // run on slot 1 outbound and an uncrossed slot on return!
    let (ea, eb) = (a.w.net.edge_a[d.e2 as usize] as usize, a.w.net.edge_b[d.e2 as usize] as usize);
    let (east_way, west_way) = if a.w.net.node_x[ea] < a.w.net.node_x[eb] { (1u8, 2u8) } else { (2u8, 1u8) };
    assert_eq!(a.set_tracks_way(&[d.e2, d.e2, d.e2, d.e2], &[0, 1, 2, 3], &[west_way, east_way, west_way, west_way]), 0, "{}", a.issues());
    let e_west_stub = edge_over(&a, 250.0);
    let (wa, wb) = (a.w.net.edge_a[e_west_stub as usize] as usize, a.w.net.edge_b[e_west_stub as usize] as usize);
    let stub_west = if a.w.net.node_x[wa] < a.w.net.node_x[wb] { 2u8 } else { 1u8 };
    assert_eq!(a.set_tracks_way(&[e_west_stub], &[0], &[stub_west]), 0, "{}", a.issues());
    let d = crossover_diamonds(&a.w.net)[0];
    let l_mid = add_line(&mut a, "Mid", &[st_w, st_e], 6);
    construct_all(&mut a);
    let mid_uses_slot1 = a.w.svc.lines[l_mid as usize].runs[0].segs.iter().any(|&p| a.w.net.d_track(p.edge()) == d.track2);
    assert!(mid_uses_slot1, "Mid line outbound must use crossed slot 1");

    // Now BOTH sides of the diamond have running lines:
    // 1. Built X mark is kind=0 (active flat crossing).
    let cx_both = a.crossings_info();
    assert_eq!(cx_both.len(), 6, "one active X mark: {cx_both:?}");
    assert_eq!(cx_both[2], 0.0, "kind 0 when both crossed tracks have lines");
    assert_eq!(cx_both[4], 1.0, "built=1");
    kept_ok(&mut a);

    // 2. Capacity has ResKind::Crossing resources ONLY for the crossed slot 1 and crossover (not slot 3).
    let x_res: Vec<usize> = (0..a.w.svc.cap.res.len()).filter(|&r| a.w.svc.cap.res[r].kind == ResKind::Crossing).collect();
    assert!(!x_res.is_empty(), "expected ResKind::Crossing resources for diamond");
    for &r in &x_res {
        assert!(a.w.svc.cap.rho[r][0] > 0.0, "crossing resource must have positive load");
        assert!(a.w.svc.cap.delay[r][0] > 0.0, "crossing resource must cause delay");
        // Return run of l_mid (run 1, on slot 0/2/3, NOT slot 1) must NOT be in this resource!
        for u in a.w.svc.cap.users_of(r) {
            if u.line == l_mid {
                assert_eq!(u.run, 0, "only outbound run on slot 1 conflicts; return run on uncrossed slot must not");
            }
        }
    }

    // 3. flat_loads_in and line_marks both report the diamond crossing (kind 5).
    let loads = a.flat_loads_in(0);
    assert!(loads.chunks(7).any(|row| row[4] == 5.0 && (row[0] - d.x).abs() < 1.0 && (row[1] - d.y).abs() < 1.0), "flat_loads_in missing diamond: {loads:?}");
    let lm = a.line_marks(l_xo);
    assert!(lm.len() >= 6 && lm[0] == 5.0, "line_marks for crossover line should include kind 5 crossing: {lm:?}");

    // 4. Incremental Capacity::update matches fresh Capacity::build to the bit!
    update_is_whole(&mut a.w, &[l_xo], None);
    update_is_whole(&mut a.w, &[l_mid], None);
}

#[test]
fn t5121_s4_outer_to_outer_crossover_makes_two_diamonds() {
    let mut a = api();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1000.0, 0.0)), &[], 4, false), 0, "{}", a.issues());
    let e = edge_over(&a, 500.0);
    // Slot 0 (+6 m) to slot 3 (-6 m) crosses BOTH slot 1 (+2 m) and slot 2 (-2 m).
    let _xo = add_crossover(&mut a, on_edge(e, 350.0, 0.0), (350.0, 6.0), on_edge(e, 650.0, 0.0), (650.0, -6.0));
    let diamonds = crossover_diamonds(&a.w.net);
    assert_eq!(diamonds.len(), 2, "0->3 crossover must cross slots 1 and 2: {diamonds:?}");
    let k = a.w.net.k_at(0.0);
    let mut ys: Vec<f64> = diamonds.iter().map(|d| d.y / k).collect();
    ys.sort_by(|a, b| a.total_cmp(b));
    assert!((ys[0] - (-2.0)).abs() < 0.3 && (ys[1] - 2.0).abs() < 0.3, "diamonds on +2 m and -2 m: {ys:?}");
    assert!((diamonds[0].x - diamonds[1].x).abs() > 30.0, "two diamonds at distinct x along S-curve: {diamonds:?}");
    assert!(a.crossings_info().is_empty(), "blueprint diamonds emit no X marks (T-5204)");
    kept_ok(&mut a);
}

#[test]
fn t5121_s4_multi_piece_crossover_makes_one_diamond_no_duplicate() {
    let mut a = api();
    // Two 4-track pieces joined at x=500.
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(500.0, 0.0)), &[], 4, false), 0, "{}", a.issues());
    let mid_n = (0..a.w.net.node_count() as u32)
        .find(|&n| a.w.net.node_ok(n) && (a.w.net.node_x[n as usize] - 500.0).abs() < 1.0)
        .unwrap();
    assert_eq!(a.add_route(&ends(on_node(mid_n), free(1000.0, 0.0)), &[], 4, false), 0, "{}", a.issues());
    let e_l = edge_over(&a, 350.0);
    let e_r = edge_over(&a, 650.0);
    assert_ne!(e_l, e_r);
    // Symmetric 0 -> 2 crossover from x=400 to x=600: midpoint is right at the plain joint x=500!
    let _xo = add_crossover(&mut a, on_edge(e_l, 400.0, 0.0), (400.0, 6.0), on_edge(e_r, 600.0, 0.0), (600.0, -2.0));
    let diamonds = crossover_diamonds(&a.w.net);
    assert_eq!(diamonds.len(), 1, "exactly one diamond even when crossing falls on plain joint: {diamonds:?}");
    assert!((diamonds[0].x - 500.0).abs() < 1.0, "diamond x at 500: {}", diamonds[0].x);
    assert!(a.crossings_info().is_empty(), "blueprint diamond emits no X mark (T-5204)");
    kept_ok(&mut a);
}

#[test]
fn t5121_s4_scissors_crossover_diamond_and_parallel_non_crossing() {
    let mut a = api();
    // 2-track piece 0..1000 m with shared-node scissors (0->1 and 1->0) between x=400 and x=600.
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let e0 = edge_over(&a, 500.0);
    let xo1 = add_crossover(&mut a, on_edge(e0, 400.0, 0.0), (400.0, 2.0), on_edge(e0, 600.0, 0.0), (600.0, -2.0));
    assert!(crossover_diamonds(&a.w.net).is_empty(), "single adjacent crossover has no diamond");
    let (n1, n2) = (a.w.net.edge_a[xo1 as usize], a.w.net.edge_b[xo1 as usize]);
    let xo2 = add_crossover(&mut a, on_node(n1), (400.0, -2.0), on_node(n2), (600.0, 2.0));
    let diamonds = crossover_diamonds(&a.w.net);
    assert_eq!(diamonds.len(), 1, "scissors must create 1 diamond between xo1 and xo2: {diamonds:?}");
    assert_eq!((diamonds[0].e1, diamonds[0].e2), (xo1, xo2));
    assert!((diamonds[0].x - 500.0).abs() < 1.0 && diamonds[0].y.abs() < 0.5, "scissors diamond at centre: {:?}", diamonds[0]);
    assert!(a.crossings_info().is_empty(), "blueprint scissors diamond emits no X mark (T-5204)");
    let gc = a.guard_conflicts();
    assert_eq!(gc[0], 1.0, "scissors included in guard_conflicts: {gc:?}");
    kept_ok(&mut a);

    // Parallel non-crossing crossovers on a 4-track bundle (0->1 and 2->3 on the same nodes) must make 0 diamonds!
    let mut b = api();
    assert_eq!(b.add_route(&ends(free(0.0, 0.0), free(1000.0, 0.0)), &[], 4, false), 0, "{}", b.issues());
    let e = edge_over(&b, 500.0);
    let c1 = add_crossover(&mut b, on_edge(e, 400.0, 0.0), (400.0, 6.0), on_edge(e, 600.0, 0.0), (600.0, 2.0));
    let (na, nb) = (b.w.net.edge_a[c1 as usize], b.w.net.edge_b[c1 as usize]);
    let _c2 = add_crossover(&mut b, on_node(na), (400.0, -2.0), on_node(nb), (600.0, -6.0));
    assert!(crossover_diamonds(&b.w.net).is_empty(), "parallel 0->1 and 2->3 crossovers do not cross");
    assert!(b.crossings_info().is_empty());
    kept_ok(&mut b);
}
