use super::*;
use crate::track::tests::{edge, node, single, station, world};
use crate::track::wasm::test_util::api_bare as api;

/// `balloon_fixture` with a long loop (about 40 km): from M, back to A is quicker by reversing at M
/// than round the loop.
fn long_balloon() -> (TrackWorld, [u32; 4]) {
    let mut w = world();
    let a = node(&mut w, -3000.0, 0.0, 0);
    let m = node(&mut w, 0.0, 0.0, 0);
    let j = node(&mut w, 3000.0, 0.0, 0);
    let k = node(&mut w, 5000.0, 1500.0, 0);
    single(&mut w, a, m, &[], 0).unwrap();
    single(&mut w, m, j, &[], 0).unwrap();
    single(&mut w, j, k, &[(3400.0, 0.0)], 0).unwrap();
    edge(&mut w, k, j, &[(13000.0, 9000.0), (16000.0, -6000.0), (3800.0, 0.0)], 0).unwrap();
    for n in [a, m, k] {
        station(&mut w, n, 200);
    }
    (w, [a, m, j, k])
}

/// T-1674: S0 - S1 - T - J - M along x, and a branch J - B1 - B2 - B3 leaving J towards M (from T
/// a train may take either; from M to the branch it has to turn back).
fn y_fixture() -> (TrackWorld, [u32; 8]) {
    let mut w = world();
    let s0 = node(&mut w, -6000.0, 0.0, 0);
    let s1 = node(&mut w, -3000.0, 0.0, 0);
    let t = node(&mut w, 0.0, 0.0, 0);
    let j = node(&mut w, 3000.0, 0.0, 0);
    let m = node(&mut w, 6000.0, 0.0, 0);
    let b1 = node(&mut w, 5000.0, 1500.0, 0);
    let b2 = node(&mut w, 6600.0, 3000.0, 0);
    let b3 = node(&mut w, 8200.0, 4500.0, 0);
    single(&mut w, s0, s1, &[], 0).unwrap();
    single(&mut w, s1, t, &[], 0).unwrap();
    single(&mut w, t, j, &[], 0).unwrap();
    single(&mut w, j, m, &[], 0).unwrap();
    edge(&mut w, j, b1, &[(3400.0, 0.0)], 0).unwrap();
    edge(&mut w, b1, b2, &[], 0).unwrap();
    single(&mut w, b2, b3, &[], 0).unwrap();
    for n in [s0, s1, t, m, b1, b2, b3] {
        station(&mut w, n, 200);
    }
    (w, [s0, s1, t, j, m, b1, b2, b3])
}

/// The stations a line's path runs through in order, stops or not, and where it turns back.
fn path_stations(a: &TrackApi, l: u32) -> (Vec<u32>, Vec<u32>) {
    let net = &a.w.net;
    let path = net.line_path(l);
    let nodes = std::iter::once(net.path_nodes(path[0]).0).chain(path.iter().map(|&p| net.path_nodes(p).1));
    (nodes.filter(|&n| net.is_station(n)).collect(), turn_nodes(net, net.line_stops(l), path))
}

/// T-1674: stops added along a branch go in route order. Out along the trunk and up the branch
/// the line runs straight through; on a copy that also keeps a stop on the Y's other arm (Anita's
/// "Line 1 copy"), the branch stops are served on the pass that leads on to the rest of the line,
/// and the train turns back only at the far one, which the stops require.
#[test]
fn branch_stops_go_in_route_order() {
    let (w, [s0, s1, t, _, m, b1, b2, b3]) = y_fixture();
    let mut a = api();
    a.w = w;
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &[s0, t], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    for s in [b3, b1, b2, s1] {
        let stops: Vec<u32> = a.insert_stop(id, s).iter().map(|&x| x as u32).collect();
        assert_eq!(a.set_stops(id, &stops), 0, "{}", a.issues());
    }
    assert_eq!(a.w.net.line_stops(id), &[s0, s1, t, b1, b2, b3]);
    assert_eq!(path_stations(&a, id), (vec![s0, s1, t, b1, b2, b3], vec![]));
    // a copy with M (on the other arm) at one end and the trunk's end taken off, then the trunk
    // stops added back from the branch point outwards
    let copy = a.new_line_id();
    assert_eq!(a.copy_line(id, copy, "L copy".into()), 0, "{}", a.issues());
    assert_eq!(a.set_stops(copy, &[m, t, b1, b2, b3]), 0, "{}", a.issues());
    for s in [s1, s0] {
        let stops: Vec<u32> = a.insert_stop(copy, s).iter().map(|&x| x as u32).collect();
        assert_eq!(a.set_stops(copy, &stops), 0, "{}", a.issues());
    }
    assert_eq!(a.w.net.line_stops(copy), &[m, s0, s1, t, b1, b2, b3]);
    assert_eq!(path_stations(&a, copy), (vec![m, t, s1, s0, s1, t, b1, b2, b3], vec![s0]));
    assert_eq!(a.line_reversals(copy), [1.0]);
}

/// T-1899: A - JA, then from JA to JB a direct stretch (10 km) and a long way round north through
/// X1 and X2 (about 40 km), then JB - B. Both ways leave each junction on the same side, so a
/// train coming back from X1 to A has to reverse there to go on to B.
pub(super) fn detour_fixture() -> (TrackWorld, [u32; 4]) {
    let mut w = world();
    let a = node(&mut w, 0.0, 0.0, 0);
    let ja = node(&mut w, 1000.0, 0.0, 0);
    let jb = node(&mut w, 11000.0, 0.0, 0);
    let b = node(&mut w, 12000.0, 0.0, 0);
    let x1 = node(&mut w, 4000.0, 15000.0, 0);
    let x2 = node(&mut w, 8000.0, 15000.0, 0);
    single(&mut w, a, ja, &[], 0).unwrap();
    edge(&mut w, ja, jb, &[], 0).unwrap();
    single(&mut w, jb, b, &[], 0).unwrap();
    edge(&mut w, ja, x1, &[(2500.0, 0.0), (2500.0, 15000.0)], 0).unwrap();
    edge(&mut w, x1, x2, &[], 0).unwrap();
    edge(&mut w, x2, jb, &[(9500.0, 15000.0), (9500.0, 0.0)], 0).unwrap();
    for n in [a, b, x1, x2] {
        station(&mut w, n, 200);
    }
    (w, [a, x1, x2, b])
}

/// Stops added one at a time with `insert_stop`, as the line tool's clicks add them.
fn click(a: &mut TrackApi, id: u32, order: &[u32]) {
    for &s in order {
        let stops: Vec<u32> = a.insert_stop(id, s).iter().map(|&x| x as u32).collect();
        assert_eq!(a.set_stops(id, &stops), 0, "{}", a.issues());
    }
}

/// T-1899: stops that all lie along one way through the track run straight along it, whatever
/// order they were clicked in, even where reversing at a stop would make a shorter route.
#[test]
fn stops_along_a_way_round_run_straight() {
    let orders: [[usize; 4]; 6] = [[0, 3, 1, 2], [0, 3, 2, 1], [3, 0, 1, 2], [1, 0, 3, 2], [0, 1, 3, 2], [2, 3, 0, 1]];
    for order in orders {
        let (w, s) = detour_fixture();
        let mut a = api();
        a.w = w;
        let id = a.new_line_id();
        assert_eq!(a.set_line_with_trains(id, &[], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
        click(&mut a, id, &order.map(|k| s[k]));
        let got = a.w.net.line_stops(id).to_vec();
        let mut back = got.clone();
        back.reverse();
        assert!(got == s || back == s, "clicked {order:?}: stops {got:?}, want {s:?} either way");
        assert!(a.line_reversals(id).is_empty() && a.line_end_turns(id).is_empty(), "clicked {order:?}");
    }
    // stops set in an order that goes back and forth come out straight too
    let (w, [sa, x1, x2, sb]) = detour_fixture();
    let mut a = api();
    a.w = w;
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &[sa, sb], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    assert_eq!(a.set_stops(id, &[x2, x1, sa, sb]), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_stops(id), &[sb, x2, x1, sa]);
    assert!(a.line_reversals(id).is_empty());
    assert_eq!(a.set_stops(id, &[x1, sa, sb]), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_stops(id), &[sb, x1, sa]);
}

/// No reversing limiter (capacity kind 9) on any of the line's nodes.
fn no_limiter(a: &TrackApi, l: u32) -> bool {
    let cap = &a.w.svc.cap;
    (0..cap.res.len()).all(|r| cap.wire_kind(r) != 9 || !cap.users_of(r).iter().any(|u| u.line == l))
}

/// T-1273: taking the loop's stops out of a balloon left [A, M, A], a "loop" that runs out to M and
/// back the same way, reversing partway at M with the limiter; M is the line's end, a terminus.
#[test]
fn a_loop_that_only_goes_out_and_back_ends_where_it_turns() {
    let (w, [a, m, _, k]) = long_balloon();
    let mut api = api();
    api.w = w;
    // the stops as given, which the game's own line setter would have straightened already
    let id = crate::track::tests::line(&mut api.w, &[a, m, k, m, a], [6.0, 4.0, 2.0]);
    assert_eq!(api.line_loop(id), 2, "a balloon");
    // the line panel's cross on K: M twice in a row counts once
    assert_eq!(api.set_stops(id, &[a, m, m, a]), 0, "{}", api.issues());
    assert_eq!(api.w.net.line_stops(id), &[a, m]);
    assert_eq!(api.line_loop(id), 0);
    assert!(api.line_reversals(id).is_empty());
    assert!(no_limiter(&api, id));
    // closing it again runs out to K and back, quicker than round the loop: K is the end
    assert_eq!(api.set_stops(id, &[a, m, k, m, a]), 0, "{}", api.issues());
    assert_eq!(api.w.net.line_stops(id), &[a, m, k]);
    assert!(api.line_reversals(id).is_empty());
    assert!(no_limiter(&api, id));
    // a balloon that goes round its loop stays one, and so does one through a single stop
    let (w, [a, m, _, k]) = crate::track::tests::balloon_fixture();
    api.w = w;
    let id = crate::track::tests::line(&mut api.w, &[a, m, k, m, a], [6.0, 4.0, 2.0]);
    assert_eq!(api.set_stops(id, &[a, m, m, a]), 0, "{}", api.issues());
    assert_eq!((api.w.net.line_stops(id), api.line_loop(id)), (&[a, m, a][..], 2));
    assert_eq!(api.set_stops(id, &[a, m, k, m, a]), 0, "{}", api.issues());
    assert_eq!((api.w.net.line_stops(id), api.line_loop(id)), (&[a, m, k, m, a][..], 2));
}

/// T-5661: an open simple line on double track with stub ends routes through `CycleInput::route` and stores its
/// closing return in `line_back`; undo restores the old line record.
#[test]
fn open_simple_add_stop_stores_cycle_return_and_undoes() {
    let mut s = crate::track::wasm::test_util::scenes::double_line();
    let id = s.a.new_line_id();
    assert_eq!(s.a.set_line_with_trains(id, &[s.west, s.mid], 6, 4, 2, 30.0, 180.0, 0, 0, "L2".into()), 0, "{}", s.a.issues());
    let before = s.a.w.net.line_data(id).unwrap();
    assert_eq!(s.a.add_stop(id, s.east), 0, "{}", s.a.issues());
    let back = s.a.w.net.line_back[id as usize].as_ref().expect("add_stop stores return");
    assert_eq!(s.a.w.net.cycle_gap(&[s.a.w.net.line_path(id), &back.path]), None);
    assert_eq!(back.path.len(), 6, "straight return west through Mid, not a detour");
    assert!(s.a.w.net.path_reversals(&back.path).is_empty());
    let ld = s.a.w.net.line_data(id).unwrap();
    let routed = crate::track::net::CycleInput::route(&s.a.w.net, id, &ld).expect("cycle route");
    assert_eq!(back.path, routed[1]);
    assert_eq!(s.a.undo(), 0);
    assert_eq!(s.a.w.net.line_data(id), Some(before));
}

/// T-5661: `CycleInput::apply_runs` stores `None` (not a Broken return) when run 1 does not join run 0.
#[test]
fn apply_runs_drops_non_joining_return() {
    let s = crate::track::wasm::test_util::scenes::double_line();
    let mut ld = s.a.w.net.line_data(s.line).unwrap();
    let p0 = ld.path.clone();
    // Run 1 = run 0's own path (eastbound again): does not close a cycle with run 0.
    assert!(s.a.w.net.cycle_gap(&[&p0, &p0]).is_some());
    let back = crate::track::net::CycleInput::apply_runs(&s.a.w.net, s.line, &mut ld, [p0.clone(), p0]);
    assert!(back.is_none());
}

/// T-5661: a platform click on a leg station of a simple open line still puts it in the run along its leg.
#[test]
fn platform_click_on_leg_station_of_simple_line_puts_it_in_its_leg_run() {
    use crate::track::wasm::test_util::{at_node, ends, free, node_near};
    let mut s = crate::track::wasm::test_util::scenes::double_line();
    let j0 = s.east_end;
    assert_eq!(s.a.add_route(&ends(free(5000.0, 0.0), free(6000.0, 0.0)), &[], 2, false), 0, "{}", s.a.issues());
    let j1 = node_near(&s.a, 5000.0, 0.0);
    for y in [40.0, -40.0] {
        assert_eq!(s.a.add_route(&ends(at_node(&s.a, j0), at_node(&s.a, j1)), &[4000.0, y, 0.0, 0.0], 1, false), 0, "{}", s.a.issues());
    }
    let legs: Vec<u32> = (0..s.a.w.net.edge_count() as u32)
        .filter(|&e| s.a.w.net.edge_ok(e) && s.a.w.net.edge_tracks[e as usize] == 1 && (s.a.w.net.edge_a[e as usize] == j0 || s.a.w.net.edge_b[e as usize] == j0))
        .collect();
    assert_eq!(legs.len(), 2);
    for (i, &e) in legs.iter().enumerate() {
        let east_is_1 = s.a.w.net.node_x[s.a.w.net.edge_a[e as usize] as usize] < s.a.w.net.node_x[s.a.w.net.edge_b[e as usize] as usize];
        let want_east = i == 0;
        let way = if east_is_1 == want_east { 1 } else { 2 };
        assert_eq!(s.a.set_edge_oneway(e, way), 0, "{}", s.a.issues());
    }
    let far_e = crate::track::wasm::test_util::scenes::piece_near(&s.a, 5500.0, 0.0);
    let (far_s, _) = s.a.w.net.project(far_e, 5500.0, 0.0);
    let (fx, fy, _) = crate::track::geom::pos_at(s.a.w.net.edge_pieces(far_e), far_s);
    assert_eq!(s.a.add_station(2, far_e, fx, fy, 120, "Far".into()), 0, "{}", s.a.issues());
    let far = node_near(&s.a, fx, fy);
    let west_leg = legs[1];
    let (ls, _) = s.a.w.net.project(west_leg, 4000.0, 0.0);
    let (lx, ly, _) = crate::track::geom::pos_at(s.a.w.net.edge_pieces(west_leg), ls);
    assert_eq!(s.a.add_station(2, west_leg, lx, ly, 120, "Leg".into()), 0, "{}", s.a.issues());
    let leg_st = node_near(&s.a, lx, ly);
    let id = s.a.new_line_id();
    assert_eq!(s.a.set_line_with_trains(id, &[s.west, far], 6, 4, 2, 30.0, 180.0, 0, 0, "LegL".into()), 0, "{}", s.a.issues());
    assert_eq!(s.a.platform_stop(id, leg_st, 2, 255), 0, "{}", s.a.issues());
    let runs = s.a.w.net.line_runs(id);
    assert!(!runs[0].iter().any(|x| x.node == leg_st), "leg station must not be in eastbound run 0: {runs:?}");
    assert!(runs[1].iter().any(|x| x.node == leg_st), "leg station must be in westbound run 1: {runs:?}");
    let back = s.a.w.net.line_back[id as usize].as_ref().expect("stored return");
    assert_eq!(s.a.w.net.cycle_gap(&[s.a.w.net.line_path(id), &back.path]), None);
}

/// T-5545: an open line's end is one stop: removing the far end leaves the new end's two run records equal with no I2
/// break, and clicking an unreachable opposite platform at that end refuses rather than snapping back or splitting it
/// (reachable turnback clicks are covered by `t5199_explicit_platform_pick_never_overrides_terminus_or_other_picks`).
#[test]
fn t5545_open_line_end_is_one_stop_on_removal_and_click() {
    let mut s = crate::track::wasm::test_util::scenes::double_line();
    s.a.set_auto_crossovers(true);
    let l = s.line;
    assert_eq!(s.a.set_line_exact(l, true), 0, "{}", s.a.issues());
    let before = s.a.w.net.line_runs(l).clone();
    assert_ne!(before[0][1].side, before[1][1].side, "premise: Mid's two run records start on different sides: {before:?}");
    assert_eq!(s.a.remove_exact_stop(l, 0, 2), 0, "{}", s.a.issues());
    let runs = s.a.w.net.line_runs(l).clone();
    assert_eq!(runs[1][0], *runs[0].last().unwrap(), "promoted end's two copies agree: {runs:?}");
    assert_eq!(runs[1][0].node, s.mid);
    assert_eq!(s.a.check_invariants_lines(&[l]), "", "no I2 break after removal");

    let opp = 1 - runs[1][0].side;
    let place = s.a.w.net.side_places(s.mid, opp)[0];
    assert_ne!(s.a.platform_stop(l, s.mid, opp as u32, place as u32), 0, "unreachable opposite platform refuses");
    let after = s.a.w.net.line_runs(l).clone();
    assert_eq!(after[1][0], *after[0].last().unwrap(), "refusal keeps the end's two copies equal: {after:?}");
    assert_eq!(s.a.check_invariants_lines(&[l]), "", "no I2 break after refused click");
}
