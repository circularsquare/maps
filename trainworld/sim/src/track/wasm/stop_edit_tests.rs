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

#[test]
fn t6342_near_miss_retries_unbounded() {
    use crate::track::net::CycleInput;
    use crate::track::scans::{take, Scan};

    let (w, [s0, _, t, ..]) = y_fixture();
    let mut a = api();
    a.w = w;
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &[s0, t], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0);
    let net = &a.w.net;
    let d = net.line_data(id).unwrap();
    let inp = CycleInput::of(net, id, &d, true).unwrap();
    let full = net.route_cycle(&inp.runs()).unwrap();
    // Put the complete route one second beyond the ordinary cutoff.
    let limit = full.cost_s - inp.slot_bound(0.0) - 1.0;
    take();
    let (runs, cut) = CycleInput::route_under(net, id, &d, limit);
    assert_eq!(take()[Scan::RouteCycle as usize], 2);
    assert!(!cut);
    assert_eq!(runs, Some(full.runs));
}

fn y_line() -> (TrackApi, u32, [u32; 8]) {
    let (w, nodes @ [s0, _, t, _, _, b1, b2, b3]) = y_fixture();
    let mut a = api();
    a.w = w;
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &[s0, t], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0);
    for s in [b3, b1, b2] {
        assert_eq!(a.toggle_stop(id, s), 0, "{}", a.issues());
    }
    (a, id, nodes)
}

#[test]
fn t6345_click_reuses_hover_pick() {
    use crate::track::net::{with_bound, Bound};
    use crate::track::scans::{take, Scan};

    with_bound(Bound::On, || {
        let (mut a, id, [_, s1, _, _, m, ..]) = y_line();
        a.auto_turnbacks = false;
        let click = |a: &mut TrackApi| {
            take();
            assert_eq!(a.toggle_stop(id, s1), 0, "{}", a.issues());
            let result = (take()[Scan::RouteCycle as usize], a.w.net.line_runs(id).clone());
            assert_eq!(a.undo(), 0);
            result
        };
        a.click_path(id, s1);
        let (warm, runs) = click(&mut a);
        let cold = click(&mut a);
        assert!(warm < cold.0);
        assert_eq!(runs, cold.1);

        a.click_path(id, s1);
        assert_eq!(a.set_line_look(id, "Other".into(), 1), 0);
        assert_eq!(a.undo(), 0);
        assert_eq!(click(&mut a), cold);

        a.click_path(id, m);
        assert_eq!(click(&mut a), cold);

        a.click_path(id, s1);
        a.set_auto_crossovers(false);
        let flipped = click(&mut a);
        assert!(flipped.0 > warm);
        assert_eq!(flipped, click(&mut a));
    });
}

#[test]
fn t6342_bounded_pick_matches() {
    use crate::track::net::{with_bound, Bound};
    use crate::track::wasm::platforms::{beats_choice, take_slot_cuts};

    let click = |mode| with_bound(mode, || {
        let (mut a, id, [s0, s1, t, _, _, b1, b2, b3]) = y_line();
        let before = a.w.net.line_data(id).unwrap();
        take_slot_cuts();
        assert_eq!(a.toggle_stop(id, s1), 0, "{}", a.issues());
        assert_eq!(take_slot_cuts() > 0, mode == Bound::On, "only the bounded click prunes slots");
        let net = &a.w.net;
        assert_eq!(net.line_stops(id), &[s0, s1, t, b1, b2, b3]);
        let near = net.line_data(id).unwrap();
        let mut far = near.runs.clone();
        far[0].swap(1, 3);
        // Equal proposal prices have no routed spread. The farther, earlier slot was tried last.
        assert!(beats_choice(net, id, &before, (3, 100.0, &near.runs, None), &mut None, (1, 100.0, &far, None)));
        assert!(beats_choice(net, id, &before, (3, 100.0, &near.runs, Some(&near)), &mut None, (1, 100.0, &near.runs, Some(&near))));
        near.runs
    });
    assert_eq!(click(Bound::On), click(Bound::Off));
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
        assert_eq!(a.add_stop(id, s), 0, "{}", a.issues());
    }
    assert_eq!(a.w.net.line_stops(id), &[s0, s1, t, b1, b2, b3]);
    assert_eq!(path_stations(&a, id), (vec![s0, s1, t, b1, b2, b3], vec![]));
    // a copy with M (on the other arm) at one end and the trunk's end taken off, then the trunk
    // stops added back from the branch point outwards
    let copy = a.new_line_id();
    assert_eq!(a.copy_line(id, copy, "L copy".into()), 0, "{}", a.issues());
    assert_eq!(a.set_stops(copy, &[m, t, b1, b2, b3]), 0, "{}", a.issues());
    for s in [s1, s0] {
        assert_eq!(a.add_stop(copy, s), 0, "{}", a.issues());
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

/// T-5684: stop edits on the detour keep the order given; Sort stops never makes the round trip slower.
#[test]
fn t5684_detour_keeps_order_and_sort_straightens() {
    let orders: [[usize; 4]; 6] = [[0, 3, 1, 2], [0, 3, 2, 1], [3, 0, 1, 2], [1, 0, 3, 2], [0, 1, 3, 2], [2, 3, 0, 1]];
    for order in orders {
        let (w, s) = detour_fixture();
        let mut a = api();
        a.w = w;
        let id = a.new_line_id();
        assert_eq!(a.set_line_with_trains(id, &[], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
        for &k in &order {
            let st = s[k];
            let prev = a.w.net.line_stops(id).to_vec();
            assert_eq!(a.add_stop(id, st), 0, "clicked {order:?}, add {st}: {}", a.issues());
            let got = a.w.net.line_stops(id).to_vec();
            assert!(got.contains(&st), "clicked {order:?}: {st} added, got {got:?}");
            let kept: Vec<u32> = got.iter().copied().filter(|&x| x != st).collect();
            assert_eq!(kept, prev, "clicked {order:?}: existing stops kept relative order");
        }
        assert!(!a.w.net.line_broken[id as usize], "clicked {order:?}: line runs");
    }
    let (w, [sa, x1, x2, sb]) = detour_fixture();
    let mut a = api();
    a.w = w;
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &[sa, sb], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    assert_eq!(a.set_stops(id, &[x2, x1, sa, sb]), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_stops(id), &[x2, x1, sa, sb]);
    assert!(!a.line_reversals(id).is_empty(), "trains reverse partway");
    let before_cost = super::route_search::line_cycle_cost(&a.w.net, id, &a.w.net.line_data(id).unwrap()).unwrap();
    assert_eq!(a.sort_stops(id), 0, "{}", a.issues());
    let after_cost = super::route_search::line_cycle_cost(&a.w.net, id, &a.w.net.line_data(id).unwrap()).unwrap();
    assert!(after_cost <= before_cost + 0.001, "sort never makes a line slower ({after_cost} vs {before_cost})");
    assert_eq!(a.set_stops(id, &[x1, sa, sb]), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_stops(id), &[x1, sa, sb]);
}

/// T-5686: Sort stops picks the order with the quickest round trip (within 0.001 s) and leaves an already-optimal order alone.
#[test]
fn t5686_sort_stops_picks_quickest_round_trip() {
    let cost_of = |order: &[u32]| {
        let (w, [sa, _, _, sb]) = detour_fixture();
        let mut a = api();
        a.w = w;
        let id = a.new_line_id();
        assert_eq!(a.set_line_with_trains(id, &[sa, sb], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
        assert_eq!(a.order_stops(id, order), 0, "{}", a.issues());
        let d = a.w.net.line_data(id).unwrap();
        super::route_search::line_cycle_cost(&a.w.net, id, &d).unwrap()
    };
    let (w, [sa, x1, x2, sb]) = detour_fixture();
    let straight = [sa, x1, x2, sb];
    let reversed = [x2, x1, sa, sb];
    let c_straight = cost_of(&straight);
    let c_reversed = cost_of(&reversed);
    assert!((c_straight - c_reversed).abs() > 0.001, "fixture premise: costs differ ({c_straight:.3} vs {c_reversed:.3})");
    let (dearer, cheaper_cost) = if c_straight > c_reversed { (straight, c_reversed) } else { (reversed, c_straight) };

    let mut a = api();
    a.w = w;
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &[sa, sb], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    assert_eq!(a.order_stops(id, &dearer), 0, "{}", a.issues());
    assert_eq!(a.sort_stops(id), 0, "{}", a.issues());
    let sorted_cost = super::route_search::line_cycle_cost(&a.w.net, id, &a.w.net.line_data(id).unwrap()).unwrap();
    assert!(sorted_cost <= cheaper_cost + 0.001, "sorted {sorted_cost:.3} s > cheaper {cheaper_cost:.3} s");
    let stops_after_first = a.w.net.line_stops(id).to_vec();
    assert_ne!(stops_after_first.as_slice(), &dearer, "first sort changed the dearer order");
    assert_eq!(a.sort_stops(id), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_stops(id), stops_after_first.as_slice(), "second sort leaves stops unchanged");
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
    // the stops as given
    let id = crate::track::tests::line(&mut api.w, &[a, m, k, m, a], [6.0, 4.0, 2.0]);
    assert_eq!(api.line_loop(id), 2, "a balloon");
    // the line panel's cross on K: M twice in a row counts once
    assert_eq!(api.set_stops(id, &[a, m, m, a]), 0, "{}", api.issues());
    assert_eq!(api.w.net.line_stops(id), &[a, m]);
    assert_eq!(api.line_loop(id), 0);
    assert!(api.line_reversals(id).is_empty());
    assert!(no_limiter(&api, id));
    // re-adding K runs out to K and back, quicker than round the loop: K is the end
    assert_eq!(api.add_stop(id, k), 0, "{}", api.issues());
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
    assert!(runs[1][0].same_plat(runs[0].last().unwrap()) && !runs[1][0].is_pinned() && runs[0].last().unwrap().is_pinned(), "promoted end's two copies agree (pin on arriving): {runs:?}");
    assert_eq!(runs[1][0].node, s.mid);
    assert_eq!(s.a.check_invariants_lines(&[l]), "", "no I2 break after removal");

    let opp = 1 - runs[1][0].side;
    let place = s.a.w.net.side_places(s.mid, opp)[0];
    assert_ne!(s.a.platform_stop(l, s.mid, opp as u32, place as u32), 0, "unreachable opposite platform refuses");
    let after = s.a.w.net.line_runs(l).clone();
    assert!(after[1][0].same_plat(after[0].last().unwrap()) && !after[1][0].is_pinned() && after[0].last().unwrap().is_pinned(), "refusal keeps the end's two copies aligned (pin on arriving): {after:?}");
    assert_eq!(s.a.check_invariants_lines(&[l]), "", "no I2 break after refused click");
}

/// T-5685 / T-5875 (R36): `click_path` is a dry run of `toggle_stop`, so its edges and tier agree with the real click
/// across simple and exact lines, detours, teardrops, passed stations (`four_track`), balloon stem growth,
/// extending an exact line past a shared end (`single_loop`), and stand-in swap, pick and out (`stand_in_tests`).
#[test]
fn t5685_click_path_is_the_commit() {
    let committed_edges = |a: &TrackApi, id: u32, live_before: &std::collections::BTreeSet<u32>| -> Vec<f64> {
        let net = &a.w.net;
        let back = if net.line_runs_once(id) {
            &[][..]
        } else {
            net.line_back[id as usize].as_ref().map_or(&[][..], |b| b.path.as_slice())
        };
        crate::track::net::app_path(net.line_path(id))
            .into_iter()
            .chain(crate::track::net::app_path(back))
            .map(|p| p >> 1)
            .filter(|e| live_before.contains(e))
            .map(|e| e as f64)
            .collect()
    };
    let check_click = |a: &mut TrackApi, id: u32, s: u32, tag: &str| -> bool {
        let hover = a.click_path(id, s);
        let live_before: std::collections::BTreeSet<u32> = (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e)).collect();
        let code = a.toggle_stop(id, s);
        let hover_edges = if hover.len() > 2 { &hover[2..] } else { &[] };
        if hover_edges.is_empty() {
            assert!(
                code != 0 || a.crossover_offer.is_some() || a.w.net.line_path(id).is_empty(),
                "{tag}: empty hover edges must refuse, offer crossovers, or leave no path"
            );
            false
        } else {
            assert_eq!(code, 0, "{tag}: {}", a.issues());
            assert_eq!(committed_edges(a, id, &live_before), hover_edges, "{tag}: hover path matches committed path");
            true
        }
    };

    // 1. y_fixture (simple and exact)
    {
        let (w, [s0, s1, t, _, _, b1, b2, b3]) = y_fixture();
        let mut a = api();
        a.w = w;
        let id = a.new_line_id();
        assert_eq!(a.set_line_with_trains(id, &[s0, t], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
        for s in [b3, b1, b2, s1] {
            check_click(&mut a, id, s, &format!("y_fixture simple s={s}"));
        }
        assert_eq!(a.w.net.line_stops(id), &[s0, s1, t, b1, b2, b3]);
    }
    {
        let (w, [s0, s1, t, _, _, b1, b2, b3]) = y_fixture();
        let mut a = api();
        a.w = w;
        let id = a.new_line_id();
        assert_eq!(a.set_line_with_trains(id, &[s0, t], 6, 4, 2, 30.0, 180.0, 0, 0, "LE".into()), 0, "{}", a.issues());
        assert_eq!(a.set_line_exact(id, true), 0, "{}", a.issues());
        let t_r0_before = *a.w.net.line_runs(id)[0].last().unwrap();
        assert!(t_r0_before.is_pinned());
        for s in [b3, b1, b2, s1] {
            check_click(&mut a, id, s, &format!("y_fixture exact s={s}"));
        }
        assert_eq!(a.w.net.line_stops(id), &[s0, s1, t, b1, b2, b3]);
        let runs = a.w.net.line_runs(id);
        let t_r0_after = runs[0].iter().find(|s| s.node == t).expect("t in run 0");
        assert_eq!(t_r0_after.side, t_r0_before.side, "run 0's t keeps its pinned side");
        assert!(t_r0_after.is_pinned(), "run 0's t stays pinned");
        assert!(runs[1].iter().any(|s| s.node == t), "t is in run 1");
        assert!(a.line_reversals(id).is_empty(), "no reversals");
    }

    // 2. detour_fixture
    {
        let (w, [sa, x1, x2, sb]) = detour_fixture();
        let mut a = api();
        a.w = w;
        let id = a.new_line_id();
        assert_eq!(a.set_line_with_trains(id, &[sa, sb], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
        for s in [x1, x2] {
            assert!(check_click(&mut a, id, s, &format!("detour s={s}")), "detour s={s}: non-empty hover");
        }
        let stops = a.w.net.line_stops(id);
        assert_eq!(stops, &[x2, x1, sa, sb], "detour clicks take the quicker route reversing at A: {stops:?}");
        let rev_stops: Vec<u32> = a.line_reversals(id).into_iter().map(|i| a.w.svc.lines[id as usize].stops[i as usize]).collect();
        assert_eq!(rev_stops, vec![sa], "partway reversal is at A");
    }

    // 3. turn_tests::teardrop
    {
        let (mut s, b) = super::turn_tests::teardrop();
        let id = s.a.new_line_id();
        assert_eq!(s.a.set_line_with_trains(id, &[s.first, s.mid], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", s.a.issues());
        assert!(check_click(&mut s.a, id, b, "teardrop B"), "teardrop B: non-empty hover");
        assert!(s.a.w.net.line_stops(id).contains(&b), "teardrop stops include B");
    }

    // 4. tests::scenes::four_track (Express clicking B)
    {
        let mut ft = crate::track::wasm::test_util::scenes::four_track();
        check_click(&mut ft.a, ft.express, ft.st_b, "four_track Express B");
        assert_eq!(ft.a.w.net.line_stops(ft.express), &[ft.st_a, ft.st_b, ft.st_c]);
    }

    // 5. Balloon stem-growth click (settle_edit during pricing matches commit)
    {
        let (w, [a_st, m, _, k]) = crate::track::tests::balloon_fixture();
        let mut a = api();
        a.w = w;
        let id = crate::track::tests::line(&mut a.w, &[m, k, m], [6.0, 4.0, 2.0]);
        assert_eq!(a.line_loop(id), 2, "premise: balloon");
        assert!(check_click(&mut a, id, a_st, "balloon stem growth A"), "balloon stem growth A: non-empty hover");
        assert_eq!(a.w.net.line_stops(id), &[a_st, m, k, m, a_st]);
        assert_eq!(a.w.net.line_loop(id), crate::track::net::LoopKind::Balloon, "still a balloon after stem growth");
    }

    // 6. single_loop: extend past East (one-platform single-track end), set exact, click new station (E21)
    {
        use crate::track::wasm::test_util::{at_node, ends, free, node_near, scenes};
        let mut sl = scenes::single_loop();
        let end_node = node_near(&sl.a, 6000.0, 0.0);
        assert_eq!(sl.a.add_route(&ends(at_node(&sl.a, end_node), free(8000.0, 0.0)), &[], 1, false), 0, "{}", sl.a.issues());
        let piece = scenes::piece_near(&sl.a, 7700.0, 0.0);
        assert_eq!(
            sl.a.add_station_as(3, piece, 7700.0, 0.0, crate::track::params::PLATFORM_MIN, "Far".into(), scenes::TEMPLATE_SINGLE, 0, 7700.0, -10.0),
            0,
            "{}",
            sl.a.issues()
        );
        let far = scenes::station_named(&sl.a, "Far");
        assert_eq!(sl.a.construct_all(), 0, "{}", sl.a.issues());
        assert_eq!(sl.a.set_line_exact(sl.line, true), 0, "{}", sl.a.issues());
        let east_r0_before = *sl.a.w.net.line_runs(sl.line)[0].last().unwrap();
        assert!(east_r0_before.is_pinned());
        assert!(check_click(&mut sl.a, sl.line, far, "single_loop exact Far"), "single_loop exact Far: non-empty hover");
        assert_eq!(sl.a.w.net.line_stops(sl.line), &[sl.west, sl.loop_station, sl.east, far], "Far committed as new end");
        let runs = sl.a.w.net.line_runs(sl.line);
        let east_r0_after = runs[0].iter().find(|s| s.node == sl.east).expect("East in run 0");
        assert_eq!(east_r0_after.side, east_r0_before.side, "East keeps its pinned side in run 0");
        assert!(east_r0_after.is_pinned(), "East stays pinned in run 0");
        assert!(runs[1].iter().any(|s| s.node == sl.east), "East is in run 1");
    }

    // 7. stand-in swap, pick and out
    {
        use super::stand_in_tests::{line, quad, rig};
        // Out (via rig)
        let (mut a, _, east, west, term) = rig();
        let l = line(&mut a, &[term[0], west, term[1]]);
        assert_eq!(a.click_path(l, east)[0], -1.0, "stand-in Out keeps bulk tier");
        assert!(check_click(&mut a, l, east, "stand-in Out"), "stand-in Out: non-empty hover");
        assert_eq!(a.w.net.line_stops(l), &[term[0], term[1]]);

        // Pick, then Out, and Swap (via quad + 3-track Span3)
        let (mut a, pieces, term, k) = quad();
        for t in term {
            assert_eq!(a.add_station(1, t, 0.0, 0.0, 200, format!("T{t}")), 0, "{}", a.issues());
        }
        assert_eq!(a.add_station_as(3, pieces[0], 2000.0, 0.0, 200, "Span3".into(), super::draw::TEMPLATE_SIDE, 3, 2000.0, 2.0 * k), 0, "{}", a.issues());
        let (mut both, mut east_only) = (0, 0);
        for m in 0..a.w.net.node_count() as u32 {
            if a.w.net.anchor_of(m).is_some() && a.w.net.station_name(m) == "Span3" {
                if a.w.net.anchor_of(m).unwrap().0 == pieces[0] { both = m } else { east_only = m }
            }
        }
        // Pick then Out (westbound line)
        let lp = line(&mut a, &[term[1], both, term[0]]);
        assert_eq!(a.click_path(lp, east_only)[0], -1.0, "stand-in Pick keeps bulk tier");
        assert!(check_click(&mut a, lp, east_only, "stand-in Pick"), "stand-in Pick: non-empty hover");
        assert_eq!(a.click_path(lp, east_only)[0], -1.0, "stand-in Out after Pick keeps bulk tier");
        assert!(check_click(&mut a, lp, east_only, "stand-in Out after Pick"), "stand-in Out after Pick: non-empty hover");
        // Swap (eastbound line)
        let ls = line(&mut a, &[term[0], both, term[1]]);
        assert_eq!(a.click_path(ls, east_only)[0], 2.0, "stand-in Swap gives reroute tier");
        assert!(check_click(&mut a, ls, east_only, "stand-in Swap"), "stand-in Swap: non-empty hover");
        assert_eq!(a.w.net.line_stops(ls), &[term[0], east_only, term[1]]);
    }
}

/// T-5970 (T-5498 P5, L2 of notes/T-5685-plan.md): clicking a branch station off the stem of a turned exact line
/// places it on the way-out leg rather than the way-back leg.
#[test]
fn t5970_branch_stop_on_turned_exact_line_lands_on_way_out() {
    use crate::track::wasm::test_util::{ends, free, scenes};
    let (mut s, b) = super::turn_tests::teardrop();
    s.a.set_auto_crossovers(true);
    let stem = scenes::piece_near(&s.a, 1100.0, 0.0);
    assert_eq!(s.a.add_route(&ends([2.0, stem as f64, 1100.0, 0.0, 0.0], free(1700.0, 1800.0)), &[], 2, false), 0, "{}", s.a.issues());
    let branch_piece = scenes::piece_near(&s.a, 1450.0, 1050.0);
    assert_eq!(
        s.a.add_station_as(3, branch_piece, 1450.0, 1050.0, 120, "Branch".into(), scenes::TEMPLATE_SIDE, 2, 1450.0, 1050.0),
        0,
        "{}",
        s.a.issues()
    );
    let branch = scenes::station_named(&s.a, "Branch");
    // A branch line builds the turnback crossover at Branch (as `scenes::y_junction` does) so both stem legs route on existing track.
    let bl = s.a.new_line_id();
    assert_eq!(s.a.set_line_with_trains(bl, &[s.first, branch], 6, 4, 2, 30.0, 180.0, 0, 0, "B".into()), 0, "{}", s.a.issues());
    assert_eq!(s.a.construct_all(), 0, "{}", s.a.issues());

    let id = s.a.new_line_id();
    assert_eq!(s.a.set_line_with_trains(id, &[s.first, b, s.mid, s.k], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", s.a.issues());
    if s.a.blueprint_cost() > 0.0 {
        assert_eq!(s.a.construct_all(), 0, "{}", s.a.issues());
    }
    assert_eq!(s.a.turn_end(id, s.mid), 0, "{}", s.a.issues());
    assert_eq!(s.a.w.net.line_stops(id), &[s.first, b, s.mid, s.k, s.mid, b, s.first]);
    assert_eq!(s.a.set_line_exact(id, true), 0, "{}", s.a.issues());

    let hover = s.a.click_path(id, branch);
    assert!(hover.len() > 2, "hover draws the dry-run path for Branch");
    let edges_before = s.a.w.net.edge_count();
    assert_eq!(s.a.add_stop(id, branch), 0, "{}", s.a.issues());
    assert_eq!(
        s.a.w.net.line_stops(id),
        &[s.first, branch, b, s.mid, s.k, s.mid, b, s.first],
        "branch stop lands on the way-out leg of the turned exact line"
    );
    let runs = s.a.w.net.line_runs(id);
    assert_eq!(runs[0].get(1).map(|rs| rs.node), Some(branch), "Branch sits in run 0's way-out half");
    assert!(runs[1].is_empty(), "turned balloon keeps run 1 empty");
    assert_eq!(s.a.w.net.edge_count(), edges_before, "click routes on existing track without laying new edges");
    let committed: Vec<f64> = crate::track::net::app_path(s.a.w.net.line_path(id))
        .into_iter()
        .map(|p| (p >> 1) as f64)
        .collect();
    assert_eq!(&hover[2..], committed.as_slice(), "hover path matches committed path");
}

/// E23 (T-5970): on an exact line, `add_exact_stop_after` inserts the picked station right after the requested row
/// even when another slot produces a strictly cheaper cycle.
#[test]
fn t5970_add_exact_stop_after_beats_cheaper_slot() {
    use crate::track::wasm::test_util::{ends, free, scenes};
    let (mut s, b) = super::turn_tests::teardrop();
    s.a.set_auto_crossovers(true);
    let stem = scenes::piece_near(&s.a, 1100.0, 0.0);
    assert_eq!(s.a.add_route(&ends([2.0, stem as f64, 1100.0, 0.0, 0.0], free(1700.0, 1800.0)), &[], 2, false), 0, "{}", s.a.issues());
    let branch_piece = scenes::piece_near(&s.a, 1450.0, 1050.0);
    assert_eq!(
        s.a.add_station_as(3, branch_piece, 1450.0, 1050.0, 120, "Branch".into(), scenes::TEMPLATE_SIDE, 2, 1450.0, 1050.0),
        0,
        "{}",
        s.a.issues()
    );
    let branch = scenes::station_named(&s.a, "Branch");
    let bl = s.a.new_line_id();
    assert_eq!(s.a.set_line_with_trains(bl, &[s.first, branch], 6, 4, 2, 30.0, 180.0, 0, 0, "B".into()), 0, "{}", s.a.issues());
    assert_eq!(s.a.construct_all(), 0, "{}", s.a.issues());

    let id = s.a.new_line_id();
    assert_eq!(s.a.set_line_with_trains(id, &[s.first, b, s.mid, s.k], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", s.a.issues());
    if s.a.blueprint_cost() > 0.0 {
        assert_eq!(s.a.construct_all(), 0, "{}", s.a.issues());
    }
    assert_eq!(s.a.turn_end(id, s.mid), 0, "{}", s.a.issues());
    assert_eq!(s.a.set_line_exact(id, true), 0, "{}", s.a.issues());

    // Measure the cheapest cycle via plain click (Branch between First and B).
    assert_eq!(s.a.add_stop(id, branch), 0, "{}", s.a.issues());
    assert_eq!(s.a.w.net.line_stops(id), &[s.first, branch, b, s.mid, s.k, s.mid, b, s.first]);
    let cheap_s = super::route_search::line_cycle_cost(&s.a.w.net, id, &s.a.w.net.line_data(id).unwrap()).unwrap();
    assert_eq!(s.a.undo(), 0, "{}", s.a.issues());

    // Add Branch after B (row 1): strictly more expensive (backtracks past the junction), yet obeyed (E23).
    assert_eq!(s.a.add_exact_stop_after(id, 0, 1, branch, 2, 255), 0, "{}", s.a.issues());
    assert_eq!(
        s.a.w.net.line_stops(id),
        &[s.first, b, branch, s.mid, s.k, s.mid, b, s.first],
        "add_exact_stop_after puts Branch right after B even though after First is cheaper"
    );
    let after_s = super::route_search::line_cycle_cost(&s.a.w.net, id, &s.a.w.net.line_data(id).unwrap()).unwrap();
    assert!(after_s > cheap_s + 1.0, "expected strictly costlier cycle ({after_s}s vs {cheap_s}s)");
}

/// T-5684 (R47): a stop edit keeps the order it is given; only Sort stops reorders the line's stops.
#[test]
fn t5684_stop_edits_keep_the_order_given() {
    use crate::track::wasm::test_util::scenes;
    let mut s = scenes::straight(2, 4000.0, &[(500.0, "A"), (1500.0, "B"), (2500.0, "C"), (3500.0, "D")]);
    let [a, b, c, d]: [u32; 4] = s.stations.try_into().unwrap();
    let l = s.a.new_line_id();
    assert_eq!(s.a.set_line_with_trains(l, &[a, d], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", s.a.issues());
    if s.a.blueprint_cost() > 0.0 {
        assert_eq!(s.a.construct_all(), 0, "{}", s.a.issues());
    }
    assert_eq!(s.a.set_stops(l, &[b, a, c, d]), 0, "{}", s.a.issues());
    assert_eq!(s.a.w.net.line_stops(l), &[b, a, c, d]);
    assert_eq!(s.a.line_reversals(l), [1.0], "trains reverse at A");

    assert_eq!(s.a.take_stop(l, c), 0, "{}", s.a.issues());
    assert_eq!(s.a.w.net.line_stops(l), &[b, a, d]);

    assert_eq!(s.a.add_stop(l, c), 0, "{}", s.a.issues());
    let without_c: Vec<u32> = s.a.w.net.line_stops(l).iter().copied().filter(|&x| x != c).collect();
    assert_eq!(without_c, [b, a, d], "existing stops keep their order when C is added");

    assert_eq!(s.a.sort_stops(l), 0, "{}", s.a.issues());
    let sorted = s.a.w.net.line_stops(l).to_vec();
    assert!(sorted == [a, b, c, d] || sorted == [d, c, b, a], "sorted {sorted:?}");
    assert!(s.a.line_reversals(l).is_empty());
}

fn t5916_one_way_double_line() -> (crate::track::wasm::test_util::scenes::Straight, u32, [u32; 4]) {
    use crate::track::compile::{WAY_AB, WAY_BA};
    use crate::track::wasm::test_util::scenes;
    let mut s = scenes::straight(2, 4000.0, &[(500.0, "A"), (1500.0, "B"), (2500.0, "C"), (3500.0, "D")]);
    let [a, b, c, d]: [u32; 4] = s.stations.clone().try_into().unwrap();
    let e = scenes::piece_near(&s.a, 2000.0, 0.0);
    assert_eq!(s.a.set_tracks_way(&[e, e], &[0, 1], &[WAY_AB, WAY_BA]), 0, "{}", s.a.issues());
    s.a.set_auto_crossovers(true);
    let l = s.a.new_line_id();
    assert_eq!(s.a.set_line_with_trains(l, &[a, b, c, d], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", s.a.issues());
    // Premise: runs A-B-C close no cycle on existing track before C gets its own turnback.
    let mut cand = s.a.w.net.line_data(l).unwrap();
    cand.runs = super::lines::removal_runs(&s.a.w.net, l, &cand, |rs| rs.node != d && rs.serves != d);
    assert!(
        crate::track::net::CycleInput::route(&s.a.w.net, l, &cand).is_none(),
        "premise: A-B-C must close no cycle on existing track"
    );
    (s, l, [a, b, c, d])
}

/// T-5916: removing an end stop when the shortened runs close no cycle on existing track lays C's turnback before
/// routing, leaving the line running.
#[test]
fn t5916_end_stop_removed_keeps_running() {
    let (mut s, l, [a, b, c, d]) = t5916_one_way_double_line();
    assert_eq!(s.a.take_stop(l, d), 0, "{}", s.a.issues());
    assert_eq!(s.a.w.net.line_stops(l), &[a, b, c]);
    assert!(s.a.w.net.check_line(l).is_ok(), "{:?}", s.a.w.net.check_line(l));
    let need = s.a.line_turns(l).into_iter().find(|n| n.station == c).expect("C is now a terminus");
    assert!(s.a.throat_crossover(&need, None).is_some(), "a turnback now serves C");
}

/// T-5916: when a removed end leaves a Terminal station as the new end of an unrouted line, `lay_line` lays both
/// arrival-side scissors legs after routing the cycle.
#[test]
fn t5916_terminal_end_gets_scissors_after_routing() {
    let (mut s, l, [a, b, c, d]) = t5916_one_way_double_line();
    assert_eq!(s.a.set_station_upgrade(&[c], crate::track::upgrades::TERMINAL, true), 0, "{}", s.a.issues());
    assert_eq!(s.a.take_stop(l, d), 0, "{}", s.a.issues());
    assert_eq!(s.a.w.net.line_stops(l), &[a, b, c]);
    assert!(s.a.w.net.check_line(l).is_ok(), "{:?}", s.a.w.net.check_line(l));
    let need = s.a.line_turns(l).into_iter().find(|n| n.station == c).expect("C is now a Terminal terminus");
    assert!(s.a.throat_crossover(&need, Some(false)).is_some(), "trailing scissors leg at C");
    assert!(s.a.throat_crossover(&need, Some(true)).is_some(), "facing scissors leg at C");
}

/// T-5916 (R35): with automatic crossovers off, removing an end stop when the shortened runs close no cycle commits
/// the line not running with no path stored.
#[test]
fn t5916_end_stop_removed_auto_off_commits_unrouted() {
    let (mut s, l, [a, b, c, d]) = t5916_one_way_double_line();
    s.a.set_auto_crossovers(false);
    s.a.auto_turnbacks = false;
    assert_eq!(s.a.take_stop(l, d), 0, "{}", s.a.issues());
    assert_eq!(s.a.w.net.line_stops(l), &[a, b, c]);
    assert!(s.a.w.net.line_path(l).is_empty(), "no path stored when removal cannot close a cycle");
    assert!(s.a.w.net.line_back[l as usize].is_none());
}

/// T-6094 (R35): removing a stop or ending a line at a stop drops those stations from both runs, on simple and exact lines.
#[test]
fn t6094_removing_a_stop_takes_it_out_of_both_runs() {
    use crate::track::runs;
    use crate::track::wasm::test_util::scenes;
    for exact in [false, true] {
        let mut s = scenes::straight(2, 4000.0, &[(500.0, "A"), (1500.0, "B"), (2500.0, "C"), (3500.0, "D")]);
        let [a, b, c, d]: [u32; 4] = s.stations.try_into().unwrap();
        let l = s.a.new_line_id();
        assert_eq!(s.a.set_line_with_trains(l, &[a, b, c, d], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", s.a.issues());
        if s.a.blueprint_cost() > 0.0 {
            assert_eq!(s.a.construct_all(), 0, "{}", s.a.issues());
        }
        if exact {
            assert_eq!(s.a.set_line_exact(l, true), 0, "{}", s.a.issues());
        }

        let b_idx = s.a.w.net.line_stops(l).iter().position(|&x| x == b).unwrap() as u32;
        assert_eq!(s.a.drop_stop(l, b_idx), 0, "exact={exact}: {}", s.a.issues());
        let r = s.a.w.net.line_runs(l);
        assert!(!runs::stops_at(r, b), "exact={exact}: B must be in neither run");
        for st in [a, c, d] {
            assert!(
                r[0].iter().any(|x| x.serves == st) && r[1].iter().any(|x| x.serves == st),
                "exact={exact}: station {st} must be in both runs",
            );
        }
        assert!(s.a.line_stop_runs(l).is_empty(), "exact={exact}: no one-way stops");
        assert!(!s.a.line_exact_asymmetric(l), "exact={exact}: line stays symmetric");

        assert_eq!(s.a.undo(), 0, "exact={exact}: {}", s.a.issues());
        let c_idx = s.a.w.net.line_stops(l).iter().position(|&x| x == c).unwrap() as u32;
        assert_eq!(s.a.end_line_at(l, c_idx), 0, "exact={exact}: {}", s.a.issues());
        let r = s.a.w.net.line_runs(l);
        assert!(!runs::stops_at(r, d), "exact={exact}: D must be in neither run");
        for st in [a, b, c] {
            assert!(
                r[0].iter().any(|x| x.serves == st) && r[1].iter().any(|x| x.serves == st),
                "exact={exact}: station {st} must be in both runs",
            );
        }
        assert!(s.a.line_stop_runs(l).is_empty(), "exact={exact}: no one-way stops after end_line_at");
        assert!(!s.a.line_exact_asymmetric(l), "exact={exact}: line stays symmetric after end_line_at");

        // Positional cut: a station visited on both sides of the cut keeps its visit on the kept side.
        if exact {
            assert_eq!(s.a.set_line_exact(l, false), 0, "{}", s.a.issues());
        }
        assert_eq!(s.a.set_stops(l, &[a, b, c, b, d]), 0, "exact={exact}: {}", s.a.issues());
        assert_eq!(s.a.w.net.line_stops(l), &[a, b, c, b, d]);
        if exact {
            assert_eq!(s.a.set_line_exact(l, true), 0, "{}", s.a.issues());
        }
        assert_eq!(s.a.end_line_at(l, 2), 0, "exact={exact}: {}", s.a.issues());
        assert_eq!(s.a.w.net.line_stops(l), &[a, b, c], "exact={exact}: kept visit of B stays, cut visit goes");
        let r = s.a.w.net.line_runs(l);
        assert!(!runs::stops_at(r, d), "exact={exact}: D must be in neither run");
        for st in [a, b, c] {
            assert_eq!(r[0].iter().filter(|x| x.serves == st).count(), 1, "exact={exact}: station {st} once in run 0");
            assert_eq!(r[1].iter().filter(|x| x.serves == st).count(), 1, "exact={exact}: station {st} once in run 1");
        }
        assert!(s.a.line_stop_runs(l).is_empty(), "exact={exact}: no one-way stops after positional end_line_at");
        assert!(!s.a.line_exact_asymmetric(l), "exact={exact}: line stays symmetric after positional end_line_at");
    }
}
