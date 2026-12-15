//! T-3094: one-way single track.

use crate::track::wasm::test_util::lay_piece;
use super::*;
use crate::track::capacity::ResKind;
use crate::track::net::LoopKind;
use crate::track::tests::{edge, line, node, single, single_triangle, station, triangle_ab};
use crate::track::wasm::test_util::api_rich as api;

/// Single track round a ring with a station at each of A, B and C: AB is a straight (the short way
/// from A to B), BC and CA go round the long way, over the top; edges AB, BC, CA, a to b as named.
fn triangle() -> (TrackApi, [u32; 3], [u32; 3]) {
    of_triangle(single_triangle())
}

fn of_triangle((w, n, e): (crate::track::world::TrackWorld, [u32; 3], [u32; 3])) -> (TrackApi, [u32; 3], [u32; 3]) {
    let mut a = api();
    a.w = w;
    (a, n, e)
}

/// Piece `e` set to run `w` on its own, by force, as a load can leave it: the ring is one segment with no branch
/// points, so `set_edge_oneway` would spread the way all round it (T-3957).
fn force_way(a: &mut TrackApi, e: u32, w: u8) {
    let mut d = a.w.net.edge_data(e).unwrap();
    d.tracks.set_way(w);
    a.w.apply(lay_piece(&a.w.net, e, d)).unwrap();
}

fn runs(a: &TrackApi, l: u32) -> [Vec<crate::track::net::PathEntry>; 2] {
    let ls = &a.w.svc.lines[l as usize];
    [ls.runs[0].piece_path(&a.w.net), ls.runs[1].piece_path(&a.w.net)]
}

#[test]
fn routing_never_runs_against_one_way_track() {
    let (mut a, n, e) = triangle();
    assert_eq!(a.set_edge_oneway(e[0], 1), 0, "{}", a.issues());
    assert_eq!(a.edge_oneway(e[0]), 1);
    // (the ring has no branch points: the way goes all round it, T-3957)
    assert_eq!(a.oneway_edges(), vec![e[0], 1, e[1], 1, e[2], 1]);
    let net = &a.w.net;
    let cy = net.plain_cycle([&[n[0], n[1]], &[n[1], n[0]]], None, &[]).unwrap();
    assert_eq!(cy.runs[0], vec![net.entry_for(e[0], 0)], "A to B goes with it");
    let back = &cy.runs[1];
    assert!(back.iter().all(|&p| net.dir_ok(p)) && !back.contains(&net.entry_for(e[0], 1)), "B to A goes round by C: {back:?}");
    assert_eq!(back.len(), 2);
    // flipped, the other way round
    assert_eq!(a.set_edge_oneway(e[0], 2), 0, "{}", a.issues());
    let net = &a.w.net;
    let cy = net.plain_cycle([&[n[0], n[1]], &[n[1], n[0]]], None, &[]).unwrap();
    assert_eq!(cy.runs[1], vec![net.entry_for(e[0], 1)]);
    assert_eq!(cy.runs[0].len(), 2);
    // double track has no flag
    let (mut a, _, e) = of_triangle(triangle_ab(crate::track::tracks::Tracks::new(2)));
    assert_eq!(a.edge_oneway(e[0]), 0);
    assert_eq!(a.set_edge_oneway(e[0], 1), 1, "double track refuses");
}

#[test]
fn a_line_takes_another_way_in_the_same_edit_and_undo_puts_it_back() {
    let (mut a, n, e) = triangle();
    let l = line(&mut a.w, &[n[0], n[1]], [8.0, 4.0, 2.0]);
    assert_eq!(a.w.net.line_path(l), &[a.w.net.entry_for(e[0], 0)]);
    assert_eq!(runs(&a, l)[1], vec![a.w.net.entry_for(e[0], 1)]);
    assert_eq!(a.oneway_effects(e[0], 1), vec![l as f64, 1.0, 0.0], "its way back would change");
    assert_eq!(a.set_edge_oneway(e[0], 1), 0, "{}", a.issues());
    // out over AB, back round by C
    assert_eq!(a.w.net.line_path(l), &[a.w.net.entry_for(e[0], 0)]);
    let back = runs(&a, l)[1].clone();
    assert_eq!(back.len(), 2, "{back:?}");
    assert!(!back.contains(&a.w.net.entry_for(e[0], 1)));
    assert!(!a.w.net.line_broken[l as usize]);
    assert!(a.w.svc.lines[l as usize].running);
    // reversing sends the way out round by C and the way back over AB
    assert_eq!(a.oneway_effects(e[0], 2), vec![l as f64, 1.0, 0.0]);
    assert_eq!(a.set_edge_oneway(e[0], 2), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_path(l).len(), 2);
    // (the whole ring turned with it, T-3957: back over AB)
    assert_eq!(runs(&a, l)[1], vec![a.w.net.entry_for(e[0], 1)], "back over AB");
    assert!(!a.w.net.line_broken[l as usize]);
    // one undo step each
    assert_eq!(a.undo(), 0);
    assert_eq!(a.edge_oneway(e[0]), 1);
    assert_eq!(a.w.net.line_path(l), &[a.w.net.entry_for(e[0], 0)]);
    assert_eq!(a.undo(), 0);
    assert_eq!(a.edge_oneway(e[0]), 0);
    assert_eq!(runs(&a, l)[1], vec![a.w.net.entry_for(e[0], 1)]);
    assert!(a.oneway_effects(e[0], 0).is_empty());
}

#[test]
fn a_line_with_no_other_way_refuses_it_naming_the_line() {
    let (mut a, n, e) = triangle();
    let l = line(&mut a.w, &[n[0], n[1]], [8.0, 4.0, 2.0]);
    // take the way round away
    let mut cut = a.w.net.edge_data(e[1]).unwrap();
    cut.built = false;
    a.w.apply(Op::DeleteEdge { id: e[1] }).unwrap();
    let _ = &mut cut;
    assert_eq!(a.oneway_effects(e[0], 1), vec![l as f64, 0.0, 0.0]);
    // T-5417: setting one-way with no other way succeeds and reports Broken (undo restores)
    assert_eq!(a.set_edge_oneway(e[0], 1), 0, "{}", a.issues());
    assert!(a.line_broken(l));
    assert_eq!(a.edit_impact(), vec![l as f64, 1.0, 0.0]);
    assert_eq!(a.undo(), 0);
    assert_eq!(a.edge_oneway(e[0]), 0, "undo restores");
}

/// T-3647: a line already broken by one-way track (an older save's way changed on load) never refuses a switch:
/// not one that leaves it broken, nor the one that mends it.
#[test]
fn a_broken_line_never_refuses_the_switch() {
    let (mut a, n, e) = triangle();
    let l = line(&mut a.w, &[n[0], n[1]], [8.0, 4.0, 2.0]);
    // AB and CA set one way into A, as a load can leave a save's line (set by force: nothing reroutes it)
    for (x, w) in [(e[0], 2u8), (e[2], 1)] {
        let mut d = a.w.net.edge_data(x).unwrap();
        d.tracks.set_way(w);
        a.w.apply(lay_piece(&a.w.net, x, d)).unwrap();
    }
    assert!(a.w.net.line_broken[l as usize], "A - B has no way out of A");
    // a switch on another piece is not refused for it; it takes the whole ring one way (T-3957), which mends it
    assert_eq!(a.set_edge_oneway(e[1], 2), 0, "{}", a.issues());
    assert!(!a.w.net.line_broken[l as usize], "A - B runs again, out by C and back on AB");
}

#[test]
fn deleting_the_track_a_return_run_uses_breaks_the_line() {
    let (mut a, n, e) = triangle();
    let l = line(&mut a.w, &[n[0], n[1]], [8.0, 4.0, 2.0]);
    assert_eq!(a.set_edge_oneway(e[0], 1), 0, "{}", a.issues());
    assert!(!a.w.net.line_broken[l as usize]);
    a.w.apply(Op::DeleteEdge { id: e[2] }).unwrap();
    assert!(a.w.net.line_broken[l as usize], "its way back is gone");
}

/// T-4000: removing the track a line runs on is never refused because the way it would reroute by has
/// no way back over one-way track: the line is left broken, as removed track leaves any line.
#[test]
fn removing_track_is_never_refused_for_a_reroute_with_no_way_back() {
    let (mut a, n, e) = triangle();
    // BC one way into B: A - B could go out round by C, but never come back that way
    force_way(&mut a, e[1], 2);
    let l = line(&mut a.w, &[n[0], n[1]], [8.0, 4.0, 2.0]);
    assert_eq!(a.w.net.line_path(l), &[a.w.net.entry_for(e[0], 0)]);
    assert!(!a.w.net.line_broken[l as usize]);
    let len = a.w.net.edge_len[e[0] as usize];
    assert_eq!(a.delete_edge(e[0]), 0, "{}", a.issue_kinds());
    // (trimmed to A's platform end: T-1161)
    assert!(!a.w.net.edge_ok(e[0]) || a.w.net.edge_len[e[0] as usize] < len / 2.0);
    assert!(a.w.net.line_ok(l) && a.w.net.line_broken[l as usize], "A - B is left broken");
    assert_eq!(a.undo(), 0);
    assert!(a.w.net.edge_ok(e[0]) && !a.w.net.line_broken[l as usize], "undo puts it back running");
    // the same picked for removal with the delete tool's pick
    assert_eq!(a.removal_lines(&[e[0]], &[]), vec![l as f64, 0.0, 1.0, 0.0], "the ask names it as left broken");
    assert_eq!(a.delete_pieces(&[e[0]], &[]), 0, "{}", a.issue_kinds());
    assert!((!a.w.net.edge_ok(e[0]) || a.w.net.edge_len[e[0] as usize] < len / 2.0) && a.w.net.line_broken[l as usize]);
}

/// T-3945: a platform only a line's way back passes (C, round the one-way ring) goes with the line
/// when the line changes. Left behind, it kept the old run's stop indices, and the next holds pass
/// panicked once the line had fewer stops (a street tram's stop on each side of the road).
#[test]
fn a_platform_only_the_way_back_uses_goes_with_the_line() {
    let (mut a, n, e) = triangle();
    let l = line(&mut a.w, &[n[0], n[1]], [8.0, 4.0, 2.0]);
    assert_eq!(a.set_edge_oneway(e[0], 1), 0, "{}", a.issues());
    let ls = &a.w.svc.lines[l as usize];
    assert!(!ls.runs[0].nodes.contains(&n[2]) && ls.runs[1].nodes.contains(&n[2]), "only the way back passes C");
    assert!(a.w.svc.cap.res.iter().any(|r| r.kind == ResKind::Platform && r.node == n[2]));
    assert_eq!(a.remove_line(l), 0, "{}", a.issues());
    let mut g = crate::track::service::Service::default();
    g.update_all(&a.w.net);
    assert_eq!(a.w.svc.cap.canonical(), g.cap.canonical(), "nothing of the line is left at C");
}

#[test]
fn one_way_single_track_has_double_tracks_capacity_per_direction() {
    let (mut a, n, e) = triangle();
    let l = line(&mut a.w, &[n[0], n[1], n[2], n[0]], [8.0, 4.0, 2.0]);
    let mut d = a.w.net.line_data(l).unwrap();
    d.one_way = true;
    a.w.apply(Op::Line { id: l, data: Some(d) }).unwrap();
    assert_eq!(a.w.net.line_loop(l), LoopKind::Circle);
    let singles = |a: &TrackApi| a.w.svc.cap.res.iter().filter(|r| r.kind == ResKind::SingleTrack).count();
    let track_res = |a: &TrackApi| {
        let cap = &a.w.svc.cap;
        let mut out: Vec<_> = (0..cap.res.len())
            .filter(|&r| matches!(cap.res[r].kind, ResKind::Section | ResKind::SingleTrack))
            .map(|r| {
                let mut edges = cap.track_edges(&a.w.net, r);
                edges.sort_unstable();
                let occs: Vec<_> = cap.users_of(r).iter().map(|u| (u.line, u.run, u.occ.to_bits())).collect();
                (cap.res[r].kind, edges, occs)
            })
            .collect();
        out.sort_unstable_by_key(|x| (x.0 as u8, x.1.clone()));
        out
    };
    assert_eq!(singles(&a), 0, "two-way single used one way is not shared single track");
    let before = track_res(&a);
    assert!(!before.is_empty() && before.iter().all(|x| x.0 == ResKind::Section));
    // the loop goes A to B to C to A: each edge as drawn
    for &x in &e {
        assert_eq!(a.set_edge_oneway(x, 1), 0, "{}", a.issues());
    }
    assert_eq!(track_res(&a), before, "setting the ring one way leaves its track resources unchanged");
    assert!(a.w.svc.lines[l as usize].running);
    // against the loop's way: the whole ring turns (T-3957), and the loop takes the long way to each stop
    assert_eq!(a.set_edge_oneway(e[0], 2), 0, "{}", a.issues());
    assert!(e.iter().all(|&x| a.edge_oneway(x) == 2));
    assert!(!a.w.net.line_broken[l as usize]);
}

#[test]
fn t6118_opposite_lines_stay_single_and_incremental_loop_reach_matches_full() {
    // 1) Two different one-way lines running opposite ways on an automatic single ring stay SingleTrack.
    let (mut a, n, _) = triangle();
    let l1 = line(&mut a.w, &[n[0], n[1], n[2], n[0]], [6.0, 4.0, 2.0]);
    let mut d1 = a.w.net.line_data(l1).unwrap();
    d1.one_way = true;
    a.w.apply(Op::Line { id: l1, data: Some(d1) }).unwrap();
    assert_eq!(a.w.svc.cap.res.iter().filter(|r| r.kind == ResKind::SingleTrack).count(), 0);
    let l2 = line(&mut a.w, &[n[0], n[2], n[1], n[0]], [6.0, 4.0, 2.0]);
    let mut d2 = a.w.net.line_data(l2).unwrap();
    d2.one_way = true;
    a.w.apply(Op::Line { id: l2, data: Some(d2) }).unwrap();
    assert!(a.w.svc.cap.res.iter().any(|r| r.kind == ResKind::SingleTrack), "opposite one-way lines share the single track");

    // 2) Incremental rebuild of a two-way single whose neighbour is an off-hot automatic single used one way
    // inside `loop_reach` must agree with a full `Service::update_all`.
    let mut b = api();
    b.set_auto_crossovers(false);
    let st = |b: &mut TrackApi, x: f64, y: f64| {
        let n = node(&mut b.w, x, y, 0);
        station(&mut b.w, n, 120);
        n
    };
    let (w, m, j) = (st(&mut b, 0.0, 0.0), st(&mut b, 2000.0, 0.0), node(&mut b.w, 4000.0, 0.0, 0));
    let (p1, p2, k, e) = (st(&mut b, 4200.0, 15.0), st(&mut b, 4200.0, -15.0), node(&mut b.w, 4400.0, 0.0, 0), st(&mut b, 4700.0, 0.0));
    single(&mut b.w, w, m, &[], 0).unwrap();
    single(&mut b.w, m, j, &[], 0).unwrap();
    let e_jp1 = single(&mut b.w, j, p1, &[(4060.0, 0.0), (4140.0, 15.0)], 0).unwrap();
    single(&mut b.w, p1, k, &[(4260.0, 15.0), (4340.0, 0.0)], 0).unwrap();
    let e_jp2 = single(&mut b.w, j, p2, &[(4060.0, 0.0), (4140.0, -15.0)], 0).unwrap();
    single(&mut b.w, p2, k, &[(4260.0, -15.0), (4340.0, 0.0)], 0).unwrap();
    single(&mut b.w, k, e, &[], 0).unwrap();
    assert_eq!((b.edge_oneway(e_jp1), b.edge_oneway(e_jp2)), (0, 0), "passing-place legs are stored two-way");
    let x = line(&mut b.w, &[w, p1, e], [6.0, 4.0, 2.0]);
    let cy = b.w.net.plain_cycle([&[w, p1, e], &[e, p2, w]], None, &[]).unwrap();
    let mut dx = b.w.net.line_data(x).unwrap();
    let rs = |ns: &[u32]| ns.iter().map(|&n| crate::track::runs::RunStop::auto(n)).collect();
    dx.path = cy.runs[0].clone();
    dx.back = Some(crate::track::net::RoutedBack { stops: vec![e, p2, w], path: cy.runs[1].clone() });
    dx.runs = [rs(&[w, p1, e]), rs(&[e, p2, w])];
    dx.sync_stops(&b.w.net);
    b.w.apply(Op::Line { id: x, data: Some(dx) }).unwrap();
    assert!(b.w.svc.lines[x as usize].running);
    // Edit W-M (far from J-P1 / J-P2) so W-M-J rebuilds incrementally while J-P1 and J-P2 stay off-hot.
    let _z = line(&mut b.w, &[w, m], [4.0, 2.0, 1.0]);
    let mut full = crate::track::service::Service::default();
    full.update_all(&b.w.net);
    assert_eq!(b.w.svc.cap.canonical(), full.cap.canonical(), "incremental loop_reach must match full build");
}

#[test]
fn the_flag_survives_a_save_and_a_split() {
    let (mut a, _, e) = triangle();
    assert_eq!(a.set_edge_oneway(e[1], 2), 0, "{}", a.issues());
    let bytes = a.save();
    let mut b = api();
    assert!(b.load(&bytes));
    // (all round the ring, T-3957)
    assert_eq!(b.oneway_edges(), vec![e[0], 2, e[1], 2, e[2], 2]);
    // a station in the middle of it, splitting it as stations did before T-4037: both halves keep the way
    let (x, y) = (5000.0, 1500.0);
    assert_eq!(b.add_station(4, e[1], x, y, 200, "Mid".into()), 0, "{}", b.issues());
    let flagged: Vec<u32> = b.oneway_edges();
    assert_eq!(flagged.len(), 8, "{flagged:?}");
    assert!(flagged.chunks(2).all(|c| c[1] == 2));
}

/// T-3422: the way back round one-way track (a flyover's other leg) has to be constructed for the
/// line to run, and constructing the line builds it.
#[test]
fn a_line_does_not_run_while_its_way_back_is_blueprint() {
    let (mut a, n, e) = triangle();
    let l = line(&mut a.w, &[n[0], n[1]], [8.0, 4.0, 2.0]);
    assert_eq!(a.set_edge_oneway(e[0], 1), 0, "{}", a.issues());
    assert!(a.w.svc.lines[l as usize].running);
    let mut d = a.w.net.edge_data(e[1]).unwrap();
    d.built = false;
    a.w.apply(lay_piece(&a.w.net, e[1], d)).unwrap();
    assert!(a.w.net.back_only_edges(l).contains(&e[1]));
    assert!(!a.w.net.line_constructed(l), "its way back is blueprint");
    assert!(!a.w.svc.lines[l as usize].running);
    assert!(a.line_build_cost(l) > 0.0, "the return leg is part of what the line needs");
    assert_eq!(a.construct_line(l), 0, "{}", a.issues());
    assert!(a.w.net.line_constructed(l));
    assert!(a.w.svc.lines[l as usize].running);
}

/// T-3429: a stop that trains could reach but not come back from on one-way track is refused with its
/// own message, not "no track joins these stations".
#[test]
fn a_stop_with_no_way_back_says_so() {
    let (mut a, n, e) = triangle();
    force_way(&mut a, e[0], 1);
    a.w.apply(Op::DeleteEdge { id: e[1] }).unwrap();
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[n[0], n[1]], 4, 2, 0, 30.0, 180.0, 0, 0, "Line".into()), 1);
    assert_eq!(a.issue_kinds(), "NoWayBack");
    // with the way back open it is accepted
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[n[2], n[0]], 4, 2, 0, 30.0, 180.0, 0, 0, "Line".into()), 0, "{}", a.issue_kinds());
}

/// T-4098: a double line splitting into a one-way loop (J to Pa to K out, K to Pb to J back) and joining
/// again before a terminus T; nodes S0, J, Pa, Pb, K, T, stations at S0, Pa, Pb and T.
fn loop_past(a: &mut TrackApi) -> [u32; 6] {
    let w = &mut a.w;
    let n = [node(w, 0.0, 0.0, 0), node(w, 2000.0, 0.0, 0), node(w, 5000.0, 600.0, 0), node(w, 5000.0, -600.0, 0), node(w, 8000.0, 0.0, 0), node(w, 10000.0, 0.0, 0)];
    let [s0, j, pa, pb, k, t] = n;
    single(w, s0, j, &[], 0).unwrap();
    let one = [
        single(w, j, pa, &[(2300.0, 0.0), (2900.0, 600.0)], 0).unwrap(),
        single(w, pa, k, &[(7100.0, 600.0), (7700.0, 0.0)], 0).unwrap(),
        single(w, k, pb, &[(7700.0, 0.0), (7100.0, -600.0)], 0).unwrap(),
        single(w, pb, j, &[(2900.0, -600.0), (2300.0, 0.0)], 0).unwrap(),
    ];
    single(w, k, t, &[], 0).unwrap();
    for x in [s0, pa, pb, t] {
        station(w, x, 200);
    }
    for &x in &one {
        assert_eq!(a.set_edge_oneway(x, 1), 0, "{}", a.issues());
    }
    n
}

/// T-4098, a player's path: a line out over the one-way loop to stations past it, its way back stopping at
/// the loop's other leg, played from a load; each terminus deleted in turn, a train count set after each.
/// The capacity stays what a fresh build gives (v0.4.5 kept the way back's old platform users, T-3945).
#[test]
fn deleting_termini_past_one_way_stations_keeps_capacity_whole() {
    let mut a = api();
    let [s0, _, pa, pb, _, t] = loop_past(&mut a);
    let x1 = node(&mut a.w, 12000.0, 0.0, 0);
    let x2 = node(&mut a.w, 14000.0, 0.0, 0);
    edge(&mut a.w, t, x1, &[], 0).unwrap();
    edge(&mut a.w, x1, x2, &[], 0).unwrap();
    station(&mut a.w, x1, 200);
    station(&mut a.w, x2, 200);
    let l = line(&mut a.w, &[s0, pa, pb, t, x1, x2], [8.0, 4.0, 2.0]);
    let bytes = a.save();
    let mut a = api();
    assert!(a.load(&bytes));
    let fresh = |a: &TrackApi| {
        let mut g = crate::track::service::Service::default();
        g.update_all(&a.w.net);
        a.w.svc.cap.canonical() == g.cap.canonical()
    };
    for s in [x2, x1] {
        assert_eq!(a.remove_station(s), 0, "{}", a.issue_kinds());
        // (its services worked out after its answer, as the clock worker does before its state: T-4272)
        a.settle_owed();
        assert!(fresh(&a), "after removing {s}");
        let d = a.w.net.line_data(l).unwrap();
        assert_eq!(a.set_line_with_trains(l, &d.stops, 3, 2, 1, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issue_kinds());
        assert!(fresh(&a), "after the train count");
    }
    assert_eq!(a.w.net.line_data(l).unwrap().stops, vec![s0, pa, pb, t]);
    assert!(a.w.svc.lines[l as usize].running);
}

/// T-4374: deleting a terminus past the one-way loop, the line's last stops its two legs, takes the stop
/// out as a stop edit does (keeping the order they had, T-5684); it was refused,
/// saying a line needs two different stations (T-4098's notes).
#[test]
fn a_terminus_past_a_one_way_loop_goes_as_its_stop_would() {
    let mut a = api();
    let [s0, _, pa, pb, _, t] = loop_past(&mut a);
    let l = line(&mut a.w, &[s0, pa, pb, t], [8.0, 4.0, 2.0]);
    assert_eq!(a.remove_station(t), 0, "{}", a.issue_kinds());
    a.settle_owed();
    assert_eq!(a.w.net.line_stops(l), &[s0, pa, pb]);
    assert!(a.w.net.check_line(l).is_ok() && !a.w.net.line_broken[l as usize]);
}

/// T-5193: a station joined to the line by track that one-way direction prevents reaching gets
/// stop tier 11 (`oneWay`) and `Issue::OneWayReach` rather than tier 3 (`cut` / "No track joins").
#[test]
fn t5193_one_way_branch_tier_and_refusal() {
    let mut a = api();
    // Double-track east-west corridor: w (0,0) -- j (1500,0) -- e (3000,0)
    let w = node(&mut a.w, 0.0, 0.0, 0);
    let j = node(&mut a.w, 1500.0, 0.0, 0);
    let e = node(&mut a.w, 3000.0, 0.0, 0);
    edge(&mut a.w, w, j, &[], 0).unwrap();
    edge(&mut a.w, j, e, &[], 0).unwrap();
    station(&mut a.w, e, 200);
    // Single-track branch from j going east (converging into westbound track)
    let b = node(&mut a.w, 2600.0, 400.0, 0);
    let e_br = single(&mut a.w, j, b, &[(2000.0, 0.0)], 0).unwrap();
    station(&mut a.w, b, 200);
    // Make the branch one-way westbound (b -> j)
    assert_eq!(a.set_edge_oneway(e_br, 2), 0, "{}", a.issues());
    // Disconnected station
    let iso_a = node(&mut a.w, 0.0, 2000.0, 0);
    let iso_b = node(&mut a.w, 1000.0, 2000.0, 0);
    edge(&mut a.w, iso_a, iso_b, &[], 0).unwrap();
    station(&mut a.w, iso_a, 200);
    // Line starting at the branch station
    let l = line(&mut a.w, &[b], [0.0; 3]);
    let tiers: std::collections::HashMap<u32, f64> = a.stop_tiers(l).chunks(3).map(|c| (c[0] as u32, c[1])).collect();
    assert_eq!(tiers.get(&e), Some(&1.0), "lone-line bulk tier for reachable station is 1, got {:?}", tiers.get(&e));
    assert_eq!(tiers.get(&iso_a), Some(&3.0), "disconnected station should stay tier 3 (cut), got {:?}", tiers.get(&iso_a));
    assert_eq!(a.click_path(l, e)[0], 11.0, "hover tier for one-way blocked station should be 11 (oneWay)");
    assert_ne!(a.add_stop(l, e), 0, "adding east station should be refused");
    assert_eq!(a.issue_kinds(), "NoWayBack");
}

/// T-5356: toggling one-way or two-way on a spur never warns about unrelated lines elsewhere in the network
/// (even when those lines stop at one-way platforms or keep a routed return that `back_watch` tracks).
#[test]
fn t5356_oneway_effects_ignores_unrelated_lines() {
    let mut a = api();
    // Northwest corridor with a one-way loop (gives `l_nw` both `way_beside` and a kept `line_back`).
    let [s0, _, pa, pb, _, t] = loop_past(&mut a);
    let l_nw = line(&mut a.w, &[s0, pa, pb, t], [8.0, 4.0, 2.0]);
    assert!(a.w.net.way_beside(l_nw) && a.w.net.line_back[l_nw as usize].is_some());
    // Separate southwest spur (like Kadaka tee), unused by `l_nw`.
    let sw_a = node(&mut a.w, -5000.0, -5000.0, 0);
    let sw_b = node(&mut a.w, -4000.0, -5000.0, 0);
    let e_spur = single(&mut a.w, sw_a, sw_b, &[], 0).unwrap();
    let nw_before = (a.w.net.line_path(l_nw).to_vec(), a.w.net.line_back[l_nw as usize].clone());
    assert!(a.oneway_effects(e_spur, 1).is_empty(), "unrelated line must not be warned on one-way");
    assert_eq!(a.set_edge_oneway(e_spur, 1), 0, "{}", a.issues());
    assert!(a.oneway_effects(e_spur, 3).is_empty(), "unrelated line must not be warned on two-way (pin)");
    assert!(a.oneway_effects(e_spur, 0).is_empty(), "unrelated line must not be warned on two-way (auto)");
    assert_eq!(a.set_edge_oneway(e_spur, 3), 0, "{}", a.issues());
    assert_eq!((a.w.net.line_path(l_nw).to_vec(), a.w.net.line_back[l_nw as usize].clone()), nw_before);
}

/// T-5356: relaxing a track from one-way to two-way does not warn or force-reroute lines using it,
/// while restricting a track against a line's return run still warns as before.
#[test]
fn t5356_relaxing_oneway_to_twoway_does_not_warn_or_reroute() {
    let (mut a, n, e) = triangle();
    let l = line(&mut a.w, &[n[0], n[1]], [8.0, 4.0, 2.0]);
    // Restricting two-way -> one-way forces l's return off e[0], so it still warns.
    assert_eq!(a.oneway_effects(e[0], 1), vec![l as f64, 1.0, 0.0]);
    assert_eq!(a.set_edge_oneway(e[0], 1), 0, "{}", a.issues());
    assert!(a.w.net.line_back[l as usize].is_some(), "return now goes round C");
    let fwd_before = a.w.net.line_path(l).to_vec();
    // Relaxing one-way -> two-way (pinned or auto) must not warn or force-reroute l.
    assert!(a.oneway_effects(e[0], 3).is_empty(), "relaxing to pinned two-way should not warn");
    assert!(a.oneway_effects(e[0], 0).is_empty(), "relaxing to auto two-way should not warn");
    assert_eq!(a.set_edge_oneway(e[0], 3), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_path(l), fwd_before.as_slice());
    assert!(!a.w.net.line_broken[l as usize]);
}

/// T-5356: relaxing a bundle track from one-way to two-way (`track_way_effects`) does not warn.
#[test]
fn t5356_relaxing_bundle_track_to_twoway_does_not_warn() {
    // e[0] double track (slot 0 AB, slot 1 BA), then slot 1 flipped to AB so l's return goes round C.
    let (mut a, n, _) = of_triangle(triangle_ab(crate::track::tracks::Tracks::new(2)));
    let l = line(&mut a.w, &[n[0], n[1]], [8.0, 4.0, 2.0]);
    let e0 = (0..a.w.net.edge_count() as u32)
        .filter(|&x| a.w.net.edge_ok(x) && a.w.net.edge_tracks[x as usize] == 2)
        .min_by(|&p, &q| a.w.net.project(p, 1500.0, 0.0).1.total_cmp(&a.w.net.project(q, 1500.0, 0.0).1))
        .unwrap();
    let ba_slot = a.w.net.slot_ways(e0).iter().position(|&w| w == crate::track::compile::WAY_BA).unwrap() as u8;
    let ba_key = a.w.net.edge_recs[e0 as usize].recs()[ba_slot as usize].key;
    let (_, back0) = a.w.net.back_run(l).expect("premise: l has a return run");
    assert!(
        back0.iter().any(|&p| crate::track::net::path_edge(p) == e0 && crate::track::net::path_key(p) == ba_key),
        "premise: l's return runs on ba_slot"
    );
    // The return via C arrives at another platform at A even though it has only one choice there.
    assert_eq!(a.track_way_effects(&[e0], &[ba_slot], &[crate::track::compile::WAY_AB]), vec![l as f64, 1.0, 0.0, l as f64, 2.0, 0.0]);
    assert_eq!(a.set_tracks_way(&[e0], &[ba_slot], &[crate::track::compile::WAY_AB]), 0, "{}", a.issues());
    assert!(a.w.net.line_back[l as usize].is_some());
    assert!(a.track_way_effects(&[e0], &[ba_slot], &[3]).is_empty(), "relaxing bundle slot to two-way should not warn");
    assert_eq!(a.set_tracks_way(&[e0], &[ba_slot], &[3]), 0, "{}", a.issues());
    assert!(!a.w.net.line_broken[l as usize]);
}

/// T-6069 / T-6135 (R65): turning a two-way track one way takes the direction its one-way neighbours agree on,
/// falling back to its automatic way when they disagree or none vote.
#[test]
fn t6069_two_way_track_takes_its_neighbours_way() {
    use crate::track::compile::{default_way, WAY_AB, WAY_BA};
    use crate::track::wasm::test_util::scenes::{double_line, single_off_double};
    let mut s = double_line();
    let def0 = default_way(2, 0, s.a.w.net.right_hand);
    let rev0 = if def0 == WAY_AB { WAY_BA } else { WAY_AB };
    // Look up the double-track pieces immediately joined at both ends of `main`'s trace (at the terminal scissors).
    let trace = s.a.w.net.track_trace(s.main, 0);
    let (e0, s0, f0) = trace[0];
    let (e1, s1, f1) = trace[trace.len() - 1];
    let double_nbr = |pe: u32, pend: usize, pslot: usize| -> (u32, usize, u8) {
        s.a.w.net
            .joined_ends(pe, pend, pslot)
            .into_iter()
            .find(|&(oe, _, _)| s.a.w.net.edge_tracks[oe as usize] == 2)
            .map(|(oe, ow, oslot)| (oe, ow, oslot as u8))
            .expect("premise: main meets a double-track piece at each scissors")
    };
    let (west_p, west_w, west_s) = double_nbr(e0, (!f0) as usize, s0 as usize);
    let (east_p, east_w, east_s) = double_nbr(e1, f1 as usize, s1 as usize);
    assert_ne!(west_p, s.main);
    assert_ne!(east_p, s.main);
    // Way on a neighbour at `(ow, is_start)` that agrees with `rev0` on `main`.
    let way_matching = |ow: usize, is_start: bool, want: u8| -> u8 {
        let want_arrive = (want == WAY_AB) == is_start;
        if want_arrive == (ow == 1) { WAY_AB } else { WAY_BA }
    };
    // Make main's slot 0 two-way and reverse the joined tracks at both ends to agree on `rev0`.
    assert_eq!(s.a.set_tracks_way(&[s.main], &[0], &[3]), 0, "{}", s.a.issues());
    let rw = way_matching(west_w, true, rev0);
    let re = way_matching(east_w, false, rev0);
    assert_eq!(s.a.set_tracks_way(&[west_p, east_p], &[west_s, east_s], &[rw, re]), 0, "{}", s.a.issues());
    // Both neighbours agree on the reversed way -> agreed_ways gives `rev0`, not `def0`.
    assert_eq!(s.a.agreed_ways(&[s.main], &[0]), vec![rev0], "agreeing one-way neighbours override default_way");
    // Reverse one neighbour back -> ends disagree -> falls back to automatic way (`def0`).
    let dw = way_matching(west_w, true, def0);
    assert_eq!(s.a.set_tracks_way(&[west_p], &[west_s], &[dw]), 0, "{}", s.a.issues());
    assert_eq!(s.a.agreed_ways(&[s.main], &[0]), vec![def0], "disagreeing neighbours fall back to automatic way");
    // On single_off_double(None), the two-way single meets both of the double's tracks (which run opposite ways) -> automatic way.
    let sod = single_off_double(None);
    let auto_single = sod.a.w.net.edge_infer[sod.single as usize];
    let want = if auto_single == WAY_AB || auto_single == WAY_BA { auto_single } else { WAY_AB };
    assert_eq!(sod.a.agreed_ways(&[sod.single], &[0]), vec![want], "single meeting both tracks of a double falls back to automatic way");
}

/// T-6135 (R65): with no neighbour to agree with, every piece of a run asked at once (the track picture's pick)
/// gets the same way along the run, its pieces drawn either way.
#[test]
fn t6135_fallback_is_one_way_along_the_run() {
    use crate::track::compile::{WAY_AB, WAY_BA};
    use crate::track::wasm::test_util::{at_node, ends, free, node_near};
    let mut a = api();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1000.0, 0.0)), &[], 1, false), 0, "{}", a.issue_text());
    let mid = node_near(&a, 1000.0, 0.0);
    assert_eq!(a.add_route(&ends(free(2000.0, 300.0), at_node(&a, mid)), &[], 1, false), 0, "{}", a.issue_text());
    let pieces: Vec<u32> = (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e)).collect();
    let trace = a.w.net.track_trace(pieces[0], 0);
    assert!(trace.len() >= 2 && trace.iter().any(|t| !t.2) && trace.iter().any(|t| t.2), "premise: a run of pieces drawn both ways");
    let ways = a.agreed_ways(&trace.iter().map(|t| t.0).collect::<Vec<_>>(), &vec![0; trace.len()]);
    let along: Vec<u8> = trace.iter().zip(&ways).map(|(t, &w)| if t.2 { w } else { WAY_AB + WAY_BA - w }).collect();
    assert!(along.iter().all(|&w| w == along[0] && (w == WAY_AB || w == WAY_BA)), "ways along the run: {along:?}");
}
