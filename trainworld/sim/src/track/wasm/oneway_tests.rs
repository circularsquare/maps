//! T-3094: one-way single track.

use crate::track::wasm::test_util::lay_piece;
use super::*;
use crate::track::capacity::ResKind;
use crate::track::net::LoopKind;
use crate::track::tests::{line, node, single, single_triangle, station};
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

fn runs(a: &TrackApi, l: u32) -> [Vec<crate::track::net::PathEntry>; 2] {
    let ls = &a.w.svc.lines[l as usize];
    [ls.runs[0].piece_path(&a.w.net), ls.runs[1].piece_path(&a.w.net)]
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
fn a_line_with_no_other_way_breaks_it_naming_the_line() {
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

#[test]
fn t7112_passing_loop_keeps_its_ways() {
    use crate::track::wasm::test_util::{at_node, ends, free, node_near, scenes};
    let mut a = api();
    for (x0, x1) in [(0.0, 500.0), (2500.0, 3000.0)] {
        assert_eq!(a.add_route(&ends(free(x0, 0.0), free(x1, 0.0)), &[], 2, false), 0, "{}", a.issue_text());
    }
    let (w, e) = (node_near(&a, 500.0, 0.0), node_near(&a, 2500.0, 0.0));
    // Single line joined to the eastbound (south) track of both doubles, with a 1-piece passing loop in the middle.
    a.set_route_join(&[500.0, -2.0, f64::NAN, f64::NAN]);
    assert_eq!(a.add_route(&ends(at_node(&a, w), free(1000.0, 0.0)), &[], 1, false), 0, "{}", a.issue_text());
    a.set_route_join(&[f64::NAN, f64::NAN, 2500.0, -2.0]);
    assert_eq!(a.add_route(&ends(free(2000.0, 0.0), at_node(&a, e)), &[], 1, false), 0, "{}", a.issue_text());
    let (n0, n1) = (node_near(&a, 1000.0, 0.0), node_near(&a, 2000.0, 0.0));
    assert_eq!(a.add_route(&ends(at_node(&a, n0), at_node(&a, n1)), &[1500.0, 20.0, 0.0, 0.0], 1, false), 0, "{}", a.issue_text());
    assert_eq!(a.add_route(&ends(at_node(&a, n0), at_node(&a, n1)), &[1500.0, -20.0, 0.0, 0.0], 1, false), 0, "{}", a.issue_text());
    let top = scenes::piece_near(&a, 1500.0, 20.0);
    let bot = scenes::piece_near(&a, 1500.0, -20.0);
    assert_ne!(top, bot);
    let net = &a.w.net;
    assert!(!net.crossover_across(top), "passing loop leg {top} is not crossover_across");
    assert!(!net.crossover_across(bot), "passing loop leg {bot} is not crossover_across");
    assert_eq!(net.edge_way(top), 1, "top loop leg stays one-way eastbound");
    assert_eq!(net.edge_way(bot), 1, "bottom loop leg stays one-way eastbound");
}

#[test]
fn t7112_bypass_keeps_its_ways() {
    use crate::track::wasm::stations::TEMPLATE_SINGLE;
    use crate::track::wasm::test_util::{at_node, ends, free, node_near, scenes};
    let mut a = api();
    for (x0, x1) in [(0.0, 500.0), (2500.0, 3000.0)] {
        assert_eq!(a.add_route(&ends(free(x0, 0.0), free(x1, 0.0)), &[], 2, false), 0, "{}", a.issue_text());
    }
    let (w, e) = (node_near(&a, 500.0, 0.0), node_near(&a, 2500.0, 0.0));
    a.set_route_join(&[500.0, -2.0, f64::NAN, f64::NAN]);
    assert_eq!(a.add_route(&ends(at_node(&a, w), free(1000.0, 0.0)), &[], 1, false), 0, "{}", a.issue_text());
    a.set_route_join(&[f64::NAN, f64::NAN, 2500.0, -2.0]);
    assert_eq!(a.add_route(&ends(free(2000.0, 0.0), at_node(&a, e)), &[], 1, false), 0, "{}", a.issue_text());
    let (n0, n1) = (node_near(&a, 1000.0, 0.0), node_near(&a, 2000.0, 0.0));
    // Platform leg runs straight through a station node; bypass arcs beside it.
    assert_eq!(a.add_route(&ends(at_node(&a, n0), free(1500.0, 0.0)), &[], 1, false), 0, "{}", a.issue_text());
    let mid = node_near(&a, 1500.0, 0.0);
    assert_eq!(a.add_route(&ends(at_node(&a, mid), at_node(&a, n1)), &[], 1, false), 0, "{}", a.issue_text());
    assert_eq!(a.add_station_as(1, mid, 1500.0, 0.0, 120, "Side".into(), TEMPLATE_SINGLE, 0, 1500.0, -10.0), 0, "{}", a.issue_text());
    assert_eq!(a.add_route(&ends(at_node(&a, n0), at_node(&a, n1)), &[1500.0, 40.0, 0.0, 0.0], 1, false), 0, "{}", a.issue_text());
    let bypass = scenes::piece_near(&a, 1500.0, 40.0);
    let plat_w = scenes::piece_near(&a, 1250.0, 0.0);
    let plat_e = scenes::piece_near(&a, 1750.0, 0.0);
    let net = &a.w.net;
    assert!(!net.crossover_across(bypass), "bypass {bypass} beside side platform is not crossover_across");
    assert_eq!(net.edge_way(bypass), 1, "bypass stays one-way eastbound");
    assert_eq!(net.edge_way(plat_w), 1, "platform west leg stays one-way eastbound");
    assert_eq!(net.edge_way(plat_e), 1, "platform east leg stays one-way eastbound");
}

#[test]
fn t7112_ways_after_an_edit_match_a_reload() {
    use crate::track::wasm::stubturn_tests::all_ways;
    use crate::track::wasm::test_util::{at_node, ends, free, node_near};
    let mut a = api();
    for (x0, x1) in [(0.0, 500.0), (2500.0, 3000.0)] {
        assert_eq!(a.add_route(&ends(free(x0, 0.0), free(x1, 0.0)), &[], 2, false), 0, "{}", a.issue_text());
    }
    let (w, e) = (node_near(&a, 500.0, 0.0), node_near(&a, 2500.0, 0.0));
    a.set_route_join(&[500.0, -2.0, f64::NAN, f64::NAN]);
    assert_eq!(a.add_route(&ends(at_node(&a, w), free(1000.0, 0.0)), &[], 1, false), 0, "{}", a.issue_text());
    a.set_route_join(&[f64::NAN, f64::NAN, 2500.0, -2.0]);
    assert_eq!(a.add_route(&ends(free(2000.0, 0.0), at_node(&a, e)), &[], 1, false), 0, "{}", a.issue_text());
    let (n0, n1) = (node_near(&a, 1000.0, 0.0), node_near(&a, 2000.0, 0.0));
    // Upper leg: one piece; lower leg: two pieces meeting at `mid`.
    assert_eq!(a.add_route(&ends(at_node(&a, n0), at_node(&a, n1)), &[1500.0, 20.0, 0.0, 0.0], 1, false), 0, "{}", a.issue_text());
    assert_eq!(a.add_route(&ends(at_node(&a, n0), free(1500.0, -20.0)), &[], 1, false), 0, "{}", a.issue_text());
    let mid = node_near(&a, 1500.0, -20.0);
    assert_eq!(a.add_route(&ends(at_node(&a, mid), at_node(&a, n1)), &[], 1, false), 0, "{}", a.issue_text());
    // Adding a siding at `mid` turns the upper leg from a passing-loop leg into a `crossover_across` piece.
    assert_eq!(a.add_route(&ends(at_node(&a, mid), free(1800.0, -120.0)), &[], 1, false), 0, "{}", a.issue_text());
    let raw = a.save();
    let mut b = api();
    assert!(b.load(&raw));
    assert_eq!(all_ways(&a), all_ways(&b), "derived ways after edit match a fresh reload");
}
