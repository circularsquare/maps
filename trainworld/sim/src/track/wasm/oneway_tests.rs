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
    assert_eq!(a.oneway_effects_many(&[e[0]], &[1]), vec![l as f64, 1.0, 0.0], "its way back would change");
    assert_eq!(a.set_edges_oneway(&[e[0]], &[1]), 0, "{}", a.issues());
    // out over AB, back round by C
    assert_eq!(a.w.net.line_path(l), &[a.w.net.entry_for(e[0], 0)]);
    let back = runs(&a, l)[1].clone();
    assert_eq!(back.len(), 2, "{back:?}");
    assert!(!back.contains(&a.w.net.entry_for(e[0], 1)));
    assert!(!a.w.net.line_broken[l as usize]);
    assert!(a.w.svc.lines[l as usize].running);
    // reversing sends the way out round by C and the way back over AB
    assert_eq!(a.oneway_effects_many(&[e[0]], &[2]), vec![l as f64, 1.0, 0.0]);
    assert_eq!(a.set_edges_oneway(&[e[0]], &[2]), 0, "{}", a.issues());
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
    assert!(a.oneway_effects_many(&[e[0]], &[0]).is_empty());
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
    assert_eq!(a.oneway_effects_many(&[e[0]], &[1]), vec![l as f64, 0.0, 0.0]);
    // T-5417: setting one-way with no other way succeeds and reports Broken (undo restores)
    assert_eq!(a.set_edges_oneway(&[e[0]], &[1]), 0, "{}", a.issues());
    assert!(a.line_broken(l));
    assert_eq!(a.edit_impact(), vec![l as f64, 1.0, 0.0]);
    assert_eq!(a.undo(), 0);
    assert_eq!(a.edge_oneway(e[0]), 0, "undo restores");
    // turning a broken line's track back to both ways takes nothing from it
    assert_eq!(a.set_edges_oneway(&[e[0]], &[1]), 0, "{}", a.issues());
    assert!(a.line_broken(l));
    assert_eq!(a.track_way_effects(&[e[0]], &[0], &[3]), Vec::<f64>::new());
    assert_eq!(a.oneway_effects_many(&[e[0]], &[3]), Vec::<f64>::new());
    assert_eq!(a.set_edges_oneway(&[e[0]], &[3]), 0, "{}", a.issues());
    assert!(!a.line_broken(l));
    assert!(a.w.svc.lines[l as usize].running);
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
        assert_eq!(a.set_edges_oneway(&[x], &[1]), 0, "{}", a.issues());
    }
    assert_eq!(track_res(&a), before, "setting the ring one way leaves its track resources unchanged");
    assert!(a.w.svc.lines[l as usize].running);
    // against the loop's way: the whole ring turns (T-3957), and the loop takes the long way to each stop
    assert_eq!(a.set_edges_oneway(&[e[0]], &[2]), 0, "{}", a.issues());
    assert!(e.iter().all(|&x| a.edge_oneway(x) == 2));
    assert!(!a.w.net.line_broken[l as usize]);
}

/// T-3422: the way back round one-way track (a flyover's other leg) has to be constructed for the
/// line to run, and constructing the line builds it.
#[test]
fn a_line_does_not_run_while_its_way_back_is_blueprint() {
    let (mut a, n, e) = triangle();
    let l = line(&mut a.w, &[n[0], n[1]], [8.0, 4.0, 2.0]);
    assert_eq!(a.set_edges_oneway(&[e[0]], &[1]), 0, "{}", a.issues());
    assert!(a.w.svc.lines[l as usize].running);
    let mut d = a.w.net.edge_data(e[1]).unwrap();
    d.built = false;
    a.w.apply(lay_piece(&a.w.net, e[1], d)).unwrap();
    a.reset_kept();
    assert!(a.w.net.back_only_edges(l).contains(&e[1]));
    assert!(!a.w.net.line_constructed(l), "its way back is blueprint");
    assert!(!a.w.svc.lines[l as usize].running);
    assert!(a.line_build_cost(l) > 0.0, "the return leg is part of what the line needs");
    assert_eq!(a.construct_line(l), 0, "{}", a.issues());
    assert!(a.w.net.line_constructed(l));
    assert!(a.w.svc.lines[l as usize].running);
}

/// T-4098: a double line splitting into a one-way loop (J to Pa to K out, K to Pb to J back) and joining
/// again before a terminus T, along `y`; nodes S0, J, Pa, Pb, K, T, stations at S0, Pa, Pb and T.
pub(super) fn loop_past(a: &mut TrackApi, y: f64) -> [u32; 6] {
    let w = &mut a.w;
    let n = [(0.0, 0.0), (2000.0, 0.0), (5000.0, 600.0), (5000.0, -600.0), (8000.0, 0.0), (10000.0, 0.0)].map(|(x, dy)| node(w, x, y + dy, 0));
    let [s0, j, pa, pb, k, t] = n;
    single(w, s0, j, &[], 0).unwrap();
    let one = [
        single(w, j, pa, &[(2300.0, y), (2900.0, y + 600.0)], 0).unwrap(),
        single(w, pa, k, &[(7100.0, y + 600.0), (7700.0, y)], 0).unwrap(),
        single(w, k, pb, &[(7700.0, y), (7100.0, y - 600.0)], 0).unwrap(),
        single(w, pb, j, &[(2900.0, y - 600.0), (2300.0, y)], 0).unwrap(),
    ];
    single(w, k, t, &[], 0).unwrap();
    for x in [s0, pa, pb, t] {
        station(w, x, 200);
    }
    for &x in &one {
        assert_eq!(a.set_edges_oneway(&[x], &[1]), 0, "{}", a.issues());
    }
    n
}

/// T-5356: toggling one-way or two-way on a spur never warns about unrelated lines elsewhere in the network
/// (even when those lines stop at one-way platforms or keep a routed return that `back_watch` tracks).
#[test]
fn t5356_oneway_effects_ignores_unrelated_lines() {
    let mut a = api();
    // Northwest corridor with a one-way loop (gives `l_nw` both `way_beside` and a kept `line_back`).
    let [s0, _, pa, pb, _, t] = loop_past(&mut a, 0.0);
    let l_nw = line(&mut a.w, &[s0, pa, pb, t], [8.0, 4.0, 2.0]);
    assert!(a.w.net.way_beside(l_nw) && a.w.net.line_back[l_nw as usize].is_some());
    // Separate southwest spur (like Kadaka tee), unused by `l_nw`.
    let sw_a = node(&mut a.w, -5000.0, -5000.0, 0);
    let sw_b = node(&mut a.w, -4000.0, -5000.0, 0);
    let e_spur = single(&mut a.w, sw_a, sw_b, &[], 0).unwrap();
    a.reset_kept();
    let nw_before = (a.w.net.line_path(l_nw).to_vec(), a.w.net.line_back[l_nw as usize].clone());
    assert!(a.oneway_effects_many(&[e_spur], &[1]).is_empty(), "unrelated line must not be warned on one-way");
    assert_eq!(a.set_edges_oneway(&[e_spur], &[1]), 0, "{}", a.issues());
    assert!(a.oneway_effects_many(&[e_spur], &[3]).is_empty(), "unrelated line must not be warned on two-way (pin)");
    assert!(a.oneway_effects_many(&[e_spur], &[0]).is_empty(), "unrelated line must not be warned on two-way (auto)");
    assert_eq!(a.set_edges_oneway(&[e_spur], &[3]), 0, "{}", a.issues());
    assert_eq!((a.w.net.line_path(l_nw).to_vec(), a.w.net.line_back[l_nw as usize].clone()), nw_before);
}

/// T-6069 / T-6135 (R65): turning a two-way track one way takes the direction its one-way neighbours agree on,
/// falling back to its automatic way when they disagree or none vote.
#[test]
fn t6069_two_way_track_takes_its_neighbours_way() {
    use crate::track::compile::{default_way, WAY_AB, WAY_BA};
    use crate::track::wasm::test_util::{ends, free, scenes::{double_line, single_off_double}};
    let mut s = double_line();
    let def0 = default_way(2, 0, s.a.w.net.right_hand);
    let rev0 = if def0 == WAY_AB { WAY_BA } else { WAY_AB };
    // Look up the double-track pieces immediately joined at both ends of `main`'s trace, where singles branch off its
    // other track.
    for x in [800.0, 2200.0] {
        let host = crate::track::wasm::test_util::edge_at(&s.a, x);
        s.a.set_route_join(&[x, -2.0, f64::NAN, f64::NAN]);
        assert_eq!(s.a.add_route(&ends([2.0, host as f64, x, -2.0, 0.0], free(x + 300.0, -200.0)), &[], 1, false), 0, "{}", s.a.issues());
    }
    s.a.set_route_join(&[]);
    assert_eq!(s.a.construct_all(), 0, "{}", s.a.issues());
    s.main = crate::track::wasm::test_util::edge_at(&s.a, 1500.0);
    let trace = s.a.w.net.track_trace(s.main, 0);
    let (e0, s0, f0) = trace[0];
    let (e1, s1, f1) = trace[trace.len() - 1];
    let double_nbr = |pe: u32, pend: usize, pslot: usize| -> (u32, usize, u8) {
        s.a.w.net
            .joined_ends(pe, pend, pslot)
            .into_iter()
            .find(|&(oe, _, _)| s.a.w.net.edge_tracks[oe as usize] == 2)
            .map(|(oe, ow, oslot)| (oe, ow, oslot as u8))
            .expect("premise: main meets a double-track piece at each branch")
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
fn t7112_ways_after_an_edit_match_a_reload_kept_save() {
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
    // Adding a branch off the middle of the east trunk also matches a fresh reload.
    let trunk_e = crate::track::wasm::test_util::scenes::piece_near(&a, 2250.0, 0.0);
    assert_eq!(
        a.add_route(&ends([2.0, trunk_e as f64, 2250.0, 0.0, 0.0], free(2450.0, 120.0)), &[], 1, false),
        0,
        "{}",
        a.issue_text()
    );
    let raw = a.save();
    let mut b = api();
    assert!(b.load(&raw));
    assert_eq!(all_ways(&a), all_ways(&b), "derived ways after edit match a fresh reload");
    // T-7128 Stage 1 branch-mark checks (folded into R55's existing test; R55 is at MAX_TESTS = 5).
    t7128_branch_off_middle_is_marked_at_junction_only();
    t7128_branch_from_plain_joint_respects_existing_mark();
    t7128_join_and_reverse_preserve_branch_marks();
    t7128_branch_marks_round_trip_save_and_load();
    t7128_old_save_marks_branch_and_crossover_not_main();
    t7128_old_fixture_loads_with_branch_marks();
    t7253_sao_paulo_line2_reaches_its_middle_stop();
}

#[test]
fn t7117_set_way_carries_past_a_crossover_end() {
    use crate::track::wasm::test_util::mid_of;
    use crate::track::wasm::crossovers::turns::turns_tests::{draw_single_between, split_singles_scene};
    let (mut a, _, _) = split_singles_scene([3, 3]);
    let xo = draw_single_between(&mut a, (340.0, -4.0), (550.0, 8.0));
    let all_singles = |a: &TrackApi| -> Vec<u32> {
        let net = &a.w.net;
        (0..net.edge_count() as u32).filter(|&e| net.edge_ok(e) && net.edge_tracks[e as usize] == 1).collect()
    };
    let mut upper: Vec<u32> = all_singles(&a).into_iter().filter(|&e| e != xo && mid_of(&a, e).1 > 0.0).collect();
    let lower: Vec<u32> = all_singles(&a).into_iter().filter(|&e| e != xo && mid_of(&a, e).1 < 0.0).collect();
    upper.sort_unstable();
    assert!(upper.len() >= 2, "premise: crossover splits the upper leg: {upper:?}");
    assert!(lower.len() >= 2, "premise: crossover splits the lower leg: {lower:?}");

    let east_way = |a: &TrackApi, e: u32| -> u8 {
        let net = &a.w.net;
        let (na, nb) = (net.end_node(e, 0) as usize, net.end_node(e, 1) as usize);
        if net.node_x[nb] > net.node_x[na] { 1 } else { 2 }
    };
    let west_upper = *upper.iter().min_by(|&&x, &&y| mid_of(&a, x).0.total_cmp(&mid_of(&a, y).0)).unwrap();
    let xo_before = (a.edge_oneway(xo), a.w.net.edge_way(xo));
    let lower_before: Vec<(u32, u8, u8)> = lower.iter().map(|&e| (e, a.edge_oneway(e), a.w.net.edge_way(e))).collect();

    let mut reach = a.oneway_reach(&[west_upper]);
    reach.sort_unstable();
    assert_eq!(reach, upper, "oneway_reach names the whole upper leg across the crossover end");

    assert_eq!(a.set_edges_oneway(&[west_upper], &[east_way(&a, west_upper)]), 0, "{}", a.issues());
    for &e in &upper {
        let want = east_way(&a, e);
        assert_eq!(a.edge_oneway(e), want, "upper leg piece {e} set eastbound");
        assert_eq!(a.w.net.edge_way(e), want, "upper leg piece {e} runs eastbound");
    }
    assert_eq!((a.edge_oneway(xo), a.w.net.edge_way(xo)), xo_before, "crossover keeps its way");
    for &(e, ow, w) in &lower_before {
        assert_eq!((a.edge_oneway(e), a.w.net.edge_way(e)), (ow, w), "lower leg piece {e} keeps its way");
    }

    // Use automatic way (0) clears the set way on the whole upper leg.
    assert_eq!(a.set_edges_oneway(&[west_upper], &[0]), 0, "{}", a.issues());
    for &e in &upper {
        assert_eq!(a.edge_oneway(e), 0, "upper leg piece {e} cleared to automatic");
    }
    assert_eq!((a.edge_oneway(xo), a.w.net.edge_way(xo)), xo_before, "crossover still keeps its way");
    for &(e, ow, w) in &lower_before {
        assert_eq!((a.edge_oneway(e), a.w.net.edge_way(e)), (ow, w), "lower leg piece {e} still keeps its way");
    }

    t7750_removing_crossover_keeps_player_directions();
}

fn t7750_removing_crossover_keeps_player_directions() {
    use crate::track::wasm::test_util::{at_node, ends, free, scenes};

    let build = |n: u8| -> (TrackApi, u32, u32, f64, usize, Option<(usize, u8)>) {
        let mut s = scenes::straight(n, 2400.0, &[(200.0, "A"), (2200.0, "B")]);
        if n >= 3 {
            // Make the middle track one-way so the line needs an automatic crossover instead of running both ways on it.
            let e0 = scenes::piece_near(&s.a, 1200.0, 0.0);
            assert_eq!(s.a.set_tracks_way(&[e0], &[1], &[1]), 0, "{}", s.a.issues());
        }
        let l = s.a.new_line_id();
        assert_eq!(
            s.a.set_line_with_trains(l, &[s.stations[0], s.stations[1]], 4, 2, 1, 4, 0xff0000, "L".into()),
            0,
            "{}",
            s.a.issues()
        );
        // Pick the automatic blueprint crossover closest to station A (x = 200).
        let xo = s
            .a
            .w.net.placed_turnbacks
            .iter()
            .map(|&(e, _)| e)
            .filter(|&e| s.a.w.net.edge_ok(e) && !s.a.w.net.edge_built[e as usize])
            .min_by(|&a, &b| {
                let xa = s.a.w.net.node_x[s.a.w.net.end_node(a, 0) as usize];
                let xb = s.a.w.net.node_x[s.a.w.net.end_node(b, 0) as usize];
                (xa - 200.0).abs().total_cmp(&(xb - 200.0).abs())
            })
            .expect("premise: line lays an automatic blueprint crossover near A");
        let n0 = s.a.w.net.end_node(xo, 0);
        let n1 = s.a.w.net.end_node(xo, 1);
        let (sw_west, sw_east) = if s.a.w.net.node_x[n0 as usize] < s.a.w.net.node_x[n1 as usize] {
            (n0, n1)
        } else {
            (n1, n0)
        };
        let west_x = s.a.w.net.node_x[sw_west as usize];
        let east_x = s.a.w.net.node_x[sw_east as usize];
        // Draw a non-crossover spur at sw_west so set_tracks_way stops there and mid stays one-way.
        assert_eq!(
            s.a.add_route(&ends(at_node(&s.a, sw_west), free(west_x + 250.0, 90.0)), &[], 1, false),
            0,
            "{}",
            s.a.issues()
        );
        let outer_x = (200.0 + west_x) * 0.5;
        let mid_x = (west_x + east_x) * 0.5;
        let outer = scenes::piece_near(&s.a, outer_x, 0.0);
        let mid = scenes::piece_near(&s.a, mid_x, 0.0);
        assert_ne!(outer, mid, "premise: outer and mid are distinct pieces");
        let xo_west_end = u32::from(s.a.w.net.end_node(xo, 1) == sw_west);
        let two_slot = s
            .a
            .w
            .net
            .linked_ends(xo << 1 | xo_west_end, 0)
            .into_iter()
            .find_map(|(ce, slot)| ((ce >> 1) == outer).then_some(slot))
            .expect("premise: crossover west end links to outer");
        // Set the linked track on outer to two-way (3); for 3 tracks, also pin another track to its one-way direction.
        let extra = if n >= 3 {
            let mid_ways = s.a.w.net.slot_ways(mid);
            let outer_ways = s.a.w.net.slot_ways(outer);
            assert!(mid_ways.iter().all(|&w| w != 3), "premise: mid starts one-way: {mid_ways:?}");
            let pin_slot = (0..n as usize).find(|&i| i != two_slot && i != 1).unwrap();
            let pin_way = outer_ways[pin_slot];
            assert_eq!(s.a.set_tracks_way(&[outer, outer], &[two_slot as u8, pin_slot as u8], &[3, pin_way]), 0, "{}", s.a.issues());
            Some((pin_slot, pin_way))
        } else {
            assert_eq!(s.a.set_tracks_way(&[outer], &[two_slot as u8], &[3]), 0, "{}", s.a.issues());
            None
        };
        let mid_after = scenes::piece_near(&s.a, mid_x, 0.0);
        assert!(
            s.a.w.net.slot_ways(mid_after).iter().all(|&w| w != 3),
            "premise: mid stays one-way after set_tracks_way on outer: {:?}",
            s.a.w.net.slot_ways(mid_after)
        );
        (s.a, l, xo, outer_x, two_slot, extra)
    };

    for n in [2u8, 3u8] {
        // Without reload.
        {
            let (mut a, l, xo, outer_x, two_slot, extra) = build(n);
            assert_eq!(a.remove_line(l), 0, "{}", a.issues());
            assert!(!a.w.net.edge_ok(xo), "n={n} direct: automatic crossover removed");
            let e = scenes::piece_near(&a, outer_x, 0.0);
            let recs = a.w.net.edge_recs[e as usize].recs();
            assert_eq!(a.w.net.slot_ways(e)[two_slot], 3, "n={n} direct: two-way track stays two-way");
            assert!(recs[two_slot].set, "n={n} direct: two-way track stays player-set");
            if let Some((slot, way)) = extra {
                assert!(recs[slot].set, "n={n} direct: player-set sibling track stays set");
                assert_eq!(a.w.net.slot_ways(e)[slot], way, "n={n} direct: player-set sibling track keeps its way");
            }
        }
        // With save and reload.
        {
            let (a, l, xo, outer_x, two_slot, extra) = build(n);
            let raw = a.save();
            let mut b = TrackApi::new(-73.985, 40.758, true);
            assert!(b.load(&raw), "n={n} reload: save loads");
            assert_eq!(b.remove_line(l), 0, "{}", b.issues());
            assert!(!b.w.net.edge_ok(xo), "n={n} reload: automatic crossover removed");
            let e = scenes::piece_near(&b, outer_x, 0.0);
            let recs = b.w.net.edge_recs[e as usize].recs();
            assert_eq!(b.w.net.slot_ways(e)[two_slot], 3, "n={n} reload: two-way track stays two-way");
            assert!(recs[two_slot].set, "n={n} reload: two-way track stays player-set");
            if let Some((slot, way)) = extra {
                assert!(recs[slot].set, "n={n} reload: player-set sibling track stays set");
                assert_eq!(b.w.net.slot_ways(e)[slot], way, "n={n} reload: player-set sibling track keeps its way");
            }
        }
    }
}

#[test]
fn t7117_set_way_stops_at_a_fork() {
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
    assert_eq!(a.add_route(&ends(at_node(&a, n0), at_node(&a, n1)), &[1500.0, 20.0, 0.0, 0.0], 1, false), 0, "{}", a.issue_text());
    assert_eq!(a.add_route(&ends(at_node(&a, n0), at_node(&a, n1)), &[1500.0, -20.0, 0.0, 0.0], 1, false), 0, "{}", a.issue_text());
    let trunk_w = scenes::piece_near(&a, 750.0, 0.0);
    let top = scenes::piece_near(&a, 1500.0, 20.0);
    let bot = scenes::piece_near(&a, 1500.0, -20.0);
    let trunk_e = scenes::piece_near(&a, 2250.0, 0.0);

    assert_eq!(a.oneway_reach(&[trunk_w]), vec![trunk_w], "reach stops at the fork");
    assert_eq!(a.set_edges_oneway(&[trunk_w], &[2]), 0, "{}", a.issues());
    assert_eq!(a.edge_oneway(trunk_w), 2);
    assert_eq!(a.edge_oneway(top), 0, "top passing-loop leg untouched");
    assert_eq!(a.edge_oneway(bot), 0, "bottom passing-loop leg untouched");
    assert_eq!(a.edge_oneway(trunk_e), 0, "east trunk untouched");
}

#[test]
fn t7176_double_track_way_carries_past_a_crossover_to_a_fork() {
    use crate::track::wasm::test_util::{at_node, draw_xo, edge_at, ends, free, mid_of, node_near};
    let mut a = api();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(3000.0, 0.0)), &[], 2, false), 0, "{}", a.issue_text());
    // Both crossovers of a scissors, on the same two nodes.
    draw_xo(&mut a, 1000.0, 2.0, 1110.0, -2.0);
    let (west_end, east_end) = (node_near(&a, 1000.0, 0.0), node_near(&a, 1110.0, 0.0));
    a.set_route_join(&[1000.0, -2.0, 1110.0, 2.0]);
    assert_eq!(a.add_route(&ends(at_node(&a, west_end), at_node(&a, east_end)), &[], 1, false), 0, "{}", a.issues());
    let xos: Vec<u32> = (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.is_crossover_single(e)).collect();
    let nodes = |e: u32| {
        let mut n = [a.w.net.end_node(e, 0), a.w.net.end_node(e, 1)];
        n.sort_unstable();
        n
    };
    assert!(matches!(xos[..], [x, y] if nodes(x) == nodes(y)), "premise: two crossovers between the same two nodes: {xos:?}");
    let xo = xos[0];
    let host = edge_at(&a, 2000.0);
    a.set_route_join(&[2000.0, -2.0, f64::NAN, f64::NAN]);
    assert_eq!(
        a.add_route(&ends([2.0, host as f64, 2000.0, -2.0, 0.0], free(2300.0, -200.0)), &[], 1, false),
        0,
        "{}",
        a.issues()
    );

    let doubles: Vec<u32> = (0..a.w.net.edge_count() as u32)
        .filter(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 2)
        .collect();
    let mut west: Vec<u32> = doubles.iter().copied().filter(|&e| mid_of(&a, e).0 < 2000.0).collect();
    west.sort_by(|&x, &y| mid_of(&a, x).0.total_cmp(&mid_of(&a, y).0));
    let east: Vec<u32> = doubles.iter().copied().filter(|&e| mid_of(&a, e).0 > 2000.0).collect();
    assert_eq!(west.len(), 3, "premise: double is in three pieces west of the branch: {west:?}");
    assert!(!east.is_empty(), "premise: double continues east of the branch");

    let north_slot = |a: &TrackApi, e: u32| -> u8 {
        let net = &a.w.net;
        let (na, nb) = (net.end_node(e, 0) as usize, net.end_node(e, 1) as usize);
        if net.node_x[nb] > net.node_x[na] { 0 } else { 1 }
    };
    let east_way = |a: &TrackApi, e: u32| -> u8 {
        let net = &a.w.net;
        let (na, nb) = (net.end_node(e, 0) as usize, net.end_node(e, 1) as usize);
        if net.node_x[nb] > net.node_x[na] { 1 } else { 2 }
    };

    let west_first = west[0];
    let mut reach = a.track_way_reach(&[west_first], &[north_slot(&a, west_first)]);
    reach.sort_unstable();
    let mut want_reach = west.clone();
    want_reach.sort_unstable();
    assert_eq!(reach, want_reach, "track_way_reach covers all three double pieces west of the branch");

    let west_before: Vec<(u32, Vec<u8>)> = west.iter().map(|&e| (e, a.w.net.slot_ways(e))).collect();
    let east_before: Vec<(u32, Vec<u8>)> = east.iter().map(|&e| (e, a.w.net.slot_ways(e))).collect();
    let xo_before = (a.edge_oneway(xo), a.w.net.edge_way(xo));

    // Set the north track eastbound (reversing its default westbound way).
    assert_eq!(
        a.set_tracks_way(&[west_first], &[north_slot(&a, west_first)], &[east_way(&a, west_first)]),
        0,
        "{}",
        a.issues()
    );
    for &(e, ref before) in &west_before {
        let ns = north_slot(&a, e) as usize;
        let ss = 1 - ns;
        let after = a.w.net.slot_ways(e);
        assert_eq!(after[ns], east_way(&a, e), "west double piece {e} north track set eastbound");
        assert_eq!(after[ss], before[ss], "west double piece {e} south track unchanged");
    }
    assert_eq!(a.edge_oneway(xo), xo_before.0, "crossover keeps its stored way");
    for &(e, ref before) in &east_before {
        assert_eq!(a.w.net.slot_ways(e), *before, "east double piece {e} untouched");
    }

    // Use automatic way (0) puts the whole stretch back on every piece.
    assert_eq!(a.set_tracks_way(&[west_first], &[north_slot(&a, west_first)], &[0]), 0, "{}", a.issues());
    for &(e, ref before) in &west_before {
        assert_eq!(a.w.net.slot_ways(e), *before, "west double piece {e} restored to automatic");
    }
    assert_eq!((a.edge_oneway(xo), a.w.net.edge_way(xo)), xo_before, "crossover still keeps its way");
    for &(e, ref before) in &east_before {
        assert_eq!(a.w.net.slot_ways(e), *before, "east double piece {e} still untouched");
    }
}

fn t7128_branch_off_middle_is_marked_at_junction_only() {
    use crate::track::wasm::test_util::{ends, free, node_near, scenes};
    let mut a = api();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1000.0, 0.0)), &[], 1, false), 0, "{}", a.issue_text());
    let host = scenes::piece_near(&a, 500.0, 0.0);
    assert_eq!(
        a.add_route(&ends([2.0, host as f64, 500.0, 0.0, 0.0], free(800.0, 120.0)), &[], 1, false),
        0,
        "{}",
        a.issue_text()
    );
    let j = node_near(&a, 500.0, 0.0);
    let branch = scenes::piece_near(&a, 650.0, 60.0);
    let west = scenes::piece_near(&a, 250.0, 0.0);
    let east = scenes::piece_near(&a, 750.0, 0.0);
    let net = &a.w.net;
    let b_end = if net.end_node(branch, 0) == j { 0 } else { 1 };
    assert!(net.edge_recs[branch as usize].is_branch_end(b_end), "branch marked at junction end");
    assert!(!net.edge_recs[branch as usize].is_branch_end(1 - b_end), "branch unmarked at bare end");
    for through in [west, east] {
        assert!(!net.edge_recs[through as usize].is_branch_end(0), "through {through} end 0 unmarked");
        assert!(!net.edge_recs[through as usize].is_branch_end(1), "through {through} end 1 unmarked");
    }

    // Widening a branch to 2 tracks and narrowing back keeps its branch mark.
    let widened = a.w.net.edge_recs[branch as usize].widened(0, 1, &a.w.net, branch);
    assert_eq!(widened.n(), 2);
    assert!(widened.is_branch_end(b_end), "widened branch keeps junction mark");
    assert!(!widened.is_branch_end(1 - b_end), "widened branch keeps bare end unmarked");
    let narrowed = widened.without(&[1], a.w.net.right_hand, a.w.net.side_near(branch));
    assert_eq!(narrowed.n(), 1);
    assert!(narrowed.is_branch_end(b_end), "narrowed branch keeps junction mark");

    // Also on a constructed single track (BlueprintNode host): marked before and after Construct.
    let mut b = api();
    assert_eq!(b.add_route(&ends(free(0.0, 0.0), free(1000.0, 0.0)), &[], 1, false), 0, "{}", b.issue_text());
    let chost = scenes::piece_near(&b, 500.0, 0.0);
    assert_eq!(b.construct(&[chost], &[]), 0, "{}", b.issue_text());
    assert_eq!(
        b.add_route(&ends([2.0, chost as f64, 500.0, 0.0, 0.0], free(800.0, 120.0)), &[], 1, false),
        0,
        "{}",
        b.issue_text()
    );
    let cj = node_near(&b, 500.0, 0.0);
    let cbranch = scenes::piece_near(&b, 650.0, 60.0);
    let cb_end = if b.w.net.end_node(cbranch, 0) == cj { 0 } else { 1 };
    assert!(b.w.net.edge_recs[cbranch as usize].is_branch_end(cb_end), "blueprint branch off constructed host marked");
    assert!(!b.w.net.edge_recs[cbranch as usize].is_branch_end(1 - cb_end), "bare end unmarked");
    assert_eq!(b.construct(&[cbranch], &[]), 0, "{}", b.issue_text());
    let cbranch2 = scenes::piece_near(&b, 650.0, 60.0);
    let cj2 = node_near(&b, 500.0, 0.0);
    let cb_end2 = if b.w.net.end_node(cbranch2, 0) == cj2 { 0 } else { 1 };
    assert!(b.w.net.edge_recs[cbranch2 as usize].is_branch_end(cb_end2), "branch mark survives Construct");
}

fn t7128_branch_from_plain_joint_respects_existing_mark() {
    use crate::track::wasm::test_util::{at_node, ends, free, node_near, scenes};
    // Plain 2-end joint with both ends unmarked: new branch IS marked.
    let mut a = api();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(500.0, 0.0)), &[], 1, false), 0, "{}", a.issue_text());
    let mid = node_near(&a, 500.0, 0.0);
    assert_eq!(a.add_route(&ends(at_node(&a, mid), free(1000.0, 0.0)), &[], 1, false), 0, "{}", a.issue_text());
    assert_eq!(a.add_route(&ends(at_node(&a, mid), free(800.0, 120.0)), &[], 1, false), 0, "{}", a.issue_text());
    let branch = scenes::piece_near(&a, 650.0, 60.0);
    let b_end = if a.w.net.end_node(branch, 0) == mid { 0 } else { 1 };
    assert!(a.w.net.edge_recs[branch as usize].is_branch_end(b_end), "new branch off unmarked plain joint marked");
    assert!(!a.w.net.edge_recs[branch as usize].is_branch_end(1 - b_end), "bare end unmarked");

    // Plain 2-end joint where one end already has a branch mark (e.g. main deleted and re-laid):
    // existing mark is kept and the new stroke is left unmarked so the old branch stays the branch.
    let mut b = api();
    assert_eq!(b.add_route(&ends(free(0.0, 0.0), free(500.0, 0.0)), &[], 1, false), 0, "{}", b.issue_text());
    let mid_b = node_near(&b, 500.0, 0.0);
    assert_eq!(b.add_route(&ends(at_node(&b, mid_b), free(800.0, 120.0)), &[], 1, false), 0, "{}", b.issue_text());
    let old_branch = scenes::piece_near(&b, 650.0, 60.0);
    let ob_end = if b.w.net.end_node(old_branch, 0) == mid_b { 0 } else { 1 };
    b.w.net.edge_recs[old_branch as usize].mark_branch(ob_end, true);
    assert_eq!(b.add_route(&ends(at_node(&b, mid_b), free(1000.0, 0.0)), &[], 1, false), 0, "{}", b.issue_text());
    let relaid = scenes::piece_near(&b, 750.0, 0.0);
    let r_end = if b.w.net.end_node(relaid, 0) == mid_b { 0 } else { 1 };
    assert!(b.w.net.edge_recs[old_branch as usize].is_branch_end(ob_end), "existing branch mark kept");
    assert!(!b.w.net.edge_recs[relaid as usize].is_branch_end(r_end), "re-laid main leg left unmarked");
    assert_eq!(b.undo(), 0);
    assert!(b.w.net.edge_recs[old_branch as usize].is_branch_end(ob_end), "undo keeps prior mark");
}

fn t7128_join_and_reverse_preserve_branch_marks() {
    use crate::track::tracks::Tracks;
    use crate::track::wasm::test_util::{at_node, ends, free, node_near, scenes};
    // Tracks::reversed swaps end 0 and end 1 on both 1-track and 2-track pieces.
    let mut t1 = Tracks::new(1);
    t1.mark_branch(0, true);
    let r1 = t1.reversed();
    assert!(!r1.is_branch_end(0) && r1.is_branch_end(1), "reversed single swaps branch marks");
    let mut t2 = Tracks::new(2);
    t2.mark_branch(1, true);
    let r2 = t2.reversed();
    assert!(r2.is_branch_end(0) && !r2.is_branch_end(1), "reversed double swaps branch marks");

    // Joining two single pieces across a plain joint preserves the outer piece's branch mark
    // even when the outer piece is oriented opposite so `join_edge` calls `reversed()`.
    let mut a = api();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1000.0, 0.0)), &[], 1, false), 0, "{}", a.issue_text());
    let host = scenes::piece_near(&a, 500.0, 0.0);
    // Lay a 2-piece branch: first piece from (500, 0) to (700, 80), second drawn backwards from (900, 160) to (700, 80).
    assert_eq!(
        a.add_route(&ends([2.0, host as f64, 500.0, 0.0, 0.0], free(700.0, 80.0)), &[], 1, false),
        0,
        "{}",
        a.issue_text()
    );
    let j = node_near(&a, 500.0, 0.0);
    let mid = node_near(&a, 700.0, 80.0);
    assert_eq!(a.add_route(&ends(free(900.0, 160.0), at_node(&a, mid)), &[], 1, false), 0, "{}", a.issue_text());
    // Trigger `unjoin_near` on the second piece (oriented opposite to the first) so `join_within` reverses the outer piece.
    let outer = scenes::piece_near(&a, 800.0, 120.0);
    let len = a.w.net.edge_len[outer as usize];
    let (ops, _) = a.w.unjoin_near(outer, len, 500.0).expect("joinable plain joint at mid");
    a.w.apply(Op::Batch(ops)).unwrap();
    let merged = scenes::piece_near(&a, 700.0, 80.0);
    let j_end = if a.w.net.end_node(merged, 0) == j { 0 } else { 1 };
    assert!(a.w.net.edge_recs[merged as usize].is_branch_end(j_end), "merged piece keeps outer branch mark at junction");
    assert!(!a.w.net.edge_recs[merged as usize].is_branch_end(1 - j_end), "merged piece bare end unmarked");
}

fn t7128_branch_marks_round_trip_save_and_load() {
    use crate::track::save::{decode_read, encode_at_level};
    use crate::track::wasm::test_util::{at_node, ends, free, node_near, scenes};
    let mut a = api();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1500.0, 0.0)), &[], 1, false), 0, "{}", a.issue_text());
    let host = scenes::piece_near(&a, 500.0, 0.0);
    assert_eq!(
        a.add_route(&ends([2.0, host as f64, 500.0, 0.0, 0.0], free(800.0, 120.0)), &[], 1, false),
        0,
        "{}",
        a.issue_text()
    );
    let n0 = node_near(&a, 500.0, 0.0);
    let host_e = scenes::piece_near(&a, 1000.0, 0.0);
    assert_eq!(
        a.add_route(&ends(at_node(&a, n0), [2.0, host_e as f64, 1000.0, 0.0, 0.0]), &[750.0, -40.0, 0.0, 0.0], 1, false),
        0,
        "{}",
        a.issue_text()
    );
    let bypass = scenes::piece_near(&a, 750.0, -40.0);
    assert!(a.w.net.edge_recs[bypass as usize].is_branch_end(0) && a.w.net.edge_recs[bypass as usize].is_branch_end(1), "bypass marked at both ends");

    let raw = a.save();
    let (_, unread) = decode_read(&raw).unwrap();
    assert_eq!(unread, 0, "level 17 save decodes with 0 unread");
    let mut b = api();
    assert!(b.load(&raw));
    assert!(!b.w.net.unmarked_branches);
    let marks = |x: &TrackApi| -> Vec<[bool; 2]> {
        (0..x.w.net.edge_count() as u32)
            .filter(|&e| x.w.net.edge_ok(e))
            .map(|e| [x.w.net.edge_recs[e as usize].is_branch_end(0), x.w.net.edge_recs[e as usize].is_branch_end(1)])
            .collect()
    };
    assert_eq!(marks(&b), marks(&a), "branch marks survive save and load");

    // Old body level 16 save: loads with unmarked_branches, marks branches/bypass (not main), never touches TrackRec::way.
    let old = encode_at_level(&a.w.net, 16);
    let ways_before: Vec<u8> = (0..a.w.net.edge_count() as u32)
        .filter(|&e| a.w.net.edge_ok(e))
        .map(|e| a.w.net.edge_recs[e as usize].single_way())
        .collect();
    let mut c = api();
    assert!(c.load(&old));
    assert!(!c.w.net.unmarked_branches);
    let ways_after: Vec<u8> = (0..c.w.net.edge_count() as u32)
        .filter(|&e| c.w.net.edge_ok(e))
        .map(|e| c.w.net.edge_recs[e as usize].single_way())
        .collect();
    assert_eq!(ways_after, ways_before, "old-save branch marking never touches TrackRec::way");
    assert_eq!(marks(&c), marks(&a), "old body level 16 save gets exact matching branch marks on load");

    // Widened 2-track piece also round-trips its stored branch mark at level 17 with 0 unread.
    let branch = scenes::piece_near(&a, 650.0, 60.0);
    let mut d = a.w.net.edge_data(branch).unwrap();
    d.tracks = d.tracks.widened(0, 1, &a.w.net, branch);
    a.w.apply(lay_piece(&a.w.net, branch, d)).unwrap();
    let raw2 = a.save();
    let (_, unread2) = decode_read(&raw2).unwrap();
    assert_eq!(unread2, 0, "widened marked branch decodes with 0 unread");
    let mut b2 = api();
    assert!(b2.load(&raw2));
    assert_eq!(marks(&b2), marks(&a), "widened 2-track branch mark survives save and load");
}

fn t7128_old_save_marks_branch_and_crossover_not_main() {
    use crate::track::save::encode_at_level;
    use crate::track::wasm::test_util::{at_node, ends, free, node_near, scenes};
    // Case A: branch off middle of a single saved at level 16 -> branch is marked, main halves stay unmarked.
    let mut a = api();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1000.0, 0.0)), &[], 1, false), 0, "{}", a.issue_text());
    let host = scenes::piece_near(&a, 500.0, 0.0);
    assert_eq!(
        a.add_route(&ends([2.0, host as f64, 500.0, 0.0, 0.0], free(800.0, 120.0)), &[], 1, false),
        0,
        "{}",
        a.issue_text()
    );
    let old_a = encode_at_level(&a.w.net, 16);
    let mut a2 = api();
    assert!(a2.load(&old_a));
    let j = node_near(&a2, 500.0, 0.0);
    let branch = scenes::piece_near(&a2, 650.0, 60.0);
    let west = scenes::piece_near(&a2, 250.0, 0.0);
    let east = scenes::piece_near(&a2, 750.0, 0.0);
    let b_end = if a2.w.net.end_node(branch, 0) == j { 0 } else { 1 };
    assert!(a2.w.net.edge_recs[branch as usize].is_branch_end(b_end), "old save marks branch leg");
    assert!(!a2.w.net.edge_recs[west as usize].is_branch_end(0) && !a2.w.net.edge_recs[west as usize].is_branch_end(1), "main west unmarked");
    assert!(!a2.w.net.edge_recs[east as usize].is_branch_end(0) && !a2.w.net.edge_recs[east as usize].is_branch_end(1), "main east unmarked");

    // Case B: crossover between two parallel singles (Berlin layout) saved at level 16 -> crossover marked, mains unmarked.
    let mut b = api();
    assert_eq!(b.add_route(&ends(free(0.0, 0.0), free(1000.0, 0.0)), &[], 1, false), 0, "{}", b.issue_text());
    assert_eq!(b.add_route(&ends(free(0.0, -20.0), free(1000.0, -20.0)), &[], 1, false), 0, "{}", b.issue_text());
    let north = scenes::piece_near(&b, 400.0, 0.0);
    let south = scenes::piece_near(&b, 600.0, -20.0);
    assert_eq!(
        b.add_route(&ends([2.0, north as f64, 400.0, 0.0, 0.0], [2.0, south as f64, 600.0, -20.0, 0.0]), &[], 1, false),
        0,
        "{}",
        b.issue_text()
    );
    let old_b = encode_at_level(&b.w.net, 16);
    let mut b2 = api();
    assert!(b2.load(&old_b));
    let xo = scenes::piece_near(&b2, 500.0, -10.0);
    assert!(b2.w.net.crossover_across(xo), "premise: crossover_across holds");
    assert!(b2.w.net.edge_recs[xo as usize].is_branch_end(0) && b2.w.net.edge_recs[xo as usize].is_branch_end(1), "old save marks crossover ends");
    for (x, y) in [(200.0, 0.0), (700.0, 0.0), (300.0, -20.0), (800.0, -20.0)] {
        let m = scenes::piece_near(&b2, x, y);
        assert!(!b2.w.net.edge_recs[m as usize].is_branch_end(0) && !b2.w.net.edge_recs[m as usize].is_branch_end(1), "main single {m} at ({x},{y}) unmarked");
    }

    // Case C: symmetric Y saved at level 16 -> remaining tie marks nothing at the fork.
    let mut y = api();
    assert_eq!(y.add_route(&ends(free(0.0, 0.0), free(400.0, 0.0)), &[], 1, false), 0, "{}", y.issue_text());
    let yn = node_near(&y, 400.0, 0.0);
    assert_eq!(y.add_route(&ends(at_node(&y, yn), free(800.0, 100.0)), &[], 1, false), 0, "{}", y.issue_text());
    assert_eq!(y.add_route(&ends(at_node(&y, yn), free(800.0, -100.0)), &[], 1, false), 0, "{}", y.issue_text());
    let old_y = encode_at_level(&y.w.net, 16);
    let mut y2 = api();
    assert!(y2.load(&old_y));
    for e in 0..y2.w.net.edge_count() as u32 {
        if y2.w.net.edge_ok(e) {
            assert!(!y2.w.net.edge_recs[e as usize].is_branch_end(0) && !y2.w.net.edge_recs[e as usize].is_branch_end(1), "symmetric Y marks nothing");
        }
    }
}

fn t7128_old_fixture_loads_with_branch_marks() {
    let Some((level, raw)) = crate::track::wasm::mend::mend_tests::load_fixture_save("t7112-berlin-day-55.save") else {
        return;
    };
    let mut a = TrackApi::new(13.4, 52.52, true);
    a.set_load_level(level);
    assert!(a.load(&raw), "failed to load fixture");
    assert!(!a.w.net.unmarked_branches);
    let net = &a.w.net;
    let mut marked_junctions = 0usize;
    for n in 0..net.node_count() as u32 {
        if !net.node_ok(n) || net.blueprint_host(n).is_some() {
            continue;
        }
        let p = &net.node_ports[n as usize];
        if p.n < 3 || (0..p.n as usize).any(|j| net.edge_tracks[(p.end[j] >> 1) as usize] != 1) {
            continue;
        }
        let s0 = (0..p.n as usize).filter(|&j| p.side[j] == 0).count();
        let s1 = p.n as usize - s0;
        if !((s0 == 1 && s1 >= 2) || (s1 == 1 && s0 >= 2)) {
            continue;
        }
        let marked = (0..p.n as usize).filter(|&j| net.edge_recs[(p.end[j] >> 1) as usize].is_branch_end((p.end[j] & 1) as usize)).count();
        assert!(marked == 0 || marked == p.n as usize - 2, "node {n}: expected 0 (tie) or {} branch ends marked, got {marked}", p.n as usize - 2);
        if marked > 0 {
            marked_junctions += 1;
        }
        for j in 0..p.n as usize {
            let e = p.end[j] >> 1;
            let w = (p.end[j] & 1) as usize;
            if net.crossover_across(e) && marked > 0 {
                assert!(net.edge_recs[e as usize].is_branch_end(w), "fixture crossover {e} end {w} marked at node {n}");
            }
        }
    }
    assert!(marked_junctions > 0, "fixture has single-track junctions marked on load");
}

fn t7253_sao_paulo_line2_reaches_its_middle_stop() {
    use crate::track::net::{path_dir, path_edge};
    use crate::track::wasm::stubturn_tests::all_ways;
    let Some((level, raw)) = crate::track::wasm::mend::mend_tests::load_fixture_save("t7253-sao-paulo-day-925.save") else {
        return;
    };
    let mut a = TrackApi::new(-46.63, -23.55, true);
    a.set_load_level(level);
    assert!(a.load(&raw), "failed to load t7253-sao-paulo-day-925.save");

    // 1. Premise: E1745 (N1743-N1748) and E1743 (N1743-N1747) are stored one way (2 and 1).
    let net = &a.w.net;
    assert_eq!((net.end_node(1745, 0), net.end_node(1745, 1)), (1743, 1748), "premise: E1745 ends");
    assert_eq!((net.end_node(1743, 0), net.end_node(1743, 1)), (1743, 1747), "premise: E1743 ends");
    assert_eq!(net.oneway_of(1745), 2, "premise: E1745 stored way 2");
    assert_eq!(net.oneway_of(1743), 1, "premise: E1743 stored way 1");
    let (praca_xv, gentileza, teleferico) = (1756, 1769, 1764);
    assert_eq!(net.station_name(praca_xv), "Praça XV", "premise: Praça XV node");
    assert_eq!(net.station_name(gentileza), "Terminal Gentileza", "premise: Terminal Gentileza node");
    assert_eq!(net.station_name(teleferico), "Teleférico da Providência", "premise: Teleférico da Providência node");
    let stops = net.line_stops(17);
    assert_eq!((stops.first().copied(), stops.last().copied()), (Some(praca_xv), Some(gentileza)), "premise: Line 17 ends");

    // 2. One-way branch chords end the automatic runs, leaving E1744 and E1741 two-way.
    assert_eq!(net.edge_way(1744), 0, "E1744 derives two-way");
    assert_eq!(net.edge_way(1741), 0, "E1741 derives two-way");

    // 3. Line 17 reaches Teleferico da Providencia via E1745/E1743 -> E1720 and never reverses mid-run.
    let back = net.back_path(17).expect("Line 17 return path");
    assert!(
        back.windows(2).any(|w| {
            (path_edge(w[0]) == 1745 || path_edge(w[0]) == 1743)
                && path_edge(w[1]) == 1720
                && net.end_node(1720, 1 - path_dir(w[1])) == teleferico
        }),
        "Line 17 back_path passes E1745 or E1743, then E1720, into N1764"
    );
    for (i, w) in back.windows(2).enumerate() {
        if path_edge(w[0]) == path_edge(w[1]) && path_dir(w[0]) != path_dir(w[1]) {
            let rev_node = net.end_node(path_edge(w[0]), 1 - path_dir(w[0]));
            assert!(
                rev_node == praca_xv || rev_node == gentileza,
                "Line 17 reverses mid-run at back[{i}..{}] on piece {} at node {rev_node}",
                i + 1,
                path_edge(w[0])
            );
        }
    }

    // 4. Working out the ways again on a save and reload changes nothing.
    let saved = a.save();
    let mut b = TrackApi::new(-46.63, -23.55, true);
    assert!(b.load(&saved));
    assert_eq!(all_ways(&a), all_ways(&b), "re-saving and reloading keeps identical ways");

    // 5. Toggling E1745 to automatic and back to 2 re-derives E1744 both ways and matches a reload at each step.
    // T-7286: legacy Left/Right joins load as Auto; store the run's two double-track ends (1744.1, 1747.0) as Join::Link so E1744 derives 1 once E1745 is automatic.
    let mut link_ops = vec![];
    for (e, w, away) in [(1744u32, 1usize, false), (1747u32, 0usize, true)] {
        let mut d = a.w.net.edge_data(e).unwrap();
        d.tracks.set_join(w, crate::track::tracks::Join::Link);
        let n = a.w.net.end_node(e, w as u32);
        let eid = d.tracks.recs()[0].end[w];
        let drop_ids: Vec<u32> = a.w.net.linked_ends(e << 1 | w as u32, 0).into_iter().filter_map(|(o, slot)| {
            let (q, qw) = (o >> 1, (o & 1) as usize);
            let sw = a.w.net.slot_ways(q).get(slot).copied().unwrap_or(0);
            (a.w.net.edge_tracks[q as usize] >= 2 && !crate::track::ways::fits_single(away, qw, sw))
                .then(|| a.w.net.edge_recs[q as usize].recs()[slot].end[qw])
        }).collect();
        let conns: Vec<(u32, u32)> = a.w.net.conns_at(n).iter().copied().filter(|&pr| !drop_ids.iter().any(|&oid| pr == (eid.min(oid), eid.max(oid)))).collect();
        link_ops.push(super::test_util::lay_piece(&a.w.net, e, d));
        link_ops.push(Op::Conns { node: n, conns });
    }
    assert_eq!(a.run(Op::Batch(link_ops)), 0, "{}", a.issues());
    assert_eq!(a.w.net.edge_way(1744), 0, "E1744 is still two-way after linking and before toggling E1745");
    assert_eq!(a.set_edges_oneway(&[1745], &[0]), 0, "{}", a.issues());
    assert_eq!(a.w.net.edge_way(1744), 1, "E1744 derives one-way when E1745 is automatic");
    let auto_saved = a.save();
    let mut mid = TrackApi::new(-46.63, -23.55, true);
    assert!(mid.load(&auto_saved));
    assert_eq!(all_ways(&a), all_ways(&mid), "ways after setting E1745 automatic match reload");
    assert_eq!(a.set_edges_oneway(&[1745], &[2]), 0, "{}", a.issues());
    assert_eq!(a.w.net.edge_way(1744), 0, "E1744 is two-way again after toggling E1745");
    let edited = a.save();
    let mut c = TrackApi::new(-46.63, -23.55, true);
    assert!(c.load(&edited));
    assert_eq!(all_ways(&a), all_ways(&c), "ways after edit match reload");
}

/// T-7791: trains going opposite ways have a track each on a passing loop, and nowhere else on single track, a stop on one
/// track included (`run_tracks`, what the timetable chart takes for a place to meet).
#[test]
fn t7791_opposing_trains_have_a_track_each_only_on_the_loop() {
    use crate::track::wasm::test_util::scenes::{piece_near, single_loop, station_named, straight, TEMPLATE_SINGLE};
    // per run, each station's stop node with where the run is there and the tracks it comes and goes on
    let visits = |a: &TrackApi, l: u32| {
        let (d, mut i, mut out) = (a.run_visits(l), 0, vec![]);
        while i < d.len() {
            let to = i + 1 + 5 * d[i] as usize;
            out.push(d[i + 1..to].chunks(5).map(|v| (v[2] as u32, v[0], [v[3], v[4]])).collect::<Vec<_>>());
            i = to;
        }
        out
    };
    // the stations where the two runs have no track in common
    let own = |v: &[Vec<(u32, f64, [f64; 2])>], w: &[Vec<(u32, f64, [f64; 2])>]| -> Vec<u32> {
        v[0].iter().filter(|x| w[1].iter().any(|y| y.0 == x.0 && !y.2.iter().any(|t| x.2.contains(t)))).map(|x| x.0).collect()
    };
    let mut s = single_loop();
    let v = visits(&s.a, s.line);
    let run = &s.a.w.svc.lines[s.line as usize].runs[0];
    assert_eq!(v[0].iter().map(|x| x.0).collect::<Vec<_>>(), [s.west, s.loop_station, s.east]);
    assert_eq!(v[0].iter().map(|x| x.1).collect::<Vec<_>>(), run.stop_s, "where it stands");
    assert_eq!(own(&v, &v), [s.loop_station]);
    let passes = s.a.w.svc.cap.single_passes(&s.a.w.net, &s.a.w.svc.lines);
    let [out, back] = passes[s.line as usize].each_ref().map(|v| v.iter().map(|p| (p.stretch, p.way)).collect::<Vec<_>>());
    assert!(out.len() == 2 && out[0].0 != out[1].0, "a stretch either side of the loop: {out:?}");
    assert_eq!(back, [(out[1].0, 1 - out[1].1), (out[0].0, 1 - out[0].1)], "the other way over the same two");
    // a line that runs past Loop goes through it; one that ends there never reaches East
    let past = s.a.new_line_id();
    assert_eq!(s.a.set_line_with_trains(past, &[s.west, s.east], 2, 1, 1, 0, 0, "Past".into()), 0, "{}", s.a.issues());
    let short = s.a.new_line_id();
    assert_eq!(s.a.set_line_with_trains(short, &[s.west, s.loop_station], 2, 1, 1, 0, 0, "Short".into()), 0, "{}", s.a.issues());
    let (p, q) = (visits(&s.a, past), visits(&s.a, short));
    assert_eq!(p[0].iter().map(|x| x.0).collect::<Vec<_>>(), [s.west, s.loop_station, s.east]);
    assert_eq!(own(&p, &v), [s.loop_station]);
    assert!(q.iter().flatten().all(|x| x.0 != s.east));
    // a line with its stops only, before its trains are worked out, has no visits yet
    let stops = crate::track::service::LineSvc::stored_rail_stops(&s.a.w.net, s.line);
    *s.a.w.svc.lines.make_mut(s.line as usize) = stops;
    assert!(s.a.run_visits(s.line).iter().all(|&n| n == 0.0));

    let mut one = straight(1, 6000.0, &[(300.0, "West"), (5700.0, "East")]);
    let e = piece_near(&one.a, 3000.0, 0.0);
    assert_eq!(one.a.add_station_as(3, e, 3000.0, 0.0, 120, "Mid".into(), TEMPLATE_SINGLE, 1, 3000.0, -10.0), 0, "{}", one.a.issues());
    let l = one.a.new_line_id();
    let stops = [one.stations[0], station_named(&one.a, "Mid"), one.stations[1]];
    assert_eq!(one.a.set_line_with_trains(l, &stops, 2, 1, 1, 0, 0, "L".into()), 0, "{}", one.a.issues());
    assert_eq!(one.a.construct_all(), 0);
    let v = visits(&one.a, l);
    assert!(!one.a.line_broken(l) && v[0].len() == 3 && own(&v, &v).is_empty(), "a stop on one track: {v:?}");
}
