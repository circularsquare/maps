//! T-5415 Stage 1 (`T-5415a`): Option B stub turns (`stubturn.rs`) on one-way double track: built from drawn
//! crossovers, run by the route search and the line check, read by the path readers and capacity.

use crate::track::wasm::test_util::lay_piece;
use super::*;
use crate::track::net::{path_dir, path_edge, path_key, path_part, with_part, Candidate, Candidates, Cycle, CycleRuns, Network, PathEntry, Proposal, TurnCosts};
pub(crate) use crate::track::wasm::test_util::{api_no_auto as api, draw_xo, edge_at};
use crate::track::wasm::test_util::{free, scenes};

pub(crate) fn node_near(a: &TrackApi, x: f64) -> u32 {
    let n = &a.w.net;
    let d = |k: u32| (n.node_x[k as usize] - x).hypot(n.node_y[k as usize]);
    (0..n.node_count() as u32).filter(|&k| n.node_ok(k)).min_by(|&p, &q| d(p).total_cmp(&d(q))).unwrap()
}

/// A straight double (0, 0) to (`len`, 0); its tracks one way each (right-hand: the south one, y -2, eastbound) unless
/// `two_way`.
pub(crate) fn double(len: f64, two_way: bool) -> TrackApi {
    let mut a = scenes::straight(2, len, &[]).a;
    a.set_auto_crossovers(false);
    if two_way {
        let e = edge_at(&a, 1.0);
        assert_eq!(a.set_tracks_way(&[e, e], &[0, 1], &[3, 3]), 0, "{}", a.issues());
    }
    a
}

/// A station across the double at x (an anchor): its node.
pub(crate) fn station(a: &mut TrackApi, x: f64, name: &str) -> u32 {
    let e = edge_at(a, x);
    assert_eq!(a.add_station(3, e, x, 0.0, 120, name.into()), 0, "{}", a.issues());
    node_near(a, x)
}

/// The cheapest cycle out over `stops` and back on existing track.
pub(crate) fn cycle(a: &TrackApi, stops: &[u32]) -> Option<Cycle> {
    let back: Vec<u32> = stops.iter().rev().copied().collect();
    cycle_back(a, stops, &back)
}

/// `cycle` with run 1 over `back` (its travel order), as a line serving a one-way stop on one run only has it.
pub(crate) fn cycle_back(a: &TrackApi, stops: &[u32], back: &[u32]) -> Option<Cycle> {
    let c = CycleRuns { legacy: &[], runs: [stops, back], vias: [&[], &[]], one_way: false, tram: false, line: None, turn_s: TurnCosts { terminus_s: 180.0, dwell_s: 30.0 }, exact: [&[], &[]], lap: Default::default(), no_partway: false };
    a.w.net.route_cycle(&c)
}

/// The cheapest proposed cycle out over `stops` and back with candidate crossovers.
pub(crate) fn propose(a: &TrackApi, stops: &[u32]) -> Option<Proposal> {
    let back: Vec<u32> = stops.iter().rev().copied().collect();
    propose_back(a, stops, &back)
}

/// `propose` with run 1 over `back` (its travel order).
pub(crate) fn propose_back(a: &TrackApi, stops: &[u32], back: &[u32]) -> Option<Proposal> {
    let c = CycleRuns { legacy: &[], runs: [stops, back], vias: [&[], &[]], one_way: false, tram: false, line: None, turn_s: TurnCosts { terminus_s: 180.0, dwell_s: 30.0 }, exact: [&[], &[]], lap: Default::default(), no_partway: false };
    a.w.net.propose_cycle(&c, &mut Candidates::default())
}

/// Every step of the cycle a move, turn or stub turn a train makes, or a crossing of a candidate in `laid` (two entries
/// of that candidate's piece and part, on its two tracks), the cycle closing onto its first entry.
pub(crate) fn continuous(net: &Network, cy: &Cycle, laid: &[Candidate]) -> bool {
    let crosses = |p: PathEntry, q: PathEntry| {
        let keys = [path_key(p), path_key(q)];
        laid.iter().any(|c| [p, q].iter().all(|&x| path_edge(x) == c.piece && path_part(x) == c.part) && (keys == [c.a_key, c.b_key] || keys == [c.b_key, c.a_key]))
    };
    let all: Vec<PathEntry> = cy.runs.iter().flatten().copied().collect();
    !all.is_empty()
        && (1..all.len()).all(|k| net.steps_on_at(&all, k) || crosses(all[k - 1], all[k]))
        && (net.steps_on(*all.last().unwrap(), all[0]) || crosses(*all.last().unwrap(), all[0]))
}

/// A stub turn's wrong-way leg.
pub(crate) fn wrong_way(net: &Network, p: PathEntry) -> bool {
    net.track_of(p).is_none() && net.entry_track(p).is_some()
}

fn all_ways(a: &TrackApi) -> Vec<(u32, Vec<u8>)> {
    let n = &a.w.net;
    (0..n.edge_count() as u32).filter(|&e| n.edge_ok(e)).map(|e| (e, n.slot_ways(e))).collect()
}

/// W at 800 and E at 3000 on a one-way double, each with a crossover drawn on its arrival side (behind the platform as a
/// train reverses): at W from the westbound north track at 1000 to the south one at 1150, at E from the eastbound south
/// track at 2750 to the north one at 2600.
fn arrival_pair() -> (TrackApi, u32, u32) {
    let mut a = double(4000.0, false);
    let (w, es) = (station(&mut a, 800.0, "W"), station(&mut a, 3000.0, "E"));
    draw_xo(&mut a, 1000.0, 2.0, 1150.0, -2.0);
    draw_xo(&mut a, 2750.0, -2.0, 2600.0, 2.0);
    (a, w, es)
}

#[test]
fn t6562_stub_parts_follow_connected_track() {
    use crate::track::scans;
    let (mut a, _, _) = arrival_pair();
    let end = node_near(&a, 4000.0);
    let count = || scans::take_steps().iter().filter(|s| s.name == "stub_part").map(|s| s.count).sum::<u64>();
    assert_ne!(a.w.net.stubs, Default::default());
    count();
    assert_eq!(a.add_route(&[0., 0., 0., 2000., 0., 0., 0., 1500., 2000., 0.], &[], 2, false), 0, "{}", a.issues());
    assert_eq!(count(), 0);
    assert_eq!(a.w.net.stubs, a.w.net.compile_stub_turns());
    assert_eq!(a.add_route(&[1., end as f64, 0., 0., 0., 0., 0., 5500., 0., 0.], &[], 2, false), 0, "{}", a.issues());
    assert!(count() >= 2);
    assert_eq!(a.w.net.stubs, a.w.net.compile_stub_turns());
}

/// Test 1: reversing through the stub behind the terminus platform: no track's way changes, the line is accepted with
/// auto crossovers off, and the cycle's return run stands at its first stop rather than passing it.
#[test]
fn t5415_stub_turn_arrival_side() {
    let (mut a, w, es) = arrival_pair();
    let ways = all_ways(&a);
    assert!(!a.w.net.stub_moves().is_empty(), "both crossovers make stub turns");
    let cy = cycle(&a, &[w, es]).expect("a cycle over the stubs");
    assert!(continuous(&a.w.net, &cy, &[]), "{cy:?}");
    assert!(cy.runs[1].iter().any(|&p| wrong_way(&a.w.net, p)), "run 1 starts back down E's stub");
    assert!(cy.runs[0].iter().any(|&p| wrong_way(&a.w.net, p)), "run 0 starts back down W's stub");
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[w, es], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    assert!(!a.line_broken(l) && a.w.net.check_line(l).is_ok(), "{:?}", a.w.net.check_line(l));
    assert_eq!(all_ways(&a), ways, "no track set two-way");
    // (the line's own return run is still the partner lookup until T-5415b writes the cycle's runs)
    assert_eq!(a.w.net.run_passes(&cy.runs[1], &[0], false), vec![false], "run 1 stops at its first stop, not passes it");
    // T-5852: stub-turn legs are spine rows, so line `l` emits no turn branch rows (bit 16) and I5 holds.
    let lv = a.line_polylines_of(&[l]);
    let n = lv[0] as usize;
    let stride = crate::track::wasm::polylines::LINE_STRIDE;
    let turn = crate::track::wasm::polylines::LINE_TURN;
    assert!((0..n).all(|i| lv[1 + i * stride + 8] as u32 & turn == 0), "stub-turn line has no turn branch rows");
    crate::track::wasm::polylines::polylines_tests::check_i5(&a, "t5415-stub-turn");
}

/// Tests 2 and 10: the crossover 550 m past the platform with a bare tail beyond it: the far flavour (onto the north
/// track against its way, back from the track end), with no crossover laid. Its extra running (about 45 s) beats
/// turning back 1,850 m wrong-way to W's crossover (`slow_s` ~94.5 s, T-6124); with E 850 m from that crossover it would
/// not (~27 s).
#[test]
fn t5415_stub_turn_far_side_tail() {
    let mut a = double(4000.0, false);
    let (w, es) = (station(&mut a, 800.0, "W"), station(&mut a, 3000.0, "E"));
    draw_xo(&mut a, 1000.0, 2.0, 1150.0, -2.0);
    let far = draw_xo(&mut a, 3550.0, -2.0, 3700.0, 2.0);
    let cy = cycle(&a, &[w, es]).expect("a cycle over the far stub");
    assert!(continuous(&a.w.net, &cy, &[]), "{cy:?}");
    assert!(cy.runs[1].iter().any(|&p| path_edge(p) == far), "run 1 turns through the far crossover");
    assert!(cy.runs[1].iter().any(|&p| wrong_way(&a.w.net, p)), "on the tail against its way");
}

/// Test 3: the crossover drawn facing (south at 2600 forward onto the north track at 2750) is used: the train runs on
/// against the north track's way to E and turns there.
#[test]
fn t5415_stub_turn_facing_manual() {
    let mut a = double(4000.0, false);
    let (w, es) = (station(&mut a, 800.0, "W"), station(&mut a, 3000.0, "E"));
    draw_xo(&mut a, 1000.0, 2.0, 1150.0, -2.0);
    let facing = draw_xo(&mut a, 2600.0, -2.0, 2750.0, 2.0);
    let cy = cycle(&a, &[w, es]).expect("a cycle over the facing crossover");
    assert!(cy.runs[0].iter().any(|&p| path_edge(p) == facing), "run 0 takes the facing crossover");
    assert!(continuous(&a.w.net, &cy, &[]));
}

/// Test 4: a line through E to F never runs wrong-way over E's stub: its only wrong-way legs are F's own.
#[test]
fn t5415_no_through_traffic_on_stub() {
    let (mut a, w, _) = arrival_pair();
    let f = station(&mut a, 3800.0, "F");
    draw_xo(&mut a, 3700.0, -2.0, 3550.0, 2.0);
    let cy = cycle(&a, &[w, f]).expect("a cycle W to F");
    let net = &a.w.net;
    assert!(cy.runs.iter().flatten().filter(|&&p| wrong_way(net, p)).all(|&p| {
        let n = net.path_nodes(p).0;
        net.node_x[n as usize] < 1300.0 || net.node_x[n as usize] > 3500.0
    }), "{cy:?}");
}

/// Test 5: two-way double and no crossover (the pink shape): a valid continuous cycle laying nothing, with candidates or
/// without.
#[test]
fn t5415_two_way_unchanged() {
    let mut a = double(4000.0, true);
    let (w, es) = (station(&mut a, 800.0, "W"), station(&mut a, 3000.0, "E"));
    let cy = cycle(&a, &[w, es]).expect("two-way track turns in place");
    assert!(continuous(&a.w.net, &cy, &[]), "plain: {cy:?}");
    let p = propose(&a, &[w, es]).expect("two-way track turns in place");
    assert!(p.laid.is_empty() && continuous(&a.w.net, &p.cycle, &p.laid), "propose: {p:?}");
}

/// Test 6: leftover split nodes from a deleted crossover cut the crossover's host and the stub into pieces; the stub
/// turn is still found through them (inline nodes).
#[test]
fn t5415_split_host_stub() {
    let (mut a, w, es) = arrival_pair();
    for (x0, x1) in [(2640.0, 2700.0), (2850.0, 2900.0)] {
        let tmp = draw_xo(&mut a, x0, 2.0, x1, -2.0);
        assert_eq!(a.delete_edge(tmp), 0, "{}", a.issues());
    }
    let net = &a.w.net;
    let xo = (0..net.edge_count() as u32).find(|&e| net.is_crossover_single(e) && (net.node_x[net.edge_a[e as usize] as usize] - 2600.0).abs() < 200.0).expect("E's crossover");
    assert!(net.crossover(xo).is_some_and(|r| r.chain.len() >= 2), "its host is split: {:?}", net.crossover(xo));
    let cy = cycle(&a, &[w, es]).expect("the stub through inline nodes");
    assert!(cy.runs[1].iter().filter(|&&p| wrong_way(net, p)).count() >= 2, "W's legs cross the split: {cy:?}");
}

/// Test 7: leftover split nodes cut the stretch behind E into pieces each shorter than a crossover's S curve; the
/// candidate turning E is still offered across them (the corridor's room counts, not one piece's).
#[test]
fn t5415_leftover_split_room() {
    let mut a = double(4000.0, false);
    let (w, es) = (station(&mut a, 800.0, "W"), station(&mut a, 3000.0, "E"));
    draw_xo(&mut a, 1000.0, 2.0, 1150.0, -2.0);
    for (x0, x1) in [(2780.0, 2830.0), (2870.0, 2920.0)] {
        let tmp = draw_xo(&mut a, x0, 2.0, x1, -2.0);
        assert_eq!(a.delete_edge(tmp), 0, "{}", a.issues());
    }
    far_reuse_only(&a, w, es);
    let cy = propose(&a, &[w, es]).expect("a candidate across the split");
    let [c] = cy.laid[..] else { panic!("one candidate: {cy:?}") };
    // (it spans only the tightest S, which fits the last piece; how fast an S it lays is the merged corridor's to say)
    assert!(c.s0_dm >= 0 && c.s1_dm as f64 <= a.w.net.edge_len[c.piece as usize] * 10.0 + 1.0, "{c:?}");
}

/// W cut by leftover split nodes into five pieces (four inline nodes between E's crossover at 2750 and E) is still a
/// stub, and capacity holds each of its legs as throat: the throat walk is bounded by length, not by pieces.
#[test]
fn t5415_split_stub_is_throat() {
    use crate::track::throat::section_directed;
    let (mut a, ..) = arrival_pair();
    for (x0, x1) in [(2770.0, 2820.0), (2860.0, 2910.0)] {
        let tmp = draw_xo(&mut a, x0, 2.0, x1, -2.0);
        assert_eq!(a.delete_edge(tmp), 0, "{}", a.issues());
    }
    let net = &a.w.net;
    let mut legs: Vec<u32> = net.stub_moves().iter().flat_map(|&(p, q)| [p, q]).filter(|&p| wrong_way(net, p) && net.node_x[net.path_nodes(p).0 as usize] > 2500.0).filter_map(|p| net.entry_d(p)).collect();
    legs.sort_unstable();
    legs.dedup();
    assert!(legs.len() >= 5, "a leg on each piece: {legs:?}");
    assert!(legs.iter().all(|&d| section_directed(net, d, 3)), "{legs:?}");
}

/// A stub whose middle piece is two-way (the rest one-way) is still a stub: only its one-way pieces are wrong-way legs.
#[test]
fn t5415_stub_two_way_in_part() {
    let (mut a, w, es) = arrival_pair();
    let tmp = draw_xo(&mut a, 2830.0, 2.0, 2880.0, -2.0);
    assert_eq!(a.delete_edge(tmp), 0, "{}", a.issues());
    // (on the piece itself: the player's way tool sets the whole run of track)
    let mid = edge_at(&a, 2855.0);
    let mut d = a.w.net.edge_data(mid).unwrap();
    for s in 0..2 {
        d.tracks.set_slot_way(s, 3, true);
    }
    a.w.apply(lay_piece(&a.w.net, mid, d)).unwrap();
    let net = &a.w.net;
    let ways: Vec<_> = (0..net.edge_count() as u32).filter(|&e| net.edge_ok(e) && net.edge_tracks[e as usize] >= 2).map(|e| (net.node_x[net.edge_a[e as usize] as usize], net.slot_ways(e))).collect();
    assert!(ways.iter().any(|w| w.1 == [3, 3]) && ways.iter().filter(|w| w.0 > 2500.0).any(|w| w.1 != [3, 3]), "only the middle piece two-way: {ways:?}");
    assert!(net.stub_moves().iter().any(|&(p, q)| net.path_nodes(p).1 == es && net.turns_back(p, q)), "the stub turns at E");
    assert!(net.stub_moves().iter().flat_map(|&(p, q)| [p, q]).all(|p| path_edge(p) != mid || !wrong_way(net, p)), "no leg on the two-way piece");
    let cy = cycle(&a, &[w, es]).expect("a cycle over the stub");
    assert!(cy.runs[1].iter().any(|&p| wrong_way(net, p)) && continuous(net, &cy, &[]), "{cy:?}");
}

/// `use_dirs` records the directions used on each key (bit 0 a to b, bit 1 b to a).
#[test]
fn t5415_use_dirs_through() {
    use crate::track::throat::use_dirs;
    // (key, line, run, and the direction in the seg's place)
    let occ = [(5, 0, 0, 0), (5, 0, 1, 1), (7, 0, 0, 0), (7, 0, 1, 1), (7, 1, 0, 0), (9, 2, 0, 0), (9, 3, 0, 1), (11, 4, 0, 1)];
    assert_eq!(use_dirs(&occ, &[5, 7, 9, 11], |o| o.3), vec![3, 3, 3, 2]);
}

/// Test 11: a stub leg's derived entry is its own track's (slot 1 of the double, not the piece's first track), run the
/// way it runs, and its window is that track's.
#[test]
fn t5415_stub_entry_d_slot() {
    let (a, ..) = arrival_pair();
    let net = &a.w.net;
    let legs: Vec<PathEntry> = net.stub_moves().iter().flat_map(|&(p, q)| [p, q]).filter(|&p| wrong_way(net, p)).collect();
    assert!(!legs.is_empty());
    for p in legs {
        let x = net.d_entry(p).expect("a derived entry");
        assert_eq!((Some(x.edge()), x.dir()), (net.entry_d(p), path_dir(p)), "{p:?}");
        assert_eq!(net.d_track(x.edge()), net.entry_track(p).unwrap(), "its own track");
        assert_eq!(net.path_window(p), net.path_window(with_part(net.track_entry(net.entry_track(p).unwrap(), 1 - path_dir(p)), path_part(p))));
        assert_eq!(net.rekeyed(p), None, "test 15: never rekeyed onto its partner");
    }
}

/// Test 12: a stub used both ways is terminal throat (250 m to its crossover), so capacity holds its turns as a
/// terminus, not a single-track section; a one-way track used both ways that is not throat is single track; and a
/// crossover 600 m back still makes a stub (T-5424), whose leg used both ways is single track (past the throat).
#[test]
fn t5415_stub_capacity_single() {
    use crate::track::throat::section_directed;
    for (x, throat) in [(2750.0, true), (2400.0, false)] {
        let mut a = double(4000.0, false);
        station(&mut a, 800.0, "W");
        let es = station(&mut a, 3000.0, "E");
        draw_xo(&mut a, x, -2.0, x - 150.0, 2.0);
        let net = &a.w.net;
        assert!(net.stub_moves().iter().any(|&(p, q)| net.path_nodes(p).1 == es && net.turns_back(p, q)), "{x}");
        let leg = net.stub_moves().iter().map(|m| m.1).find(|&p| wrong_way(net, p) && net.node_x[net.path_nodes(p).0 as usize] > 2000.0).expect("E's leg");
        let d = net.entry_d(leg).unwrap();
        assert!(net.stub_leg_d(d));
        assert_eq!(section_directed(net, d, 3), throat, "{x}: throat only inside THROAT_MAX_M");
        if throat {
            assert!(section_directed(net, d, 0), "a short stub is throat whichever use is known");
        }
        let main = net.entry_d(net.entry_for(edge_at(&a, 1500.0), 0)).unwrap();
        assert!(!net.stub_leg_d(main) && !section_directed(net, main, 3), "one-way main line used both ways is single track");
    }
}

/// Test 13: single track set one way past the double, its crossover at the double's end: no stub runs onto it.
#[test]
fn t5415_no_stub_on_single_track() {
    let mut a = api();
    assert_eq!(a.add_route(&[free(0.0, 0.0), free(2000.0, 0.0)].concat(), &[], 2, false), 0, "{}", a.issues());
    let end = node_near(&a, 2000.0);
    let at = [1.0, end as f64, 2000.0, 0.0, 0.0];
    assert_eq!(a.add_route(&[at, free(4000.0, 0.0)].concat(), &[], 1, false), 0, "{}", a.issues());
    let one = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 1).unwrap();
    assert_eq!(a.set_edge_oneway(one, 1), 0, "{}", a.issues());
    draw_xo(&mut a, 1650.0, -2.0, 1500.0, 2.0);
    let net = &a.w.net;
    assert!(net.stub_moves().iter().all(|&(p, q)| [p, q].iter().all(|&x| net.edge_tracks[path_edge(x) as usize] >= 2 || net.is_crossover_single(path_edge(x)))));
}

/// Test 14: a station between the crossover and the terminus breaks the corridor: the stub turns at that station, never
/// at the terminus beyond it.
#[test]
fn t5415_stub_stops_at_corridor_break() {
    let mut a = double(4000.0, false);
    station(&mut a, 800.0, "W");
    let m = station(&mut a, 2800.0, "M");
    let es = station(&mut a, 3000.0, "E");
    draw_xo(&mut a, 2400.0, -2.0, 2250.0, 2.0);
    let net = &a.w.net;
    let turns_at = |n: u32| net.stub_moves().iter().any(|&(p, q)| net.path_nodes(p).1 == n && net.turns_back(p, q));
    assert!(turns_at(m) && !turns_at(es));
}

/// Section 2.6 of notes/T-5424-T-5426.md: with no turnback near E, existing track turns E only by running back about
/// 1,850 m wrong-way to W's crossover (`slow_s` about 94.5 s at 40 km/h past 450 m, T-6124): the cycle costs at least
/// that on top.
fn far_reuse_only(a: &TrackApi, w: u32, es: u32) {
    let cy = cycle(a, &[w, es]).expect("E turns through W's crossover");
    let net = &a.w.net;
    let run: f64 = cy.runs.iter().flatten().map(|&p| net.entry_time(p)).sum();
    let slow: f64 = net.stub_moves().iter().filter_map(|&(p, q)| net.stub_w(p, q)).filter(|w| w.r == es).map(|w| w.slow_s).fold(0.0, f64::max);
    assert!(slow > 60.0, "E's long stub turn slows past 450 m: {slow}");
    let floor = run + 2.0 * 180.0 + slow;
    assert!(cy.runs.iter().flatten().any(|&p| wrong_way(net, p)) && cy.cost_s >= floor - 1e-6, "{} against {floor}: {cy:?}", cy.cost_s);
}

/// With no turnback near E, the candidate behind E's platform (20 s tie and its S) beats running back to W's crossover
/// and is laid, and once refused (`Candidates::disabled`) it never is.
#[test]
fn t5415_candidates_disabled_are_not_laid() {
    let mut a = double(4000.0, false);
    let (w, es) = (station(&mut a, 800.0, "W"), station(&mut a, 3000.0, "E"));
    draw_xo(&mut a, 1000.0, 2.0, 1150.0, -2.0);
    far_reuse_only(&a, w, es);
    let cy = propose(&a, &[w, es]).expect("a candidate at E");
    assert_eq!(cy.laid.len(), 1, "{cy:?}");
    let back: Vec<u32> = vec![es, w];
    let c = CycleRuns { legacy: &[], runs: [&[w, es], &back], vias: [&[], &[]], one_way: false, tram: false, line: None, turn_s: TurnCosts { terminus_s: 180.0, dwell_s: 30.0 }, exact: [&[], &[]], lap: Default::default(), no_partway: false };
    let mut off = Candidates { disabled: cy.laid.clone(), ..Candidates::default() };
    let again = a.w.net.propose_cycle(&c, &mut off);
    assert!(again.is_none_or(|x| !x.laid.contains(&cy.laid[0])));
}

/// T-5800: a short turnback beside a through line counts in the station's Turning resource (owners only), with
/// `CROSS_TURN_S` once per turn where it stands on another line's platform track, and no single-track section on its
/// short stub leg. With a Terminal: 120 + 25 = 145 s (24.8 tph); without: 240 + 25 = 265 s (13.6 tph); with the
/// through line gone: 240 s (15 tph).
#[test]
fn t5800_short_turn_beside_through_line() {
    use crate::track::capacity::{self, ResKind};
    use crate::track::params::{CROSS_TURN_S, HIGH, TERMINUS_MARGIN_S};
    use crate::track::upgrades::{pooled_turn_s, TERMINAL};
    use crate::track::wasm::test_util::scenes::double_line;

    let mut s = double_line();
    let t = s.a.new_line_id();
    assert_eq!(s.a.set_line_with_trains(t, &[s.west, s.mid], 4, 2, 1, 30.0, 180.0, 0, 0, "T".into()), 0, "{}", s.a.issues());
    s.a.finalize_line_crossovers(t);
    s.a.w.settle_owed();
    assert!(!s.a.line_broken(t) && !s.a.line_broken(s.line));

    // Premise: T stub-turns at Mid over a one-way track that L runs through its own way.
    let net = &s.a.w.net;
    assert!(net.stub_moves().iter().any(|&(p, q)| net.path_nodes(p).1 == s.mid && net.turns_back(p, q)), "stub turn at Mid");
    let t_runs = &s.a.w.svc.lines[t as usize].runs;
    let l_runs = &s.a.w.svc.lines[s.line as usize].runs;
    let wrong_leg = t_runs.iter().flat_map(|r| r.segs.iter().copied()).find(|&p| !net.d_way_ok(p)).expect("T has a wrong-way stub leg");
    assert!(l_runs.iter().flat_map(|r| r.segs.iter().copied()).any(|p| p.edge() == wrong_leg.edge() && net.d_way_ok(p)), "L uses the stub leg its own way");

    let check = |w: &crate::track::world::TrackWorld, want_occ: f64, l_present: bool, label: &str| {
        let cap = &w.svc.cap;
        assert!(!cap.res.iter().enumerate().any(|(r, _)| cap.wire_kind(r) == 1 && cap.users_of(r).iter().any(|u| u.line == t)), "{label}: no single-track section for T");
        assert!(!cap.res.iter().enumerate().any(|(r, res)| res.kind == ResKind::Section && cap.users_of(r).iter().filter(|u| u.line == t).count() > 1), "{label}: no section holds T twice");
        if l_present {
            let stub_e = w.net.d_piece(wrong_leg.edge());
            let shared = (0..cap.res.len()).find(|&r| matches!(cap.wire_kind(r), 7 | 12) && cap.res[r].kind == ResKind::Section && cap.track_edges(&w.net, r).contains(&stub_e));
            if label == "plain beside L" {
                assert!(shared.is_some(), "{label}: T's arrival leg must join L's shared approach section");
            }
            if let Some(sr) = shared {
                let su = cap.users_of(sr);
                assert_eq!(su.iter().filter(|u| u.line == t).count(), 1, "{label}: T once on shared approach: {su:?}");
                assert_eq!(su.iter().filter(|u| u.line == s.line).count(), 1, "{label}: L once on shared approach: {su:?}");
            }
        }
        let r = cap.res.iter().position(|r| r.node == s.mid && r.kind == ResKind::Terminus).expect("Terminus at Mid");
        let users = cap.users_of(r);
        assert_eq!(users.len(), 1, "{label}: owners only: {users:?}");
        assert!(users[0].owner && users[0].line == t, "{label}: {users:?}");
        assert!((users[0].occ - want_occ).abs() < 1e-9, "{label}: occ {} != {want_occ}", users[0].occ);
        assert_eq!(cap.cross_turn(r), l_present, "{label}: cross_turn");
        let mut tph_t_only = w.net.line_tph.clone();
        if l_present {
            tph_t_only[s.line as usize] = [0.0; crate::track::params::SLOTS];
        }
        let (t_lim, t_res) = cap.line_limits_at(&w.net, &tph_t_only, false)[t as usize][HIGH];
        assert!(t_res == r as u32 || cap.res[t_res as usize].kind == ResKind::Terminus, "{label}: a Terminus sets T's limit with L light ({t_lim} at {t_res} vs {r})");
        assert!((t_lim - 3600.0 / want_occ).abs() < 1e-9, "{label}: T limit {t_lim}");
        if l_present {
            assert_ne!(cap.line_limits_lone(&w.net, false)[s.line as usize][HIGH].1, r as u32, "{label}: L is not limited by T's turn");
        }
        let fresh = capacity::build(&w.net, &w.svc.lines);
        let fr = fresh.res.iter().position(|r| r.node == s.mid && r.kind == ResKind::Terminus).unwrap();
        assert_eq!(fresh.users_of(fr).len(), 1, "{label}: global parity");
        assert!((fresh.users_of(fr)[0].occ - want_occ).abs() < 1e-9, "{label}: global occ parity");
        assert_eq!(fresh.cross_turn(fr), l_present, "{label}: global cross_turn parity");
    };

    check(&s.a.w, pooled_turn_s(180.0, TERMINUS_MARGIN_S, 1.0) + CROSS_TURN_S, true, "plain beside L");

    assert_eq!(s.a.set_station_upgrade(&[s.mid], TERMINAL, true), 0, "{}", s.a.issues());
    s.a.w.settle_owed();
    check(&s.a.w, pooled_turn_s(180.0, TERMINUS_MARGIN_S, 2.0) + CROSS_TURN_S, true, "Terminal beside L");

    assert_eq!(s.a.set_station_upgrade(&[s.mid], TERMINAL, false), 0, "{}", s.a.issues());
    assert_eq!(s.a.remove_line(s.line), 0, "{}", s.a.issues());
    s.a.w.settle_owed();
    check(&s.a.w, pooled_turn_s(180.0, TERMINUS_MARGIN_S, 1.0), false, "plain after L deleted");

    s.a.w.undo().unwrap().unwrap();
    s.a.w.settle_owed();
    check(&s.a.w, pooled_turn_s(180.0, TERMINUS_MARGIN_S, 1.0) + CROSS_TURN_S, true, "plain after L restored");
}

/// T-6018: Exact mode accepts a platform reached by a far-flavour stub turn's wrong-way arrival.
#[test]
fn t6018_exact_line_keeps_a_stub_turn_platform() {
    let mut a = double(4000.0, false);
    let (w, es) = (station(&mut a, 800.0, "W"), station(&mut a, 3000.0, "E"));
    draw_xo(&mut a, 1000.0, 2.0, 1150.0, -2.0);
    draw_xo(&mut a, 2600.0, -2.0, 2750.0, 2.0);
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[w, es], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    let e_stop = a.w.net.line_runs(l)[0].iter().find(|s| s.node == es).expect("run 0 stops at E");
    let (side, place) = (e_stop.side, e_stop.place.expect("run 0's stop at E has a place"));
    assert!(!a.w.net.side_places(es, side).contains(&place), "stub arrival place {place} must not be in side_places(E, {side}): {:?}", a.w.net.side_places(es, side));
    assert!(a.w.net.reachable_places(es, side).contains(&place), "stub arrival place {place} must be in reachable_places(E, {side}): {:?}", a.w.net.reachable_places(es, side));
    assert_eq!(a.set_line_exact(l, true), 0, "{}", a.issues());
    assert!(!a.line_broken(l) && a.w.net.check_line(l).is_ok(), "{:?}", a.w.net.check_line(l));
    let pinned = a.w.net.line_runs(l)[0].iter().find(|s| s.node == es).expect("pinned stop at E");
    assert!(pinned.is_pinned() && pinned.side == side && pinned.place == Some(place), "pinned stop at E kept place: {pinned:?}");
}

/// T-6018: an arrival-flavour stub turn arrives on an own-way track, so `reachable_places` equals `side_places`.
#[test]
fn t6018_arrival_stub_does_not_widen_reachable_places() {
    let (a, w, es) = arrival_pair();
    for st in [w, es] {
        for side in 0..2 {
            assert_eq!(a.w.net.reachable_places(st, side), a.w.net.side_places(st, side), "station {st} side {side}");
        }
    }
}

/// T-6018: removing another platform at a station where an exact line is pinned to a stub-turn arrival platform keeps
/// that pinned stop (`adjust_lines_for_platform_change` checks `reachable_places`, not `side_places`).
#[test]
fn t6018_platform_edit_keeps_stub_turn_pinned_stop() {
    let mut a = double(4000.0, false);
    let (w, es) = (station(&mut a, 800.0, "W"), station(&mut a, 3000.0, "E"));
    draw_xo(&mut a, 1000.0, 2.0, 1150.0, -2.0);
    draw_xo(&mut a, 2600.0, -2.0, 2750.0, 2.0);
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[w, es], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    assert_eq!(a.set_line_exact(l, true), 0, "{}", a.issues());
    let pinned = a.w.net.line_runs(l)[0].iter().find(|s| s.node == es).expect("pinned stop at E");
    let (side, place) = (pinned.side, pinned.place.expect("pinned place at E"));
    let other_plat = a.w.net.node_platforms(es)
        .find(|(_, p)| p.at().map(|at| at.place()) != Some(place))
        .expect("E has a second platform on the own-way track")
        .0;
    assert_eq!(a.set_platform_edges(es, other_plat.0, 0.0, 0, 0), 0, "{}", a.issues());
    assert!(a.w.net.side_places(es, side).is_empty(), "own-way platform removed");
    assert!(a.w.net.reachable_places(es, side).contains(&place), "stub-turn platform still reachable");
    assert!(!a.line_broken(l) && a.w.net.check_line(l).is_ok(), "{:?}", a.w.net.check_line(l));
    let kept = a.w.net.line_runs(l)[0].iter().find(|s| s.node == es).expect("stop at E kept after platform edit");
    assert!(kept.is_pinned() && kept.side == side && kept.place == Some(place), "pinned stop at E kept: {kept:?}");
}

/// T-6141: two-way crossovers on a one-way double (both trailing and facing) show no unusable badge.
#[test]
fn t6141_crossovers_show_no_unusable_badge() {
    let (a, _, _) = arrival_pair();
    let net = &a.w.net;
    let xos: Vec<u32> = (0..net.edge_count() as u32)
        .filter(|&e| net.edge_ok(e) && net.edge_tracks[e as usize] == 1)
        .collect();
    assert_eq!(xos.len(), 2, "arrival_pair has two drawn crossovers: {xos:?}");
    for e in xos {
        assert_eq!(net.slot_ways(e), vec![3], "trailing crossover {e} is two-way");
    }
    let badged: Vec<(u32, u8)> = (0..net.node_count() as u32)
        .filter(|&n| net.node_ok(n))
        .filter_map(|n| {
            let u = net.node_unusable(n);
            (u != 0).then_some((n, u))
        })
        .collect();
    assert!(badged.is_empty(), "arrival_pair has unusable badges: {badged:?}");

    let mut b = double(4000.0, false);
    station(&mut b, 800.0, "W");
    station(&mut b, 3000.0, "E");
    let trail = draw_xo(&mut b, 1000.0, 2.0, 1150.0, -2.0);
    let facing = draw_xo(&mut b, 2600.0, -2.0, 2750.0, 2.0);
    assert_eq!(b.w.net.slot_ways(trail), vec![3], "trailing crossover {trail} is two-way");
    assert_eq!(b.w.net.slot_ways(facing), vec![3], "facing crossover {facing} is two-way");
    let badged: Vec<(u32, u8)> = (0..b.w.net.node_count() as u32)
        .filter(|&n| b.w.net.node_ok(n))
        .filter_map(|n| {
            let u = b.w.net.node_unusable(n);
            (u != 0).then_some((n, u))
        })
        .collect();
    assert!(badged.is_empty(), "facing crossover shape has unusable badges: {badged:?}");
}

/// T-6141: a crossover set one way in the direction trains reverse over it (trailing or facing) gets no unusable badge,
/// because a stub turn starts or ends on its reversing end.
#[test]
fn t6141_one_way_crossover_used_by_stub_turn_shows_no_badge() {
    let mut a = double(4000.0, false);
    station(&mut a, 800.0, "W");
    station(&mut a, 3000.0, "E");
    let trail = draw_xo(&mut a, 1000.0, 2.0, 1150.0, -2.0);
    let facing = draw_xo(&mut a, 2600.0, -2.0, 2750.0, 2.0);
    // Both crossovers run a -> b (way 1) in the direction trains reverse over them.
    assert_eq!(a.set_tracks_way(&[trail, facing], &[0, 0], &[1, 1]), 0, "{}", a.issues());
    assert_eq!(a.w.net.slot_ways(trail), vec![1]);
    assert_eq!(a.w.net.slot_ways(facing), vec![1]);
    let badged: Vec<(u32, u8)> = (0..a.w.net.node_count() as u32)
        .filter(|&n| a.w.net.node_ok(n))
        .filter_map(|n| {
            let u = a.w.net.node_unusable(n);
            (u != 0).then_some((n, u))
        })
        .collect();
    assert!(badged.is_empty(), "one-way crossovers used by stub turns show unusable badges: {badged:?}");
}

/// T-6251 (was T-6141): a crossover set one way so trains can still shunt past its switch over a wrong-way first leg
/// (`shunt_out` at `trail_b`, `shunt_in` at `facing_a`) shows no unusable badge (R58).
#[test]
fn t6141_one_way_crossover_used_by_shunt_shows_no_badge() {
    use crate::track::net::entry;

    let mut a = double(4000.0, false);
    station(&mut a, 800.0, "W");
    station(&mut a, 3000.0, "E");
    let trail = draw_xo(&mut a, 1000.0, 2.0, 1150.0, -2.0);
    let facing = draw_xo(&mut a, 2600.0, -2.0, 2750.0, 2.0);
    // Flip both crossovers to b -> a (way 2): stub turns drop out, but shunt wrong-way legs still use both ends.
    assert_eq!(a.set_tracks_way(&[trail, facing], &[0, 0], &[2, 2]), 0, "{}", a.issues());
    assert_eq!(a.w.net.slot_ways(trail), vec![2]);
    assert_eq!(a.w.net.slot_ways(facing), vec![2]);
    let trail_b = a.w.net.edge_b[trail as usize];
    let facing_a = a.w.net.edge_a[facing as usize];
    let net = &a.w.net;
    let trail_out = with_part(entry(trail, net.edge_recs[trail as usize].recs()[0].key, 1), net.enter_part(trail, 1));
    assert!(
        net.node_compiled(trail_b).ends.iter().any(|y| net.stub_shunt_out_ok(net.end_entry(trail_b, y, false), trail_out)),
        "reversed trailing crossover end is in shunt_out",
    );
    let facing_in = with_part(entry(facing, net.edge_recs[facing as usize].recs()[0].key, 1), net.enter_part(facing, 0));
    assert!(
        net.node_compiled(facing_a).ends.iter().any(|y| net.stub_shunt_in_ok(facing_in, net.end_entry(facing_a, y, true))),
        "reversed facing crossover end is in shunt_in",
    );
    assert_eq!(net.node_unusable(trail_b), 0, "trailing crossover end used by shunt_out shows no badge");
    assert_eq!(net.node_unusable(facing_a), 0, "facing crossover end used by shunt_in shows no badge");
}
