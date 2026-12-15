//! T-3021: turning a line's end round a loop of track (`stop_tiers` tiers 7 and 8, `turn_end`,
//! `open_loop`).

use super::*;
use crate::track::tests::{edge, node, station, terminals_at_dead_ends, world};
use crate::track::wasm::test_util::scenes::{self, TeardropShape, TeardropTail, TEMPLATE_SIDE};

fn api(w: TrackWorld) -> TrackApi {
    let mut a = crate::track::wasm::test_util::api_rich();
    a.w = w;
    a
}

/// `scenes::teardrop` in `shape` (a stem First - Mid - junction and a turning loop through K, faster than a 180 s
/// turnaround), auto crossovers off, with B (1500, 120 m) placed between First and Mid by the station tool, built.
pub(super) fn teardrop_with(shape: TeardropShape) -> (TeardropTail, u32) {
    let mut s = scenes::teardrop(shape);
    let e = scenes::piece_near(&s.a, 1500.0, 0.0);
    assert_eq!(s.a.add_station_as(3, e, 1500.0, 0.0, 120, "B".into(), TEMPLATE_SIDE, 2, 1500.0, 0.0), 0, "{}", s.a.issues());
    assert_eq!(s.a.construct_all(), 0, "{}", s.a.issues());
    s.a.set_auto_crossovers(false);
    let b = scenes::station_named(&s.a, "B");
    (s, b)
}

/// The turn tests' teardrop: Mid 500 m short of the junction and a loop about 3.5 km round, so turning round it beats
/// a 180 s turnaround at Mid.
fn compact() -> TeardropShape {
    TeardropShape { stem_len: 2500.0, loop_scale: 0.5, ..TeardropShape::default() }
}

/// `teardrop_with` the compact loop.
pub(super) fn teardrop() -> (TeardropTail, u32) {
    teardrop_with(compact())
}

/// A stem A - B - M - J along x on two-way raw track, a compact turning loop at J through K (~3.5 km round), and the
/// same loop mirrored at Jw past A, with no station on it. Kept raw (T-5806): on `scenes::teardrop` with a mirrored
/// loop past First, First is not offered the turn: the lap round that loop costs less, but the open line reverses at
/// K (on the turnback the line tool lays there), so the lap closes at K with a partway reversal.
pub(super) fn teardrop_west() -> (TrackWorld, [u32; 5]) {
    let mut w = world();
    let a = node(&mut w, -4000.0, 0.0, 0);
    let b = node(&mut w, -2000.0, 0.0, 0);
    let m = node(&mut w, 0.0, 0.0, 0);
    let j = node(&mut w, 500.0, 0.0, 0);
    let k = node(&mut w, 1000.0, 375.0, 0);
    edge(&mut w, a, b, &[], 0).unwrap();
    edge(&mut w, b, m, &[], 0).unwrap();
    edge(&mut w, m, j, &[], 0).unwrap();
    edge(&mut w, j, k, &[(600.0, 0.0)], 0).unwrap();
    edge(&mut w, k, j, &[(1400.0, 750.0), (1750.0, -375.0), (700.0, 0.0)], 0).unwrap();
    let jw = node(&mut w, -4250.0, 0.0, 0);
    let x = node(&mut w, -4500.0, 180.0, 0);
    edge(&mut w, jw, a, &[], 0).unwrap();
    edge(&mut w, jw, x, &[(-4300.0, 0.0)], 0).unwrap();
    edge(&mut w, x, jw, &[(-4700.0, 360.0), (-4875.0, -180.0), (-4350.0, 0.0)], 0).unwrap();
    for n in [a, b, m, k] {
        station(&mut w, n, 200);
    }
    terminals_at_dead_ends(&mut w);
    (w, [a, b, m, j, k])
}

pub(super) fn tier_of(a: &TrackApi, line: u32, n: u32) -> u8 {
    a.stop_tiers(line).chunks_exact(3).find(|c| c[0] == n as f64).map_or(99, |c| c[1] as u8)
}

#[test]
fn a_loop_at_the_end_turns_the_line_both_ways_round_it() {
    let (s, b) = teardrop();
    let (mut a, a0, m, k) = (s.a, s.first, s.mid, s.k);
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &[a0, b, m, k], 2, 2, 2, 30.0, 240.0, 0, 0, "L".into()), 0, "{}", a.issues());
    if a.blueprint_cost() > 0.0 {
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
    }
    // the stop before the branch offers it; the first stop no longer offers a balloon back past B
    // and M (a closing that turns back at A)
    assert_eq!(tier_of(&a, id, m), 7);
    assert_eq!(tier_of(&a, id, a0), 0);
    assert_eq!((tier_of(&a, id, b), tier_of(&a, id, k)), (0, 0));
    let trip_sum = |a: &TrackApi| {
        let ls = &a.w.svc.lines[id as usize];
        (0..ls.live_runs()).map(|r| ls.trip_len(&a.w.net, id, r, 0)).sum::<f64>()
    };
    let before = trip_sum(&a);
    assert_eq!(a.turn_end(id, m), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_stops(id), &[a0, b, m, k, m, b, a0]);
    assert_eq!((a.line_loop(id), a.line_one_way(id)), (2, false));
    assert!(a.line_reversals(id).is_empty());
    let ls = &a.w.svc.lines[id as usize];
    let lap = trip_sum(&a) / ls.live_runs() as f64;
    assert!(lap <= before, "{lap} against {before}");
    let cap = &a.w.svc.cap;
    let runs: Vec<u8> = (0..cap.res.len()).flat_map(|r| cap.users_of(r)).filter(|u| u.line == id).map(|u| u.run).collect();
    assert!(runs.contains(&0) && runs.contains(&1), "{runs:?}");
    // the same stop now opens it again; the first stop's marker opens it the same way
    assert_eq!(tier_of(&a, id, m), 8);
    assert_eq!(tier_of(&a, id, a0), 6);
    assert_ne!(a.turn_end(id, b), 0, "no turn at B");
    // undo, redo, and opening it
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!((a.w.net.line_stops(id), a.line_one_way(id)), (&[a0, b, m, k][..], false));
    assert_eq!(a.redo(), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_stops(id), &[a0, b, m, k, m, b, a0]);
    assert_eq!(a.open_loop(id), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_stops(id), &[a0, b, m, k]);
    assert_eq!(a.line_loop(id), 0);
}

#[test]
fn a_new_stop_on_a_turned_stem_is_served_both_ways() {
    let (s, b) = teardrop();
    let (mut a, a0, m, k) = (s.a, s.first, s.mid, s.k);
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &[a0, m, k], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    assert_eq!(a.turn_end(id, m), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_stops(id), &[a0, m, k, m, a0]);
    // B, on the stem, goes in on both passes
    assert_eq!(a.add_stop(id, b), 0, "{}", a.issues());
    assert_eq!(a.line_stops(id), vec![a0, b, m, k, m, b, a0]);
    assert_ne!(a.add_stop(id, b), 0, "B is a stop already");
    // K, on the loop, is passed once: taken out and put back, it is one visit; M, stopped at once
    // while the loop had no stop (T-3122: twice in a row is once), is a stop on both passes again
    assert_eq!(a.set_stops(id, &[a0, b, m, b, a0]), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_stops(id), &[a0, b, m, b, a0]);
    assert_eq!(a.add_stop(id, k), 0, "{}", a.issues());
    assert_eq!(a.line_stops(id), vec![a0, b, m, k, m, b, a0]);
}

#[test]
fn a_loop_past_the_end_stop_turns_at_the_end_stop() {
    use crate::track::net::{path_edge, CycleInput, CycleRuns, LapMode, LoopKind, TurnCosts};
    // T-6027: reversing at M costs the line's turnaround minus dwell (150 s), so the 5.3 km loop past M beats
    // reversing at M: M offers Turn around loop (tier 7) and `turn_end(id, m)` succeeds.
    let (s, b) = teardrop();
    let (mut a, a0, m) = (s.a, s.first, s.mid);
    a.set_auto_crossovers(true);
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &[a0, b, m], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    if a.blueprint_cost() > 0.0 {
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
    }
    let net = &a.w.net;
    let turn_stops = vec![a0, b, m, b, a0];
    let mut d = net.line_data(id).unwrap();
    d.stops = turn_stops.clone();
    d.runs = crate::track::runs::autofill(net, &d.runs, &turn_stops, true, None);
    d.one_way = true;
    d.loop_kind = LoopKind::Balloon;
    d.back = None;
    let around = net
        .route_cycle(&CycleRuns { legacy: &[],
            runs: [&turn_stops, &[]],
            vias: [&[], &[]],
            one_way: true,
            tram: false,
            line: Some(id),
            turn_s: TurnCosts { terminus_s: d.turnaround_s as f64, dwell_s: d.dwell_s as f64 },
            exact: [&[], &[]],
            lap: LapMode::Balloon,
            no_partway: true,
        })
        .expect("no-partway balloon lap around the loop");
    assert!(
        around.runs[0].iter().any(|&p| [s.loop_out, s.loop_back].contains(&path_edge(p))),
        "no-partway lap goes around the loop"
    );
    let around_cost = around.cost_s;
    let rev_runs = CycleInput::route(net, id, &d).expect("turned balloon routes");
    assert!(
        rev_runs[0].iter().any(|&p| [s.loop_out, s.loop_back].contains(&path_edge(p))),
        "cheapest turned lap goes around the loop: {:?}",
        rev_runs[0]
    );
    // Compare with a lap forced to reverse at M (same route as the open line's out+back with M's partway turnaround).
    let open = a.w.net.line_data(id).unwrap();
    let rev_lap: Vec<PathEntry> = open.path.iter().chain(&open.back.as_ref().unwrap().path).copied().collect();
    let inp = CycleInput::of(net, id, &d, true).unwrap();
    let rev_cost = net.cycle_cost(&inp.runs(), &[rev_lap, vec![]]).unwrap();
    eprintln!("T-6027 turn_tests lap costs: reverse_at_M={rev_cost:.2}s, around_loop={around_cost:.2}s");
    assert!(around_cost < rev_cost, "going around the loop ({around_cost:.2}s) beats reversing at M ({rev_cost:.2}s)");
    assert_eq!(tier_of(&a, id, m), 7, "M offers Turn around loop where going around the loop beats reversing at M");
    assert_eq!(a.turn_end(id, m), 0, "{}", a.issues());
}

#[test]
fn a_long_loop_is_not_offered() {
    // `long_balloon`'s loop is about 40 km: reversing at K is far quicker. (Kept raw, T-5806: K stands by the junction
    // here; `scenes::teardrop` puts K halfway round its loop, where reversing costs as much as going round.)
    let mut w = world();
    let a0 = node(&mut w, -3000.0, 0.0, 0);
    let m = node(&mut w, 0.0, 0.0, 0);
    let j = node(&mut w, 3000.0, 0.0, 0);
    let k = node(&mut w, 5000.0, 1500.0, 0);
    edge(&mut w, a0, m, &[], 0).unwrap();
    edge(&mut w, m, j, &[], 0).unwrap();
    edge(&mut w, j, k, &[(3400.0, 0.0)], 0).unwrap();
    edge(&mut w, k, j, &[(13000.0, 9000.0), (16000.0, -6000.0), (3800.0, 0.0)], 0).unwrap();
    for n in [a0, m, k] {
        station(&mut w, n, 200);
    }
    let mut a = api(w);
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &[a0, m, k], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    assert_eq!(tier_of(&a, id, m), 0);
    assert_ne!(a.turn_end(id, m), 0);
}

fn open_between_loops() -> (TrackApi, u32, [u32; 3]) {
    let (w, [a0, b, m, _, k]) = teardrop_west();
    let mut a = api(w);
    a.set_auto_crossovers(true);
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &[a0, b, m, k], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    if a.blueprint_cost() > 0.0 {
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
    }
    (a, id, [a0, b, m])
}

#[test]
fn t6677_second_turn_keeps_one_way() {
    let (mut a, id, [_, b, m]) = open_between_loops();
    assert_eq!(a.turn_end(id, m), 0, "{}", a.issues());
    assert_eq!(a.set_line_one_way(id, true), 0, "{}", a.issues());
    assert_eq!(a.turn_end(id, b), 0, "{}", a.issues());
    assert!(a.line_one_way(id) && a.w.net.line_back[id as usize].is_none());
}

#[test]
fn both_ends_turn() {
    let (mut a, id, [a0, b, m]) = open_between_loops();
    // the west loop is past A, so A is the stop before it; the east one's is M
    assert_eq!((tier_of(&a, id, m), tier_of(&a, id, a0)), (7, 7));
    assert_eq!(a.turn_end(id, m), 0, "{}", a.issues());
    // T-5233: without CARRY_SLACK_S, turning the east end stays a balloon; turning its west branch (B) then closes into a circle
    assert_eq!(a.line_loop(id), 2);
    assert_eq!(tier_of(&a, id, b), 7);
    assert_eq!(a.turn_end(id, b), 0, "{}", a.issues());
    let stops = a.w.net.line_stops(id).to_vec();
    assert_eq!(a.line_loop(id), 1, "{stops:?}");
    assert!(a.line_reversals(id).is_empty());
    assert_eq!(stops[..stops.len() - 1].iter().filter(|&&s| s == b).count(), 2, "{stops:?}");
    assert_eq!(a.undo(), 0);
    assert_eq!(a.undo(), 0);
    // turned at the west end first, then the east
    assert_eq!(a.turn_end(id, a0), 0, "{}", a.issues());
    let one = a.line_loop(id);
    assert!(one == 1 || tier_of(&a, id, m) == 7, "east still to turn: loop {one}");
    if one == 2 {
        assert_eq!(a.turn_end(id, m), 0, "{}", a.issues());
        assert_eq!(a.line_loop(id), 1);
    }
    assert!(a.line_reversals(id).is_empty());
}

/// T-5233: a medium loop (~7 km, slower than a 180 s turnaround but within the old 120 s slack) is no longer
/// offered as an end turn by default.
#[test]
fn a_slower_end_loop_is_not_offered() {
    let mut w = world();
    let a0 = node(&mut w, -4000.0, 0.0, 0);
    let b = node(&mut w, -2000.0, 0.0, 0);
    let m = node(&mut w, 0.0, 0.0, 0);
    let j = node(&mut w, 1000.0, 0.0, 0);
    let k = node(&mut w, 2000.0, 750.0, 0);
    edge(&mut w, a0, b, &[], 0).unwrap();
    edge(&mut w, b, m, &[], 0).unwrap();
    edge(&mut w, m, j, &[], 0).unwrap();
    edge(&mut w, j, k, &[(1200.0, 0.0)], 0).unwrap();
    edge(&mut w, k, j, &[(2800.0, 1500.0), (3500.0, -750.0), (1400.0, 0.0)], 0).unwrap();
    for n in [a0, b, m, k] {
        station(&mut w, n, 200);
    }
    terminals_at_dead_ends(&mut w);
    let mut a = api(w);
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &[a0, b, m], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    assert_eq!(tier_of(&a, id, m), 0);
    assert_ne!(a.turn_end(id, m), 0);
}

/// T-5682 (R36): loop markers (`stop_tiers` tiers 7, 5, 8) agree with their clicks (`turn_end`, `set_stops` closing
/// into a circle, `open_loop`) on `teardrop_tail`.
#[test]
fn t5682_loop_marker_parity_on_teardrop_tail() {
    let mut s = super::test_util::scenes::teardrop_tail();
    let id = s.a.new_line_id();
    let open = [s.first, s.mid, s.k];
    assert_eq!(s.a.set_line_with_trains(id, &open, 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", s.a.issues());
    if s.a.blueprint_cost() > 0.0 {
        assert_eq!(s.a.construct_all(), 0, "{}", s.a.issues());
    }
    // Premise: `loop_back` from run 0's last entry finds a way round back onto run 0.
    let p0 = s.a.w.net.line_path(id);
    assert!(s.a.w.net.loop_back(p0, true, p0.len() + 1, 1e6, false).is_some(), "premise: teardrop_tail has a loop back onto run 0");

    let tiers: Vec<(u32, u8)> = s.a.stop_tiers(id).chunks_exact(3).map(|c| (c[0] as u32, c[1] as u8)).collect();
    assert!(!tiers.is_empty());
    let mut closed_stops = open.to_vec();
    closed_stops.push(open[0]);
    for &(n, tier) in &tiers {
        let turn_ok = s.a.turn_end(id, n) == 0;
        if turn_ok {
            assert_eq!(s.a.undo(), 0, "{}", s.a.issues());
        }
        assert_eq!(tier == 7, turn_ok, "station {n}: tier {tier} vs turn_end {turn_ok}");

        if n == open[0] || n == *open.last().unwrap() {
            let mut circle = false;
            if s.a.set_stops(id, &closed_stops) == 0 {
                circle = s.a.line_loop(id) == 1;
                assert_eq!(s.a.undo(), 0, "{}", s.a.issues());
            }
            assert_eq!(tier == 5, circle, "end station {n}: tier {tier} vs close circle {circle}");
        } else {
            assert_ne!(tier, 5, "non-end station {n} offered tier 5");
        }
    }

    assert_eq!(tier_of(&s.a, id, s.mid), 7);
    assert_eq!(s.a.turn_end(id, s.mid), 0, "{}", s.a.issues());
    if s.a.blueprint_cost() > 0.0 {
        assert_eq!(s.a.construct_all(), 0, "{}", s.a.issues());
    }
    assert_eq!(s.a.line_loop(id), 2);
    assert_eq!(tier_of(&s.a, id, s.mid), 8, "tier 8 at Mid after turning");
    assert_eq!(s.a.open_loop(id), 0, "{}", s.a.issues());
    assert_eq!(s.a.w.net.line_stops(id), &open);
}

/// T-5794 (R36): `stop_tiers` equals `marker_tiers` overlaid with `loop_tiers` on `teardrop_tail`
/// (tiers 7 and 8) and the ring fixture (tier 5 and closed tier 6).
#[test]
fn t5794_stop_tiers_equals_marker_tiers_overlaid_with_loop_tiers() {
    fn tier_in(raw: &[f64], n: u32) -> Option<f64> {
        raw.chunks_exact(3).find(|c| c[0] as u32 == n).map(|c| c[1])
    }
    fn assert_overlay_matches(a: &TrackApi, id: u32, label: &str) {
        let full = a.stop_tiers(id);
        let markers = a.marker_tiers(id);
        let loops = a.loop_tiers(id);
        for c in loops.chunks_exact(3) {
            assert!(matches!(c[1], 5.0 | 7.0 | 8.0) && c[2] == -1.0, "{label}: unexpected loop_tiers triple {c:?}");
        }
        let loop_map: std::collections::HashMap<u32, (f64, f64)> =
            loops.chunks_exact(3).map(|c| (c[0] as u32, (c[1], c[2]))).collect();
        let mut overlaid = markers;
        for c in overlaid.chunks_exact_mut(3) {
            if let Some(&(tier, at)) = loop_map.get(&(c[0] as u32)) {
                c[1] = tier;
                c[2] = at;
            }
        }
        assert_eq!(overlaid, full, "{label}: marker_tiers overlaid with loop_tiers must equal stop_tiers");
    }

    // 1. teardrop_tail: open (tier 7 at Mid) then turned into a balloon (tier 8 at Mid, tier 6 at First).
    let mut s = super::test_util::scenes::teardrop_tail();
    let id = s.a.new_line_id();
    let open = [s.first, s.mid, s.k];
    assert_eq!(s.a.set_line_with_trains(id, &open, 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", s.a.issues());
    if s.a.blueprint_cost() > 0.0 {
        assert_eq!(s.a.construct_all(), 0, "{}", s.a.issues());
    }
    assert_eq!(tier_in(&s.a.loop_tiers(id), s.mid), Some(7.0), "premise: teardrop_tail offers tier 7 at Mid");
    assert_eq!(tier_in(&s.a.marker_tiers(id), s.mid), Some(0.0), "premise: marker_tiers omits tier 7");
    assert_overlay_matches(&s.a, id, "teardrop_tail open");

    assert_eq!(s.a.turn_end(id, s.mid), 0, "{}", s.a.issues());
    if s.a.blueprint_cost() > 0.0 {
        assert_eq!(s.a.construct_all(), 0, "{}", s.a.issues());
    }
    assert_eq!(tier_in(&s.a.loop_tiers(id), s.mid), Some(8.0), "premise: turned teardrop_tail offers tier 8 at Mid");
    assert_eq!(tier_in(&s.a.marker_tiers(id), s.first), Some(6.0), "premise: marker_tiers keeps closed tier 6");
    assert_overlay_matches(&s.a, id, "teardrop_tail turned");

    // 2. ring_fixture: open (tier 5 at both ends) then closed into a circle (tier 6 at first stop, empty loop_tiers).
    let (w, ns) = crate::track::tests::ring_fixture();
    let mut a = api(w);
    let rid = a.new_line_id();
    assert_eq!(a.set_line_with_trains(rid, &ns[..4], 6, 4, 2, 30.0, 180.0, 0, 0, "R".into()), 0, "{}", a.issues());
    let ring_loops = a.loop_tiers(rid);
    assert_eq!(tier_in(&ring_loops, ns[0]), Some(5.0), "premise: ring offers tier 5 at first stop");
    assert_eq!(tier_in(&ring_loops, ns[3]), Some(5.0), "premise: ring offers tier 5 at last stop");
    assert_eq!(tier_in(&a.marker_tiers(rid), ns[0]), Some(0.0), "premise: marker_tiers omits tier 5");
    assert_overlay_matches(&a, rid, "ring open");

    let mut closed_stops = ns[..4].to_vec();
    closed_stops.push(ns[0]);
    assert_eq!(a.set_stops(rid, &closed_stops), 0, "{}", a.issues());
    assert_eq!(a.line_loop(rid), 1, "premise: ring closed into a circle");
    assert!(a.loop_tiers(rid).is_empty(), "premise: closed circle has no loop_tiers offers");
    assert_overlay_matches(&a, rid, "ring closed");
}

/// T-6017 (R22, R48): turning an exact open line into a loop keeps run 1's (side, place) pins on the return visits
/// (or refuses leaving runs unchanged).
#[test]
fn t6017_exact_loop_turn_keeps_return_pins() {
    let (s, b) = teardrop();
    let (mut a, a0, m, k) = (s.a, s.first, s.mid, s.k);
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &[a0, b, m, k], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    if a.blueprint_cost() > 0.0 {
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
    }
    assert_eq!(a.set_line_exact(id, true), 0, "{}", a.issues());
    let runs_before = a.w.net.line_runs(id).clone();
    let m1 = runs_before[1].iter().find(|rs| rs.node == m).copied().expect("M in run 1");
    let b1 = runs_before[1].iter().find(|rs| rs.node == b).copied().expect("B in run 1");

    let code = a.turn_end(id, m);
    assert_eq!(code, 0, "exact teardrop turns into loop: {}", a.issues());
    assert_eq!(a.w.net.line_stops(id), &[a0, b, m, k, m, b, a0]);
    let r0 = &a.w.net.line_runs(id)[0];
    assert!(r0.iter().all(|rs| rs.is_pinned()), "every stop of turned exact line is pinned: {r0:?}");
    assert_eq!((r0[4].node, r0[4].side, r0[4].place), (m, m1.side, m1.place), "second visit at M keeps run 1 pin");
    assert_eq!((r0[5].node, r0[5].side, r0[5].place), (b, b1.side, b1.place), "second visit at B keeps run 1 pin");
}

/// T-6030 (R48): opening a turned exact loop keeps the way back's pinned stops (node, side, place, Pinned).
#[test]
fn t6030_open_loop_keeps_return_pins() {
    let (s, b) = teardrop();
    let (mut a, a0, m, k) = (s.a, s.first, s.mid, s.k);
    for e in crate::track::wasm::test_util::live(&a) {
        if a.w.net.edge_recs[e as usize].recs().len() == 2 {
            let _ = a.set_tracks_way(&[e, e], &[0, 1], &[crate::track::compile::WAY_AB | crate::track::compile::WAY_BA; 2]);
        }
    }
    // T-6111: no track change without a crossover — lay crossovers east of M (2400..2900) so turning round the loop
    // can reach both return platforms at M without a hidden switch at the teardrop junction.
    let stem = scenes::piece_near(&a, 2600.0, 0.0);
    a.set_route_join(&[2550.0, 2.0, 2650.0, -2.0]);
    assert_eq!(a.add_route(&[2.0, stem as f64, 2550.0, 0.0, 0.0, 2.0, stem as f64, 2650.0, 0.0, 0.0], &[], 1, false), 0, "{}", a.issues());
    let stem2 = scenes::piece_near(&a, 2750.0, 0.0);
    a.set_route_join(&[2700.0, -2.0, 2800.0, 2.0]);
    assert_eq!(a.add_route(&[2.0, stem2 as f64, 2700.0, 0.0, 0.0, 2.0, stem2 as f64, 2800.0, 0.0, 0.0], &[], 1, false), 0, "{}", a.issues());
    a.set_route_join(&[]);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &[a0, b, m, k], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    if a.blueprint_cost() > 0.0 {
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
    }
    assert_eq!(a.set_line_exact(id, true), 0, "{}", a.issues());
    let m1 = a.w.net.line_runs(id)[1].iter().find(|rs| rs.node == m).copied().expect("M in run 1");
    let other_m = a.w.net.side_places(m, m1.side).into_iter().find(|&p| Some(p) != m1.place).expect("M has 2 platforms on return side");
    a.set_auto_crossovers(true);
    let pcode = a.platform_stop(id, m, m1.side as u32, other_m as u32);
    if !a.crossover_offer_info().is_empty() {
        assert_eq!(a.accept_crossover_offer(), 0, "{}", a.issues());
    } else {
        assert_eq!(pcode, 0, "platform_stop at M: {}", a.issues());
    }
    if a.blueprint_cost() > 0.0 {
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
    }
    assert_eq!(a.turn_end(id, m), 0, "turn_end: {}", a.issues());
    let lap = a.w.net.line_runs(id)[0].clone();
    assert_eq!(lap.len(), 7, "balloon lap a0-b-m-k-m-b-a0");
    assert_eq!(lap[4].place, Some(other_m), "turned lap keeps M's non-default return pin");

    assert_eq!(a.open_loop(id), 0, "open_loop: {}", a.issues());
    let after = a.w.net.line_runs(id);
    assert_eq!(after[0].len(), 4);
    assert_eq!((after[0][0].node, after[0][0].side, after[0][0].place), (lap[0].node, lap[0].side, lap[0].place));
    for i in 1..4 {
        assert_eq!(after[0][i], lap[i], "run 0 stop {i}");
    }
    assert_eq!(after[1].len(), 4);
    for (j, lap_i) in [(1, 4), (2, 5), (3, 6)] {
        assert_eq!(
            (after[1][j].node, after[1][j].side, after[1][j].place, after[1][j].is_pinned()),
            (lap[lap_i].node, lap[lap_i].side, lap[lap_i].place, true),
            "run 1 stop {j} keeps lap[{lap_i}]"
        );
    }
}

