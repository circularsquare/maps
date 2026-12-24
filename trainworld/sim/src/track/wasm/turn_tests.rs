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

/// D3: a loop whose laps make the same stops in another order, as Side's one platform is passed on the way back of
/// each, runs each lap on its own list, with exact stops or without.
#[test]
fn t7554_a_loop_whose_laps_order_their_stops_differently_keeps_both() {
    let (s, b) = teardrop();
    let (mut a, a0, m, k) = (s.a, s.first, s.mid, s.k);
    a.set_station_one(&[1950.0, 10.0]);
    let e = scenes::piece_near(&a, 1950.0, 0.0);
    assert_eq!(a.add_station(2, e, 1950.0, 0.0, 60, "Side".into()), 0, "{}", a.issues());
    a.set_station_one(&[]);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let p = scenes::station_named(&a, "Side");
    let lap = [a0, b, m, k, m, p, b, a0];
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &lap, 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_run_stops(id), [lap; 2].map(|l| l.to_vec()), "premise: both laps stop at Side on their way back");

    let own_lists = |a: &TrackApi| {
        let ls = &a.w.svc.lines[id as usize];
        assert!(ls.running && ls.is_loop() && ls.asymmetric, "{}", a.line_issue(id));
        assert_eq!(a.w.net.line_stops(id), lap);
        assert_eq!(a.w.net.line_run_stops(id)[1], lap);
        assert_eq!(a.line_back_run_stops(id), lap, "the list riders of the other lap are counted on");
        assert!((0..2).all(|r| (0..lap.len()).all(|j| !ls.runs[r].passes(j))));
    };
    own_lists(&a);
    let mut again = crate::track::wasm::test_util::api_rich();
    assert!(again.load(&a.save()));
    own_lists(&again);
    assert_eq!(a.set_line_exact(id, true), 0, "{}", a.issues());
    own_lists(&a);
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
