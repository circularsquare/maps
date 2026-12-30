//! T-3021: turning a line's end round a loop of track (`stop_tiers` tiers 7 and 8, `turn_end`,
//! `open_loop`).

use super::*;
use crate::track::tests::{edge, node, station, terminals_at_dead_ends, world};
use crate::track::wasm::test_util::{ends, free, mid_of, place_of};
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
    assert_eq!(a.set_line_with_trains(id, &[a0, b, m, k], 6, 4, 2, 0, 0, "L".into()), 0, "{}", a.issues());
    if a.blueprint_cost() > 0.0 {
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
    }
    (a, id, [a0, b, m])
}

#[test]
fn t6677_second_turn_keeps_one_way() {
    let (mut a, id, [a0, b, m]) = open_between_loops();
    assert_eq!(a.turn_end(id, m), 0, "{}", a.issues());
    a.settle_owed();
    assert_eq!(a.set_line_daily_mode(id, true), 0);
    for (r, seconds) in [240, 90].into_iter().enumerate() {
        assert_eq!(a.w.net.line_runs(id)[r][1].node, b);
        assert_eq!(a.set_stop_time(id, r as u32, 1, seconds), 0);
    }
    assert_eq!(a.set_stop_time(id, 0, 2, 120), 0);
    let original = a.w.net.line_runs(id).clone();
    let mut rotated = original.clone();
    for lap in &mut rotated {
        crate::track::runs::rotate_lap(lap, b);
        crate::track::runs::rotate_lap(lap, a0);
    }
    assert_eq!(rotated, original);
    assert_eq!(a.turn_end(id, b), 0, "{}", a.issues());
    a.settle_owed();
    for (r, seconds) in [240, 90].into_iter().enumerate() {
        let run = &a.w.net.line_runs(id)[r];
        let times = |node| run[1..].iter().filter(|s| s.node == node).filter_map(|s| s.stop_s).collect::<Vec<_>>();
        assert_eq!(times(b), [seconds], "{run:?}");
        assert_eq!(times(m), if r == 0 { vec![120] } else { vec![] }, "{run:?}");
    }
    assert_eq!(a.undo(), 0);
    a.settle_owed();
    assert_eq!(a.w.net.line_runs(id), &original);
    let back = original[0].len() - 2;
    assert_eq!(original[0][back].node, b);
    assert_eq!(a.set_stop_time(id, 0, back as u32, 90), 0);
    assert_eq!(a.take_stop(id, a0), 0, "{}", a.issues());
    a.settle_owed();
    assert_eq!(a.w.net.line_runs(id)[0].last().unwrap().stop_s, Some(90));
    // This layout also admits B-A-M. Restore A at the start so B has two visits again.
    let saved = a.save();
    assert!(a.load(&saved));
    let order: Vec<_> = original[0].iter().map(|s| s.serves).collect();
    assert_eq!(a.set_stops(id, &order), 0, "{}", a.issues());
    a.settle_owed();
    let lap = &a.w.net.line_runs(id)[0];
    assert_eq!((lap[1].node, lap[1].stop_s), (b, None), "{lap:?}");
    assert_eq!((lap[back].node, lap[back].stop_s), (b, Some(90)), "{lap:?}");

    let (mut a, id, [_, b, m]) = open_between_loops();
    assert_eq!(a.turn_end(id, m), 0, "{}", a.issues());
    assert_eq!(a.set_line_one_way(id, true), 0, "{}", a.issues());
    assert_eq!(a.turn_end(id, b), 0, "{}", a.issues());
    assert!(a.line_one_way(id) && a.w.net.line_back[id as usize].is_none());

    // A waypoint on the way back's track between two stops of the loop, whose last leg only runs back: no turn passes it,
    // so none is offered, until the line is set to One way and the waypoint comes off.
    let (s, b) = teardrop();
    let (mut a, m, k) = (s.a, s.mid, s.k);
    let at = scenes::piece_near(&a, 3900.0, 400.0);
    let (x, y) = mid_of(&a, at);
    assert_eq!(a.add_station_as(3, at, x, y, 60, "North".into(), TEMPLATE_SIDE, 2, x, y), 0, "{}", a.issues());
    // (a spur, for the leg's way to end at)
    let (x, y) = mid_of(&a, s.loop_back);
    assert_eq!(a.add_route(&ends([2.0, s.loop_back as f64, x, y, 0.0], free(x + 600.0, y - 500.0)), &[], 1, false), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let (leg, arc) = (scenes::piece_near(&a, x - 100.0, y + 40.0), scenes::piece_near(&a, 3870.0, 180.0));
    let north = scenes::station_named(&a, "North");
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &[s.first, b, m, north, k], 6, 4, 2, 0, 0, "L".into()), 0, "{}", a.issues());
    let before = a.save();
    assert_eq!(a.set_tracks_way(&[leg, leg], &[0, 1], &[2, 2]), 0, "{}", a.issues());
    assert_eq!(tier_of(&a, id, m), 7, "premise: a turn, which only goes round one way");
    assert_eq!(a.put_via(id, arc, 0, 0.3, None, Some(place_of(&a, id, 1, 0)), false), 0, "{}", a.issues());
    assert!(!a.line_broken(id));
    assert_eq!(tier_of(&a, id, m), 0);
    assert_ne!(a.turn_end(id, m), 0);
    assert_eq!(a.set_line_one_way(id, true), 0, "{}", a.issues());
    assert_eq!(a.turn_end(id, m), 0, "{}", a.issues());
    assert!(a.w.net.line_one_way[id as usize] && !a.line_broken(id) && a.w.net.line_vias(id).is_empty());

    // Turned both ways, then set to One way: a waypoint of the way back on the stem goes over to the way out, which passes it.
    assert!(a.load(&before));
    assert_eq!(a.turn_end(id, m), 0, "{}", a.issues());
    let stem = scenes::piece_near(&a, 1900.0, 0.0);
    let vias = |a: &TrackApi| a.w.net.line_vias(id).iter().map(|v| (v.run, v.hop)).collect::<Vec<_>>();
    let slot = (0..2).find(|&slot| a.w.net.slot_ways(stem)[slot as usize] == 2).unwrap();
    assert_eq!(a.put_via(id, stem, slot, 0.5, None, Some(place_of(&a, id, 1, 5)), false), 0, "{}", a.issues());
    assert_eq!(vias(&a), [(1, (m, b))]);
    assert_eq!(a.set_line_one_way(id, true), 0, "{}", a.issues());
    assert_eq!(vias(&a), [(0, (m, b))]);
    assert!(a.w.net.line_one_way[id as usize] && !a.line_broken(id));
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
    assert_eq!(a.set_line_with_trains(id, &[a0, b, m], 6, 4, 2, 0, 0, "L".into()), 0, "{}", a.issues());
    assert_eq!(tier_of(&a, id, m), 0);
    assert_ne!(a.turn_end(id, m), 0);
}

/// T-6017 (R48): turning an exact open line into a loop keeps run 1's (side, place) pins on the return visits
/// (or refuses leaving runs unchanged).
#[test]
fn t6017_exact_loop_turn_keeps_return_pins() {
    let (s, b) = teardrop();
    let (mut a, a0, m, k) = (s.a, s.first, s.mid, s.k);
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &[a0, b, m, k], 6, 4, 2, 0, 0, "L".into()), 0, "{}", a.issues());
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
    assert_eq!(a.set_line_with_trains(id, &lap, 6, 4, 2, 0, 0, "L".into()), 0, "{}", a.issues());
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

/// T-7661: an exact line out to K and back around the rest of the loop, where only the way back stops at one station,
/// keeps that stop and its pin when it is turned into a loop.
#[test]
fn t7661_a_turn_keeps_the_stops_of_the_way_back_only() {
    let (mut s, b) = teardrop();
    for (name, y) in [("North", 140.0), ("South", -140.0)] {
        let e = scenes::piece_near(&s.a, 3250.0, y);
        assert_eq!(s.a.add_station_as(3, e, 3250.0, y, 60, name.into(), TEMPLATE_SIDE, 2, 3250.0, y), 0, "{}", s.a.issues());
    }
    assert_eq!(s.a.construct_all(), 0, "{}", s.a.issues());
    let legs = ["North", "South"].map(|n| scenes::station_named(&s.a, n));
    let (mut a, a0, m, k) = (s.a, s.first, s.mid, s.k);
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &[a0, b, m, k], 6, 4, 2, 0, 0, "L".into()), 0, "{}", a.issues());
    assert_eq!(a.set_line_exact(id, true), 0, "{}", a.issues());
    let out = nodes_of(&a.w.net, a.w.net.line_path(id));
    let p = legs.into_iter().find(|n| !out.contains(n)).expect("the way out takes one leg of the loop");

    // Clicked at the platform on the way on from K.
    let snap = a.save();
    let sides: Vec<(u32, u32)> = a.line_platforms(id).chunks_exact(7).filter(|c| c[0] == p as f64 && c[4] < 254.0).map(|c| (c[1] as u32, c[4] as u32)).collect();
    let found = sides.into_iter().find(|&(side, place)| {
        assert!(a.load(&snap));
        a.set_cash(1e9);
        a.platform_stop(id, p, side, place) == 0 && {
            let runs = a.w.net.line_runs(id);
            let at = |r: usize| runs[r].iter().any(|x| x.node == p);
            at(1) && !at(0) && !a.w.net.line_stops(id).contains(&p) && tier_of(&a, id, m) == 7
        }
    });
    assert!(found.is_some(), "a way-back-only stop at {p} with the turn offered at Mid: {:?}", a.w.net.line_runs(id));
    let pin = *a.w.net.line_runs(id)[1].iter().find(|x| x.node == p).unwrap();

    let offer = turn_offers(&a.w.net, id).into_iter().find(|t| t.branch == m).expect("the turn at Mid");
    assert_eq!(offer.stops, [a0, b, m, k, p, m, b, a0]);
    assert_eq!(a.turn_end(id, m), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_stops(id), offer.stops, "the turn made is the turn offered");
    let r0 = &a.w.net.line_runs(id)[0];
    assert_eq!((r0[4].node, r0[4].side, r0[4].place), (p, pin.side, pin.place), "the way back's platform is kept");
    assert!(!a.w.net.line_path(id).is_empty());
}

/// T-7661: a stop of the way back with a platform on that track only stays one stop on the way back: the way out passes
/// it, and the turn is still offered. Each lap keeps it on its own way back through One way and a save.
#[test]
fn t7661_a_turn_adds_no_stop_on_a_track_without_a_platform() {
    for exact in [true, false] {
        turn_with_a_one_sided_stop(exact);
    }
}

fn turn_with_a_one_sided_stop(exact: bool) {
    let (s, b) = teardrop();
    let (mut a, a0, m, k) = (s.a, s.first, s.mid, s.k);
    a.set_station_one(&[1950.0, 10.0]);
    let e = scenes::piece_near(&a, 1950.0, 0.0);
    assert_eq!(a.add_station(2, e, 1950.0, 0.0, 60, "Side".into()), 0, "{}", a.issues());
    a.set_station_one(&[]);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let p = scenes::station_named(&a, "Side");
    let id = a.new_line_id();
    let drawn = if exact { vec![a0, b, m, k] } else { vec![a0, b, p, m, k] };
    assert_eq!(a.set_line_with_trains(id, &drawn, 6, 4, 2, 0, 0, "L".into()), 0, "{}", a.issues());
    if exact {
        assert_eq!(a.set_line_exact(id, true), 0, "{}", a.issues());
        let rows = a.line_platforms(id);
        let row = rows.chunks_exact(7).find(|c| c[0] == p as f64 && c[4] < 254.0).expect("Side's one platform");
        assert_eq!(a.platform_stop(id, p, row[1] as u32, row[4] as u32), 0, "{}", a.issues());
    }
    let made = a.w.net.line_run_stops(id).map(|run| run.contains(&p));
    assert_eq!(made, [false, true], "only the way back stops at Side");

    assert_eq!(tier_of(&a, id, m), 7, "the turn is offered");
    assert_eq!(a.turn_end(id, m), 0, "{}", a.issues());
    let lap = [a0, b, m, k, m, p, b, a0];
    let laps = [lap; 2].map(|l| l.to_vec());
    assert_eq!(a.w.net.line_stops(id), lap);
    assert_eq!(a.w.net.line_run_stops(id), laps, "the other lap stops at Side on its own way back");

    assert_eq!(a.set_line_one_way(id, true), 0, "{}", a.issues());
    assert_eq!(a.set_line_one_way(id, false), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_run_stops(id), laps, "One way on and off again");
    let mut again = crate::track::wasm::test_util::api_rich();
    assert!(again.load(&a.save()));
    assert_eq!(again.w.net.line_run_stops(id), laps, "loaded");
}

/// T-7661: a stop on the loop whose one platform only the other lap reaches stays that lap's stop, on the platform picked.
#[test]
fn t7661_a_turn_keeps_a_stop_only_the_other_lap_can_make() {
    for exact in [true, false] {
        // (far enough off to be on either side of the leg, which isn't exactly at 140 there)
        let (mut a, id, side, t) = [200.0, -200.0].into_iter().find_map(|off| {
            let (s, b) = teardrop();
            let mut a = s.a;
            a.set_station_one(&[3250.0, 140.0 + off]);
            let e = scenes::piece_near(&a, 3250.0, 140.0);
            assert_eq!(a.add_station(2, e, 3250.0, 140.0, 60, "Side".into()), 0, "{}", a.issues());
            a.set_station_one(&[]);
            assert_eq!(a.construct_all(), 0, "{}", a.issues());
            let side = scenes::station_named(&a, "Side");
            let id = a.new_line_id();
            assert_eq!(a.set_line_with_trains(id, &[s.first, b, s.mid, s.k], 6, 4, 2, 0, 0, "L".into()), 0, "{}", a.issues());
            if a.blueprint_cost() > 0.0 {
                assert_eq!(a.construct_all(), 0, "{}", a.issues());
            }
            assert!(a.w.svc.lines[id as usize].running, "the open line runs: {}", a.line_issue(id));
            if exact {
                assert_eq!(a.set_line_exact(id, true), 0, "{}", a.issues());
            }
            let t =turn_offers(&a.w.net, id).into_iter().find(|t| t.branch == s.mid).expect("the turn at Mid");
            let made = crate::track::runs::lap_stops(&a.w.net, &t.lap, |n| (n == side).then_some(n));
            assert!(nodes_of(&a.w.net, &t.lap).contains(&side));
            (!made.iter().any(|(s, _)| s.node == side)).then_some((a, id, side, t))
        }).expect("one of the two sides faces the other lap");

        // The way back stops at Side, on a platform the player picked.
        let net = &a.w.net;
        let back: Vec<PathEntry> = t.lap.iter().rev().map(|&p| net.reverse_entry(p)).collect();
        let at = back.iter().find(|&&p| net.path_nodes(p).1 == side).and_then(|&p| net.arrive_side(p)).unwrap();
        let pick = crate::track::runs::RunStop { side: at, pin: crate::track::runs::Pin::Pinned, ..crate::track::runs::RunStop::auto(side) };
        let open = net.line_data(id).unwrap();
        let mut d = open.clone();
        d.circuit.update_runs(net, |runs| runs[1].insert(1, pick));
        a.allow_invariant_breaks();
        a.w.net.set_line(id, Some(d)).unwrap();
        let d = turn_data(&a.w.net, id, &t).unwrap();
        a.w.net.set_line(id, Some(open)).unwrap();
        assert!(!d.one_way && d.circuit.runs()[0].iter().all(|s| s.node != side), "exact {exact}: {:?}", d.circuit.runs());
        let kept: Vec<_> = d.circuit.runs()[1].iter().filter(|s| s.node == side).collect();
        assert_eq!((kept.len(), kept[0].side, kept[0].is_pinned()), (1, at, true), "exact {exact}: {:?}", d.circuit.runs());
        assert_eq!(a.commit_line_edit(id, d, crossovers::EditKind::Add, true), 0, "{}", a.issues());
        assert!(a.w.svc.lines[id as usize].running, "exact {exact}: {} left to build, {}", a.blueprint_cost(), a.line_issue(id));
        assert_eq!(a.w.net.line_run_stops(id).map(|r| r.contains(&side)), [false, true], "exact {exact}");
        assert_eq!(a.w.net.line_stops(id).contains(&side), !exact, "an exact line lists it on that lap only");
    }
}

/// T-7661 (R62): a loop whose only stop has a platform for one way around has one lap, and the other isn't made a trip
/// on the stem: the turn sets One way, One way off is refused, and an old save without the second lap loads One way. A
/// loop with no stop of its own keeps both laps.
#[test]
fn t7661_a_lap_that_misses_the_loops_only_stop_is_no_lap() {
    let (s, b) = teardrop();
    let (mut a, a0, m) = (s.a, s.first, s.mid);
    // (on the outbound track of the leg trains leave by)
    a.set_station_one(&[3250.0, -60.0]);
    let e = scenes::piece_near(&a, 3250.0, 140.0);
    assert_eq!(a.add_station(2, e, 3250.0, 140.0, 60, "Side".into()), 0, "{}", a.issues());
    a.set_station_one(&[]);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let side = scenes::station_named(&a, "Side");
    a.set_auto_crossovers(true);
    let mut turned = |stops: &[u32]| {
        let id = a.new_line_id();
        assert_eq!(a.set_line_with_trains(id, stops, 6, 4, 2, 0, 0, "L".into()), 0, "{}", a.issues());
        if a.blueprint_cost() > 0.0 {
            assert_eq!(a.construct_all(), 0, "{}", a.issues());
        }
        assert_eq!(tier_of(&a, id, m), 7, "the turn at Mid: {:?}, out over {:?}", a.w.net.line_run_stops(id), nodes_of(&a.w.net, a.w.net.line_path(id)));
        assert_eq!(a.turn_end(id, m), 0, "{}", a.issues());
        a.settle_owed();
        assert!(a.w.svc.lines[id as usize].running, "{}", a.line_issue(id));
        id
    };
    let bare = turned(&[a0, b, m]);
    let id = turned(&[a0, b, m, side]);

    assert!(!a.line_one_way(bare), "a loop with no stop of its own runs both ways");
    let stem = [a0, b, m, b, a0];
    assert_eq!(a.w.net.line_run_stops(bare), [stem; 2].map(|l| l.to_vec()));

    let lap = [a0, b, m, side, m, b, a0];
    assert!(a.line_one_way(id));
    assert_eq!(a.w.net.line_run_stops(id), [lap.to_vec(), vec![]]);
    assert_ne!(a.set_line_one_way(id, false), 0);
    assert_eq!(a.issue_kinds(), "NoLapBack");
    assert!(a.line_one_way(id));

    a.w.net.line_one_way[id as usize] = false;
    let mut old = crate::track::wasm::test_util::api_no_auto();
    old.set_load_level(crate::track::save::LEGACY_04_LEVEL);
    assert!(old.load(&a.save()));
    assert!(old.line_one_way(id) && !old.line_broken(id), "{}", old.line_issue(id));
    assert_eq!(old.w.net.line_run_stops(id), [lap.to_vec(), vec![]]);
}

/// T-7661 (R24, R62): the first lap's track run the other way at a three-track station is one without a platform, but
/// another track that way has one, so the other lap stops there: the turn keeps both laps, and so does an old save.
#[test]
fn t7661_the_other_lap_stops_at_any_platform_facing_its_way() {
    let (s, b) = teardrop_with(TeardropShape { loop_tracks: 3, ..compact() });
    let (mut a, a0, m) = (s.a, s.first, s.mid);
    // (the middle track runs against the first lap all round the loop, as it already does on the leg laid the other way
    // round, so the other lap has two tracks)
    for e in crate::track::wasm::test_util::live(&a) {
        if a.w.net.edge_recs[e as usize].recs().len() == 3 && e != s.loop_back {
            assert_eq!(a.set_tracks_way(&[e], &[1], &[crate::track::compile::WAY_BA]), 0, "{}", a.issues());
        }
    }
    let e = scenes::piece_near(&a, 3250.0, 140.0);
    assert_eq!(a.add_station_as(3, e, 3250.0, 140.0, 60, "Side".into(), super::stations::TEMPLATE_OUTER, 3, 3250.0, 140.0), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let side = scenes::station_named(&a, "Side");
    a.set_auto_crossovers(true);
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &[a0, b, m, side], 6, 4, 2, 0, 0, "L".into()), 0, "{}", a.issues());
    if a.blueprint_cost() > 0.0 {
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
    }
    let net = &a.w.net;
    let t = turn_offers(net, id).into_iter().find(|t| t.branch == m).expect("the turn at Mid");
    let back = t.lap.iter().map(|&p| net.reverse_entry(p)).find(|&p| net.path_nodes(p).1 == side).expect("the lap passes Side");
    let at = net.arrive_side(back).unwrap();
    assert!(net.arrive_place(side, at, net.entry_track(back).unwrap()).is_none(), "premise: no platform on the track `reverse_entry` gives");
    assert!(!net.side_places(side, at).is_empty(), "premise: a platform on another track that way");

    assert_eq!(a.turn_end(id, m), 0, "{}", a.issues());
    a.settle_owed();
    if a.blueprint_cost() > 0.0 {
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
    }
    let laps = [[a0, b, m, side, m, b, a0]; 2].map(|l| l.to_vec());
    assert!(!a.line_one_way(id) && a.w.svc.lines[id as usize].running, "{}", a.line_issue(id));
    assert_eq!(a.w.net.line_run_stops(id), laps);

    assert_eq!(a.set_line_one_way(id, true), 0, "{}", a.issues());
    a.w.net.line_one_way[id as usize] = false;
    let mut old = crate::track::wasm::test_util::api_no_auto();
    old.set_load_level(crate::track::save::LEGACY_04_LEVEL);
    assert!(old.load(&a.save()));
    assert!(!old.line_one_way(id) && !old.line_broken(id), "{}", old.line_issue(id));
    assert_eq!(old.w.net.line_run_stops(id), laps);
}

/// T-7661: where the first lap starts at a platform of the station that faces only its way, the other lap starts and
/// closes at the station's own platform.
#[test]
fn t7661_the_other_lap_closes_at_a_platform_it_can_stop_at() {
    let s = scenes::double_ring();
    let mut a = s.a;
    for (name, x, y) in [("Out", 300.0, 1400.0), ("Back", 400.0, 1600.0)] {
        a.set_station_one(&[x, y]);
        assert_eq!(a.add_station(2, scenes::piece_near(&a, x, 1500.0), x, 1500.0, 60, name.into()), 0, "{}", a.issues());
    }
    a.set_station_one(&[]);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let [out, back] = ["Out", "Back"].map(|n| scenes::station_named(&a, n));
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &[out, s.st_b, s.st_c, s.st_d, out], 4, 2, 2, 0, 0, "L".into()), 0, "{}", a.issues());
    let net = &a.w.net;
    let mut lap0 = net.line_runs(id)[0].clone();
    assert_eq!(lap0.iter().map(|s| s.node).collect::<Vec<_>>(), [out, s.st_b, s.st_c, s.st_d, out]);
    let ends = [0, lap0.len() - 1];
    for i in ends {
        lap0[i].serves = back;
    }
    let lap1 = crate::track::runs::return_lap(net, &lap0, &[], net.line_path(id));
    assert_eq!(lap1.iter().map(|s| (s.node, s.serves)).collect::<Vec<_>>(), [back, s.st_d, s.st_c, s.st_b, back].map(|n| (n, n)));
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
    assert_eq!(a.set_line_with_trains(id, &[a0, b, m, k], 6, 4, 2, 0, 0, "L".into()), 0, "{}", a.issues());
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
