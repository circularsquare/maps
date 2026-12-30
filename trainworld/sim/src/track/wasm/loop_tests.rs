//! T-2899: bus and ferry loop lines through the clock worker's API.

use super::*;
use crate::track::bus::{self, KIND_END, KIND_MIDDLE, KIND_STATION};
use crate::track::ferry::{K_PORT, K_ROUTE};
use crate::track::net::LoopKind;

fn api() -> TrackApi {
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_cash(1e6);
    a
}

fn stops(a: &TrackApi, l: u32) -> Vec<Vec<f64>> {
    a.bus_stops(l).chunks_exact(8).map(|c| c.to_vec()).collect()
}

/// A square of `side` m from (x, y), as corners with the first point repeated at the end.
fn square(x: f64, y: f64, side: f64, closed: bool) -> Vec<f64> {
    let mut p = vec![x, y, 1.0, x + side, y, 1.0, x + side, y + side, 1.0, x, y + side, 1.0];
    if closed {
        p.extend([x, y, 1.0]);
    }
    p
}

#[test]
fn a_bus_loop_starts_and_ends_at_one_stop_and_runs_as_a_circle() {
    let mut a = api();
    let b = a.new_line_id();
    assert_eq!(a.set_bus_line(b, &square(0.0, 0.0, 3000.0, true), 480, 600, 1200, 0x2d7dd2, "B1".into()), 0, "{}", a.issues());
    let s = stops(&a, b);
    assert!(s.len() >= 3, "{s:?}");
    assert_eq!(s[0][0], s.last().unwrap()[0], "the first stop is the last: {s:?}");
    assert_eq!((s[0][4], s.last().unwrap()[4]), (KIND_END as f64, KIND_END as f64));
    assert_eq!(s[0][3], 0.0);
    let road = 12000.0 * bus::ROAD_FACTOR;
    assert!((s.last().unwrap()[3] - road).abs() < road * 1e-6, "{s:?}");
    assert_eq!(a.line_loop(b), 1);
    assert_eq!(a.w.svc.lines[b as usize].kind, LoopKind::Circle);
    // the lap is one run and the dwell; a new bus loop runs one way (T-2981), its round trip the lap
    let t = a.stop_times(b, 0, 0);
    let lap = t[t.len() - 1] + 30.0;
    assert!(a.line_one_way(b));
    let ls = &a.w.svc.lines[b as usize];
    assert!((ls.round_trip[0] - lap).abs() < 1e-6, "{} {lap}", ls.round_trip[0]);
    // both ways: twice that, a bus each way
    assert_eq!(a.set_line_one_way(b, false), 0, "{}", a.issues());
    let ls = &a.w.svc.lines[b as usize];
    assert!((ls.round_trip[0] - 2.0 * lap).abs() < 1e-6, "{} {lap}", ls.round_trip[0]);
    let (b1, t0) = (a.stop_times(b, 1, 0).last().copied().unwrap(), t.last().copied().unwrap());
    assert!((b1 - t0).abs() <= t0 * 1e-6, "{b1} vs {t0}");
    assert!(ls.trains[0] % 2 == 0 && ls.trains[0] > 0, "{}", ls.trains[0]);
    // the same route open is an out-and-back line with two ends
    let o = a.new_line_id();
    assert_eq!(a.set_bus_line(o, &square(0.0, 0.0, 3000.0, false), 480, 600, 1200, 0x2d7dd2, "B2".into()), 0, "{}", a.issues());
    assert_eq!(a.line_loop(o), 0);
    let so = stops(&a, o);
    assert_ne!(so[0][0], so.last().unwrap()[0]);
    // a loop's cover reaches round its first stop from both sides
    assert!(s[0][6] == 0.0 && (s.last().unwrap()[7] - road).abs() < road * 1e-6, "{s:?}");
    // construct, save and load: the loop comes back
    assert_eq!(a.construct_line(b), 0, "{}", a.issues());
    let saved = a.save();
    let before: Vec<u64> = a.bus_stops(b).into_iter().map(f64::to_bits).collect();
    assert!(a.load(&saved));
    assert_eq!(a.line_loop(b), 1);
    assert!(!a.line_one_way(b), "both ways is saved");
    assert_eq!(a.bus_stops(b).into_iter().map(f64::to_bits).collect::<Vec<_>>(), before);
}

#[test]
fn a_bus_loop_too_short_for_a_middle_stop_gets_one() {
    let mut a = api();
    let b = a.new_line_id();
    assert_eq!(a.set_bus_line(b, &square(0.0, 0.0, 150.0, true), 480, 600, 1200, 0x2d7dd2, "B1".into()), 0, "{}", a.issues());
    let s = stops(&a, b);
    assert!(s.len() >= 3 && s.iter().any(|c| c[4] == KIND_MIDDLE as f64), "{s:?}");
}

#[test]
fn a_bus_loop_begins_at_a_station_near_its_closing_point() {
    let mut a = api();
    assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 500.0, 0.0, -1.0], &[], 2, false), 0, "{}", a.issues());
    let end = a.route_end();
    let st = crate::track::wasm::test_util::tool_station(&mut a, end, 120, "S");
    let b = a.new_line_id();
    // near the station
    assert_eq!(a.set_bus_line(b, &square(500.0, 80.0, 2000.0, true), 480, 600, 1200, 0x2d7dd2, "B1".into()), 0, "{}", a.issues());
    let s = stops(&a, b);
    assert_eq!((s[0][4], s[0][5]), (KIND_STATION as f64, st as f64), "{s:?}");
    assert_eq!(s[0][0], s.last().unwrap()[0]);
    assert_eq!(s.iter().filter(|c| c[5] == st as f64).count(), 2, "the station once at each end: {s:?}");
}

/// Each stop of a bus line as (x, y), run 0's order, to the metre.
fn places(a: &TrackApi, l: u32) -> Vec<(i64, i64)> {
    stops(a, l).iter().map(|c| (c[1].round() as i64, c[2].round() as i64)).collect()
}

/// T-3123: stops by hand on a ring: the first placed one is a stop with the stop the ring had at half its length
/// kept, a stop taken out goes, and the last stop between stays. Every stop is served each way the bus runs.
#[test]
fn stops_by_hand_on_a_ring_add_and_go() {
    bus_stop_names_follow_the_stop();
    let mut a = api();
    let b = a.new_line_id();
    assert_eq!(a.set_bus_line(b, &square(0.0, 0.0, 3000.0, true), 480, 600, 1200, 0x2d7dd2, "B1".into()), 0, "{}", a.issues());
    assert_eq!(a.set_bus_hand(b), 0, "{}", a.issues());
    assert_eq!(places(&a, b), vec![(0, 0), (3000, 3000), (0, 0)], "half way round, as before");
    assert_eq!(a.set_bus_stop(b, 3010.0, 1000.0, true), 0, "{}", a.issues());
    assert_eq!(places(&a, b), vec![(0, 0), (3000, 1000), (3000, 3000), (0, 0)]);
    assert_eq!(a.set_bus_stop(b, 1000.0, 2990.0, true), 0, "{}", a.issues());
    assert_eq!(places(&a, b), vec![(0, 0), (3000, 1000), (3000, 3000), (1000, 3000), (0, 0)]);
    assert_eq!(a.stop_times(b, 0, 0).len(), 5, "one way: each stop once");
    assert_eq!(a.set_line_one_way(b, false), 0, "{}", a.issues());
    assert_eq!(a.stop_times(b, 1, 0).len(), 5, "both ways: each stop the other way too");
    // near the closing stop, or on a stop: nothing
    assert_eq!(a.set_bus_stop(b, 20.0, 0.0, true), 0);
    assert_eq!(a.set_bus_stop(b, 3000.0, 1020.0, true), 0);
    assert_eq!(places(&a, b).len(), 5);
    // out, out, and the last one stays
    assert_eq!(a.set_bus_stop(b, 3000.0, 1000.0, false), 0, "{}", a.issues());
    assert_eq!(a.set_bus_stop(b, 1000.0, 3000.0, false), 0, "{}", a.issues());
    assert_eq!(places(&a, b), vec![(0, 0), (3000, 3000), (0, 0)]);
    assert_eq!(a.set_bus_stop(b, 3000.0, 3000.0, false), 0);
    assert_eq!(places(&a, b), vec![(0, 0), (3000, 3000), (0, 0)]);
    assert_eq!(a.undo(), 0);
    assert_eq!(places(&a, b), vec![(0, 0), (3000, 3000), (1000, 3000), (0, 0)], "one undo step per edit");
    // automatic and back to by hand on the loop
    assert_eq!(a.set_bus_spacing(b, 0.0), 0, "{}", a.issues());
    assert!(!a.bus_hand(b));
    assert_eq!(a.set_bus_hand(b), 0, "{}", a.issues());
    assert_eq!(places(&a, b), vec![(0, 0), (3000, 3000), (1000, 3000), (0, 0)]);
}

/// T-3123: stops by hand on a route that loops back: one placed on the loop is a stop once, on the way out a stop
/// on the way out and on the way back; taking either out takes both.
#[test]
fn stops_by_hand_on_a_route_that_loops_back_serve_the_way_out_both_ways() {
    let mut a = api();
    let b = a.new_line_id();
    // out 2 km, round a 1 km square and back
    let route = [0.0, 0.0, 1.0, 2000.0, 0.0, 1.0, 3000.0, 0.0, 1.0, 3000.0, 1000.0, 1.0, 2000.0, 1000.0, 1.0, 2000.0, 0.0, 1.0, 0.0, 0.0, 1.0];
    assert_eq!(a.set_bus_line(b, &route, 480, 600, 1200, 0x2d7dd2, "B1".into()), 0, "{}", a.issues());
    assert_eq!(a.set_bus_hand(b), 0, "{}", a.issues());
    assert_eq!(places(&a, b), vec![(0, 0), (3000, 1000), (0, 0)]);
    assert_eq!(a.set_bus_stop(b, 3000.0, 400.0, true), 0, "{}", a.issues());
    assert_eq!(places(&a, b), vec![(0, 0), (3000, 400), (3000, 1000), (0, 0)], "on the loop: once");
    assert_eq!(a.set_bus_stop(b, 1000.0, 10.0, true), 0, "{}", a.issues());
    assert_eq!(places(&a, b), vec![(0, 0), (1000, 0), (3000, 400), (3000, 1000), (1000, 0), (0, 0)], "on the way out: both passes");
    assert_eq!(a.stop_times(b, 0, 0).len(), 6);
    assert_eq!(a.set_bus_stop(b, 1000.0, 0.0, false), 0, "{}", a.issues());
    assert_eq!(places(&a, b), vec![(0, 0), (3000, 400), (3000, 1000), (0, 0)], "both passes go");
    assert_eq!(a.set_bus_stop(b, 3000.0, 1000.0, false), 0, "{}", a.issues());
    assert_eq!(places(&a, b), vec![(0, 0), (3000, 400), (0, 0)]);
    assert_eq!(a.set_bus_stop(b, 3000.0, 400.0, false), 0);
    assert_eq!(places(&a, b), vec![(0, 0), (3000, 400), (0, 0)], "the last stop between stays");

    // T-8112: the same way out and back only for the first 1,000 m, then 10 m apart as far as the loop
    let parted = [
        0.0, 0.0, 1.0, 1000.0, 0.0, 1.0, 3000.0, 0.0, 1.0, 4000.0, 0.0, 1.0, 4000.0, 1000.0, 1.0, 3000.0, 1000.0, 1.0, 3000.0, 10.0, 1.0, 1010.0, 10.0, 1.0, 1000.0, 0.0, 1.0,
        0.0, 0.0, 1.0,
    ];
    for at_station in [false, true] {
        let mut a = api();
        assert_eq!(a.add_route(&[0.0, 0.0, 1500.0, 60.0, 0.0, 0.0, 0.0, 2500.0, 60.0, 0.0], &[], 2, false), 0, "{}", a.issues());
        assert_eq!(a.add_station(2, 0, 2000.0, 60.0, 200, "S".into()), 0, "{}", a.issues());
        let st = a.last_stations()[0];
        let b = a.new_line_id();
        assert_eq!(a.set_bus_line(b, &parted, 480, 600, 1200, 0x2d7dd2, "B1".into()), 0, "{}", a.issues());
        assert_eq!(a.set_bus_hand(b), 0, "{}", a.issues());
        assert_eq!(a.set_bus_stop(b, 4000.0, 400.0, true), 0, "{}", a.issues());
        let before = places(&a, b);
        assert_eq!(before.iter().filter(|p| **p == (4000, 400)).count(), 1, "on the loop: once");
        let r = if at_station { a.put_bus_stop(b, 2000.0, 0.0, false, Some(st), None) } else { a.put_bus_stop(b, 2000.0, 0.0, true, None, None) };
        assert_eq!(r, 0, "{}", a.issues());
        let road: Vec<(f64, i64)> = stops(&a, b).iter().filter(|c| (c[1] - 2000.0).abs() < 1.0).map(|c| (c[3], c[5] as i64)).collect();
        let want = if at_station { st as i64 } else { -1 };
        assert!(road.len() == 2 && road.iter().all(|x| x.1 == want), "one click, a stop each way (at the station {at_station}): {road:?}");
        assert!(road[0].0 < 2500.0 && road[1].0 > 9000.0, "out and back: {road:?}");
        if at_station {
            let dup = a.bus_stop_try(b, 2000.0, 0.0, false, Some(st), None);
            assert_eq!(dup.first().copied(), Some(1.0), "already this station's stop: {dup:?}");
        }
        assert_eq!(a.set_bus_stop(b, 2000.0, 0.0, false), 0, "{}", a.issues());
        assert_eq!(places(&a, b), before, "one click takes both off");
    }

    // T-7748: out and back on roads 40 m apart (open route so the first stop can be removed)
    let mut a = api();
    let b = a.new_line_id();
    let wide = [0.0, 0.0, 1.0, 1000.0, 0.0, 1.0, 1000.0, 40.0, 1.0, 0.0, 40.0, 1.0];
    assert_eq!(a.set_bus_line(b, &wide, 480, 600, 1200, 0x2d7dd2, "B1".into()), 0, "{}", a.issues());
    assert_eq!(a.set_bus_hand(b), 0, "{}", a.issues());
    assert_eq!(a.set_bus_stop(b, 500.0, 0.0, true), 0, "{}", a.issues());
    let before_across = places(&a, b);
    let across = a.bus_stop_try(b, 500.0, 40.0, false, None, None);
    assert!(across.len() == 3 && across[0] == 0.0 && (across[1] - 500.0).abs() < 1.0 && (across[2] - 40.0).abs() < 1.0, "across 40 m goes: {across:?}");
    assert_eq!(a.set_bus_stop(b, 500.0, 40.0, true), 0, "{}", a.issues());
    assert_eq!(places(&a, b).len(), before_across.len() + 1, "edit adds exactly one stop across");
    let keep = places(&a, b);
    let too_close = a.bus_stop_try(b, 470.0, 0.0, false, None, None);
    assert_eq!(too_close.first().copied(), Some(2.0), "30 m before an existing stop is refused: {too_close:?}");
    assert_eq!(a.set_bus_stop(b, 470.0, 0.0, true), 0, "{}", a.issues());
    assert_eq!(places(&a, b), keep, "refused edit leaves existing stops untouched");
    assert_eq!(a.set_bus_stop(b, 0.0, 0.0, false), 0, "{}", a.issues());
    assert!(a.bus_first_off(b));
    let restore = a.bus_stop_try(b, 30.0, 0.0, false, None, None);
    assert!(restore.len() == 3 && restore[0] == 0.0 && restore[1].abs() < 1.0 && restore[2].abs() < 1.0, "restoring start lands at start: {restore:?}");
    assert_eq!(a.set_bus_stop(b, 30.0, 0.0, true), 0, "{}", a.issues());
    assert!(!a.bus_first_off(b));
    assert_eq!(places(&a, b)[0], (0, 0), "edit restores the start stop");

    // Loop whose only placed stop was dropped by a redraw: automatic half-way stop stays when adding elsewhere,
    // and gives way to a stop placed within 50 m of it
    let mut a = api();
    let b = a.new_line_id();
    let sq = [0.0, 0.0, 1.0, 1000.0, 0.0, 1.0, 1000.0, 1000.0, 1.0, 0.0, 1000.0, 1.0, 0.0, 0.0, 1.0];
    assert_eq!(a.set_bus_line(b, &sq, 480, 600, 1200, 0x2d7dd2, "B2".into()), 0, "{}", a.issues());
    assert_eq!(a.set_bus_hand(b), 0, "{}", a.issues());
    assert_eq!(a.set_bus_stop(b, 200.0, 0.0, true), 0, "{}", a.issues());
    // Remove the half-way stop at (1000, 1000) so only (200, 0) is placed, then redraw closing at (180, 0) so (200, 0) is within 50 m of the closing stop
    assert_eq!(a.set_bus_stop(b, 1000.0, 1000.0, false), 0, "{}", a.issues());
    let shifted = [180.0, 0.0, 1.0, 1000.0, 0.0, 1.0, 1000.0, 1000.0, 1.0, 0.0, 1000.0, 1.0, 0.0, 0.0, 1.0, 180.0, 0.0, 1.0];
    assert_eq!(a.set_bus_route(b, &shifted), 0, "{}", a.issues());
    let half_before = places(&a, b);
    assert_eq!(half_before.len(), 3, "redraw leaves only the closing stop and half-way stop: {half_before:?}");
    let hx = half_before[1].0 as f64;
    let hy = half_before[1].1 as f64;
    // Case 1: adding elsewhere keeps the automatic half-way stop
    let far_try = a.bus_stop_try(b, 0.0, 500.0, false, None, None);
    assert_eq!(far_try.first().copied(), Some(0.0), "adding elsewhere goes: {far_try:?}");
    assert_eq!(a.set_bus_stop(b, 0.0, 500.0, true), 0, "{}", a.issues());
    let after_add = places(&a, b);
    assert_eq!(after_add.len(), 4, "adding elsewhere keeps the half-way stop: {after_add:?}");
    assert!(after_add.contains(&half_before[1]), "half-way stop still present: {after_add:?}");
    // Case 2: undo back to the automatic half-way stop; placing 30 m from it takes its place
    assert_eq!(a.undo(), 0);
    assert_eq!(places(&a, b), half_before);
    let near_half = a.bus_stop_try(b, hx - 30.0, hy, false, None, None);
    assert_eq!(near_half.first().copied(), Some(0.0), "30 m from automatic half-way stop takes its place: {near_half:?}");
    assert_eq!(a.set_bus_stop(b, hx - 30.0, hy, true), 0, "{}", a.issues());
    let replaced = places(&a, b);
    assert_eq!(replaced.len(), 3, "new stop replaced the automatic half-way stop: {replaced:?}");
    assert_eq!(replaced[1], ((hx - 30.0).round() as i64, hy.round() as i64));
}

fn port(a: &mut TrackApi, x: f64, y: f64, name: &str) -> u32 {
    assert_eq!(a.add_port(x, y - 100.0, x, y, name.into()), 0, "{}", a.issues());
    a.last_port()
}

#[test]
fn a_ferry_loop_names_its_first_port_twice_and_pays_for_it_once() {
    let mut a = api();
    let (p, q, r) = (port(&mut a, 0.0, 0.0, "A"), port(&mut a, 4000.0, 0.0, "B"), port(&mut a, 2000.0, 3000.0, "C"));
    let route = [0.0, 0.0, K_PORT as f64, 8.0, 4000.0, 0.0, K_PORT as f64, 8.0, 2000.0, 3000.0, K_PORT as f64, 8.0, 1000.0, 1500.0, K_ROUTE as f64, 8.0, 0.0, 0.0, K_PORT as f64, 8.0];
    let l = a.new_line_id();
    assert_eq!(a.set_ferry_line(l, &[p, q, r, p], &route, 900, 1200, 1800, 0x1f77b4, "Ferry 1".into()), 0, "{}", a.issues());
    assert_eq!(a.line_loop(l), 1);
    assert_eq!(a.line_stops(l), vec![p, q, r, p]);
    let ls = &a.w.svc.lines[l as usize];
    assert_eq!(ls.kind, LoopKind::Circle);
    let t = a.stop_times(l, 0, 0);
    assert_eq!(t.len(), 4);
    assert!(ls.one_way, "a new ferry loop runs one way (T-2981)");
    assert!((ls.round_trip[0] - (t[3] + 60.0)).abs() < 1e-6, "{} {t:?}", ls.round_trip[0]);
    assert_eq!(a.set_line_one_way(l, false), 0, "{}", a.issues());
    let ls = &a.w.svc.lines[l as usize];
    assert!((ls.round_trip[0] - 2.0 * (t[3] + 60.0)).abs() < 1e-6, "{} {t:?}", ls.round_trip[0]);
    // three ports to pay for, not four
    assert!((a.line_build_cost(l) - 3.0 * PORT_COST).abs() < 1e-9, "{}", a.line_build_cost(l));
    assert_eq!(a.construct_line(l), 0, "{}", a.issues());
    assert!(a.w.svc.lines[l as usize].running);
    let saved = a.save();
    assert!(a.load(&saved));
    assert_eq!(a.line_loop(l), 1);
    assert_eq!(a.line_stops(l), vec![p, q, r, p]);
    // the same ports in a row without the closing one are an out-and-back line
    let o = a.new_line_id();
    let open = &route[..12];
    assert_eq!(a.set_ferry_line(o, &[p, q, r], open, 900, 1200, 1800, 0x1f77b4, "Ferry 2".into()), 0, "{}", a.issues());
    assert_eq!(a.line_loop(o), 0);
}

/// T-3142: `[id, heading]` per stop a line serves one way.
fn ways(a: &TrackApi, l: u32) -> Vec<(u32, f64)> {
    a.line_stop_ways(l).chunks_exact(2).map(|c| (c[0] as u32, c[1])).collect()
}

fn check_owed_loop(a: &mut TrackApi, id: u32, expected: &[(u32, f64)]) {
    let data = a.w.net.line_data(id);
    a.w.commit_local(Op::Line { id, data }).unwrap();
    assert!(a.w.owed_line(id));
    assert_eq!(ways(a, id), expected);
    a.settle_owed();
}

/// The ids of a bus line's stops at (x, y), to the metre.
fn ids_at(a: &TrackApi, l: u32, x: i64, y: i64) -> Vec<u32> {
    stops(a, l).iter().filter(|c| (c[1].round() as i64, c[2].round() as i64) == (x, y)).map(|c| c[0] as u32).collect()
}

#[test]
fn a_one_way_bus_ring_serves_every_stop_one_way_and_a_two_way_one_none() {
    let mut a = api();
    let b = a.new_line_id();
    assert_eq!(a.set_bus_line(b, &square(0.0, 0.0, 3000.0, true), 480, 600, 1200, 0x2d7dd2, "B1".into()), 0, "{}", a.issues());
    assert_eq!(a.set_bus_hand(b), 0, "{}", a.issues());
    assert_eq!(a.set_bus_stop(b, 3010.0, 1000.0, true), 0, "{}", a.issues());
    let w = ways(&a, b);
    let s = ids_at(&a, b, 3000, 1000)[0];
    let h = w.iter().find(|x| x.0 == s).expect("the stop on the east side is one way").1;
    assert!((h - std::f64::consts::FRAC_PI_2).abs() < 1e-6, "heading +y: {h}");
    assert_eq!(w.len(), 3, "the closing stop once, the half way one and the placed one: {w:?}");
    check_owed_loop(&mut a, b, &w);
    assert_eq!(a.set_line_one_way(b, false), 0, "{}", a.issues());
    assert!(ways(&a, b).is_empty(), "run both ways, every stop is both");
}

/// A route out 2 km, round a 1 km square and back, its way back `apart` metres beside its way out.
fn out_round_and_back(apart: f64) -> [f64; 21] {
    [0.0, 0.0, 1.0, 2000.0, 0.0, 1.0, 3000.0, 0.0, 1.0, 3000.0, 1000.0, 1.0, 2000.0, 1000.0, 1.0, 2000.0, apart, 1.0, 0.0, apart, 1.0]
}

/// A Manual bus line over `route`, closed or not.
fn by_hand(a: &mut TrackApi, route: &[f64]) -> u32 {
    let b = a.new_line_id();
    assert_eq!(a.set_bus_line(b, route, 480, 600, 1200, 0x2d7dd2, "B1".into()), 0, "{}", a.issues());
    assert_eq!(a.set_bus_hand(b), 0, "{}", a.issues());
    b
}

/// T-3210: a hand stop on the road a loop's way out and way back share, or drawn by hand beside each other (10 m apart, no
/// loop-back), is on both passes and serves both ways; a stop on the loop stays one way.
#[test]
fn a_stop_on_a_loops_two_way_road_serves_both_ways_and_one_on_its_loop_one() {
    for loops_back in [true, false] {
        let mut a = api();
        let mut route = out_round_and_back(if loops_back { 0.0 } else { 10.0 });
        route[19] = 0.0;
        let b = by_hand(&mut a, &route);
        assert_eq!(a.set_bus_stop(b, 3000.0, 400.0, true), 0, "{}", a.issues());
        assert_eq!(a.set_bus_stop(b, 1000.0, 5.0, true), 0, "{}", a.issues());
        let w: Vec<u32> = ways(&a, b).into_iter().map(|x| x.0).collect();
        assert_eq!(places(&a, b).iter().filter(|p| p.0 == 1000).count(), 2, "{:?}", places(&a, b));
        assert!(ids_at(&a, b, 3000, 400).iter().all(|i| w.contains(i)), "the loop's stop is one way: {w:?}");
        assert!(ids_at(&a, b, 1000, 0).iter().all(|i| !w.contains(i)), "the road both ways is both ways: {w:?}");
        assert!(ids_at(&a, b, 0, 0).iter().all(|i| !w.contains(i)), "the end the bus turns at is both ways: {w:?}");
    }
}

/// The headings, to 5 degrees, a line's stops within 30 m of (x, y) serve: one per stop, None for both ways.
fn degrees_at(a: &TrackApi, l: u32, x: f64, y: f64) -> Vec<Option<i64>> {
    let w = ways(a, l);
    let near = stops(a, l).into_iter().filter(|c| (c[1] - x).hypot(c[2] - y) < 30.0);
    near.map(|c| w.iter().find(|w| w.0 == c[0] as u32).map(|w| ((w.1.to_degrees() / 5.0).round() as i64 * 5).rem_euclid(360))).collect()
}

/// The ids of a line's stops within 1 m of `x`, whichever road they are on.
fn bus_stop_ids(a: &TrackApi, l: u32, x: f64) -> Vec<u32> {
    stops(a, l).into_iter().filter(|c| (c[1] - x).abs() < 1.0 && c[2].abs() < 30.0).map(|c| c[0] as u32).collect()
}

/// T-8250: docs/track-and-service.md "Stops by hand".
fn bus_stop_names_follow_the_stop() {
    let mut a = api();
    let route = |x, y| [x, 0.0, 1.0, y, 0.0, 1.0];
    let b = by_hand(&mut a, &route(0.0, 4000.0));
    let put = |a: &mut TrackApi, l, x| assert_eq!(a.put_bus_stop(l, x, 0.0, false, None, None), 0, "{}", a.issues());
    let marks = |a: &TrackApi, l| {
        let m = a.bus_stop_marks(l);
        let mut ids = std::collections::HashMap::new();
        for (s, &k) in stops(a, l).iter().zip(&m) {
            assert_ne!(k, 0);
            assert_eq!(*ids.entry(k).or_insert(s[0]), s[0]);
        }
        m
    };
    put(&mut a, b, 1000.0);
    put(&mut a, b, 3000.0);
    assert!(!a.save().windows(4).any(|w| w == b"LNB1"));
    let first = marks(&a, b);
    assert_eq!(first.len(), 4);
    a.name_bus_stops(&first, ["A", "B", "C", "D"].map(String::from).to_vec());
    put(&mut a, b, 2000.0);
    let added = marks(&a, b);
    assert_eq!(added, [first[0], first[1], added[2], first[2], first[3]]);
    a.undo();
    assert_eq!(marks(&a, b), first);
    a.redo();
    assert_eq!(marks(&a, b), added);
    put(&mut a, b, 2500.0);
    a.name_bus_stops(&[added[2], first[0]], vec!["Middle".into(), "Wrong".into()]);
    a.undo();
    let names = |a: &TrackApi, l| marks(a, l).into_iter().map(|m| a.bus_stop_name(m)).collect::<Vec<_>>();
    assert_eq!(names(&a, b), ["A", "B", "Middle", "C", "D"]);
    let redraw = |a: &mut TrackApi, x, y| assert_eq!(a.set_bus_route(b, &route(x, y)), 0, "{}", a.issues());
    redraw(&mut a, 100.0, 4500.0);
    assert_eq!(names(&a, b), ["A", "B", "Middle", "C", ""]);
    let mut reversed = marks(&a, b);
    reversed.reverse();
    redraw(&mut a, 4500.0, 100.0);
    assert_eq!(marks(&a, b), reversed);
    for x in [3190.0, 3060.0] {
        redraw(&mut a, x, 100.0);
        assert_eq!(names(&a, b), ["", "C", "Middle", "B", "A"]);
    }
    redraw(&mut a, 3000.0, 100.0);
    assert_eq!(names(&a, b), ["C", "Middle", "B", "A"]);
    for (x, y) in [(3000.0, 150.0), (3010.0, 150.0)] {
        redraw(&mut a, x, y);
        assert_eq!(names(&a, b), ["C", "Middle", "B", "A"]);
    }
    let copy = a.new_line_id();
    assert_eq!(a.copy_line(b, copy, "Copy".into(), None, None, None), 0);
    a.settle_owed();
    assert_eq!(marks(&a, copy), marks(&a, b));
    let ring = by_hand(&mut a, &square(5000.0, 0.0, 1000.0, true));
    let half = marks(&a, ring)[1];
    a.name_bus_stops(&[half], vec!["Half".into()]);
    assert_eq!(a.set_bus_spacing(ring, 0.0), 0);
    let auto = a.save();
    let mut back = api();
    assert!(back.load(&auto), "{}", back.issues());
    assert_eq!(back.save(), auto);
    a.undo();
    assert_eq!(marks(&a, ring)[1], half);
    put(&mut a, ring, 5500.0);
    assert_eq!(marks(&a, ring)[2], half);
    let saved = a.save();
    for _ in 0..2 {
        assert!(a.load(&saved), "{}", a.issues());
        assert_eq!(names(&a, b), ["C", "Middle", "B", "A"]);
        assert_eq!(names(&a, copy), names(&a, b));
        assert_eq!(names(&a, ring)[2], "Half");
        assert_eq!(a.save(), saved);
    }
    let open = by_hand(&mut a, &route(0.0, 4000.0));
    put(&mut a, open, 1000.0);
    assert_eq!(a.set_bus_stop(open, 0.0, 0.0, false), 0);
    assert_eq!(a.put_bus_stop(open, 30.0, 0.0, true, None, None), 0);
    let near = marks(&a, open)[0];
    a.name_bus_stops(&[near], vec!["Near".into()]);
    for far in [4200.0, 4300.0] {
        assert_eq!(a.set_bus_route(open, &route(0.0, far)), 0);
        assert!(a.bus_first_off(open));
        assert_eq!(marks(&a, open)[0], near);
        assert_eq!(names(&a, open)[0], "Near");
    }
}

/// T-8198: shift click puts a stop on for one direction, then on that stop goes the way out, the way back, both.
#[test]
fn shift_click_makes_a_bus_stop_serve_one_direction() {
    use crate::track::net::{pack_only, ALIGHT_ONLY, BOARD_ONLY};
    let turn = |a: &mut TrackApi, b: u32, x: f64, y: f64, as_shown: u8| {
        assert_eq!(a.bus_stop_turn(b, x, y), as_shown, "at {x}, {y}");
        assert_eq!(a.turn_bus_stop(b, x, y), 0, "{}", a.issues());
    };
    // a one-way loop: the road out and back shared, 10 m apart and 20 m apart
    for apart in [0.0, 10.0, 20.0] {
        let mut a = api();
        let mut route = out_round_and_back(apart);
        route[19] = 0.0;
        let b = by_hand(&mut a, &route);
        let there = |a: &TrackApi| degrees_at(a, b, 1000.0, 0.5 * apart);
        assert_eq!(a.put_bus_stop(b, 1000.0, 0.0, false, None, Some(0.0)), 0, "{}", a.issues());
        let east = there(&a);
        assert_eq!(east, vec![Some(0)], "the way out alone, {apart} m apart");
        // redrawn, run both ways and back, and saved: the same direction on the road
        assert_eq!(a.set_bus_route(b, &route), 0, "{}", a.issues());
        assert_eq!(there(&a), east, "redrawn");
        assert_eq!(a.set_line_one_way(b, false), 0, "{}", a.issues());
        assert_eq!(there(&a), vec![Some(0); 2], "run both ways, a bus each way round comes by going east");
        assert_eq!(a.set_line_one_way(b, true), 0, "{}", a.issues());
        assert_eq!(there(&a), east, "one way again");
        let saved = a.save();
        let mut back = api();
        assert!(back.load(&saved), "{}", back.issues());
        assert_eq!(there(&back), east, "loaded");
        assert_eq!(places(&back, b), places(&a, b));
        assert_eq!(back.save(), saved);
        // the stop for the way back stands anywhere beside it, by a shift click; the same way it is too close
        assert_eq!(a.bus_stop_try(b, 1020.0, apart, false, None, Some(0.0))[3], 0.0);
        assert_eq!(a.put_bus_stop(b, 1020.0, apart, false, None, Some(0.0)), 0, "{}", a.issues());
        let mut pair = there(&a);
        pair.sort();
        assert_eq!(pair, vec![Some(0), Some(180)]);
        // boarding only at the one for the way back is that stop's alone, saved too, and goes with it
        let marks = |a: &TrackApi| a.line_stop_only(b).chunks_exact(2).map(|m| m[0]).collect::<Vec<_>>();
        let beside = bus_stop_ids(&a, b, 1020.0);
        let back_way = ways(&a, b).iter().find(|w| w.1.cos() < -0.9 && beside.contains(&w.0)).unwrap().0;
        assert_eq!(a.set_stop_only(b, back_way, 0, crate::track::net::BOARD_ONLY), 0, "{}", a.issues());
        assert_eq!(marks(&a), vec![back_way], "{apart} m apart");
        assert!(back.load(&a.save()), "{}", back.issues());
        assert_eq!(marks(&back), vec![back_way], "loaded");
        assert_eq!(back.set_bus_stop(b, 1020.0, apart, false), 0, "{}", back.issues());
        assert_eq!((there(&back), marks(&back)), (east.clone(), vec![]), "{apart} m apart");
        a.undo();
        let full = places(&a, b);
        assert_eq!(a.bus_stop_try(b, 1010.0, 0.0, false, None, Some(0.0))[3], 2.0, "a third is too close to one or the other");
        assert_eq!(a.put_bus_stop(b, 1010.0, 0.0, false, None, Some(0.0)), 0, "{}", a.issues());
        assert_eq!(a.bus_stop_turn(b, 1000.0, 0.0), 0, "and neither can turn");
        assert_eq!(a.turn_bus_stop(b, 1000.0, 0.0), 0, "{}", a.issues());
        assert_eq!(places(&a, b), full);
        a.undo();
        assert_eq!(there(&a), east, "undone in one step");
        turn(&mut a, b, 1000.0, 0.0, 2);
        assert_eq!(there(&a), vec![Some(180)], "the way back alone");
        turn(&mut a, b, 1000.0, apart, 3);
        assert_eq!(there(&a), vec![None, None], "both");
        // a line of stops both ways, as every older save's: the mark is on both passes, and saved as it was before T-8198
        let mark = bus_stop_ids(&a, b, 1000.0);
        assert_eq!(a.set_stop_only(b, mark[1], 0, crate::track::net::BOARD_ONLY), 0, "{}", a.issues());
        assert_eq!(marks(&a), mark);
        let older = a.save();
        assert!(!older.windows(4).any(|w| w == b"LBW1"), "nothing one way, no block");
        assert!(back.load(&older), "{}", back.issues());
        assert_eq!((marks(&back), back.save() == older), (mark, true));
        a.undo();
        turn(&mut a, b, 1000.0, 0.0, 1);
        assert_eq!(there(&a), east);
        let marked = bus_stop_ids(&a, b, 1000.0);
        assert_eq!(a.set_stop_only(b, marked[0], 0, crate::track::net::BOARD_ONLY), 0, "{}", a.issues());
        turn(&mut a, b, 1000.0, 0.0, 2);
        assert_eq!(marks(&a), bus_stop_ids(&a, b, 1000.0), "turned, it stays boarding only");
        // a click takes it out; where the buses come by one way only, and at the line's end, a shift click is a click
        assert_eq!(a.set_bus_stop(b, 1000.0, 0.0, false), 0, "{}", a.issues());
        assert!(there(&a).is_empty());
        assert!(a.bus_stop_try(b, 3000.0, 400.0, false, None, Some(0.0)).len() == 3);
        assert_eq!(a.put_bus_stop(b, 3000.0, 400.0, false, None, Some(0.0)), 0, "{}", a.issues());
        assert_eq!((a.bus_stop_turn(b, 3000.0, 400.0), a.bus_stop_turn(b, 0.0, 0.0)), (0, 0));
    }

    // the roads 20 m apart moved over, so that the old way back is now nearest the way out: each stop stays on its own road,
    // and the mark on its stop
    let west = std::f64::consts::PI;
    let mut a = api();
    let mut route = out_round_and_back(20.0);
    route[19] = 0.0;
    let b = by_hand(&mut a, &route);
    // (from the place on the way out another line's stop has drawn the pointer to, the road under the pointer decides)
    assert_eq!(a.put_bus_stop(b, 1020.0, 0.0, false, None, Some(west)), 0, "{}", a.issues());
    assert_eq!(degrees_at(&a, b, 1020.0, 10.0), vec![Some(180)]);
    let id = bus_stop_ids(&a, b, 1020.0)[0];
    assert_eq!(a.set_stop_only(b, id, 0, crate::track::net::BOARD_ONLY), 0, "{}", a.issues());
    assert_eq!(a.put_bus_stop(b, 1000.0, 0.0, false, None, Some(0.0)), 0, "{}", a.issues());
    let moved = [0.0, 0.0, 1.0, 100.0, 12.0, 1.0, 3000.0, 12.0, 1.0, 3000.0, 1000.0, 1.0, 2000.0, 1000.0, 1.0, 2000.0, 32.0, 1.0, 100.0, 32.0, 1.0, 0.0, 0.0, 1.0];
    assert_eq!(a.set_bus_route(b, &moved), 0, "{}", a.issues());
    let at = |a: &TrackApi| places(a, b).into_iter().filter(|p| (900..1100).contains(&p.0)).map(|p| (p.0, p.1)).collect::<Vec<_>>();
    assert_eq!(at(&a), vec![(1000, 12), (1020, 32)]);
    assert_eq!(degrees_at(&a, b, 1010.0, 22.0), vec![Some(0), Some(180)]);
    assert_eq!(a.line_stop_only(b), vec![ids_at(&a, b, 1020, 32)[0], crate::track::net::BOARD_ONLY as u32]);

    // the other direction at a one way stop's very point: that stop serves both ways
    let mut a = api();
    let b = by_hand(&mut a, &[0.0, 0.0, 1.0, 4000.0, 0.0, 1.0]);
    assert_eq!(a.put_bus_stop(b, 1000.0, 0.0, false, None, Some(0.0)), 0, "{}", a.issues());
    assert_eq!(a.bus_stop_try(b, 1000.0, 0.0, false, None, Some(0.0))[3..], vec![3.0, 1000.0, 0.0]);
    assert_eq!(a.put_bus_stop(b, 1000.0, 0.0, false, None, Some(0.0)), 0, "{}", a.issues());
    assert_eq!(degrees_at(&a, b, 1000.0, 0.0), vec![None]);
    // homes walk to a stop from halfway to the next one its buses make, the farther of the two directions'
    assert_eq!(a.set_bus_stop(b, 1000.0, 0.0, false), 0, "{}", a.issues());
    for (x, one_way) in [(300.0, true), (320.0, true), (620.0, false)] {
        assert_eq!(if one_way { a.put_bus_stop(b, x, 0.0, false, None, Some(0.0)) } else { a.set_bus_stop(b, x, 0.0, true) }, 0, "{}", a.issues());
    }
    assert_eq!(degrees_at(&a, b, 310.0, 0.0), vec![Some(0), Some(180)]);
    let plan = crate::track::bus::plan_route(&a.w.net, b, a.w.net.line_bus[b as usize].as_ref().unwrap(), false);
    let road = |x: f64| x * plan.len / 4000.0;
    let covers: Vec<_> = plan.stops.iter().take(3).map(|s| s.cover.unwrap().map(|m| m.round())).collect();
    assert_eq!(covers, [[0.0, road(160.0)], [road(150.0), road(460.0)], [road(160.0), road(470.0)]].map(|c| c.map(f64::round)));

    // a right-angled corner on the shared road: the way out and the way back are exact opposites there too
    let mut a = api();
    let corner = [0.0, 0.0, 1.0, 1000.0, 0.0, 1.0, 1000.0, 1000.0, 1.0, 2000.0, 1000.0, 1.0, 2000.0, 2000.0, 1.0, 1000.0, 2000.0, 1.0, 1000.0, 1000.0, 1.0, 1000.0, 0.0, 1.0, 0.0, 0.0, 1.0];
    let b = by_hand(&mut a, &corner);
    assert_eq!(a.put_bus_stop(b, 1000.0, 0.0, false, None, Some(0.0)), 0, "{}", a.issues());
    assert_eq!(degrees_at(&a, b, 1000.0, 0.0), vec![Some(45)]);
    turn(&mut a, b, 1000.0, 0.0, 2);
    assert_eq!(degrees_at(&a, b, 1000.0, 0.0), vec![Some(225)]);
    turn(&mut a, b, 1000.0, 0.0, 3);
    assert_eq!(degrees_at(&a, b, 1000.0, 0.0), vec![None, None]);

    // a road driven three times, out, back and out again: the first and the third time go together
    let mut a = api();
    let thrice = [0.0, 0.0, 1.0, 2000.0, 0.0, 1.0, 2000.0, 300.0, 1.0, 2300.0, 300.0, 1.0, 2300.0, 6.0, 1.0, 500.0, 6.0, 1.0, 500.0, -300.0, 1.0, 200.0, -300.0, 1.0, 200.0, 12.0, 1.0, 2600.0, 12.0, 1.0, 2600.0, 3000.0, 1.0, 0.0, 3000.0, 1.0, 0.0, 0.0, 1.0];
    let b = by_hand(&mut a, &thrice);
    assert_eq!(a.put_bus_stop(b, 1000.0, 0.0, false, None, Some(0.0)), 0, "{}", a.issues());
    assert_eq!(degrees_at(&a, b, 1000.0, 6.0), vec![Some(0); 2]);
    turn(&mut a, b, 1000.0, 0.0, 2);
    assert_eq!(degrees_at(&a, b, 1000.0, 6.0), vec![Some(180)]);

    // at a station, by the way out and the way back 10 m apart: one direction of it, on the loop's only stop too, and a
    // copy of the line keeps it
    for closed in [true, false] {
        let mut a = api();
        a.set_cash(1e9);
        assert_eq!(a.add_route(&[0.0, 0.0, 500.0, 60.0, 0.0, 0.0, 0.0, 1500.0, 60.0, 0.0], &[], 2, false), 0, "{}", a.issues());
        assert_eq!(a.add_station(2, 0, 1000.0, 60.0, 200, "S".into()), 0, "{}", a.issues());
        let st = a.last_stations()[0];
        let route = if closed { out_round_and_back(10.0).to_vec() } else { vec![0.0, 0.0, 1.0, 4000.0, 0.0, 1.0] };
        let route = if closed { [&route[..19], &[0.0, 1.0]].concat() } else { route };
        let b = by_hand(&mut a, &route);
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        assert_eq!(a.put_bus_stop(b, 1000.0, 0.0, false, Some(st), Some(0.0)), 0, "{}", a.issues());
        let way = |a: &TrackApi, l: u32| ways(a, l).iter().find(|w| w.0 == st).map(|w| ((w.1.to_degrees() / 5.0).round() as i64 * 5).rem_euclid(360));
        assert_eq!(way(&a, b), Some(0));
        let counted = |a: &TrackApi| a.station_departure_counts(&[st], 0.0, 86_400.0).iter().sum::<f64>();
        let one = counted(&a);
        assert!(one > 0.0);
        if closed {
            assert_eq!(a.set_bus_stop(b, 3000.0, 1000.0, false), 0, "{}", a.issues());
            assert_eq!(places(&a, b).len(), 3, "the station's is the one stop between the ends");
        }
        let c = a.new_line_id();
        assert_eq!(a.copy_line(b, c, "B2".into(), None, Some(vec![480, 600, 1200]), None), 0, "{}", a.issues());
        a.settle_owed();
        assert_eq!(way(&a, c), Some(0), "copied");
        assert_eq!(a.remove_line(c), 0, "{}", a.issues());
        turn(&mut a, b, 1000.0, 0.0, 2);
        if !closed {
            assert_eq!(way(&a, b), Some(180));
            assert_eq!(counted(&a), one);
            turn(&mut a, b, 1000.0, 0.0, 3);
            assert_eq!(way(&a, b), None);
            assert!(counted(&a) > 1.9 * one, "the buses of both directions leave from it again");
        }
    }

    // a line run out and back over one road: the way back drives by the stop, in less time than with it
    let mut a = api();
    a.set_cash(1e9);
    let b = by_hand(&mut a, &[0.0, 0.0, 1.0, 4000.0, 0.0, 1.0]);
    assert_eq!(a.construct_line(b), 0, "{}", a.issues());
    for x in [1000.0, 2000.0] {
        assert_eq!(a.set_bus_stop(b, x, 0.0, true), 0, "{}", a.issues());
    }
    let (out, back) = (a.stop_times(b, 0, 0), a.stop_times(b, 1, 0));
    let id = ids_at(&a, b, 1000, 0)[0];
    turn(&mut a, b, 1000.0, 0.0, 1);
    assert_eq!(degrees_at(&a, b, 1000.0, 0.0), vec![Some(0)]);
    assert_eq!(a.line_stop_runs(b), vec![id, 1]);
    assert_eq!(a.stop_times(b, 0, 0), out, "the way out as it was");
    let passing = a.stop_times(b, 1, 0);
    assert_eq!(passing.len(), back.len(), "it keeps its place in both runs");
    let end = |t: &[f64]| t[t.len() - 1];
    assert!(end(&passing) < end(&back) - 10.0, "{passing:?} {back:?}");
    let left = |run: f64| a.station_departures(b, id, 0.0, 86_400.0).chunks_exact(3).filter(|c| c[0] == run).count();
    assert!(left(0.0) > 0);
    assert_eq!(left(1.0), 0, "no departure where it drives by");
    let span = a.line_span(b);
    assert_eq!(span.len() % 8, 0);
    for q in span.chunks_exact(8) {
        let passed: Vec<usize> = (0..8).filter(|&k| q[k] == crate::shared::SPAN_PASS).collect();
        assert_eq!(passed, [4 + 2], "nobody boards or disembarks there on the way back, and everywhere else they do");
    }
    // the other direction 20 m on, a click still takes one out, and drawn from its other end it keeps its direction
    assert_eq!(a.put_bus_stop(b, 1020.0, 0.0, false, None, Some(0.0)), 0, "{}", a.issues());
    assert_eq!(degrees_at(&a, b, 1010.0, 0.0), vec![Some(0), Some(180)]);
    assert_eq!(a.set_bus_route(b, &[4000.0, 0.0, 1.0, 0.0, 0.0, 1.0]), 0, "{}", a.issues());
    assert_eq!(degrees_at(&a, b, 1010.0, 0.0), vec![Some(180), Some(0)]);
    assert_eq!(a.set_bus_stop(b, 1020.0, 0.0, false), 0, "{}", a.issues());
    assert_eq!(degrees_at(&a, b, 1010.0, 0.0), vec![Some(0)]);
    // the line's first stop serves both ways, the start taken out too
    assert_eq!(a.bus_stop_turn(b, 4000.0, 0.0), 0);
    assert_eq!(a.set_bus_stop(b, 4000.0, 0.0, false), 0, "{}", a.issues());
    assert_eq!(a.set_bus_stop(b, 2000.0, 0.0, false), 0, "{}", a.issues());
    assert_eq!((a.bus_stop_turn(b, 1000.0, 0.0), degrees_at(&a, b, 1000.0, 0.0)), (0, vec![None]));

    // two stops for opposite directions that come to be at one point of the road are one stop for both ways: facing each
    // other on roads 20 m apart, and the route drawn again out and back over one street
    let mut a = api();
    let loop_of = |apart: f64| { let mut r = out_round_and_back(apart); r[19] = 0.0; r };
    let b = by_hand(&mut a, &loop_of(20.0));
    for (y, toward) in [(0.0, 0.0), (20.0, west)] {
        assert_eq!(a.put_bus_stop(b, 1000.0, y, false, None, Some(toward)), 0, "{}", a.issues());
    }
    assert_eq!(degrees_at(&a, b, 1000.0, 10.0), vec![Some(0), Some(180)], "a stop each");
    assert_eq!(a.set_bus_route(b, &loop_of(0.0)), 0, "{}", a.issues());
    assert_eq!(degrees_at(&a, b, 1000.0, 0.0), vec![None, None], "one stop, made on the way out and on the way back");
    assert_eq!(a.bus_stop_try(b, 1000.0, 0.0, false, None, Some(0.0))[3], 2.0);
    assert_eq!(a.turn_bus_stop(b, 1000.0, 0.0), 0, "{}", a.issues());
    assert_eq!(degrees_at(&a, b, 1000.0, 0.0), vec![Some(0)], "it turns as one");
    a.undo();
    assert_eq!(a.set_bus_stop(b, 1000.0, 0.0, false), 0, "{}", a.issues());
    assert!(degrees_at(&a, b, 1000.0, 0.0).is_empty(), "and one click takes it out");
    // 0.9 m apart, on a line drawn again to run out and back over that street
    let b = by_hand(&mut a, &loop_of(20.0));
    for (x, y, toward) in [(1000.0, 0.0, 0.0), (1000.9, 20.0, west)] {
        assert_eq!(a.put_bus_stop(b, x, y, false, None, Some(toward)), 0, "{}", a.issues());
    }
    assert_eq!(a.set_bus_route(b, &[0.0, 0.0, 1.0, 4000.0, 0.0, 1.0]), 0, "{}", a.issues());
    assert_eq!(degrees_at(&a, b, 1000.0, 0.0), vec![None], "one stop");

    // 50 m apart on one street, and a station built between them
    let mut a = api();
    a.set_cash(1e9);
    let b = by_hand(&mut a, &[0.0, 0.0, 1.0, 4000.0, 0.0, 1.0]);
    for x in [1000.0, 1050.0] {
        assert_eq!(a.put_bus_stop(b, x, 0.0, false, None, Some(0.0)), 0, "{}", a.issues());
    }
    assert_eq!(a.turn_bus_stop(b, 1050.0, 0.0), 0, "{}", a.issues());
    assert_eq!(degrees_at(&a, b, 1025.0, 0.0), vec![Some(0), Some(180)]);
    let out_back = ways(&a, b);
    assert_eq!(out_back.len(), 2, "{out_back:?}");
    for (id, run, kind) in [(out_back[0].0, 0, BOARD_ONLY), (out_back[1].0, 1, ALIGHT_ONLY)] {
        assert_eq!(a.set_stop_only(b, id, run, kind), 0, "{}", a.issues());
    }
    assert_eq!(a.add_route(&[0.0, 0.0, 500.0, 60.0, 0.0, 0.0, 0.0, 1500.0, 60.0, 0.0], &[], 2, false), 0, "{}", a.issues());
    assert_eq!(a.add_station(2, 0, 1020.0, 60.0, 200, "S".into()), 0, "{}", a.issues());
    let st = a.last_stations()[0];
    a.settle_owed();
    assert_eq!(stops(&a, b).iter().filter(|c| c[0] as u32 == st).count(), 1);
    assert_eq!(a.line_stop_runs(b), Vec::<u32>::new(), "buses both ways stop at the station");
    assert!(ways(&a, b).is_empty());

    // a boarding-only setting is kept per run, so a stop that turns takes it to the run that now stops there, and so does a line
    // drawn again from its other end
    let (ahead, reversed) = ([0.0, 0.0, 1.0, 4000.0, 0.0, 1.0], [4000.0, 0.0, 1.0, 0.0, 0.0, 1.0]);
    for station in [false, true] {
        let mut a = api();
        a.set_cash(1e9);
        let b = by_hand(&mut a, &ahead);
        if station {
            assert_eq!(a.add_route(&[0.0, 0.0, 500.0, 60.0, 0.0, 0.0, 0.0, 1500.0, 60.0, 0.0], &[], 2, false), 0, "{}", a.issues());
            assert_eq!(a.add_station(2, 0, 1000.0, 60.0, 200, "S".into()), 0, "{}", a.issues());
            a.settle_owed();
        }
        assert_eq!(a.put_bus_stop(b, 1000.0, 0.0, false, None, Some(0.0)), 0, "{}", a.issues());
        let id = |a: &TrackApi| ids_at(a, b, 1000, 0)[0];
        assert_eq!(a.w.net.is_station(id(&a)), station);
        let only = |a: &TrackApi| a.line_stop_only(b).chunks_exact(2).map(|m| (m[0] == id(a), m[1] as u8)).collect::<Vec<_>>();
        assert_eq!(a.set_stop_only(b, id(&a), 0, BOARD_ONLY), 0, "{}", a.issues());
        assert_eq!(only(&a), [(true, pack_only(BOARD_ONLY, 0))]);
        // the way out, the way back, both, and the way out again
        for kinds in [pack_only(0, BOARD_ONLY), pack_only(BOARD_ONLY, BOARD_ONLY), pack_only(BOARD_ONLY, 0)] {
            assert_eq!(a.turn_bus_stop(b, 1000.0, 0.0), 0, "{}", a.issues());
            assert_eq!(only(&a), [(true, kinds)], "station: {station}");
        }
        assert_eq!(a.set_bus_route(b, &reversed), 0, "{}", a.issues());
        assert_eq!(degrees_at(&a, b, 1000.0, 0.0), vec![Some(0)]);
        assert_eq!(only(&a), [(true, pack_only(0, BOARD_ONLY))], "drawn from the other end, station: {station}");
        assert_eq!(a.set_bus_route(b, &[4000.0, 0.0, 1.0, 100.0, 0.0, 1.0]), 0, "{}", a.issues());
        assert_eq!(only(&a), [(true, pack_only(0, BOARD_ONLY))], "drawn shorter, it stays");
        // a stop both ways with a setting for each way
        assert_eq!(a.set_bus_stop(b, 1000.0, 0.0, false), 0, "{}", a.issues());
        assert_eq!(a.set_bus_stop(b, 1000.0, 0.0, true), 0, "{}", a.issues());
        for (run, kind) in [(0, BOARD_ONLY), (1, ALIGHT_ONLY)] {
            assert_eq!(a.set_stop_only(b, id(&a), run, kind), 0, "{}", a.issues());
        }
        assert_eq!(a.set_bus_route(b, &ahead), 0, "{}", a.issues());
        assert_eq!(only(&a), [(true, pack_only(ALIGHT_ONLY, BOARD_ONLY))], "each way keeps its own");
        // turned to one way it has that way's alone, and with that cleared none comes back
        assert_eq!(a.turn_bus_stop(b, 1000.0, 0.0), 0, "{}", a.issues());
        assert_eq!(only(&a), [(true, pack_only(ALIGHT_ONLY, 0))]);
        assert_eq!(a.set_stop_only(b, id(&a), 0, 0), 0, "{}", a.issues());
        for _ in 0..2 {
            assert_eq!(a.turn_bus_stop(b, 1000.0, 0.0), 0, "{}", a.issues());
            assert_eq!(only(&a), [], "station: {station}");
        }
    }
}

#[test]
fn a_one_way_ferry_loop_serves_every_port_one_way() {
    let mut a = api();
    let (p, q, r) = (port(&mut a, 0.0, 0.0, "A"), port(&mut a, 4000.0, 0.0, "B"), port(&mut a, 2000.0, 3000.0, "C"));
    let route = [0.0, 0.0, K_PORT as f64, 8.0, 4000.0, 0.0, K_PORT as f64, 8.0, 2000.0, 3000.0, K_PORT as f64, 8.0, 1000.0, 1500.0, K_ROUTE as f64, 8.0, 0.0, 0.0, K_PORT as f64, 8.0];
    let l = a.new_line_id();
    assert_eq!(a.set_ferry_line(l, &[p, q, r, p], &route, 900, 1200, 1800, 0x1f77b4, "Ferry 1".into()), 0, "{}", a.issues());
    let w = ways(&a, l);
    assert_eq!(w.iter().map(|x| x.0).collect::<Vec<_>>(), vec![p, q, r]);
    check_owed_loop(&mut a, l, &w);
    assert!(w[1].1.abs() > 1.0 && (w[1].1 - (3000.0f64).atan2(-2000.0)).abs() < 1e-6, "B heads on to C: {}", w[1].1);
    assert_eq!(a.set_line_one_way(l, false), 0, "{}", a.issues());
    assert!(ways(&a, l).is_empty());
}

/// T-3131: a route drawn out and back by hand along one road (the passes 15 m apart, no loop-back) gets a hand stop
/// on both passes; a stop on the lone far end stays one; taking either pass out takes both.
#[test]
fn stops_by_hand_on_a_route_drawn_out_and_back_serve_both_passes() {
    let mut a = api();
    let b = a.new_line_id();
    let route = [0.0, 0.0, 1.0, 3000.0, 0.0, 1.0, 3000.0, 15.0, 1.0, 0.0, 15.0, 1.0];
    assert_eq!(a.set_bus_line(b, &route, 480, 600, 1200, 0x2d7dd2, "B1".into()), 0, "{}", a.issues());
    assert_eq!(a.set_bus_hand(b), 0, "{}", a.issues());
    assert_eq!(a.set_bus_stop(b, 1000.0, 5.0, true), 0, "{}", a.issues());
    let at = places(&a, b);
    assert_eq!(at.iter().filter(|p| p.0 == 1000).count(), 2, "{at:?}");
    assert_eq!(a.set_bus_stop(b, 1000.0, 5.0, false), 0, "{}", a.issues());
    assert!(places(&a, b).iter().all(|p| p.0 != 1000), "both passes go");
}
