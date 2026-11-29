//! T-3348 stage 1: per-direction stops.

use super::*;

fn api(right_hand: bool) -> TrackApi {
    let mut a = TrackApi::new(-73.985, 40.758, right_hand);
    a.set_cash(1e9);
    a
}
fn free(x: f64, y: f64) -> [f64; 5] {
    [0.0, 0.0, x, y, 0.0]
}
fn ends(a: [f64; 5], b: [f64; 5]) -> Vec<f64> {
    a.iter().chain(b.iter()).copied().collect()
}
fn node_near(a: &TrackApi, x: f64, y: f64) -> u32 {
    let n = &a.w.net;
    let d = |k: u32| (n.node_x[k as usize] - x).hypot(n.node_y[k as usize] - y);
    (0..n.node_count() as u32).filter(|&k| n.node_ok(k)).min_by(|&p, &q| d(p).total_cmp(&d(q))).unwrap()
}
fn at_node(a: &TrackApi, n: u32) -> [f64; 5] {
    [1.0, n as f64, a.w.net.node_x[n as usize], a.w.net.node_y[n as usize], 0.0]
}
/// A station splitting the track nearest (x, y), at its point nearest.
fn station_near(a: &mut TrackApi, x: f64, y: f64) -> u32 {
    let n = &a.w.net;
    let e = (0..n.edge_count() as u32).filter(|&e| n.edge_ok(e)).min_by(|&p, &q| n.project(p, x, y).1.total_cmp(&n.project(q, x, y).1)).unwrap();
    let (px, py, _) = crate::track::geom::pos_at(n.edge_pieces(e), n.project(e, x, y).0);
    assert_eq!(a.add_station(2, e, px, py, 120, "S".into()), 0, "{}", a.issues());
    a.settle_owed(); // T-4272: its services after its answer
    node_near(a, px, py)
}
fn end_station(a: &mut TrackApi, x: f64, y: f64) -> u32 {
    let n = node_near(a, x, y);
    assert_eq!(a.add_station(1, n, x, y, 200, "T".into()), 0, "{}", a.issues());
    a.settle_owed();
    n
}
fn svc_stop(a: &TrackApi, l: u32, run: usize, k: usize) -> u32 {
    a.w.svc.lines[l as usize].stop_node(run, k).unwrap()
}

/// Her case (Anita 2026-11-13, reports/t3348-split-legs.png): a double splits into two one-way
/// singles about 150 m apart, a station on each leg, and they rejoin as double. A two-way line
/// listing one of them runs without turning back, whichever leg the click was on, on both running
/// sides. (Pairs side by side, one stop served each way at its own platform: oneleg_tests.rs.)
/// T-3962: the track chip's only row (`line_stop_picks`): run 0's heading, each run's station (None: it passes), each
/// run's choices.
fn chip_row(a: &TrackApi, l: u32) -> (f64, [Option<u32>; 2], [Vec<u32>; 2]) {
    let c = a.line_stop_picks(l);
    assert_eq!(c.first(), Some(&1.0), "one row, the middle stop: {c:?}");
    let st = |x: f64| (x >= 0.0).then_some(x as u32);
    let n0 = c[4] as usize;
    let c0: Vec<u32> = c[5..5 + n0].iter().map(|&x| x as u32).collect();
    let n1 = c[5 + n0] as usize;
    let c1: Vec<u32> = c[6 + n0..6 + n0 + n1].iter().map(|&x| x as u32).collect();
    assert_eq!(c.len(), 6 + n0 + n1, "one row: {c:?}");
    (c[1], [st(c[2]), st(c[3])], [c0, c1])
}

/// Her split (Anita 2026-11-13): a double splits into two one-way singles about 150 m apart and rejoins, a station on each
/// leg. `rail` 2: double track at the ends, the legs set to run one way each; 1: single track throughout, both legs
/// two-way. Returns the world, the two end stations and the two leg stations (north, south).
fn split_world(right_hand: bool, rail: u8) -> (TrackApi, u32, u32, u32, u32) {
    let mut a = api(right_hand);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], rail, false), 0, "{}", a.issues());
    assert_eq!(a.add_route(&ends(free(4000.0, 0.0), free(6000.0, 0.0)), &[], rail, false), 0, "{}", a.issues());
    let (j0, j1) = (node_near(&a, 2000.0, 0.0), node_near(&a, 4000.0, 0.0));
    for y in [75.0, -75.0] {
        assert_eq!(a.add_route(&ends(at_node(&a, j0), at_node(&a, j1)), &[3000.0, y, 0.0, 0.0], 1, false), 0, "{}", a.issues());
    }
    if rail == 2 {
        // the player sets the leg the tool left two-way to run the other way from its pair
        let net = &a.w.net;
        let legs: Vec<u32> = (0..net.edge_count() as u32).filter(|&e| net.edge_ok(e) && net.edge_tracks[e as usize] == 1).collect();
        assert_eq!(legs.len(), 2);
        let east = |net: &crate::track::net::Network, e: u32, w: u8| (net.node_x[net.edge_a[e as usize] as usize] < net.node_x[net.edge_b[e as usize] as usize]) == (w == 1);
        // and sets both, since a way only inferred stops at a station (`derive_ways`)
        let k = (0..2).find(|&k| net.edge_way(legs[k]) == 0).unwrap_or(0);
        let o = legs[1 - k];
        let ow = net.edge_way(o);
        let want_east = !east(net, o, ow);
        let w = if east(net, legs[k], 1) == want_east { 1 } else { 2 };
        assert_eq!(a.set_edge_oneway(legs[k], w), 0, "{}", a.issues());
        assert_eq!(a.set_edge_oneway(o, ow), 0, "{}", a.issues());
        let net = &a.w.net;
        let ways: Vec<u8> = legs.iter().map(|&e| net.edge_way(e)).collect();
        assert!(ways.iter().all(|&w| w != 0) && east(net, legs[0], ways[0]) != east(net, legs[1], ways[1]), "right hand {right_hand}: legs run one way each, {ways:?}");
    }
    let (p, q) = (end_station(&mut a, 0.0, 0.0), end_station(&mut a, 6000.0, 0.0));
    let (n, s) = (station_near(&mut a, 3000.0, 75.0), station_near(&mut a, 3000.0, -75.0));
    (a, p, q, n, s)
}

#[test]
fn t3348_split_legs_stop_each_way_on_its_own_leg() {
    for right_hand in [true, false] {
        let (mut a, p, q, n, s) = split_world(right_hand, 2);
        let wy = |k: u32| a.w.net.node_ports[k as usize].ends().iter().map(|&c| (a.w.net.edge_way(c >> 1), a.w.net.oneway_of(c >> 1))).collect::<Vec<_>>();
        assert!(a.w.net.way_limited(n) && a.w.net.way_limited(s), "right hand {right_hand}: {:?} {:?}", wy(n), wy(s));
        for click in [n, s] {
            let l = a.new_line_id();
            assert_eq!(a.set_line_with_trains(l, &[p, q], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
            assert_eq!(a.add_stop(l, click), 0, "right hand {right_hand}: {}", a.issues());
            let net = &a.w.net;
            assert!(!net.line_broken[l as usize]);
            let stops = net.line_stops(l).to_vec();
            assert_eq!(stops.len(), 3, "one stop at the pair: {stops:?}");
            let mid = stops[1];
            assert_eq!(mid, click, "right hand {right_hand}: the station clicked");
            // T-3960 (Anita's decision 3, 11-21): one click makes a two-way stop, the run its leg does not
            // carry stopping at the other leg's station, picked at the click and stored
            let other = if click == n { s } else { n };
            assert_eq!(net.line_picks(l), &[(click, other)], "right hand {right_hand}");
            assert!(net.line_path(l).iter().all(|&e| net.dir_ok(e)));
            assert!(net.path_reversals(net.line_path(l)).is_empty(), "no turn back on the way out");
            let (back_stops, back) = net.back_run(l).unwrap();
            assert!(net.path_reversals(&back).is_empty(), "no turn back on the way back");
            assert_eq!(back_stops.len(), 3);
            let ls = &a.w.svc.lines[l as usize];
            assert!(ls.ok, "the service builds");
            let at = [svc_stop(&a, l, 0, 1), svc_stop(&a, l, 1, 1)];
            assert!(at.contains(&n) && at.contains(&s), "right hand {right_hand}: each run at its own leg, {at:?}");
            assert!(ls.runs.iter().all(|r| !r.passes(1)), "right hand {right_hand}: served both ways");
            assert!(a.line_stop_ways(l).is_empty(), "a full dot");
            assert!(a.w.net.check_line(l).is_ok());
            // T-3962: the stop list's track chip: the two runs at the two legs' stations, each the only choice its way;
            // the other leg's way can't take the clicked station, and picking what it has changes nothing
            let chip = a.line_stop_picks(l);
            assert_eq!(chip.len(), 8, "{chip:?}");
            let (th, at) = (chip[1], [chip[2] as u32, chip[3] as u32]);
            assert_eq!(chip[0], 1.0);
            assert!(at.contains(&n) && at.contains(&s) && chip[4] == 1.0 && chip[6] == 1.0, "right hand {right_hand}: {chip:?}");
            let (out, back) = (at[0], at[1]);
            assert_eq!(a.set_stop_pick(l, click, th, out), 1);
            assert_eq!(a.set_stop_pick(l, click, th + std::f64::consts::PI, back), 1);
            assert_ne!(a.set_stop_pick(l, click, th, back), 0, "a station that doesn't serve that way is refused");
            assert_eq!(a.w.net.line_picks(l), &[(click, other)]);
            // saved and loaded, the pick stays
            let back_in = crate::track::save::decode(&crate::track::save::encode(&a.w.net)).unwrap();
            assert_eq!(back_in.line_picks(l), &[(click, other)]);
            // shift-clicked, it is one way again (served by its own leg's run alone); again, both ways
            assert_eq!(a.one_way_stop(l, click), 0, "{}", a.issues());
            assert!(a.w.net.line_picks(l).is_empty());
            assert_eq!(a.w.svc.lines[l as usize].runs.iter().filter(|r| r.passes(1)).count(), 1, "right hand {right_hand}: served one way");
            // T-3962: the chip offers the other leg's station to the way that passes; picked, both ways again, one undo
            let (th, at, choices) = chip_row(&a, l);
            let r = (0..2).find(|&r| at[r].is_none()).expect("a way passes");
            assert_eq!((at[1 - r], &choices[r][..]), (Some(click), &[other][..]), "right hand {right_hand}");
            assert_eq!(a.set_stop_pick(l, click, th + if r == 1 { PI } else { 0.0 }, other), 0, "{}", a.issues());
            assert_eq!(a.w.net.line_picks(l), &[(click, other)]);
            assert!(a.w.svc.lines[l as usize].runs.iter().all(|r| !r.passes(1)));
            assert_eq!(a.undo(), 0);
            assert!(a.w.net.line_picks(l).is_empty());
            assert_eq!(a.one_way_stop(l, click), 0, "{}", a.issues());
            assert_eq!(a.w.net.line_picks(l), &[(click, other)]);
            // the other leg's station removed, nothing else stands in: the run passes, and the line runs
            assert_eq!(a.remove_station(other), 0, "{}", a.issues());
            a.settle_owed();
            assert!(a.w.net.line_picks(l).is_empty() && !a.w.net.line_broken[l as usize]);
            assert_eq!(a.w.svc.lines[l as usize].runs.iter().filter(|r| r.passes(1)).count(), 1);
            assert_eq!(a.undo(), 0);
            assert_eq!(a.w.net.line_picks(l), &[(click, other)], "undo puts the station and the pick back");
            assert_eq!(a.remove_line(l), 0, "{}", a.issues());
        }
    }
}

/// T-4678: her split with single track throughout, both legs two-way: Shift-click on each leg's station makes a one-way
/// stop at each (a stop of its own, T-3605), the line running one leg each way, whichever leg is clicked first: no
/// pick pairs them, the sides differ, nothing turns back, the stop goes in beside the first and not at the line's start.
#[test]
fn t4678_shift_click_on_each_split_leg_is_a_one_way_stop() {
    for right_hand in [true, false] {
        for order in [0, 1] {
            let (mut a, p, q, n, s) = split_world(right_hand, 1);
            let l = a.new_line_id();
            assert_eq!(a.set_line_with_trains(l, &[p, q], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
            let clicks = if order == 0 { [n, s] } else { [s, n] };
            for click in clicks {
                assert_eq!(a.one_way_stop(l, click), 0, "{}", a.issues());
            }
            let net = &a.w.net;
            let stops = net.line_stops(l).to_vec();
            let tag = format!("right hand {right_hand}, clicked {clicks:?}: stops {stops:?}");
            assert!(!net.line_broken[l as usize], "{tag}");
            assert!(stops.len() == 4 && stops[0] == p && stops[3] == q, "{tag}");
            assert!(net.line_picks(l).is_empty(), "{tag}");
            let sides: Vec<u8> = [n, s].iter().map(|&x| net.line_ones(l).iter().find(|o| o.0 == x).map(|o| o.1).unwrap_or(9)).collect();
            assert!(sides.iter().all(|&w| w < 2) && sides[0] != sides[1], "{tag}: sides {sides:?}");
            assert!(net.path_reversals(net.line_path(l)).is_empty(), "{tag}: no turn back on the way out");
            assert!(net.path_reversals(&net.back_run(l).unwrap().1).is_empty(), "{tag}: no turn back on the way back");
            let ls = &a.w.svc.lines[l as usize];
            assert!(ls.ok, "{tag}");
            // run 1 lists the stops in its own order: look each up by its node
            let served = |r: usize, x: u32| !ls.runs[r].passes((0..stops.len()).find(|&k| ls.stop_node(r, k) == Some(x)).unwrap());
            for x in [n, s] {
                assert_ne!(served(0, x), served(1, x), "{tag}: station {x} is served by one run only");
            }
            assert_ne!(served(0, n), served(0, s), "{tag}: the runs serve different legs");
        }
    }
}

/// Two one-track stations a few metres apart along double track (one complex), one on each track:
/// a two-way line listing either stops at it its way and at the other the other way; a lone
/// one-track station is still passed one way (T-3332).
#[test]
fn t3348_one_track_pair_on_double_stops_both_ways() {
    for right_hand in [true, false] {
        let mut a = api(right_hand);
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(4000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let (p, q) = (end_station(&mut a, 0.0, 0.0), end_station(&mut a, 4000.0, 0.0));
        a.set_station_one(&[1500.0, -5.0]);
        let e = station_near(&mut a, 1500.0, 0.0);
        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, &[p, e, q], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
        let pass: Vec<bool> = a.w.svc.lines[l as usize].runs.iter().map(|r| r.passes(1)).collect();
        assert_eq!(pass.iter().filter(|&&x| x).count(), 1, "right hand {right_hand}: alone, it is passed one way, {pass:?}");
        a.set_station_one(&[1650.0, 5.0]);
        let w = station_near(&mut a, 1650.0, 0.0);
        a.set_station_one(&[]);
        let net = &a.w.net;
        assert!(net.one_side(e).is_some() && net.one_side(w).is_some() && net.one_side(e) != net.one_side(w) || net.station_one(e) != net.station_one(w));
        assert!(net.complex_of(e).contains(&w));
        // T-3960: picks are made at the click and kept, so the station built after it changes nothing
        assert!(net.line_picks(l).is_empty(), "right hand {right_hand}: nothing picked after the click");
        assert_eq!(a.w.svc.lines[l as usize].runs.iter().filter(|r| r.passes(1)).count(), 1);
        // T-3962: the chip offers the station beside to the way that passes; picking it is one edit, one undo
        let (th, at, choices) = chip_row(&a, l);
        let r = (0..2).find(|&r| at[r].is_none()).expect("a way passes");
        assert_eq!((at[1 - r], &choices[r][..], &choices[1 - r][..]), (Some(e), &[w][..], &[e][..]), "right hand {right_hand}");
        assert_eq!(a.set_stop_pick(l, e, th + if r == 1 { PI } else { 0.0 }, w), 0, "{}", a.issues());
        assert_eq!(a.w.net.line_picks(l), &[(e, w)]);
        assert!(a.w.svc.lines[l as usize].runs.iter().all(|r| !r.passes(1)));
        let (_, at, _) = chip_row(&a, l);
        assert!(at.contains(&Some(e)) && at.contains(&Some(w)), "right hand {right_hand}: one station each way, {at:?}");
        assert_eq!(a.undo(), 0);
        assert!(a.w.net.line_picks(l).is_empty());
        // clicked again, the stop takes it for the other way
        assert_eq!(a.set_stops(l, &[p, q]), 0, "{}", a.issues());
        assert_eq!(a.add_stop(l, e), 0, "{}", a.issues());
        let net = &a.w.net;
        assert_eq!(net.line_picks(l), &[(e, w)], "right hand {right_hand}");
        assert!(!net.line_broken[l as usize]);
        let ls = &a.w.svc.lines[l as usize];
        assert!(ls.ok);
        let at: Vec<u32> = (0..2).map(|r| svc_stop(&a, l, r, 1)).collect();
        assert!(at.contains(&e) && at.contains(&w), "right hand {right_hand}: each run its own platform, {at:?}");
        assert!(ls.runs.iter().all(|r| !r.pass.contains(&true)), "nobody passes");
        assert!(a.line_stop_ways(l).is_empty(), "served both ways");
    }
}
