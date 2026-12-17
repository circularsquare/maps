use super::*;
use crate::track::wasm::test_util::{api_rich_side as api, at_node, ends, free, node_near, stand_in_of};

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
pub(super) fn split_world(right_hand: bool, rail: u8) -> (TrackApi, u32, u32, u32, u32) {
    let mut a = api(right_hand);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], rail, false), 0, "{}", a.issues());
    assert_eq!(a.add_route(&ends(free(4000.0, 0.0), free(6000.0, 0.0)), &[], rail, false), 0, "{}", a.issues());
    let (j0, j1) = (node_near(&a, 2000.0, 0.0), node_near(&a, 4000.0, 0.0));
    for y in [75.0, -75.0] {
        if rail == 2 { test_util::scenes::pick_leg(&mut a, j0, j1, y); }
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
        // the two legs' stations are one station, 150 m apart: linked, a stop at one may stand at the other
        assert_eq!(a.link_stations(n, s), 0, "{}", a.issues());
        let wy = |k: u32| a.w.net.node_ports[k as usize].ends().iter().map(|&c| (a.w.net.edge_way(c >> 1), a.w.net.oneway_of(c >> 1))).collect::<Vec<_>>();
        assert!(a.w.net.way_limited(n) && a.w.net.way_limited(s), "right hand {right_hand}: {:?} {:?}", wy(n), wy(s));
        for click in [n, s] {
            let l = a.new_line_id();
            assert_eq!(a.set_line_with_trains(l, &[p, q], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
            assert_eq!(a.add_stop(l, click), 0, "right hand {right_hand}: {}", a.issues());
            a.settle_owed();
            let net = &a.w.net;
            assert!(!net.line_broken[l as usize]);
            let stops = net.line_stops(l).to_vec();
            assert_eq!(stops.len(), 3, "one stop at the pair: {stops:?}");
            let mid = stops[1];
            assert_eq!(mid, click, "right hand {right_hand}: the station clicked");
            // T-3960 (Anita's decision 3, 11-21): one click makes a two-way stop, the run its leg does not
            // carry stopping at the other leg's station, picked at the click and stored
            let other = if click == n { s } else { n };
            assert_eq!(stand_in_of(net, l), &[(click, other)], "right hand {right_hand}");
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
            assert_eq!(stand_in_of(&a.w.net, l), &[(click, other)]);
            // saved and loaded, the pick stays
            let back_in = crate::track::save::decode(&crate::track::save::encode(&a.w.net)).unwrap();
            assert_eq!(stand_in_of(&back_in, l), &[(click, other)]);
            // shift-clicked, it is one way again (served by its own leg's run alone); again, both ways
            assert_eq!(a.one_way_stop(l, click), 0, "{}", a.issues());
            a.settle_owed();
            assert!(stand_in_of(&a.w.net, l).is_empty());
            assert_eq!(a.w.svc.lines[l as usize].runs.iter().filter(|r| r.passes(1)).count(), 1, "right hand {right_hand}: served one way");
            // T-3962: the chip offers the other leg's station to the way that passes; picked, both ways again, one undo
            let (th, at, choices) = chip_row(&a, l);
            let r = (0..2).find(|&r| at[r].is_none()).expect("a way passes");
            assert_eq!((at[1 - r], &choices[r][..]), (Some(click), &[other][..]), "right hand {right_hand}");
            assert_eq!(a.set_stop_pick(l, click, th + if r == 1 { PI } else { 0.0 }, other), 0, "{}", a.issues());
            a.settle_owed();
            assert_eq!(stand_in_of(&a.w.net, l), &[(click, other)]);
            assert!(a.w.svc.lines[l as usize].runs.iter().all(|r| !r.passes(1)));
            assert_eq!(a.undo(), 0);
            assert!(stand_in_of(&a.w.net, l).is_empty());
            assert_eq!(a.one_way_stop(l, click), 0, "{}", a.issues());
            assert_eq!(stand_in_of(&a.w.net, l), &[(click, other)]);
            // the other leg's station removed, nothing else stands in: the run passes, and the line runs
            assert_eq!(a.remove_station(other), 0, "{}", a.issues());
            a.settle_owed();
            assert!(stand_in_of(&a.w.net, l).is_empty() && !a.w.net.line_broken[l as usize]);
            assert_eq!(a.w.svc.lines[l as usize].runs.iter().filter(|r| r.passes(1)).count(), 1);
            assert_eq!(a.undo(), 0);
            assert_eq!(stand_in_of(&a.w.net, l), &[(click, other)], "undo puts the station and the pick back");
            assert_eq!(a.remove_line(l), 0, "{}", a.issues());
        }
    }
}

/// T-5686: shift-clicking a fresh two-way station on an open line prices its one-way variants on the same pricer and
/// matches `add_stop` then `one_way_stop` when the station lands interior.
#[test]
fn t5686_shift_click_fresh_matches_add_then_one_way() {
    for right_hand in [true, false] {
        for pick_s in [false, true] {
            let (mut a, p, q, n, s) = split_world(right_hand, 1);
            let click = if pick_s { s } else { n };
            let l = a.new_line_id();
            assert_eq!(a.set_line_with_trains(l, &[p, q], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
            assert_eq!(a.one_way_stop(l, click), 0, "{}", a.issues());

            let (mut b, p2, q2, n2, s2) = split_world(right_hand, 1);
            let click2 = if pick_s { s2 } else { n2 };
            let l2 = b.new_line_id();
            assert_eq!(b.set_line_with_trains(l2, &[p2, q2], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", b.issues());
            assert_eq!(b.add_stop(l2, click2), 0, "{}", b.issues());
            assert_eq!(b.one_way_stop(l2, click2), 0, "{}", b.issues());

            assert_eq!(a.w.net.line_runs(l), b.w.net.line_runs(l2), "rh={right_hand} click={click}");
            let hits: Vec<(usize, usize, bool)> = a
                .w
                .net
                .line_runs(l)
                .iter()
                .enumerate()
                .filter_map(|(r, run)| {
                    run.iter()
                        .position(|st| st.serves == click || st.node == click)
                        .map(|i| (r, i, run[i].one))
                })
                .collect();
            assert_eq!(hits.len(), 1, "rh={right_hand} click={click}: served by one run, got {hits:?}");
            let (r, i, one) = hits[0];
            assert!(one, "rh={right_hand} click={click}: one-way flag set");
            assert!(i > 0 && i + 1 < a.w.net.line_runs(l)[r].len(), "rh={right_hand} click={click}: interior index {i}");
        }
    }
}

/// Two one-track stations a few metres apart along double track (one complex), one on each track:
/// a two-way line listing either stops at it its way and at the other the other way; a lone
/// one-track station is still passed one way (T-3332), until the other is built beside it (T-5674).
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
        // T-5674 (R23): the station built into e's complex serves the way e does not, so the line stands at it there
        assert_eq!(stand_in_of(net, l), &[(e, w)], "right hand {right_hand}: the station built beside is picked up");
        assert!(a.w.svc.lines[l as usize].runs.iter().all(|r| !r.passes(1)), "right hand {right_hand}: served both ways");
        let (_, at, _) = chip_row(&a, l);
        assert!(at.contains(&Some(e)) && at.contains(&Some(w)), "right hand {right_hand}: one station each way, {at:?}");
        // clicked again, the stop takes it for the other way
        assert_eq!(a.set_stops(l, &[p, q]), 0, "{}", a.issues());
        assert_eq!(a.add_stop(l, e), 0, "{}", a.issues());
        let net = &a.w.net;
        assert_eq!(stand_in_of(net, l), &[(e, w)], "right hand {right_hand}");
        assert!(!net.line_broken[l as usize]);
        let ls = &a.w.svc.lines[l as usize];
        assert!(ls.ok);
        let at: Vec<u32> = (0..2).map(|r| svc_stop(&a, l, r, 1)).collect();
        assert!(at.contains(&e) && at.contains(&w), "right hand {right_hand}: each run its own platform, {at:?}");
        assert!(ls.runs.iter().all(|r| !r.pass.contains(&true)), "nobody passes");
        assert!(a.line_stop_ways(l).is_empty(), "served both ways");
    }
}
