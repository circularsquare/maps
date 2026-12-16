//! T-3348 stage 1: per-direction stops.

use super::*;
use crate::track::wasm::test_util::{api_rich_side as api, at_node, ends, free, node_near, ones_at, stand_in_of};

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
fn t6345_passage_changes_the_return_stop_after_hover() {
    let (mut a, p, q, n, s) = split_world(true, 2);
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[p, q], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0);
    a.click_path(l, n);
    assert!(a.w.stop_pick.is_some());
    assert_eq!(a.link_stations(n, s), 0);
    assert!(a.w.stop_pick.is_none());
    assert_eq!(a.toggle_stop(l, n), 0, "{}", a.issues());
    assert_eq!(stand_in_of(&a.w.net, l), &[(n, s)]);
    assert_eq!(a.undo(), 0);
    a.click_path(l, n);
    assert!(a.w.stop_pick.is_some());
    assert_eq!(a.unlink_stations(n, s), 0);
    assert!(a.w.stop_pick.is_none());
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
            a.settle_owed();
            let net = &a.w.net;
            let stops = net.line_stops(l).to_vec();
            let tag = format!("right hand {right_hand}, clicked {clicks:?}: stops {stops:?}");
            assert!(!net.line_broken[l as usize], "{tag}");
            assert!(stops.len() == 4 && stops[0] == p && stops[3] == q, "{tag}");
            assert!(stand_in_of(net, l).is_empty(), "{tag}");
            let sides: Vec<u8> = [n, s].iter().map(|&x| ones_at(net, l).iter().find(|o| o.0 == x).map(|o| o.1).unwrap_or(9)).collect();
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

/// T-4715: staggered one-platform tram stops on double track, past a Y-junction (Nagasaki report) and on straight
/// double track: tapping the partner switches/keeps that direction's stored pick (one stop, no `OneTrackStop`, no
/// ping-pong), and a lone one-platform stop on the opposite track is refused rather than introducing reversals.
#[test]
fn t4715_staggered_tram_stops_y_branch_and_straight() {
    let tram_end = |a: &mut TrackApi, x: f64, y: f64| -> u32 {
        let n = node_near(a, x, y);
        assert_eq!(a.add_station(1, n, x, y, 80, "T".into()), 0, "{}", a.issues());
        a.settle_owed();
        n
    };
    let one_tram_stop = |a: &mut TrackApi, x: f64, y: f64, ox: f64, oy: f64| -> u32 {
        let n = &a.w.net;
        let e = (0..n.edge_count() as u32).filter(|&e| n.edge_ok(e)).min_by(|&p, &q| n.project(p, x, y).1.total_cmp(&n.project(q, x, y).1)).unwrap();
        let (px, py, _) = crate::track::geom::pos_at(n.edge_pieces(e), n.project(e, x, y).0);
        a.set_station_one(&[px + ox, py + oy]);
        assert_eq!(a.add_station(2, e, px, py, 80, "S".into()), 0, "{}", a.issues());
        a.set_station_one(&[]);
        a.settle_owed();
        node_near(a, px, py)
    };
    // 1. Nagasaki Y-branch: main double track split at a junction, branch NE, staggered pair on the branch.
    for right_hand in [false, true] {
        for built in [false, true] {
            let mut a = api(right_hand);
            a.set_route_kind(3);
            assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(4000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
            let main = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
            assert_eq!(a.add_route(&[2.0, main as f64, 2000.0, 0.0, 0.0, 0.0, 0.0, 3500.0, 1500.0, 0.0], &[], 2, false), 0, "{}", a.issues());
            let (p, q) = (tram_end(&mut a, 0.0, 0.0), tram_end(&mut a, 3500.0, 1500.0));
            // Staggered pair on the NE branch (~106 m apart, > 80 m platform length), plus a second return-track platform.
            let nw = one_tram_stop(&mut a, 2650.0, 650.0, -5.0, 5.0);
            let se = one_tram_stop(&mut a, 2725.0, 725.0, 5.0, -5.0);
            let (out_st, in_st) = if right_hand { (se, nw) } else { (nw, se) };
            let in_alt = if right_hand {
                one_tram_stop(&mut a, 2830.0, 830.0, -5.0, 5.0)
            } else {
                one_tram_stop(&mut a, 2830.0, 830.0, 5.0, -5.0)
            };
            if built {
                assert_eq!(a.construct_all(), 0, "{}", a.issues());
            }
            assert_eq!(a.link_stations(out_st, in_st), 0, "{}", a.issues());
            assert_eq!(a.link_stations(out_st, in_alt), 0, "{}", a.issues());
            for order in [[out_st, in_st], [in_st, out_st]] {
                let l = a.new_line_id();
                assert_eq!(a.set_line_with_trains(l, &[p, q], 4, 2, 0, 30.0, 180.0, 2, 0, "T".into()), 0, "{}", a.issues());
                if built && a.blueprint_cost() > 0.0 {
                    assert_eq!(a.construct_all(), 0, "{}", a.issues());
                }
                let tag = format!("Y right_hand={right_hand} built={built} order={order:?}");
                assert_eq!(a.add_stop(l, order[0]), 0, "{tag} tap 1: {}", a.issues());
                assert_eq!(a.w.net.line_stops(l), &[p, order[0], q], "{tag} tap 1 stops");
                assert_eq!(stand_in_of(&a.w.net, l), &[(order[0], order[1])], "{tag} tap 1 picks");
                assert_eq!(a.toggle_stop(l, order[1]), 0, "{tag} tap partner: {}", a.issues());
                assert_eq!(a.w.net.line_stops(l), &[p, q], "{tag} tap partner removes stop");
                assert_eq!(a.undo(), 0);
                assert_eq!(a.w.net.line_stops(l), &[p, order[0], q], "{tag} tap partner stops");
                assert_eq!(stand_in_of(&a.w.net, l), &[(order[0], order[1])], "{tag} tap partner picks");
                assert!(a.w.net.path_reversals(a.w.net.line_path(l)).is_empty(), "{tag}: no forward reversal");
                let (_, back) = a.w.net.back_run(l).unwrap();
                assert!(a.w.net.path_reversals(&back).is_empty(), "{tag}: no return reversal");
                assert!(a.w.svc.lines[l as usize].runs.iter().all(|r| !r.passes(1)), "{tag}: served both ways");
                if order[0] == out_st {
                    // Tapping a different return-track platform in the group switches that direction's stored pick to it.
                    assert_eq!(a.add_stop(l, in_alt), 0, "{tag} tap alt: {}", a.issues());
                    assert_eq!(a.w.net.line_stops(l), &[p, out_st, q], "{tag} tap alt stops");
                    assert_eq!(stand_in_of(&a.w.net, l), &[(out_st, in_alt)], "{tag} tap alt picks");
                    assert_eq!(a.undo(), 0);
                    assert_eq!(stand_in_of(&a.w.net, l), &[(out_st, in_st)], "{tag} undo restores pick");
                }
                assert_eq!(a.remove_line(l), 0, "{}", a.issues());
            }
        }
    }
    // 2. Straight double tram track: staggered pair does not ping-pong; a one-track stop on a facing-back branch is
    // added with a partway reversal (T-6021).
    for right_hand in [false, true] {
        let mut a = api(right_hand);
        a.set_route_kind(3);
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(4000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let main = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
        assert_eq!(a.add_route(&[2.0, main as f64, 2500.0, 0.0, 0.0, 0.0, 0.0, 1500.0, -1000.0, 0.0], &[], 2, false), 0, "{}", a.issues());
        let (p, q) = (tram_end(&mut a, 0.0, 0.0), tram_end(&mut a, 4000.0, 0.0));
        let (out_dy, in_dy) = if right_hand { (-5.0, 5.0) } else { (5.0, -5.0) };
        let s_out = one_tram_stop(&mut a, 1000.0, 0.0, 0.0, out_dy);
        let s_in = one_tram_stop(&mut a, 1110.0, 0.0, 0.0, in_dy);
        assert_eq!(a.link_stations(s_out, s_in), 0, "{}", a.issues());
        let back_branch = one_tram_stop(&mut a, 1900.0, -600.0, -5.0, 5.0);
        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, &[p, q], 4, 2, 0, 30.0, 180.0, 2, 0, "T".into()), 0, "{}", a.issues());
        assert_eq!(a.add_stop(l, s_out), 0, "right_hand={right_hand}: {}", a.issues());
        assert_eq!(stand_in_of(&a.w.net, l), &[(s_out, s_in)]);
        assert_eq!(a.toggle_stop(l, s_in), 0, "right_hand={right_hand}: {}", a.issues());
        assert_eq!(a.w.net.line_stops(l), &[p, q]);
        assert_eq!(a.undo(), 0);
        assert_eq!(a.w.net.line_stops(l), &[p, s_out, q], "right_hand={right_hand}: no ping-pong");
        assert_eq!(stand_in_of(&a.w.net, l), &[(s_out, s_in)], "right_hand={right_hand}");
        assert!(a.w.net.path_reversals(a.w.net.line_path(l)).is_empty(), "right_hand={right_hand}: no forward reversal");
        // One-track stop on a facing-back branch: T-6021 adds it with a partway reversal (R36: click_path agrees).
        assert_ne!(a.click_path(l, back_branch), vec![-1.0, -1.0], "right_hand={right_hand}: reversing one-track stop accepted");
        assert_eq!(a.add_stop(l, back_branch), 0, "right_hand={right_hand}: {}", a.issues());
        assert!(!a.w.net.line_broken[l as usize], "right_hand={right_hand}: line runs");
        assert!(a.w.net.line_stops(l).contains(&back_branch), "right_hand={right_hand}: branch stop added");
        let back = a.w.net.back_path(l).unwrap_or_default();
        assert!(
            a.w.net.runs_partway_reversals(a.w.net.line_runs(l), [a.w.net.line_path(l), &back], false) >= 1,
            "right_hand={right_hand}: partway reversal to reach facing-back branch stop"
        );
    }
}

/// T-5673: `serving_station` / `unserved_heading` picks the opposite leg's serving platform directly from the runs
/// (Pinned on exact lines, Auto on simple lines), on both running sides (both merged branches) and with a blueprint
/// platform on the kept leg, and re-serving moves no routes.
#[test]
fn t5673_reserve_writes_serving_platform_without_moving_routes() {
    use crate::track::net::{with_face_plan, PlatformAt, StationData, FACE_BLUEPRINT, FACE_SIDES};
    use crate::track::runs::{Pin, RunStop};
    for right_hand in [true, false] {
        let (mut a, [p0, p1, n, s]) = super::oneleg_tests::pair(right_hand, 40.0);
        let cx = crate::track::complexes::ComplexesOnce::new();
        let th = a.w.net.unserved_heading(RunStop::auto(n)).expect("one-way leg has one unserved way");
        assert_eq!(a.w.net.serving_station(n, th, &[p0, p1, n], &cx, None), Some(s));
        assert_eq!(a.w.net.serving_station(s, th, &[p0, p1, n], &cx, None), Some(s), "own platform wins when it serves th");
        assert_eq!(a.w.net.serving_station(n, th, &[p0, p1, n, s], &cx, None), None, "returns None when taken");
        assert_eq!(a.w.net.unserved_heading(RunStop::auto(p0)), None, "terminus does not serve one through-way");

        // Exact line: shift-click re-serve writes `s` as Pinned without moving run 0's path.
        let ex = super::oneleg_tests::new_line(&mut a, &[p0, p1]);
        assert_eq!(a.set_line_exact(ex, true), 0);
        assert_eq!(a.add_stop(ex, n), 0, "rh={right_hand}: {}", a.issues());
        let ex_path = a.w.net.line_path(ex).to_vec();
        assert_eq!(a.one_way_stop(ex, n), 0, "rh={right_hand}: {}", a.issues());
        let added = a.w.net.line_runs[ex as usize].iter().flatten().find(|rs| rs.serves == n && rs.node == s).expect("serving platform written");
        assert_eq!(added.pin, Pin::Pinned);
        assert_eq!(a.w.net.line_path(ex), ex_path.as_slice(), "rh={right_hand}: exact re-serve moves no forward route");

        // Simple line: toggling one-way off and back restores the exact same runs and paths.
        let sim = super::oneleg_tests::new_line(&mut a, &[p0, p1]);
        assert_eq!(a.add_stop(sim, n), 0, "rh={right_hand}: {}", a.issues());
        let before_runs = a.w.net.line_runs[sim as usize].clone();
        let before_fwd = a.w.net.line_path(sim).to_vec();
        let before_back = a.w.net.back_path(sim);
        assert_eq!(a.one_way_stop(sim, n), 0, "rh={right_hand}: {}", a.issues());
        assert_eq!(a.one_way_stop(sim, n), 0, "rh={right_hand}: {}", a.issues());
        let restored = a.w.net.line_runs[sim as usize].iter().flatten().find(|rs| rs.serves == n && rs.node == s).expect("simple re-serve writes serving platform");
        assert_eq!(restored.pin, Pin::Auto);
        assert_eq!(a.w.net.line_runs[sim as usize], before_runs, "rh={right_hand}: simple re-serve restores runs");
        assert_eq!(a.w.net.line_path(sim), before_fwd.as_slice(), "rh={right_hand}: simple re-serve moves no forward route");
        assert_eq!(a.w.net.back_path(sim), before_back, "rh={right_hand}: simple re-serve moves no return route");

        // Blueprint platform on `n` while `s` is built: `unserved_heading` still resolves via `kept.side` / `leg_heading`.
        let mut sd = a.w.net.station_data(n).unwrap();
        for p in &mut sd.at.0 {
            let PlatformAt::On { face, .. } = p;
            *face = with_face_plan(FACE_BLUEPRINT, (*face & FACE_SIDES).max(1));
        }
        a.w.apply(Op::Station { node: n, data: Some(StationData { ..sd }) }).unwrap();
        assert!(a.w.net.has_blueprint_platforms(n), "rh={right_hand}: n platform is blueprint");
        let bp_th = a.w.net.unserved_heading(RunStop::auto(n)).expect("blueprint leg resolves via leg_heading");
        assert_eq!(a.w.net.serving_station(n, bp_th, &[p0, p1, n], &crate::track::complexes::ComplexesOnce::new(), None), Some(s), "rh={right_hand}: blueprint leg still picks built opposite leg");
        assert_eq!(a.one_way_stop(sim, n), 0, "rh={right_hand}: drop stand-in on blueprint leg: {}", a.issues());
        a.w.settle_lines();
        assert!(stand_in_of(&a.w.net, sim).is_empty(), "rh={right_hand}: dropped stand-in stays dropped after settle_lines");
        assert_eq!(a.one_way_stop(sim, n), 0, "rh={right_hand}: re-serve blueprint leg: {}", a.issues());
        assert_eq!(stand_in_of(&a.w.net, sim), &[(n, s)], "rh={right_hand}: blueprint leg re-serve writes s");
    }
}
