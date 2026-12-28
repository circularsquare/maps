use super::*;
use crate::track::wasm::test_util::{api_rich_side as api, at_node, ends, free, node_near, stand_in_of, tool_station};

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
    let st = tool_station(a, n, 200, "T");
    a.settle_owed();
    st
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
            // T-7764 (R44, Anita 12-25): one click adds only the clicked one-way station (no stand-in on the other leg).
            let other = if click == n { s } else { n };
            assert!(stand_in_of(net, l).is_empty(), "right hand {right_hand}: no auto stand-in");
            assert!(net.line_path(l).iter().all(|&e| net.dir_ok(e)));
            assert!(net.path_reversals(net.line_path(l)).is_empty(), "no turn back on the way out");
            let (_back_stops, back) = net.back_run(l).unwrap();
            assert!(net.path_reversals(&back).is_empty(), "no turn back on the way back");
            let ls = &a.w.svc.lines[l as usize];
            assert!(ls.ok, "the service builds");
            assert_eq!(ls.runs.iter().filter(|r| r.passes(1)).count(), 1, "right hand {right_hand}: served one way");
            assert_eq!(a.line_stop_ways(l).len(), 2, "a half dot");
            assert!(a.w.net.check_line(l).is_ok());
            // Shift-click on a one-way station served one way is refused (OneTrackStop).
            assert_ne!(a.one_way_stop(l, click), 0);
            assert!(a.issue_kinds().starts_with("OneTrackStop"), "{}", a.issue_kinds());
            // T-3962: the stop list's track chip still offers the other leg's station; picked, both ways, one undo.
            let (th, at, choices) = chip_row(&a, l);
            let r = (0..2).find(|&r| at[r].is_none()).expect("a way passes");
            assert_eq!((at[1 - r], &choices[r][..]), (Some(click), &[other][..]), "right hand {right_hand}");
            assert_eq!(a.set_stop_pick(l, click, th + if r == 1 { PI } else { 0.0 }, other), 0, "{}", a.issues());
            a.settle_owed();
            assert_eq!(stand_in_of(&a.w.net, l), &[(click, other)]);
            assert!(a.w.svc.lines[l as usize].runs.iter().all(|r| !r.passes(1)));
            // Saved and loaded, the picked stand-in stays.
            let back_in = crate::track::save::decode(&crate::track::save::encode(&a.w.net)).unwrap();
            assert_eq!(stand_in_of(&back_in, 0), &[(click, other)]);
            // Shift-clicking a one-way station with a stored stand-in drops the stand-in (back to one way).
            assert_eq!(a.one_way_stop(l, click), 0, "{}", a.issues());
            a.settle_owed();
            assert!(stand_in_of(&a.w.net, l).is_empty());
            // Second click on the other leg adds it as its own stop served the other way.
            assert_eq!(a.add_stop(l, other), 0, "right hand {right_hand}: {}", a.issues());
            a.settle_owed();
            let net = &a.w.net;
            assert!(!net.line_broken[l as usize] && net.line_stops(l).len() == 4);
            assert!(stand_in_of(net, l).is_empty());
            assert!(net.path_reversals(net.line_path(l)).is_empty(), "no turn back on the way out");
            assert!(net.path_reversals(&net.back_run(l).unwrap().1).is_empty(), "no turn back on the way back");
            let r_nodes = |r: usize| net.line_runs(l)[r].iter().map(|s| s.node).collect::<Vec<_>>();
            assert!(r_nodes(0).contains(&click) ^ r_nodes(1).contains(&click), "click in one run");
            assert!(r_nodes(0).contains(&other) ^ r_nodes(1).contains(&other), "other in the other run");
            assert_ne!(r_nodes(0).contains(&click), r_nodes(0).contains(&other), "each run stops at its own leg");
            assert_eq!(a.remove_line(l), 0, "{}", a.issues());
        }
        // T-8187 (docs/track-and-service.md "Per-direction stops and smart allocation", R44):
        // on a constructed line, an unbuilt outward stand-in is passed (SPAN_PASS, empty line_fwd_stops,
        // shorter trip out) until Construct on the line builds it.
        let (mut a, p, q, n, s) = split_world(right_hand, 2);
        assert_eq!(a.link_stations(n, s), 0, "{}", a.issues());
        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, &[p, q], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
        assert_eq!(a.add_stop(l, n), 0, "{}", a.issues());
        a.settle_owed();
        let (th, at, _) = chip_row(&a, l);
        let (click, other, th) = if at[0].is_none() {
            (n, s, th)
        } else {
            assert_eq!(a.set_stops(l, &[p, s, q]), 0, "{}", a.issues());
            a.settle_owed();
            let (th, at, _) = chip_row(&a, l);
            assert!(at[0].is_none(), "right hand {right_hand}: other leg must be outward pass");
            (s, n, th)
        };
        // Construct everything the line currently uses (p, click, q, and both legs), leaving `other` planned.
        assert_eq!(a.construct_line(l), 0, "{}", a.issues());
        a.settle_owed();
        assert!(a.w.svc.lines[l as usize].running, "right hand {right_hand}: line runs before stand-in pick");
        assert!(!a.w.net.station_built(other), "right hand {right_hand}: stand-in starts planned");
        assert_eq!(a.set_stop_pick(l, click, th, other), 0, "{}", a.issues());
        a.settle_owed();
        assert!(a.w.svc.lines[l as usize].running, "right hand {right_hand}: line still runs with planned stand-in");
        assert!(!a.w.net.station_built(other), "right hand {right_hand}: stand-in still planned");
        assert!(a.line_fwd_stops(l).is_empty(), "right hand {right_hand}: planned stand-in omitted from fwd stops");
        let span = a.line_span(l);
        let ls = &a.w.svc.lines[l as usize];
        assert!(ls.runs[0].passes(1), "right hand {right_hand}: outward run passes planned stand-in");
        assert_eq!(span[ls.span_slot(0, 0, 1)], crate::shared::SPAN_PASS, "right hand {right_hand}: span marks pass");
        let trip_pass = ls.runs[0].free.duration;
        assert_eq!(a.construct_line(l), 0, "{}", a.issues());
        a.settle_owed();
        assert!(a.w.net.station_built(other), "right hand {right_hand}: construct_line builds outward stand-in");
        let ls = &a.w.svc.lines[l as usize];
        assert!(!ls.runs[0].passes(1), "right hand {right_hand}: outward run stops once built");
        assert_eq!(a.line_fwd_stops(l), vec![p, other, q], "right hand {right_hand}: built stand-in in fwd stops");
        let trip_stop = ls.runs[0].free.duration;
        assert!(trip_pass < trip_stop, "right hand {right_hand}: pass ({trip_pass}) shorter than stop ({trip_stop})");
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
        // T-7764 (R44): building W beside E does not change the line; E stays served one way.
        assert!(stand_in_of(net, l).is_empty(), "right hand {right_hand}: building beside does not change the line");
        assert_eq!(a.w.svc.lines[l as usize].runs.iter().filter(|r| r.passes(1)).count(), 1, "right hand {right_hand}: still served one way");
        // Clicking W adds it as a second stop served the other way.
        assert_eq!(a.add_stop(l, w), 0, "{}", a.issues());
        let net = &a.w.net;
        assert!(stand_in_of(net, l).is_empty(), "right hand {right_hand}");
        assert!(!net.line_broken[l as usize] && net.line_stops(l).len() == 4);
        let r_nodes = |r: usize| net.line_runs(l)[r].iter().map(|s| s.node).collect::<Vec<_>>();
        assert!(r_nodes(0).contains(&e) ^ r_nodes(1).contains(&e), "right hand {right_hand}: E in one run");
        assert!(r_nodes(0).contains(&w) ^ r_nodes(1).contains(&w), "right hand {right_hand}: W in the other run");
        assert_ne!(r_nodes(0).contains(&e), r_nodes(0).contains(&w), "right hand {right_hand}: each run its own platform");
        // Picking W by the track chip on E alone still makes a two-way stand-in stop.
        assert_eq!(a.set_stops(l, &[p, e, q]), 0, "{}", a.issues());
        let (th, at, _) = chip_row(&a, l);
        let r = (0..2).find(|&r| at[r].is_none()).expect("a way passes");
        assert_eq!(a.set_stop_pick(l, e, th + if r == 1 { PI } else { 0.0 }, w), 0, "{}", a.issues());
        a.settle_owed();
        let net = &a.w.net;
        assert_eq!(stand_in_of(net, l), &[(e, w)], "right hand {right_hand}");
        assert!(a.w.svc.lines[l as usize].runs.iter().all(|r| !r.pass.contains(&true)), "nobody passes");
        assert!(a.line_stop_ways(l).is_empty(), "served both ways");
    }
}

/// Which runs of line `l` stop at `st`.
fn in_runs(a: &TrackApi, l: u32, st: u32) -> [bool; 2] {
    a.w.net.line_runs(l).each_ref().map(|run| run.iter().any(|s| s.serves == st))
}

/// Trains of running line `l` never reverse between its ends.
fn runs_straight(a: &TrackApi, l: u32) -> bool {
    let net = &a.w.net;
    !net.line_broken[l as usize]
        && net.path_reversals(net.line_path(l)).is_empty()
        && net.path_reversals(&net.back_run(l).unwrap().1).is_empty()
}

/// Shift-clicks `st`, which may change no other stop but the one that becomes the end in its place; whether it was taken.
fn shift_only(a: &mut TrackApi, l: u32, st: u32) -> bool {
    let before: Vec<(u32, [bool; 2])> = a.w.net.line_stops(l).iter().filter(|&&s| s != st).map(|&s| (s, in_runs(a, l, s))).collect();
    let taken = a.one_way_stop(l, st) == 0;
    a.settle_owed();
    let stops = a.w.net.line_stops(l).to_vec();
    for (s, was) in before {
        if stops.first() != Some(&s) && stops.last() != Some(&s) {
            assert_eq!(in_runs(a, l, s), was, "stop {s} kept as it was, {stops:?}");
        }
    }
    taken
}

/// T-7496, Anita 2026-12-22: shift-clicks on two double branches that rejoin send one direction down each, the line's
/// last stop included, but not a last stop trains can't run straight through.
#[test]
fn t7496_shift_clicks_split_two_double_branches() {
    use test_util::scenes::{split_doubles, teardrop_tail};
    const ORDERS: [[usize; 3]; 6] = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];
    let new_line = |a: &mut TrackApi, stops: &[u32]| {
        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, stops, 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
        l
    };
    let crossovers = |a: &TrackApi| {
        let net = &a.w.net;
        let mut at: Vec<[i64; 2]> = (0..net.edge_count() as u32)
            .filter(|&e| net.edge_ok(e) && net.edge_tracks[e as usize] == 1)
            .map(|e| [net.edge_a[e as usize], net.edge_b[e as usize]].map(|x| net.node_x[x as usize].round() as i64))
            .collect();
        at.sort_unstable();
        at
    };
    for right_hand in [true, false] {
        let s = split_doubles(api(right_hand));
        let (mut a, [w1, w2], [s1, s2], n, e) = (s.a, s.w, s.south, s.north, s.east);
        let clean = |a: &TrackApi, l: u32| {
            let (at1, at2, atn) = (in_runs(a, l, s1), in_runs(a, l, s2), in_runs(a, l, n));
            at1 == at2 && at1[0] != at1[1] && atn == [at1[1], at1[0]] && runs_straight(a, l) && a.w.net.line_stops(l).last() == Some(&e)
        };

        let l = new_line(&mut a, &[w1, w2, s1, s2, e]);
        for st in [s1, s2] { assert!(shift_only(&mut a, l, st), "{}", a.issues()); }
        assert_eq!(a.set_stops(l, &[w1, w2, s1, s2, e, n]), 0, "{}", a.issues());
        a.settle_owed();
        assert_eq!(in_runs(&a, l, n), [true; 2], "the last stop");
        let before = (crossovers(&a), a.w.net.line_data(l));
        assert!(shift_only(&mut a, l, n), "{}", a.issues());
        assert!(clean(&a, l), "right hand {right_hand}: {:?}", a.w.net.line_runs(l));
        assert_ne!(crossovers(&a), before.0, "N no longer needs its own");
        assert_eq!(a.undo(), 0);
        assert_eq!((crossovers(&a), a.w.net.line_data(l)), before, "undo puts the last stop, its route and its crossovers back");
        assert_eq!(a.remove_line(l), 0, "{}", a.issues());

        // Every order ends in the clean split, with the same crossovers left. The four that don't end with N need it
        // clicked again: it is refused while S1 or S2 is both ways.
        let mut left_over = None;
        for order in ORDERS {
            let l = new_line(&mut a, &[w1, w2]);
            for st in [s1, s2, e, n] {
                assert_eq!(a.add_stop(l, st), 0, "{}", a.issues());
            }
            a.settle_owed();
            for k in order { shift_only(&mut a, l, [s1, s2, n][k]); }
            assert_eq!(clean(&a, l), order[2] == 2, "right hand {right_hand}, {order:?}: {:?}", a.w.net.line_runs(l));
            if order[2] != 2 { assert!(shift_only(&mut a, l, n), "{}", a.issues()); }
            assert!(clean(&a, l), "right hand {right_hand}, {order:?}: {:?}", a.w.net.line_runs(l));
            assert_eq!(&crossovers(&a), left_over.get_or_insert_with(|| crossovers(&a)), "right hand {right_hand}, {order:?}");
            assert_eq!(a.remove_line(l), 0, "{}", a.issues());
        }

        // Equally quick both ways, a stop goes the way its neighbor does, also where that is the way back.
        for (first, then) in [(s1, s2), (s2, s1)] {
            let l = new_line(&mut a, &[w1, w2, s1, s2, e]);
            assert_eq!(a.platform_stop(l, first, 0, 255), 0, "{}", a.issues());
            a.settle_owed();
            assert_eq!(in_runs(&a, l, first), [false, true], "one way, back");
            assert!(shift_only(&mut a, l, then), "{}", a.issues());
            assert_eq!(in_runs(&a, l, then), [false, true], "right hand {right_hand}: as its neighbor");
            assert_eq!(a.remove_line(l), 0, "{}", a.issues());
        }

        // N new to the line goes in between, one way, even as the first stop on either branch.
        for branch in [vec![], vec![s1, s2]] {
            let l = new_line(&mut a, &[&[w1, w2], &branch[..], &[e]].concat());
            for &st in &branch { assert!(shift_only(&mut a, l, st), "{}", a.issues()); }
            assert!(shift_only(&mut a, l, n), "{}", a.issues());
            let at = in_runs(&a, l, n);
            assert!(at[0] != at[1] && runs_straight(&a, l) && (branch.is_empty() || clean(&a, l)), "right hand {right_hand}: {:?}", a.w.net.line_runs(l));
            assert_eq!(a.remove_line(l), 0, "{}", a.issues());
        }

        // The other stops keep their order, though another would be quicker: it may not pass N.
        let l = crate::track::wasm::order_table::with_order(false, || new_line(&mut a, &[w2, w1, e]));
        assert_eq!(a.w.net.line_stops(l), &[w2, w1, e]);
        assert!(shift_only(&mut a, l, n), "{}", a.issues());
        let rest: Vec<u32> = a.w.net.line_stops(l).iter().copied().filter(|&s| s != n).collect();
        assert_eq!(rest, [w2, w1, e]);
        assert_eq!(a.remove_line(l), 0, "{}", a.issues());

        // A click on the station an end stands in at is no click on the end's own.
        let l = new_line(&mut a, &[w1, w2, e]);
        let stand = |a: &mut TrackApi, node: u32| {
            a.w.net.update_line_runs(l, |runs| {
                let [out, back] = &mut *runs;
                (out.last_mut().unwrap().node, back[0].node) = (node, node);
                runs.clone()
            })
        };
        let before = stand(&mut a, s2);
        assert_eq!((a.one_way_stop(l, s2), a.w.net.line_runs(l)), (0, &before), "{}", a.issues());
        stand(&mut a, e);
        assert_eq!(a.remove_line(l), 0, "{}", a.issues());

        shift_click_keeps_a_turn_at_a_track_end(right_hand);
    }

    // A double loop at the far end: trains run around it, stopping once at each side.
    let mut left = vec![];
    for with_k in [false, true] {
        for flip in [false, true] {
            let mut s = teardrop_tail();
            let (out, back) = (station_near(&mut s.a, 4700.0, 280.0), station_near(&mut s.a, 4700.0, -280.0));
            let l = new_line(&mut s.a, &[s.first, s.mid]);
            for st in [Some(out), with_k.then_some(s.k), Some(back)].into_iter().flatten() {
                assert_eq!(s.a.add_stop(l, st), 0, "{}", s.a.issues());
            }
            s.a.settle_owed();
            let taken = if flip { [back, out] } else { [out, back] }.map(|st| shift_only(&mut s.a, l, st));
            let ways = s.a.line_stop_ways(l);
            let one_way = [out, back].map(|st| ways.chunks_exact(2).any(|c| c[0] as u32 == st));
            if one_way != [true; 2] || !runs_straight(&s.a, l) {
                left.push((with_k, flip, taken, one_way, [out, s.k, back], s.a.w.net.line_runs(l).each_ref().map(|r| r.iter().map(|s| s.serves).collect::<Vec<_>>())));
            }
        }
    }
    assert!(left.is_empty(), "{left:?}");

    // A shift-click on an end trains can't run straight through changes nothing and says why.
    use test_util::scenes::{straight, y_junction};
    let refused = |a: &mut TrackApi, l: u32, st: u32| {
        let before = a.w.net.line_data(l);
        assert_ne!(a.one_way_stop(l, st), 0);
        assert_eq!(a.issue_kinds(), "TurnsBackHere");
        assert_eq!(a.w.net.line_data(l), before, "nothing changes");
    };
    let mut s = straight(2, 4000.0, &[(500.0, "A"), (1500.0, "B"), (2500.0, "C")]);
    let end = end_station(&mut s.a, 4000.0, 0.0);
    let [st_a, st_b, st_c] = [s.stations[0], s.stations[1], s.stations[2]];
    for stops in [vec![st_a, st_b, st_c, end], vec![st_a, st_b, st_c], vec![st_a, st_b]] {
        let l = s.a.new_line_id();
        assert_eq!(s.a.set_line_with_trains(l, &stops, 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", s.a.issues());
        s.a.settle_owed();
        refused(&mut s.a, l, *stops.last().unwrap());
    }
    let mut y = y_junction();
    assert_eq!(y.a.add_stop(y.main_line, y.branch), 0, "{}", y.a.issues());
    y.a.settle_owed();
    let last = *y.a.w.net.line_stops(y.main_line).last().unwrap();
    refused(&mut y.a, y.main_line, last);
}

/// T-7460: a line that turns at a bare track end partway, over a crossover that is there, takes the shift-click on its
/// last stop that needs a new crossover elsewhere.
fn shift_click_keeps_a_turn_at_a_track_end(right_hand: bool) {
    use test_util::scenes::split_doubles;
    let s = split_doubles(api(right_hand));
    let (mut a, [w1, w2], [s1, s2], n, e) = (s.a, s.w, s.south, s.north, s.east);
    let fork = node_near(&a, 0.0, 0.0);
    assert_eq!(a.add_route(&ends(at_node(&a, fork), free(-600.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    assert_eq!(a.add_route(&ends(at_node(&a, fork), free(3400.0, 1100.0)), &[], 2, false), 0, "{}", a.issues());
    let arm = station_near(&mut a, 1600.0, 480.0);
    let drawn = test_util::draw_xo(&mut a, -420.0, 2.0, -300.0, -2.0);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[arm, w1, w2], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    for st in [s1, s2, e, n] { assert_eq!(a.add_stop(l, st), 0, "{}", a.issues()); }
    a.settle_owed();
    for st in [s1, s2] { assert!(shift_only(&mut a, l, st), "{}", a.issues()); }
    let past_e = |a: &TrackApi| {
        let net = &a.w.net;
        let x = |e: u32| net.node_x[net.edge_a[e as usize] as usize];
        (0..net.edge_count() as u32).find(|&e| net.edge_ok(e) && net.edge_tracks[e as usize] == 1 && (4500.0..5000.0).contains(&x(e)))
    };
    if let Some(xo) = past_e(&a) { assert_eq!(a.delete_edge(xo), 0, "{}", a.issues()); }
    a.settle_owed();
    let turns_there = |a: &TrackApi| {
        let net = &a.w.net;
        let on = |path: &[crate::track::net::PathEntry]| path.iter().any(|&p| crate::track::net::path_edge(p) == drawn);
        net.edge_ok(drawn) && !net.line_broken[l as usize] && (on(net.line_path(l)) || on(&net.back_run(l).unwrap().1))
    };
    assert!(turns_there(&a) && past_e(&a).is_none(), "premise, right hand {right_hand}");
    assert!(shift_only(&mut a, l, n), "right hand {right_hand}: {}", a.issues());
    assert!(turns_there(&a) && past_e(&a).is_some(), "right hand {right_hand}: the drawn crossover stays, a new one is laid by E");
    let at = in_runs(&a, l, n);
    assert!(at[0] != at[1] && a.w.net.line_stops(l).last() == Some(&e), "right hand {right_hand}: {:?}", a.w.net.line_runs(l));
}

/// 0.4 ran a line whose way back was still planned. Its save loads with that track built and no other, and the line runs.
/// A save from a later version loads as it was, and so does a line that would still wait for a planned station on its way back.
#[test]
fn t7508_a_built_line_gets_its_way_back() {
    way_back_loads(false);
    way_back_loads(true);
}

fn way_back_loads(planned_stop: bool) {
    use test_util::scenes::piece_near;
    let (mut a, p, q, n, s) = split_world(true, 2);
    assert_eq!(a.link_stations(n, s), 0, "{}", a.issues());
    assert_eq!(a.add_route(&ends(free(1000.0, 2000.0), free(3000.0, 2000.0)), &[], 1, false), 0, "{}", a.issues());
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[p, q], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    a.settle_owed();

    let net = &a.w.net;
    let legs = [n, s].map(|st| net.anchor_of(st).unwrap().0);
    let way_out: Vec<u32> = net.line_path(l).iter().map(|&p| crate::track::net::path_edge(p)).collect();
    let k = legs.iter().position(|e| !way_out.contains(e)).expect("a leg only the way back takes");
    let (back_y, spare) = ([75.0, -75.0][k], piece_near(&a, 2000.0, 2000.0));
    let first: Vec<u32> = (0..net.edge_count() as u32).filter(|&e| net.edge_ok(e) && e != legs[k] && e != spare).collect();
    let (back_stop, out_stop) = ([n, s][k], [n, s][1 - k]);
    if planned_stop {
        assert_eq!(a.add_stop(l, out_stop), 0, "{}", a.issues());
        super::test_util::store_stand_in(&mut a, l, out_stop, back_stop);
        assert_eq!(stand_in_of(&a.w.net, l), &[(out_stop, back_stop)], "premise: the way back stops on its own leg");
    }
    assert_eq!(a.construct(&first, &[p, q, out_stop]), 0, "{}", a.issues());
    a.settle_owed();
    let built = |a: &TrackApi, x: f64, y: f64| a.w.net.edge_built[piece_near(a, x, y) as usize];
    let planned = |a: &TrackApi| [(3000.0, back_y), (2000.0, 2000.0)].map(|(x, y)| !built(a, x, y));
    assert_eq!(planned(&a), [true; 2], "premise: the way back and the spare track are planned");

    a.allow_invariant_breaks();
    if !planned_stop {
        // (kept otherwise: the load would make the stop one way)
        a.w.net.set_line_runs(l, Default::default());
    }
    a.w.net.line_back[l as usize] = None;
    let bytes = a.save();
    for (level, old) in [(crate::track::save::LEGACY_04_LEVEL, true), (crate::track::save::LEVEL, false)] {
        let mut b = api(true);
        b.set_load_level(level);
        assert!(b.load(&bytes));
        let (ctx, given) = (format!("level {level}, planned stop {planned_stop}"), old && !planned_stop);
        assert!(!b.line_broken(l), "{ctx}: {}", b.line_issue(l));
        assert!(b.mend.was[l as usize].built, "{ctx}: premise: its saved route was built");
        assert_eq!(!stand_in_of(&b.w.net, l).is_empty(), planned_stop, "{ctx}: premise: the way back's own stop");
        assert_eq!(b.w.svc.lines[l as usize].running, given, "{ctx}");
        assert_eq!(planned(&b), [!given, true], "{ctx}: no track but the way back is built, and that only where the line then runs");
    }
}
