use super::*;
use crate::track::net::{CycleRuns, LapMode};
use crate::track::wasm::{test_util::scenes::{double_line, single_loop}, TrackApi};

pub(crate) fn city_loop(through: bool) -> (TrackApi, u32, [u32; 5], u32) {
    use crate::track::wasm::test_util::scenes::*;
    use crate::track::wasm::test_util::{at_node, ends, free};
    let (loop_tracks, template, count) = if through { (2, TEMPLATE_ISLAND, 2) } else { (1, TEMPLATE_SINGLE, 0) };
    // (the hop table has no shunts, so no pair may turn in one)
    let s = teardrop(TeardropShape { loop_tracks, ..Default::default() }.short_tail());
    let mut a = s.a;
    if through {
        let branch = ends(at_node(&a, s.junction), free(1000.0, -1200.0));
        assert_eq!(a.add_route(&branch, &[], 2, false), 0, "{}", a.issues());
        let e = piece_near(&a, 1500.0, -1000.0);
        assert_eq!(a.add_station_as(3, e, 1500.0, -1000.0, 120, "End".into(), TEMPLATE_SIDE, 2, 1500.0, -1000.0), 0, "{}", a.issues());
    }
    for (e, name) in [(s.loop_out, "L1"), (s.loop_back, "L3")] {
        let n = &a.w.net;
        let (x, y, _) = crate::track::geom::pos_at(n.edge_pieces(e), n.edge_len[e as usize] / 2.0);
        assert_eq!(a.add_station_as(3, e, x, y, 120, name.into(), template, count, x, y), 0, "{}", a.issues());
    }
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let n = &a.w.net;
    let mut node = s.junction;
    let mut edges = vec![];
    let mut ways = vec![];
    loop {
        let e = (0..n.edge_count() as u32).find(|&e| {
            n.edge_ok(e) && n.edge_tracks[e as usize] == loop_tracks && !edges.contains(&e)
                && (0..2).any(|i| n.end_node(e, i) == node)
                && (node != s.junction || (0..2).any(|i| n.node_y[n.end_node(e, i) as usize] > 0.0))
        }).unwrap();
        let forward = n.end_node(e, 0) == node;
        edges.push(e);
        ways.push(if forward { 1 } else { 2 });
        node = n.end_node(e, forward as u32);
        if node == s.junction { break; }
    }
    let (l1, l3) = (station_named(&a, "L1"), station_named(&a, "L3"));
    let stops = if through {
        for &e in &edges {
            assert!(matches!(n.slot_ways(e).as_slice(), [1, 2] | [2, 1]));
        }
        [s.first, s.mid, l1, l3, station_named(&a, "End")]
    } else {
        assert_eq!(a.set_tracks_way(&edges, &vec![0; edges.len()], &ways), 0, "{}", a.issues());
        [s.first, s.mid, l1, s.k, l3]
    };
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &[s.first], 6, 4, 2, 0, 0, "L".into()), 0, "{}", a.issues());
    (a, id, stops, s.junction)
}

fn round_trip(table: &mut HopTable, net: &Network, a: u32, b: u32) -> f64 {
    let mut best = f64::INFINITY;
    for i in 0..2 {
        for j in 0..2 {
            for k in 0..2 {
                for l in 0..2 {
                    let out = table.hop(net, (a, i), (b, j), i == l, f64::INFINITY).secs;
                    let back = table.hop(net, (b, k), (a, l), k == j, f64::INFINITY).secs;
                    best = best.min(out + back + table.turn((b, j), k, true, false).secs + table.turn((a, l), i, true, false).secs);
                }
            }
        }
    }
    best
}

fn check_pairs(mut a: TrackApi, id: u32, stops: &[u32]) -> usize {
    HopTable::prepare(&mut a.w, id, stops, f64::INFINITY);
    let net = &a.w.net;
    let table = a.w.order_table.as_mut().unwrap();
    let motion = net.line_type(id).spec().motion();
    let mut skipped = 0;
    let mut checked = 0;
    for (i, &x) in stops.iter().enumerate() {
        for &y in &stops[i + 1..] {
            let runs = CycleRuns {
                runs: [&[x, y], &[y, x]], line: Some(id), tram: net.run_type([&[x, y], &[]], net.line_pick[id as usize]) == TrainType::Tram, motion,
                one_way: false, turn_s: TurnCosts::line(net, id), exact: [&[], &[]],
                vias: [&[], &[]], lap: LapMode::Either, no_partway: false, is_exact: false, view: crate::track::net::View::Planned, own: [&[], &[]],
            };
            let cycle = net.route_cycle(&runs);
            if let Some(c) = &cycle {
                let path = c.runs.concat();
                let stubs: Vec<_> = path.iter().zip(path.iter().cycle().skip(1))
                    .filter(|&(&p, &q)| net.stub_move_ok(p, q))
                    .map(|(&p, &q)| (net.path_nodes(p).1, net.turns_back(p, q))).collect();
                // (the table leaves out what a train loses standing between its stops)
                let stands = [0, 1].map(|r| net.price_visits(&runs, [&c.runs[0], &c.runs[1]], r).2);
                if !stubs.is_empty() || stands.iter().any(|s| !s.is_empty()) {
                    eprintln!("{} ({x}) to {} ({y}): stub (node, reversal) {stubs:?}, stands between stops by run {stands:?}",
                        net.station_name(x), net.station_name(y));
                    skipped += 1;
                    continue;
                }
            }
            let expected = cycle.map_or(f64::INFINITY, |c| c.cost_s);
            let actual = round_trip(table, net, x, y);
            assert!(actual == expected || (actual - expected).abs() <= 0.001,
                "{} ({x}) to {} ({y}): table {actual}, router {expected}", net.station_name(x), net.station_name(y));
            if expected.is_finite() { checked += 1; }
        }
    }
    eprintln!("T6283 {stops:?}: {checked} routed pairs checked, {skipped} with a stub or a stand between stops skipped");
    checked
}

fn pair_scenes(check: impl Fn(TrackApi, u32, &[u32]) -> usize) {
    let s = double_line();
    // The double line's terminal scissors can require a stub on every pair.
    check(s.a, s.line, &[s.west, s.mid, s.east]);
    let s = single_loop();
    assert!(check(s.a, s.line, &[s.west, s.east]) > 0);
    for through in [false, true] {
        use crate::track::wasm::test_util::{at_node, ends, free, node_near, scenes::*};
        let (mut a, id, stops, _) = city_loop(through);
        // Trains turn at Far's one platform, so its pairs with the loop have no stand between stops.
        let west = ends(at_node(&a, node_near(&a, 0.0, 0.0)), free(-1000.0, 0.0));
        assert_eq!(a.add_route(&west, &[], 1, false), 0, "{}", a.issues());
        let e = piece_near(&a, -700.0, 0.0);
        assert_eq!(a.add_station_as(3, e, -700.0, 0.0, 120, "Far".into(), TEMPLATE_SINGLE, 0, -700.0, 0.0), 0, "{}", a.issues());
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        let stops = [&[station_named(&a, "Far")], &stops[..]].concat();
        assert!(check(a, id, &stops) > 0, "no eligible city loop pair, through={through}");
    }
}

#[test]
fn t6283_table_hops_match_the_router() {
    pair_scenes(check_pairs);
}

#[test]
fn t7101_far_hop_searches_its_heading_once() {
    let (mut a, id, stops, _) = city_loop(true);
    HopTable::prepare(&mut a.w, id, &stops, f64::INFINITY);
    let mut results = vec![];
    let mut max_added = 0usize;
    {
        let net = &a.w.net;
        let table = a.w.order_table.as_deref_mut().unwrap();
        for &x in &stops {
            for side in 0..2 {
                let before = table.searches;
                let mut row = vec![];
                for &y in &stops {
                    if y == x { continue; }
                    for to_side in 0..2 {
                        for fresh in [false, true] {
                            let t = table.hop(net, (x, side), (y, to_side), fresh, f64::INFINITY).secs;
                            row.push(((x, side), (y, to_side), fresh, t));
                        }
                    }
                }
                let added = table.searches - before;
                assert!(added <= 1, "heading ({x}, {side}) searched {added} times on demand");
                max_added = max_added.max(added);
                let after = table.searches;
                for &(from, to, fresh, t) in &row {
                    assert_eq!(table.hop(net, from, to, fresh, f64::INFINITY).secs, t);
                }
                assert_eq!(table.searches, after, "repeat queries for ({x}, {side}) searched again");
                results.extend(row);
            }
        }
    }
    assert_eq!(max_added, 1, "expected at least one heading to run an on-demand search");

    // Every cached answer equals what a fresh table gives.
    let (mut fresh_a, fresh_id, fresh_stops, _) = city_loop(true);
    assert_eq!(fresh_stops, stops);
    for &(from, to, fresh, expected) in &results {
        fresh_a.w.order_table = None;
        HopTable::prepare(&mut fresh_a.w, fresh_id, &fresh_stops, f64::INFINITY);
        let net = &fresh_a.w.net;
        let table = fresh_a.w.order_table.as_deref_mut().unwrap();
        let actual = table.hop(net, from, to, fresh, f64::INFINITY).secs;
        assert_eq!(actual, expected, "hop {from:?} -> {to:?} fresh={fresh}");
    }

    // A tight radius records misses so unreachable hops never trigger repeat searches.
    let min_t = results.iter().map(|r| r.3).filter(|t| t.is_finite()).fold(f64::INFINITY, f64::min);
    let max_t = results.iter().map(|r| r.3).filter(|t| t.is_finite()).fold(0.0_f64, f64::max);
    let tight = (min_t + max_t) * 0.5;
    fresh_a.w.order_table = None;
    HopTable::prepare(&mut fresh_a.w, fresh_id, &fresh_stops, tight);
    let net = &fresh_a.w.net;
    let table = fresh_a.w.order_table.as_deref_mut().unwrap();
    let mut saw_miss = false;
    for &x in &fresh_stops {
        for side in 0..2 {
            let before = table.searches;
            for &y in &fresh_stops {
                if y == x { continue; }
                for to_side in 0..2 {
                    for fresh in [false, true] {
                        let got = table.hop(net, (x, side), (y, to_side), fresh, tight).secs;
                        if !got.is_finite() { saw_miss = true; }
                    }
                }
            }
            assert!(table.searches - before <= 1, "tight radius ({x}, {side}) searched more than once");
            let after = table.searches;
            for &y in &fresh_stops {
                if y == x { continue; }
                for to_side in 0..2 {
                    for fresh in [false, true] {
                        let _ = table.hop(net, (x, side), (y, to_side), fresh, tight);
                    }
                }
            }
            assert_eq!(table.searches, after, "tight radius repeat queries for ({x}, {side}) searched again");
        }
    }
    assert!(saw_miss, "expected at least one hop to miss under tight radius {tight}");
}
