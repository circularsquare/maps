use super::*;

fn city_lap(net: &Network, d: &LineData, junction: u32) -> bool {
    let mut parts = std::collections::HashSet::new();
    let back = net.return_path(&d.stops, &d.path, d.back.as_ref().map(|b| b.path.as_slice()));
    let x = net.node_x[junction as usize];
    for &p in d.path.iter().chain(&back) {
        let (a, b) = net.path_nodes(p);
        if net.node_x[a as usize].max(net.node_x[b as usize]) > x && !parts.insert((a, b)) {
            return false;
        }
    }
    !parts.is_empty()
}

#[test]
fn t6283_click_order_does_not_change_the_round_trip() {
    for through in [false, true] {
        let mut expected = None;
        for clicks in [[1, 2, 3, 4], [1, 4, 3, 2], [4, 2, 1, 3]] {
            let (mut a, id, stations, junction) = order_table::tests::city_loop(through);
            for i in clicks {
                assert_eq!(a.toggle_stop(id, stations[i]), 0, "through={through} {clicks:?} at {i}: {}", a.issues());
            }
            let net = &a.w.net;
            let d = net.line_data(id).unwrap();
            let seconds = route_search::line_cycle_cost(net, id, &d).unwrap();
            eprintln!("through={through} {clicks:?}: {:?} {seconds}s {:?} {:?} {:?}", d.stops, d.circuit.runs(), d.path, d.back);
            assert_eq!(d.stops.len(), stations.len());
            assert!(stations.iter().all(|s| d.stops.contains(s)));
            assert!(city_lap(net, &d, junction));
            assert!((seconds - *expected.get_or_insert(seconds)).abs() <= 0.001);
        }
    }
}

#[test]
fn t6283_hover_leaves_out_the_reorder() {
    let (w, [sa, x1, x2, sb]) = stop_edit_tests::detour_fixture();
    let mut a = api();
    a.w = w;
    let id = a.new_line_id();
    // An old save can contain a manually ordered detour.
    order_table::with_order(false, || {
        assert_eq!(a.set_line_with_trains(id, &[x1, sa, x2], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    });
    let hover = a.click_path(id, sb);
    assert_eq!(order_table::with_order(false, || a.toggle_stop(id, sb)), 0, "{}", a.issues());
    let before = a.w.net.line_data(id).unwrap();
    // (the click may lay crossovers, whose split pieces the hover's own list leaves out)
    a.settle_owed();
    assert_eq!(lines::tail_rows(&hover, 3), a.line_polylines_of(&[id]).as_slice());
    assert_eq!(a.undo(), 0);
    assert_eq!(a.toggle_stop(id, sb), 0, "{}", a.issues());
    let after = a.w.net.line_data(id).unwrap();
    let seconds = |d| route_search::line_cycle_cost(&a.w.net, id, d).unwrap();
    assert!(seconds(&after) + 0.001 < seconds(&before), "{:?} -> {:?}", before.stops, after.stops);
    assert_ne!(before.stops, after.stops);
}

/// T-237: the stop markers' tiers come from the line tool's own search: a station past either
/// end over track the line can carry on over is reachable as it is (the path only grows), a
/// branch past an end too, a station on a bypass changes the path, and a branch the line would
/// have to turn back to reach or a station on other track cannot be added.
#[test]
fn stop_tiers_follow_the_line_tool() {
    let mut a = api();
    let route = |a: &mut TrackApi, ends: [f64; 10], pis: &[f64]| assert_eq!(a.add_route(&ends, pis, 2, false), 0, "{}", a.issues());
    route(&mut a, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 9000.0, 0.0, 0.0], &[]);
    let on_main = |a: &TrackApi, x: f64| (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && a.w.net.project(e, x, 0.0).1 < 0.01 && a.w.net.node_y[a.w.net.edge_a[e as usize] as usize] == 0.0 && a.w.net.node_y[a.w.net.edge_b[e as usize] as usize] == 0.0).unwrap() as f64;
    // a bypass from 2 km to 4 km, a branch from 6 km past the end, one from 4.5 km facing back
    let e1 = on_main(&a, 2000.0);
    let ends = [2.0, e1, 2000.0, 0.0, 0.0, 2.0, e1, 4000.0, 0.0, 0.0];
    route(&mut a, ends, &[3000.0, 800.0, 0.0, 0.0]);
    let e = on_main(&a, 6000.0);
    route(&mut a, [2.0, e, 6000.0, 0.0, 0.0, 0.0, 0.0, 7500.0, 1500.0, 0.0], &[]);
    let e = on_main(&a, 4500.0);
    route(&mut a, [2.0, e, 4500.0, 0.0, 0.0, 0.0, 0.0, 3500.0, -1500.0, 0.0], &[]);
    // other track, not joined
    route(&mut a, [0.0, 0.0, 0.0, 5000.0, 0.0, 0.0, 0.0, 7000.0, 5000.0, 0.0], &[]);
    let nearest = |a: &TrackApi, x: f64, y: f64| (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e)).min_by(|&p, &q| a.w.net.project(p, x, y).1.total_cmp(&a.w.net.project(q, x, y).1)).unwrap();
    let station = |a: &mut TrackApi, x: f64, y: f64, name: &str| -> u32 {
        let e = nearest(a, x, y);
        assert_eq!(a.add_station(2, e, x, y, 200, name.into()), 0, "{name}: {}", a.issues());
        let n = a.w.net.node_count() as u32;
        (0..n).filter(|&k| a.w.net.node_ok(k) && a.w.net.platform_len(k) > 0).min_by(|&p, &q| {
            let d = |k: u32| (a.w.net.node_x[k as usize] - x).hypot(a.w.net.node_y[k as usize] - y);
            d(p).total_cmp(&d(q))
        }).unwrap()
    };
    let first = station(&mut a, 1000.0, 0.0, "A");
    let last = station(&mut a, 5000.0, 0.0, "B");
    // T-5049: real loops only — reversing at B onto the facing-back branch requires two-way track at B.
    let mut b_edges: Vec<u32> = a.w.net.node_ports[last as usize].ends().iter().map(|&c| c >> 1).collect();
    if let Some((ae, _)) = a.w.net.anchor_of(last) {
        b_edges.push(ae);
    }
    for be in b_edges {
        if a.w.net.edge_tracks[be as usize] == 2 {
            assert_eq!(a.set_tracks_way(&[be, be], &[0, 1], &[3, 3]), 0, "{}", a.issues());
        }
    }
    // T-5414 / T-6111: real loops only — turning back at A on its eastbound track without changing track choice at D,
    // keeping the A-B main eastbound track two-way so [A, B] needs no turnback crossover in prev_app, and laying a
    // crossover east of A so westbound returns from C/Y can reach A's eastbound track without splitting prev_app.
    if let Some((ae, _)) = a.w.net.anchor_of(first) {
        if let Some(s) = a.w.net.slot_ways(ae).iter().position(|&w| w == crate::track::compile::WAY_AB) {
            assert_eq!(a.set_tracks_way(&[ae], &[s as u8], &[3]), 0, "{}", a.issues());
        }
        a.set_route_join(&[1400.0, -2.0, 1600.0, 2.0]);
        assert_eq!(a.add_route(&[2.0, ae as f64, 1400.0, 0.0, 0.0, 2.0, ae as f64, 1600.0, 0.0, 0.0], &[], 1, false), 0, "{}", a.issues());
        a.set_route_join(&[]);
    }
    for mx in [3000.0, 4250.0] {
        let me = on_main(&a, mx) as u32;
        if let Some(s) = a.w.net.slot_ways(me).iter().position(|&w| w == crate::track::compile::WAY_AB) {
            assert_eq!(a.set_tracks_way(&[me], &[s as u8], &[3]), 0, "{}", a.issues());
        }
    }
    let between = station(&mut a, 3000.0, 0.0, "M");
    let past_end = station(&mut a, 8000.0, 0.0, "C");
    let before_start = station(&mut a, 300.0, 0.0, "D");
    let bypass = station(&mut a, 3000.0, 650.0, "S");
    let branch = station(&mut a, 7200.0, 1300.0, "Y");
    let facing_back = station(&mut a, 3700.0, -1300.0, "Z");
    let other = station(&mut a, 6000.0, 5000.0, "E");
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &[first, last], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    let raw = a.stop_tiers(id);
    let tiers: std::collections::HashMap<u32, f64> = raw.chunks(3).map(|c| (c[0] as u32, c[1])).collect();
    assert_eq!(tiers.len(), 9);
    // Bulk markers read the stored route (E25): facing_back is tier 2 away from the pointer, tier 4 on hover;
    // disconnected station E is tier 2 (clickable, commits unrouted, T-7162).
    let want = [(first, 0.0), (last, 0.0), (between, 1.0), (past_end, 1.0), (before_start, 1.0), (bypass, 2.0), (branch, 1.0), (facing_back, 2.0), (other, 2.0)];
    for (n, t) in want {
        assert_eq!(tiers[&n], t, "station {}", a.w.net.station_name(n));
    }
    for c in raw.chunks(3) {
        assert_eq!(c[2], -1.0);
    }
    // and a click does what the hover preview says
    let path = a.line_path(id);
    for (n, t) in want {
        let click = a.click_path(id, n);
        if t == 0.0 {
            assert_eq!(click[0], -1.0, "station {}", a.w.net.station_name(n));
            continue;
        }
        if t == 3.0 {
            assert_eq!(click[0], 3.0, "station {}", a.w.net.station_name(n));
            assert_eq!(click.len(), 3, "unreachable station draws nothing ahead");
            assert_ne!(a.add_stop(id, n), 0, "unreachable station refused");
            continue;
        }
        let hover_t = if n == facing_back { 4.0 } else { t };
        assert_eq!(click[0], hover_t, "click_path tier for {}", a.w.net.station_name(n));
        assert_eq!(click[1], if n == facing_back { last as f64 } else { -1.0 }, "click_path reversal for {}", a.w.net.station_name(n));
        assert_eq!(click[2], if n == other { 1.0 } else { -1.0 }, "click_path says no track joins {} to the line (1) or not (-1)", a.w.net.station_name(n));
        let guess: std::collections::BTreeSet<u32> = lines::tail_edges(&click, 3).iter().map(|&e| e as u32).collect();
        let live_before: std::collections::BTreeSet<u32> = (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e)).collect();
        assert_eq!(a.add_stop(id, n), 0, "{}", a.issues());
        a.settle_owed();
        let grown = a.line_path(id);
        // T-4147: the path read at the hover is the one the click's edit takes (excluding any new turnback pieces laid by the edit)
        assert_eq!(guess, grown.iter().chain(&a.line_back_path(id)).map(|&p| p >> 1).filter(|e| live_before.contains(e)).collect(), "station {}", a.w.net.station_name(n));
        if hover_t == 4.0 {
            assert_eq!(a.line_reversals(id), vec![1.0], "trains reverse at B, stop 1 of A, B, Z");
        } else {
            assert_eq!(grown.windows(path.len()).any(|w| w == path), hover_t == 1.0, "station {}", a.w.net.station_name(n));
        }
        assert_eq!(a.undo(), 0);
    }
    // T-4097: the path read over a stop is the one taking it out takes, round the bypass too
    for via in [between, bypass] {
        assert_eq!(a.set_stops(id, &[first, via, last]), 0, "{}", a.issues());
        let click = a.click_path(id, via);
        assert_eq!((click[0], click[1], click[2]), (-1.0, -1.0, -1.0), "removal keeps bulk tier");
        let guess: std::collections::BTreeSet<u32> = lines::tail_edges(&click, 3).iter().map(|&e| e as u32).collect();
        let was = a.line_path(id);
        assert_eq!(a.take_stop(id, via), 0, "{}", a.issues());
        assert_eq!(a.line_stops(id), vec![first, last]);
        assert_eq!(guess, a.line_path(id).iter().chain(&a.line_back_path(id)).map(|&p| p >> 1).collect(), "station {}", a.w.net.station_name(via));
        assert_eq!(was == a.line_path(id), via == between, "only the bypass moves the path");
        let after = a.click_path(id, via);
        assert_eq!(after[0], if via == between { 1.0 } else { 2.0 }, "an insert now");
        assert_eq!(a.undo(), 0);
        assert_eq!(a.undo(), 0);
    }
    // with no route yet, every station counts as on-route (tier 1.0), including disconnected stations (T-7162)
    let lone = a.new_line_id();
    assert_eq!(a.set_line_with_trains(lone, &[first], 0, 0, 0, 30.0, 180.0, 0, 0, "One".into()), 0, "{}", a.issues());
    let tiers: std::collections::HashMap<u32, f64> = a.stop_tiers(lone).chunks(3).map(|c| (c[0] as u32, c[1])).collect();
    assert_eq!((tiers[&past_end], tiers[&bypass], tiers[&other]), (1.0, 1.0, 1.0));
}

/// T-4374: a loop whose first station is removed closes again on its new first stop (T-3050), as
/// taking the stop out of the line does, instead of turning into an open line.
#[test]
fn removing_a_loops_first_station_keeps_the_loop() {
    let mut a = api();
    let (w, ns) = super::super::super::tests::ring_fixture();
    a.w = w;
    let id = a.new_line_id();
    let mut stops = ns[..4].to_vec();
    stops.push(ns[0]);
    assert_eq!(a.set_line_with_trains(id, &stops, 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_loop(id), crate::track::net::LoopKind::Circle);
    assert_eq!(a.remove_station(ns[0]), 0, "{}", a.issues());
    a.settle_owed();
    assert_eq!(a.w.net.line_stops(id), &[ns[1], ns[2], ns[3], ns[1]]);
    assert_eq!(a.w.net.line_loop(id), crate::track::net::LoopKind::Circle, "still a circle");
    assert!(a.w.net.check_line(id).is_ok());
}

/// T-6073: a 3 km built double-track 12-node ring with stations at nodes 0, 5, 6, 9 (A, B, C, D) so arcs are
/// A-B 5/12 (> L/3), B-C 1/12, C-D 3/12, D-A 3/12; auto crossovers and turnbacks on.
fn uneven_double_ring() -> (TrackApi, [u32; 4]) {
    use super::super::super::tests::{edge_with, node, world};
    use crate::track::wasm::Tracks;
    let r = 3000.0;
    let n_ring = 12usize;
    let step = 2.0 * std::f64::consts::PI / n_ring as f64;
    let mut w = world();
    let ns: Vec<u32> = (0..n_ring)
        .map(|i| {
            let a = i as f64 * step;
            node(&mut w, r * a.cos(), r * a.sin(), 0)
        })
        .collect();
    let pi = r / (step * 0.5).cos();
    for i in 0..n_ring {
        let a = (i as f64 + 0.5) * step;
        edge_with(&mut w, ns[i], ns[(i + 1) % n_ring], &[(pi * a.cos(), pi * a.sin())], 0, Tracks::new(2), true).unwrap();
    }
    let mut a = crate::track::wasm::test_util::api_rich();
    a.w = w;
    let stops = [ns[0], ns[5], ns[6], ns[9]];
    for (i, &n) in stops.iter().enumerate() {
        assert_eq!(a.set_station(n, 200, format!("S{i}")), 0, "{}", a.issues());
    }
    (a, stops)
}

/// Earlier ends' crossovers must not send a run across the ring and back.
#[test]
fn t6073_ring_clicked_in_order_keeps_its_order() {
    let (mut a, [sa, sb, sc, sd]) = uneven_double_ring();
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &[sa], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    assert_eq!(a.add_stop(id, sb), 0, "{}", a.issues());
    assert_eq!(a.add_stop(id, sc), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_stops(id), &[sa, sb, sc], "after clicking A, B, C");
    let passes_d = a.w.net.line_path(id).iter().any(|&p| {
        let (u, v) = a.w.net.path_nodes(p);
        u == sd || v == sd
    });
    assert!(!passes_d, "run 0 after C must not pass D");
    assert_eq!(a.add_stop(id, sd), 0, "{}", a.issues());
    let ring = [sa, sb, sc, sd];
    let stops = a.w.net.line_stops(id);
    assert_eq!(stops.len(), ring.len());
    assert!(ring.iter().all(|s| stops.contains(s)));
    for pair in stops.windows(2) {
        let index = |s| ring.iter().position(|&n| n == s).unwrap();
        assert!(matches!(index(pair[0]).abs_diff(index(pair[1])), 1 | 3), "{stops:?}");
    }
    for run in a.w.net.line_runs(id) {
        assert!(!run.windows(3).any(|w| [w[0].serves, w[1].serves, w[2].serves] == [sa, sc, sb]), "{run:?}");
    }
}
