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
            eprintln!("through={through} {clicks:?}: {:?} {seconds}s {:?} {:?} {:?}", d.stops, d.runs, d.path, d.back);
            assert_eq!(d.stops.len(), stations.len());
            assert!(stations.iter().all(|s| d.stops.contains(s)));
            assert!(city_lap(net, &d, junction));
            assert!((seconds - *expected.get_or_insert(seconds)).abs() <= 0.001);
        }
    }
}

#[test]
fn t6283_end_line_at_keeps_the_chosen_end() {
    let (w, [sa, x1, x2, sb]) = stop_edit_tests::detour_fixture();
    let mut a = api();
    a.w = w;
    let id = a.new_line_id();
    order_table::with_order(false, || {
        assert_eq!(a.set_line_with_trains(id, &[x2, sa, x1, sb], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    });
    assert_eq!(a.end_line_at(id, 1), 0, "{}", a.issues());
    assert_eq!(a.line_stops(id), [sa, x1, sb]);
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
    let edges: Vec<_> = lines::drawn_edges(&a.w.net, id, &before).into_iter().map(f64::from).collect();
    assert_eq!(hover[2..], edges);
    assert_eq!(a.undo(), 0);
    assert_eq!(a.toggle_stop(id, sb), 0, "{}", a.issues());
    let after = a.w.net.line_data(id).unwrap();
    let seconds = |d| route_search::line_cycle_cost(&a.w.net, id, d).unwrap();
    assert!(seconds(&after) + 0.001 < seconds(&before), "{:?} -> {:?}", before.stops, after.stops);
    assert_ne!(before.stops, after.stops);
}

#[test]
fn degenerate_routes_do_not_panic() {
    let mut a = api();
    let same: Vec<f64> = free(10.0, 10.0).iter().chain(free(10.0, 10.0).iter()).copied().collect();
    assert_eq!(a.preview_route(&same, &[], 2, false)[0], 0.0);
    assert_ne!(a.add_route(&same, &[], 2, false), 0);
    let ends: Vec<f64> = free(0.0, 0.0).iter().chain(free(1000.0, 0.0).iter()).copied().collect();
    assert_eq!(a.preview_route(&ends, &[0.0, 0.0, 0.0, 0.0], 2, false)[0], 0.0);
    assert_eq!(a.preview_route(&ends, &[1000.0, 0.0, 0.0, 0.0, 500.0, 0.0, 0.0, 0.0], 2, false)[0], 0.0);
    assert_eq!(a.add_route(&ends, &[], 2, false), 0);
    let n = a.nodes_info()[0];
    let e = a.edges_info()[0];
    // From a node to the same node, and onto the edge at its own end.
    let r = [1.0, n, 0.0, 0.0, 0.0, 1.0, n, 0.0, 0.0, 0.0];
    assert_eq!(a.preview_route(&r, &[], 2, false)[0], 0.0);
    let r = [1.0, n, 0.0, 0.0, 0.0, 2.0, e, 1.0, 0.0, 0.0];
    assert_eq!(a.preview_route(&r, &[], 2, false)[0], 0.0);
    let r = [2.0, e, 500.0, 0.0, 0.0, 2.0, e, 500.0, 0.0, 0.0];
    assert_eq!(a.preview_route(&r, &[], 2, false)[0], 0.0);
    assert_eq!(a.edges_info().len(), 10);
}

#[test]
fn branch_leaves_along_the_heading() {
    let mut a = api();
    let ends: Vec<f64> = free(0.0, 0.0).iter().chain(free(4000.0, 0.0).iter()).copied().collect();
    assert_eq!(a.add_route(&ends, &[], 2, false), 0);
    let e = a.edges_info()[0];
    // Branch from the middle of the edge, off to the north-east.
    let ends = [2.0, e, 2000.0, 5.0, 0.0, 0.0, 0.0, 3500.0, 1500.0, 0.0];
    let pv = a.preview_route(&ends, &[], 2, false);
    assert_eq!(pv[0], 1.0, "{}", a.issues());
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    assert_eq!(a.edges_info().len() / 10, 3);
    let j = a.nodes_info().chunks(10).find(|c| c[4] == 3.0).map(|c| c[0]);
    assert!(j.is_some(), "a junction");
    // Extending a track end, turning a little.
    let end_node = a.nodes_info().chunks(10).find(|c| (c[1] - 4000.0).abs() < 1e-3).unwrap()[0];
    let ends = [1.0, end_node, 0.0, 0.0, 0.0, 0.0, 0.0, 6000.0, -600.0, 0.0];
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    // Undo all three, redo one.
    assert_eq!(a.undo(), 0);
    assert_eq!(a.undo(), 0);
    assert_eq!(a.edges_info().len() / 10, 1);
    assert_eq!(a.redo(), 0);
    assert_eq!(a.edges_info().len() / 10, 3);
    // A segment that ends 100 m past water has no land for a ramp down (T-656): its new end stays up
    // (T-2414).
    let mut w = api();
    w.w.net.set_water_mask(Box::new(|x: f64, _y: f64| x > 1000.0 && x < 1500.0));
    w.w.reload();
    let ends: Vec<f64> = free(0.0, 0.0).iter().chain(free(1600.0, 0.0).iter()).copied().collect();
    assert_eq!(w.add_route(&ends, &[], 2, false), 0, "{}", w.issue_kinds());
    assert!(w.nodes_info().chunks(10).any(|c| (c[1] - 1600.0).abs() < 1e-3 && c[3] == 1.0), "{:?}", w.nodes_info());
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
    // Bulk markers read the stored route (E25): facing_back is tier 2 away from the pointer, tier 4 on hover.
    let want = [(first, 0.0), (last, 0.0), (between, 1.0), (past_end, 1.0), (before_start, 1.0), (bypass, 2.0), (branch, 1.0), (facing_back, 2.0), (other, 3.0)];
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
            assert_eq!(click.len(), 2, "unreachable station draws nothing ahead");
            assert_ne!(a.add_stop(id, n), 0, "unreachable station refused");
            continue;
        }
        let hover_t = if n == facing_back { 4.0 } else { t };
        assert_eq!(click[0], hover_t, "click_path tier for {}", a.w.net.station_name(n));
        assert_eq!(click[1], if n == facing_back { last as f64 } else { -1.0 }, "click_path reversal for {}", a.w.net.station_name(n));
        let guess: std::collections::BTreeSet<u32> = click[2..].iter().map(|&e| e as u32).collect();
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
        assert_eq!((click[0], click[1]), (-1.0, -1.0), "removal keeps bulk tier");
        let guess: std::collections::BTreeSet<u32> = click[2..].iter().map(|&e| e as u32).collect();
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
    // with no route yet, every station joined to the one stop counts as on it
    let lone = a.new_line_id();
    assert_eq!(a.set_line_with_trains(lone, &[first], 0, 0, 0, 30.0, 180.0, 0, 0, "One".into()), 0, "{}", a.issues());
    let tiers: std::collections::HashMap<u32, f64> = a.stop_tiers(lone).chunks(3).map(|c| (c[0] as u32, c[1])).collect();
    assert_eq!((tiers[&past_end], tiers[&bypass], tiers[&other]), (1.0, 1.0, 3.0));
}

/// T-797 B3: from M, Br is reached only by running out past T to the bare end X and back.
#[test]
fn a_station_past_a_headshunt_reverses_at_the_track_end() {
    use super::super::super::tests::{line, reversal_fixture_with};
    let mut a = api();
    let (w, [x, t, _, m, br]) = reversal_fixture_with(false);
    a.w = w;
    let id = line(&mut a.w, &[m], [6.0, 3.0, 0.0]);
    let raw = a.stop_tiers(id);
    let tier = |n: u32| raw.chunks(3).find(|c| c[0] as u32 == n).map(|c| (c[1], c[2])).unwrap();
    assert_eq!(tier(br), (1.0, -1.0));
    assert_eq!(tier(t), (1.0, -1.0));
    let click = a.click_path(id, br);
    assert_eq!((click[0], click[1]), (4.0, x as f64));
    assert_eq!(a.add_stop(id, br), 0, "{}", a.issues());
    a.settle_owed();
    assert_eq!(a.line_stops(id), vec![m, br]);
    assert_eq!(a.line_end_turns(id), vec![x as f64]);
    assert!(a.line_reversals(id).is_empty());
    let split = a.line_dwell_split(id);
    assert!((split[1] - 4.0 * 180.0).abs() < 1e-9, "two ends and the track end both ways: {split:?}");
}

/// T-3541: blueprint drawn on from the bare end a running line turns at leaves it turning there and
/// running; once that track is built the line turns at its new end, still running.
#[test]
fn blueprint_past_a_headshunt_leaves_the_line_running() {
    use super::super::super::tests::{line, reversal_fixture_with};
    let mut a = api();
    let (w, [x, _, _, m, br]) = reversal_fixture_with(false);
    a.w = w;
    let id = line(&mut a.w, &[m, br], [6.0, 3.0, 0.0]);
    assert_eq!(a.line_end_turns(id), vec![x as f64]);
    let ends = [1.0, x as f64, 0.0, 0.0, 0.0, 0.0, 0.0, -4000.0, 0.0, 0.0];
    assert_eq!(a.add_route(&ends, &[], 1, false), 0, "{}", a.issues());
    let ls = &a.w.svc.lines[id as usize];
    assert!(ls.ok && ls.running, "a blueprint past X stops the line");
    assert_eq!(a.line_end_turns(id), vec![x as f64]);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    // (built at once, nothing asked: the line's return is reported rerouted)
    assert_eq!(a.edit_impact(), vec![id as f64, crate::track::world::Impact::Rerouted as u8 as f64, 0.0]);
    let ls = &a.w.svc.lines[id as usize];
    assert!(ls.ok && ls.running, "built past X, the line no longer runs");
    assert_ne!(a.line_end_turns(id), vec![x as f64], "X is no track end once built past");
}

/// T-3595: as above, but the new track ends at a station the line does not stop at. Built, X is no
/// track end; the line turns at the station's end instead, running in and out without stopping.
#[test]
fn built_past_a_headshunt_to_a_station_leaves_the_line_running() {
    use super::super::super::tests::{line, reversal_fixture_with, station};
    use crate::track::world::Impact;
    let mut a = api();
    let (w, [x, _, _, m, br]) = reversal_fixture_with(false);
    a.w = w;
    let id = line(&mut a.w, &[m, br], [6.0, 3.0, 0.0]);
    let ends = [1.0, x as f64, 0.0, 0.0, 0.0, 0.0, 0.0, -4000.0, 0.0, 0.0];
    assert_eq!(a.add_route(&ends, &[], 1, false), 0, "{}", a.issues());
    let net = &a.w.net;
    let far = (0..net.node_count() as u32).filter(|&n| net.node_ok(n)).min_by(|&p, &q| {
        let d = |n: u32| (net.node_x[n as usize] + 4000.0).hypot(net.node_y[n as usize]);
        d(p).total_cmp(&d(q))
    }).unwrap();
    station(&mut a.w, far, 200);
    let ls = &a.w.svc.lines[id as usize];
    assert!(ls.ok && ls.running, "a station on blueprint past X stops the line");
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(a.edit_impact(), vec![id as f64, Impact::Rerouted as u8 as f64, 0.0]);
    let ls = &a.w.svc.lines[id as usize];
    assert!(ls.ok && ls.running, "built past X to a station, the line no longer runs");
    assert_eq!(a.line_end_turns(id), vec![far as f64], "it turns at the new end, the station");
    assert!(!ls.runs.iter().any(|r| r.stop_idx.iter().any(|&k| r.nodes[k as usize] == far)), "and does not stop there");
    // built on again past that station: the line turns at the newer end, still running
    let fx = a.w.net.node_x[far as usize];
    let on = [1.0, far as f64, fx, 0.0, 0.0, 0.0, 0.0, fx - 1500.0, 0.0, 0.0];
    assert_eq!(a.add_route(&on, &[], 1, false), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(a.edit_impact(), vec![id as f64, Impact::Rerouted as u8 as f64, 0.0]);
    let ls = &a.w.svc.lines[id as usize];
    assert!(ls.ok && ls.running, "built past the station too, the line no longer runs");
    let turns = a.line_end_turns(id);
    assert!(turns.len() == 1 && turns[0] as u32 != far, "it turns at the newest end, {turns:?}");
}

/// T-798: on a ring the first stop's marker closes the line into a circle, then opens it; a
/// closed line takes new stops inside the loop only.
#[test]
fn the_first_stop_closes_and_opens_a_loop() {
    let mut a = api();
    let (w, ns) = super::super::super::tests::ring_fixture();
    a.w = w;
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &ns[..4], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    let tier = |a: &TrackApi, n: u32| a.stop_tiers(id).chunks(3).find(|c| c[0] as u32 == n).unwrap()[1];
    assert_eq!(tier(&a, ns[0]), 5.0, "closes");
    assert_eq!(tier(&a, ns[3]), 5.0, "T-3203: the last stop closes it too");
    let mut stops = ns[..4].to_vec();
    stops.push(ns[0]);
    assert_eq!(a.set_stops(id, &stops), 0, "{}", a.issues());
    assert_eq!(a.line_loop(id), 1, "a circle");
    assert_eq!(tier(&a, ns[0]), 6.0, "opens");
    // S4 and S5 lie on the closing stretch: added between S3 and the closing S0
    assert_eq!(a.add_stop(id, ns[4]), 0, "{}", a.issues());
    assert_eq!(a.line_stops(id), vec![ns[0], ns[1], ns[2], ns[3], ns[4], ns[0]]);
    assert_eq!(a.undo(), 0);
    assert_eq!(tier(&a, ns[5]), 1.0, "on the loop's path");
    assert_eq!(a.set_stops(id, &ns[..4]), 0);
    assert_eq!(a.line_loop(id), 0);
    // two stops are enough when the track leads on round (on straight track, going back the
    // way it came makes no loop: the T-797 test above keeps tier 0 there)
    let mut b = api();
    let (w, ns) = super::super::super::tests::ring_fixture();
    b.w = w;
    let id = b.new_line_id();
    assert_eq!(b.set_line_with_trains(id, &ns[..2], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0);
    assert_eq!(b.stop_tiers(id).chunks(3).find(|c| c[0] as u32 == ns[0]).unwrap()[1], 5.0, "the ring leads round");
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

/// T-4374: each problem with a line's stops is its own issue; LineStops is only a line with
/// fewer than two stops and a path to run.
#[test]
fn each_problem_with_a_lines_stops_is_named() {
    use crate::track::net::Issue;
    let mut a = api();
    let (w, ns) = super::super::super::tests::ring_fixture();
    a.w = w;
    let id = a.new_line_id();
    let ring_stops = [ns[0], ns[1], ns[2], ns[0]];
    assert_eq!(a.set_line_with_trains(id, &ring_stops, 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    let net = &a.w.net;
    let path = net.line_path(id).to_vec();
    let check = |stops: &[u32]| net.check_route_with(id, stops, &path, false, net.line_back[id as usize].as_ref(), net.line_rules(id), net.line_runs(id)).map(|_| ());
    assert_eq!(check(&ring_stops), Ok(()));
    assert_eq!(check(&[ns[0]]), Err(Issue::LineStops { line: id }));
    assert_eq!(check(&[ns[0], ns[1], ns[1], ns[2]]), Err(Issue::StopTwice { line: id, node: ns[1] }));
    assert_eq!(check(&[ns[0], 99_999, ns[2]]), Err(Issue::StopNotStation { line: id, node: 99_999 }));
    assert_eq!(check(&[ns[2], ns[1], ns[0]]), Err(Issue::StopsOffPath { line: id }), "the path starts at another stop");
    assert_eq!(check(&[ns[0], ns[2], ns[1], ns[2]]), Err(Issue::StopsOffPath { line: id }), "not along the path in order");
}

/// T-4223: a line round part of a ring closes into a circle however long the stretch from its last
/// stop round to its first, stop-less: going back over its own track is no way round.
#[test]
fn a_long_stretch_without_stops_still_closes() {
    use super::super::super::tests::{edge, node, station, world};
    for r in [3000.0, 30000.0] {
        let mut w = world();
        let ns: Vec<u32> = (0..6).map(|i| {
            let a = i as f64 * std::f64::consts::PI / 3.0;
            node(&mut w, r * a.cos(), r * a.sin(), 0)
        }).collect();
        let pi = r / (std::f64::consts::PI / 6.0).cos();
        for i in 0..6 {
            let a = (i as f64 + 0.5) * std::f64::consts::PI / 3.0;
            edge(&mut w, ns[i], ns[(i + 1) % 6], &[(pi * a.cos(), pi * a.sin())], 0).unwrap();
        }
        for &n in &ns[..3] {
            station(&mut w, n, 200);
        }
        let mut a = api();
        a.w = w;
        let id = a.new_line_id();
        assert_eq!(a.set_line_with_trains(id, &ns[..3], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
        let tier = |a: &TrackApi, n: u32| a.stop_tiers(id).chunks(3).find(|c| c[0] as u32 == n).unwrap()[1];
        assert_eq!(tier(&a, ns[0]), 5.0, "radius {r}: the first stop closes");
        assert_eq!(tier(&a, ns[2]), 5.0, "radius {r}: the last stop closes");
        let mut stops = ns[..3].to_vec();
        stops.push(ns[0]);
        assert_eq!(a.set_stops(id, &stops), 0, "{}", a.issues());
        assert_eq!(a.line_loop(id), 1, "radius {r}: a circle");
        assert!(a.w.net.path_reversals(a.w.net.line_path(id)).is_empty(), "radius {r}: never turning back");
    }
}

/// T-6026: removing a closed circle's first stop keeps it a circle with no reversal, even on a 30 km ring.
#[test]
fn t6026_a_closed_circle_stays_one_when_its_first_stop_goes() {
    use super::super::super::tests::{edge, node, station, world};
    let r = 30000.0;
    let mut w = world();
    let ns: Vec<u32> = (0..6).map(|i| {
        let a = i as f64 * std::f64::consts::PI / 3.0;
        node(&mut w, r * a.cos(), r * a.sin(), 0)
    }).collect();
    let pi = r / (std::f64::consts::PI / 6.0).cos();
    for i in 0..6 {
        let a = (i as f64 + 0.5) * std::f64::consts::PI / 3.0;
        edge(&mut w, ns[i], ns[(i + 1) % 6], &[(pi * a.cos(), pi * a.sin())], 0).unwrap();
    }
    for &n in &ns[..4] {
        station(&mut w, n, 200);
    }
    let mut a = api();
    a.w = w;
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &ns[..4], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    let mut stops = ns[..4].to_vec();
    stops.push(ns[0]);
    assert_eq!(a.set_stops(id, &stops), 0, "{}", a.issues());
    assert_eq!(a.line_loop(id), 1, "closed circle");
    assert_eq!(a.take_stop(id, ns[0]), 0, "{}", a.issues());
    assert_eq!(a.line_loop(id), 1, "stays a circle after removing first stop");
    assert!(a.w.net.path_reversals(a.w.net.line_path(id)).is_empty(), "no reversal");
}

/// T-3042: a junction a looped route passes twice is one mark, at its first pass.
#[test]
fn a_junction_passed_twice_is_one_mark() {
    let (w, [a0, b, m, j, k]) = super::turn_tests::teardrop_west();
    let mut a = api();
    a.w = w;
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &[a0, b, m, k], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    assert_eq!(a.turn_end(id, m), 0, "{}", a.issues());
    assert_eq!(a.turn_end(id, b), 0, "{}", a.issues());
    assert_eq!(a.set_line_one_way(id, false), 0, "{}", a.issues());
    if a.blueprint_cost() > 0.0 {
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
    }
    let (jx, jy) = (a.w.net.node_x[j as usize], a.w.net.node_y[j as usize]);
    let marks = a.line_marks(id);
    let (mut i, mut at_j) = (0, vec![]);
    while i + 5 < marks.len() {
        let n = marks[i + 5] as usize;
        if (marks[i + 3] - jx).hypot(marks[i + 4] - jy) < 1.0 {
            at_j.push((marks[i], marks[i + 1]));
        }
        i += 6 + n;
    }
    assert_eq!(at_j.len(), 1, "the junction J passed twice is one mark: {marks:?}");
    assert_eq!(at_j[0].0, 4.0, "junction mark at J: {at_j:?}");
}

/// T-6043: a line's partway reversals are its changes of ends per round trip beyond its line ends (open 2, balloon 1,
/// circle 0), wherever they happen; T-5685's ring counts 0, and adding a dead-end spur stop visited by both runs
/// counts 4 per round trip.
#[test]
fn t6043_a_line_turning_only_at_its_ends_counts_no_partway() {
    let mut a = crate::track::wasm::test_util::api_rich();
    let (w, ns) = crate::track::tests::ring_fixture();
    a.w = w;
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &ns[..4], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    a.construct_all();
    crate::track::wasm::test_util::auto_off(&mut a);
    assert_eq!(a.set_stops(id, &ns[..5]), 0, "{}", a.issues());
    let back = a.w.net.back_path(id).unwrap_or_default();
    assert_eq!(a.w.net.runs_partway_reversals(a.w.net.line_runs(id), [a.w.net.line_path(id), &back], false), 0);
    assert_eq!(a.w.net.turn_count(id, a.w.net.line_stops(id), a.w.net.line_path(id)), 0);
    assert_eq!(a.stop_tiers(id).chunks(3).find(|c| c[0] as u32 == ns[0]).unwrap()[1], 5.0, "Close loop offered");
    // A stop at the end of a dead-end spur, visited by both runs, adds four changes of ends per round trip.
    a.set_auto_crossovers(true);
    a.auto_turnbacks = true;
    let e12 = (0..a.w.net.edge_count() as u32)
        .find(|&e| a.w.net.edge_ok(e) && {
            let (u, v) = (a.w.net.edge_a[e as usize], a.w.net.edge_b[e as usize]);
            (u == ns[1] && v == ns[2]) || (u == ns[2] && v == ns[1])
        })
        .expect("edge ns[1]--ns[2]");
    let mid = a.w.net.edge_len[e12 as usize] * 0.5;
    let spur_ends: Vec<f64> = [2.0, e12 as f64, mid, 0.0, 0.0].into_iter().chain(free(-1500.0, 4200.0)).collect();
    assert_eq!(a.add_route(&spur_ends, &[], 2, true), 0, "{}", a.issues());
    let spur = (0..a.w.net.node_count() as u32)
        .filter(|&n| a.w.net.node_ok(n))
        .max_by(|&p, &q| a.w.net.node_y[p as usize].total_cmp(&a.w.net.node_y[q as usize]))
        .unwrap();
    assert_eq!(a.set_station(spur, 200, "S".into()), 0, "{}", a.issues());
    a.construct_all();
    // The reversal count needs a line visiting the spur in both directions.
    assert_eq!(order_table::with_order(false, || a.set_stops(id, &[ns[0], ns[1], spur, ns[2], ns[3], ns[4]])), 0, "{}", a.issues());
    let back = a.w.net.back_path(id).unwrap_or_default();
    assert_eq!(a.w.net.runs_partway_reversals(a.w.net.line_runs(id), [a.w.net.line_path(id), &back], false), 4);
    assert_eq!(a.w.net.turn_count(id, a.w.net.line_stops(id), a.w.net.line_path(id)), 4);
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

/// T-6073: when auto-build crossovers is off, an end-moving click does not price turnbacks the commit will not lay,
/// so on the uneven ring with crossovers only at A and B, clicking C takes the quicker existing-track order `[A, C, B]`.
#[test]
fn t6073_auto_crossovers_off_keeps_existing_track_order() {
    let (mut a, [sa, sb, sc, _]) = uneven_double_ring();
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &[sa], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    assert_eq!(a.add_stop(id, sb), 0, "{}", a.issues());
    crate::track::wasm::test_util::auto_off(&mut a);
    assert_eq!(a.add_stop(id, sc), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_stops(id), &[sa, sc, sb], "auto crossovers off prices existing track only");
}

/// T-6073: when two end-moving proposal winners tie on cycle cost (`[A, B, C]` append vs `[C, A, B]` prepend on a
/// 5-node ring where A-B is 1/5 and B-C = C-A = 2/5), `beats_choice` breaks the tie in favour of append (D4).
#[test]
fn t6073_beats_choice_prefers_append_on_tied_proposals() {
    use super::super::super::tests::{edge_with, node, world};
    use crate::track::wasm::Tracks;
    let r = 3000.0;
    let n_ring = 5usize;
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
        edge_with(&mut w, ns[i], ns[(i + 1) % n_ring], &[(pi * a.cos(), pi * a.sin())], 0, Tracks::new(2), false).unwrap();
    }
    let mut a = crate::track::wasm::test_util::api_rich();
    a.w = w;
    let [sa, sb, sc] = [ns[0], ns[1], ns[3]];
    for (i, &n) in [sa, sb, sc].iter().enumerate() {
        assert_eq!(a.set_station(n, 200, format!("S{i}")), 0, "{}", a.issues());
    }
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &[sa], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    assert_eq!(a.add_stop(id, sb), 0, "{}", a.issues());
    assert_eq!(a.add_stop(id, sc), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_stops(id), &[sa, sb, sc], "append beats tied prepend proposal");
}

/// T-6073: `propose_cands` shared by `lay_input` and `choose_runs_in` restricts proposals to turnbacks once an
/// existing-track cycle closes under `MidRun::UntilClosed`.
#[test]
fn t6073_propose_cands_turns_only_once_closed() {
    use super::super::crossovers::{propose_cands, MidRun};
    assert!(!propose_cands(MidRun::UntilClosed, true).mid.allows(0));
    for closed in [false, true] {
        let mut own = propose_cands(MidRun::OwnTrack, closed);
        own.mid.refresh(|| vec![0]);
        assert_eq!(own.mid.allows(0), !closed);
    }
    assert!(propose_cands(MidRun::UntilClosed, false).mid.allows(0));
    assert!(propose_cands(MidRun::Lay, true).mid.allows(0));
}

/// T-6102: an open line on a plain double-track ring whose end stations sit partway along pieces (anchors, cutting
/// their pieces into parts) offers Close loop (tier 5) at both ends and closes into a reversal-free Circle; a line on
/// the same ring with a dead-end double-track spur whose closed Circle retraces the spur on the other track still
/// refuses Close loop (pinning track-blind `back_over`).
#[test]
fn t6102_plain_ring_with_midpiece_stations_closes_at_either_end() {
    use crate::track::net::{path_edge, path_key, path_part};
    use crate::track::wasm::test_util::{at_node, ends, node_near, scenes};
    let mut s = scenes::double_ring();
    let id = s.a.new_line_id();
    assert_eq!(s.a.set_line_with_trains(id, &[s.st_a], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", s.a.issues());
    for st in [s.st_b, s.st_c, s.st_d] {
        assert_eq!(s.a.add_stop(id, st), 0, "{}", s.a.issues());
    }
    assert_eq!(s.a.w.net.line_stops(id), &[s.st_a, s.st_b, s.st_c, s.st_d]);
    let tier = |a: &TrackApi, n: u32| a.loop_tiers(id).chunks(3).find(|c| c[0] as u32 == n).map(|c| c[1]);
    assert_eq!(tier(&s.a, s.st_a), Some(5.0), "first stop offers Close loop");
    assert_eq!(tier(&s.a, s.st_d), Some(5.0), "last stop offers Close loop");
    assert_eq!(s.a.set_stops(id, &[s.st_a, s.st_b, s.st_c, s.st_d, s.st_a]), 0, "{}", s.a.issues());
    assert_eq!(s.a.line_loop(id), 1, "closed into a Circle");
    assert!(!s.a.line_broken(id), "running");
    let lap = s.a.w.net.line_path(id);
    assert!(s.a.w.net.path_reversals(lap).is_empty(), "no reversals on closed lap");
    assert_eq!(s.a.w.net.partway(&[lap], 0), 0, "no partway reversals");

    // Negative case: add a double-track spur leaving the east joint north-curving-east to dead-end station E.
    // Open line [A, B, C, E] traverses the spur once (on one track); closing to [A, B, C, E, A] routes cleanly as
    // a Circle that retraces the spur on the other track, so only track-blind `back_over` refuses the offer.
    let mut r = scenes::double_ring();
    let east = node_near(&r.a, 2000.0, 0.0);
    assert_eq!(r.a.add_route(&ends(at_node(&r.a, east), free(3000.0, 2000.0)), &[], 2, false), 0, "{}", r.a.issues());
    let spur = scenes::piece_near(&r.a, 2800.0, 1600.0);
    assert_eq!(r.a.add_station_as(3, spur, 2800.0, 1600.0, 120, "E".into(), scenes::TEMPLATE_SIDE, 2, 2800.0, 1600.0), 0, "{}", r.a.issues());
    let st_e = scenes::station_named(&r.a, "E");
    assert_eq!(r.a.construct_all(), 0, "{}", r.a.issues());
    let lid = r.a.new_line_id();
    assert_eq!(r.a.set_line_with_trains(lid, &[r.st_a, r.st_b, r.st_c, st_e], 6, 4, 2, 30.0, 180.0, 0, 0, "S".into()), 0, "{}", r.a.issues());
    assert_eq!(r.a.set_stops(lid, &[r.st_a, r.st_b, r.st_c, st_e]), 0, "{}", r.a.issues());
    let spur_now = scenes::piece_near(&r.a, 2400.0, 800.0);
    let open_spur: Vec<_> = r.a.w.net.line_path(lid).iter().copied().filter(|&p| path_edge(p) == spur_now).collect();
    assert_eq!(open_spur.len(), 1, "premise: open run traverses spur stretch once");
    let spur_part = path_part(open_spur[0]);
    let spur_tiers = r.a.loop_tiers(lid);
    assert!(!spur_tiers.chunks(3).any(|c| c[1] == 5.0), "spur-retracing line must not offer Close loop: {spur_tiers:?}");
    assert_eq!(r.a.set_stops(lid, &[r.st_a, r.st_b, r.st_c, st_e, r.st_a]), 0, "{}", r.a.issues());
    assert_eq!(r.a.line_loop(lid), 1, "premise: closed edit commits as a Circle");
    let closed_lap = r.a.w.net.line_path(lid);
    assert!(!closed_lap.is_empty() && r.a.w.net.cycle_gap(&[closed_lap]).is_none(), "premise: closed lap has no cycle gap");
    let spur_keys: std::collections::HashSet<u8> = closed_lap
        .iter()
        .filter(|&&p| path_edge(p) == spur_now && path_part(p) == spur_part)
        .map(|&p| path_key(p))
        .collect();
    assert_eq!(spur_keys.len(), 2, "premise: closed lap retraces (spur, part) on both track keys");
}
