use super::*;
use crate::track::wasm::test_util::live;
fn named(a: &TrackApi, name: &str) -> usize {
    (0..a.w.net.node_count() as u32).filter(|&k| a.w.net.node_ok(k) && a.w.net.platform_len(k) > 0 && a.w.net.station_name(k) == name).count()
}
fn station_count(a: &TrackApi) -> usize {
    (0..a.w.net.node_count() as u32).filter(|&k| a.w.net.node_ok(k) && a.w.net.platform_len(k) > 0).count()
}
fn route(a: &mut TrackApi, from: [f64; 5], x: f64, y: f64, tracks: u8) -> u32 {
    let ends: Vec<f64> = from.iter().copied().chain([0.0, 0.0, x, y, 0.0]).collect();
    assert_eq!(a.add_route(&ends, &[], tracks, false), 0, "{}", a.issues());
    a.route_end()
}
/// Every drawn point of `ex` lies `QUAD_SPACING` from the nearest of `local`, away from `taper`
/// metres of each end.
fn beside(a: &TrackApi, ex: &[u32], local: &[u32], taper: f64) {
    for &p in ex {
        let len = a.w.net.edge_len[p as usize];
        for q in a.edge_render(p).chunks(3) {
            let s = a.w.net.project(p, q[0], q[1]).0;
            if s < taper || s > len - taper {
                continue;
            }
            let off = local.iter().map(|&l| a.w.net.project(l, q[0], q[1]).1).fold(f64::INFINITY, f64::min);
            assert!((off - QUAD_SPACING).abs() < 0.05, "express {p} {off} m off at {s}");
        }
    }
}

/// T-708: doubling up. A double-track run of two pieces (a joint, then a station on the second, T-4518) gets an
/// express pair beside it, one piece each, a plain joint beside each, no station, loose ends at
/// both ends; one undo takes it all back. Track with a pair beside already and single track
/// are refused. A branch from a junction swings in to meet at it. Constructed
/// track gets a blueprint pair, priced as the preview said.
#[test]
fn double_up_makes_quad() {
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_route_tangent(true);
    let j = route(&mut a, [0.0, 0.0, 0.0, 0.0, 0.0], 1000.0, 0.0, 2);
    let end = route(&mut a, [1.0, j as f64, 0.0, 0.0, 0.0], 1800.0, 300.0, 2);
    let second = *live(&a).last().unwrap();
    let (sx, sy, _) = geom::pos_at(a.w.net.edge_pieces(second), 450.0);
    assert_eq!(a.add_station(3, second, sx, sy, 160, "Mid".into()), 0, "{}", a.issues());
    let local = live(&a);
    assert_eq!(local.len(), 2);
    let price = a.preview_double_up(local[0]);
    assert!(price > 0.0, "{}", a.issues());
    let before = a.total_cost();
    let mut old = TrackApi::new(-73.985, 40.758, true);
    assert!(old.load(&a.save()));
    assert_eq!(a.double_up(local[1]), 0, "{}", a.issues());
    assert!((a.total_cost() - before - price).abs() < 1e-6, "priced {price}, the edit added {}", a.total_cost() - before);
    let on_old = |e: u32| {
        let r = a.edge_render(e);
        let k = r.len() / 6 * 3;
        local.iter().any(|&l| old.w.net.project(l, r[k], r[k + 1]).1 < 1.0)
    };
    let plain: Vec<u32> = live(&a).into_iter().collect();
    let ex: Vec<u32> = plain.iter().copied().filter(|&e| !on_old(e)).collect();
    let now_local: Vec<u32> = plain.iter().copied().filter(|&e| on_old(e)).collect();
    assert_eq!((ex.len(), now_local.len()), (2, 2), "one express piece per piece");
    beside(&a, &ex, &now_local, 0.0);
    assert_eq!(named(&a, "Mid"), 1, "no station on the express pair (T-1689)");
    assert_eq!(station_count(&a), 1);
    let ends = (0..a.w.net.node_count() as u32).filter(|&k| a.w.net.node_ok(k) && a.w.net.node_ports[k as usize].n == 1).count();
    assert_eq!(ends, 4, "loose ends beside both ends");
    assert!(ex.iter().all(|&e| !a.w.net.edge_built[e as usize] && a.w.net.edge_tracks[e as usize] == 2));
    // quad now: no second time, from any piece of either pair
    for &e in local.iter().chain(&ex) {
        assert_ne!(a.double_up(e), 0);
        assert!(a.issue_kinds().contains("Alongside"), "{e}: {}", a.issue_kinds());
    }
    assert_eq!(a.undo(), 0);
    assert_eq!(live(&a), local);
    assert_eq!(named(&a, "Mid"), 1);
    // a branch off the middle of the first piece meets it at a junction: the pair swings in
    let (bx, by, _) = geom::pos_at(a.w.net.edge_pieces(local[0]), 500.0);
    let ends: Vec<f64> = [2.0, local[0] as f64, bx, by, 0.0, 0.0, 0.0, 900.0, -900.0, 0.0].to_vec();
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    let junction = (0..a.w.net.node_count() as u32).find(|&k| a.w.net.node_ok(k) && a.w.net.node_ports[k as usize].n == 3).unwrap();
    let tip = a.route_end();
    let branch = live(&a).into_iter().find(|&e| a.w.net.edge_a[e as usize] == tip || a.w.net.edge_b[e as usize] == tip).unwrap();
    assert_eq!(a.double_up(branch), 0, "{}", a.issues());
    assert_eq!(a.w.net.node_ports[junction as usize].n, 4, "the express pair meets the junction");
    assert_eq!(a.undo(), 0);
    // single track is refused
    route(&mut a, [1.0, end as f64, 0.0, 0.0, 0.0], 2600.0, 900.0, 1);
    let single = live(&a).into_iter().find(|&e| a.w.net.edge_tracks[e as usize] == 1).unwrap();
    assert_ne!(a.double_up(single), 0);
    assert!(a.issue_kinds().contains("Tracks"));
    assert_eq!(a.undo(), 0);
    // constructed track: the pair is blueprint, what the preview priced
    a.cash = 1e6;
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let built = live(&a);
    let price = a.preview_double_up(local[1]);
    let cash = a.cash;
    assert_eq!(a.double_up(local[1]), 0, "{}", a.issues());
    assert!((a.cash - cash).abs() < 1e-5, "blueprint costs nothing until constructed: {}", a.cash - cash);
    let ex: Vec<u32> = live(&a).into_iter().filter(|e| !built.contains(e)).collect();
    assert_eq!(ex.len(), 2, "two express pieces");
    assert!(ex.iter().all(|&e| !a.w.net.edge_built[e as usize]), "blueprint");
    assert!(price > 0.0);
}

/// The plain track nearest (x, y): a station's spot.
fn track_at(a: &TrackApi, x: f64, y: f64) -> u32 {
    live(a).into_iter().min_by(|&p, &q| a.w.net.project(p, x, y).1.total_cmp(&a.w.net.project(q, x, y).1)).unwrap()
}
fn stations(a: &TrackApi, name: &str) -> Vec<u32> {
    (0..a.w.net.node_count() as u32).filter(|&k| a.w.net.node_ok(k) && a.w.net.platform_len(k) > 0 && a.w.net.station_name(k) == name).collect()
}

/// T-1687, T-1688: a station clicked on quad track goes on the pair clicked only; a click on the
/// other pair level with it adds its own, taking its name. No crossover goes in, so a line from
/// one pair to the other is refused until the player draws track between them, and then runs.
#[test]
fn quad_station_one_pair_per_click_and_no_crossovers() {
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.old_quads = true;
    a.set_route_tangent(true);
    route(&mut a, [0.0, 0.0, 0.0, 0.0, 0.0], 3000.0, 0.0, 4);
    assert_eq!(a.add_station(3, track_at(&a, 800.0, 0.0), 800.0, 0.0, 200, "West".into()), 0, "{}", a.issues());
    let west = stations(&a, "West");
    assert_eq!(west.len(), 1, "the pair clicked only");
    assert!(a.w.net.node_y[west[0] as usize].abs() < 1.0);
    assert_eq!(a.add_station(3, track_at(&a, 790.0, QUAD_SPACING), 790.0, QUAD_SPACING, 200, "Other".into()), 0, "{}", a.issues());
    assert_eq!(stations(&a, "West").len(), 2, "the second click's station takes the name level with it");
    assert!(stations(&a, "Other").is_empty());
    assert_eq!(a.undo(), 0);
    assert_eq!(stations(&a, "West").len(), 1);
    assert_eq!(a.add_station(3, track_at(&a, 2200.0, QUAD_SPACING), 2200.0, QUAD_SPACING, 200, "East".into()), 0, "{}", a.issues());
    let east = stations(&a, "East");
    assert!(east.len() == 1 && a.w.net.node_y[east[0] as usize] > 1.0, "the express pair's");
    let id = a.new_line_id();
    assert_ne!(a.set_line_with_trains(id, &[west[0], east[0]], 6, 4, 2, 30.0, 180.0, 0, 0, "X".into()), 0);
    assert!(a.issue_kinds().contains("LinePath"), "{}", a.issue_kinds());
    // track the player draws from one pair to the other
    let (from, to) = (track_at(&a, 1300.0, 0.0), track_at(&a, 1700.0, QUAD_SPACING));
    let ends = [2.0, from as f64, 1300.0, 0.0, 0.0, 2.0, to as f64, 1700.0, QUAD_SPACING, 0.0];
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
    assert_eq!(a.set_line_with_trains(id, &[west[0], east[0]], 6, 4, 2, 30.0, 180.0, 0, 0, "X".into()), 0, "{}", a.issues());
    // a free station on quad: the drawn pair's only
    let mut b = TrackApi::new(-73.985, 40.758, true);
    let ends = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 220.0, 0.0, 0.0];
    assert_eq!(b.add_free_station(&ends, 4, 200, "Free".into()), 0, "{}", b.issues());
    assert_eq!(stations(&b, "Free").len(), 1);
}

/// T-646: the stations a line passes, by gap and in path order; on quad track only those on
/// the line's own pair; adding them is one set_stops edit.
#[test]
fn passed_stations_in_path_order() {
    for tracks in [2u8, 4] {
        let mut a = TrackApi::new(-73.985, 40.758, true);
        a.old_quads = true;
        a.set_route_tangent(true);
        route(&mut a, [0.0, 0.0, 0.0, 0.0, 0.0], 6000.0, 0.0, tracks);
        let xs = [500.0, 1700.0, 2900.0, 4100.0, 5500.0];
        for (k, &x) in xs.iter().enumerate() {
            assert_eq!(a.add_station(3, track_at(&a, x, 0.0), x, 0.0, 120, format!("S{k}")), 0, "{}", a.issues());
        }
        let on_drawn = |a: &TrackApi, k: usize| *stations(a, &format!("S{k}")).iter().min_by(|&&p, &&q| a.w.net.node_y[p as usize].abs().total_cmp(&a.w.net.node_y[q as usize].abs())).unwrap();
        let s: Vec<u32> = (0..xs.len()).map(|k| on_drawn(&a, k)).collect();
        let id = a.new_line_id();
        assert_eq!(a.set_line_with_trains(id, &[s[0], s[2], s[4]], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
        let passed: Vec<(u32, u32)> = a.passed_stations(id).chunks(2).map(|c| (c[0] as u32, c[1] as u32)).collect();
        assert_eq!(passed, vec![(0, s[1]), (1, s[3])], "{tracks} tracks");
        // and the other way round
        let back = a.new_line_id();
        assert_eq!(a.set_line_with_trains(back, &[s[4], s[0]], 6, 4, 2, 30.0, 180.0, 0, 0, "B".into()), 0, "{}", a.issues());
        let passed: Vec<u32> = a.passed_stations(back).chunks(2).map(|c| c[1] as u32).collect();
        assert_eq!(passed, vec![s[3], s[2], s[1]]);
        // adding them all: one edit, one undo
        let all: Vec<u32> = s.iter().rev().copied().collect();
        assert_eq!(a.set_stops(back, &all), 0, "{}", a.issues());
        assert!(a.passed_stations(back).is_empty());
        assert_eq!(a.undo(), 0);
        assert_eq!(a.w.net.line_stops(back), &[s[4], s[0]]);
    }
}

/// T-1791: the group view's stop edits keep the line's track. A stop between the ends goes with
/// the path untouched, a passed station becomes a stop with the path untouched, an end's removal
/// cuts the path back, and ending a line at a stop takes the stops past it toward the nearer end.
/// Each is one undo.
#[test]
fn drop_stop_end_line_and_stop_passed_keep_the_path() {
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_auto_crossovers(false);
    a.old_quads = true;
    a.set_route_tangent(true);
    route(&mut a, [0.0, 0.0, 0.0, 0.0, 0.0], 6000.0, 0.0, 4);
    let xs = [500.0, 1700.0, 2900.0, 4100.0, 5500.0];
    for (k, &x) in xs.iter().enumerate() {
        assert_eq!(a.add_station(3, track_at(&a, x, 0.0), x, 0.0, 120, format!("S{k}")), 0, "{}", a.issues());
    }
    let on_drawn = |a: &TrackApi, k: usize| *stations(a, &format!("S{k}")).iter().min_by(|&&p, &&q| a.w.net.node_y[p as usize].abs().total_cmp(&a.w.net.node_y[q as usize].abs())).unwrap();
    let s: Vec<u32> = (0..xs.len()).map(|k| on_drawn(&a, k)).collect();
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &s, 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    let (stops0, path0) = (a.w.net.line_stops(id).to_vec(), a.w.net.line_path(id).to_vec());
    let len = |a: &TrackApi, p: &[PathEntry]| p.iter().map(|&x| a.w.net.edge_len[path_edge(x) as usize]).sum::<f64>();
    let len0 = len(&a, &path0);
    let now = |a: &TrackApi| (a.w.net.line_stops(id).to_vec(), a.w.net.line_path(id).to_vec());
    // a middle stop out: the path is the same, the station is passed
    assert_eq!(a.drop_stop(id, 2), 0, "{}", a.issues());
    assert_eq!(now(&a), (vec![s[0], s[1], s[3], s[4]], path0.clone()));
    assert_eq!(a.passed_stations(id), vec![1.0, s[2] as f64]);
    // and back by the passed station
    assert_eq!(a.stop_passed(id, s[2]), 0, "{}", a.issues());
    assert_eq!(now(&a), (stops0.clone(), path0.clone()));
    assert_ne!(a.stop_passed(id, s[2]), 0, "already a stop");
    assert_eq!(a.undo(), 0);
    assert_eq!(a.w.net.line_stops(id), &[s[0], s[1], s[3], s[4]]);
    assert_eq!(a.undo(), 0);
    assert_eq!(now(&a), (stops0.clone(), path0.clone()));
    // the first stop out cuts the path to start at the new first
    assert_eq!(a.drop_stop(id, 0), 0, "{}", a.issues());
    let (stops, path) = now(&a);
    assert_eq!(stops, s[1..]);
    // ids before s[1] change because the edit re-splits the track for the new end's turnaround, so this compares metres
    let (x1, y1) = (a.w.net.node_x[s[1] as usize], a.w.net.node_y[s[1] as usize]);
    assert!(!a.w.net.line_broken[id as usize] && len(&a, &path) < len0 && path0.ends_with(&path[path.len() - 2..]), "{len0} -> {}: {path0:?} -> {path:?}", len(&a, &path));
    assert!(a.w.net.project(path_edge(path[0]), x1, y1).1 < 1.0, "the path starts at the new first stop");
    assert_eq!(a.undo(), 0);
    // ending at a stop: the nearer end goes
    assert_eq!(a.end_line_at(id, 1), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_stops(id), &s[1..]);
    assert_eq!(a.undo(), 0);
    assert_eq!(a.end_line_at(id, 3), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_stops(id), &s[..4]);
    assert_eq!(a.undo(), 0);
    assert_eq!(a.end_line_at(id, 2), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_stops(id), &s[..3], "level: the later end goes");
    assert_eq!(a.undo(), 0);
    assert_eq!(now(&a), (stops0, path0));
    // an end has nothing past it, and a line keeps two stops
    assert_ne!(a.end_line_at(id, 0), 0);
    assert_ne!(a.end_line_at(id, 4), 0);
    assert_eq!(a.set_stops(id, &[s[0], s[4]]), 0);
    // T-5416 §2.3: removals always succeed; dropping below 2 stops leaves the line not running.
    assert_eq!(a.drop_stop(id, 0), 0);
    assert!(a.w.net.line_path(id).is_empty());
    assert_eq!(a.undo(), 0);
    assert_ne!(a.drop_stop(id, 9), 0);
}

/// T-733: a line's train length. 0 runs the most the shortest platform fits; a set length runs
/// as set, never past that cap; a platform shortened below it caps the trains while the
/// setting stays, so lengthening the platform again brings it back. Fleet cost follows.
#[test]
fn line_train_length_capped_by_platforms() {
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_route_tangent(true);
    route(&mut a, [0.0, 0.0, 0.0, 0.0, 0.0], 4000.0, 0.0, 2);
    for (x, name) in [(500.0, "A"), (3500.0, "B")] {
        assert_eq!(a.add_station(3, track_at(&a, x, 0.0), x, 0.0, 200, name.into()), 0, "{}", a.issues());
    }
    let (sa, sb) = (stations(&a, "A")[0], stations(&a, "B")[0]);
    let id = a.new_line_id();
    assert_eq!(a.set_line_with_trains(id, &[sa, sb], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    let cars = |a: &TrackApi| a.w.svc.lines[id as usize].cars;
    assert_eq!(cars(&a), 10);
    assert_eq!(a.line_cars_cap(id), vec![10, sa]);
    let cost10 = a.line_train_cost(id);
    assert_eq!(a.set_line_cars(id, 4), 0, "{}", a.issues());
    assert_eq!(cars(&a), 4);
    let cost4 = a.line_train_cost(id);
    assert!(cost4 < cost10 * 0.5, "fleet cost {cost4} against {cost10}");
    assert_eq!(a.undo(), 0);
    assert_eq!(cars(&a), 10, "one undo step");
    assert_eq!(a.redo(), 0);
    // more than the platforms fit runs at the cap
    assert_eq!(a.set_line_cars(id, 30), 0);
    assert_eq!(cars(&a), 10);
    assert_eq!(a.set_line_cars(id, 6), 0);
    // a platform shortened below the setting caps it; the setting stays
    assert_eq!(a.set_station_props(sb, 80, "B".into()), 0, "{}", a.issues());
    assert_eq!(cars(&a), 4);
    assert_eq!(a.line_cars_cap(id), vec![4, sb]);
    assert_eq!(a.set_station_props(sb, 200, "B".into()), 0, "{}", a.issues());
    assert_eq!(cars(&a), 6);
    // saved with the line
    let mut b = TrackApi::new(-73.985, 40.758, true);
    assert!(b.load(&a.save()));
    assert_eq!(b.w.svc.lines[id as usize].cars, 6);
}

/// T-733: single track is gone from the game's Build tab, but saves holding it still load and run: a line over
/// it keeps its route and timetable (an old crossover: `old_crossover_keeps_its_figures`).
#[test]
fn old_saves_with_single_track_still_run() {
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.old_quads = true;
    a.set_route_tangent(true);
    // single track with two stations
    route(&mut a, [0.0, 0.0, 0.0, 0.0, 0.0], 0.0, 3000.0, 1);
    for (y, name) in [(500.0, "S1"), (2500.0, "S2")] {
        assert_eq!(a.add_station(3, track_at(&a, 0.0, y), 0.0, y, 160, name.into()), 0, "{}", a.issues());
    }
    let single = a.new_line_id();
    let ss = [stations(&a, "S1")[0], stations(&a, "S2")[0]];
    assert_eq!(a.set_line_with_trains(single, &ss, 4, 2, 1, 30.0, 180.0, 0, 0, "Single".into()), 0, "{}", a.issues());
    let bytes = a.save();
    let mut b = TrackApi::new(-73.985, 40.758, true);
    assert!(b.load(&bytes));
    assert!(live(&b).iter().any(|&e| b.w.net.edge_tracks[e as usize] == 1), "single track kept");
    assert!((b.total_cost() - a.total_cost()).abs() < 1e-6);
    for id in [single] {
        assert!(!b.w.net.line_broken[id as usize]);
        let s = b.line_summary(id);
        assert!(s[0] > 0.0 && s[1] > 0.0, "line {id} runs: {s:?}");
        assert_eq!(b.stop_departures(id, 0, 0).len(), 2);
    }
}

/// T-1699: removing all the track under a station keeps a straight piece under it along its old
/// heading, so it never sits off track or turns to 0°: by one piece, by both pieces at once, and
/// a dead-end station losing its one piece. Undo restores the old track.
#[test]
fn removed_track_keeps_a_piece_under_the_station() {
    let th = 0.6f64;
    let (c, s) = (th.cos(), th.sin());
    let fresh = || {
        let mut a = TrackApi::new(-73.985, 40.758, true);
        let ends = [0.0, 0.0, -140.0 * c, -140.0 * s, 0.0, 0.0, 0.0, 140.0 * c, 140.0 * s, 0.0];
        assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
        // (a station splitting its piece, as placed before T-4037: the rule is a node station's; an anchor keeps its
        // platform's stretch of the piece, `anchor_keep`)
        let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
        assert_eq!(a.add_station(4, e, 0.0, 0.0, 200, "Lone".into()), 0, "{}", a.issues());
        let st = (0..a.w.net.node_count() as u32).find(|&k| a.w.net.node_ok(k) && a.w.net.platform_len(k) > 0).unwrap();
        (a, st)
    };
    let on_track = |a: &TrackApi, st: u32, ports: u8| {
        let i = st as usize;
        assert!(a.w.net.node_ok(st) && a.w.net.platform_len(i as u32) > 0);
        assert_eq!(a.w.net.node_ports[i].n, ports, "{}", a.issues());
        assert!((a.w.net.node_heading[i] - th).sin().abs() < 1e-3, "heading {}", a.w.net.node_heading[i]);
        assert!(a.w.net.node_x[i].hypot(a.w.net.node_y[i]) < 0.01);
        for e in live(a) {
            assert!(a.w.net.edge_len[e as usize] >= a.w.net.platform_reach(st), "the platform on track");
        }
    };
    // one piece, then the other
    let (mut a, st) = fresh();
    let two = live(&a);
    assert_eq!(two.len(), 2);
    assert_eq!(a.delete_edge(two[0]), 0, "{}", a.issues());
    on_track(&a, st, 2);
    let (mut b, st_b) = fresh();
    assert_eq!(b.delete_pieces(&two, &[]), 0, "{}", b.issues());
    on_track(&b, st_b, 2);
    assert_eq!(station_count(&b), 1);
    assert_eq!(b.undo(), 0);
    assert_eq!(live(&b), two);
    // the other piece goes down to what the station keeps too
    let rest = live(&a);
    assert_eq!(a.delete_pieces(&rest, &[]), 0, "{}", a.issues());
    on_track(&a, st, 2);
    // only the kept pieces left: refused, never off track (T-2797)
    let rest = live(&a);
    assert_eq!(a.delete_pieces(&rest, &[]), 1);
    assert_eq!(a.issue_kinds(), "StationTrack");
    on_track(&a, st, 2);
    // removing the station with its track takes all of it
    let rest = live(&a);
    assert_eq!(a.delete_pieces(&rest, &[st]), 0, "{}", a.issues());
    assert!(live(&a).is_empty() && station_count(&a) == 0);
}
