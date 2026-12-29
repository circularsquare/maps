use super::*;
use crate::track::wasm::test_util::live;
fn route(a: &mut TrackApi, from: [f64; 5], x: f64, y: f64, tracks: u8) -> u32 {
    let ends: Vec<f64> = from.iter().copied().chain([0.0, 0.0, x, y, 0.0]).collect();
    assert_eq!(a.add_route(&ends, &[], tracks, false), 0, "{}", a.issues());
    a.route_end()
}
/// The plain track nearest (x, y): a station's spot.
fn track_at(a: &TrackApi, x: f64, y: f64) -> u32 {
    live(a).into_iter().min_by(|&p, &q| a.w.net.project(p, x, y).1.total_cmp(&a.w.net.project(q, x, y).1)).unwrap()
}
fn stations(a: &TrackApi, name: &str) -> Vec<u32> {
    (0..a.w.net.node_count() as u32).filter(|&k| a.w.net.node_ok(k) && a.w.net.platform_len(k) > 0 && a.w.net.station_name(k) == name).collect()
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
    assert_eq!(a.take_stop(id, a.w.net.line_stops(id)[2]), 0, "{}", a.issues());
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
    assert_eq!(a.take_stop(id, a.w.net.line_stops(id)[0]), 0, "{}", a.issues());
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
    assert_eq!(a.take_stop(id, a.w.net.line_stops(id)[0]), 0);
    assert!(a.w.net.line_path(id).is_empty());
    assert_eq!(a.undo(), 0);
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
