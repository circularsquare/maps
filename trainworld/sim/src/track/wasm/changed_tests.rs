//! T-1382: what the clock worker is told to read again (`take_changed_lines`, `take_name_changes`).

use super::*;

fn route(a: &mut TrackApi, x0: f64, y0: f64, x1: f64, y1: f64) {
    let ends = [0.0, 0.0, x0, y0, 0.0, 0.0, 0.0, x1, y1, 0.0];
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
}

fn station_nodes(a: &TrackApi) -> Vec<u32> {
    (0..a.w.net.node_count() as u32).filter(|&k| a.w.net.node_ok(k) && a.w.net.platform_len(k) > 0).collect()
}

/// T-4231: a weekend edit lists every line whose weekend setting changed, even where its weekend
/// counts round up to the same numbers as weekdays (so its weekend rates and phases do not move).
#[test]
fn weekend_edits_list_lines_whose_rates_do_not_move() {
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.take_changed_lines();
    a.set_route_tangent(true);
    for (k, y) in [0.0, 5000.0].into_iter().enumerate() {
        route(&mut a, 0.0, y, 6000.0, y);
        for (j, x) in [500.0, 3000.0, 5500.0].into_iter().enumerate() {
            let e = (0..a.w.net.edge_count() as u32)
                .filter(|&e| a.w.net.edge_ok(e))
                .min_by(|&p, &q| a.w.net.project(p, x, y).1.total_cmp(&a.w.net.project(q, x, y).1))
                .unwrap();
            assert_eq!(a.add_station(2, e, x, y, 120, format!("S{k}{j}")), 0, "{}", a.issues());
        }
    }
    let st = station_nodes(&a);
    let by_name = |a: &TrackApi, n: &str| *st.iter().find(|&&k| a.w.net.station_name(k) == n).unwrap();
    let first: Vec<u32> = (0..3).map(|j| by_name(&a, &format!("S0{j}"))).collect();
    let second: Vec<u32> = (0..3).map(|j| by_name(&a, &format!("S1{j}"))).collect();
    let (big, small) = (a.new_line_id(), a.new_line_id());
    assert_eq!(a.set_line_with_trains(big, &first, 6, 4, 2, 30.0, 180.0, 0, 0, "Big".into()), 0, "{}", a.issues());
    // 70% of 3/2/1 rounds up to 3/2/1: weekend rates and phases stay as on weekdays
    assert_eq!(a.set_line_with_trains(small, &second, 3, 2, 1, 30.0, 180.0, 0, 0, "Small".into()), 0, "{}", a.issues());
    a.take_changed_lines();

    // Apply to all lines at 70%: both lines must be listed, and again on undo
    assert_eq!(a.set_weekend_share_all(70), 0, "{}", a.issues());
    let lines = a.take_changed_lines();
    assert!(lines.contains(&big) && lines.contains(&small), "apply all missed a line: {lines:?}");
    assert_eq!(a.undo(), 0);
    let lines = a.take_changed_lines();
    assert!(lines.contains(&big) && lines.contains(&small), "undo missed a line: {lines:?}");

    // Single-line share and manual counts matching weekdays still list the line
    assert_eq!(a.set_line_weekend_share(small, 70), 0, "{}", a.issues());
    assert_eq!(a.take_changed_lines(), vec![small]);
    assert_eq!(a.set_line_weekend_counts(small, 3, 2, 1), 0, "{}", a.issues());
    assert_eq!(a.take_changed_lines(), vec![small]);
}

/// T-5853: a line whose drawn rows (`line_polylines_of`) move is in `take_changed_lines()`, and a rename that leaves
/// them equal lists nothing.
#[test]
fn drawn_rows_that_move_list_their_line() {
    let mut s = crate::track::wasm::test_util::scenes::double_line();
    let line = s.line;
    s.a.take_changed_lines();

    // shortening East's platform moves the line's terminal rows (charged/final on a built station)
    let before = s.a.line_polylines_of(&[line]);
    assert_eq!(s.a.set_station_props(s.east, 100, "East".into()), 0, "{}", s.a.issues());
    let after = s.a.line_polylines_of(&[line]);
    assert_ne!(before, after, "shortening East's platform should move drawn rows");
    let changed = s.a.take_changed_lines();
    assert!(changed.contains(&line), "expected {line} in {changed:?}");

    // a blueprint station on the line's track spreads it and is undoable
    let pre_add = after;
    assert_eq!(s.a.add_station(2, s.main, 900.0, 0.0, 120, "Extra".into()), 0, "{}", s.a.issues());
    let after = s.a.line_polylines_of(&[line]);
    assert_ne!(pre_add, after, "adding a station should move drawn rows");
    let changed = s.a.take_changed_lines();
    assert!(changed.contains(&line), "expected {line} in {changed:?}");

    // undo restores them and lists the line again
    assert_eq!(s.a.undo(), 0, "{}", s.a.issues());
    let after = s.a.line_polylines_of(&[line]);
    assert_eq!(after, pre_add, "undo should restore drawn rows");
    let changed = s.a.take_changed_lines();
    assert!(changed.contains(&line), "expected {line} in {changed:?}");

    // renaming Mid without changing its length leaves drawn rows equal and lists nothing
    let mid_len = s.a.w.net.platform_len(s.mid);
    let before = after;
    assert_eq!(s.a.set_station_props(s.mid, mid_len, "Mid Renamed".into()), 0, "{}", s.a.issues());
    let after = s.a.line_polylines_of(&[line]);
    assert_eq!(before, after, "renaming Mid should not move drawn rows");
    let changed = s.a.take_changed_lines();
    assert!(changed.is_empty(), "expected no changed lines on rename, got {changed:?}");
}
