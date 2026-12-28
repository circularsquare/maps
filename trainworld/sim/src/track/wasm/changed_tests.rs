//! T-1382: what the clock worker is told to read again (`take_changed_lines`, `take_name_changes`).

use super::*;

fn route(a: &mut TrackApi, x0: f64, y0: f64, x1: f64, y1: f64) {
    let ends = [0.0, 0.0, x0, y0, 0.0, 0.0, 0.0, x1, y1, 0.0];
    assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issues());
}

fn station_nodes(a: &TrackApi) -> Vec<u32> {
    (0..a.w.net.node_count() as u32).filter(|&k| a.w.net.node_ok(k) && a.w.net.platform_len(k) > 0).collect()
}

pub(in crate::track::wasm) fn two_lines() -> (TrackApi, u32, u32) {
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
    (a, big, small)
}

#[test]
fn load_hands_over_each_train_line_once() {
    use crate::track::scans;
    let (mut a, big, small) = two_lines();
    let bus = a.new_line_id();
    assert_eq!(a.set_bus_line(bus, &[0.0, 1000.0, 1.0, 3000.0, 1000.0, 1.0], 480, 600, 1200, 30.0, 120.0, 0, "B".into()), 0, "{}", a.issues());
    let mut loaded = TrackApi::new(-73.985, 40.758, true);
    assert!(loaded.load(&a.save()));
    assert!(loaded.is_bus(bus));
    scans::take_steps();
    assert_eq!(loaded.take_changed_lines(), vec![u32::MAX]);
    let packed = loaded.take_stamped_rows();
    assert!(loaded.take_stamped_rows().is_empty());
    assert_eq!(scans::take_steps().iter().find(|s| s.name == "line_polylines").unwrap().count, 2);

    let mut rest = packed.as_slice();
    for id in [big, small] {
        let rows = loaded.line_polylines_of(&[id]);
        assert!(rows[0] > 0.0);
        assert_eq!(&rest[..2], &[id as f64, rows.len() as f64]);
        assert_eq!(&rest[2..2 + rows.len()], rows.as_slice());
        rest = &rest[2 + rows.len()..];
        let run_rows = loaded.line_run_rows(id);
        assert_eq!(rest[0], run_rows.len() as f64);
        assert_eq!(&rest[1..1 + run_rows.len()], run_rows.as_slice());
        rest = &rest[1 + run_rows.len()..];
    }
    assert!(rest.is_empty());
}

/// T-4231: a weekend edit lists every line whose weekend setting changed, even where its weekend
/// counts round up to the same numbers as weekdays (so its weekend rates and phases do not move).
#[test]
fn weekend_edits_list_lines_whose_rates_do_not_move() {
    let (mut a, big, small) = two_lines();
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
