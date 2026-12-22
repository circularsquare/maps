use super::*;
use crate::track::wasm::test_util::{api_bare as api, ends, free, live, node_near};

fn edge_at(a: &TrackApi, x: f64, y: f64) -> u32 {
    (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && a.w.net.project(e, x, y).1 < 1.0).unwrap()
}

fn tracks_of(a: &TrackApi, edges: &[u32]) -> Vec<u8> {
    edges.iter().map(|&e| a.w.net.edge_tracks[e as usize]).collect()
}

/// The y of edge `e`'s middle.
fn mid_y(a: &TrackApi, e: u32) -> f64 {
    crate::track::geom::pos_at(a.w.net.edge_pieces(e), a.w.net.edge_len[e as usize] / 2.0).1
}

/// A built quad run, double track from (0, 0) to (6000, 0) with a second double drawn beside it, a station 1 km from
/// each end on the first pair and a line between them.
fn quad_run() -> (TrackApi, [u32; 2], u32) {
    let mut a = api();
    a.set_cash(1e6);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(6000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let first = live(&a)[0];
    a.set_route_tangent(true);
    a.set_route_beside(first, first);
    assert_eq!(a.add_route(&ends(free(0.0, 14.0), free(6000.0, 14.0)), &[], 2, false), 0, "{}", a.issues());
    a.set_route_beside(u32::MAX, u32::MAX);
    let mut st = [0; 2];
    for (i, x) in [1000.0, 5000.0].into_iter().enumerate() {
        a.set_station_one(&[x, if i == 0 { 10.0 } else { -10.0 }]);
        assert_eq!(a.add_station(3, edge_at(&a, x, 0.0), x, 0.0, 200, format!("Q{i}")), 0, "{}", a.issues());
        a.set_station_one(&[]);
        st[i] = node_near(&a, x, 0.0);
    }
    let line = a.new_line_id();
    assert_eq!(a.set_line_with_trains(line, &st, 2, 1, 0, 30.0, 180.0, 0, 0, "Quad".into()), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    (a, st, line)
}

/// T-3339: quad track is two doubles. Picked whole it becomes two singles side by side, free, its stations
/// single-track stations and its line still running; one pair picked leaves single beside double.
#[test]
fn quad_track_goes_single_pair_by_pair() {
    let (mut a, st, line) = quad_run();
    let edges: Vec<u32> = live(&a).into_iter().filter(|&e| a.w.net.edge_tracks[e as usize] == 2).collect();
    let (express, drawn): (Vec<u32>, Vec<u32>) = edges.iter().partition(|&&e| mid_y(&a, e) > 4.0);
    assert!(!express.is_empty() && !drawn.is_empty());
    let q = a.rebuild_quote(&edges, &[], 99.0, 0, 1);
    assert_eq!((q[0], q[1] as usize, q[3]), (0.0, edges.len(), 0.0), "{q:?} {}", a.issue_kinds());
    let cash = a.cash();
    assert_eq!(a.rebuild_pieces(&edges, &[], 99.0, 0, 1), 0, "{}", a.issue_kinds());
    assert_eq!(a.cash(), cash);
    assert!(tracks_of(&a, &edges).iter().all(|&t| t == 1));
    assert!(st.iter().all(|&n| a.w.net.node_tracks(n) == 1));
    assert!(a.w.svc.lines[line as usize].running && !a.w.net.line_broken[line as usize]);

    let (mut a, _, line) = quad_run();
    let express: Vec<u32> = live(&a).into_iter().filter(|&e| mid_y(&a, e) > 4.0 && a.w.net.edge_tracks[e as usize] == 2).collect();
    let drawn: Vec<u32> = live(&a).into_iter().filter(|&e| mid_y(&a, e) < 4.0 && a.w.net.edge_tracks[e as usize] == 2).collect();
    assert_eq!(a.rebuild_pieces(&express, &[], 99.0, 0, 1), 0, "{}", a.issue_kinds());
    assert!(tracks_of(&a, &express).iter().all(|&t| t == 1));
    assert!(drawn.iter().all(|&e| a.w.net.edge_tracks[e as usize] == 2), "the drawn pair stays double");
    assert!(a.w.svc.lines[line as usize].running && !a.w.net.line_broken[line as usize]);
}
