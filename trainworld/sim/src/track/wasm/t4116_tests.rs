//! T-4116: track model panics found by replaying random edits on real saves (bin/edit_fuzz.rs).

use super::*;
use crate::track::tests::{edge, line, node, station, world};

/// A one-way loop's return run is not rebuilt when the track it used changes, so its entries can name track an edit
/// removed (Vienna, a station removed: `run_polyline` on such a loop, index out of bounds in `d_window`). The
/// return-run read gives nothing for a line run one way. The real case: notes/T-4116.md.
#[test]
fn a_one_way_loops_return_run_reads_nothing() {
    let mut w = world();
    let n = [node(&mut w, 0.0, 0.0, 0), node(&mut w, 3000.0, 0.0, 0), node(&mut w, 1500.0, 3000.0, 0)];
    let e = [
        edge(&mut w, n[0], n[1], &[], 0).unwrap(),
        edge(&mut w, n[1], n[2], &[(5000.0, 0.0), (5000.0, 3000.0)], 0).unwrap(),
        edge(&mut w, n[2], n[0], &[(-2000.0, 3000.0), (-2000.0, 0.0)], 0).unwrap(),
    ];
    for &x in &e {
        let mut d = w.net.edge_data(x).unwrap();
        d.tracks = crate::track::tracks::Tracks::new(1);
        w.apply(Op::Edge { id: x, data: Some(d) }).unwrap();
    }
    for &x in &n {
        station(&mut w, x, 200);
    }
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_cash(1e9);
    a.w = w;
    let l = line(&mut a.w, &[n[0], n[1], n[2], n[0]], [8.0, 4.0, 2.0]);
    assert!(!a.run_polyline(l, 1, 50.0).is_empty(), "two ways round: a return run to draw");
    assert_eq!(a.set_edge_oneway(e[0], 1), 0, "{}", a.issues());
    assert!(a.line_one_way(l));
    assert!(!a.run_polyline(l, 0, 50.0).is_empty());
    assert!(a.run_polyline(l, 1, 50.0).is_empty(), "one way: no return run");
}
