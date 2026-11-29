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

/// An edit tried and rolled back with no services worked out between (a preview, a refused edit) leaves every track and
/// part id meaning what it did, so the running lines' runs name the same track: Add a track's preview on a double cut
/// by a station inside it moved the piece to a bigger block of track ids and left it there, the runs naming the old
/// ids (dead), and the cut parts' ids came back swapped between the tracks.
#[test]
fn a_previewed_add_track_leaves_the_runs_track_ids_alone() {
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_cash(1e9);
    let ends = |p: f64, q: f64| vec![0.0, 0.0, p, 0.0, 0.0, 0.0, 0.0, q, 0.0, 0.0];
    assert_eq!(a.add_route(&ends(0.0, 4000.0), &[], 2, false), 0, "{}", a.issues());
    let net = &a.w.net;
    let piece = (0..net.edge_count() as u32).find(|&e| net.edge_ok(e)).unwrap();
    let st = [net.edge_a[piece as usize], net.edge_b[piece as usize]];
    for &n in &st {
        let (x, y) = (a.w.net.node_x[n as usize], a.w.net.node_y[n as usize]);
        assert_eq!(a.add_station(1, n, x, y, 200, "S".into()), 0, "{}", a.issues());
    }
    assert_eq!(a.add_station(3, piece, 2000.0, 30.0, 200, "M".into()), 0, "{}", a.issues());
    let m = (0..a.w.net.node_count() as u32).find(|&k| a.w.net.node_ok(k) && a.w.net.anchor_of(k).is_some()).unwrap();
    let l = a.w.net.alloc_line();
    assert_eq!(a.set_line_with_trains(l, &[st[0], m, st[1]], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    let runs = |a: &TrackApi| {
        let ls = &a.w.svc.lines[l as usize];
        ls.runs.iter().take(ls.live_runs()).map(|r| (r.segs.clone(), r.piece_path(&a.w.net))).collect::<Vec<_>>()
    };
    let before = runs(&a);
    assert!(a.w.svc.lines[l as usize].ok && before[0].0.len() >= 2, "the line runs over the piece in parts");
    let price = a.preview_add_track(&[piece], 0);
    assert!(price[0] > 0.0, "{price:?} {}", a.issues());
    assert_eq!(a.stale_runs(), vec![], "the preview took away track the line's runs name");
    assert_eq!(runs(&a), before, "the line's runs name other track after the preview");
}


/// An edit answered from what it touches (a station removed, a delete) owes its services until the follow-up works them
/// out (`settle_owed`): the running lines' runs still name the track it took away. Until then every reader answers such
/// a line as one not running, as the readers that looked up pieces already did, never indexing a dead entry (her
/// panic's shape: `line_stop_ways` and the platform picture reached `end_node` with piece u32::MAX in the crash round,
/// the Amsterdam test save, a station removed).
#[test]
fn an_answered_removal_reads_its_lines_as_not_running_until_settled() {
    let mut w = world();
    let n = [node(&mut w, 0.0, 0.0, 0), node(&mut w, 3000.0, 0.0, 0), node(&mut w, 6000.0, 0.0, 0), node(&mut w, 9000.0, 0.0, 0)];
    let e = [edge(&mut w, n[0], n[1], &[], 0).unwrap(), edge(&mut w, n[1], n[2], &[], 0).unwrap(), edge(&mut w, n[2], n[3], &[], 0).unwrap()];
    station(&mut w, n[0], 200);
    station(&mut w, n[3], 200);
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_cash(1e9);
    a.w = w;
    let l = line(&mut a.w, &[n[0], n[3]], [8.0, 4.0, 2.0]);
    let _ = a.take_changed_lines();
    assert!(!a.line_summary(l).is_empty(), "the line runs");
    assert_eq!(a.delete_edge(e[1]), 0, "{}", a.issues());
    assert!(a.owes() && !a.stale_runs().is_empty(), "the delete answered, its services owed, the runs naming the removed track");
    assert!(a.line_summary(l).is_empty() && a.line_stop_s(l, 0).is_empty(), "a line whose runs name gone track reads as not running");
    let _ = (a.take_changed_lines(), a.line_stop_ways(l), a.line_marks(l), a.line_run_path(l), a.station_picture(n[0]), a.nodes_info());
    let _ = (a.run_polyline(l, 0, 50.0), a.run_bends(l, 0, 50.0, 5.0));
    a.settle_owed();
    assert_eq!(a.stale_runs(), vec![]);
    assert!(a.line_summary(l).is_empty(), "broken once settled: no service");
}
