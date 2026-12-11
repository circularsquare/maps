//! T-4034 (track rework stage d): the app is told which track each path entry runs on, so it draws trains and line
//! ribbons on their own track of a piece of more than two.

use crate::track::net::PathEntry;
use super::*;
use crate::track::compile::{WAY_AB, WAY_BA};
use crate::track::net::{entry, path_dir, path_key};
use crate::track::tracks::TrackRec;
use crate::track::wasm::test_util::{api_rich as api, at_node, ends, free, node_near};

fn piece(a: &TrackApi, m: u32, n: u32) -> u32 {
    let net = &a.w.net;
    (0..net.edge_count() as u32).find(|&e| net.edge_ok(e) && net.edge_a[e as usize] == m && net.edge_b[e as usize] == n).unwrap()
}

/// Doubles W (0, 0) - X - M - Y - E (8 km), with stations at W and E; X - M and M - Y laid again as four tracks,
/// from the left looking east: two-way, two-way, east, west (the east and west pair keeping left, against the
/// running side). Three lines: L0 W to E on slot 0, L1 E to W on slot 1 (its path runs b to a), L2 W to E east on
/// slot 2 (and back on its partner, slot 3), so every track carries a line. Built and running. Returns the api, the two four-track pieces and the lines.
pub(super) fn four_tracks() -> (TrackApi, [u32; 2], [u32; 3]) {
    let mut a = api();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    for k in 1..4 {
        let from = node_near(&a, 2000.0 * k as f64, 0.0);
        assert_eq!(a.add_route(&ends(at_node(&a, from), free(2000.0 * (k + 1) as f64, 0.0)), &[], 2, false), 0, "{}", a.issues());
    }
    let [w, x, m, y, e] = [0, 1, 2, 3, 4].map(|k| node_near(&a, 2000.0 * k as f64, 0.0));
    for n in [w, e] {
        let (px, py) = (a.w.net.node_x[n as usize], a.w.net.node_y[n as usize]);
        assert_eq!(a.add_station(1, n, px, py, 200, "S".into()), 0, "{}", a.issues());
    }
    let quads = [piece(&a, x, m), piece(&a, m, y)];
    let both = WAY_AB | WAY_BA;
    // T-6150: fan (two-way approaches so all 4 tracks of `quads` reach W/E through Auto's 4x2 fan).
    for p in [piece(&a, w, x), piece(&a, y, e)] {
        assert_eq!(a.set_tracks_way(&[p, p], &[0, 1], &[both, both]), 0, "{}", a.issues());
    }
    for &p in &quads {
        let mut d = a.w.net.edge_data(p).unwrap();
        d.tracks = Tracks::from_recs([both, both, WAY_AB, WAY_BA].iter().enumerate().map(|(s, &way)| TrackRec { key: s as u8, way, partner: None, join: [Join::Auto; 2], end: [0; 2], planned: false, held: false, set: true, opened: 0, off: None }).collect());
        assert_eq!(a.run(Op::Edge { id: p, data: Some(d) }), 0, "{}", a.issues());
    }
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let colours = [0xe6b800, 0x3a7bd5, 0xc2185b];
    let lines = [0, 1, 2].map(|k| {
        let l = a.new_line_id();
        let stops = if k == 1 { [e, w] } else { [w, e] };
        assert_eq!(a.set_line_with_trains(l, &stops, 6, 4, 2, 30.0, 180.0, 0, colours[k], format!("L{k}")), 0, "{}", a.issues());
        // the router takes the first track each time: each line is put on its own (and its return on the partner track)
        let mut d = a.w.net.line_data(l).unwrap();
        let ret_k = if k == 2 { 3u8 } else { k as u8 };
        // T-6150: fan (4x2 fan joins quad 0,1 to double 0 and quad 2,3 to double 1).
        let app_k = |qk: u8| if qk < 2 { 0u8 } else { 1u8 };
        for p in d.path.iter_mut() {
            let e = path_edge(*p);
            *p = entry(e, if quads.contains(&e) { k as u8 } else { app_k(k as u8) }, path_dir(*p));
        }
        if let Some(b) = &mut d.back {
            for p in b.path.iter_mut() {
                let e = path_edge(*p);
                *p = entry(e, if quads.contains(&e) { ret_k } else { app_k(ret_k) }, path_dir(*p));
            }
        }
        assert_eq!(a.run(Op::Line { id: l, data: Some(d) }), 0, "{}", a.issues());
        l
    });
    (a, quads, lines)
}

/// Each line's entries on the four-track pieces name its own track, and the app is told it by index in
/// `track_rows`' order (east first from the right, then the rest from the right: slots 2, 1, 0, 3); the return
/// runs on the same two-way track, or on the partner. On double track alone the app is told nothing.
#[test]
fn t4034_the_app_is_told_each_entrys_track() {
    let (a, quads, lines) = four_tracks();
    let order: Vec<u8> = a.w.net.piece_tracks(quads[0]).map(|t| a.w.net.track(t).key).collect();
    assert_eq!(order, [2, 1, 0, 3]);
    let idx = |key: u8| order.iter().position(|&k| k == key).unwrap() as u8;
    for (k, &l) in lines.iter().enumerate() {
        let path = a.w.net.line_path(l).to_vec();
        assert!(path.iter().filter(|&&p| quads.contains(&path_edge(p))).all(|&p| path_key(p) == k as u8 && path_dir(p) == (k == 1) as u32), "L{k} on slot {k}: {path:?}");
        let fwd = a.line_path_tracks(l);
        assert_eq!(fwd.len(), a.line_path(l).len(), "one per app entry");
        let back = a.line_back_tracks(l);
        let back_path = a.w.svc.lines[l as usize].runs[1].piece_path(&a.w.net);
        let on = |v: &[u8], path: &[PathEntry]| path.iter().zip(v).filter(|(p, _)| quads.contains(&path_edge(**p))).map(|(_, &t)| t).collect::<Vec<_>>();
        let ret = if k == 2 { 3 } else { k as u8 };
        assert_eq!((on(&fwd, &path), on(&back, &back_path)), (vec![idx(k as u8); 2], vec![idx(ret); 2]), "L{k}");
        assert!(!a.w.net.line_broken[l as usize] && a.w.net.check_line(l).is_ok(), "L{k} runs");
    }
    let mut b = api();
    assert!(b.load(&a.save()));
    assert_eq!(lines.map(|l| b.line_path_tracks(l)), lines.map(|l| a.line_path_tracks(l)), "a load keeps them");
    // double track only: nothing to tell
    let mut c = api();
    assert_eq!(c.add_route(&ends(free(0.0, 0.0), free(8000.0, 0.0)), &[], 2, false), 0, "{}", c.issues());
    let [w, e] = [0.0, 8000.0].map(|x| node_near(&c, x, 0.0));
    for n in [w, e] {
        let (px, py) = (c.w.net.node_x[n as usize], c.w.net.node_y[n as usize]);
        assert_eq!(c.add_station(1, n, px, py, 200, "S".into()), 0, "{}", c.issues());
    }
    assert_eq!(c.construct_all(), 0, "{}", c.issues());
    let l = c.new_line_id();
    assert_eq!(c.set_line_with_trains(l, &[w, e], 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", c.issues());
    assert!(c.line_path_tracks(l).is_empty() && c.line_back_tracks(l).is_empty() && !c.line_path(l).is_empty());
}
