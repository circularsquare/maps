//! T-4034 (track rework stage d): the app is told which track each path entry runs on, so it draws trains and line
//! ribbons on their own track of a piece of more than two.

use super::*;
use crate::track::compile::{WAY_AB, WAY_BA};
use crate::track::net::{path_dir, path_key, PathEntry};
use crate::track::wasm::test_util::{api_no_auto, api_rich as api, ends, free, node_near};
use crate::track::wasm::test_util::scenes::{chain_with_tracks, piece_between, Chain};

/// X - M - Y has four tracks between double approaches. From the left looking east: two-way, two-way, east, west (the east and west pair keeping left, against the
/// running side). Three lines: L0 W to E on slot 0, L1 E to W on slot 1 (its path runs b to a), L2 W to E east on
/// slot 2 (and back on its partner, slot 3), so every track carries a line. Built and running. Returns the api, the two four-track pieces and the lines.
pub(super) fn four_tracks() -> (TrackApi, [u32; 2], [u32; 3]) {
    // Automatic crossovers would split the pieces whose track indices the tests compare.
    let Chain { mut a, nodes: [w, x, _, y, e], stations: [st_w, st_e], xm, my } = chain_with_tracks(api_no_auto(), [2, 4, 4, 2], None);
    let quads = [xm, my];
    let both = WAY_AB | WAY_BA;
    // T-6150: fan (two-way approaches so all 4 tracks of `quads` reach W/E through Auto's 4x2 fan).
    for p in [piece_between(&a, w, x), piece_between(&a, y, e)] {
        assert_eq!(a.set_tracks_way(&[p, p], &[0, 1], &[both, both]), 0, "{}", a.issues());
    }
    assert_eq!(a.set_tracks_way(&[xm; 4], &[0, 1, 2, 3], &[both, both, WAY_AB, WAY_BA]), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let colours = [0xe6b800, 0x3a7bd5, 0xc2185b];
    let lines = [0, 1, 2].map(|k| {
        let l = a.new_line_id();
        let stops = if k == 1 { [st_e, st_w] } else { [st_w, st_e] };
        assert_eq!(a.set_line_with_trains(l, &stops, 6, 4, 2, 30.0, 180.0, 0, colours[k], format!("L{k}")), 0, "{}", a.issues());
        assert_eq!(a.add_line_via(l, xm, k as u32, 0.5), 0, "{}", a.issues());
        if k < 2 {
            assert_eq!(a.add_line_via_at(l, xm, k as u32, 0.5, 1, 0, -1, -1, None), 0, "{}", a.issues());
        }
        l
    });
    // The return indices come from services, which the last waypoint edit can leave pending.
    a.settle_owed();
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
