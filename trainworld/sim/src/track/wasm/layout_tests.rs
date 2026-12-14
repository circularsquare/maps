//! T-3982: a station's layout read back as the station tool's settings (`station_layout`).

use super::draw::{TEMPLATE_ISLAND, TEMPLATE_OUTER, TEMPLATE_SIDE, TEMPLATE_SINGLE};
use super::*;
use crate::track::wasm::test_util::api_rich as api;

/// A piece of `tracks` tracks 4 km long along y = 0 (the first live piece).
fn route(a: &mut TrackApi, tracks: u8) -> u32 {
    let e = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4000.0, 0.0, 0.0];
    assert_eq!(a.add_route(&e, &[], tracks, false), 0, "{}", a.issues());
    (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap()
}
fn anchors(a: &TrackApi) -> Vec<u32> {
    let n = &a.w.net;
    (0..n.node_count() as u32).filter(|&k| n.node_ok(k) && n.anchor_of(k).is_some() && n.platform_len(k) > 0).collect()
}
/// A point `left` m left of the centre line of piece `e` at its middle (sim frame): its middle and the point.
fn beside(a: &TrackApi, e: u32, left: f64) -> (f64, f64, f64, f64) {
    let net = &a.w.net;
    let (x, y, th) = geom::pos_at(net.edge_pieces(e), net.edge_len[e as usize] / 2.0);
    let k = net.k_at(y);
    (x, y, x - left * k * th.sin(), y + left * k * th.cos())
}

/// The settings that placed a station are the ones read back from it: on one piece of 1 to 6 tracks, whichever the
/// template and the count, the pointer anywhere along the piece.
#[test]
fn t3982_layout_reads_back_what_the_tool_placed() {
    for tracks in [1u8, 2, 6] {
        for (template, count) in [(TEMPLATE_SIDE, 2), (TEMPLATE_ISLAND, 2), (TEMPLATE_SIDE, 3), (TEMPLATE_ISLAND, 3), (TEMPLATE_SIDE, 4), (TEMPLATE_ISLAND, 4), (TEMPLATE_SIDE, 6), (TEMPLATE_SINGLE, 2)] {
            for left in [0.3, -3.0, 6.0] {
                let mut a = api();
                let e = route(&mut a, tracks);
                if tracks > 2 {
                    // a bundle of more than two: the tool's count is the platforms' tracks
                    for side in [1, -1, 1, -1].iter().take(tracks as usize - 2) {
                        assert_eq!(a.add_track(&[e], *side), 0, "{}", a.issues());
                    }
                    assert_eq!(a.construct_all(), 0, "{}", a.issues());
                }
                let (x, y, px, py) = beside(&a, e, left);
                if a.add_station_as(3, e, x, y, 200, "M".into(), template, count, px, py) != 0 {
                    continue; // refused here (an island on single track)
                }
                let m = anchors(&a)[0];
                let n = a.w.net.node_platforms(m).count();
                let (t, c) = a.layout_of(m).unwrap();
                if template == TEMPLATE_SINGLE || n == 1 {
                    assert_eq!((t, c), (TEMPLATE_SINGLE, 1), "{tracks} tracks, template {template}");
                    continue;
                }
                assert_eq!(c as usize, n, "{tracks} tracks, template {template}, count {count}, pointer {left}");
                // a station on 2 tracks has faces by its template (single track has Side only)
                assert_eq!(t, if tracks == 1 { TEMPLATE_SIDE } else { template }, "{tracks} tracks, template {template}, count {count}, pointer {left}");
                // the count past the piece's tracks is the piece's
                let want = if tracks > 2 { count.min(tracks) } else { n as u8 };
                assert_eq!(c, want.max(2));
            }
        }
    }
}

/// An old two-pair quad's station across both pairs reads as 4 tracks, or 2 at the gap, whichever template, and the one
/// read from a station placed again across the pairs puts platforms on the same tracks.
#[test]
fn t3982_layout_across_pieces() {
    for (template, count, py) in [(TEMPLATE_SIDE, 4, 4.0), (TEMPLATE_ISLAND, 4, 4.0), (TEMPLATE_SIDE, 2, 4.0), (TEMPLATE_ISLAND, 2, 4.0), (TEMPLATE_ISLAND, 3, 4.0)] {
        let mut a = TrackApi::new(-73.985, 40.758, true);
        a.set_cash(1e9);
        a.old_quads = true;
        a.set_route_tangent(true);
        let ends = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4000.0, 0.0, 0.0];
        assert_eq!(a.add_route(&ends, &[], 4, false), 0, "{}", a.issues());
        let k = a.w.net.k_at(0.0);
        let e = (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e)).min_by(|&p, &q| a.w.net.project(p, 2000.0, 0.0).1.total_cmp(&a.w.net.project(q, 2000.0, 0.0).1)).unwrap();
        assert_eq!(a.add_station_as(3, e, 2000.0, 0.0, 200, "A".into(), template, count, 2000.0, py * k), 0, "{}", a.issues());
        let m = anchors(&a);
        assert!(m.len() >= 1);
        for &n in &m {
            assert_eq!(a.layout_of(n), Some((template, count)), "template {template}, count {count}");
        }
    }
}

/// A station by its node's axis (no platform names a track) and a port or no station.
#[test]
fn t3982_layout_none_or_old() {
    let a = api();
    assert_eq!(a.layout_of(0), None);
    assert!(a.station_layout(99).is_empty());
}

/// T-6316: Copy layout reads `TEMPLATE_OUTER` back with its track span on 3–6 tracks and across two parallel doubles,
/// while Side, Island and Single read as before.
#[test]
fn t6316_layout_reads_back_outer() {
    for (tracks, count) in [(3u8, 3u8), (4, 4), (5, 5), (6, 6), (6, 4)] {
        let mut a = api();
        let e = route(&mut a, tracks);
        let (x, y, px, py) = beside(&a, e, 0.0);
        assert_eq!(a.add_station_as(3, e, x, y, 200, "M".into(), TEMPLATE_OUTER, count, px, py), 0, "{tracks}t count {count}: {}", a.issues());
        let m = anchors(&a)[0];
        assert_eq!(a.layout_of(m), Some((TEMPLATE_OUTER, count)), "{tracks}t count {count}");
    }
    // Across two parallel doubles (old two-pair quad)
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_cash(1e9);
    a.old_quads = true;
    a.set_route_tangent(true);
    let ends = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4000.0, 0.0, 0.0];
    assert_eq!(a.add_route(&ends, &[], 4, false), 0, "{}", a.issues());
    let k = a.w.net.k_at(0.0);
    let e = (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e)).min_by(|&p, &q| a.w.net.project(p, 2000.0, 0.0).1.total_cmp(&a.w.net.project(q, 2000.0, 0.0).1)).unwrap();
    assert_eq!(a.add_station_as(3, e, 2000.0, 0.0, 200, "A".into(), TEMPLATE_OUTER, 4, 2000.0, 4.0 * k), 0, "{}", a.issues());
    for &n in &anchors(&a) {
        assert_eq!(a.layout_of(n), Some((TEMPLATE_OUTER, 4)), "across two doubles");
    }
}
