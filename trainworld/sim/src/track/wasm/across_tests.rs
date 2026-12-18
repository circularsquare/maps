//! T-4827: one station across tracks of several pieces (an old two-pair quad's four tracks).

use super::*;
use super::draw::TEMPLATE_SIDE;
use crate::track::net::PlatformAt;

/// An old two-pair quad (a save's, laid here by `old_quads`) 4 km long along y = 0: the api, the drawn pair's piece and the
/// express pair's, and the plane scale.
fn quad() -> (TrackApi, u32, u32, f64) {
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_auto_crossovers(false);
    a.set_cash(1e9);
    a.old_quads = true;
    a.set_route_tangent(true);
    let ends = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4000.0, 0.0, 0.0];
    assert_eq!(a.add_route(&ends, &[], 4, false), 0, "{}", a.issues());
    let k = a.w.net.k_at(0.0);
    let live: Vec<u32> = (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e)).collect();
    let at = |y: f64| *live.iter().min_by(|&&p, &&q| a.w.net.project(p, 2000.0, y).1.total_cmp(&a.w.net.project(q, 2000.0, y).1)).unwrap();
    let (local, express) = (at(0.0), at(2.0 * TRACK_PITCH_M * k));
    assert_ne!(local, express);
    (a, local, express, k)
}
fn anchors(a: &TrackApi) -> Vec<u32> {
    let n = &a.w.net;
    (0..n.node_count() as u32).filter(|&k| n.node_ok(k) && n.anchor_of(k).is_some() && n.platform_len(k) > 0).collect()
}
/// The (piece, key) of every platform the anchor `m` has.
fn on(a: &TrackApi, m: u32) -> Vec<(u32, u8)> {
    let mut v: Vec<(u32, u8)> = a.w.net.station_data(m).unwrap().at.all().map(|&PlatformAt::On { piece, key, .. }| (piece, key)).collect();
    v.sort();
    v
}
fn place(a: &mut TrackApi, e: u32, py: f64, template: u8, count: u8, name: &str) -> u32 {
    a.add_station_as(3, e, 2000.0, 0.0, 200, name.into(), template, count, 2000.0, py)
}

/// One click with 4 tracks picked puts an anchor on each pair, all stops of one station, a platform on every track; one
/// undo takes them away.
#[test]
fn t4827_four_tracks_one_station_across_both_pairs() {
    let (mut a, local, express, k) = quad();
    assert_eq!(place(&mut a, local, 4.0 * k, TEMPLATE_SIDE, 4, "Across"), 0, "{}", a.issues());
    let m = anchors(&a);
    assert_eq!(m.len(), 2, "an anchor on each pair");
    assert_eq!(a.w.net.station_of(m[0]), a.w.net.station_of(m[1]), "one station");
    assert_eq!(m.iter().map(|&n| on(&a, n).len()).sum::<usize>(), 4, "a platform on each track");
    for &n in &m {
        let pieces: Vec<u32> = on(&a, n).iter().map(|p| p.0).collect();
        assert!(pieces.iter().all(|&p| p == pieces[0]) && [local, express].contains(&pieces[0]), "{pieces:?}");
        assert_eq!(a.w.net.station_name(n), "Across");
    }
    assert_eq!(a.undo(), 0);
    assert!(anchors(&a).is_empty(), "one undo");
}
