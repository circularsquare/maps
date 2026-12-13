//! T-4827: one station across tracks of several pieces (an old two-pair quad's four tracks).

use super::*;
use super::draw::{TEMPLATE_SIDE, TEMPLATE_SINGLE};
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
    let (local, express) = (at(0.0), at(QUAD_SPACING * k));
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

#[test]
fn t6349_new_station_inherits_disable_from_either_pair() {
    for disabled in [0..1, 1..2, 0..2] {
        let (mut a, local, express, k) = quad();
        let pieces = [local, express];
        assert_eq!(a.set_blueprint_off(&pieces[disabled], &[], true), 0);
        assert_eq!(place(&mut a, local, 4.0 * k, TEMPLATE_SIDE, 4, "Across"), 0, "{}", a.issues());
        let stops = anchors(&a);
        assert_eq!(stops.len(), 2);
        assert_eq!(a.off_stations(), stops);
    }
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

/// Two tracks picked at the gap between the pairs: one platform on each pair's inner track, in one station.
#[test]
fn t4827_two_tracks_at_the_gap_between_pairs() {
    let (mut a, local, express, k) = quad();
    // the preview before it: four rows left to right, the middle two new, their offsets in metres
    let v = a.station_pick(local, 2000.0, 0.0, 200, TEMPLATE_SIDE, 2, 2000.0, 4.0 * k);
    assert_eq!(v[0], -1.0, "no station to join");
    assert_eq!(v[1], 4.0);
    let rows: Vec<&[f64]> = v[super::stations::STATION_PICK_HEADER..].chunks(super::stations::STATION_PICK_STRIDE).collect();
    assert_eq!(rows.iter().map(|r| r[5]).collect::<Vec<_>>(), vec![0.0, 1.0, 1.0, 0.0]);
    // (T-4991: with the outer two pushed 6 m out to leave room for the platforms between)
    for (r, off) in rows.iter().zip([16.0, 6.0, 2.0, -8.0]) {
        assert!((r[6] - off).abs() < 0.05, "{} against {off}", r[6]);
    }
    assert_eq!(place(&mut a, local, 4.0 * k, TEMPLATE_SIDE, 2, "Gap"), 0, "{}", a.issues());
    let mut s: Vec<f64> = a.w.net.station_spread(anchors(&a)[0]).unwrap().iter().map(|p| p.d).collect();
    s.sort_by(|x, y| y.total_cmp(x));
    assert!(s.len() == 2 && (s[0] - 6.0).abs() < 1e-6 && (s[1] + 6.0).abs() < 1e-6, "{s:?}");
    let m = anchors(&a);
    assert_eq!(m.len(), 2);
    assert_eq!(a.w.net.station_of(m[0]), a.w.net.station_of(m[1]));
    for &n in &m {
        assert_eq!(on(&a, n).len(), 1, "one platform each");
        assert_eq!(a.w.net.node_platforms(n).count(), 1);
    }
    let inner = |piece: u32, slot: usize| (piece, a.w.net.edge_recs[piece as usize].recs()[slot].key);
    let mut got: Vec<(u32, u8)> = m.iter().flat_map(|&n| on(&a, n)).collect();
    got.sort();
    let mut want = vec![inner(express, 1), inner(local, 0)];
    want.sort();
    assert_eq!(got, want, "the two inner tracks");
    assert_eq!(a.undo(), 0);
}

/// Lines on each pair of an old quad stop at that pair's anchor of a station across both, and the other pair's line at its
/// own: the cut a station makes in a line's path is made on each piece it stands on.
#[test]
fn t4827_each_pairs_line_stops_at_its_own_anchor() {
    let (mut a, local, express, k) = quad();
    for (x, name) in [(1000.0, "S1"), (3000.0, "S2")] {
        assert_eq!(a.add_station_as(3, local, x, 0.0, 200, name.into(), TEMPLATE_SIDE, 4, x, 4.0 * k), 0, "{}", a.issues());
    }
    let m = anchors(&a);
    assert_eq!(m.len(), 4);
    for piece in [local, express] {
        let mut stops: Vec<u32> = m.iter().copied().filter(|&n| on(&a, n)[0].0 == piece).collect();
        stops.sort_by(|&p, &q| a.w.net.node_x[p as usize].total_cmp(&a.w.net.node_x[q as usize]));
        assert_eq!(stops.len(), 2);
        let y_pair = a.w.net.node_y[a.w.net.edge_a[piece as usize] as usize];
        let id = a.new_line_id();
        assert_eq!(a.set_line_with_trains(id, &stops, 6, 4, 2, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
        assert!(
            a.line_path(id).iter().all(|&p| {
                let e = (p >> 1) as u32;
                (a.w.net.node_y[a.w.net.edge_a[e as usize] as usize] - y_pair).abs() < 1.0
            }),
            "the line stays on its pair"
        );
        assert_eq!(a.w.net.line_stops(id), &stops[..]);
    }
}

/// A window wholly on the piece clicked is placed on it as before, whatever lies beside it.
#[test]
fn t4827_window_inside_the_piece_is_as_before() {
    let (mut a, local, _, k) = quad();
    assert_eq!(place(&mut a, local, -2.0 * k, TEMPLATE_SIDE, 2, "Own"), 0, "{}", a.issues());
    let m = anchors(&a);
    assert_eq!(m.len(), 1);
    assert_eq!(on(&a, m[0]).len(), 2);
    assert!(on(&a, m[0]).iter().all(|p| p.0 == local));
    // one platform is the single-track template's, on the piece clicked
    let (mut b, local, _, k) = quad();
    assert_eq!(place(&mut b, local, 4.0 * k, TEMPLATE_SINGLE, 2, "One"), 0, "{}", b.issues());
    assert_eq!(anchors(&b).len(), 1);
}

/// A station on one pair joins the pairs' station when a window over both is placed: the pair it has is left alone and
/// the other gets an anchor in the same station. A window it already fills is refused. A built station is not joined by
/// the new anchors, which are a station of their own.
#[test]
fn t4827_joins_the_station_on_a_covered_piece() {
    for built in [false, true] {
        let (mut a, local, express, k) = quad();
        assert_eq!(a.add_station(3, local, 2000.0, 0.0, 200, "Old".into()), 0, "{}", a.issues());
        if built {
            assert_eq!(a.construct_all(), 0, "{}", a.issues());
        }
        let old = anchors(&a)[0];
        let before = a.w.net.station_data(old).unwrap();
        assert_eq!(place(&mut a, local, 4.0 * k, TEMPLATE_SIDE, 4, "New"), 0, "{}", a.issues());
        let m = anchors(&a);
        assert_eq!(m.len(), 2, "built {built}");
        let new = *m.iter().find(|&&n| n != old).unwrap();
        // T-5226: placing a faced station beside a legacy unfaced anchor auto-upgrades its faces while keeping its platforms
        let tracks_of = |at: &crate::track::net::PlatformsAt| -> Vec<_> {
            at.all().map(|&crate::track::net::PlatformAt::On { piece, key, along, .. }| (piece, key, along)).collect()
        };
        assert_eq!(tracks_of(&a.w.net.station_data(old).unwrap().at), tracks_of(&before.at), "the old anchor kept its platforms");
        assert!(a.w.net.station_faced(old), "legacy anchor auto-upgraded to faced");
        assert_eq!(on(&a, new).len(), 2);
        assert!(on(&a, new).iter().all(|p| p.0 == express));
        assert_eq!(a.w.net.station_of(old) == a.w.net.station_of(new), !built, "built {built}");
        if !built {
            assert_eq!(a.w.net.station_name(new), "Old");
            assert_ne!(place(&mut a, local, 4.0 * k, TEMPLATE_SIDE, 4, "Again"), 0, "all four have platforms");
            assert_eq!(anchors(&a).len(), 2);
        }
    }
}
