use crate::track::wasm::test_util::lay_piece;
use super::*;
use crate::track::wasm::test_util::{ends, free};

fn api() -> TrackApi {
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_cash(1e4);
    a.set_route_tangent(true);
    a
}

/// T-5232: branching bare northern tracks (1-track or 2-track) right beside a staggered lower-track station succeeds
/// without sliding or PlatformJunction, while crossing through the lower platform is refused and branching off the
/// lower platform tracks still slides past the platform.
#[test]
fn t5232_branch_bare_northern_tracks_beside_staggered_lower_station() {
    use super::draw::TEMPLATE_SINGLE;

    let mut b = api();
    assert_eq!(b.add_route(&ends(free(0.0, 0.0), free(3000.0, 0.0)), &[], 4, false), 0, "{}", b.issues());
    let eb = (0..b.w.net.edge_count() as u32).find(|&e| b.w.net.edge_ok(e)).unwrap();
    let k = b.w.net.k_at(0.0);
    // Unspread single outer platform on lower track 3 at mid=1500 ([1400..1600]); tracks 0 & 1 are bare
    assert_eq!(b.add_station_as(3, eb, 1500.0, -8.0 * k, 200, "Lower".into(), TEMPLATE_SINGLE, 1, 1500.0, -8.0 * k), 0, "{}", b.issues());
    let st_low = (0..b.w.net.node_count() as u32).find(|&n| b.w.net.node_ok(n) && b.w.net.platform_len(n) > 0).unwrap();
    let bk0 = b.w.net.edge_recs[eb as usize].recs()[0].key;
    let start = b.save();

    // (a) Single-track branch off bare northern track 0 at s=1450 (inside Lower's [1400..1600]) heading north
    let (b0x, b0y, _) = b.w.net.track_pos_at(eb, bk0, 1450.0);
    b.set_route_join(&[b0x, b0y, f64::NAN, f64::NAN]);
    assert_eq!(b.add_route(&ends([2.0, eb as f64, 1450.0, 0.0, 0.0], free(2200.0, 500.0)), &[], 1, false), 0, "{}", b.issues());
    let n0 = b.w.net.edge_a[b.route_pieces[0] as usize];
    assert!((b.w.net.node_x[n0 as usize] - 1450.0).abs() < 2.0, "1-track bare branch stayed at 1450: {}", b.w.net.node_x[n0 as usize]);
    assert!(b.w.net.anchor_of(st_low).is_some(), "Lower station remains anchored");
    assert_eq!(b.undo(), 0, "{}", b.issues());
    assert_eq!(b.save(), start, "1-track branch undone to the bit");

    // (b) Double-track branch off a 4-track bundle whose northern pair (0 & 1) is bidirectional (BA/AB) at s=1450 heading north
    {
        use crate::track::compile::{WAY_AB, WAY_BA};
        let mut d = b.w.net.edge_data(eb).unwrap();
        for (i, r) in d.tracks.recs_mut().iter_mut().enumerate() {
            r.way = [WAY_BA, WAY_AB, WAY_BA, WAY_AB][i];
            r.set = true;
        }
        assert_eq!(b.run(lay_piece(&b.w.net, eb, d)), 0, "{}", b.issues());
        let start2 = b.save();
        assert_eq!(b.add_route(&ends([2.0, eb as f64, 1450.0, 0.0, 0.0], free(2200.0, 500.0)), &[], 2, false), 0, "{}", b.issues());
        let n2 = b.w.net.edge_a[b.route_pieces[0] as usize];
        assert!((b.w.net.node_x[n2 as usize] - 1450.0).abs() < 2.0, "2-track bare branch stayed at 1450: {}", b.w.net.node_x[n2 as usize]);
        assert!(b.w.net.anchor_of(st_low).is_some(), "Lower station remains anchored");
        assert_eq!(b.undo(), 0, "{}", b.issues());
        assert_eq!(b.save(), start2, "2-track branch undone to the bit");
        assert_eq!(b.undo(), 0, "{}", b.issues());
    }

    // (c) R41: plain split (`add_point`) inside Lower's platform is accepted; the platform runs across the joint
    assert_eq!(b.add_point(eb, 1450.0, 0.0), 0, "plain split inside Lower's platform accepted: {}", b.issue_kinds());
    assert_eq!(b.undo(), 0, "{}", b.issues());

    // (d) Single-track branch off Lower's platform track 3 at s=1450 slides past Lower to ~1605 (+5 m)
    let bk3 = b.w.net.edge_recs[eb as usize].recs()[3].key;
    let (b3x, b3y, _) = b.w.net.track_pos_at(eb, bk3, 1450.0);
    b.set_route_join(&[b3x, b3y, f64::NAN, f64::NAN]);
    assert_eq!(b.add_route(&ends([2.0, eb as f64, 1450.0, 0.0, 0.0], free(2200.0, -500.0)), &[], 1, false), 0, "{}", b.issues());
    let n3 = b.w.net.edge_a[b.route_pieces[0] as usize];
    assert!((b.w.net.node_x[n3 as usize] - 1605.0).abs() < 2.0, "1-track platform branch slid past Lower to ~1605: {}", b.w.net.node_x[n3 as usize]);
    assert_eq!(b.undo(), 0, "{}", b.issues());

    // (e) Double-track branch heading SOUTH at s=1450 pairs with lower platform tracks 2 & 3 -> slides past Lower to ~1605
    assert_eq!(b.add_route(&ends([2.0, eb as f64, 1450.0, 0.0, 0.0], free(2200.0, -500.0)), &[], 2, false), 0, "{}", b.issues());
    let ns = b.w.net.edge_a[b.route_pieces[0] as usize];
    assert!((b.w.net.node_x[ns as usize] - 1605.0).abs() < 2.0, "2-track south branch slid past Lower to ~1605: {}", b.w.net.node_x[ns as usize]);
}
