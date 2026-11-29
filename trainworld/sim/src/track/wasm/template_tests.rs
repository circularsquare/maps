//! T-3963: the station tool's templates (`add_station_as`), and T-4675: a station on one-way single track.

use super::*;
use crate::track::net::PlatformAt;

fn api() -> TrackApi {
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_cash(1e9);
    a
}
fn route(a: &mut TrackApi, tracks: u8) -> u32 {
    let e: Vec<f64> = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4000.0, 0.0, 0.0].to_vec();
    assert_eq!(a.add_route(&e, &[], tracks, false), 0, "{}", a.issues());
    (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap()
}
fn anchors(a: &TrackApi) -> Vec<u32> {
    let n = &a.w.net;
    (0..n.node_count() as u32).filter(|&k| n.node_ok(k) && n.anchor_of(k).is_some()).collect()
}
/// The slots of piece `e` (from the left looking a to b) station `m` has a platform on.
fn slots(a: &TrackApi, m: u32, e: u32) -> Vec<usize> {
    let net = &a.w.net;
    let recs = net.edge_recs[e as usize].recs();
    let mut v: Vec<usize> = net.station_data(m).unwrap().at.all().filter_map(|p| match p { PlatformAt::On { key, .. } => recs.iter().position(|r| r.key == *key), _ => None }).collect();
    v.sort();
    v
}
fn bytes(a: &TrackApi) -> Vec<u8> {
    crate::track::save::encode(&a.w.net)
}
/// A point `left` m left of the centre line of piece `e` at its middle (sim frame).
fn beside(a: &TrackApi, e: u32, left: f64) -> (f64, f64, f64, f64) {
    let net = &a.w.net;
    let (x, y, th) = geom::pos_at(net.edge_pieces(e), net.edge_len[e as usize] / 2.0);
    let k = net.k_at(y);
    (x, y, x - left * k * th.sin(), y + left * k * th.cos())
}

#[test]
fn t4675_one_way_single_gets_one_platform() {
    for dir in [1u8, 2] {
        let mut a = api();
        let e = route(&mut a, 1);
        assert_eq!(a.set_edge_oneway(e, dir), 0, "{}", a.issues());
        let (x, y, _, _) = beside(&a, e, 0.0);
        assert_eq!(a.add_station(3, e, x, y, 200, "M".into()), 0, "{}", a.issues());
        let m = anchors(&a)[0];
        assert_eq!(a.w.net.node_platforms(m).count(), 1, "one platform on one-way track ({dir})");
        let d = a.w.net.station_data(m).unwrap();
        // the platform is where Construct leaves it: no re-lay (its way is the track's)
        let (_, mid) = a.w.net.anchor_of(m).unwrap();
        assert!(a.w.net.anchor_followed(e, mid, d.one, &d.at, true).is_none(), "settled ({dir})");
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        assert_eq!(a.w.net.station_data(m).unwrap().at, d.at);
    }
    // two-way single track keeps its passing loop
    let mut a = api();
    let e = route(&mut a, 1);
    let (x, y, _, _) = beside(&a, e, 0.0);
    assert_eq!(a.add_station(3, e, x, y, 200, "M".into()), 0, "{}", a.issues());
    assert_eq!(a.w.net.node_platforms(anchors(&a)[0]).count(), 2);
}

/// T-4691: a double with ways of its own (A A, or the running side's lanes swapped): a station lays its platform for a
/// way on a track running that way, and one platform goes on the track under the pointer, whichever way it runs.
#[test]
fn t4691_station_on_own_way_piece_takes_the_track_under_it() {
    use crate::track::compile::{WAY_AB, WAY_BA};
    for rh in [true, false] {
        for swapped in [false, true] {
            let mut a = TrackApi::new(-73.985, 40.758, rh);
            a.set_cash(1e9);
            let e = route(&mut a, 2);
            let orig = a.w.net.slot_ways(e);
            // A A, then with the second track made the other way: the running side's lanes swapped
            assert_eq!(a.set_tracks_way(&[e], &[0], &[orig[1]]), 0, "{}", a.issues());
            if swapped {
                assert_eq!(a.set_tracks_way(&[e], &[1], &[orig[0]]), 0, "{}", a.issues());
            }
            assert!(a.w.net.edge_recs[e as usize].own_ways(), "rh {rh}, swapped {swapped}");
            let ways = a.w.net.slot_ways(e);
            let (mid, th) = (a.w.net.edge_len[e as usize] / 2.0, geom::pos_at(a.w.net.edge_pieces(e), a.w.net.edge_len[e as usize] / 2.0).2);
            let along = crate::track::net::one_for_travel(th);
            // each platform of a two-platform station is on a track running its way, the nearest to the running side's
            let at = a.w.net.anchor_at(e, mid, 0);
            let recs = a.w.net.edge_recs[e as usize].recs().to_vec();
            for k in 0..2 {
                let Some(PlatformAt::On { key, .. }) = at[k] else { panic!("no platform {k}") };
                let s = recs.iter().position(|r| r.key == key).unwrap();
                let need = if along as usize == k + 1 { WAY_AB } else { WAY_BA };
                if ways.iter().any(|&w| w & need != 0) {
                    assert!(ways[s] & need != 0, "rh {rh}, swapped {swapped}: platform {k} on slot {s} of {ways:?}");
                }
            }
            // one platform where the pointer is: on each track in turn, the track it is over
            for left in [3.0, -3.0] {
                let mut b = TrackApi::new(-73.985, 40.758, rh);
                b.set_cash(1e9);
                let e = route(&mut b, 2);
                assert_eq!(b.set_tracks_way(&[e], &[0], &[orig[1]]), 0, "{}", b.issues());
                if swapped {
                    assert_eq!(b.set_tracks_way(&[e], &[1], &[orig[0]]), 0, "{}", b.issues());
                }
                let (x, y, px, py) = beside(&b, e, left);
                assert_eq!(b.add_station_as(3, e, x, y, 200, "M".into(), TEMPLATE_SINGLE, px, py), 0, "{}", b.issues());
                let m = anchors(&b)[0];
                // slot 0 is the left track
                assert_eq!(slots(&b, m, e), vec![if left > 0.0 { 0 } else { 1 }], "rh {rh}, swapped {swapped}, pointer {left} m left");
                let (_, mid) = b.w.net.anchor_of(m).unwrap();
                let d = b.w.net.station_data(m).unwrap();
                assert!(b.w.net.anchor_followed(e, mid, d.one, &d.at, true).is_none(), "settled");
            }
        }
    }
}

#[test]
fn t3963_templates_on_one_and_two_tracks() {
    let mut a = api();
    let e = route(&mut a, 1);
    let (x, y, px, py) = beside(&a, e, 3.0);
    assert_ne!(a.add_station_as(3, e, x, y, 200, "M".into(), TEMPLATE_ISLAND, px, py), 0);
    assert!(a.issues().contains("IslandHere"), "{}", a.issues());
    assert_eq!(a.add_station_as(3, e, x, y, 200, "M".into(), TEMPLATE_SINGLE, px, py), 0, "{}", a.issues());
    assert_eq!(a.w.net.node_platforms(anchors(&a)[0]).count(), 1, "single platform: no passing loop");

    let mut a = api();
    let e = route(&mut a, 2);
    let (x, y, px, py) = beside(&a, e, 2.0);
    for (t, n) in [(TEMPLATE_SIDE, 2), (TEMPLATE_ISLAND, 2), (TEMPLATE_SINGLE, 1)] {
        assert_eq!(a.add_station_as(3, e, x, y, 200, "M".into(), t, px, py), 0, "{}", a.issues());
        let m = anchors(&a)[0];
        assert_eq!(a.w.net.node_platforms(m).count(), n, "template {t}");
        if t == TEMPLATE_SINGLE {
            assert_eq!(slots(&a, m, e), [0], "the track under the pointer (left)");
        }
        assert_eq!(a.undo(), 0);
    }
}

/// On 4 tracks the pointer picks the pair; the pick stays through Construct, a longer platform, save and load, and
/// undo; a second placement over it adds platforms, and a third on tracks it has is refused.
#[test]
fn t3963_four_tracks_pick_join_and_keep() {
    let mut a = api();
    let e = route(&mut a, 2);
    assert_eq!(a.add_track(&[e], 1), 0, "{}", a.issues());
    assert_eq!(a.add_track(&[e], -1), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(a.w.net.edge_recs[e as usize].recs().len(), 4, "4 tracks");
    // slots sit at +6, +2, -2, -6 m from the centre line: just left of it, nearer slot 2
    let (x, y, px, py) = beside(&a, e, 0.5);
    let pick = a.station_pick(e, x, y, 200, TEMPLATE_SIDE, px, py);
    assert_eq!(pick[0], -1.0);
    assert_eq!(pick[1], 4.0);
    let state: Vec<f64> = (0..4).map(|i| pick[2 + i * 6 + 5]).collect();
    assert_eq!(state, [0.0, 1.0, 1.0, 0.0], "{pick:?}");
    assert_eq!(a.add_station_as(3, e, x, y, 200, "M".into(), TEMPLATE_SIDE, px, py), 0, "{}", a.issues());
    let m = anchors(&a)[0];
    assert_eq!(slots(&a, m, e), [1, 2], "side platforms: the track under the pointer and the one nearer it");
    let one = bytes(&a);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(slots(&a, m, e), [1, 2], "kept at Construct");
    assert_eq!(a.set_station_props(m, 240, "M".into()), 0, "{}", a.issues());
    assert_eq!(slots(&a, m, e), [1, 2], "kept with a longer platform");
    let mut b = api();
    assert!(b.load(&bytes(&a)));
    assert_eq!(slots(&b, anchors(&b)[0], e), [1, 2], "kept through save and load");

    // a single platform on the outer left track joins it
    let (_, _, qx, qy) = beside(&a, e, 6.0);
    let pick = a.station_pick(e, x, y, 200, TEMPLATE_SINGLE, qx, qy);
    assert_eq!(pick[0], m as f64);
    assert_eq!(a.add_station_as(3, e, x, y, 200, "".into(), TEMPLATE_SINGLE, qx, qy), 0, "{}", a.issues());
    assert_eq!(anchors(&a), [m], "no second station");
    assert_eq!(slots(&a, m, e), [0, 1, 2]);
    assert_ne!(a.add_station_as(3, e, x, y, 200, "".into(), TEMPLATE_SINGLE, qx, qy), 0);
    assert!(a.issues().contains("PlatformsThere"), "{}", a.issues());
    // an island between the right two adds the last
    let (_, _, rx, ry) = beside(&a, e, -4.0);
    assert_eq!(a.add_station_as(3, e, x, y, 200, "".into(), TEMPLATE_ISLAND, rx, ry), 0, "{}", a.issues());
    assert_eq!(slots(&a, m, e), [0, 1, 2, 3]);
    assert_eq!(a.w.net.platform_tracks(m), 4);
    assert_eq!(a.undo(), 0);
    assert_eq!(a.undo(), 0);
    assert_eq!(slots(&a, m, e), [1, 2], "undone to the pair");
    let _ = one;
}
