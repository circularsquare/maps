//! T-3963: the station tool's templates (`add_station_as`), T-4675: a station on one-way single track, and T-4774: the
//! track count.

use super::*;
use crate::track::net::PlatformAt;
use crate::track::wasm::test_util::api_rich as api;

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
    let mut v: Vec<usize> = net.station_data(m).unwrap().at.all().filter_map(|&PlatformAt::On { key, .. }| recs.iter().position(|r| r.key == key)).collect();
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
        assert!(a.w.net.anchor_followed(e, crate::track::net::Where::Mid(mid), d.one, &d.at, true).is_none(), "settled ({dir})");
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
                let PlatformAt::On { key, .. } = at[k];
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
                assert_eq!(b.add_station_as(3, e, x, y, 200, "M".into(), TEMPLATE_SINGLE, 2, px, py), 0, "{}", b.issues());
                let m = anchors(&b)[0];
                // slot 0 is the left track
                assert_eq!(slots(&b, m, e), vec![if left > 0.0 { 0 } else { 1 }], "rh {rh}, swapped {swapped}, pointer {left} m left");
                let (_, mid) = b.w.net.anchor_of(m).unwrap();
                let d = b.w.net.station_data(m).unwrap();
                assert!(b.w.net.anchor_followed(e, crate::track::net::Where::Mid(mid), d.one, &d.at, true).is_none(), "settled");
            }
        }
    }
}

#[test]
fn t3963_templates_on_one_and_two_tracks() {
    let mut a = api();
    let e = route(&mut a, 1);
    let (x, y, px, py) = beside(&a, e, 3.0);
    assert_ne!(a.add_station_as(3, e, x, y, 200, "M".into(), TEMPLATE_ISLAND, 2, px, py), 0);
    assert!(a.issues().contains("IslandHere"), "{}", a.issues());
    assert_eq!(a.add_station_as(3, e, x, y, 200, "M".into(), TEMPLATE_SINGLE, 2, px, py), 0, "{}", a.issues());
    assert_eq!(a.w.net.node_platforms(anchors(&a)[0]).count(), 1, "single platform: no passing loop");

    let mut a = api();
    let e = route(&mut a, 2);
    let (x, y, px, py) = beside(&a, e, 2.0);
    for (t, n) in [(TEMPLATE_SIDE, 2), (TEMPLATE_ISLAND, 2), (TEMPLATE_SINGLE, 1)] {
        assert_eq!(a.add_station_as(3, e, x, y, 200, "M".into(), t, 2, px, py), 0, "{}", a.issues());
        let m = anchors(&a)[0];
        assert_eq!(a.w.net.node_platforms(m).count(), n, "template {t}");
        if t == TEMPLATE_SINGLE {
            assert_eq!(slots(&a, m, e), [0], "the track under the pointer (left)");
        }
        assert_eq!(a.undo(), 0);
    }
}

#[test]
fn t6619_side_station_passing_tracks() {
    use crate::track::wasm::test_util::{ends, free, scenes};
    let s = scenes::double_line();
    let mut a = s.a;
    assert_eq!(a.add_passing_tracks(&[s.mid]), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let net = &a.w.net;
    let (e, mid) = net.anchor_of(s.mid).unwrap();
    let len = net.platform_len(s.mid);
    let (lanes, _) = net.lanes_around(e, mid, len as f64);
    assert_eq!(lanes.iter().map(|l| l.slot).collect::<Vec<_>>(), [0, 1, 2, 3]);
    assert_eq!(a.station_layout(s.mid), [TEMPLATE_ISLAND as f64, 4.0]);

    let (x, y, px, py) = beside(&a, e, net.slot_offs_at(e, mid)[3]);
    for template in [TEMPLATE_SIDE, TEMPLATE_ISLAND] {
        let rows = a.station_pick(e, x, y, len, template, 2, px, py);
        assert_eq!(rows.get(1), Some(&4.0), "template {template}: {rows:?}");
    }
    // All four rows show existing platforms, so read the planned keys to distinguish the clicked track.
    let pick = Pick { template: TEMPLATE_SIDE, count: 2, pt: Some([px, py]), room: true };
    let plan = a.pick_plan(e, mid, &lanes, pick).unwrap();
    assert!(plan[0].2.iter().any(|&PlatformAt::On { key, .. }| key == lanes[3].key));

    let islands = a.demand_islands();
    let at_mid = |place| islands.chunks_exact(3).find(|r| r[0] == s.line && r[1] == place).unwrap()[2];
    let (out, back) = (at_mid(1), at_mid(4));
    assert!(out != 0 && back != 0 && out != back, "{islands:?}");

    // The island width check alone would also refuse a join, so verify the neighbour is in Mid's lane set.
    let near_y = py - 6.0 * net.k_at(y);
    let route = ends(free(x - 500.0, near_y), free(x + 500.0, near_y));
    assert_eq!(a.add_route(&route, &[], 1, false), 0, "{}", a.issues());
    let f = scenes::piece_near(&a, x, near_y);
    assert_eq!(a.add_station_as(3, f, x, near_y, len, "South".into(), TEMPLATE_SINGLE, 1, x, near_y), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let net = &a.w.net;
    let south = anchors(&a).into_iter().find(|&n| net.anchor_of(n).unwrap().0 == f).unwrap();
    assert_ne!(net.station_of(s.mid), net.station_of(south));
    assert!(net.station_built(s.mid) && net.station_built(south));
    assert_eq!(net.station_upgrades(s.mid), net.station_upgrades(south));
    let (e, mid) = net.anchor_of(s.mid).unwrap();
    let (lanes, _) = net.lanes_around(e, mid, len as f64);
    assert_eq!(lanes.iter().map(|l| l.piece).collect::<Vec<_>>(), [e, e, e, e, f]);
    assert!(!a.can_join_island(s.mid, south));
}

/// T-5413: a double laid at a wide track spacing still takes an island between its tracks.
#[test]
fn t5413_island_on_wide_spaced_double() {
    for pitch in [10.0, 20.0] {
        let mut a = api();
        a.set_track_spacing(pitch);
        let e = route(&mut a, 2);
        let (x, y, px, py) = beside(&a, e, 0.0);
        assert_eq!(a.add_station_as(3, e, x, y, 200, "M".into(), TEMPLATE_ISLAND, 2, px, py), 0, "{pitch} m: {}", a.issues());
        assert_eq!(a.w.net.node_platforms(anchors(&a)[0]).count(), 2, "{pitch} m: island faces both tracks");
    }
}

/// T-5413: a wide double's spacing does not reach an unrelated single 15 m off its outer track: two stations' tracks, not one.
#[test]
fn t5413_wide_double_keeps_unrelated_single_apart() {
    let mut a = api();
    a.set_track_spacing(20.0);
    let e = route(&mut a, 2);
    a.set_track_spacing(4.0);
    let k = a.w.net.k_at(0.0);
    assert_eq!(a.add_route(&[0.0, 0.0, 0.0, -25.0 * k, 0.0, 0.0, 0.0, 4000.0, -25.0 * k, 0.0], &[], 1, false), 0, "{}", a.issues());
    let f = (0..a.w.net.edge_count() as u32).find(|&g| a.w.net.edge_ok(g) && g != e).unwrap();
    let net = &a.w.net;
    assert_eq!(net.edge_recs[e as usize].pitch_m(), 20.0);
    let (be, bf) = (net.edge_bundle[e as usize], net.edge_bundle[f as usize]);
    assert!(!(be.is_some() && be.id == bf.id), "unrelated pieces: no shared bundle");
    let (run, out) = net.lanes_around(e, net.edge_len[e as usize] / 2.0, 200.0);
    assert_eq!(run.iter().map(|l| l.piece).collect::<Vec<_>>(), [e, e], "both of the double's tracks, not the single");
    assert!(out[1].is_some_and(|o| (o / k + 25.0).abs() < 1.0), "the single is the nearest track past the run: {out:?}");
    let (run, _) = net.lanes_around(f, net.edge_len[f as usize] / 2.0, 200.0);
    assert!(run.iter().all(|l| l.piece == f), "the single alone: {run:?}");
}

/// T-5413: inner tracks deleted from an 8-track piece leave its outer two 28 m apart; the lane gap stops at
/// `TRACK_PITCH_MAX_M` (and slack), so they no longer count as side by side.
#[test]
fn t5413_deleted_inner_tracks_clamp_lane_gap() {
    use crate::track::params::TRACK_PITCH_MAX_M;
    let mut a = api();
    let e = route(&mut a, 8);
    for _ in 0..6 {
        assert_eq!(a.delete_tracks(&[e], &[1]), 0, "{}", a.issues());
    }
    let e = (0..a.w.net.edge_count() as u32).find(|&g| a.w.net.edge_ok(g)).unwrap();
    let net = &a.w.net;
    let pitch = net.edge_recs[e as usize].pitch_m();
    assert!((pitch - 28.0).abs() < 1e-6 && pitch > TRACK_PITCH_MAX_M + 0.5, "outer tracks kept in place: {pitch}");
    let (run, out) = net.lanes_around(e, net.edge_len[e as usize] / 2.0, 200.0);
    assert_eq!(run.len(), 1, "28 m is past the clamped gap: {run:?}");
    assert!(out.iter().filter(|o| o.is_some()).count() == 1, "the other track is the nearest past the run: {out:?}");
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
    let pick = a.station_pick(e, x, y, 200, TEMPLATE_SIDE, 2, px, py);
    assert_eq!(pick[0], -1.0);
    assert_eq!(pick[1], 4.0);
    let state: Vec<f64> = (0..4).map(|i| pick[super::STATION_PICK_HEADER + i * super::STATION_PICK_STRIDE + 5]).collect();
    assert_eq!(state, [0.0, 1.0, 1.0, 0.0], "{pick:?}");
    assert_eq!(a.add_station_as(3, e, x, y, 200, "M".into(), TEMPLATE_SIDE, 2, px, py), 0, "{}", a.issues());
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

    // a single platform on the outer left track joins it (T-5034: the pointer on that track as drawn, 6 m further out for
    // the station's platform beside it)
    let (_, _, qx, qy) = beside(&a, e, 12.0);
    let pick = a.station_pick(e, x, y, 200, TEMPLATE_SINGLE, 2, qx, qy);
    assert_eq!(pick[0], m as f64);
    assert_eq!(a.add_station_as(3, e, x, y, 200, "".into(), TEMPLATE_SINGLE, 2, qx, qy), 0, "{}", a.issues());
    assert_eq!(anchors(&a), [m], "no second station");
    assert_eq!(slots(&a, m, e), [0, 1, 2]);
    assert_ne!(a.add_station_as(3, e, x, y, 200, "".into(), TEMPLATE_SINGLE, 2, qx, qy), 0);
    assert!(a.issues().contains("PlatformsThere"), "{}", a.issues());
    // an island between the right two adds the last
    let (_, _, rx, ry) = beside(&a, e, -4.0);
    assert_eq!(a.add_station_as(3, e, x, y, 200, "".into(), TEMPLATE_ISLAND, 2, rx, ry), 0, "{}", a.issues());
    assert_eq!(slots(&a, m, e), [0, 1, 2, 3]);
    // T-5066: platforms added to a constructed station land as blueprint until Construct
    assert_eq!((a.w.net.platform_tracks(m), a.w.net.station_tracks(m)), (2, 4));
    assert_eq!(a.undo(), 0);
    assert_eq!(a.undo(), 0);
    assert_eq!(slots(&a, m, e), [1, 2], "undone to the pair");
    let _ = one;
}

/// The slots of the piece's tracks `station_pick` gives a new platform (state 1), from the left.
fn picked(pick: &[f64]) -> Vec<usize> {
    (0..pick[1] as usize).filter(|&s| pick[super::STATION_PICK_HEADER + s * super::STATION_PICK_STRIDE + 5] == 1.0).collect()
}

/// T-4774: on 6 tracks the count covers that many side by side, centred on the pointer and kept inside the piece; count 2
/// is T-3963's Side platforms and island exactly; a track in the blueprint is picked like a built one (T-4849); the station's axis two
/// serve their ways and the rest are extras, kept through Construct; a placement over a one-track station adds the
/// window's other tracks and makes it two-way (b6).
#[test]
fn t4774_track_count() {
    use crate::track::params::TRACK_PITCH_M;
    let mut a = api();
    let e = route(&mut a, 2);
    for side in [1, -1, 1, -1] {
        assert_eq!(a.add_track(&[e], side), 0, "{}", a.issues());
    }
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let n = a.w.net.edge_recs[e as usize].recs().len();
    assert_eq!(n, 6);
    // count 2 against T-3963's rule, the pointer swept across the piece (off the slot and gap boundaries)
    for i in 0..60 {
        let left = 15.13 - i as f64 * 0.5;
        let f = (n as f64 - 1.0) / 2.0 - left / TRACK_PITCH_M;
        let (x, y, px, py) = beside(&a, e, left);
        let under = (f.round().max(0.0) as usize).min(n - 1);
        let j = if under == 0 { 1 } else if under == n - 1 || f < under as f64 { under - 1 } else { under + 1 };
        let g = (f.floor().max(0.0) as usize).min(n - 2);
        for (t, want) in [(TEMPLATE_SIDE, vec![under.min(j), under.max(j)]), (TEMPLATE_ISLAND, vec![g, g + 1])] {
            assert_eq!(picked(&a.station_pick(e, x, y, 200, t, 2, px, py)), want, "template {t}, pointer {left} m left");
        }
    }
    // just right of slot 2's middle: 4 is slots 1-4, 3 is 1-3, 16 every track; a pointer off the piece keeps the window on it
    let (x, y, px, py) = beside(&a, e, 2.0 - 0.8);
    assert_eq!(picked(&a.station_pick(e, x, y, 200, TEMPLATE_SIDE, 4, px, py)), [1, 2, 3, 4]);
    assert_eq!(picked(&a.station_pick(e, x, y, 200, TEMPLATE_ISLAND, 3, px, py)), [1, 2, 3]);
    assert_eq!(picked(&a.station_pick(e, x, y, 200, TEMPLATE_SIDE, 16, px, py)), [0, 1, 2, 3, 4, 5]);
    assert_eq!(picked(&a.station_pick(e, x, y, 200, TEMPLATE_SINGLE, 4, px, py)), [2], "Single platform takes no count");
    let (_, _, ox, oy) = beside(&a, e, 30.0);
    assert_eq!(picked(&a.station_pick(e, x, y, 200, TEMPLATE_SIDE, 4, ox, oy)), [0, 1, 2, 3]);

    // a station on 4: platforms stored flat per track serving both ways, all kept through Construct
    let mut b = api();
    assert!(b.load(&bytes(&a)));
    assert_eq!(b.add_station_as(3, e, x, y, 200, "M".into(), TEMPLATE_SIDE, 4, px, py), 0, "{}", b.issues());
    let m = anchors(&b)[0];
    assert_eq!(slots(&b, m, e), [1, 2, 3, 4]);
    let d = b.w.net.station_data(m).unwrap();
    assert_eq!((d.one, d.at.len()), (0, 4));
    let (ways, recs) = (b.w.net.slot_ways(e), b.w.net.edge_recs[e as usize].recs().to_vec());
    let along = crate::track::net::one_for_travel(geom::pos_at(b.w.net.edge_pieces(e), b.w.net.anchor_of(m).unwrap().1).2);
    for k in 0..2 {
        let need = Network::platform_way(along, k);
        assert!(
            d.at.iter().any(|p| matches!(p, PlatformAt::On { key, .. } if recs.iter().position(|r| r.key == *key).is_some_and(|s| ways[s] & need != 0))),
            "way {k} served among {ways:?}"
        );
    }
    let (_, mid) = b.w.net.anchor_of(m).unwrap();
    assert!(b.w.net.anchor_followed(e, crate::track::net::Where::Mid(mid), 0, &d.at, true).is_none(), "settled");
    assert_eq!(b.construct_all(), 0, "{}", b.issues());
    assert_eq!(slots(&b, m, e), [1, 2, 3, 4], "kept at Construct");

    // a seventh track in the blueprint is picked like a built one (T-4849): the pointer over it picks it, with its
    // neighbour for Side platforms, and the platform stays through another edit and Construct
    let mut c = api();
    assert!(c.load(&bytes(&a)));
    assert_eq!(c.add_track(&[e], 1), 0, "{}", c.issues());
    let recs = c.w.net.edge_recs[e as usize].recs();
    let planned: Vec<usize> = (0..recs.len()).filter(|&s| recs[s].planned).collect();
    assert!(planned == [0] || planned == [6], "an outer track in the blueprint: {planned:?}");
    // the built tracks from the one beside it inward
    let p = planned[0];
    let inward = |k: usize| if p == 0 { k + 1 } else { p - 1 - k };
    let sorted = |mut v: Vec<usize>| {
        v.sort();
        v
    };
    let (x, y, px, py) = beside(&c, e, c.w.net.edge_recs[e as usize].slot_off_m(p));
    assert_eq!(picked(&c.station_pick(e, x, y, 200, TEMPLATE_SIDE, 2, px, py)), sorted(vec![p, inward(0)]));
    assert_eq!(picked(&c.station_pick(e, x, y, 200, TEMPLATE_SIDE, 3, px, py)), sorted(vec![p, inward(0), inward(1)]));
    assert_eq!(picked(&c.station_pick(e, x, y, 200, TEMPLATE_SINGLE, 2, px, py)), [p]);
    assert_eq!(c.add_station_as(3, e, x, y, 200, "M".into(), TEMPLATE_SIDE, 2, px, py), 0, "{}", c.issues());
    let m = anchors(&c)[0];
    let keys = |c: &TrackApi| -> Vec<u8> { c.w.net.station_data(m).unwrap().at.all().map(|&PlatformAt::On { key, .. }| key).collect() };
    let placed = keys(&c);
    let planned_key = c.w.net.edge_recs[e as usize].recs()[p].key;
    assert!(placed.len() == 2 && placed.contains(&planned_key), "a platform on the blueprint track: {placed:?}");
    assert_eq!((c.w.net.platform_tracks_now(m), c.w.net.station_tracks(m)), (1, 2), "the blueprint track's platform is charged at Construct");
    // another track in the blueprint laid again: the platforms stay where they are
    assert_eq!(c.add_track(&[e], if p == 0 { -1 } else { 1 }), 0, "{}", c.issues());
    assert_eq!(keys(&c), placed, "kept through another edit");
    assert_eq!(c.construct_all(), 0, "{}", c.issues());
    assert_eq!(keys(&c), placed, "kept at Construct");
    assert_eq!(c.w.net.platform_tracks_now(m), 2);

    // a one-track station on a double, the piece then made 4 tracks: Side platforms over it with count 3 add the two
    // beside it, its platform staying in its place, and the station is two-way
    let mut s = api();
    let e = route(&mut s, 2);
    let (x, y, px, py) = beside(&s, e, 2.0);
    assert_eq!(s.add_station_as(3, e, x, y, 200, "M".into(), TEMPLATE_SINGLE, 2, px, py), 0, "{}", s.issues());
    let m = anchors(&s)[0];
    let one = s.w.net.station_data(m).unwrap();
    assert_ne!(one.one, 0, "a one-track station");
    for side in [1, -1] {
        assert_eq!(s.add_track(&[e], side), 0, "{}", s.issues());
    }
    assert_eq!(s.construct_all(), 0, "{}", s.issues());
    let one = s.w.net.station_data(m).unwrap();
    assert_ne!(one.one, 0, "still one-track on 4");
    let kept = one.at[0];
    let had = slots(&s, m, e);
    assert_eq!(had.len(), 1);
    let (x, y, _, _) = beside(&s, e, 0.0);
    let (_, _, px, py) = beside(&s, e, (1.5 - had[0] as f64) * TRACK_PITCH_M + 0.3);
    let pick = s.station_pick(e, x, y, 200, TEMPLATE_SIDE, 3, px, py);
    assert_eq!(pick[0], m as f64, "joins the station");
    assert_eq!(pick[2 + had[0] * 7 + 5], 2.0, "the track it has");
    assert_eq!(picked(&pick).len(), 2, "{pick:?}");
    assert_eq!(s.add_station_as(3, e, x, y, 200, "".into(), TEMPLATE_SIDE, 3, px, py), 0, "{}", s.issues());
    let d = s.w.net.station_data(m).unwrap();
    assert_eq!(anchors(&s), [m], "no second station");
    assert_eq!(d.one, 0, "two-way now");
    assert_eq!(d.at[0], kept, "its platform in its place");
    assert_eq!(slots(&s, m, e).len(), 3);
    assert_eq!(s.undo(), 0);
    assert_eq!(s.w.net.station_data(m).unwrap().one, one.one, "undone");
}

#[test]
fn t5163_preview_station_pick_matches_preview_and_station_pick() {
    let mut a = api();
    let e4 = route(&mut a, 4);
    let k = a.w.net.k_at(0.0);
    let p2: Vec<f64> = [0.0, 0.0, 0.0, 14.0 * k, 0.0, 0.0, 0.0, 4000.0, 14.0 * k, 0.0].to_vec();
    assert_eq!(a.add_route(&p2, &[], 2, false), 0, "{}", a.issues());
    // Check single-piece (side, island, single) and across-pieces (4+2 bundle) previews match bit-for-bit.
    for &(tpl, count, left) in &[
        (TEMPLATE_SIDE, 2u8, 4.0),
        (TEMPLATE_ISLAND, 2, 0.0),
        (TEMPLATE_ISLAND, 4, 0.0),
        (TEMPLATE_SINGLE, 1, -6.0),
        (TEMPLATE_SIDE, 4, 8.0),
        (TEMPLATE_ISLAND, 4, 8.0),
    ] {
        let (x, y, px, py) = beside(&a, e4, left);
        let r = a.preview_station_as(2, e4, x, y, 200, tpl, count, px, py);
        let want_pick = if r == 0 { a.station_pick(e4, x, y, 200, tpl, count, px, py) } else { vec![] };
        let got = a.preview_station_pick(e4, x, y, 200, tpl, count, px, py);
        assert_eq!(r == 0, !got.is_empty() && got[0] == 1.0, "tpl={tpl} count={count} left={left}");
        if r == 0 {
            assert_eq!(got.len() - 1, want_pick.len(), "tpl={tpl} count={count} left={left}");
            for (i, (g, w)) in got[1..].iter().zip(&want_pick).enumerate() {
                assert!((g - w).abs() < 1e-9, "idx={i} tpl={tpl} count={count} left={left}: got={g} want={w}");
            }
        }
    }
    // The end platform overlaps this station, so the refused ghost still needs its pick rows.
    assert_eq!(a.add_station(3, e4, 250.0, 0.0, 200, "Existing".into()), 0, "{}", a.issues());
    let r = a.preview_station_as(2, e4, 10.0, 0.0, 200, TEMPLATE_SIDE, 2, 10.0, 0.0);
    assert_ne!(r, 0);
    let want_issues = a.issue_kinds();
    let got = a.preview_station_pick(e4, 10.0, 0.0, 200, TEMPLATE_SIDE, 2, 10.0, 0.0);
    assert!(!got.is_empty() && got[0] == 0.0);
    assert_eq!(got.len(), 1 + super::STATION_PICK_HEADER + 4 * super::STATION_PICK_STRIDE);
    assert_eq!(a.issue_kinds(), want_issues);
}

/// T-5062: `TEMPLATE_SINGLE` uses the same spread-aware `lanes_around` + `lane_window` (`count = 1`) path as
/// multi-track templates, picking across parallel pieces; parallel single-track pieces also accept Island while
/// standalone single track keeps `IslandHere` refusal and two-way passing loops.
#[test]
fn t5062_single_template_across_parallel_pieces() {
    use crate::track::net::{FACE_LEFT, FACE_RIGHT, FACE_SIDES};

    // 1. Two parallel 2-track pieces: local along y = 0 (+2, -2), express along y = +8 m (+10, +6).
    let mut a = api();
    let local = route(&mut a, 2);
    let k = a.w.net.k_at(0.0);
    assert_eq!(a.add_route(&[0.0, 0.0, 0.0, 8.0 * k, 0.0, 0.0, 0.0, 4000.0, 8.0 * k, 0.0], &[], 2, false), 0, "{}", a.issues());
    let express = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && e != local).unwrap();

    // Hovering `local` with pointer over `express` slot 1 (+6 m, slightly left at +6.5 m -> FACE_LEFT):
    let (x, y, px, py) = beside(&a, local, 6.5);
    let pick = a.station_pick(local, x, y, 200, TEMPLATE_SINGLE, 1, px, py);
    assert_eq!(pick[1], 4.0, "across-pieces single pick returns all 4 parallel lanes");
    assert_eq!(picked(&pick), vec![1], "picks express slot 1 (lane 1 of 4)");
    let psp = a.preview_station_pick(local, x, y, 200, TEMPLATE_SINGLE, 1, px, py);
    assert_eq!(psp.len(), 1 + pick.len());
    for (g, w) in psp[1..].iter().zip(&pick) {
        assert!((g - w).abs() < 1e-9, "preview_station_pick matches station_pick: {g} vs {w}");
    }
    assert_eq!(a.add_station_as(3, local, x, y, 200, "S".into(), TEMPLATE_SINGLE, 1, px, py), 0, "{}", a.issues());
    let m = anchors(&a)[0];
    assert_eq!(a.w.net.anchor_of(m).unwrap().0, express, "placed on parallel piece express");
    assert_eq!(slots(&a, m, express), vec![1], "placed on express slot 1");
    let PlatformAt::On { face, .. } = a.w.net.station_data(m).unwrap().at[0];
    assert_eq!(face & FACE_SIDES, FACE_LEFT, "pointer left of track -> FACE_LEFT");

    // Hovering `local` with pointer over `local` slot 1 (-2.5 m -> FACE_RIGHT) stays on `local`:
    assert_eq!(a.undo(), 0);
    let (x, y, px, py) = beside(&a, local, -2.5);
    let pick = a.station_pick(local, x, y, 200, TEMPLATE_SINGLE, 1, px, py);
    assert_eq!(pick[1], 2.0, "wholly on local -> 2 rows");
    assert_eq!(picked(&pick), vec![1]);
    assert_eq!(a.add_station_as(3, local, x, y, 200, "L".into(), TEMPLATE_SINGLE, 1, px, py), 0, "{}", a.issues());
    let m = anchors(&a)[0];
    assert_eq!(a.w.net.anchor_of(m).unwrap().0, local);
    assert_eq!(slots(&a, m, local), vec![1]);
    let PlatformAt::On { face, .. } = a.w.net.station_data(m).unwrap().at[0];
    assert_eq!(face & FACE_SIDES, FACE_RIGHT, "pointer right of track -> FACE_RIGHT");

    // 2. Two parallel 1-track pieces (s0 at y = 0, s1 at y = +6 m): Single picks across, Island succeeds across both.
    let mut b = api();
    let s0 = route(&mut b, 1);
    let k = b.w.net.k_at(0.0);
    assert_eq!(b.add_route(&[0.0, 0.0, 0.0, 6.0 * k, 0.0, 0.0, 0.0, 4000.0, 6.0 * k, 0.0], &[], 1, false), 0, "{}", b.issues());
    let s1 = (0..b.w.net.edge_count() as u32).find(|&e| b.w.net.edge_ok(e) && e != s0).unwrap();
    let (x, y, px, py) = beside(&b, s0, 6.0);
    assert_eq!(b.add_station_as(3, s0, x, y, 200, "P1".into(), TEMPLATE_SINGLE, 1, px, py), 0, "{}", b.issues());
    assert_eq!(b.w.net.anchor_of(anchors(&b)[0]).unwrap().0, s1, "Single hovering s0 with pointer on s1 places on s1");
    assert_eq!(b.undo(), 0);
    let (x, y, px, py) = beside(&b, s0, 3.0);
    assert_eq!(b.add_station_as(3, s0, x, y, 200, "Isl".into(), TEMPLATE_ISLAND, 2, px, py), 0, "{}", b.issues());
    let ms = anchors(&b);
    assert_eq!(ms.len(), 2, "Island across parallel single-track pieces places an anchor on each");
    assert_eq!(b.w.net.station_of(ms[0]), b.w.net.station_of(ms[1]), "one station");

    // 3. Standalone 1-track piece (`lanes.len() == 1`): Island still refuses `IslandHere`, Side builds passing loop.
    let mut c = api();
    let e1 = route(&mut c, 1);
    let (x, y, px, py) = beside(&c, e1, 0.0);
    assert_ne!(c.add_station_as(3, e1, x, y, 200, "No".into(), TEMPLATE_ISLAND, 2, px, py), 0);
    assert!(c.issues().contains("IslandHere"), "{}", c.issues());
    assert_eq!(c.add_station_as(3, e1, x, y, 200, "Loop".into(), TEMPLATE_SIDE, 2, px, py), 0, "{}", c.issues());
    let lm = anchors(&c)[0];
    assert_eq!(c.w.net.node_platforms(lm).count(), 2, "two-way single track Side builds passing loop");
    assert_eq!(c.w.net.edge_recs[c.w.net.anchor_of(lm).unwrap().0 as usize].n(), 2, "passing loop doubled");
}

/// T-5186: placing a 2-track Island station on a 4-track bundle (W,W,E,E) follows cursor hover:
/// hovering the left/north side places the island between slots 0 and 1, hovering the middle places it between
/// slots 1 and 2, and hovering the right/south side places it between slots 2 and 3.
#[test]
fn t5186_two_track_island_on_4_track_follows_hover() {
    use crate::track::net::{FACE_LEFT, FACE_RIGHT, FACE_SIDES};
    for (label, left_m, want) in [("north side", 4.0, vec![0usize, 1]), ("middle", 0.0, vec![1, 2]), ("south side", -4.0, vec![2, 3])] {
        let mut a = api();
        let e = route(&mut a, 4);
        let (x, y, px, py) = beside(&a, e, left_m);
        let pick = a.station_pick(e, x, y, 200, TEMPLATE_ISLAND, 2, px, py);
        assert_eq!(picked(&pick), want, "{label}: preview picks {want:?}");
        assert_eq!(a.add_station_as(3, e, x, y, 200, label.into(), TEMPLATE_ISLAND, 2, px, py), 0, "{label}: {}", a.issues());
        let m = anchors(&a)[0];
        assert_eq!(slots(&a, m, e), want, "{label}: placed on {want:?}");
        let faces: Vec<u16> = a
            .w
            .net
            .station_data(m)
            .unwrap()
            .at
            .all()
            .map(|&PlatformAt::On { face, .. }| face & FACE_SIDES)
            .collect();
        assert_eq!(faces, vec![FACE_RIGHT, FACE_LEFT], "{label}: island faces inward between the 2 tracks");
    }
}

/// T-5254: on 3+ track bundles (single piece or parallel pieces), `TEMPLATE_SINGLE` on an outer track always faces
/// outward so it places without spreading (including on short pieces with no room for an S), while inner tracks and
/// 2-track bundles keep pointer-side facing.
#[test]
fn t5254_outer_single_platform_on_wider_bundles_avoids_spread() {
    use crate::track::net::{FACE_LEFT, FACE_RIGHT, FACE_SIDES};

    // 1. 3-track and 4-track pieces: clicking slightly inside, on, or outside either outer track faces outward with no spread.
    for (tracks, left_cases, right_cases) in [
        (3u8, vec![3.0, 4.0, 5.0], vec![-3.0, -4.0, -5.0]),
        (4u8, vec![5.0, 6.0, 7.0], vec![-5.0, -6.0, -7.0]),
    ] {
        for (side_label, want_slot, want_face, offsets) in [
            ("outer left", 0usize, FACE_LEFT, left_cases),
            ("outer right", tracks as usize - 1, FACE_RIGHT, right_cases),
        ] {
            for left_m in offsets {
                let mut a = api();
                let e = route(&mut a, tracks);
                let (x, y, px, py) = beside(&a, e, left_m);
                assert_eq!(a.add_station_as(3, e, x, y, 200, "S".into(), TEMPLATE_SINGLE, 1, px, py), 0, "{tracks}t {side_label} ({left_m}m): {}", a.issues());
                let m = anchors(&a)[0];
                assert_eq!(slots(&a, m, e), vec![want_slot], "{tracks}t {side_label} ({left_m}m)");
                let PlatformAt::On { face, .. } = a.w.net.station_data(m).unwrap().at[0];
                assert_eq!(face & FACE_SIDES, want_face, "{tracks}t {side_label} ({left_m}m): outward face");
                assert!(a.w.net.station_spread(m).unwrap().is_empty(), "{tracks}t {side_label} ({left_m}m): no spread");
            }
        }
    }

    // 2. Short 4-track piece beside another station (20 m between platforms): outer single
    //    platforms succeed even when hovering slightly inside the outer tracks, and both outer tracks can join one
    //    station without spreading, while an inner track still needs room to spread and refuses with NoRoomToSpread.
    let mut s = api();
    assert_eq!(s.add_route(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 240.0, 0.0, 0.0], &[], 4, false), 0, "{}", s.issues());
    let es = (0..s.w.net.edge_count() as u32).find(|&e| s.w.net.edge_ok(e)).unwrap();
    let na = s.w.net.edge_a[es as usize];
    assert_eq!(s.add_route(&[1.0, na as f64, 0.0, 0.0, 0.0, 0.0, 0.0, -400.0, 0.0, 0.0], &[], 4, false), 0, "{}", s.issues());
    let west = s.route_pieces[0];
    for y in [-6.0, 6.0] {
        assert_eq!(s.add_station_as(3, west, -100.0, 0.0, 200, "West".into(), TEMPLATE_SINGLE, 1, -100.0, y), 0, "{}", s.issues());
    }
    let (x, y, px_in, py_in) = beside(&s, es, 1.5);
    assert_ne!(s.add_station_as(3, es, x, y, 200, "In".into(), TEMPLATE_SINGLE, 1, px_in, py_in), 0);
    assert!(s.issues().contains("NoRoomToSpread"), "inner track on short 4t needs spread: {}", s.issues());
    let (_, _, px_l, py_l) = beside(&s, es, 5.0);
    assert_eq!(s.add_station_as(3, es, x, y, 200, "Out".into(), TEMPLATE_SINGLE, 1, px_l, py_l), 0, "outer left on short 4t: {}", s.issues());
    let (_, _, px_r, py_r) = beside(&s, es, -5.0);
    assert_eq!(s.add_station_as(3, es, x, y, 200, "Out".into(), TEMPLATE_SINGLE, 1, px_r, py_r), 0, "outer right joins on short 4t: {}", s.issues());
    let m = s.last_stations()[0];
    assert_eq!(slots(&s, m, es), vec![0, 3], "outer local station on both outer tracks");
    assert!(s.w.net.station_spread(m).unwrap().is_empty(), "no spread for outer local station");

    // 3. Parallel 2-track pieces forming a 4-track bundle (second piece reversed / turned = true):
    //    hovering slightly inside the bundle's outer left track still faces outward in the bundle frame with no spread.
    let mut p = api();
    let local = route(&mut p, 2);
    let k = p.w.net.k_at(0.0);
    assert_eq!(p.add_route(&[0.0, 0.0, 4000.0, 8.0 * k, 0.0, 0.0, 0.0, 0.0, 8.0 * k, 0.0], &[], 2, false), 0, "{}", p.issues());
    let express = (0..p.w.net.edge_count() as u32).find(|&e| p.w.net.edge_ok(e) && e != local).unwrap();
    // Express sits at +10 m and +6 m; hovering +9.0 m (slightly inside the +10 m outer track) picks express's outer track facing outward.
    let (x, y, px, py) = beside(&p, local, 9.0);
    assert_eq!(p.add_station_as(3, local, x, y, 200, "Par".into(), TEMPLATE_SINGLE, 1, px, py), 0, "{}", p.issues());
    let mp = anchors(&p)[0];
    assert_eq!(p.w.net.anchor_of(mp).unwrap().0, express);
    let PlatformAt::On { face, .. } = p.w.net.station_data(mp).unwrap().at[0];
    // express runs east-to-west (turned), so outward left of local is FACE_RIGHT in express's own frame.
    assert_eq!(face & FACE_SIDES, FACE_RIGHT, "outward face on reversed parallel outer piece");
    assert!(p.w.net.station_spread(mp).unwrap().is_empty(), "no spread on outer parallel track");
}

/// T-6316: `TEMPLATE_OUTER` on 4 tracks gives the same station record as two Single clicks on slots 0 and 3,
/// with no moved track; on 3, 5 and 6 tracks it puts platforms on the first and last covered tracks only.
#[test]
fn t6316_outer_template_on_wide_track() {
    use crate::track::net::{FACE_LEFT, FACE_RIGHT, FACE_SIDES};

    // 1. Two Single clicks on slot 0 and slot 3 vs one Outer click on 4 tracks.
    let mut two_clicks = api();
    let e2 = route(&mut two_clicks, 4);
    let (x, y, px_l, py_l) = beside(&two_clicks, e2, 6.0);
    let (_, _, px_r, py_r) = beside(&two_clicks, e2, -6.0);
    assert_eq!(two_clicks.add_station_as(3, e2, x, y, 200, "S".into(), TEMPLATE_SINGLE, 1, px_l, py_l), 0, "{}", two_clicks.issues());
    assert_eq!(two_clicks.add_station_as(3, e2, x, y, 200, "S".into(), TEMPLATE_SINGLE, 1, px_r, py_r), 0, "{}", two_clicks.issues());
    let m2 = anchors(&two_clicks);
    assert_eq!(m2.len(), 1, "two Single clicks join into one station");
    assert_eq!(slots(&two_clicks, m2[0], e2), vec![0, 3]);
    assert!(two_clicks.w.net.station_spread(m2[0]).unwrap().is_empty(), "two Single clicks move no track");

    let mut outer = api();
    let eo = route(&mut outer, 4);
    let (xo, yo, pxo, pyo) = beside(&outer, eo, 0.0);
    assert_eq!(outer.add_station_as(3, eo, xo, yo, 200, "S".into(), TEMPLATE_OUTER, 4, pxo, pyo), 0, "{}", outer.issues());
    let mo = anchors(&outer);
    assert_eq!(mo.len(), 1);
    assert_eq!(slots(&outer, mo[0], eo), vec![0, 3]);
    assert_eq!(outer.w.net.station_data(mo[0]).unwrap().at, two_clicks.w.net.station_data(m2[0]).unwrap().at, "Outer matches two Single clicks");
    assert!(outer.w.net.station_spread(mo[0]).unwrap().is_empty(), "Outer moves no track");

    // 2. On 3, 5 and 6 tracks: first and last of the covered tracks, facing outward.
    for (tracks, count, left_m, want) in [
        (3u8, 3u8, 0.0, vec![0usize, 2]),
        (5, 5, 0.0, vec![0, 4]),
        (6, 6, 0.0, vec![0, 5]),
        (6, 4, 1.2, vec![1, 4]),
    ] {
        let mut a = api();
        let e = route(&mut a, tracks);
        let (x, y, px, py) = beside(&a, e, left_m);
        let pick = a.station_pick(e, x, y, 200, TEMPLATE_OUTER, count, px, py);
        assert_eq!(picked(&pick), want, "{tracks}t count {count}: preview picks {want:?}");
        assert_eq!(a.add_station_as(3, e, x, y, 200, "M".into(), TEMPLATE_OUTER, count, px, py), 0, "{tracks}t count {count}: {}", a.issues());
        let m = anchors(&a)[0];
        assert_eq!(slots(&a, m, e), want, "{tracks}t count {count}: placed on {want:?}");
        let faces: Vec<u16> = a.w.net.station_data(m).unwrap().at.all().map(|&PlatformAt::On { face, .. }| face & FACE_SIDES).collect();
        assert_eq!(faces, vec![FACE_LEFT, FACE_RIGHT], "{tracks}t count {count}: outward faces");
    }
}

/// T-6316: on 1 track (two-way or one-way), `TEMPLATE_OUTER` places exactly what `TEMPLATE_SIDE` places, ghost and price included.
#[test]
fn t6316_outer_on_one_track_matches_side() {
    for one_way in [false, true] {
        let mut side = api();
        let es = route(&mut side, 1);
        let mut outer = api();
        let eo = route(&mut outer, 1);
        if one_way {
            assert_eq!(side.set_edge_oneway(es, 1), 0, "{}", side.issues());
            assert_eq!(outer.set_edge_oneway(eo, 1), 0, "{}", outer.issues());
        }
        let (x, y, px, py) = beside(&side, es, 0.0);
        assert_eq!(
            outer.station_pick(eo, x, y, 200, TEMPLATE_OUTER, 4, px, py),
            side.station_pick(es, x, y, 200, TEMPLATE_SIDE, 2, px, py),
            "1t one_way={one_way}: ghost pick matches Side"
        );
        assert_eq!(side.preview_station_as(3, es, x, y, 200, TEMPLATE_SIDE, 2, px, py), 0, "{}", side.issues());
        assert_eq!(outer.preview_station_as(3, eo, x, y, 200, TEMPLATE_OUTER, 4, px, py), 0, "{}", outer.issues());
        assert!((outer.station_cost() - side.station_cost()).abs() < 1e-9, "1t one_way={one_way}: quote matches Side");
        assert_eq!(side.add_station_as(3, es, x, y, 200, "M".into(), TEMPLATE_SIDE, 2, px, py), 0, "{}", side.issues());
        assert_eq!(outer.add_station_as(3, eo, x, y, 200, "M".into(), TEMPLATE_OUTER, 4, px, py), 0, "{}", outer.issues());
        assert_eq!(outer.w.net.station_data(anchors(&outer)[0]).unwrap().at, side.w.net.station_data(anchors(&side)[0]).unwrap().at, "1t one_way={one_way}: placed record matches Side");
        assert!((outer.blueprint_cost() - side.blueprint_cost()).abs() < 1e-9, "1t one_way={one_way}: blueprint cost matches Side");
    }
}

/// T-6316: on 2 tracks, `TEMPLATE_OUTER` places exactly what `TEMPLATE_SIDE` places, ghost and price included.
#[test]
fn t6316_outer_on_two_tracks_matches_side() {
    let mut side = api();
    let es = route(&mut side, 2);
    let mut outer = api();
    let eo = route(&mut outer, 2);
    let (x, y, px, py) = beside(&side, es, 0.0);
    assert_eq!(
        outer.station_pick(eo, x, y, 200, TEMPLATE_OUTER, 4, px, py),
        side.station_pick(es, x, y, 200, TEMPLATE_SIDE, 2, px, py),
        "2t: ghost pick matches Side"
    );
    assert_eq!(side.preview_station_as(3, es, x, y, 200, TEMPLATE_SIDE, 2, px, py), 0, "{}", side.issues());
    assert_eq!(outer.preview_station_as(3, eo, x, y, 200, TEMPLATE_OUTER, 4, px, py), 0, "{}", outer.issues());
    assert!((outer.station_cost() - side.station_cost()).abs() < 1e-9, "2t: quote matches Side");
    assert_eq!(side.add_station_as(3, es, x, y, 200, "M".into(), TEMPLATE_SIDE, 2, px, py), 0, "{}", side.issues());
    assert_eq!(outer.add_station_as(3, eo, x, y, 200, "M".into(), TEMPLATE_OUTER, 4, px, py), 0, "{}", outer.issues());
    assert_eq!(outer.w.net.station_data(anchors(&outer)[0]).unwrap().at, side.w.net.station_data(anchors(&side)[0]).unwrap().at, "2t: placed record matches Side");
    assert!((outer.blueprint_cost() - side.blueprint_cost()).abs() < 1e-9, "2t: blueprint cost matches Side");
}

/// T-6316: `TEMPLATE_OUTER` across two parallel doubles places one station with one platform on each piece on the far
/// tracks; across three parallel pieces, the bare middle piece gets no empty station.
#[test]
fn t6316_outer_across_parallel_pieces() {
    use crate::track::net::{FACE_LEFT, FACE_RIGHT, FACE_SIDES};

    // 1. Old two-pair quad (as `t3982_layout_across_pieces`)
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_cash(1e9);
    a.old_quads = true;
    a.set_route_tangent(true);
    let ends = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4000.0, 0.0, 0.0];
    assert_eq!(a.add_route(&ends, &[], 4, false), 0, "{}", a.issues());
    let k = a.w.net.k_at(0.0);
    let e = (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e)).min_by(|&p, &q| a.w.net.project(p, 2000.0, 0.0).1.total_cmp(&a.w.net.project(q, 2000.0, 0.0).1)).unwrap();
    assert_eq!(a.add_station_as(3, e, 2000.0, 0.0, 200, "A".into(), TEMPLATE_OUTER, 4, 2000.0, 4.0 * k), 0, "{}", a.issues());
    let ms = anchors(&a);
    assert_eq!(ms.len(), 2, "one anchor on each double");
    assert_eq!(a.w.net.station_of(ms[0]), a.w.net.station_of(ms[1]), "one station across both pieces");
    for &m in &ms {
        let (pe, _) = a.w.net.anchor_of(m).unwrap();
        let s = slots(&a, m, pe);
        assert_eq!(s.len(), 1, "one outer platform on piece {pe}");
        let PlatformAt::On { face, .. } = a.w.net.station_data(m).unwrap().at[0];
        let want_face = if s[0] == 0 { FACE_LEFT } else { FACE_RIGHT };
        assert_eq!(face & FACE_SIDES, want_face, "outer platform faces outward on piece {pe}");
    }

    // 2. Three parallel single-track pieces: middle piece gets no anchor/empty station.
    let mut b = api();
    let e0 = route(&mut b, 1);
    let kb = b.w.net.k_at(0.0);
    assert_eq!(b.add_route(&[0.0, 0.0, 0.0, 4.0 * kb, 0.0, 0.0, 0.0, 4000.0, 4.0 * kb, 0.0], &[], 1, false), 0, "{}", b.issues());
    assert_eq!(b.add_route(&[0.0, 0.0, 0.0, 8.0 * kb, 0.0, 0.0, 0.0, 4000.0, 8.0 * kb, 0.0], &[], 1, false), 0, "{}", b.issues());
    let mut live: Vec<u32> = (0..b.w.net.edge_count() as u32).filter(|&g| b.w.net.edge_ok(g)).collect();
    live.sort();
    let e_mid = live[1];
    let (x, y, px, py) = beside(&b, e0, 4.0);
    assert_eq!(b.add_station_as(3, e0, x, y, 200, "P".into(), TEMPLATE_OUTER, 3, px, py), 0, "{}", b.issues());
    let mb = anchors(&b);
    assert_eq!(mb.len(), 2, "only outer two pieces get anchors");
    assert!(mb.iter().all(|&m| b.w.net.anchor_of(m).unwrap().0 != e_mid), "bare middle piece gets no empty station");
}

/// T-6316: placed over built 4-track, `TEMPLATE_OUTER` quotes and charges for two platform tracks and moves no track.
#[test]
fn t6316_outer_over_built_track_cost_and_no_spread() {
    use crate::track::cost::station_cost;
    use crate::track::lv::Lv;

    let mut a = api();
    let e = route(&mut a, 4);
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let (x, y, px, py) = beside(&a, e, 0.0);
    assert_eq!(a.preview_station_as(3, e, x, y, 200, TEMPLATE_OUTER, 4, px, py), 0, "{}", a.issues());
    let quoted = a.station_cost();
    let two_track_price = station_cost(Lv::GROUND, 200, 2, false);
    assert!((quoted - two_track_price).abs() < 1e-6, "quote {quoted} != two-track station price {two_track_price}");
    let before = a.blueprint_cost();
    assert_eq!(a.add_station_as(3, e, x, y, 200, "M".into(), TEMPLATE_OUTER, 4, px, py), 0, "{}", a.issues());
    let charged = a.blueprint_cost() - before;
    assert!((quoted - charged).abs() < 1e-6, "quote {quoted} != charge {charged}");
    let m = anchors(&a)[0];
    assert!(a.w.net.station_spread(m).unwrap().is_empty(), "no track moves");
}

/// T-6316: on `four_track()`, an Outer station at a middle stop lets a line on the outer tracks stop while Express on
/// the inner tracks passes through.
#[test]
fn t6316_outer_station_lines_stop_outer_and_pass_inner() {
    use crate::track::net::{path_edge, path_key};

    let mut s = crate::track::wasm::test_util::scenes::four_track();
    let (_, y, _, py) = beside(&s.a, s.main, 0.0);
    // Place an Outer station between A (x=500) and B (x=2000) at x=1250
    let k = s.a.w.net.k_at(0.0);
    let mx = 1250.0 * k;
    assert_eq!(s.a.add_station_as(3, s.main, mx, y, 120, "Mid".into(), TEMPLATE_OUTER, 4, mx, py), 0, "{}", s.a.issues());
    let st_m = s.a.last_stations()[0];
    assert_eq!(slots(&s.a, st_m, s.main), vec![0, 3]);
    assert_eq!(s.a.construct_all(), 0, "{}", s.a.issues());
    assert_eq!(s.a.set_line_with_trains(s.local, &[s.st_a, st_m, s.st_b, s.st_c], 4, 2, 1, 30.0, 180.0, 0, 0x1f77b4, "Local".into()), 0, "{}", s.a.issues());
    // Put Express onto the inner tracks (slot 2 eastbound at C, slot 1 westbound at A) if not already on them.
    let inner_e = s.a.w.net.edge_recs[s.main as usize].recs()[2].key;
    let inner_w = s.a.w.net.edge_recs[s.main as usize].recs()[1].key;
    let last_fwd = *s.a.w.net.line_path(s.express).last().unwrap();
    if path_key(last_fwd) != inner_e {
        let side_c = s.a.w.net.arrive_side(last_fwd).unwrap() as u32;
        assert_eq!(s.a.platform_stop(s.express, s.st_c, side_c, inner_e as u32), 0, "{}", s.a.issues());
    }
    let last_back = *s.a.w.net.back_run(s.express).unwrap().1.last().unwrap();
    if path_key(last_back) != inner_w {
        let side_a = s.a.w.net.arrive_side(last_back).unwrap() as u32;
        assert_eq!(s.a.platform_stop(s.express, s.st_a, side_a, inner_w as u32), 0, "{}", s.a.issues());
    }
    assert!(s.a.issues().is_empty(), "{}", s.a.issues());
    // Local stops at st_m on outer tracks (0, 3); Express runs [A, C] passing st_m on inner tracks (1, 2).
    let net = &s.a.w.net;
    assert_eq!(net.line_stops(s.local), &[s.st_a, st_m, s.st_b, s.st_c]);
    assert_eq!(net.line_stops(s.express), &[s.st_a, s.st_c]);
    let recs = net.edge_recs[s.main as usize].recs();
    let local_slots: Vec<usize> = net
        .line_path(s.local)
        .iter()
        .filter(|&&p| path_edge(p) == s.main)
        .filter_map(|&p| recs.iter().position(|rc| rc.key == path_key(p)))
        .collect();
    assert!(!local_slots.is_empty() && local_slots.iter().all(|&sl| sl == 0 || sl == 3), "Local uses outer tracks, got {local_slots:?}");
    let express_slots: Vec<usize> = net
        .line_path(s.express)
        .iter()
        .filter(|&&p| path_edge(p) == s.main)
        .filter_map(|&p| recs.iter().position(|rc| rc.key == path_key(p)))
        .collect();
    assert!(!express_slots.is_empty() && express_slots.iter().all(|&sl| sl == 1 || sl == 2), "Express passes on inner tracks, got {express_slots:?}");
}
