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
/// A point `left` m left of the centre line of piece `e` at its middle (sim frame).
fn beside(a: &TrackApi, e: u32, left: f64) -> (f64, f64, f64, f64) {
    let net = &a.w.net;
    let (x, y, th) = geom::pos_at(net.edge_pieces(e), net.edge_len[e as usize] / 2.0);
    let k = net.k_at(y);
    (x, y, x - left * k * th.sin(), y + left * k * th.cos())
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

    let (x, y, px, py) = beside(&a, e, net.slot_offs_m(e, mid)[3]);
    let k_y = net.k_at(y);
    for template in [TEMPLATE_SIDE, TEMPLATE_ISLAND] {
        let rows = crate::track::wasm::test_util::pick_rows(&mut a, e, x, y, len, template, 2, px, py);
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
    let near_y = py - 6.0 * k_y;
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
    let nodes = |n| net.station_nodes(net.station_of(n).unwrap());
    assert!(a.join_island_pairs(nodes(s.mid), nodes(south)).is_empty());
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
        assert_eq!(a.delete_station_track(&[e], &[1], &[], u32::MAX), 0, "{}", a.issues());
    }
    let e = (0..a.w.net.edge_count() as u32).find(|&g| a.w.net.edge_ok(g)).unwrap();
    let net = &a.w.net;
    let pitch = net.edge_recs[e as usize].pitch_m();
    assert!((pitch - 28.0).abs() < 1e-6 && pitch > TRACK_PITCH_MAX_M + 0.5, "outer tracks kept in place: {pitch}");
    let (run, out) = net.lanes_around(e, net.edge_len[e as usize] / 2.0, 200.0);
    assert_eq!(run.len(), 1, "28 m is past the clamped gap: {run:?}");
    assert!(out.iter().filter(|o| o.is_some()).count() == 1, "the other track is the nearest past the run: {out:?}");
}

/// The slots of the piece's tracks `preview_station_pick` gives a new platform (state 1), from the left.
fn picked(pick: &[f64]) -> Vec<usize> {
    (0..pick[1] as usize).filter(|&s| pick[super::STATION_PICK_HEADER + s * super::STATION_PICK_STRIDE + 5] == 1.0).collect()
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
        let pick = crate::track::wasm::test_util::pick_rows(&mut a, e, x, y, 200, TEMPLATE_ISLAND, 2, px, py);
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
        let pick = crate::track::wasm::test_util::pick_rows(&mut a, e, x, y, 200, TEMPLATE_OUTER, count, px, py);
        assert_eq!(picked(&pick), want, "{tracks}t count {count}: preview picks {want:?}");
        assert_eq!(a.add_station_as(3, e, x, y, 200, "M".into(), TEMPLATE_OUTER, count, px, py), 0, "{tracks}t count {count}: {}", a.issues());
        let m = anchors(&a)[0];
        assert_eq!(slots(&a, m, e), want, "{tracks}t count {count}: placed on {want:?}");
        let faces: Vec<u16> = a.w.net.station_data(m).unwrap().at.all().map(|&PlatformAt::On { face, .. }| face & FACE_SIDES).collect();
        assert_eq!(faces, vec![FACE_LEFT, FACE_RIGHT], "{tracks}t count {count}: outward faces");
    }
}

/// T-6316: `TEMPLATE_OUTER` across two parallel doubles places one station with one platform on each piece on the far
/// tracks; across three parallel pieces, the bare middle piece gets no empty station.
#[test]
fn t6316_outer_across_parallel_pieces() {
    use crate::track::net::{FACE_LEFT, FACE_RIGHT, FACE_SIDES};

    // 1. Old two-pair quad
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
    assert_eq!(s.a.set_line_with_trains(s.local, &[s.st_a, st_m, s.st_b, s.st_c], 4, 2, 1, 0, 0x1f77b4, "Local".into()), 0, "{}", s.a.issues());
    // Put Express onto the inner tracks (slot 2 eastbound at C, slot 1 westbound at A) if not already on them.
    let inner_e = s.a.w.net.edge_recs[s.main as usize].recs()[2].key;
    let inner_w = s.a.w.net.edge_recs[s.main as usize].recs()[1].key;
    let last_fwd = *s.a.w.net.line_path(s.express).last().unwrap();
    if path_key(last_fwd) != inner_e {
        let side_c = s.a.w.net.arrive_side(last_fwd).unwrap() as u32;
        assert_eq!(s.a.platform_stop(s.express, s.st_c, side_c, inner_e as u32), 0, "{}", s.a.issues());
    }
    let last_back = *s.a.w.net.back_path(s.express).unwrap().last().unwrap();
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
