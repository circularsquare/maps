use super::*;
use crate::track::compile::{WAY_AB, WAY_BA};
use crate::track::net::path_edge;
use crate::track::wasm::test_util::{api_rich_side as api, at_node, ends, free, node_near, scenes};

fn check_flip(a: &mut TrackApi, edge: u32, slots: &[u8], ways: &[u8], expected: &[(u32, u32)]) -> Vec<f64> {
    check_ways(a, &vec![edge; slots.len()], slots, ways, expected)
}

fn check_ways(a: &mut TrackApi, edges: &[u32], slots: &[u8], ways: &[u8], expected: &[(u32, u32)]) -> Vec<f64> {
    let before: Vec<_> = (0..a.w.net.line_count() as u32).map(|l| a.w.net.line_runs(l).clone()).collect();
    let rows = a.track_way_effects(edges, slots, ways);
    assert_eq!(a.set_tracks_way(edges, slots, ways), 0, "{}", a.issues());
    let mut named: Vec<_> = rows.chunks_exact(3).filter(|r| r[1] == 2.0).map(|r| (r[0] as u32, r[2] as u32)).collect();
    named.sort_unstable();
    let mut actual = vec![];
    for (i, old) in before.iter().enumerate() {
        let l = i as u32;
        let new = a.w.net.line_runs(l);
        for st in crate::track::runs::stops_moved(old, new) {
            actual.push((l, st));
        }
    }
    actual.sort_unstable();
    assert_eq!(named, actual, "{before:?} -> {:?}", a.w.net.line_runs);
    let mut wanted = expected.to_vec();
    wanted.sort_unstable();
    assert_eq!(named, wanted, "slots {slots:?} ways {ways:?}: {before:?} -> {:?}", a.w.net.line_runs);
    rows
}

#[test]
fn t6474_ring_moves() {
    for together in [true, false] {
        let mut s = scenes::double_ring();
        let stops = [s.st_a, s.st_b, s.st_c, s.st_d, s.st_a];
        let l = line(&mut s.a, &stops);
        assert_eq!(s.a.set_line_one_way(l, true), 0);
        let e = scenes::piece_near(&s.a, 0.0, 1500.0);
        let ways = s.a.w.net.slot_ways(e);
        if !together {
            let path = s.a.w.net.line_path(l).iter().find(|&&p| path_edge(p) == e).unwrap();
            let used = s.a.w.net.edge_recs[e as usize].slot_of(crate::track::net::path_key(*path)).unwrap();
            check_flip(&mut s.a, e, &[1 - used], &[3], &[]);
        }
        let old = s.a.w.net.line_runs(l).clone();
        let mut expected = vec![(l, s.st_b), (l, s.st_c), (l, s.st_d)];
        // The closing station occurs twice. An unknown place there can match either platform.
        let ends: Vec<_> = old[0].iter().filter(|x| x.serves == s.st_a).map(|x| x.place).collect();
        if ends.iter().all(Option::is_some) && ends.first() == ends.last() {
            expected.push((l, s.st_a));
        }
        check_flip(&mut s.a, e, &[0, 1], &[ways[1], ways[0]], &expected);
    }
}

fn piece(a: &TrackApi, m: u32, n: u32, tracks: u8) -> u32 {
    let net = &a.w.net;
    (0..net.edge_count() as u32).find(|&e| net.edge_ok(e) && net.edge_a[e as usize] == m && net.edge_b[e as usize] == n && net.edge_tracks[e as usize] == tracks).unwrap()
}

struct Scene {
    a: TrackApi,
    w: u32,
    e: u32,
}

/// Doubles W (0, 0) - X - M - Y - E (8000, 0), 2 km each, stations at W and E, and single track X - Y bowed 400 m
/// to one side, pinned both ways (so no join decides its way): X and Y are junctions, M a plain joint.
fn scene(right_hand: bool) -> Scene {
    let mut a = api(right_hand);
    a.set_auto_crossovers(false);
    let bow_y = if right_hand { 400.0 } else { -400.0 };
    let scenes::Chain { mut a, nodes: [w, x, _, y, e], .. } = scenes::chain(a, Some(bow_y));
    let bypass = piece(&a, x, y, 1);
    assert_eq!(a.set_edge_oneway(bypass, 3), 0, "{}", a.issues());
    Scene { a, w, e }
}

fn line(a: &mut TrackApi, stops: &[u32]) -> u32 {
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, stops, 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    l
}

/// The slot of piece `e`'s track running `way`.
fn slot(a: &TrackApi, e: u32, way: u8) -> u8 {
    a.w.net.slot_ways(e).iter().position(|&w| w == way).unwrap() as u8
}

fn runs(a: &TrackApi, l: u32) -> bool {
    !a.w.net.line_broken[l as usize] && a.w.net.check_line(l).is_ok()
}

/// T-5861 (her 12-09 rule, in place of T-4877's move onto the wider piece): single track laid on west from W (it carries
/// on as double a little way, so J is where the double meets the single). A station placed on J stays on J, on its home
/// piece the double; with a line from a station west of J through J to E, W - X given a track that runs both ways, and
/// a track added on W - X up to J, each leave J on the joint on its home piece with both platforms, the line still
/// stopping there and running; undo gives back every byte.
#[test]
fn t5861_a_station_where_the_count_changes_stays_on_the_joint() {
    for rh in [true, false] {
        let Scene { mut a, w, .. } = scene(rh);
        assert_eq!(a.add_route(&ends(at_node(&a, w), free(-2000.0, 0.0)), &[], 1, false), 0, "{}", a.issues());
        let j = (0..a.w.net.node_count() as u32).find(|&k| a.w.net.node_ok(k) && counts_of(&a.w.net, k) == [1, 2]).unwrap();
        assert_eq!(a.run(Op::Station { node: w, data: None }), 0, "{}", a.issues());
        let before = a.save();
        let (px, py) = (a.w.net.node_x[j as usize], a.w.net.node_y[j as usize]);
        assert_eq!(a.add_station(1, j, px, py, 200, "J".into()), 0, "{}", a.issues());
        assert_eq!(a.last_stations(), [j], "placed on the joint (rh {rh})");
        let (h, _) = a.w.net.home_end(j).expect("on its home piece");
        assert_eq!(a.w.net.edge_tracks[h as usize], 2, "its home piece the double (rh {rh})");
        assert_eq!(a.undo(), 0, "{}", a.issues());
        assert_eq!(a.save(), before, "rh {rh}");

        let (mut a, _, e, j, wx) = station_at_count_change(rh);
        let west_end = node_near(&a, -2000.0, 0.0);
        let (wx0, wy0) = (a.w.net.node_x[west_end as usize], a.w.net.node_y[west_end as usize]);
        a.set_station_one(&[wx0, wy0]);
        assert_eq!(a.add_station(1, west_end, wx0, wy0, 200, "S".into()), 0, "{}", a.issues());
        a.set_station_one(&[]);
        let l = line(&mut a, &[west_end, j, e]);
        let before = a.save();
        let nodes = alive(&a);
        for edit in ["two-way", "add a track"] {
            let r = match edit {
                "two-way" => a.set_tracks_way(&[wx], &[slot(&a, wx, WAY_BA)], &[WAY_AB | WAY_BA]),
                _ => a.add_track(&[wx], 1),
            };
            assert_eq!(r, 0, "{edit}: {}", a.issues());
            let net = &a.w.net;
            assert!(net.anchor_of(j).is_none() && net.home_end(j).is_some(), "{edit}: J stays on the joint on its home piece (rh {rh})");
            assert_eq!(net.node_platforms(j).count(), 2, "{edit}: both platforms kept");
            assert!(net.line_stops(l).contains(&j) && runs(&a, l), "{edit}: the line still stops at J and runs");
            assert_eq!(a.undo(), 0, "{}", a.issues());
            assert_eq!(a.save(), before, "{edit}: rh {rh}");
            assert_eq!(alive(&a), nodes, "{edit}: no node left over");
        }
    }
}

/// The scene with single track laid on west from W (it carries on as double a little way) and a station J on its home
/// piece where the double meets the single; W's own station gone, its platforms would reach J's. The scene's W and E,
/// J, and the double piece W - X.
fn station_at_count_change(rh: bool) -> (TrackApi, u32, u32, u32, u32) {
    use crate::track::net::StationData;
    let Scene { mut a, w, e, .. } = scene(rh);
    assert_eq!(a.add_route(&ends(at_node(&a, w), free(-2000.0, 0.0)), &[], 1, false), 0, "{}", a.issues());
    let j = (0..a.w.net.node_count() as u32).find(|&k| a.w.net.node_ok(k) && counts_of(&a.w.net, k) == [1, 2]).unwrap();
    assert_eq!(a.run(Op::Station { node: w, data: None }), 0, "{}", a.issues());
    let st = StationData { platform: 200, name: "J".into(), named: false, built: false, off: false, upgrades: 0, berth: None, day: 0, one: 0, fare: 0, own: String::new(), road: None, at: Default::default(), id: None };
    assert_eq!(a.run(Op::Station { node: j, data: Some(st) }), 0, "{}", a.issues());
    let x = node_near(&a, 2000.0, 0.0);
    let wx = piece(&a, w, x, 2);
    (a, w, e, j, wx)
}

fn alive(a: &TrackApi) -> usize {
    (0..a.w.net.node_count() as u32).filter(|&k| a.w.net.node_ok(k)).count()
}

fn counts_of(net: &crate::track::net::Network, k: u32) -> Vec<u8> {
    let mut c: Vec<u8> = net.node_ports[k as usize].ends().iter().map(|&c| net.edge_tracks[(c >> 1) as usize]).collect();
    c.sort_unstable();
    c
}
