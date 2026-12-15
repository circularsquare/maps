//! T-4035 (track rework stage e): platforms name their tracks, so a station stands on a piece with two tracks one way,
//! and a track with no platform runs past it; at an anchor (a station off the track) and at a station node alike.

use crate::track::wasm::test_util::lay_piece;
use super::*;
use crate::track::compile::{WAY_AB, WAY_BA};
use crate::track::capacity::ResKind;
use crate::track::net::{entry, path_key, with_key, PlatformAt, StationData};
use crate::track::tracks::TrackRec;
use crate::track::wasm::test_util::{api_no_auto as api, at_node, ends, free, node_near};

fn piece(a: &TrackApi, m: u32, n: u32) -> u32 {
    let net = &a.w.net;
    (0..net.edge_count() as u32).find(|&e| net.edge_ok(e) && net.edge_a[e as usize] == m && net.edge_b[e as usize] == n).unwrap()
}

/// Doubles W (0, 0) - X - M - Y - E (8000, 0), 2 km each, with end stations at W and E; X to M and M to Y laid
/// again as three tracks (from the left looking east: two-way, west, east; the west and east ones paired), so a way
/// has two tracks and M is a plain joint between them.
fn triple() -> (TrackApi, [u32; 5], [u32; 2]) {
    let mut a = api();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    for k in 1..4 {
        let from = node_near(&a, 2000.0 * k as f64, 0.0);
        assert_eq!(a.add_route(&ends(at_node(&a, from), free(2000.0 * (k + 1) as f64, 0.0)), &[], 2, false), 0, "{}", a.issues());
    }
    let ns = [0, 1, 2, 3, 4].map(|k| node_near(&a, 2000.0 * k as f64, 0.0));
    for n in [ns[0], ns[4]] {
        let (x, y) = (a.w.net.node_x[n as usize], a.w.net.node_y[n as usize]);
        assert_eq!(a.add_station(1, n, x, y, 200, "S".into()), 0, "{}", a.issues());
    }
    let ps = [piece(&a, ns[1], ns[2]), piece(&a, ns[2], ns[3])];
    a.unchecked(|a| {
        // T-6150: fan (single two-way approaches so all 3 tracks of `ps` reach W/E through Auto's 3x1 fan).
        for p in [piece(a, ns[0], ns[1]), piece(a, ns[3], ns[4])] {
            let mut d = a.w.net.edge_data(p).unwrap();
            d.tracks = Tracks::from_recs(vec![TrackRec { key: 0, way: WAY_AB | WAY_BA, partner: None, join: [Join::Auto; 2], end: [0; 2], planned: false, held: false, set: true, opened: 0, off: None }]);
            // T-6583: The fan fixture replaces approach and station records.
            assert_eq!(a.run(Op::Edge { id: p, data: Some(d) }), 0, "{}", a.issues());
        }
        for n in [ns[0], ns[4]] {
            assert_eq!(a.set_station_tracks(n, true), 0, "{}", a.issues());
        }
        for p in ps {
            let mut d = a.w.net.edge_data(p).unwrap();
            d.tracks = Tracks::from_recs((0..3).map(|s| TrackRec { key: s as u8, way: [WAY_AB | WAY_BA, WAY_BA, WAY_AB][s], partner: None, join: [Join::Auto; 2], end: [0; 2], planned: false, held: false, set: true, opened: 0, off: None }).collect());
            // T-6583: The fan fixture replaces approach and station records.
            assert_eq!(a.run(Op::Edge { id: p, data: Some(d) }), 0, "{}", a.issues());
        }
    });
    assert!(a.w.net.edge_recs[ps[0] as usize].shares_a_way(true), "the two-way track runs with each of the others");
    (a, ns, ps)
}

/// A line of `stops` on `path` (and `back`) as set by the player (no route asked for), from line `like`'s data; its issues.
fn set_line(a: &mut TrackApi, like: u32, stops: &[u32], path: impl FnOnce(&TrackApi) -> (Vec<crate::track::net::PathEntry>, Vec<crate::track::net::PathEntry>)) -> (u32, u32) {
    let (path, back) = path(a);
    let id = a.new_line_id();
    let mut d = a.w.net.line_data(like).unwrap();
    d.stops = stops.to_vec();
    d.path = path;
    let back_stops: Vec<u32> = stops.iter().rev().copied().collect();
    d.back = Some(crate::track::net::RoutedBack { stops: back_stops, path: back });
    (id, a.run(Op::Line { id, data: Some(d) }))
}

/// W to E east and E to W back: line `like`'s path and back (its turnbacks by W and E keeping the cycle), `key` /
/// `back_key` on the two triples, preserving any anchor cut parts.
fn east_pair(a: &TrackApi, like: u32, ps: [u32; 2], key: u8, back_key: u8) -> (Vec<crate::track::net::PathEntry>, Vec<crate::track::net::PathEntry>) {
    let swap = |src: &[crate::track::net::PathEntry], k: u8| -> Vec<crate::track::net::PathEntry> {
        src.iter().map(|&p| if ps.contains(&path_edge(p)) { with_key(p, k) } else { p }).collect()
    };
    (swap(a.w.net.line_path(like), key), swap(&a.w.net.back_path(like).unwrap(), back_key))
}

/// The platform resources at node `n` line `line` uses (its lines are blueprint until built: `build`), and per run
/// passing `n` whether its track there has a stop point.
fn platforms_at(a: &TrackApi, n: u32, line: u32) -> (usize, Vec<bool>) {
    let cap = &a.w.svc.cap;
    let res = (0..cap.res.len()).filter(|&r| cap.res[r].kind == ResKind::Platform && cap.res[r].node == n && cap.users_of(r).iter().any(|u| u.line == line)).count();
    let net = &a.w.net;
    let pts = a.w.svc.lines[line as usize].runs.iter().filter_map(|run| {
        let k = run.nodes.iter().position(|&x| x == n)?;
        let x = run.segs[k - 1];
        Some(net.stop_point(n, net.d_arrive_side(x).unwrap_or(0), net.d_track(x.edge())).is_some())
    }).collect();
    (res, pts)
}

/// Everything built, so lines run and capacity counts them.
fn build(a: &mut TrackApi) {
    let ops: Vec<Op> = (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e) && !a.w.net.edge_built[e as usize]).map(|e| {
        let mut d = a.w.net.edge_data(e).unwrap();
        d.built = true;
        lay_piece(&a.w.net, e, d)
    }).chain((0..a.w.net.node_count() as u32).filter_map(|n| {
        let d = a.w.net.station_data(n).filter(|d| !d.built)?;
        Some(Op::Station { node: n, data: Some(StationData { built: true, ..d }) })
    })).collect();
    if !ops.is_empty() {
        assert_eq!(a.run(Op::Batch(ops)), 0, "{}", a.issues());
    }
}

/// At a station node on three tracks: placed with the station tool on its home piece (T-5861). A line on the two-way
/// track runs past with no platform; one listing the station from it is refused; one on the east track stops and comes
/// back on its partner; a path changing track inside the station is refused (no move does that at a plain joint).
#[test]
fn t4035_station_on_home_piece_on_three_tracks() {
    let (mut a, ns, ps) = triple();
    let m = ns[2];
    let (x, y) = (a.w.net.node_x[m as usize], a.w.net.node_y[m as usize]);
    assert_eq!(a.add_station(1, m, x, y, 200, "M".into()), 0, "by the tool, on its home piece: {}", a.issues());
    let at = [1u8, 2].into_iter().map(|key| PlatformAt::On { piece: ps[0], key, along: crate::track::net::Where::End(1), face: 0 }).collect();
    let st = StationData { platform: 200, name: "M".into(), named: false, built: true, off: false, upgrades: 0, berth: None, day: 0, one: 0, fare: 0, own: String::new(), road: None, at, id: None };
    assert_eq!(a.run(Op::Station { node: m, data: Some(st) }), 0, "on west and east tracks of home piece: {}", a.issues());
    build(&mut a);
    assert_eq!(a.w.net.station_tracks(m), 2, "priced on its two platforms' tracks");
    let like = {
        a.auto_turnbacks = true;
        let id = a.new_line_id();
        assert_eq!(a.set_line_with_trains(id, &[ns[0], ns[4]], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
        id
    };
    build(&mut a);
    let (past, n) = set_line(&mut a, like, &[ns[0], ns[4]], |a: &TrackApi| east_pair(a, like, ps, 0, 0));
    assert_eq!(n, 0, "{}", a.issues());
    assert!(a.w.svc.lines[past as usize].ok);
    assert_eq!(platforms_at(&a, m, past), (0, vec![false, false]), "the two-way track has no platform at M");
    let (_, n) = set_line(&mut a, like, &[ns[0], m, ns[4]], |a: &TrackApi| east_pair(a, like, ps, 0, 0));
    assert_ne!(n, 0, "a stop at M from the two-way track: neither run can stop");
    let (stop, n) = set_line(&mut a, like, &[ns[0], m, ns[4]], |a: &TrackApi| east_pair(a, like, ps, 2, 1));
    assert_eq!(n, 0, "{}", a.issues());
    let ls = &a.w.svc.lines[stop as usize];
    assert!(ls.ok && ls.runs.iter().all(|r| r.stop_s.len() == 3 && !r.passes(1)), "both runs stop at M");
    assert_eq!(platforms_at(&a, m, stop), (2, vec![true, true]), "on its own platform each way");
    let back = a.w.net.back_path(stop).unwrap();
    assert!(back.iter().any(|&p| path_edge(p) == ps[0] && path_key(p) == 1), "back on the east track's partner");
    let (mut jump, back) = east_pair(&a, like, ps, 2, 1);
    let k = jump.iter().position(|&p| path_edge(p) == ps[1]).unwrap();
    jump[k] = entry(ps[1], 0, 0);
    let (_, n) = set_line(&mut a, like, &[ns[0], m, ns[4]], |_: &TrackApi| (jump, back));
    assert_ne!(n, 0, "changing track inside the station: no move");
    // saved and loaded, the same
    let mut b = api();
    assert!(b.load(&a.save()));
    assert_eq!(b.w.net.station_data(m), a.w.net.station_data(m));
    assert_eq!(b.save(), a.save());
}

/// At an anchor on X to M (no ports, its platforms on the west and east tracks): the same, the compile cutting every
/// track there (the paths written in parts, T-4037); the stop's platform stands at the anchor.
#[test]
fn t4035_anchor_on_three_tracks() {
    let (mut a, ns, ps) = triple();
    let e = ps[0];
    let mid = a.w.net.edge_len[e as usize] / 2.0;
    let (px, py, _) = crate::track::geom::pos_at(a.w.net.edge_pieces(e), mid);
    let s = a.w.net.alloc_node();
    assert_eq!(a.run(Op::Node { id: s, data: Some(crate::track::net::NodeData { x: px, y: py, level: Lv::of(0), flying: false }) }), 0);
    let at: crate::track::net::PlatformsAt = [1u8, 2].into_iter().map(|k| PlatformAt::On { piece: e, key: k, along: crate::track::net::Where::Mid(mid), face: 0 }).collect();
    let st = StationData { platform: 200, name: "S".into(), named: false, built: true, off: false, upgrades: 0, berth: None, day: 0, one: 0, fare: 0, own: String::new(), road: None, at, id: None };
    assert_eq!(a.run(Op::Station { node: s, data: Some(st) }), 0, "{}", a.issues());
    assert_eq!(a.w.net.stops_cut_on(e).collect::<Vec<_>>(), vec![s]);
    build(&mut a);
    let like = {
        a.auto_turnbacks = true;
        let id = a.new_line_id();
        assert_eq!(a.set_line_with_trains(id, &[ns[0], ns[4]], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
        id
    };
    build(&mut a);
    let (past, n) = set_line(&mut a, like, &[ns[0], ns[4]], |a: &TrackApi| east_pair(a, like, ps, 0, 0));
    assert_eq!(n, 0, "{}", a.issues());
    assert!(a.w.svc.lines[past as usize].runs[0].nodes.contains(&s), "it runs through the cut");
    assert_eq!(platforms_at(&a, s, past), (0, vec![false, false]), "and past: the two-way track has no platform");
    let (_, n) = set_line(&mut a, like, &[ns[0], s, ns[4]], |a: &TrackApi| east_pair(a, like, ps, 0, 0));
    assert_ne!(n, 0, "a stop at the anchor from the two-way track is refused");
    let (stop, n) = set_line(&mut a, like, &[ns[0], s, ns[4]], |a: &TrackApi| east_pair(a, like, ps, 2, 1));
    assert_eq!(n, 0, "{}", a.issues());
    let ls = &a.w.svc.lines[stop as usize];
    assert!(ls.ok && ls.runs.iter().all(|r| r.stop_s.len() == 3 && !r.passes(1)), "both runs stop at the anchor");
    assert_eq!(platforms_at(&a, s, stop), (2, vec![true, true]));
    let mut b = api();
    assert!(b.load(&a.save()));
    assert_eq!(b.w.net.station_data(s), a.w.net.station_data(s));
    assert_eq!(b.save(), a.save());
}
