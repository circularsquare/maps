//! T-4037 (track rework g3): a station placed inside a piece as an anchor (`add_station` kind 3) leaves the track
//! whole; a line stops and turns back there; it slides between its neighbours; a split or a join beside it and its
//! removal keep the lines over the piece in parts; every edit undoes to the bit.

use crate::track::wasm::test_util::lay_piece;
use super::*;
use crate::track::net::{path_edge, path_part, PathEntry};
use crate::track::wasm::test_util::{api_rich as api, ends, free};

fn node_near(a: &TrackApi, x: f64, y: f64) -> u32 {
    let n = &a.w.net;
    let d = |k: u32| (n.node_x[k as usize] - x).hypot(n.node_y[k as usize] - y);
    (0..n.node_count() as u32).filter(|&k| n.node_ok(k) && n.node_ports[k as usize].n > 0).min_by(|&p, &q| d(p).total_cmp(&d(q))).unwrap()
}
fn bytes(a: &TrackApi) -> Vec<u8> {
    crate::track::save::encode(&a.w.net)
}
fn pieces(a: &TrackApi) -> Vec<u32> {
    let n = &a.w.net;
    (0..n.edge_count() as u32).filter(|&e| n.edge_ok(e)).collect()
}
/// The piece whose ends lie either side of `x`.
fn piece_at(a: &TrackApi, x: f64) -> u32 {
    let n = &a.w.net;
    let xs = |e: u32| (n.node_x[n.edge_a[e as usize] as usize], n.node_x[n.edge_b[e as usize] as usize]);
    pieces(a).into_iter().find(|&e| { let (p, q) = xs(e); p.min(q) < x && x < p.max(q) }).unwrap()
}
fn anchors(a: &TrackApi) -> Vec<u32> {
    let n = &a.w.net;
    (0..n.node_count() as u32).filter(|&k| n.node_ok(k) && n.anchor_of(k).is_some()).collect()
}
/// The parts of piece `e` a path runs over, in order.
fn parts_on(path: &[PathEntry], e: u32) -> Vec<u32> {
    path.iter().filter(|&&p| path_edge(p) == e).map(|&p| path_part(p)).collect()
}
fn line_ok(a: &TrackApi, l: u32) -> bool {
    let net = &a.w.net;
    !net.line_broken[l as usize] && net.check_line(l).is_ok() && a.w.svc.lines[l as usize].ok
}

struct Placed {
    a: TrackApi,
    piece: u32,
    w: u32,
    e: u32,
    m: u32,
    l: u32,
    /// the state before the anchor, and its line's path then
    before: Vec<u8>,
    path0: Vec<PathEntry>,
}

/// A double W (0, 0) to E (4000, 0) with stations at its ends and a line W - E, then a station placed at its middle
/// as an anchor.
fn placed() -> Placed {
    let mut a = api();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(4000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let (w, e) = (node_near(&a, 0.0, 0.0), node_near(&a, 4000.0, 0.0));
    for n in [w, e] {
        let (x, y) = (a.w.net.node_x[n as usize], a.w.net.node_y[n as usize]);
        assert_eq!(a.add_station(1, n, x, y, 200, "S".into()), 0, "{}", a.issues());
    }
    let l = a.w.net.alloc_line();
    assert_eq!(a.set_line_with_trains(l, &[w, e], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    // (the line's turnbacks split the ends off, so the piece under the middle)
    let piece = piece_at(&a, 2000.0);
    let (before, path0) = (bytes(&a), a.w.net.line_path(l).to_vec());
    assert_eq!(a.add_station(3, piece, 2000.0, 30.0, 200, "M".into()), 0, "{}", a.issues());
    let m = anchors(&a)[0];
    Placed { a, piece, w, e, m, l, before, path0 }
}

/// The anchor's life: placed, a line stops and turns back there; as a stop it slides between its neighbours, a split
/// and a join beside it and its removal keep the lines over the piece in parts, and the piece reshapes under it.
/// Removing the track never removes the station (her call 11-23): the piece under it is cut just past its platform
/// and only the rest goes, as a trimmed removal keeps a node station's platform on track (T-1161); the stub left is
/// refused (T-2797). Every edit undoes to the bit.
#[test]
fn t4037_anchor_lifecycle() {
    let Placed { mut a, piece, w, e, m, l, before, path0 } = placed();
    let n0 = pieces(&a).len();
    let net = &a.w.net;
    assert!(pieces(&a).contains(&piece) && net.edge_ok(piece), "the track stays whole");
    let (on, mid) = net.anchor_of(m).unwrap();
    assert!(on == piece && (net.node_x[m as usize] - 2000.0).abs() < 2.1, "{mid}");
    assert_eq!(net.node_tracks(m), 2);
    assert_eq!(net.node_platforms(m).count(), 2, "a platform on each track");
    assert_eq!(parts_on(net.line_path(l), piece), [0, 1], "the line over it in parts");
    assert!(line_ok(&a, l));
    assert_eq!(a.add_stop(l, m), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_stops(l), &[w, m, e]);
    assert!(line_ok(&a, l));
    // a line from W to it turns back there
    let l2 = a.w.net.alloc_line();
    assert_eq!(a.set_line_with_trains(l2, &[w, m], 4, 2, 0, 30.0, 180.0, 0, 0, "T".into()), 0, "{}", a.issues());
    assert!(line_ok(&a, l2));
    assert!(parts_on(a.w.net.line_path(l2), piece).iter().all(|&k| k == 0), "on the part before it");
    let runs = &a.w.svc.lines[l2 as usize].runs;
    assert!(runs.iter().all(|r| !r.nodes.contains(&e)) && runs.iter().any(|r| r.nodes.contains(&m)), "its trains turn at the anchor");
    for _ in 0..3 {
        assert_eq!(a.undo(), 0, "{}", a.issues());
    }
    assert_eq!(a.w.net.line_path(l), &path0[..]);
    assert_eq!(bytes(&a), before, "undone to the bit");

    // a stop: slides between its neighbours
    let Placed { mut a, piece, w, e, m, l, path0, .. } = placed();
    assert_eq!(a.add_stop(l, m), 0, "{}", a.issues());
    a.settle_owed();
    let (start, path) = (bytes(&a), a.w.net.line_path(l).to_vec());
    let (x, y) = (a.w.net.node_x[m as usize], a.w.net.node_y[m as usize]);
    let mid = |a: &TrackApi| a.w.net.anchor_of(m).unwrap().1;
    let was = mid(&a);
    assert_eq!(a.move_node(m, x + 300.0, y + 50.0), 0, "{}", a.issues());
    assert!((mid(&a) - was - 300.0).abs() < 0.01, "slid along its piece to the nearest point, {}", mid(&a));
    let (px, py, _) = crate::track::geom::pos_at(a.w.net.edge_pieces(piece), mid(&a));
    assert!((a.w.net.node_x[m as usize] - px).hypot(a.w.net.node_y[m as usize] - py) < 0.01, "its node on the track");
    assert_eq!(a.w.net.line_path(l), &path[..], "no path changes");
    assert!(line_ok(&a, l));
    // past the far end: its platform as near as it may come to the piece's end, where E's turnback begins (the line's
    // turnbacks cut W and E off it)
    assert_eq!(a.move_node(m, 9000.0, 0.0), 0, "{}", a.issues());
    let len = a.w.net.edge_len[piece as usize];
    assert!((len - mid(&a) - 101.0).abs() < 0.5, "{} of {len}", mid(&a));
    // never past another station: a second anchor at 1000 stops it
    assert_eq!(a.add_station(3, piece, 1000.0, 0.0, 200, "N".into()), 0, "{}", a.issues());
    assert_eq!(a.move_node(m, 0.0, 0.0), 0, "{}", a.issues());
    let other = anchors(&a).into_iter().find(|&k| k != m).unwrap();
    let gap = mid(&a) - a.w.net.anchor_of(other).unwrap().1;
    assert!((200.0..200.1).contains(&gap), "stopped beside it, {gap}");
    assert!(line_ok(&a, l));
    for _ in 0..4 {
        assert_eq!(a.undo(), 0, "{}", a.issues());
    }
    assert_eq!(bytes(&a), start, "undone to the bit");

    // a split and a join beside it
    let trip = a.w.svc.lines[l as usize].round_trip.clone();
    let agree = |a: &TrackApi, what: &str| {
        let now = &a.w.svc.lines[l as usize].round_trip;
        assert!(trip.iter().zip(now).all(|(x, y)| (x - y).abs() <= 1e-6 * x.abs().max(1.0)), "{what}: {trip:?} {now:?}");
    };
    // a station placed at 600 the old way splits the piece: the anchor goes with the half it is on, the paths follow
    assert_eq!(a.add_station(4, piece, 600.0, 0.0, 200, "S".into()), 0, "{}", a.issues());
    let s = node_near(&a, 600.0, 0.0);
    let (on, mid) = a.w.net.anchor_of(m).unwrap();
    assert!(on != piece && a.w.net.edge_ok(on) && (mid - 1400.0).abs() < 2.5, "on the second half, {on} {mid}");
    assert_eq!(parts_on(a.w.net.line_path(l), on), [0, 1]);
    assert!(line_ok(&a, l));
    agree(&a, "split");
    // that station removed, the halves join again, the anchor on the joined piece where it was
    let split = bytes(&a);
    assert_eq!(a.remove_station(s), 0, "{}", a.issues());
    assert_eq!(pieces(&a).len(), n0, "joined");
    let (on, mid) = a.w.net.anchor_of(m).unwrap();
    assert!(a.w.net.edge_ok(on) && (a.w.net.node_x[m as usize] - 2000.0).abs() < 2.5, "{on} {mid}");
    assert_eq!(parts_on(a.w.net.line_path(l), on), [0, 1]);
    assert!(line_ok(&a, l));
    agree(&a, "joined");
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(bytes(&a), split, "the join undone to the bit");
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(bytes(&a), start, "the split undone to the bit");

    // removed: the line loses the stop, its path whole again
    assert_eq!(a.remove_station(m), 0, "{}", a.issues());
    assert!(!a.w.net.node_ok(m) && anchors(&a).is_empty());
    assert_eq!(a.w.net.line_stops(l), &[w, e]);
    assert_eq!(a.w.net.line_path(l), &path0[..]);
    assert!(line_ok(&a, l));
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(bytes(&a), start, "undone to the bit");
    // piece's west end dragged off the line: the piece reshapes, the anchor keeps its chainage and its node goes with the track
    let mid = a.w.net.anchor_of(m).unwrap().1;
    let end_a = a.w.net.edge_a[piece as usize];
    let ax = a.w.net.node_x[end_a as usize];
    assert_eq!(a.move_node(end_a, ax, 400.0), 0, "{}", a.issues());
    assert_eq!(a.w.net.anchor_of(m).unwrap(), (piece, mid));
    let (px, py, _) = crate::track::geom::pos_at(a.w.net.edge_pieces(piece), mid);
    assert!((a.w.net.node_x[m as usize] - px).hypot(a.w.net.node_y[m as usize] - py) < 0.01, "its node on the reshaped track");
    assert!(a.w.net.node_y[m as usize] > 150.0);
    assert!(line_ok(&a, l));
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(bytes(&a), start, "undone to the bit");

    // removing the track keeps the anchor on a stub
    let Placed { mut a, piece, m, .. } = placed();
    let start = bytes(&a);
    for whole in [false, true] {
        let r = if whole { a.delete_pieces(&[piece], &[]) } else { a.delete_edge(piece) };
        assert_eq!(r, 0, "{}", a.issues());
        assert!(a.w.net.station_data(m).is_some(), "the station stays");
        let (on, mid) = a.w.net.anchor_of(m).expect("still an anchor, on track");
        let len = a.w.net.edge_len[on as usize];
        assert!(a.w.net.edge_ok(on) && (len - 208.0).abs() < 4.5, "a stub the platform plus 4 m each side: {len}");
        assert!((mid - len / 2.0).abs() < 2.5, "{mid} of {len}");
        let (px, py, _) = crate::track::geom::pos_at(a.w.net.edge_pieces(on), mid);
        assert!((px - 2000.0).abs() < 2.5 && py.abs() < 0.5, "where it was: {px} {py}");
        assert_eq!(a.delete_edge(on), 1, "the stub alone is refused");
        assert_eq!(a.issue_kinds(), "StationTrack");
        assert_eq!(a.delete_pieces(&[on], &[]), 1);
        assert_eq!(a.undo(), 0, "{}", a.issues());
        assert_eq!(bytes(&a), start, "undone to the bit");
    }
    // named with the track, the station goes too
    assert_eq!(a.delete_pieces(&[piece], &[m]), 0, "{}", a.issues());
    assert!(a.w.net.station_data(m).is_none() && anchors(&a).is_empty());
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(bytes(&a), start);
}

/// T-4444: the capacity an update for the records an edit touched gives (`Capacity::update`, finding what to drop by the
/// sections' pieces) is the whole build's where an anchor cuts its piece, the parts derived edges past the track ids: a
/// line stopping at the anchor and one turning back there, both running, each with its rates moved, the cut piece and
/// the anchor touched, then everything their runs pass.
#[test]
fn t4444_capacity_update_is_whole_at_an_anchor() {
    let Placed { mut a, piece, w, m, l, .. } = placed();
    assert_eq!(a.add_stop(l, m), 0, "{}", a.issues());
    let back = a.w.net.alloc_line();
    assert_eq!(a.set_line_with_trains(back, &[w, m], 4, 2, 0, 30.0, 180.0, 0, 0, "T".into()), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let m_piece = a.w.net.anchor_of(m).unwrap().0;
    assert!(a.w.net.d_of_piece(m_piece).any(|d| d >= crate::track::derived::EXTRA_BASE), "the anchor cuts the piece in parts");
    assert!([l, back].iter().all(|&x| a.w.svc.lines[x as usize].running));
    for x in [l, back] {
        crate::track::capacity::update_is_whole(&mut a.w, &[x], Some((&[m_piece], &[m])));
        crate::track::capacity::update_is_whole(&mut a.w, &[x], None);
    }
}

/// T-4517 review: a built anchor of four platforms on four tracks (axis pair, then two extra) on a piece, its keys and middle.
fn four_platform_anchor() -> (TrackApi, u32, u32, f64, Vec<u8>) {
    use crate::track::net::{PlatformAt, PlatformsAt};
    let mut a = api();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(4000.0, 0.0)), &[], 4, false), 0, "{}", a.issues());
    let piece = pieces(&a)[0];
    let mut d = a.w.net.edge_data(piece).unwrap();
    {
        use crate::track::compile::{WAY_AB, WAY_BA};
        use crate::track::net::{Join, Tracks};
        use crate::track::tracks::TrackRec;
        d.tracks = Tracks::from_recs((0..4).map(|s| TrackRec { key: s as u8, way: [WAY_AB, WAY_AB, WAY_BA, WAY_BA][s], partner: None, join: [Join::Auto; 2], end: [0; 2], planned: false, held: false, set: true, opened: 0, off: None }).collect());
    }
    assert_eq!(a.run(lay_piece(&a.w.net, piece, d)), 0, "{}", a.issues());
    assert_eq!(a.add_station(3, piece, 2000.0, 30.0, 200, "M".into()), 0, "{}", a.issues());
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let m = anchors(&a)[0];
    let (e, mid) = a.w.net.anchor_of(m).unwrap();
    let keys: Vec<u8> = a.w.net.edge_recs[e as usize].recs().iter().map(|r| r.key).collect();
    let on = |i: usize| PlatformAt::On { piece: e, key: keys[i], along: Where::Mid(mid), face: 0 };
    let d = a.w.net.station_data(m).unwrap();
    let at = PlatformsAt(vec![on(0), on(1), on(2), on(3)]);
    assert_eq!(a.run(Op::Station { node: m, data: Some(StationData { at, ..d }) }), 0, "{}", a.issues());
    (a, m, e, mid, keys)
}

/// T-4517 review: taking a track away from a piece laid again beside an anchor of four platforms (its two outer ones
/// laid again, the others kept) leaves no track named twice.
#[test]
fn t4517_a_track_gone_beside_four_platforms_repeats_no_track() {
    use crate::track::net::PlatformAt;
    let (mut a, m, e, _, _) = four_platform_anchor();
    a.allow_invariant_breaks();
    for gone in [0usize, 1] {
        let mut d = a.w.net.edge_data(e).unwrap();
        let mut recs = d.tracks.recs().to_vec();
        let key = recs[gone].key;
        recs.retain(|r| r.key != key);
        d.tracks = crate::track::net::Tracks::from_recs(recs);
        assert_eq!(a.run(lay_piece(&a.w.net, e, d)), 0, "track {gone} gone: {}", a.issues());
        let at = a.w.net.station_data(m).unwrap().at;
        let mut keys: Vec<u8> = at.all().map(|&PlatformAt::On { key, .. }| key).collect();
        let n = keys.len();
        keys.sort_unstable();
        keys.dedup();
        assert_eq!(keys.len(), n, "no track twice: {at:?}");
        assert_eq!(a.w.net.platform_tracks_now(m) as usize, n);
        assert!(keys.iter().all(|&k| a.w.net.edge_recs[e as usize].slot_of(k).is_some()), "{keys:?}");
        assert_eq!(a.w.net.station_tracks(m) as usize, n);
    }
}
