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

/// T-4627: deleting one part of a piece between stations takes only that track. The anchor keeps its platform on a
/// stub, the other part stays whole, the whole-piece delete still takes both, and every removal undoes to the bit.
#[test]
fn t4627_delete_takes_only_the_part_picked() {
    let Placed { mut a, piece, m, .. } = placed();
    let half = a.w.net.edge_len[piece as usize] / 2.0;
    let start = bytes(&a);
    let reach = |a: &TrackApi, from: u32| {
        let n = &a.w.net;
        pieces(a).iter().filter(|&&e| n.edge_ok(e)).map(|&e| n.edge_len[e as usize]).fold(0.0, f64::max) + from as f64
    };
    // the part from the anchor to E
    assert_eq!(a.delete_parts(&[piece], &[1], &[]), 0, "{}", a.issues());
    assert!(a.w.net.station_data(m).is_some() && a.w.net.anchor_of(m).is_some(), "the anchor stays on track");
    let (on, mid) = a.w.net.anchor_of(m).unwrap();
    let len = a.w.net.edge_len[on as usize];
    assert!((len - mid - 104.0).abs() < 4.5, "it ends 100 m past the platform, as a stub: {mid} of {len}");
    let n = &a.w.net;
    let long = pieces(&a).iter().map(|&e| n.edge_len[e as usize]).fold(0.0, f64::max);
    assert!(long > half - 150.0, "the part before it is untouched: {long} {}", reach(&a, 0));
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(bytes(&a), start, "undone to the bit");
    // the part from W to the anchor
    assert_eq!(a.delete_parts(&[piece], &[0], &[]), 0, "{}", a.issues());
    let (on, mid) = a.w.net.anchor_of(m).unwrap();
    assert!((mid - 104.0).abs() < 4.5 && a.w.net.edge_len[on as usize] > half - 150.0, "the stub on the W side: {mid}");
    assert_eq!(a.undo(), 0, "{}", a.issues());
    // both parts is the whole piece
    assert_eq!(a.delete_parts(&[piece, piece], &[0, 1], &[]), 0, "{}", a.issues());
    let (on, _) = a.w.net.anchor_of(m).unwrap();
    assert!((a.w.net.edge_len[on as usize] - 208.0).abs() < 4.5, "a stub only");
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(bytes(&a), start);
}

/// T-4112: a station placed on curved high speed track leaves the piece and its ramp where they were (a split
/// re-centred a ramp on a curve, 920 m along it in one case, and the track it left at ground level crossed water).
#[test]
fn t4112_a_station_on_a_curve_keeps_the_ramp_where_it_was() {
    let e: Vec<f64> = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 9000.0, 3000.0, 1.0].to_vec();
    for hsr in [true, false] {
        for k in [0.3, 0.5] {
            let mut a = api();
            a.set_route_hsr(hsr);
            assert_eq!(a.add_route(&e, &[5000.0, 0.0, 7000.0, 0.0], 2, false), 0, "{}", a.issues());
            let piece = *pieces(&a).last().unwrap();
            let (len, vert, pis) = (a.w.net.edge_len[piece as usize], a.w.net.edge_vert(piece).to_vec(), a.w.net.edge_data(piece).unwrap().pis);
            let (x, y) = (5000.0 + 4000.0 * k, 3000.0 * k);
            // on the ramp itself it is refused for that, the station's own problem
            let r = a.add_station(3, piece, x, y, 400, "S".into());
            assert!(r == 0 || a.issue_kinds() == "PlatformNotLevel", "hsr {hsr} at {k}: {}", a.issues());
            assert!(a.w.net.edge_ok(piece) && a.w.net.edge_len[piece as usize] == len, "the piece left whole");
            assert_eq!(a.w.net.edge_vert(piece), &vert[..], "hsr {hsr} at {k}: its levels and ramps unchanged");
            assert_eq!(a.w.net.edge_data(piece).unwrap().pis, pis);
        }
    }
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

/// T-4520 (the branch review's 11): a network converted to another frame keeps its anchor's platforms under its node:
/// their middle follows the piece's length in the new frame.
#[test]
fn t4520_a_frame_conversion_keeps_an_anchor_in_place() {
    let Placed { a, .. } = placed();
    let to = if a.w.net.frame_kind == crate::track::frame::FrameKind::Merc { crate::track::frame::FrameKind::Lcc } else { crate::track::frame::FrameKind::Merc };
    let mut b = api();
    assert!(b.load(&crate::track::save::convert_frame(&bytes(&a), to).unwrap()));
    let m = anchors(&b)[0];
    let n = &b.w.net;
    let (e, mid) = n.anchor_of(m).unwrap();
    let (x, y, _) = crate::track::geom::pos_at(n.edge_pieces(e), mid);
    let off = (x - n.node_x[m as usize]).hypot(y - n.node_y[m as usize]);
    assert!(off < 0.05, "the platforms' middle {off} m from the anchor's node ({mid} of {})", n.edge_len[e as usize]);
}

/// T-4520 (the branch review's 12): no edit leaves an anchor on a removed piece (a removal puts its platforms by its
/// node's axis first); were one to, its save writes the station waiting by its node as a removal leaves it, not as a
/// platform across a node it never had, and opens.
#[test]
fn t4520_a_platform_on_a_removed_piece_saves_by_its_node() {
    let Placed { mut a, piece, .. } = placed();
    a.w.net.set_edge(piece, None).unwrap();
    let (net, unread) = crate::track::save::decode_read(&bytes(&a)).unwrap();
    assert_eq!(unread, 0);
    let m = (0..net.node_count() as u32).find(|&k| net.station_data(k).is_some_and(|d| d.name == "M")).unwrap();
    assert_eq!(net.station_data(m).unwrap().at, Default::default(), "by its node's axis");
    let mut b = api();
    assert!(b.load(&bytes(&a)));
}

/// T-4517: a station of two islands on 4 tracks (four platform edges, each on its own track) is one stop node with four
/// platforms of ids of their own; each track has a stop point, it is saved, loaded, converted to another frame and
/// undone with every platform kept, and the bytes without the extra platforms are those of a station of two.
#[test]
fn t4517_two_islands_on_four_tracks_keep_every_platform() {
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
    assert_eq!(keys.len(), 4);
    assert_eq!(a.w.net.node_platforms(m).count(), 2, "the tool lays the two outer ones");
    let two = bytes(&a);
    assert!(!two.windows(4).any(|x| x == b"LPX1"), "two platforms: no block");

    let on = |i: usize| PlatformAt::On { piece: e, key: keys[i], along: Where::Mid(mid), face: 0 };
    let d = a.w.net.station_data(m).unwrap();
    let at = PlatformsAt(vec![on(0), on(1), on(2), on(3)]);
    assert_eq!(a.run(Op::Station { node: m, data: Some(StationData { at: at.clone(), ..d }) }), 0, "{}", a.issues());
    let net = &a.w.net;
    let ids: Vec<u32> = net.node_platforms(m).map(|x| x.0 .0).collect();
    assert_eq!(ids.len(), 4);
    assert!(ids.iter().all(|&p| net.platform(crate::track::net::PlatformId(p)).is_some_and(|x| x.node == m)));
    assert_eq!(net.station_data(m).unwrap().at, at);
    assert_eq!(net.platform_len(m), 200);
    assert_eq!(net.platform_tracks(m), 4, "one platform track each");
    let tracks: Vec<_> = net.piece_tracks(e).collect();
    let stops: Vec<_> = tracks.iter().map(|&t| net.stop_point(m, 0, t)).collect();
    assert!(stops.iter().all(|s| s.is_some()), "a stop point on every track: {stops:?}");
    let mut platforms: Vec<_> = stops.iter().map(|s| s.unwrap().platform).collect();
    platforms.sort();
    platforms.dedup();
    assert_eq!(platforms.len(), 4, "each its own platform");

    // saved, loaded, the same bytes again
    let four = bytes(&a);
    assert!(four.windows(4).any(|x| x == b"LPX1"));
    let mut b = api();
    assert!(b.load(&four));
    let m2 = anchors(&b)[0];
    assert_eq!(b.w.net.station_data(m2).unwrap().at, at);
    assert_eq!(bytes(&b), four);
    // another frame: every platform's middle follows the piece
    let to = if a.w.net.frame_kind == crate::track::frame::FrameKind::Merc { crate::track::frame::FrameKind::Lcc } else { crate::track::frame::FrameKind::Merc };
    let mut c = api();
    assert!(c.load(&crate::track::save::convert_frame(&four, to).unwrap()));
    let m3 = anchors(&c)[0];
    let mids: Vec<f64> = c.w.net.station_data(m3).unwrap().at.all().map(|p| match p { PlatformAt::On { along: Where::Mid(m), .. } => *m, _ => f64::NAN }).collect();
    assert_eq!(mids.len(), 4);
    assert!(mids.windows(2).all(|w| w[0] == w[1]) && mids[0] > 0.0, "{mids:?}");

    // undone to the two, and done again
    assert_eq!(a.undo(), 0);
    assert_eq!(bytes(&a), two);
    assert_eq!(a.redo(), 0);
    assert_eq!(bytes(&a), four);
    assert_eq!(a.w.net.station_data(m).unwrap().at, at);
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

/// T-4517 review: a track added to a piece (still in the blueprint) beside an anchor of four platforms leaves it priced on
/// its four tracks, as Construct will keep them, and what Construct charges for it is nothing.
#[test]
fn t4517_a_planned_track_beside_four_platforms_keeps_the_price_on_four() {
    let (mut a, m, e, _, keys) = four_platform_anchor();
    a.allow_invariant_breaks();
    assert_eq!(a.w.net.station_tracks(m), 4);
    let mut d = a.w.net.edge_data(e).unwrap();
    {
        use crate::track::compile::WAY_AB;
        use crate::track::net::{Join, Tracks};
        use crate::track::tracks::TrackRec;
        let mut recs = d.tracks.recs().to_vec();
        recs.push(TrackRec { key: 9, way: WAY_AB, partner: None, join: [Join::Auto; 2], end: [0; 2], planned: true, held: false, set: true, opened: 0, off: None });
        d.tracks = Tracks::from_recs(recs);
    }
    assert_eq!(a.run(lay_piece(&a.w.net, e, d)), 0, "{}", a.issues());
    let net = &a.w.net;
    assert!(net.edge_planned(e), "a track in the blueprint");
    assert_eq!(net.platform_tracks_now(m), 4, "as built");
    assert_eq!(net.station_tracks(m), 4, "as Construct leaves it: the extra platforms stay");
    assert_eq!(net.node_platforms(m).count(), 4);
    assert!(keys.len() == 4);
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

/// T-4517 review: an `LPX1` place that no longer resolves is counted as unread, the platforms that do resolve are kept.
#[test]
fn t4517_a_platform_place_that_does_not_resolve_is_unread() {
    let (a, m, _, _, _) = four_platform_anchor();
    let mut four = bytes(&a);
    let p = four.windows(4).rposition(|x| x == b"LPX1").unwrap();
    assert_eq!((four[p + 4], four[p + 6]), (1, 2), "one node with two places");
    four[p + 8] = 100; // the first place's slot: no such track
    let (net, unread) = crate::track::save::decode_read(&four).unwrap();
    assert_eq!(unread, 1);
    assert_eq!(net.station_data(m).unwrap().at.len(), 3);
}

/// The delete tool's ghost (`removal_spans`, `track_removal_spans`) is what its click removes, and every removal undoes
/// to the bit:
/// - T-4870: on the anchor's piece (whole, or picked among several) the track left is the piece less the spans: the
///   anchor's platform and the end stations' pieces laid back are kept; the stub left is refused and shows nothing.
///   Beside a through station split into the track (kind 4), the trim past its platform.
/// - T-5123: a segment between anchor stations (`delete_parts` with `parts`) stops at the stations, leaving them and the
///   other segments intact; one track at a time (`delete_track_parts`) also stops there and steps 4 -> 3 -> 2 -> 1.
/// - T-5164, the per-track rule, on 4 tracks with platforms on 0 and 3: a bare track goes straight through the station
///   with no split; a platform track keeps a 4 m stub past the platform; all tracks leave a stub of only the platform
///   tracks, itself refused (`StationTrack`). One track beside a spread island trims to 4 m past the platform (inside
///   the old S), without `NoRoomToSpread`; one track on one side of a 4-track `by_track` node station goes as at an
///   anchor on that side (its home piece), leaving the other side whole, instead of failing with `Tracks`.
#[test]
fn t4870_removal_spans_are_what_goes() {
    use crate::track::compile::{WAY_AB, WAY_BA};
    use crate::track::net::{Join, PlatformAt, PlatformsAt, StationData, Tracks};
    use crate::track::tracks::TrackRec;
    let total = |a: &TrackApi| pieces(a).iter().map(|&e| a.w.net.edge_len[e as usize]).sum::<f64>();
    let Placed { mut a, piece, w, e, m, .. } = placed();
    let len = a.w.net.edge_len[piece as usize];
    for one in [true, false] {
        let s = a.removal_spans(&[piece], &[], &[], one);
        assert!(s.len() == 6 && s.chunks(3).all(|c| c[0] == piece as f64), "two stretches, either side of the anchor: {s:?}");
        // (the end stations' platforms lie off it, past the line's turnbacks, so all of it goes but the anchor's)
        assert!(s[1] == 0.0 && s[5] == len, "{s:?}");
        assert!(s[2] < len / 2.0 - 100.0 && s[4] > len / 2.0 + 100.0, "the anchor keeps its platform: {s:?}");
        let gone: f64 = s.chunks(3).map(|c| c[2] - c[1]).sum();
        let before = total(&a);
        assert_eq!(if one { a.delete_edge(piece) } else { a.delete_pieces(&[piece], &[]) }, 0, "{}", a.issues());
        assert!((before - total(&a) - gone).abs() < 10.0, "what went, {} m, is what the ghost showed, {gone} m", before - total(&a));
        assert!([w, e].iter().all(|&s| a.w.net.node_platforms(s).count() == 2), "the end stations keep their platforms");
        let (on, _) = a.w.net.anchor_of(m).unwrap();
        assert!(a.removal_spans(&[on], &[], &[], true).is_empty() && a.issue_kinds() == "StationTrack", "the stub alone is refused");
        assert_eq!(a.undo(), 0, "{}", a.issues());
    }
    let mut a = api();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(4000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    assert_eq!(a.add_station(4, pieces(&a)[0], 2000.0, 30.0, 200, "M".into()), 0, "{}", a.issues());
    let p = *pieces(&a).iter().find(|&&e| a.w.net.node_x[a.w.net.edge_a[e as usize] as usize] < 1.0 || a.w.net.node_x[a.w.net.edge_b[e as usize] as usize] < 1.0).unwrap();
    let s = a.removal_spans(&[p], &[], &[], true);
    let plen = a.w.net.edge_len[p as usize];
    assert!(s.len() == 3 && (plen - (s[2] - s[1]) - 104.0).abs() < 2.5, "the piece less the platform's half and 4 m: {s:?} of {plen}");
    let before = total(&a);
    assert_eq!(a.delete_edge(p), 0, "{}", a.issues());
    assert!((before - total(&a) - (s[2] - s[1])).abs() < 2.5, "what went: {}", before - total(&a));

    // T-5123
    let mut a = api();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(4000.0, 0.0)), &[], 4, false), 0, "{}", a.issues());
    let piece = pieces(&a)[0];
    assert_eq!(a.add_station(3, piece, 1000.0, 0.0, 200, "S1".into()), 0, "{}", a.issues());
    assert_eq!(a.add_station(3, piece, 3000.0, 0.0, 200, "S2".into()), 0, "{}", a.issues());
    let ancs = anchors(&a);
    assert_eq!(ancs.len(), 2, "two anchor stations on the 4-track piece");
    let start = bytes(&a);

    // (1) Whole-bundle segment removal between S1 and S2 (part 1)
    let spans = a.removal_spans(&[piece], &[1], &[], false);
    assert_eq!(spans.len(), 3, "only the one segment between S1 and S2: {spans:?}");
    assert_eq!(spans[0], piece as f64);
    assert!(spans[1] > 1095.0 && spans[1] < 1120.0 && spans[2] > 2880.0 && spans[2] < 2905.0, "stops at S1 and S2: {spans:?}");
    let before = total(&a);
    assert_eq!(a.delete_parts(&[piece], &[1], &[]), 0, "{}", a.issues());
    // T-5816: the edit's own answer is the ghost's stretch, with no track left on it
    assert_eq!(a.removal_done(), [spans.clone(), vec![0.0]].concat());
    assert!((before - total(&a) - (spans[2] - spans[1])).abs() < 5.0, "removed length matches ghost");
    assert_eq!(pieces(&a).len(), 2, "parts 0 and 2 remain as two separate pieces");
    for &m in &ancs {
        let (on, _) = a.w.net.anchor_of(m).expect("station still anchored on track");
        assert_eq!(a.w.net.edge_tracks[on as usize], 4);
    }
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(bytes(&a), start, "undone to the bit");

    // (2) Single-track removal between S1 and S2 (part 1): 4 -> 3 -> 2 -> 1, leaving stations at 4 tracks
    let tspans = a.track_removal_spans(&[piece], &[0], &[1]);
    assert_eq!(tspans.len(), 3, "one span for single track between S1 and S2: {tspans:?}");
    assert_eq!(tspans[0], piece as f64);
    assert!(tspans[1] > 1100.0 && tspans[2] < 2900.0, "clears both stations and run-out: {tspans:?}");
    assert_eq!(a.delete_track_parts(&[piece], &[0], &[1]), 0, "{}", a.issues());
    assert_eq!(a.removal_done(), [tspans.clone(), vec![3.0]].concat(), "the stretch keeps 3 of its 4 tracks");
    assert_ne!(a.delete_track_parts(&[piece; 4], &[0, 1, 2, 3], &[1; 4]), 0, "every track of a stretch is refused");
    assert!(a.removal_done().is_empty(), "a refused removal took nothing");
    let mid = *pieces(&a).iter().find(|&&e| a.w.net.edge_tracks[e as usize] == 3).expect("middle segment is now 3 tracks");
    assert!((a.w.net.edge_len[mid as usize] - (tspans[2] - tspans[1])).abs() < 5.0, "cut length matches ghost");
    for &m in &ancs {
        let (on, _) = a.w.net.anchor_of(m).expect("station still anchored");
        assert_eq!(a.w.net.edge_tracks[on as usize], 4, "station piece keeps all 4 tracks");
    }
    // Remove two more tracks from the middle segment: 3 -> 2 -> 1
    assert_eq!(a.delete_track_parts(&[mid], &[0], &[]), 0, "{}", a.issues());
    assert_eq!(a.w.net.edge_tracks[mid as usize], 2);
    assert_eq!(a.delete_track_parts(&[mid], &[0], &[]), 0, "{}", a.issues());
    assert_eq!(a.w.net.edge_tracks[mid as usize], 1);
    for _ in 0..3 {
        assert_eq!(a.undo(), 0, "{}", a.issues());
    }
    assert_eq!(bytes(&a), start, "all three single-track removals undone to the bit");

    // T-5164 on 4 tracks with a 2-platform anchor station
    let mut a = api();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(4000.0, 0.0)), &[], 4, false), 0, "{}", a.issues());
    let piece = pieces(&a)[0];
    let len = a.w.net.edge_len[piece as usize];
    assert_eq!(a.add_station(3, piece, 2000.0, 0.0, 200, "S".into()), 0, "{}", a.issues());
    let m = anchors(&a)[0];
    assert_eq!(a.w.net.node_platforms(m).count(), 2, "platforms on outer tracks 0 and 3");
    let start = bytes(&a);

    // (a) Bare track 1 goes straight through S with zero splits
    let bare_spans = a.track_removal_spans(&[piece], &[1], &[]);
    assert_eq!(bare_spans.len(), 3, "single unbroken span: {bare_spans:?}");
    assert!(bare_spans[1] < 1.0 && (bare_spans[2] - len).abs() < 1.0, "full piece: {bare_spans:?}");
    assert_eq!(a.delete_tracks(&[piece], &[1]), 0, "{}", a.issues());
    assert_eq!(pieces(&a).len(), 1, "zero splits for bare track");
    assert_eq!(a.w.net.edge_tracks[piece as usize], 3);
    assert_eq!(a.w.net.node_platforms(m).count(), 2, "station platforms intact");
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(bytes(&a), start, "bare track removal undone to the bit");

    // (b) Platform track 0 keeps S + 4 m stub (208 m) as 4-track, outer stretches become 3-track
    let plat_spans = a.track_removal_spans(&[piece], &[0], &[]);
    assert_eq!(plat_spans.len(), 6, "two outer spans around stub: {plat_spans:?}");
    assert!((plat_spans[2] - 1896.0).abs() < 4.0 && (plat_spans[4] - 2104.0).abs() < 4.0, "4 m stub: {plat_spans:?}");
    assert_eq!(a.delete_tracks(&[piece], &[0]), 0, "{}", a.issues());
    let (stub, _) = a.w.net.anchor_of(m).expect("station still anchored");
    assert_eq!(a.w.net.edge_tracks[stub as usize], 4, "stub keeps 4 tracks");
    assert!((a.w.net.edge_len[stub as usize] - 208.0).abs() < 5.0, "stub length ~208 m: {}", a.w.net.edge_len[stub as usize]);
    assert_eq!(pieces(&a).iter().filter(|&&e| a.w.net.edge_tracks[e as usize] == 3).count(), 2, "both outer stretches 3-track");
    // Platform track on stub alone is refused with StationTrack; bare track on stub succeeds!
    assert_eq!(a.delete_tracks(&[stub], &[0]), 1, "platform track on stub refused");
    assert_eq!(a.issue_kinds(), "StationTrack");
    assert_eq!(a.delete_tracks(&[stub], &[1]), 0, "bare track on stub succeeds: {}", a.issues());
    assert_eq!(a.w.net.edge_tracks[stub as usize], 3);
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(bytes(&a), start, "undone to the bit");

    // (c) Delete ALL tracks leaves a 2-track stub of ONLY platform tracks; deleting that stub refuses with StationTrack
    assert_eq!(a.delete_edge(piece), 0, "{}", a.issues());
    assert_eq!(pieces(&a).len(), 1, "only the stub remains");
    let (stub, _) = a.w.net.anchor_of(m).expect("station still anchored on stub");
    assert_eq!(a.w.net.edge_tracks[stub as usize], 2, "bare tracks dropped, only 2 platform tracks kept");
    assert!((a.w.net.edge_len[stub as usize] - 208.0).abs() < 5.0, "stub length ~208 m: {}", a.w.net.edge_len[stub as usize]);
    assert_eq!(a.delete_edge(stub), 1, "only platform tracks left: refused");
    assert_eq!(a.issue_kinds(), "StationTrack");
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(bytes(&a), start, "all-track delete undone to the bit");

    // T-5164 beside a spread island
    let mut a = api();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(4000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let e = pieces(&a)[0];
    assert_eq!(a.add_station_as(3, e, 2000.0, 0.0, 200, "Isl".into(), super::stations::TEMPLATE_ISLAND, 2, 2000.0, 0.0), 0, "{}", a.issues());
    let m = anchors(&a)[0];
    assert!(!a.w.net.station_spread(m).unwrap().is_empty(), "station has an island spread");
    let start = bytes(&a);

    // Part 1 (east of island): keeps 4 m stub past platform (inside old S-curve), reduces east stretch to single track
    let spans = a.track_removal_spans(&[e], &[0], &[1]);
    assert_eq!(spans.len(), 3, "{spans:?}");
    assert!((spans[1] - 2104.0).abs() < 4.0, "starts 4 m past platform end, not past S-curve: {spans:?}");
    assert_eq!(a.delete_track_parts(&[e], &[0], &[1]), 0, "{}", a.issues());
    assert_eq!(a.w.net.node_platforms(m).count(), 2, "island keeps both platforms");
    assert_eq!(pieces(&a).iter().filter(|&&p| a.w.net.edge_tracks[p as usize] == 1).count(), 1, "east stretch is single track");
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(bytes(&a), start, "part removal undone to the bit");

    // Whole piece single-track removal: keeps 208 m 2-track stub at island, both sides become single track
    assert_eq!(a.delete_tracks(&[e], &[0]), 0, "{}", a.issues());
    let (stub, _) = a.w.net.anchor_of(m).expect("island still anchored");
    assert_eq!(a.w.net.edge_tracks[stub as usize], 2);
    assert!((a.w.net.edge_len[stub as usize] - 208.0).abs() < 5.0, "stub ~208 m: {}", a.w.net.edge_len[stub as usize]);
    assert_eq!(pieces(&a).iter().filter(|&&p| a.w.net.edge_tracks[p as usize] == 1).count(), 2);
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(bytes(&a), start, "whole removal undone to the bit");

    // T-5164 on one side of a node station
    let mut a = api();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 4, false), 0, "{}", a.issues());
    let m = node_near(&a, 2000.0, 0.0);
    assert_eq!(a.add_route(&ends([1.0, m as f64, 0.0, 0.0, 0.0], free(4000.0, 0.0)), &[], 4, false), 0, "{}", a.issues());
    let all = pieces(&a);
    assert_eq!(all.len(), 2);
    for &e in &all {
        let mut d = a.w.net.edge_data(e).unwrap();
        d.tracks = Tracks::from_recs((0..4).map(|s| TrackRec { key: s as u8, way: [WAY_AB, WAY_AB, WAY_BA, WAY_BA][s], partner: None, join: [Join::Auto; 2], end: [0; 2], planned: false, held: false, set: true, opened: 0, off: None }).collect());
        // T-6583: The removal fixture replaces the four track records.
        assert_eq!(a.run(Op::Edge { id: e, data: Some(d) }), 0, "{}", a.issues());
    }
    let e1 = all[0];
    let at = PlatformsAt(vec![
        PlatformAt::On { piece: e1, key: 0, along: crate::track::net::Where::End(1), face: 0 },
        PlatformAt::On { piece: e1, key: 3, along: crate::track::net::Where::End(1), face: 0 },
    ]);
    let st = StationData { platform: 200, name: "M".into(), named: false, built: false, off: false, upgrades: 0, berth: None, day: 0, one: 0, fare: 0, own: String::new(), road: None, at, id: None };
    assert_eq!(a.run(Op::Station { node: m, data: Some(st) }), 0, "{}", a.issues());
    let start = bytes(&a);

    let home = a.w.net.home_of(m).map(|h| h.0);
    assert_eq!(home, Some(e1), "M stands on the first piece (T-5861)");
    for slot in [0u8, 1u8] {
        assert_eq!(a.delete_tracks(&[e1], &[slot]), 0, "slot {slot} on one side of node station: {}", a.issues());
        // (on its home piece a platform track keeps its stub at M, and a bare one goes straight through, T-5164)
        let near = a.w.net.home_of(m).unwrap().0;
        assert_eq!(a.w.net.edge_tracks[near as usize], if slot == 0 { 4 } else { 3 }, "slot {slot}: M's own side");
        for &c in a.w.net.node_ports[m as usize].ends() {
            if c >> 1 != near {
                assert_eq!(a.w.net.edge_tracks[(c >> 1) as usize], 4, "the far side of M stays 4-track");
            }
        }
        assert_eq!(pieces(&a).iter().filter(|&&e| a.w.net.edge_tracks[e as usize] == 3).count(), 1, "outer stretch dropped to 3 tracks");
        assert_eq!(a.undo(), 0, "{}", a.issues());
        assert_eq!(bytes(&a), start, "undone to the bit");
    }
}

/// T-5430: one track removed at an anchor station (`delete_station_track` with `at`, the delete tool's One track click
/// on its stretch), on 4 tracks with platforms on 0 and 3: a platform's track goes through it with its platform while
/// the station keeps another, and the last platform's track keeps its stretch as without `at` (T-5232); a bare track
/// picked on one side (`parts`) runs on through it. The station stays; every edit undoes to the bit.
#[test]
fn t5430_track_at_anchor_station_goes_through() {
    let mut a = api();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(4000.0, 0.0)), &[], 4, false), 0, "{}", a.issues());
    let piece = pieces(&a)[0];
    let len = a.w.net.edge_len[piece as usize];
    assert_eq!(a.add_station(3, piece, 2000.0, 0.0, 200, "S".into()), 0, "{}", a.issues());
    let m = anchors(&a)[0];
    assert_eq!(a.w.net.node_platforms(m).count(), 2);
    let start = bytes(&a);
    let whole = |sp: &[f64]| sp.len() == 3 && sp[1] < 1.0 && (sp[2] - len).abs() < 1.0;

    // platform track 0 at S: through, its platform with it
    assert_eq!(a.track_removal_spans(&[piece], &[0], &[]).len(), 6, "without S its stretch is kept");
    let sp = a.station_track_removal_spans(&[piece], &[0], &[], m);
    assert!(whole(&sp), "{sp:?} {}", a.issues());
    assert_eq!(a.delete_station_track(&[piece], &[0], &[], m), 0, "{}", a.issues());
    assert_eq!((pieces(&a).len(), a.w.net.edge_tracks[piece as usize]), (1, 3), "no splits, one track fewer");
    assert_eq!(a.w.net.node_platforms(m).count(), 1, "S keeps its other platform");
    assert_eq!(a.w.net.anchor_of(m).map(|x| x.0), Some(piece), "S still stands on the piece");
    // the last platform's track (now slot 2) keeps its stretch, as without S: the click there is the station's
    let last = a.station_track_removal_spans(&[piece], &[2], &[], m);
    assert_eq!(last, a.track_removal_spans(&[piece], &[2], &[]));
    assert_eq!(last.len(), 6, "{last:?}");
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(bytes(&a), start, "undone to the bit");

    // bare track 1 picked past S (part 1): stops at S without it, runs on through with it
    let past = a.track_removal_spans(&[piece], &[1], &[1]);
    assert!(past.len() == 3 && past[1] > 1000.0, "{past:?}");
    let sp = a.station_track_removal_spans(&[piece], &[1], &[1], m);
    assert!(whole(&sp), "{sp:?} {}", a.issues());
    assert_eq!(a.delete_station_track(&[piece], &[1], &[1], m), 0, "{}", a.issues());
    assert_eq!((pieces(&a).len(), a.w.net.node_platforms(m).count()), (1, 2), "no splits, both platforms kept");
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(bytes(&a), start, "undone to the bit");
}

/// T-5232: deleting bare northern track beside a staggered lower-track station cuts cleanly past the northern
/// platform (even inside the lower station's longitudinal span) without StationTrack or PlatformJoint.
#[test]
fn t5232_delete_bare_northern_track_beside_staggered_lower_station() {
    use super::draw::TEMPLATE_SIDE;

    let mut a = api();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(3000.0, 0.0)), &[], 4, false), 0, "{}", a.issues());
    let piece = pieces(&a)[0];
    let len = a.w.net.edge_len[piece as usize];
    let k = a.w.net.k_at(0.0);
    // Staggered stations: North on tracks 0 & 1 at mid=1350 ([1250..1450]), Lower on tracks 2 & 3 at mid=1500 ([1400..1600])
    assert_eq!(a.add_station_as(3, piece, 1350.0, 6.0 * k, 200, "North".into(), TEMPLATE_SIDE, 2, 1350.0, 6.0 * k), 0, "{}", a.issues());
    let k3 = a.w.net.edge_recs[piece as usize].recs()[3].key;
    let (lx, ly, _) = a.w.net.track_pos_at(piece, k3, 1500.0);
    assert_eq!(a.add_station_as(3, piece, lx, ly, 200, "Lower".into(), TEMPLATE_SIDE, 2, lx, ly), 0, "{}", a.issues());
    let ms = anchors(&a);
    assert_eq!(ms.len(), 2, "two staggered anchor stations");
    let start = bytes(&a);

    // (a) Delete bare northern track 0 east of North (parts 1 & 2, passing straight through Lower at [1400..1600])
    let spans = a.track_removal_spans(&[piece, piece], &[0, 0], &[1, 2]);
    assert_eq!(spans.len(), 3, "single span east of North: {spans:?}");
    assert!((spans[1] - 1454.0).abs() < 4.0 && (spans[2] - len).abs() < 1.0, "starts right past North, not blocked by Lower: {spans:?}");
    assert_eq!(a.delete_track_parts(&[piece, piece], &[0, 0], &[1, 2]), 0, "{}", a.issues());
    for &m in &ms {
        assert!(a.w.net.anchor_of(m).is_some(), "station {m} stays anchored");
    }
    // Save/load round-trips cleanly with Lower straddling the bare-track count-change node
    let saved = bytes(&a);
    let mut reloaded = api();
    assert!(reloaded.load(&saved), "reload after staggered bare-track delete");
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(bytes(&a), start, "undone to the bit");

    // (b) Delete ALL tracks on the whole piece: keeps both staggered stations' platforms, drops bare stretches
    assert_eq!(a.delete_edge(piece), 0, "{}", a.issues());
    for &m in &ms {
        assert!(a.w.net.anchor_of(m).is_some(), "station {m} stays anchored");
    }
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(bytes(&a), start, "all-track delete undone to the bit");
}

/// T-5390: `track_removal_lines` and `removal_parts_lines` report every active line whose path uses a removed
/// `(edge, slot, part)` — as broken (1) when no route remains or rerouted (2) when another track/way exists —
/// and never falsely flag lines on untouched parts or untouched parallel tracks.
#[test]
fn t5390_removal_lines_reports_active_track_users_and_ignores_untouched() {
    use super::draw::TEMPLATE_SIDE;
    use crate::track::net::{path_edge, path_key, path_part};

    let mut a = api();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(3000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let piece = pieces(&a)[0];
    assert_eq!(a.set_tracks_way(&[piece, piece], &[0, 1], &[3, 3]), 0, "{}", a.issues());
    assert_eq!(a.add_station_as(3, piece, 700.0, 0.0, 200, "S1".into(), TEMPLATE_SIDE, 2, 700.0, 0.0), 0, "{}", a.issues());
    assert_eq!(a.add_station_as(3, piece, 2300.0, 0.0, 200, "S2".into(), TEMPLATE_SIDE, 2, 2300.0, 0.0), 0, "{}", a.issues());
    let ms = anchors(&a);
    assert_eq!(ms.len(), 2);
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &ms, 4, 2, 1, 30.0, 120.0, 6, 0x1155cc, "Express".into()), 0, "{}", a.issues());
    assert!(!a.w.net.line_broken[l as usize], "line runs");

    let all_entries: Vec<_> = a
        .w
        .net
        .line_path(l)
        .iter()
        .copied()
        .chain(a.w.net.back_run(l).into_iter().flat_map(|(_, p)| p))
        .collect();
    // Pick a 2-track piece traversed by the line (between the two stations, not a crossover).
    let &(mid, mid_part) = &all_entries
        .iter()
        .map(|&p| (path_edge(p), path_part(p)))
        .find(|&(e, _)| a.w.net.edge_tracks[e as usize] == 2 && a.w.net.edge_len[e as usize] > 400.0)
        .expect("long 2-track middle piece");
    let used_slots: Vec<u8> = (0..2u8)
        .filter(|&s| {
            let key = a.w.net.edge_recs[mid as usize].recs()[s as usize].key;
            all_entries.iter().any(|&p| path_edge(p) == mid && path_key(p) == key && path_part(p) == mid_part)
        })
        .collect();
    assert!(!used_slots.is_empty(), "line uses at least one slot on mid piece {mid}");
    let parts_arg: Vec<u32> = if a.w.net.stops_cut_on(mid).next().is_none() { vec![] } else { vec![mid_part] };

    // Removing any used track slot on `mid` flags Express (reroutes = 2, or breaks = 1); removing all tracks breaks it (1).
    for &slot in &used_slots {
        let sp = a.track_removal_spans(&[mid], &[slot], &parts_arg);
        let got = a.track_removal_lines(&[mid], &[slot], &parts_arg);
        if got.is_empty() {
            let r = a.delete_track_parts(&[mid], &[slot], &parts_arg);
            panic!("used slot {slot} on piece {mid} part {mid_part} returned []: spans={sp:?}, del_rc={r}, issues={}, line_broken={}", a.issues(), a.w.net.line_broken[l as usize]);
        }
        assert!(
            got == vec![l as f64, 0.0, 2.0, 0.0] || got == vec![l as f64, 0.0, 1.0, 0.0],
            "used slot {slot} on piece {mid} part {mid_part} must flag Express: {got:?}"
        );
    }
    assert_eq!(a.removal_parts_lines(&[mid], &parts_arg, &[]), vec![l as f64, 0.0, 1.0, 0.0], "whole middle piece breaks line");

    // Any piece outside the line's path is never flagged.
    for e in pieces(&a) {
        if all_entries.iter().any(|&p| path_edge(p) == e) || a.w.net.stops_cut_on(e).next().is_some() {
            continue;
        }
        assert!(a.removal_lines(&[e], &[]).is_empty(), "untouched piece {e} must not flag Express");
    }

    // On a 4-track corridor where a line only uses tracks 0 & 1, deleting unused tracks 2 or 3 does not flag it.
    let mut b = api();
    assert_eq!(b.add_route(&ends(free(0.0, 0.0), free(3000.0, 0.0)), &[], 4, false), 0, "{}", b.issues());
    let p4 = pieces(&b)[0];
    assert_eq!(b.set_tracks_way(&[p4, p4], &[0, 1], &[3, 3]), 0, "{}", b.issues());
    let k = b.w.net.k_at(0.0);
    assert_eq!(b.add_station_as(3, p4, 700.0, 6.0 * k, 200, "A".into(), TEMPLATE_SIDE, 2, 700.0, 6.0 * k), 0, "{}", b.issues());
    assert_eq!(b.add_station_as(3, p4, 2300.0, 6.0 * k, 200, "B".into(), TEMPLATE_SIDE, 2, 2300.0, 6.0 * k), 0, "{}", b.issues());
    let m4 = anchors(&b);
    let l4 = b.new_line_id();
    assert_eq!(b.set_line_with_trains(l4, &m4, 4, 2, 1, 30.0, 120.0, 6, 0x1155cc, "North".into()), 0, "{}", b.issues());
    let entries4: Vec<_> = b
        .w
        .net
        .line_path(l4)
        .iter()
        .copied()
        .chain(b.w.net.back_run(l4).into_iter().flat_map(|(_, p)| p))
        .collect();
    let &(mid4, part4) = &entries4
        .iter()
        .map(|&p| (path_edge(p), path_part(p)))
        .find(|&(e, _)| b.w.net.edge_tracks[e as usize] == 4 && b.w.net.edge_len[e as usize] > 400.0)
        .expect("long 4-track middle piece");
    let parts4: Vec<u32> = if b.w.net.stops_cut_on(mid4).next().is_none() { vec![] } else { vec![part4] };
    for slot in 0..4u8 {
        let key = b.w.net.edge_recs[mid4 as usize].recs()[slot as usize].key;
        let used = entries4.iter().any(|&p| path_edge(p) == mid4 && path_key(p) == key && path_part(p) == part4);
        let got = b.track_removal_lines(&[mid4], &[slot], &parts4);
        if used {
            assert!(!got.is_empty(), "used slot {slot} on 4-track piece {mid4} must flag North");
        } else {
            assert!(got.is_empty(), "unused slot {slot} on 4-track piece {mid4} must not flag North: {got:?}");
        }
    }
}

/// T-5446: a station inside a piece (an anchor) moves with a drag as a station at a node does, whatever else moves with
/// it: alone, with one end of its piece (laid again), with both (the piece moves whole), or with another anchor on the
/// same piece (the one in front first). Each ends where the drag puts it, on its piece; the line stays whole, and every
/// move undoes to the bit, cash included.
#[test]
fn t5446_anchor_moves_with_any_pick() {
    let dx = 900.0;
    for shape in ["alone", "with E", "with W", "with W and E", "with N"] {
        // (one-platform ends turn trains at the platform with no throat, so W - E stays one piece whose ends are the
        // stations: a two-platform end's loop would put a Y 220 m in, which a 900 m drag of W or E folds back over)
        let mut a = api();
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(4000.0, 0.0)), &[], 1, false), 0, "{}", a.issues());
        let (w, e) = (node_near(&a, 0.0, 0.0), node_near(&a, 4000.0, 0.0));
        for n in [w, e] {
            let (x, y) = (a.w.net.node_x[n as usize], a.w.net.node_y[n as usize]);
            a.set_station_one(&[x, y]);
            assert_eq!(a.add_station(1, n, x, y, 200, "S".into()), 0, "{}", a.issues());
        }
        a.set_station_one(&[]);
        let l = a.w.net.alloc_line();
        assert_eq!(a.set_line_with_trains(l, &[w, e], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
        let piece = piece_at(&a, 2000.0);
        a.set_station_one(&[2000.0, 0.0]);
        assert_eq!(a.add_station(3, piece, 2000.0, 30.0, 200, "M".into()), 0, "{}", a.issues());
        let m = anchors(&a)[0];
        a.set_station_one(&[1000.0, 0.0]);
        assert_eq!(a.add_station(3, piece, 1000.0, 0.0, 200, "N".into()), 0, "{}", a.issues());
        a.set_station_one(&[]);
        let n = anchors(&a).into_iter().find(|&k| k != m).unwrap();
        let nodes: Vec<u32> = match shape {
            "alone" => vec![m],
            "with E" => vec![m, e],
            "with W" => vec![m, w],
            "with W and E" => vec![m, w, e],
            _ => vec![m, n],
        };
        let (start, cash) = (bytes(&a), a.cash());
        let at = |a: &TrackApi, k: u32| (a.w.net.node_x[k as usize], a.w.net.node_y[k as usize]);
        let was: Vec<(f64, f64)> = nodes.iter().map(|&k| at(&a, k)).collect();
        assert_eq!(a.move_nodes(&nodes, dx, 0.0), 0, "{shape}: {}", a.issues());
        for (&k, &(x, y)) in nodes.iter().zip(&was) {
            let (nx, ny) = at(&a, k);
            assert!((nx - x - dx).abs() < 0.5 && (ny - y).abs() < 0.5, "{shape}: node {k} at ({nx}, {ny}), from ({x}, {y})");
        }
        for k in [m, n] {
            let (on, mid) = a.w.net.anchor_of(k).unwrap();
            let (px, py, _) = crate::track::geom::pos_at(a.w.net.edge_pieces(on), mid);
            assert!((a.w.net.node_x[k as usize] - px).hypot(a.w.net.node_y[k as usize] - py) < 0.01, "{shape}: anchor {k} on its track");
        }
        assert!(line_ok(&a, l), "{shape}");
        assert_eq!(a.undo(), 0, "{}", a.issues());
        assert_eq!((bytes(&a), a.cash()), (start, cash), "{shape}: undone to the bit");
    }
}
