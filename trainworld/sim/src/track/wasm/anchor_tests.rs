//! T-4037 (track rework g3): a station placed inside a piece as an anchor (`add_station` kind 3) leaves the track
//! whole; a line stops and turns back there; it slides between its neighbours; a split or a join beside it and its
//! removal keep the lines over the piece in parts; every edit undoes to the bit.

use super::*;
use crate::track::net::{path_edge, path_part, PathEntry};

fn api() -> TrackApi {
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_cash(1e9);
    a
}
fn free(x: f64, y: f64) -> [f64; 5] {
    [0.0, 0.0, x, y, 0.0]
}
fn ends(a: [f64; 5], b: [f64; 5]) -> Vec<f64> {
    a.iter().chain(b.iter()).copied().collect()
}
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
    let piece = pieces(&a)[0];
    let (before, path0) = (bytes(&a), a.w.net.line_path(l).to_vec());
    assert_eq!(a.add_station(3, piece, 2000.0, 30.0, 200, "M".into()), 0, "{}", a.issues());
    let m = anchors(&a)[0];
    Placed { a, piece, w, e, m, l, before, path0 }
}

#[test]
fn t4037_anchor_placed_stops_turns_and_undoes() {
    let Placed { mut a, piece, w, e, m, l, before, path0 } = placed();
    let net = &a.w.net;
    assert_eq!(pieces(&a), [piece], "the track stays one piece");
    let (on, mid) = net.anchor_of(m).unwrap();
    assert!(on == piece && (mid - 2000.0).abs() < 2.1, "{mid}");
    assert_eq!(net.node_tracks(m), 2);
    assert_eq!(net.station_platforms(m).iter().flatten().count(), 2, "a platform on each track");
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
}

#[test]
fn t4037_anchor_slides_between_its_neighbours() {
    let Placed { mut a, piece, l, m, .. } = placed();
    assert_eq!(a.add_stop(l, m), 0, "{}", a.issues());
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
    // past the far end: as near as a platform may come to E's (200 m back from that track end)
    assert_eq!(a.move_node(m, 9000.0, 0.0), 0, "{}", a.issues());
    let len = a.w.net.edge_len[piece as usize];
    assert!(mid(&a) < len - 301.0 && mid(&a) > len - 302.0, "{} of {len}", mid(&a));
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
}

#[test]
fn t4037_split_and_join_beside_an_anchor() {
    let Placed { mut a, piece, l, m, .. } = placed();
    assert_eq!(a.add_stop(l, m), 0, "{}", a.issues());
    let start = bytes(&a);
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
    assert_eq!(pieces(&a).len(), 1, "joined");
    let (on, mid) = a.w.net.anchor_of(m).unwrap();
    assert!(a.w.net.edge_ok(on) && (mid - 2000.0).abs() < 2.5, "{on} {mid}");
    assert_eq!(parts_on(a.w.net.line_path(l), on), [0, 1]);
    assert!(line_ok(&a, l));
    agree(&a, "joined");
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(bytes(&a), split, "the join undone to the bit");
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(bytes(&a), start, "the split undone to the bit");
}

#[test]
fn t4037_anchor_removed_and_piece_reshaped() {
    let Placed { mut a, piece, w, e, m, l, path0, .. } = placed();
    assert_eq!(a.add_stop(l, m), 0, "{}", a.issues());
    let start = bytes(&a);
    // removed: the line loses the stop, its path whole again
    assert_eq!(a.remove_station(m), 0, "{}", a.issues());
    assert!(!a.w.net.node_ok(m) && anchors(&a).is_empty());
    assert_eq!(a.w.net.line_stops(l), &[w, e]);
    assert_eq!(a.w.net.line_path(l), &path0[..]);
    assert!(line_ok(&a, l));
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(bytes(&a), start, "undone to the bit");
    // W dragged off the line: the piece reshapes, the anchor keeps its chainage and its node goes with the track
    let mid = a.w.net.anchor_of(m).unwrap().1;
    assert_eq!(a.move_node(w, 0.0, 400.0), 0, "{}", a.issues());
    assert_eq!(a.w.net.anchor_of(m).unwrap(), (piece, mid));
    let (px, py, _) = crate::track::geom::pos_at(a.w.net.edge_pieces(piece), mid);
    assert!((a.w.net.node_x[m as usize] - px).hypot(a.w.net.node_y[m as usize] - py) < 0.01, "its node on the reshaped track");
    assert!(a.w.net.node_y[m as usize] > 150.0);
    assert!(line_ok(&a, l));
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(bytes(&a), start, "undone to the bit");
}

/// Her call 11-23: removing track never removes a station. The piece under an anchor is cut just past its platform
/// and only the rest goes, as a trimmed removal keeps a node station's platform on track (T-1161); the stub left is
/// refused (T-2797); every removal undoes to the bit.
#[test]
fn t4037_removing_the_track_keeps_the_anchor_on_a_stub() {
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
    assert!(long > 1890.0, "the part before it is untouched: {long} {}", reach(&a, 0));
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(bytes(&a), start, "undone to the bit");
    // the part from W to the anchor
    assert_eq!(a.delete_parts(&[piece], &[0], &[]), 0, "{}", a.issues());
    let (on, mid) = a.w.net.anchor_of(m).unwrap();
    assert!((mid - 104.0).abs() < 4.5 && a.w.net.edge_len[on as usize] > 1890.0, "the stub on the W side: {mid}");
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
    assert!(a.w.net.d_of_piece(piece).any(|d| d >= crate::track::derived::EXTRA_BASE), "the anchor cuts the piece in parts");
    assert!([l, back].iter().all(|&x| a.w.svc.lines[x as usize].running));
    for x in [l, back] {
        crate::track::capacity::update_is_whole(&mut a.w, &[x], Some((&[piece], &[m])));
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
    assert_eq!(net.station_data(m).unwrap().at, [None; 2], "by its node's axis");
    let mut b = api();
    assert!(b.load(&bytes(&a)));
}
