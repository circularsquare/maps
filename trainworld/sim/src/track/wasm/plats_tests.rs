//! T-4771 (stage 2a of notes/T-4758.md): a line's platform picks (`LineData::plats`), set here by hand since nothing
//! sets one yet: they follow their platforms where an edit renames those (Add a track shifting a station's slots, pieces
//! joined giving an anchor's tracks other keys), save by slot and load on the same tracks, and undo with the line.

use super::*;
use crate::track::net::{PlatformAt, StationData};
use crate::track::save;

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
    (0..n.node_count() as u32).filter(|&k| n.node_ok(k)).min_by(|&p, &q| d(p).total_cmp(&d(q))).unwrap()
}
fn at_node(a: &TrackApi, n: u32) -> [f64; 5] {
    [1.0, n as f64, a.w.net.node_x[n as usize], a.w.net.node_y[n as usize], 0.0]
}
fn piece(a: &TrackApi, m: u32, n: u32) -> u32 {
    let net = &a.w.net;
    (0..net.edge_count() as u32).find(|&e| net.edge_ok(e) && net.edge_a[e as usize] == m && net.edge_b[e as usize] == n).unwrap()
}
fn station(a: &mut TrackApi, n: u32) {
    let (px, py) = (a.w.net.node_x[n as usize], a.w.net.node_y[n as usize]);
    assert_eq!(a.add_station(1, n, px, py, 200, "S".into()), 0, "{}", a.issues());
}
fn line(a: &mut TrackApi, stops: &[u32]) -> u32 {
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, stops, 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    l
}
/// An anchor at `mid` on piece `e`, its platforms where `anchor_at` lays them.
fn anchor(a: &mut TrackApi, e: u32, mid: f64) -> u32 {
    let (px, py, _) = crate::track::geom::pos_at(a.w.net.edge_pieces(e), mid);
    let s = a.w.net.alloc_node();
    assert_eq!(a.run(Op::Node { id: s, data: Some(crate::track::net::NodeData { x: px, y: py, level: 0, flying: false }) }), 0);
    let at = a.w.net.anchor_at(e, mid, 0);
    let st = StationData { platform: 200, name: "A".into(), named: false, built: false, off: false, upgrades: 0, berth: None, day: 0, one: 0, fare: 0, own: String::new(), road: None, at: at.into(), id: None };
    assert_eq!(a.run(Op::Station { node: s, data: Some(st) }), 0, "{}", a.issues());
    s
}
/// The places stop node `n`'s two axis platforms name.
fn places(a: &TrackApi, n: u32) -> [u8; 2] {
    a.w.net.station_data(n).unwrap().at.axis.map(|p| p.expect("both platforms").place())
}

/// Doubles W (0, 0) - X - M - Y - E (8000, 0), 2 km each, stations at W, M and E, single track X - Y bowed north (so X
/// and Y are junctions), a line W - M - E, and one Add a track on X - M: M's platforms by slot.
fn by_slot() -> (TrackApi, [u32; 5], u32) {
    let mut a = api();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    for k in 1..4 {
        let from = node_near(&a, 2000.0 * k as f64, 0.0);
        assert_eq!(a.add_route(&ends(at_node(&a, from), free(2000.0 * (k + 1) as f64, 0.0)), &[], 2, false), 0, "{}", a.issues());
    }
    let nodes = [0, 1, 2, 3, 4].map(|k| node_near(&a, 2000.0 * k as f64, 0.0));
    let [w, x, m, y, e] = nodes;
    assert_eq!(a.add_route(&ends(at_node(&a, x), at_node(&a, y)), &[4000.0, 400.0, 0.0, 0.0], 1, false), 0, "{}", a.issues());
    for n in [w, m, e] {
        station(&mut a, n);
    }
    let l = line(&mut a, &[w, m, e]);
    assert_eq!(a.add_track(&[piece(&a, x, m)], 0), 0, "{}", a.issue_kinds());
    assert!(a.w.net.by_track(m));
    (a, nodes, l)
}

/// A second Add a track, on the other side, shifts M's slots past the new track (M's axis runs against the pieces): the
/// picks there shift with them, and the undo puts them back with every byte.
#[test]
fn t4771_add_a_track_shifts_picks_with_their_platforms() {
    let (mut a, [_, _, m, y, _], l) = by_slot();
    let was = places(&a, m);
    a.w.net.line_plats[l as usize] = vec![(m, 0, was[0]), (m, 1, was[1])];
    let before = a.save();
    assert_eq!(a.add_track(&[piece(&a, m, y)], -1), 0, "{}", a.issue_kinds());
    let now = places(&a, m);
    assert_ne!(now, was, "M's slots moved");
    assert_eq!(a.w.net.line_plats(l), &[(m, 0, now[0]), (m, 1, now[1])]);
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_plats(l), &[(m, 0, was[0]), (m, 1, was[1])]);
    assert_eq!(a.save(), before);
}

/// Picks at an anchor on X - M, whose keys are out of slot order since Add a track (the new track slot 0, key 2), and
/// at M by slot: saved by slot, loaded on the same tracks, and written again byte for byte; a game with none writes no
/// `LPF1`.
#[test]
fn t4771_picks_save_by_slot_and_load_on_the_same_tracks() {
    let (mut a, [w, x, m, _, e], _) = by_slot();
    let xm = piece(&a, x, m);
    let s = anchor(&mut a, xm, 1000.0);
    let l = line(&mut a, &[w, s, m, e]);
    assert!(!save::encode(&a.w.net).windows(4).any(|x| x == b"LPF1"), "none: no block");
    let keys = places(&a, s);
    let recs = &a.w.net.edge_recs[xm as usize];
    assert!(keys.iter().any(|&k| recs.slot_of(k) != Some(k)), "a key out of slot order: {keys:?} on {recs:?}");
    a.w.net.line_plats[l as usize] = vec![(s, 0, keys[0]), (s, 1, keys[1]), (m, 1, places(&a, m)[1])];
    let bytes = save::encode(&a.w.net);
    assert!(bytes.windows(4).any(|x| x == b"LPF1"));
    let (back, unread) = save::decode_read(&bytes).unwrap();
    assert_eq!(unread, 0);
    let slots = |net: &crate::track::net::Network| -> Vec<(u32, u8, Option<u8>)> {
        net.line_plats(l).iter().map(|&(n, side, p)| (n, side, if n == s { net.edge_recs[xm as usize].slot_of(p) } else { Some(p) })).collect()
    };
    assert_eq!(slots(&back), slots(&a.w.net), "the same tracks");
    assert_eq!(save::encode(&back), bytes);
}

/// W - M drawn east and C - M drawn west, an anchor on C - M with picks on both its platforms, the pieces joined across
/// M (`unjoin_near`, as a platform lengthened over the joint): the anchor's tracks take the joined piece's keys and run
/// against their old way, and its picks name the same platforms, each on the other side; the undo puts them back.
#[test]
fn t4771_pieces_joined_rename_an_anchor_s_picks() {
    let mut a = api();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let m = node_near(&a, 2000.0, 0.0);
    assert_eq!(a.add_route(&ends(free(4000.0, 0.0), at_node(&a, m)), &[], 2, false), 0, "{}", a.issues());
    let (w, c) = (node_near(&a, 0.0, 0.0), node_near(&a, 4000.0, 0.0));
    station(&mut a, w);
    station(&mut a, c);
    let (wm, cm) = (piece(&a, w, m), piece(&a, c, m));
    let s = anchor(&mut a, cm, 1000.0);
    let l = line(&mut a, &[w, s, c]);
    let was = places(&a, s);
    a.w.net.line_plats[l as usize] = vec![(s, 0, was[0]), (s, 1, was[1])];
    let picks = a.w.net.line_plats(l).to_vec();
    let (ops, _) = a.unjoin_near(wm, 1990.0, 50.0).expect("W - M and C - M join across M");
    assert_eq!(a.run(Op::Batch(ops)), 0, "{}", a.issues());
    let joined = a.w.net.station_data(s).unwrap().at.axis;
    assert!(joined.iter().all(|p| matches!(p, Some(PlatformAt::On { piece, .. }) if *piece == wm)), "on the joined piece: {joined:?}");
    let now = places(&a, s);
    assert_eq!(a.w.net.line_plats(l), &[(s, 1, now[0]), (s, 0, now[1])], "from {picks:?}");
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(a.w.net.line_plats(l), &picks[..]);
}

/// A pick whose slot no wasm32 usize holds, or whose slot at a node station has no platform, is left unread, not read as
/// another track or platform.
#[test]
fn t4771_a_pick_on_no_track_or_platform_is_unread() {
    let (mut a, [w, x, m, _, e], _) = by_slot();
    let xm = piece(&a, x, m);
    let s = anchor(&mut a, xm, 1000.0);
    let l = line(&mut a, &[w, s, m, e]);
    let keys = places(&a, s);
    a.w.net.line_plats[l as usize] = vec![(s, 0, keys[0])];
    let mut bytes = save::encode(&a.w.net);
    let last = bytes.pop().unwrap();
    assert!(last < 0x80, "the slot is the block's last byte");
    bytes.extend([0x80, 0x80, 0x80, 0x80, 0x10]); // 1 << 32 reads as slot 0 through a 32-bit cast
    let (back, unread) = save::decode_read(&bytes).unwrap();
    assert_eq!((unread, back.line_plats(l).len()), (1, 0), "an anchor pick past usize");
    let held = places(&a, m);
    let none = (0..crate::track::tracks::MAX_TRACKS as u8).find(|k| !held.contains(k)).unwrap();
    a.w.net.line_plats[l as usize] = vec![(m, 0, none)];
    let (back, unread) = save::decode_read(&save::encode(&a.w.net)).unwrap();
    assert_eq!((unread, back.line_plats(l).len()), (1, 0), "a node pick with no platform at slot {none}");
}
