//! T-4033 (track rework stage c): line paths name tracks, so a piece may hold tracks of any ways, several of them one
//! way, and lines run on the one they name.

use crate::track::net::PathEntry;
use super::*;
use crate::track::net::{path_dir, path_edge, path_key};
use crate::track::tracks::TrackRec;

pub(super) fn api() -> TrackApi {
    let mut a = TrackApi::new(-73.985, 40.758, true);
    a.set_auto_crossovers(false);
    a.set_cash(1e9);
    a
}
pub(super) fn free(x: f64, y: f64) -> [f64; 5] {
    [0.0, 0.0, x, y, 0.0]
}
pub(super) fn ends(a: [f64; 5], b: [f64; 5]) -> Vec<f64> {
    a.iter().chain(b.iter()).copied().collect()
}
pub(super) fn node_near(a: &TrackApi, x: f64, y: f64) -> u32 {
    let n = &a.w.net;
    let d = |k: u32| (n.node_x[k as usize] - x).hypot(n.node_y[k as usize] - y);
    (0..n.node_count() as u32).filter(|&k| n.node_ok(k)).min_by(|&p, &q| d(p).total_cmp(&d(q))).unwrap()
}
pub(super) fn at_node(a: &TrackApi, n: u32) -> [f64; 5] {
    [1.0, n as f64, a.w.net.node_x[n as usize], a.w.net.node_y[n as usize], 0.0]
}
/// The piece of `tracks` tracks from node `m` east to node `n` (drawn west to east, so its end a is at `m`).
pub(super) fn piece(a: &TrackApi, m: u32, n: u32) -> u32 {
    let net = &a.w.net;
    (0..net.edge_count() as u32).find(|&e| net.edge_ok(e) && net.edge_a[e as usize] == m && net.edge_b[e as usize] == n).unwrap()
}

/// Doubles W (0, 0) - X - M - Y - E (8000, 0), 2 km each and drawn one by one, so every node between is a plain
/// joint, with end stations at W and E. Returns the api and the five nodes.
pub(super) fn chain() -> (TrackApi, [u32; 5]) {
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
    (a, ns)
}

/// Piece `e` laid again with tracks running `ways` (`WAY_*`, slots from the left looking a to b), the slots in
/// `loose` connecting to nothing at either end.
pub(super) fn lay(a: &mut TrackApi, e: u32, ways: &[u8], loose: &[usize]) {
    let mut d = a.w.net.edge_data(e).unwrap();
    let recs = ways
        .iter()
        .enumerate()
        .map(|(s, &way)| TrackRec { key: s as u8, way, partner: None, join: [if loose.contains(&s) { Join::Loose } else { Join::Auto }; 2], end: [0; 2], planned: false, held: false, only: 0, set: true, off: None })
        .collect();
    d.tracks = Tracks::from_recs(recs);
    assert_eq!(a.run(Op::Edge { id: e, data: Some(d) }), 0, "{}", a.issues());
}

fn line(a: &mut TrackApi, stops: &[u32]) -> u32 {
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, stops, 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    l
}

/// A line out on slot 2 of A B B A pieces and back on its partner, slot 3: the forward path names slot 2's key, the
/// return run is the partner lookup's, and at the plain joint between the two A B B A pieces every move carries a
/// slot on as the same slot (no crossover appears there). Saved and loaded, the same.
#[test]
fn t4033_a_line_on_slot_2_of_abba_out_and_its_partner_back() {
    let (mut a, [w, x, m, y, e]) = chain();
    let (xm, my) = (piece(&a, x, m), piece(&a, m, y));
    let (ab, ba) = (crate::track::compile::WAY_AB, crate::track::compile::WAY_BA);
    for p in [xm, my] {
        // slot 1, the other westbound track, connects to nothing, so the line runs on slot 2
        lay(&mut a, p, &[ab, ba, ba, ab], &[1]);
    }
    let recs = a.w.net.edge_recs[xm as usize].recs().to_vec();
    assert_eq!(recs.iter().map(|r| r.partner).collect::<Vec<_>>(), [Some(1), Some(0), Some(3), Some(2)], "A B B A pairs 0-1 and 2-3");
    let nt = a.w.net.node_compiled(m);
    let slot_of = |t: crate::track::compile::TrackId| {
        let tr = a.w.net.track(t);
        a.w.net.edge_recs[tr.piece as usize].slot_of(tr.key).unwrap()
    };
    assert_eq!(nt.moves.len(), 3, "slots 0, 2 and 3 carry on through M; the loose slot 1 does not");
    assert!(nt.moves.iter().all(|&(i, j)| slot_of(nt.ends[i as usize].track) == slot_of(nt.ends[j as usize].track)), "no move changes track at a plain joint");
    let l = line(&mut a, &[e, w]);
    let on = |path: &[PathEntry], piece: u32| path.iter().filter(|&&p| path_edge(p) == piece).map(|&p| (path_key(p), path_dir(p))).collect::<Vec<_>>();
    let path = a.w.net.line_path(l).to_vec();
    assert_eq!((on(&path, xm), on(&path, my)), (vec![(2, 1)], vec![(2, 1)]), "out westbound on slot 2");
    let back = a.w.net.back_path(l).unwrap();
    assert!(on(&back, xm).iter().all(|&(_, d)| d == 0) && on(&back, my).iter().all(|&(_, d)| d == 0), "back eastbound: {:?}", (on(&back, xm), on(&back, my)));
    assert!(!a.w.net.line_broken[l as usize] && a.w.net.check_line(l).is_ok(), "the line runs");
    let b = {
        let mut b = api();
        assert!(b.load(&a.save()));
        b
    };
    assert_eq!(b.w.net.line_path(l), &path[..], "a load reads the same tracks");
    assert_eq!(b.w.net.edge_recs[xm as usize], a.w.net.edge_recs[xm as usize]);
    assert_eq!(b.save(), a.save());
}

/// One track of a double flipped (A A between X and Y, a two-way single bypass beside it): a line runs east on the
/// double and comes back over the bypass, a return it keeps, since an A A double has no pairs.
#[test]
fn t4033_one_track_of_a_double_flipped_carries_a_line() {
    let mut a = api();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let x = node_near(&a, 2000.0, 0.0);
    assert_eq!(a.add_route(&ends(at_node(&a, x), free(6000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let y = node_near(&a, 6000.0, 0.0);
    assert_eq!(a.add_route(&ends(at_node(&a, y), free(8000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    assert_eq!(a.add_route(&ends(at_node(&a, x), at_node(&a, y)), &[4000.0, 400.0, 0.0, 0.0], 1, false), 0, "{}", a.issues());
    let (w, e) = (node_near(&a, 0.0, 0.0), node_near(&a, 8000.0, 0.0));
    for n in [w, e] {
        let (px, py) = (a.w.net.node_x[n as usize], a.w.net.node_y[n as usize]);
        assert_eq!(a.add_station(1, n, px, py, 200, "S".into()), 0, "{}", a.issues());
    }
    let xy = (0..a.w.net.edge_count() as u32).find(|&p| a.w.net.edge_ok(p) && a.w.net.edge_tracks[p as usize] == 2 && a.w.net.edge_a[p as usize] == x && a.w.net.edge_b[p as usize] == y).unwrap();
    let ab = crate::track::compile::WAY_AB;
    lay(&mut a, xy, &[ab, ab], &[]);
    assert!(a.w.net.edge_recs[xy as usize].recs().iter().all(|r| r.partner.is_none()), "A A: no pairs");
    assert!(a.w.net.piece_tracks(xy).all(|t| a.w.net.track(t).way == ab), "both tracks run east");
    let l = line(&mut a, &[w, e]);
    let path = a.w.net.line_path(l).to_vec();
    assert!(path.iter().any(|&p| path_edge(p) == xy && path_dir(p) == 0), "east on the double: {path:?}");
    let back = a.w.net.back_path(l).unwrap();
    assert!(!back.iter().any(|&p| path_edge(p) == xy), "never west on it");
    assert!(back.iter().any(|&p| a.w.net.edge_tracks[path_edge(p) as usize] == 1), "back over the bypass");
    assert!(a.w.net.line_back[l as usize].is_some(), "a routed return, kept");
    assert!(!a.w.net.line_broken[l as usize] && a.w.net.check_line(l).is_ok(), "the line runs");
    // its other track carries a line too
    let k = path.iter().find(|&&p| path_edge(p) == xy).map(|&p| path_key(p)).unwrap();
    assert!(a.w.net.track_of(crate::track::net::entry(xy, 1 - k, 0)).is_some(), "the other track runs east as well");
}

/// A station is refused where a piece runs two tracks one way (its platforms serve one track each way until they
/// lie on tracks, T-4035), and a double laid again as single track keeps its line (the entries take the track
/// that runs their way, `rekey_ops`).
#[test]
fn t4033_stations_on_shared_ways_wait_and_relaid_tracks_keep_their_lines() {
    let (mut a, [w, x, m, _, e]) = chain();
    let xm = piece(&a, x, m);
    let ab = crate::track::compile::WAY_AB;
    let ba = crate::track::compile::WAY_BA;
    let mut d = a.w.net.edge_data(piece(&a, w, x)).unwrap();
    d.tracks = Tracks::from_recs(vec![TrackRec { key: 0, way: ab, partner: None, join: [Join::Auto; 2], end: [0; 2], planned: false, held: false, only: 0, set: true, off: None }, TrackRec { key: 1, way: ba, partner: None, join: [Join::Auto; 2], end: [0; 2], planned: false, held: false, only: 0, set: true, off: None }, TrackRec { key: 2, way: ab, partner: None, join: [Join::Auto; 2], end: [0; 2], planned: false, held: false, only: 0, set: true, off: None }]);
    assert_ne!(a.run(Op::Edge { id: piece(&a, w, x), data: Some(d) }), 0, "two tracks east into the station at W");
    let l = line(&mut a, &[w, e]);
    let mut d = a.w.net.edge_data(xm).unwrap();
    d.tracks = Tracks::new(1);
    assert_eq!(a.run(Op::Edge { id: xm, data: Some(d) }), 0, "{}", a.issues());
    assert!(a.w.net.line_path(l).iter().all(|&p| a.w.net.entry_track(p).is_some()), "every entry names a valid track");
    assert!(a.w.net.line_path(l).iter().filter(|&&p| path_edge(p) == xm).all(|&p| a.w.net.track_of(p).is_some()), "relaid xm runs its way");
    assert!(!a.w.net.line_broken[l as usize] && a.w.net.check_line(l).is_ok());
    a.undo();
    assert!(a.w.net.line_path(l).iter().all(|&p| a.w.net.entry_track(p).is_some()) && a.w.net.check_line(l).is_ok(), "and back");
}

/// T-4757: at a plain joint each track carries on only onto its own, whatever ways they run. A double meeting the
/// same double with both ways swapped has no move at M (each track meets one running the other way), and a double
/// meeting 4 tracks whose outer two are loose carries each track on onto the one in line with it only.
#[test]
fn t4757_a_plain_joint_carries_each_track_on_onto_its_own() {
    let (mut a, [_, x, m, y, _]) = chain();
    let (xm, my) = (piece(&a, x, m), piece(&a, m, y));
    let (ab, ba) = (crate::track::compile::WAY_AB, crate::track::compile::WAY_BA);
    let slot_of = |a: &TrackApi, t: crate::track::compile::TrackId| {
        let tr = a.w.net.track(t);
        (tr.piece, a.w.net.edge_recs[tr.piece as usize].slot_of(tr.key).unwrap())
    };
    let moves = |a: &TrackApi| {
        let nt = a.w.net.node_compiled(m);
        let mut v: Vec<_> = nt.moves.iter().map(|&(i, j)| (slot_of(a, nt.ends[i as usize].track), slot_of(a, nt.ends[j as usize].track))).collect();
        v.sort();
        v
    };
    lay(&mut a, xm, &[ba, ab], &[]);
    lay(&mut a, my, &[ab, ba], &[]);
    assert_eq!(moves(&a), vec![], "swapped ways: no track change across M");
    lay(&mut a, my, &[ba, ab, ab, ba], &[0, 3]);
    assert_eq!(moves(&a), vec![((xm, 1), (my, 2))], "eastbound slot 1 onto slot 2 beside it, not across to slot 1");
}
