//! T-4775 (T-4758 stage E): a track of a piece of 3+ tracks the player gave no way takes its way from what it connects to
//! (`bundle_ways.rs`); a set one keeps the player's; stations and converting a junction change no way; a save from before
//! loads running as it did. After each step a load and a derive from scratch give the same ways.

use super::connect_tests::{connect, new_key, scene, Scene};
use super::*;
use crate::track::compile::{default_way, WAY_AB, WAY_BA};
use crate::track::tracks::Tracks;

fn api(right_hand: bool) -> TrackApi {
    let mut a = TrackApi::new(-73.985, 40.758, right_hand);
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

/// Every live piece's ways as trains run them.
fn all_ways(a: &TrackApi) -> Vec<(u32, Vec<u8>)> {
    let n = &a.w.net;
    (0..n.edge_count() as u32).filter(|&e| n.edge_ok(e)).map(|e| (e, n.slot_ways(e))).collect()
}

/// Saved, loaded and saved again the same, with the same ways, and a derive from scratch changes none.
fn same_after_load(a: &TrackApi, rh: bool, what: &str) {
    let bytes = a.save();
    let mut b = api(rh);
    assert!(b.load(&bytes), "{what}");
    assert_eq!(b.save(), bytes, "{what}: saved again the same");
    assert_eq!(all_ways(&b), all_ways(a), "{what}: loaded with the same ways");
    b.w.reload();
    assert_eq!(all_ways(&b), all_ways(a), "{what}: a derive from scratch, the same ways");
}

/// Doubles W (0, 0) - X - M - Y - E (8000, 0), drawn one by one (plain joints), stations at W and E, and X - M laid
/// again as one piece of 4 tracks the player gave no way, its outer two loose at both ends: the doubles carry on into
/// its middle two.
fn quad(rh: bool) -> (TrackApi, [u32; 5], u32) {
    let mut a = api(rh);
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
    let q = piece(&a, ns[1], ns[2]);
    let mut d = a.w.net.edge_data(q).unwrap();
    let mut t = Tracks::new(4);
    for s in [0, 3] {
        t.recs_mut()[s].join = [Join::Loose; 2];
    }
    d.tracks = t;
    assert_eq!(a.run(Op::Edge { id: q, data: Some(d) }), 0, "{}", a.issues());
    (a, ns, q)
}

/// Her sentence (11-29) on one piece of 4: an A B double into the middle two makes the four B B A A from the left, no
/// way set, the outer two keeping the running side's (the other pair's way); the compile pairs them 1-2 and 0-3, and a
/// line runs through on the middle two both ways.
#[test]
fn t4775_a_double_into_the_middle_two_of_4_makes_it_b_b_a_a() {
    for rh in [true, false] {
        let (mut a, [w, _, _, _, e], q) = quad(rh);
        let net = &a.w.net;
        let wx = net.slot_ways(piece(&a, node_near(&a, 0.0, 0.0), node_near(&a, 2000.0, 0.0)));
        let want = vec![default_way(4, 0, rh), wx[0], wx[1], default_way(4, 3, rh)];
        assert_eq!(net.slot_ways(q), want, "rh {rh}");
        assert_eq!(want[0], want[1], "rh {rh}: A A B B, not the running side's A B A B");
        assert!(net.edge_recs[q as usize].recs().iter().all(|r| !r.set && r.way == 0), "no way set: {:?}", net.edge_recs[q as usize].recs());
        let partner = |s: usize| {
            let key = net.edge_recs[q as usize].recs()[s].key;
            let t = net.piece_tracks(q).find(|&t| net.track(t).key == key).unwrap();
            let p = net.track(net.track(t).partner.unwrap()).key;
            net.edge_recs[q as usize].slot_of(p).unwrap() as usize
        };
        assert_eq!([partner(0), partner(1), partner(2), partner(3)], [3, 2, 1, 0], "rh {rh}: pairs 1-2 and 0-3");
        assert!(net.piece_own_ways(q), "drawn with its arrows as they run");
        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, &[w, e], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
        assert!(!a.w.net.line_broken[l as usize] && a.w.net.check_line(l).is_ok(), "rh {rh}");
        same_after_load(&a, rh, "B B A A");
        // undone to the double: its own ways again
        assert_eq!(a.undo(), 0, "{}", a.issues());
        assert_eq!(a.undo(), 0, "{}", a.issues());
        assert_eq!(a.w.net.slot_ways(q), wx, "rh {rh}");
        assert!(a.w.net.voted_ways(q).is_none());
    }
}

/// A track the player set keeps its way whatever connects to it, after an unrelated edit and a save and load; Use
/// automatic way (way 0) gives it back to its connections.
#[test]
fn t4775_a_set_track_keeps_its_way() {
    for rh in [true, false] {
        let (mut a, [.., y, _], q) = quad(rh);
        let fed = a.w.net.slot_ways(q);
        let own = default_way(4, 1, rh);
        assert_ne!(fed[1], own);
        assert_eq!(a.set_tracks_way(&[q], &[1], &[own]), 0, "{}", a.issues());
        assert!(a.w.net.edge_recs[q as usize].recs()[1].set);
        let set = a.w.net.slot_ways(q);
        assert_eq!(set, vec![fed[0], own, fed[2], fed[3]], "rh {rh}: only the set track");
        let (yx, yy) = (a.w.net.node_x[y as usize], a.w.net.node_y[y as usize]);
        assert_eq!(a.add_station(1, y, yx, yy, 200, "Y".into()), 0, "{}", a.issues());
        assert_eq!(a.w.net.slot_ways(q), set, "rh {rh}: after an unrelated edit");
        same_after_load(&a, rh, "a set track");
        assert_eq!(a.set_tracks_way(&[q], &[1], &[0]), 0, "{}", a.issues());
        assert!(!a.w.net.edge_recs[q as usize].recs()[1].set);
        assert_eq!(a.w.net.slot_ways(q), fed, "rh {rh}: its connections' way again");
    }
}

/// Setting every track of the 4 leaves no track to take a way from connections: the piece's entry goes, as a load of the
/// save would have it, and a double given a way of the running side's own keeps no set flag (it reads none).
#[test]
fn t4775_setting_every_track_clears_the_entry_and_a_double_holds_no_flag() {
    for rh in [true, false] {
        let (mut a, [w, x, ..], q) = quad(rh);
        assert!(a.w.net.voted_ways(q).is_some());
        for s in 0..4 {
            let own = default_way(4, s, rh);
            assert_eq!(a.set_tracks_way(&[q], &[s as u8], &[own]), 0, "{}", a.issues());
        }
        assert!(a.w.net.edge_recs[q as usize].recs().iter().all(|r| r.set));
        assert!(a.w.net.voted_ways(q).is_none(), "rh {rh}: no stale entry");
        assert!(!a.w.net.piece_own_ways(q), "rh {rh}: all the running side's");
        assert_eq!(a.w.net.slot_ways(q), (0..4).map(|s| default_way(4, s, rh)).collect::<Vec<_>>());
        same_after_load(&a, rh, "every track set");
        let d = piece(&a, w, x);
        let before = a.save();
        let own = default_way(2, 0, rh);
        assert_eq!(a.set_tracks_way(&[d], &[0], &[own]), 0, "{}", a.issues());
        assert!(a.w.net.edge_recs[d as usize].recs().iter().all(|r| !r.set), "rh {rh}: a double holds no set flag");
        assert_eq!(a.save(), before, "rh {rh}: a double given its running side's way saves as it was");
    }
}

/// A station placed on the 4 and a junction at its end (a single branching off there, then the node converted by an edit
/// of its own, or the one drawing it wrote) change no way: stations say nothing, a fork that both brings and takes trains says nothing, and the pairs
/// converting writes are the connections the node had.
#[test]
fn t4775_stations_and_junctions_change_no_way() {
    for rh in [true, false] {
        let (mut a, [_, x, m, ..], q) = quad(rh);
        let fed = a.w.net.slot_ways(q);
        assert_eq!(a.add_station(3, q, 1000.0, 0.0, 200, "Q".into()), 0, "{}", a.issues());
        assert_eq!(a.w.net.slot_ways(q), fed, "rh {rh}: a station on it");
        assert_eq!(a.add_route(&ends(at_node(&a, m), free(5000.0, 1500.0)), &[], 1, false), 0, "{}", a.issues());
        assert_eq!(a.w.net.slot_ways(q), fed, "rh {rh}: a branch at its end");
        for n in [x, m] {
            let mut next = a.w.net.next_end;
            // (drawing the branch converted its node itself, T-4913)
            let Some(cv) = a.w.net.convert_node(n, &mut next) else {
                assert_eq!(n, m, "a node to convert");
                continue;
            };
            let mut ops: Vec<Op> = cv.edges.into_iter().map(|(e, t)| Op::Edge { id: e, data: Some(EdgeData { tracks: t, ..a.w.net.edge_data(e).unwrap() }) }).collect();
            ops.push(Op::Conns { node: n, conns: cv.conns });
            assert_eq!(a.run(Op::Batch(ops)), 0, "{}", a.issues());
            assert_eq!(a.w.net.slot_ways(q), fed, "rh {rh}: node {n} converted");
        }
        same_after_load(&a, rh, "converted");
    }
}

/// A save from before (body level 9): its 3+ tracks ran as laid, so the two the double now feeds are pinned to that
/// (set), the outer two left to their connections; loaded again it pins nothing more.
#[test]
fn t4775_a_save_from_before_runs_as_it_did() {
    for rh in [true, false] {
        let (a, _, q) = quad(rh);
        let mut b = api(rh);
        assert!(b.load(&crate::track::save::encode_level9(&a.w.net)));
        let laid = Tracks::new(4).ways(rh);
        assert_eq!(b.w.net.slot_ways(q), laid, "rh {rh}: as laid, as before");
        assert_eq!(b.w.net.edge_recs[q as usize].recs().iter().map(|r| r.set).collect::<Vec<_>>(), [false, true, true, false], "rh {rh}");
        same_after_load(&b, rh, "an old save");
    }
}

/// The player's way today (T-4067's scene: a double given two tracks on its left, the new pair loose): a single drawn
/// from the new westbound track's end at X to the eastbound track beyond feeds it eastbound, so it runs east all along
/// X - M - Y (its end at Y still loose), the record untouched; the single deleted, it runs as laid again, and the undo
/// feeds it again. A save from before pins the track the single is linked to, and every 3+ track then runs as laid.
#[test]
fn t4775_a_single_linked_into_a_new_track_feeds_it() {
    for rh in [true, false] {
        let Scene { mut a, nodes, xm, my } = scene(rh);
        let [_, x, ..] = nodes;
        let west = new_key(&a, xm, WAY_BA);
        // (by slot: a load numbers keys again, slots stay)
        let slots = [xm, my].map(|p| a.w.net.edge_recs[p as usize].slot_of(west).unwrap() as usize);
        let slot = |_: &TrackApi, p: u32| slots[(p == my) as usize];
        let k = kk(a.w.net.frame().scaled(), a.w.net.node_y[x as usize]);
        let ow = {
            let net = &a.w.net;
            net.piece_tracks(xm).map(|t| net.track(t)).find(|t| t.key == west).unwrap().off as f64 * k
        };
        let south = if rh { -2.0 } else { 2.0 };
        let single = connect(&mut a, x, ow, 1300.0, south, 1700.0, 60.0);
        for p in [xm, my] {
            assert_eq!(a.w.net.slot_ways(p)[slot(&a, p)], WAY_AB, "rh {rh}: fed eastbound on {p}");
            assert_eq!(a.w.net.laid_ways(p)[slot(&a, p)], WAY_BA, "rh {rh}: laid westbound");
        }
        same_after_load(&a, rh, "fed by a single");
        let mut b = api(rh);
        assert!(b.load(&crate::track::save::encode_level9(&a.w.net)));
        assert!(b.w.net.edge_recs[xm as usize].recs()[slot(&b, xm)].set, "rh {rh}: pinned, a single is linked to it");
        for p in [xm, my] {
            assert_eq!(b.w.net.slot_ways(p), b.w.net.laid_ways(p), "rh {rh}: every 3+ track as laid");
        }
        same_after_load(&b, rh, "an old save with a linked single");
        assert_eq!(a.delete_edge(single), 0, "{}", a.issues());
        assert_eq!(a.w.net.slot_ways(xm)[slot(&a, xm)], WAY_BA, "rh {rh}: as laid with nothing feeding it");
        assert_eq!(a.undo(), 0, "{}", a.issues());
        assert_eq!(a.w.net.slot_ways(xm)[slot(&a, xm)], WAY_AB, "rh {rh}: fed again");
    }
}
