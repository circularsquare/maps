//! T-4775 (T-4758 stage E): a track of a piece of 3+ tracks the player gave no way takes its way from what it connects to
//! (`bundle_ways.rs`); a set one keeps the player's; stations and converting a junction change no way; a save from before
//! loads running as it did. After each step a load and a derive from scratch give the same ways.

use super::connect_tests::{connect, new_key, scene, Scene};
use super::*;
use crate::track::compile::{default_way, WAY_AB, WAY_BA};
use crate::track::net::PlatformAt;
use crate::track::tracks::Tracks;
use crate::track::wasm::test_util::{api_rich_side as api, at_node, ends, free, node_near};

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
    // Reverse the feeding doubles so their ways differ from the 4-track default (A A B B -> voted A B A B).
    let (w0, w1) = if rh { (WAY_AB, WAY_BA) } else { (WAY_BA, WAY_AB) };
    for (u, v) in [(ns[0], ns[1]), (ns[2], ns[3]), (ns[3], ns[4])] {
        let d_e = piece(&a, u, v);
        assert_eq!(a.set_tracks_way(&[d_e, d_e], &[0, 1], &[w0, w1]), 0, "{}", a.issues());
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
        assert_ne!(want[0], want[1], "rh {rh}: A B A B voted from feeding double, not default A A B B");
        assert!(net.edge_recs[q as usize].recs().iter().all(|r| !r.set && r.way == 0), "no way set: {:?}", net.edge_recs[q as usize].recs());
        let partner = |s: usize| {
            let key = net.edge_recs[q as usize].recs()[s].key;
            let t = net.piece_tracks(q).find(|&t| net.track(t).key == key).unwrap();
            let p = net.track(net.track(t).partner.unwrap()).key;
            net.edge_recs[q as usize].slot_of(p).unwrap() as usize
        };
        assert_eq!([partner(0), partner(1), partner(2), partner(3)], [1, 0, 3, 2], "rh {rh}: pairs 0-1 and 2-3");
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
/// save would have it, and a double given a way holds the set flag (R55).
#[test]
fn t4775_setting_every_track_clears_the_entry_and_a_double_holds_the_flag() {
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
        assert_eq!(a.set_tracks_way(&[d, d], &[0, 1], &[0, 0]), 0, "{}", a.issues());
        let own = default_way(2, 0, rh);
        assert_eq!(a.set_tracks_way(&[d], &[0], &[own]), 0, "{}", a.issues());
        assert!(a.w.net.edge_recs[d as usize].recs()[0].set, "rh {rh}: a double holds the set flag");
        assert!(!a.w.net.edge_recs[d as usize].recs()[1].set, "rh {rh}: the other track stays automatic");
        same_after_load(&a, rh, "double with one set track");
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
        assert_eq!(a.add_station(3, q, 3000.0, 0.0, 200, "Q".into()), 0, "{}", a.issues());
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

/// T-4980, T-5062: on a 4 made A A B B by connections (default records), placing one platform by pointer picks the
/// track under the pointer directly (`lane_window`) and derives `station_one` from its voted way.
#[test]
fn t4980_one_platform_pick_on_voted_quad_reads_voted_way() {
    for rh in [true, false] {
        for slot in [1usize, 2] {
            let (mut a, _, q) = quad(rh);
            let fed = a.w.net.slot_ways(q);
            let mid = a.w.net.edge_len[q as usize] * 0.5;
            let (x, y, _) = crate::track::geom::pos_at(a.w.net.edge_pieces(q), mid);
            let k = kk(a.w.net.frame().scaled(), y);
            let off_y = a.w.net.edge_recs[q as usize].slot_off_m(slot) * k;
            let key = a.w.net.edge_recs[q as usize].recs()[slot].key;
            let along = crate::track::net::one_for_travel(0.0);
            let before = a.w.net.node_count() as u32;
            assert_eq!(a.add_station_as(3, q, x, y, 200, format!("P{slot}"), super::stations::TEMPLATE_SINGLE, 1, x, y + off_y), 0, "rh {rh} slot {slot}: {}", a.issues());
            let st = (before..a.w.net.node_count() as u32).find(|&n| a.w.net.node_ok(n) && a.w.net.is_station(n)).unwrap();
            let sd = a.w.net.station_data(st).unwrap();
            let plats: Vec<_> = sd.at.all().collect();
            assert_eq!(plats.len(), 1, "rh {rh} slot {slot}: single platform only");
            assert!(matches!(plats[0], PlatformAt::On { piece, key: k, .. } if *piece == q && *k == key), "rh {rh} slot {slot}: picked track {key}, got {:?}", plats[0]);
            assert_ne!(sd.one, 0, "rh {rh} slot {slot}: derived one-track way");
            assert_ne!(fed[slot] & Network::platform_way(along, (sd.one - 1) as usize), 0, "rh {rh} slot {slot}: derived way {} matches voted way {}", sd.one, fed[slot]);
        }
    }
}

/// T-4980, T-6082, T-6080: `auto_way_of` computes what a set 2+ track would run if released (including multi-piece
/// traced runs and ignoring echo from an automatic single linked only to the set track), while `set_way_tracks` lists
/// every set 2+ track (even when its way matches `auto_way_of`, so Shift-right-click can release it).
#[test]
fn t4980_set_way_tracks_lists_every_set_track_and_auto_way_of_checks_release() {
    let pairs = |a: &TrackApi| -> Vec<(u32, u32)> { a.set_way_tracks().chunks_exact(2).map(|c| (c[0], c[1])).collect() };
    for rh in [true, false] {
        let (mut a, _, q) = quad(rh);
        let fed = a.w.net.slot_ways(q);
        let own = default_way(4, 1, rh);
        assert_ne!(fed[1], own);
        // `quad(rh)` reverses the feeding doubles with `set_tracks_way`, so those doubles are listed; `q` itself has nothing set.
        assert!(!pairs(&a).iter().any(|&(e, _)| e == q), "rh {rh}: nothing set on q");
        // set slot 1 to own (differs from fed[1]): listed and auto_way_of differs
        assert_eq!(a.set_tracks_way(&[q], &[1], &[own]), 0, "{}", a.issues());
        assert!(pairs(&a).contains(&(q, 1)), "rh {rh}: set track listed");
        assert_eq!(a.w.net.auto_way_of(q, 1), fed[1], "rh {rh}: auto_way_of returns connection vote");
        // set slot 1 to fed[1] (matches connection vote): still listed because it is set (locked against edits)
        assert_eq!(a.set_tracks_way(&[q], &[1], &[fed[1]]), 0, "{}", a.issues());
        assert!(a.w.net.edge_recs[q as usize].recs()[1].set, "rh {rh}: still set");
        assert!(pairs(&a).contains(&(q, 1)), "rh {rh}: set track still listed even when matching vote");
        assert_eq!(a.w.net.auto_way_of(q, 1), fed[1], "rh {rh}: auto_way_of still matches connection vote");
        // release slot 1 back to automatic: no longer listed
        assert_eq!(a.set_tracks_way(&[q], &[1], &[0]), 0, "{}", a.issues());
        assert!(!pairs(&a).contains(&(q, 1)), "rh {rh}: released track omitted");
        // set slot 1 to two-way: listed
        assert_eq!(a.set_tracks_way(&[q], &[1], &[WAY_AB | WAY_BA]), 0, "{}", a.issues());
        assert!(pairs(&a).contains(&(q, 1)), "rh {rh}: two-way set track listed");

        // Multi-piece traced run (xm -- my) fed by a linked single
        let Scene { a: mut b, nodes, xm, my } = scene(rh);
        let [_, x, ..] = nodes;
        let west = new_key(&b, xm, WAY_BA);
        let s_xm = b.w.net.edge_recs[xm as usize].slot_of(west).unwrap() as u32;
        let s_my = b.w.net.edge_recs[my as usize].slot_of(west).unwrap() as u32;
        let k = kk(b.w.net.frame().scaled(), b.w.net.node_y[x as usize]);
        let ow = {
            let net = &b.w.net;
            net.piece_tracks(xm).map(|t| net.track(t)).find(|t| t.key == west).unwrap().off as f64 * k
        };
        let south = if rh { -2.0 } else { 2.0 };
        let _single = connect(&mut b, x, ow, 1300.0, south, 1700.0, 60.0);
        assert!(pairs(&b).is_empty(), "rh {rh}: automatic");
        // Reverse the whole traced run (sets both xm and my to WAY_BA, opposing the single's WAY_AB)
        assert_eq!(b.set_tracks_way(&[xm], &[s_xm as u8], &[WAY_BA]), 0, "{}", b.issues());
        let ps = pairs(&b);
        assert!(ps.contains(&(xm, s_xm)) && ps.contains(&(my, s_my)), "rh {rh}: both pieces in traced run listed: {ps:?}");
        assert_eq!(b.w.net.auto_way_of(xm, s_xm as usize), WAY_AB, "rh {rh}: xm auto_way_of ignores echo");
        assert_eq!(b.w.net.auto_way_of(my, s_my as usize), WAY_AB, "rh {rh}: my auto_way_of ignores echo");
        // Reverse back to WAY_AB (matches the single's vote): still listed because both are set; release clears them
        assert_eq!(b.set_tracks_way(&[xm], &[s_xm as u8], &[WAY_AB]), 0, "{}", b.issues());
        let ps = pairs(&b);
        assert!(ps.contains(&(xm, s_xm)) && ps.contains(&(my, s_my)), "rh {rh}: still listed while set: {ps:?}");
        assert_eq!(b.set_tracks_way(&[xm], &[s_xm as u8], &[0]), 0, "{}", b.issues());
        let ps = pairs(&b);
        assert!(!ps.contains(&(xm, s_xm)) && !ps.contains(&(my, s_my)), "rh {rh}: released traced run omitted: {ps:?}");
    }
}

/// T-6082 (R55): a level-12 double with one track reversed (way off its default) and singles at both ends loads with
/// the reversed track marked set, the other automatic, and every piece's ways and single's `edge_way` matching literals.
#[test]
fn t6080_a_level12_save_runs_as_it_did() {
    for rh in [true, false] {
        let mut a = api(rh);
        let (d0, d1) = (default_way(2, 0, rh), default_way(2, 1, rh));
        let rev0 = if d0 == WAY_AB { WAY_BA } else { WAY_AB };
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let (n0, n1) = (node_near(&a, 0.0, 0.0), node_near(&a, 2000.0, 0.0));
        let d = piece(&a, n0, n1);
        assert_eq!(a.set_tracks_way(&[d], &[0], &[rev0]), 0, "{}", a.issues());

        // Single at n0 (Auto-joined, one-way set).
        assert_eq!(a.add_route(&ends(at_node(&a, n0), free(-2000.0, 0.0)), &[], 1, false), 0, "{}", a.issues());
        let n_west = node_near(&a, -2000.0, 0.0);
        let s_west = (0..a.w.net.edge_count() as u32)
            .find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_recs[e as usize].n() == 1 && (a.w.net.edge_a[e as usize] == n_west || a.w.net.edge_b[e as usize] == n_west))
            .unwrap();
        let mut sw = a.w.net.edge_data(s_west).unwrap();
        let west_end_n0 = usize::from(sw.b == n0);
        sw.tracks.recs_mut()[0].join[west_end_n0] = Join::Auto;
        sw.tracks.recs_mut()[0].end[west_end_n0] = 0;
        sw.tracks.recs_mut()[0].way = 1;
        assert_eq!(a.run(Op::Batch(vec![Op::Edge { id: s_west, data: Some(sw) }, Op::Conns { node: n0, conns: vec![] }])), 0, "{}", a.issues());

        // Single at n1 (Link-joined with non-zero end id to slot 0 of d, which runs rev0).
        assert_eq!(a.add_route(&ends(at_node(&a, n1), free(4000.0, 0.0)), &[], 1, false), 0, "{}", a.issues());
        let n_east = node_near(&a, 4000.0, 0.0);
        let s_east = (0..a.w.net.edge_count() as u32)
            .find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_recs[e as usize].n() == 1 && (a.w.net.edge_a[e as usize] == n_east || a.w.net.edge_b[e as usize] == n_east))
            .unwrap();
        let mut se = a.w.net.edge_data(s_east).unwrap();
        let east_end_n1 = usize::from(se.b == n1);
        let mut dd = a.w.net.edge_data(d).unwrap();
        let d_end_n1 = usize::from(dd.b == n1);
        let mut next = a.w.net.next_end;
        let id_d0 = if dd.tracks.recs()[0].end[d_end_n1] != 0 {
            dd.tracks.recs()[0].end[d_end_n1]
        } else {
            next += 1;
            dd.tracks.recs_mut()[0].end[d_end_n1] = next;
            next
        };
        let id_se = if se.tracks.recs()[0].end[east_end_n1] != 0 {
            se.tracks.recs()[0].end[east_end_n1]
        } else {
            next += 1;
            se.tracks.recs_mut()[0].end[east_end_n1] = next;
            next
        };
        se.tracks.recs_mut()[0].join[east_end_n1] = Join::Link;
        assert_eq!(
            a.run(Op::Batch(vec![
                Op::Edge { id: d, data: Some(dd) },
                Op::Edge { id: s_east, data: Some(se) },
                Op::Conns { node: n1, conns: vec![(id_d0.min(id_se), id_d0.max(id_se))] },
            ])),
            0,
            "{}",
            a.issues()
        );
        let se_rec = a.w.net.edge_recs[s_east as usize].recs()[0];
        assert!(se_rec.join[east_end_n1].is_link() && se_rec.end[east_end_n1] != 0, "rh {rh}: s_east is Link-joined with end id");
        let s_east_expected: u8 = if (rev0 == WAY_AB) == (east_end_n1 == 0) { 1 } else { 2 };
        let s_east_slot_way = if s_east_expected == 1 { WAY_AB } else { WAY_BA };
        let mut expected_all = vec![(d, vec![rev0, d1]), (s_west, vec![WAY_AB]), (s_east, vec![s_east_slot_way])];
        expected_all.sort_by_key(|x| x.0);

        let mut b = api(rh);
        assert!(b.load(&crate::track::save::encode_level12(&a.w.net)), "rh {rh}: load level 12");
        assert_eq!(all_ways(&b), expected_all, "rh {rh}: all_ways match literals");
        assert!(b.w.net.edge_recs[d as usize].recs()[0].set, "rh {rh}: reversed slot 0 loads as set");
        assert!(!b.w.net.edge_recs[d as usize].recs()[1].set, "rh {rh}: default slot 1 stays automatic");
        assert_eq!(b.w.net.edge_way(s_west), 1, "rh {rh}: s_west edge_way matches literal");
        assert_eq!(b.w.net.edge_way(s_east), s_east_expected, "rh {rh}: s_east edge_way matches literal");
        same_after_load(&b, rh, "level 12 save re-saved at level 13");
    }
}

/// T-6080: `set_route_ways` lays player-set tracks on touched slots and automatic tracks on untouched slots,
/// and prices a 4-track A B A B quad cheaper than an A A B B quad.
#[test]
fn t6080_set_route_ways_lays_set_and_prices_by_ways() {
    for rh in [true, false] {
        let mut a = api(rh);
        // Double laid A A: both slots run WAY_AB and are set
        a.set_route_ways(&[WAY_AB, WAY_AB]);
        let pv = a.preview_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 2, false);
        assert_eq!(pv[0], 1.0, "rh {rh}: AA preview ok");
        assert_eq!(a.route_slot_ways(), vec![WAY_AB, WAY_AB], "rh {rh}: preview slot ways AA");
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let d = piece(&a, node_near(&a, 0.0, 0.0), node_near(&a, 2000.0, 0.0));
        assert_eq!(a.w.net.slot_ways(d), vec![WAY_AB, WAY_AB]);
        assert!(a.w.net.edge_recs[d as usize].recs().iter().all(|r| r.set), "rh {rh}: both slots set");

        // Quad A B A B vs A A B B pricing
        a.set_route_ways(&[WAY_AB, WAY_BA, WAY_AB, WAY_BA]);
        let cost_abab = a.preview_route(&ends(free(0.0, 400.0), free(2000.0, 400.0)), &[], 4, false)[1];
        a.set_route_ways(&[WAY_AB, WAY_AB, WAY_BA, WAY_BA]);
        let cost_aabb = a.preview_route(&ends(free(0.0, 400.0), free(2000.0, 400.0)), &[], 4, false)[1];
        assert!(cost_abab > 0.0 && cost_abab < cost_aabb, "rh {rh}: ABAB ({cost_abab}) < AABB ({cost_aabb})");

        // Single track set forward via picker
        a.set_route_ways(&[WAY_AB]);
        assert_eq!(a.add_route(&ends(free(0.0, 800.0), free(2000.0, 800.0)), &[], 1, false), 0, "{}", a.issues());
        let s = piece(&a, node_near(&a, 0.0, 800.0), node_near(&a, 2000.0, 800.0));
        assert_eq!(a.w.net.edge_way(s), WAY_AB);
        assert_eq!(a.w.net.edge_recs[s as usize].recs()[0].way, WAY_AB);
        assert!(!a.w.net.edge_recs[s as usize].recs()[0].set, "single holds no set flag");
    }
}

/// T-6080 (finding 3): a one-way single laid from the direction picker goes through `oneway::set_way` + `way_conns`,
/// so a back-arrow single drawn from a double's bare end (both straight Auto-joined and angled Link-joined) joins the
/// double track carrying that direction rather than creating a dead link.
#[test]
fn t6080_picked_one_way_single_joins_matching_double_track() {
    for rh in [true, false] {
        // 1. Straight off a bare double end (Join::Auto moved by `oneway::set_way`)
        let mut a = api(rh);
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let n1 = node_near(&a, 2000.0, 0.0);
        let dbl = piece(&a, node_near(&a, 0.0, 0.0), n1);
        a.set_route_ways(&[WAY_BA]);
        assert_eq!(a.add_route(&ends(at_node(&a, n1), free(4000.0, 0.0)), &[], 1, false), 0, "{}", a.issues());
        let s_straight = piece(&a, n1, node_near(&a, 4000.0, 0.0));
        assert_eq!(a.w.net.edge_way(s_straight), WAY_BA);
        assert_eq!(
            a.w.net.edge_recs[s_straight as usize].single_join(0),
            a.w.net.join_for_end(s_straight << 1, false),
            "rh {rh}: straight back-way single join moved by set_way"
        );
        // Compiled moves at n1 connect s_straight onto dbl's westbound (WAY_BA) track (no dead link)
        let nc = a.w.net.node_compiled(n1);
        let s_moves: Vec<u8> = nc
            .moves
            .iter()
            .filter_map(|&(x, y)| {
                let (tx, ty) = (a.w.net.track(nc.ends[x as usize].track), a.w.net.track(nc.ends[y as usize].track));
                let other = if tx.piece == s_straight && ty.piece == dbl {
                    ty.key
                } else if ty.piece == s_straight && tx.piece == dbl {
                    tx.key
                } else {
                    return None;
                };
                let slot = a.w.net.edge_recs[dbl as usize].slot_of(other)? as usize;
                Some(a.w.net.slot_ways(dbl)[slot])
            })
            .collect();
        assert_eq!(s_moves, vec![WAY_BA], "rh {rh}: straight back single connects only to westbound track");

        // 2. Angled off a bare double end (Join::Link pair moved by `way_conns`)
        let mut b = api(rh);
        assert_eq!(b.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 2, false), 0, "{}", b.issues());
        let bn1 = node_near(&b, 2000.0, 0.0);
        let bdbl = piece(&b, node_near(&b, 0.0, 0.0), bn1);
        // Lean toward the eastbound side while laying a westbound (WAY_BA) single: `way_conns` moves the Link pair to the westbound track
        let dy = if rh { -400.0 } else { 400.0 };
        b.set_route_ways(&[WAY_BA]);
        assert_eq!(b.add_route(&ends(at_node(&b, bn1), free(4000.0, dy)), &[], 1, false), 0, "{}", b.issues());
        let s_ang = piece(&b, bn1, node_near(&b, 4000.0, dy));
        assert_eq!(b.w.net.edge_way(s_ang), WAY_BA);
        let p_ang = b.w.net.track_partner(s_ang, 0, 0).expect("angled back single has a partner");
        assert_eq!(p_ang.0, bdbl);
        assert_eq!(b.w.net.slot_ways(bdbl)[p_ang.2], WAY_BA, "rh {rh}: angled back single moved onto westbound track");
    }
}

/// T-6080 (finding 1): a free station placed on open ground ignores stale track-tool arrows and lays automatic default tracks.
#[test]
fn t6080_free_station_ignores_stale_route_ways() {
    for rh in [true, false] {
        let mut a = api(rh);
        a.set_route_ways(&[WAY_AB, WAY_AB]);
        assert_eq!(a.add_free_station(&ends(free(0.0, 0.0), free(300.0, 0.0)), 2, 200, "Free".into()), 0, "{}", a.issues());
        let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
        assert_eq!(a.w.net.slot_ways(e), vec![default_way(2, 0, rh), default_way(2, 1, rh)], "rh {rh}: free station uses default ways");
        assert!(a.w.net.edge_recs[e as usize].recs().iter().all(|r| !r.set), "rh {rh}: free station lays automatic tracks");
        // Track tool arrows remain intact for the next route
        assert_eq!(a.add_route(&ends(free(0.0, 1000.0), free(2000.0, 1000.0)), &[], 2, false), 0, "{}", a.issues());
        let d = piece(&a, node_near(&a, 0.0, 1000.0), node_near(&a, 2000.0, 1000.0));
        assert_eq!(a.w.net.slot_ways(d), vec![WAY_AB, WAY_AB], "rh {rh}: route still uses set_route_ways");
        assert!(a.w.net.edge_recs[d as usize].recs().iter().all(|r| r.set));
    }
}

/// T-6080 (finding 5): an old two-pair quad splits `set_route_ways` into left/right halves by `side > 0`.
#[test]
fn t6080_old_quad_splits_route_ways_by_side() {
    let mut a = api(true);
    a.old_quads = true;
    a.set_route_tangent(true);
    a.set_route_ways(&[WAY_AB, WAY_AB, WAY_BA, WAY_BA]);
    // 1. Open ground -> side = +1.0: express pair is on the left (+y, slots 0..2), drawn pair on the right (y = 0, slots 2..4)
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 4, false), 0, "{}", a.issues());
    let (n0, n1) = (node_near(&a, 0.0, 0.0), node_near(&a, 2000.0, 0.0));
    let drawn1 = piece(&a, n0, n1);
    let expr1 = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && e != drawn1).unwrap();
    assert_eq!(a.w.net.slot_ways(drawn1), vec![WAY_BA, WAY_BA], "side > 0: drawn (right) pair gets slots 2..4");
    assert_eq!(a.w.net.slot_ways(expr1), vec![WAY_AB, WAY_AB], "side > 0: express (left) pair gets slots 0..2");
    assert!(a.w.net.edge_recs[drawn1 as usize].recs().iter().all(|r| r.set));
    assert!(a.w.net.edge_recs[expr1 as usize].recs().iter().all(|r| r.set));

    // 2. Continue from the left (express) pair's east end -> side = -1.0: drawn pair is on the left (+y, slots 0..2),
    // express pair on the right (y = 0, slots 2..4)
    let ex_b = a.w.net.edge_b[expr1 as usize];
    let ex_y = a.w.net.node_y[ex_b as usize];
    let before: Vec<u32> = (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e)).collect();
    assert_eq!(a.add_route(&ends(at_node(&a, ex_b), free(4000.0, ex_y)), &[], 4, false), 0, "{}", a.issues());
    let added: Vec<u32> = (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e) && !before.contains(&e)).collect();
    assert_eq!(added.len(), 2, "two pairs added: {added:?}");
    let drawn2 = added.iter().copied().find(|&e| a.w.net.edge_a[e as usize] == ex_b).unwrap();
    let expr2 = added.iter().copied().find(|&e| e != drawn2).unwrap();
    assert_eq!(a.w.net.slot_ways(drawn2), vec![WAY_AB, WAY_AB], "side < 0: drawn (left) pair gets slots 0..2");
    assert_eq!(a.w.net.slot_ways(expr2), vec![WAY_BA, WAY_BA], "side < 0: express (right) pair gets slots 2..4");
}

/// T-6080 (finding 4): on a 4-track piece whose neighbours vote its running ways to A B A B,
/// `route_slot_ways` reads `laid_ways` (A A B B, 2.2x) — matching the charge — rather than voted `slot_ways` (2.0x).
#[test]
fn t6080_preview_slot_ways_reads_laid_ways_not_votes() {
    for rh in [true, false] {
        let (left_w, right_w) = if rh { (WAY_BA, WAY_AB) } else { (WAY_AB, WAY_BA) };
        let mut a = api(rh);
        // Side-by-side merge of two doubles at j = (2000, 0), same setup as t5186 part 2
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(4000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let d1 = piece(&a, node_near(&a, 0.0, 0.0), node_near(&a, 4000.0, 0.0));
        assert_eq!(a.add_route(&ends(free(0.0, -500.0), [2.0, d1 as f64, 2000.0, 0.0, 0.0]), &[], 2, false), 0, "{}", a.issues());
        let j = node_near(&a, 2000.0, 0.0);
        let d1_east = piece(&a, j, node_near(&a, 4000.0, 0.0));
        assert_eq!(a.delete_edge(d1_east), 0, "{}", a.issues());

        let quad_ends = ends(at_node(&a, j), free(4500.0, 0.0));
        a.set_route_ways(&[]);
        let pv_auto = a.preview_route(&quad_ends, &[], 4, false);
        assert_eq!(pv_auto[0], 1.0, "rh {rh}: quad preview ok");
        let pv_auto_ways = a.route_slot_ways();
        let pv_auto_cost = pv_auto[1];

        a.set_route_ways(&[left_w, right_w, left_w, right_w]);
        let pv_abab_cost = a.preview_route(&quad_ends, &[], 4, false)[1];

        a.set_route_ways(&[]);
        assert_eq!(a.add_route(&quad_ends, &[], 4, false), 0, "{}", a.issues());
        let q = piece(&a, j, node_near(&a, 4500.0, 0.0));
        assert_eq!(a.w.net.slot_ways(q), vec![left_w, right_w, left_w, right_w], "rh {rh}: neighbours vote quad A B A B");
        assert_eq!(a.w.net.laid_ways(q), vec![left_w, left_w, right_w, right_w], "rh {rh}: quad laid as default A A B B");
        assert_eq!(pv_auto_ways, a.w.net.laid_ways(q), "rh {rh}: preview route_slot_ways reads laid_ways, not voted slot_ways");
        assert_ne!(pv_auto_ways, a.w.net.slot_ways(q), "rh {rh}: voted ways differ from laid ways");
        assert!(pv_auto_cost > pv_abab_cost, "rh {rh}: auto quad priced by laid 2.2x ({pv_auto_cost}) > ABAB 2.0x ({pv_abab_cost})");
    }
}
