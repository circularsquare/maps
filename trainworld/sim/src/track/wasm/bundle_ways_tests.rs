//! T-4775, T-6080, T-6108: every 2+ track stores its way in its record (picked arrow: set; else copied at laying from
//! the track it carries on from; else the running side's default); after laying only a player act changes it; body
//! levels 11-13 run `store_old_votes` once on load so old saves run as they did.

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

/// T-6108: a level-13 save (where unset 3+ tracks took their ways from connections) loads running as it did:
/// Part 1: `quad(rh)` built now runs default; loaded from level 13 it stores `[default(4,0), wx[0], wx[1], default(4,3)]`,
/// unset, partners 0-1 and 2-3, and a line W to E runs. Part 2: `scene(rh)` + linked single loads with the fed track
/// running eastbound, unset, on both `xm` and `my`, and the single running eastbound.
#[test]
fn t6108_a_level13_save_runs_as_it_did() {
    for rh in [true, false] {
        // Part 1: quad(rh)
        let (a, [w, x, _, _, e], q) = quad(rh);
        let laid = Tracks::new(4).ways(rh);
        assert_eq!(a.w.net.slot_ways(q), laid, "rh {rh}: built now runs default");
        let wx = a.w.net.slot_ways(piece(&a, w, x));
        let want = vec![default_way(4, 0, rh), wx[0], wx[1], default_way(4, 3, rh)];
        let bytes13 = crate::track::save::encode_level13(&a.w.net);
        let mut b = api(rh);
        assert!(b.load(&bytes13), "rh {rh}: load level 13");
        assert_eq!(b.w.net.slot_ways(q), want, "rh {rh}: level 13 stores voted ways");
        assert!(b.w.net.edge_recs[q as usize].recs().iter().all(|r| !r.set), "rh {rh}: no slot set");
        let partner = |s: usize| {
            let key = b.w.net.edge_recs[q as usize].recs()[s].key;
            let t = b.w.net.piece_tracks(q).find(|&t| b.w.net.track(t).key == key).unwrap();
            let p = b.w.net.track(b.w.net.track(t).partner.unwrap()).key;
            b.w.net.edge_recs[q as usize].slot_of(p).unwrap() as usize
        };
        assert_eq!([partner(0), partner(1), partner(2), partner(3)], [1, 0, 3, 2], "rh {rh}: pairs 0-1 and 2-3");
        assert!(b.w.net.piece_own_ways(q), "rh {rh}: drawn with its arrows as they run");
        let l = b.new_line_id();
        assert_eq!(b.set_line_with_trains(l, &[w, e], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", b.issues());
        assert!(!b.w.net.line_broken[l as usize] && b.w.net.check_line(l).is_ok(), "rh {rh}");
        same_after_load(&b, rh, "level 13 quad");

        // Part 2: scene(rh) + linked single (T-4775's feeding single)
        let Scene { mut a, nodes, xm, my } = scene(rh);
        let [_, x, ..] = nodes;
        let west = new_key(&a, xm, WAY_BA);
        let slots = [xm, my].map(|p| a.w.net.edge_recs[p as usize].slot_of(west).unwrap() as usize);
        let k = kk(a.w.net.frame().scaled(), a.w.net.node_y[x as usize]);
        let ow = {
            let net = &a.w.net;
            net.piece_tracks(xm).map(|t| net.track(t)).find(|t| t.key == west).unwrap().off as f64 * k
        };
        let south = if rh { -2.0 } else { 2.0 };
        let single = connect(&mut a, x, ow, 1300.0, south, 1700.0, 60.0);
        let bytes13 = crate::track::save::encode_level13(&a.w.net);
        let mut c = api(rh);
        assert!(c.load(&bytes13), "rh {rh}: load level 13 scene");
        for (i, p) in [xm, my].into_iter().enumerate() {
            assert_eq!(c.w.net.slot_ways(p)[slots[i]], WAY_AB, "rh {rh}: fed eastbound on {p}");
            assert!(!c.w.net.edge_recs[p as usize].recs()[slots[i]].set, "rh {rh}: unset on {p}");
        }
        assert_eq!(c.w.net.edge_way(single), 2, "rh {rh}: single runs eastbound (b -> a)");
        same_after_load(&c, rh, "level 13 linked single");
    }
}

/// T-6108: wide track keeps its stored ways after later edits (linking a single, reversing or deleting a neighbouring double).
#[test]
fn t6108_wide_track_keeps_its_way_after_edits() {
    for rh in [true, false] {
        let (mut a, [w, x, ..], q) = quad(rh);
        let laid = Tracks::new(4).ways(rh);
        assert_eq!(a.w.net.slot_ways(q), laid, "rh {rh}: starts as laid");
        let d = piece(&a, w, x);
        let (d0, d1) = (default_way(2, 0, rh), default_way(2, 1, rh));
        assert_eq!(a.set_tracks_way(&[d, d], &[0, 1], &[d0, d1]), 0, "{}", a.issues());
        assert_eq!(a.w.net.slot_ways(q), laid, "rh {rh}: reversing neighbouring double changes nothing");
        assert_eq!(a.delete_edge(d), 0, "{}", a.issues());
        assert_eq!(a.w.net.slot_ways(q), laid, "rh {rh}: deleting neighbouring double changes nothing");

        // Linking a single into an unset 4-track piece leaves its way unchanged
        let Scene { mut a, nodes, xm, my } = scene(rh);
        let [_, x, ..] = nodes;
        let west = new_key(&a, xm, WAY_BA);
        let slots = [xm, my].map(|p| a.w.net.edge_recs[p as usize].slot_of(west).unwrap() as usize);
        let k = kk(a.w.net.frame().scaled(), a.w.net.node_y[x as usize]);
        let ow = {
            let net = &a.w.net;
            net.piece_tracks(xm).map(|t| net.track(t)).find(|t| t.key == west).unwrap().off as f64 * k
        };
        let south = if rh { -2.0 } else { 2.0 };
        let _single = connect(&mut a, x, ow, 1300.0, south, 1700.0, 60.0);
        for (i, p) in [xm, my].into_iter().enumerate() {
            assert_eq!(a.w.net.slot_ways(p)[slots[i]], WAY_BA, "rh {rh}: linked single leaves {p} westbound");
        }
    }
}

/// A track the player set keeps its way after an unrelated edit and a save and load; Use automatic way (way 0) resets
/// it to the running side's default.
#[test]
fn t4775_a_set_track_keeps_its_way() {
    for rh in [true, false] {
        let (mut a, [.., y, _], q) = quad(rh);
        let def = a.w.net.slot_ways(q);
        let flip = if def[1] == WAY_AB { WAY_BA } else { WAY_AB };
        assert_eq!(a.set_tracks_way(&[q], &[1], &[flip]), 0, "{}", a.issues());
        assert!(a.w.net.edge_recs[q as usize].recs()[1].set);
        let set = a.w.net.slot_ways(q);
        assert_eq!(set, vec![def[0], flip, def[2], def[3]], "rh {rh}: only the set track");
        let (yx, yy) = (a.w.net.node_x[y as usize], a.w.net.node_y[y as usize]);
        assert_eq!(a.add_station(1, y, yx, yy, 200, "Y".into()), 0, "{}", a.issues());
        assert_eq!(a.w.net.slot_ways(q), set, "rh {rh}: after an unrelated edit");
        same_after_load(&a, rh, "a set track");
        assert_eq!(a.set_tracks_way(&[q], &[1], &[0]), 0, "{}", a.issues());
        assert!(!a.w.net.edge_recs[q as usize].recs()[1].set);
        assert_eq!(a.w.net.slot_ways(q), def, "rh {rh}: default way again");
    }
}

/// Setting every track of the 4 to its default keeps `set` on all of them with `!piece_own_ways`, and a double given
/// a way holds the set flag (R55).
#[test]
fn t4775_setting_every_track_keeps_the_flags_and_a_double_holds_the_flag() {
    for rh in [true, false] {
        let (mut a, [w, x, ..], q) = quad(rh);
        for s in 0..4 {
            let own = default_way(4, s, rh);
            assert_eq!(a.set_tracks_way(&[q], &[s as u8], &[own]), 0, "{}", a.issues());
        }
        assert!(a.w.net.edge_recs[q as usize].recs().iter().all(|r| r.set));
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
/// of its own, or the one drawing it wrote) change no way.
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

/// A save from body level 9 loads as laid with nothing set (now the rule for 3+ tracks).
#[test]
fn t4775_a_save_from_before_runs_as_it_did() {
    for rh in [true, false] {
        let (a, _, q) = quad(rh);
        let mut b = api(rh);
        assert!(b.load(&crate::track::save::encode_level9(&a.w.net)));
        let laid = Tracks::new(4).ways(rh);
        assert_eq!(b.w.net.slot_ways(q), laid, "rh {rh}: as laid, as before");
        assert_eq!(b.w.net.edge_recs[q as usize].recs().iter().map(|r| r.set).collect::<Vec<_>>(), [false, false, false, false], "rh {rh}");
        same_after_load(&b, rh, "an old save");
    }
}

/// T-4980, T-5062: on a 4-track piece, placing one platform by pointer picks the track under the pointer directly
/// (`lane_window`) and derives `station_one` from its slot way.
#[test]
fn t4980_one_platform_pick_on_quad_reads_slot_way() {
    for rh in [true, false] {
        for slot in [1usize, 2] {
            let (mut a, _, q) = quad(rh);
            let ways = a.w.net.slot_ways(q);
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
            assert_ne!(ways[slot] & Network::platform_way(along, (sd.one - 1) as usize), 0, "rh {rh} slot {slot}: derived way {} matches slot way {}", sd.one, ways[slot]);
        }
    }
}

/// T-4980, T-6082, T-6080, T-6108: `set_way_tracks` lists every set 2+ track (even when its way matches default, so
/// Shift-right-click can release it), and omits released tracks across traced runs.
#[test]
fn t4980_set_way_tracks_lists_every_set_track() {
    let pairs = |a: &TrackApi| -> Vec<(u32, u32)> { a.set_way_tracks().chunks_exact(2).map(|c| (c[0], c[1])).collect() };
    for rh in [true, false] {
        let (mut a, _, q) = quad(rh);
        let own = default_way(4, 1, rh);
        let flip = if own == WAY_AB { WAY_BA } else { WAY_AB };
        // `quad(rh)` reverses the feeding doubles with `set_tracks_way`, so those doubles are listed; `q` itself has nothing set.
        assert!(!pairs(&a).iter().any(|&(e, _)| e == q), "rh {rh}: nothing set on q");
        // set slot 1 to flip: listed
        assert_eq!(a.set_tracks_way(&[q], &[1], &[flip]), 0, "{}", a.issues());
        assert!(pairs(&a).contains(&(q, 1)), "rh {rh}: set track listed");
        // set slot 1 to default: still listed because it is set (locked against exact flips)
        assert_eq!(a.set_tracks_way(&[q], &[1], &[own]), 0, "{}", a.issues());
        assert!(a.w.net.edge_recs[q as usize].recs()[1].set, "rh {rh}: still set");
        assert!(pairs(&a).contains(&(q, 1)), "rh {rh}: set track still listed even when matching default");
        // release slot 1 back to automatic: no longer listed
        assert_eq!(a.set_tracks_way(&[q], &[1], &[0]), 0, "{}", a.issues());
        assert!(!pairs(&a).contains(&(q, 1)), "rh {rh}: released track omitted");
        // set slot 1 to two-way: listed
        assert_eq!(a.set_tracks_way(&[q], &[1], &[WAY_AB | WAY_BA]), 0, "{}", a.issues());
        assert!(pairs(&a).contains(&(q, 1)), "rh {rh}: two-way set track listed");

        // Multi-piece traced run (xm -- my)
        let Scene { a: mut b, xm, my, .. } = scene(rh);
        let west = new_key(&b, xm, WAY_BA);
        let s_xm = b.w.net.edge_recs[xm as usize].slot_of(west).unwrap() as u32;
        let s_my = b.w.net.edge_recs[my as usize].slot_of(west).unwrap() as u32;
        assert!(pairs(&b).is_empty(), "rh {rh}: automatic");
        assert_eq!(b.set_tracks_way(&[xm], &[s_xm as u8], &[WAY_AB]), 0, "{}", b.issues());
        let ps = pairs(&b);
        assert!(ps.contains(&(xm, s_xm)) && ps.contains(&(my, s_my)), "rh {rh}: both pieces in traced run listed: {ps:?}");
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

/// T-6080 (Landing B): preview `route_slot_ways` and preview cost include lay-time copied ways (side-by-side merge
/// of two doubles lays A B A B at 2.0x, matching explicit A B A B).
#[test]
fn t6080_preview_slot_ways_and_price_match_carried_ways() {
    for rh in [true, false] {
        let (left_w, right_w) = if rh { (WAY_BA, WAY_AB) } else { (WAY_AB, WAY_BA) };
        let mut a = api(rh);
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
        let before = a.save();
        assert_eq!(a.add_route(&quad_ends, &[], 4, false), 0, "{}", a.issues());
        let q = piece(&a, j, node_near(&a, 4500.0, 0.0));
        let want = vec![left_w, right_w, left_w, right_w];
        assert_eq!(a.w.net.slot_ways(q), want, "rh {rh}: quad lays A B A B by copying both doubles");
        assert_eq!(pv_auto_ways, want, "rh {rh}: preview route_slot_ways equals laid");
        assert!((pv_auto_cost - pv_abab_cost).abs() < 1e-6, "rh {rh}: auto quad priced at copied 2.0x ({pv_auto_cost} vs {pv_abab_cost})");
        assert!(a.w.net.edge_recs[q as usize].recs().iter().all(|r| !r.set), "rh {rh}: nothing set");
        assert_eq!(a.undo(), 0, "{}", a.issues());
        assert_eq!(a.save(), before, "rh {rh}: undo restores");
    }
}

/// T-6080 (Landing B, Shape 2): widening off a reversed double (t4993's shape) copies pair by pair with no crossing
/// and nothing set (quad -> [right, right, left, left], triple likewise); an A A double widens to A A A A.
#[test]
fn t6080_t6108_wider_off_reversed_and_same_way_double() {
    for rh in [true, false] {
        let (left_w, right_w) = if rh { (WAY_BA, WAY_AB) } else { (WAY_AB, WAY_BA) };

        // 1. Quad off reversed double -> [right_w, right_w, left_w, left_w], q0/q1 to d0, q2/q3 to d1, no crossing
        let mut a = api(rh);
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(3000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let end = node_near(&a, 3000.0, 0.0);
        let d = piece(&a, node_near(&a, 0.0, 0.0), end);
        assert_eq!(a.set_tracks_way(&[d, d], &[0, 1], &[right_w, left_w]), 0, "{}", a.issues());
        let stroke = ends(at_node(&a, end), free(5000.0, 0.0));
        let pv = a.preview_route(&stroke, &[], 4, false);
        assert_eq!(pv[0], 1.0, "rh {rh}: quad preview ok");
        let pv_ways = a.route_slot_ways();
        assert_eq!(a.add_route(&stroke, &[], 4, false), 0, "{}", a.issues());
        let q = piece(&a, end, node_near(&a, 5000.0, 0.0));
        let want_q = vec![right_w, right_w, left_w, left_w];
        assert_eq!(a.w.net.slot_ways(q), want_q, "rh {rh}: quad off reversed double lays E E W W / W W E E");
        assert_eq!(pv_ways, want_q, "rh {rh}: preview equals laid");
        assert!(a.w.net.edge_recs[q as usize].recs().iter().all(|r| !r.set), "rh {rh}: nothing set");
        assert!(!crate::track::capacity::junction_crosses(&a.w.net, end), "rh {rh}: no crossing at widen node");
        let conns = a.w.net.conns_at(end);
        let d_id = |s: usize| a.w.net.edge_recs[d as usize].recs()[s].end[1];
        let q_id = |s: usize| a.w.net.edge_recs[q as usize].recs()[s].end[0];
        let has = |x: u32, y: u32| conns.contains(&(x.min(y), x.max(y)));
        assert!(has(q_id(0), d_id(0)) && has(q_id(1), d_id(0)) && has(q_id(2), d_id(1)) && has(q_id(3), d_id(1)), "rh {rh}: q0/q1 to d0, q2/q3 to d1");

        // 2. Triple off reversed double: no crossing, nothing set, copies each paired track's way
        let mut b = api(rh);
        assert_eq!(b.add_route(&ends(free(0.0, 0.0), free(3000.0, 0.0)), &[], 2, false), 0, "{}", b.issues());
        let end_b = node_near(&b, 3000.0, 0.0);
        let d_b = piece(&b, node_near(&b, 0.0, 0.0), end_b);
        assert_eq!(b.set_tracks_way(&[d_b, d_b], &[0, 1], &[right_w, left_w]), 0, "{}", b.issues());
        assert_eq!(b.add_route(&ends(at_node(&b, end_b), free(5000.0, 0.0)), &[], 3, false), 0, "{}", b.issues());
        let t3 = piece(&b, end_b, node_near(&b, 5000.0, 0.0));
        let want_t3 = if rh { vec![right_w, right_w, left_w] } else { vec![right_w, left_w, left_w] };
        assert_eq!(b.w.net.slot_ways(t3), want_t3, "rh {rh}: triple off reversed double");
        assert!(b.w.net.edge_recs[t3 as usize].recs().iter().all(|r| !r.set), "rh {rh}: triple nothing set");
        assert!(!crate::track::capacity::junction_crosses(&b.w.net, end_b), "rh {rh}: triple no crossing");

        // 3. Quad off A A double -> A A A A, no crossing, nothing set
        let mut c = api(rh);
        assert_eq!(c.add_route(&ends(free(0.0, 0.0), free(3000.0, 0.0)), &[], 2, false), 0, "{}", c.issues());
        let end_c = node_near(&c, 3000.0, 0.0);
        let d_c = piece(&c, node_near(&c, 0.0, 0.0), end_c);
        assert_eq!(c.set_tracks_way(&[d_c, d_c], &[0, 1], &[WAY_AB, WAY_AB]), 0, "{}", c.issues());
        assert_eq!(c.add_route(&ends(at_node(&c, end_c), free(5000.0, 0.0)), &[], 4, false), 0, "{}", c.issues());
        let q_c = piece(&c, end_c, node_near(&c, 5000.0, 0.0));
        assert_eq!(c.w.net.slot_ways(q_c), vec![WAY_AB, WAY_AB, WAY_AB, WAY_AB], "rh {rh}: A A double -> A A A A");
        assert!(c.w.net.edge_recs[q_c as usize].recs().iter().all(|r| !r.set), "rh {rh}: A A A A nothing set");
        assert!(!crate::track::capacity::junction_crosses(&c.w.net, end_c), "rh {rh}: A A A A no crossing");
    }
}

/// T-6080 (Landing B): lay-time copying across continuations (b end, a end, drawn onto bare end, Shift-right-click
/// reset), A A B B split by picks, mid-piece branch and fork (no copy), and one-way single continued as double (A A).
#[test]
fn t6080_carried_ways_continuations_splits_branches_and_single() {
    for rh in [true, false] {
        let (left_w, right_w) = if rh { (WAY_BA, WAY_AB) } else { (WAY_AB, WAY_BA) };

        // 1. A A double continued from b end, a end, and drawn onto bare end -> A A, unset; Shift-right-click -> default
        let mut a = api(rh);
        a.set_route_ways(&[WAY_AB, WAY_AB]);
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        a.set_route_ways(&[]);
        let (n0, n1) = (node_near(&a, 0.0, 0.0), node_near(&a, 2000.0, 0.0));
        // Continue from b end (n1 -> east)
        assert_eq!(a.add_route(&ends(at_node(&a, n1), free(4000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let d_b = piece(&a, n1, node_near(&a, 4000.0, 0.0));
        assert_eq!(a.w.net.slot_ways(d_b), vec![WAY_AB, WAY_AB], "rh {rh}: continued from b end");
        assert!(a.w.net.edge_recs[d_b as usize].recs().iter().all(|r| !r.set), "rh {rh}: b-end copy unset");
        // Drawn onto bare a end (west -> n0)
        assert_eq!(a.add_route(&ends(free(-2000.0, 0.0), at_node(&a, n0)), &[], 2, false), 0, "{}", a.issues());
        let n_w = node_near(&a, -2000.0, 0.0);
        let d_to = piece(&a, n_w, n0);
        assert_eq!(a.w.net.slot_ways(d_to), vec![WAY_AB, WAY_AB], "rh {rh}: drawn onto bare a end");
        assert!(a.w.net.edge_recs[d_to as usize].recs().iter().all(|r| !r.set), "rh {rh}: drawn-onto copy unset");
        // Continue from a end going west (n_w -> far west): flipped sense -> WAY_BA, WAY_BA
        assert_eq!(a.add_route(&ends(at_node(&a, n_w), free(-4000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let d_a = piece(&a, n_w, node_near(&a, -4000.0, 0.0));
        assert_eq!(a.w.net.slot_ways(d_a), vec![WAY_BA, WAY_BA], "rh {rh}: continued from a end (reversed sense)");
        assert!(a.w.net.edge_recs[d_a as usize].recs().iter().all(|r| !r.set), "rh {rh}: a-end copy unset");
        // Shift-right-click (way 0) on the copied slot resets to default one each way
        let non_def = usize::from(left_w == WAY_AB);
        assert_eq!(a.set_tracks_way(&[d_b], &[non_def as u8], &[0]), 0, "{}", a.issues());
        assert_eq!(a.w.net.slot_ways(d_b), vec![left_w, right_w], "rh {rh}: Shift-right-click resets to one each way");

        // 2. Branch mid-piece and at a fork -> copies A A (R68, unset)
        let mut b = api(rh);
        b.set_route_ways(&[WAY_AB, WAY_AB]);
        assert_eq!(b.add_route(&ends(free(0.0, 0.0), free(3000.0, 0.0)), &[], 2, false), 0, "{}", b.issues());
        let n_mid = node_near(&b, 3000.0, 0.0);
        assert_eq!(b.add_route(&ends(at_node(&b, n_mid), free(6000.0, 0.0)), &[], 2, false), 0, "{}", b.issues());
        b.set_route_ways(&[]);
        let d_first = piece(&b, node_near(&b, 0.0, 0.0), n_mid);
        // Branch mid-piece
        assert_eq!(b.add_route(&ends([2.0, d_first as f64, 1500.0, 0.0, 0.0], free(2500.0, 1200.0)), &[], 2, false), 0, "{}", b.issues());
        let br_mid = piece(&b, node_near(&b, 1500.0, 0.0), node_near(&b, 2500.0, 1200.0));
        assert_eq!(b.w.net.slot_ways(br_mid), vec![WAY_AB, WAY_AB], "rh {rh}: mid-piece branch copies A A");
        assert!(b.w.net.edge_recs[br_mid as usize].recs().iter().all(|r| !r.set), "rh {rh}: mid-piece branch copy unset");
        // Branch at an existing joint (fork)
        assert_eq!(b.add_route(&ends(at_node(&b, n_mid), free(4500.0, -1200.0)), &[], 2, false), 0, "{}", b.issues());
        let br_fork = piece(&b, n_mid, node_near(&b, 4500.0, -1200.0));
        assert_eq!(b.w.net.slot_ways(br_fork), vec![WAY_AB, WAY_AB], "rh {rh}: fork branch copies A A");
        assert!(b.w.net.edge_recs[br_fork as usize].recs().iter().all(|r| !r.set), "rh {rh}: fork branch copy unset");

        // 3. A A B B split by picks -> left pair A A, right pair B B, unset
        let mut c = api(rh);
        assert_eq!(c.add_route(&ends(free(0.0, 0.0), free(3000.0, 0.0)), &[], 4, false), 0, "{}", c.issues());
        let q_end = node_near(&c, 3000.0, 0.0);
        let q_e = piece(&c, node_near(&c, 0.0, 0.0), q_end);
        let q_len = c.w.net.edge_len[q_e as usize];
        c.set_route_pick(&[q_e as f64, 0.0, q_len, 1.0, -1.0, -1.0, -1.0, -1.0]);
        assert_eq!(c.add_route(&ends(at_node(&c, q_end), free(5500.0, 900.0)), &[], 2, false), 0, "{}", c.issues());
        let d_left = piece(&c, q_end, node_near(&c, 5500.0, 900.0));
        assert_eq!(c.w.net.slot_ways(d_left), vec![left_w, left_w], "rh {rh}: left pick copies A A");
        assert!(c.w.net.edge_recs[d_left as usize].recs().iter().all(|r| !r.set), "rh {rh}: left pick unset");
        c.set_route_pick(&[q_e as f64, 2.0, q_len, 3.0, -1.0, -1.0, -1.0, -1.0]);
        assert_eq!(c.add_route(&ends(at_node(&c, q_end), free(5500.0, -900.0)), &[], 2, false), 0, "{}", c.issues());
        let d_right = piece(&c, q_end, node_near(&c, 5500.0, -900.0));
        assert_eq!(c.w.net.slot_ways(d_right), vec![right_w, right_w], "rh {rh}: right pick copies B B");
        assert!(c.w.net.edge_recs[d_right as usize].recs().iter().all(|r| !r.set), "rh {rh}: right pick unset");
        c.set_route_pick(&[]);

        // 4. Lone one-way single continued as double -> A A, unset, preview == laid, undo restores;
        //    two one-way singles meeting a double side by side at a loose node also copy A A, unset.
        let mut d = api(rh);
        d.set_route_ways(&[WAY_AB]);
        assert_eq!(d.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 1, false), 0, "{}", d.issues());
        d.set_route_ways(&[]);
        let s_end = node_near(&d, 2000.0, 0.0);
        let stroke = ends(at_node(&d, s_end), free(4000.0, 0.0));
        let pv = d.preview_route(&stroke, &[], 2, false);
        assert_eq!(pv[0], 1.0, "rh {rh}: double off one-way single preview ok");
        assert_eq!(d.route_slot_ways(), vec![WAY_AB, WAY_AB], "rh {rh}: preview copies A A from lone one-way single");
        let before = d.save();
        assert_eq!(d.add_route(&stroke, &[], 2, false), 0, "{}", d.issues());
        let dbl = piece(&d, s_end, node_near(&d, 4000.0, 0.0));
        assert_eq!(d.w.net.slot_ways(dbl), vec![WAY_AB, WAY_AB], "rh {rh}: lone one-way single continued as double -> A A");
        assert!(d.w.net.edge_recs[dbl as usize].recs().iter().all(|r| !r.set), "rh {rh}: lone single->double copy unset");
        assert_eq!(d.undo(), 0, "{}", d.issues());
        assert_eq!(d.save(), before, "rh {rh}: lone single->double undo restores");

        // Two one-way singles at a loose node meeting a double -> copies both (WAY_AB, WAY_AB), unset
        let mut d2 = api(rh);
        assert_eq!(d2.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 1, false), 0, "{}", d2.issues());
        let ln = node_near(&d2, 2000.0, 0.0);
        let s_west = piece(&d2, node_near(&d2, 0.0, 0.0), ln);
        assert_eq!(d2.add_route(&ends(at_node(&d2, ln), free(4000.0, 0.0)), &[], 1, false), 0, "{}", d2.issues());
        assert_eq!(d2.add_route(&ends(at_node(&d2, ln), free(4000.0, 800.0)), &[], 1, false), 0, "{}", d2.issues());
        assert_eq!(d2.delete_edge(s_west), 0, "{}", d2.issues());
        let s_e1 = piece(&d2, ln, node_near(&d2, 4000.0, 0.0));
        let s_e2 = piece(&d2, ln, node_near(&d2, 4000.0, 800.0));
        assert_eq!(d2.set_edges_oneway(&[s_e1, s_e2], &[WAY_AB, WAY_AB]), 0, "{}", d2.issues());
        let stroke2 = ends(free(0.0, 0.0), at_node(&d2, ln));
        let pv2 = d2.preview_route(&stroke2, &[], 2, false);
        assert_eq!(pv2[0], 1.0, "rh {rh}: double onto two one-way singles preview ok");
        assert_eq!(d2.route_slot_ways(), vec![WAY_AB, WAY_AB], "rh {rh}: preview copies A A from two one-way singles");
        let before2 = d2.save();
        assert_eq!(d2.add_route(&stroke2, &[], 2, false), 0, "{}", d2.issues());
        let dbl_s = piece(&d2, node_near(&d2, 0.0, 0.0), ln);
        assert_eq!(d2.w.net.slot_ways(dbl_s), vec![WAY_AB, WAY_AB], "rh {rh}: laid copies A A from two one-way singles");
        assert!(d2.w.net.edge_recs[dbl_s as usize].recs().iter().all(|r| !r.set), "rh {rh}: copied double unset");
        assert_eq!(d2.undo(), 0, "{}", d2.issues());
        assert_eq!(d2.save(), before2, "rh {rh}: undo restores");

        // 5. Finding 2: a single stored as two-way (way 3) continued as double lays default one each way (not two-way)
        let mut e = api(rh);
        e.set_route_ways(&[WAY_AB | WAY_BA]);
        assert_eq!(e.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 1, false), 0, "{}", e.issues());
        e.set_route_ways(&[]);
        let s2_end = node_near(&e, 2000.0, 0.0);
        assert_eq!(e.add_route(&ends(at_node(&e, s2_end), free(4000.0, 0.0)), &[], 2, false), 0, "{}", e.issues());
        let dbl2 = piece(&e, s2_end, node_near(&e, 4000.0, 0.0));
        assert_eq!(e.w.net.slot_ways(dbl2), vec![left_w, right_w], "rh {rh}: two-way single does not copy two-way onto double");

        // 6. R68 (T-6188): reversed double [right_w, left_w] ends at n where a single already branches off slot 0;
        //    a quad drawn east out of n copies [right_w, right_w, left_w, left_w], unset (branches copy too).
        let mut f = api(rh);
        assert_eq!(f.add_route(&ends(free(0.0, 0.0), free(3000.0, 0.0)), &[], 2, false), 0, "{}", f.issues());
        let fn_end = node_near(&f, 3000.0, 0.0);
        let fd = piece(&f, node_near(&f, 0.0, 0.0), fn_end);
        assert_eq!(f.set_tracks_way(&[fd, fd], &[0, 1], &[right_w, left_w]), 0, "{}", f.issues());
        let flen = f.w.net.edge_len[fd as usize];
        f.set_route_pick(&[fd as f64, 0.0, flen, -1.0, -1.0, -1.0, -1.0, -1.0]);
        assert_eq!(f.add_route(&ends(at_node(&f, fn_end), free(4500.0, 800.0)), &[], 1, false), 0, "{}", f.issues());
        f.set_route_pick(&[]);
        assert_eq!(f.add_route(&ends(at_node(&f, fn_end), free(5000.0, 0.0)), &[], 4, false), 0, "{}", f.issues());
        let fq = piece(&f, fn_end, node_near(&f, 5000.0, 0.0));
        assert_eq!(f.w.net.slot_ways(fq), vec![right_w, right_w, left_w, left_w], "rh {rh}: forked double copies onto quad (R68)");
        assert!(f.w.net.edge_recs[fq as usize].recs().iter().all(|r| !r.set), "rh {rh}: forked double copy unset");
    }
}
