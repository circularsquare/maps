use super::trackpaths_tests::{api, at_node, ends, free, lay_auto, node_near};
use crate::track::wasm::test_util::scenes::{chain, piece_between as piece, Chain};
use super::*;
use crate::track::wasm::hop_way::HopWay;
use crate::track::compile::{WAY_AB, WAY_BA};
use crate::track::wasm::test_util::{api_rich, api_rich_side, tool_station};

/// Node `n`'s moves as (piece, slot) to (piece, slot), sorted.
fn moves(a: &TrackApi, n: u32) -> Vec<((u32, usize), (u32, usize))> {
    let net = &a.w.net;
    let at = |t: crate::track::compile::TrackId| {
        let tr = net.track(t);
        (tr.piece, net.edge_recs[tr.piece as usize].slot_of(tr.key).unwrap() as usize)
    };
    let nt = net.node_compiled(n);
    let mut v: Vec<_> = nt.moves.iter().map(|&(i, j)| (at(nt.ends[i as usize].track), at(nt.ends[j as usize].track))).collect();
    v.sort();
    v
}

/// Node `n` converted by an edit of its own: ids for every end, the pairs `Auto` connects.
pub(in crate::track::wasm) fn convert(a: &mut TrackApi, n: u32) -> bool {
    let mut next = a.w.net.next_end;
    let Some(cv) = a.w.net.convert_node(n, &mut next) else { return false };
    // T-6583: Node conversion assigns new end IDs.
    let mut ops: Vec<Op> = cv.edges.into_iter().map(|(e, t)| Op::Edge { id: e, data: Some(EdgeData { tracks: t, ..a.w.net.edge_data(e).unwrap() }) }).collect();
    ops.push(Op::Conns { node: n, conns: cv.conns });
    assert_eq!(a.run(Op::Batch(ops)), 0, "{}", a.issues());
    true
}

fn id_of(a: &TrackApi, p: u32, slot: usize, n: u32) -> u32 {
    let w = if a.w.net.edge_a[p as usize] == n { 0 } else { 1 };
    a.w.net.edge_recs[p as usize].recs()[slot].end[w]
}

/// A pair decides a move where both ends have ids: taking the pair of two tracks out of a converted joint cuts that
/// move and no other, and putting it back (an undo) restores it. A pair naming ends no longer there is left out of
/// a save.
#[test]
fn t4826_a_pair_decides_the_move() {
    let Chain { mut a, nodes: [_, _, m, _, _], xm, my, .. } = chain(api(), None);
    assert!(!convert(&mut a, m), "T-6551: joint already converted on lay");
    let all = moves(&a, m);
    assert_eq!(all, vec![((xm, 1), (my, 1)), ((my, 0), (xm, 0))], "slot to slot, each way");
    let (p, q) = (id_of(&a, xm, 1, m), id_of(&a, my, 1, m));
    let orig = a.w.net.conns_at(m).to_vec();
    let kept: Vec<(u32, u32)> = orig.iter().copied().filter(|&c| c != (p.min(q), p.max(q))).collect();
    let before = a.save();
    a.w.net.set_conns(m, kept);
    let t = a.w.net.take_touch();
    a.w.net.derive(&t);
    assert_eq!(moves(&a, m), vec![((my, 0), (xm, 0))], "the cut pair's move is gone, the other stays");
    a.w.net.set_conns(m, orig);
    let t = a.w.net.take_touch();
    a.w.net.derive(&t);
    assert_eq!(moves(&a, m), all);
    assert_eq!(a.save(), before);
    // a pair naming ends that are not there is inert and not saved
    a.w.net.set_conns(m, a.w.net.conns_at(m).iter().copied().chain([(9000, 9001)]).collect());
    assert_eq!(moves(&a, m), all);
    assert_eq!(a.save(), before, "left out of a save");
    assert!(a.w.net.next_end > 9001, "and its ids are never handed out");
}

/// T-6881 (R9, goal T4): connecting an 8-track station's 8 inlet singles to its end node (9 piece ends) is never
/// refused, every inlet compiles a move with its station track, and a line from the 8th inlet's far end to S runs.
#[test]
fn t6881_an_eight_track_station_takes_an_inlet_on_every_track() {
    use crate::track::net::{entry, path_dir, path_edge, path_key};
    use crate::track::wasm::test_util::scenes::{straight, Straight};

    let Straight { mut a, stations } = straight(8, 2000.0, &[(1500.0, "S")]);
    let st = stations[0];
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    let end = node_near(&a, 0.0, 0.0);
    let st_piece = a.w.net.node_ports[end as usize].ends()[0] >> 1;

    let mut inlets = Vec::new();
    for slot in 0..8usize {
        let fy = (3.5 - slot as f64) * 40.0;
        a.set_route_pick(&[-1.0, -1.0, -1.0, st_piece as f64, slot as f64, 0.0]);
        assert_eq!(a.add_route(&ends(free(-1200.0, fy), at_node(&a, end)), &[], 1, false), 0, "slot {slot}: {}", a.issues());
        let e = a.route_pieces[0];
        inlets.push((slot, e));
    }

    assert_eq!(a.w.net.port_count(end), 9, "station piece + 8 inlets");
    assert_eq!(a.w.net.node_ports[end as usize].n, 9);

    let st_ways = a.w.net.slot_ways(st_piece);
    for &(slot, e) in &inlets {
        let st_rec = a.w.net.edge_recs[st_piece as usize].recs()[slot];
        let in_key = a.w.net.edge_recs[e as usize].recs()[0].key;
        let ok = if st_ways[slot] & WAY_AB != 0 {
            a.w.net.moves_from(entry(e, in_key, 0)).any(|(q, _)| (path_edge(q), path_key(q), path_dir(q)) == (st_piece, st_rec.key, 0))
        } else {
            a.w.net.moves_from(entry(st_piece, st_rec.key, 1)).any(|(q, _)| (path_edge(q), path_key(q), path_dir(q)) == (e, in_key, 1))
        };
        assert!(ok, "slot {slot}: expected compiled move with station track");
    }

    assert_eq!(a.set_tracks_way(&[st_piece], &[7], &[WAY_AB | WAY_BA]), 0, "{}", a.issues());
    let (_, eighth) = inlets[7];
    let far = a.w.net.edge_a[eighth as usize];
    let far_st = tool_station(&mut a, far, 120, "Inlet8");
    assert_eq!(a.construct_all(), 0, "{}", a.issues());
    assert_eq!(a.set_line_with_trains(1, &[far_st, st], 4, 2, 0, 0, 0, "L".into()), 0, "{}", a.issues());
    assert!(a.line_running(1), "line from 8th inlet to S should run");
}

/// The live piece from node `m` to the node nearest (x, y).
fn piece_to(a: &TrackApi, m: u32, x: f64, y: f64) -> u32 {
    piece(a, m, node_near(a, x, y))
}

/// T-4674: the ids node `n` pairs track `slot` of piece `p`'s end there with.
fn mates(a: &TrackApi, p: u32, slot: usize, n: u32) -> Vec<u32> {
    let id = id_of(a, p, slot, n);
    a.w.net.conns_at(n).iter().filter_map(|&(x, y)| if x == id { Some(y) } else if y == id { Some(x) } else { None }).collect()
}

/// Whether any two moves at node `n` cross each other.
fn has_crossing_move(a: &TrackApi, n: u32) -> bool {
    let net = &a.w.net;
    let ms: Vec<_> = net.node_compiled(n).moves.iter().map(|&(i, j)| net.move_ends(n, (i as usize, j as usize))).collect();
    ms.iter().enumerate().any(|(i, &x)| ms[i + 1..].iter().any(|&y| net.moves_cross(n, x, y)))
}

/// T-4993 (T-4758 stage G, "the other way round"): 3 or 4 tracks drawn on from (or to) a double's end carry the double's
/// two tracks into adjacent middle tracks and start the outer ones from the nearest same-way track, giving B B A A (RHT) /
/// A A B B (LHT), or T-5140's `[W, Both, E]` for 3 (the outer Westbound pairing with the matching-way track), with no flat
/// crossing: with an off-centre pointer (save/load and undo/redo keep it), with flyovers on, off a joint where two doubles
/// meet (converted first, so the doubles' moves stay) and from a dead-end station (`end_station_shift`'s stub end).
#[test]
fn t4993_tracks_drawn_off_a_doubles_end() {
    const BARE: u8 = 0;
    const JOINT: u8 = 1;
    const STATION: u8 = 2;
    // (right hand, tracks, drawn from open ground to the end, flyovers, what is at the end)
    for (rh, count, to_end, fly, at) in [
        (true, 4, false, false, BARE),
        (false, 4, false, false, BARE),
        (true, 4, true, false, BARE),
        (true, 4, true, true, BARE),
        (true, 4, false, false, JOINT),
        (true, 3, false, false, BARE),
        (true, 4, false, false, STATION),
    ] {
        let what = format!("rh {rh}, {count} tracks, to the end {to_end}, flyovers {fly}, at {at}");
        let pointer = at == BARE && count == 4 && !to_end;
        let mut a = api_rich_side(rh);
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(3000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let end = node_near(&a, 3000.0, 0.0);
        let d = piece(&a, node_near(&a, 0.0, 0.0), end);
        let far = if at == JOINT { (5000.0, 700.0) } else { (5000.0, 0.0) };
        match at {
            JOINT => assert_eq!(a.add_route(&ends(at_node(&a, end), free(5000.0, 0.0)), &[], 2, false), 0, "{}", a.issues()),
            STATION => {
                tool_station(&mut a, end, 200, "S");
            }
            _ => {}
        }
        let (old, before) = (moves(&a, end), a.save());
        if pointer {
            // off-centre pointer north of the end: the quad still lines up on the double's tracks
            a.set_route_join(&[3000.0, 5.0, f64::NAN, f64::NAN]);
        }
        let stroke = if to_end { ends(free(far.0, far.1), at_node(&a, end)) } else { ends(at_node(&a, end), free(far.0, far.1)) };
        assert_eq!(a.add_route(&stroke, &[], count, fly), 0, "{what}: {}", a.issues());
        let q = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_recs[e as usize].n() == count).unwrap();
        let (left_w, right_w) = if rh { (WAY_BA, WAY_AB) } else { (WAY_AB, WAY_BA) };
        // a stroke to the end runs east to west, so its slots from the left (south to north) are still B B A A
        let ways = a.w.net.slot_ways(q);
        assert_eq!(ways, [left_w, left_w, right_w, right_w][..count as usize], "{what}: grouped by direction");
        let node = if at == STATION { a.w.net.edge_a[q as usize] } else { end };
        assert!(at == JOINT || !has_crossing_move(&a, node), "{what}: no flat crossing");
        let mut want = match (at, to_end, rh) {
            (BARE, false, true) => vec![((q, 0), (d, 0)), ((q, 1), (d, 0)), ((d, 1), (q, 2)), ((d, 1), (q, 3))],
            (BARE, false, false) => vec![((d, 0), (q, 0)), ((d, 0), (q, 1)), ((q, 2), (d, 1)), ((q, 3), (d, 1))],
            (BARE, true, _) => vec![((q, 3), (d, 0)), ((q, 2), (d, 0)), ((d, 1), (q, 1)), ((d, 1), (q, 0))],
            _ => vec![],
        };
        want.truncate(count as usize);
        want.sort();
        if at == JOINT {
            let now = moves(&a, end);
            let kept: Vec<_> = now.iter().copied().filter(|m| m.0 .0 != q && m.1 .0 != q).collect();
            assert_eq!(kept, old, "the doubles' moves stay");
            assert_eq!(now.iter().filter(|m| m.0 .0 == q || m.1 .0 == q).count(), 4, "all 4 tracks of the quad connect");
        } else if at == BARE {
            assert_eq!(moves(&a, end), want, "{what}");
        }
        if !pointer {
            continue;
        }
        assert!(a.w.net.edge_recs[q as usize].recs().iter().all(|r| !r.set), "{what}: no way set");
        let mut c = api_rich();
        assert!(c.load(&a.save()));
        assert_eq!((moves(&c, end), c.w.net.slot_ways(q)), (want.clone(), ways), "{what}: loaded");
        assert_eq!(a.undo(), 0, "{}", a.issues());
        assert_eq!(a.save(), before, "{what}: undone to the bytes");
        assert_eq!(a.redo(), 0, "{}", a.issues());
        assert_eq!(moves(&a, end), want, "{what}: redone");
    }
}

#[test]
fn t5186_bare_quad_defaults_wwee_and_double_merges_preserve_directions() {
    for rh in [true, false] {
        let (left_w, right_w) = if rh { (WAY_BA, WAY_AB) } else { (WAY_AB, WAY_BA) };

        let mut a = api_rich_side(rh);
        assert_eq!(a.add_route(&ends(free(0.0, 1000.0), free(3000.0, 1000.0)), &[], 4, false), 0);
        let alt = a.route_pieces[0];
        let abab = [left_w, right_w, left_w, right_w];
        let aabb = [left_w, left_w, right_w, right_w];
        assert_eq!(a.w.net.slot_ways(alt), abab);
        let recs = a.w.net.edge_recs[alt as usize].recs();
        assert!(recs.iter().all(|r| !r.set));
        assert_eq!(recs.iter().map(|r| r.partner).collect::<Vec<_>>(), [Some(1), Some(0), Some(3), Some(2)]);
        assert_eq!(a.set_tracks_way(&[alt], &[1], &[left_w]), 0);
        assert_eq!(a.set_tracks_way(&[alt], &[1], &[0]), 0);
        assert_eq!(a.w.net.slot_ways(alt), abab);
        assert!(!a.w.net.edge_recs[alt as usize].recs()[1].set);

        a.set_quad_by_direction(true);
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(3000.0, 0.0)), &[], 4, false), 0, "{}", a.issues());
        let q = piece(&a, node_near(&a, 0.0, 0.0), node_near(&a, 3000.0, 0.0));
        assert_eq!(a.w.net.slot_ways(q), vec![left_w, left_w, right_w, right_w], "rh {rh}: bare 4-track default");
        let partners: Vec<Option<u8>> = a.w.net.edge_recs[q as usize].recs().iter().map(|r| r.partner).collect();
        assert_eq!(partners, vec![Some(3), Some(2), Some(1), Some(0)], "rh {rh}: partners 0-3 and 1-2");

        a.set_quad_by_direction(false);
        let end = node_near(&a, 3000.0, 0.0);
        assert_eq!(a.add_route(&ends(at_node(&a, end), free(6000.0, 0.0)), &[], 4, false), 0);
        let carried = a.route_pieces[0];
        assert_eq!(a.w.net.slot_ways(carried), vec![left_w, left_w, right_w, right_w]);
        a.set_route_ways(&[right_w, 0, 0, 0]);
        assert_eq!(a.add_route(&ends(free(0.0, 2000.0), free(3000.0, 2000.0)), &[], 4, false), 0);
        let picked = a.route_pieces[0];
        assert_eq!(a.w.net.slot_ways(picked), vec![right_w, right_w, left_w, right_w]);
        assert!(a.w.net.edge_recs[picked as usize].recs()[0].set);
        let mut loaded = api_rich_side(rh);
        assert!(loaded.load(&a.save()));
        for e in [alt, q, carried, picked] {
            assert_eq!(loaded.w.net.slot_ways(e), a.w.net.slot_ways(e));
        }

        for (grouped, picks, expected, mates) in [
            (false, [left_w, 0, 0, right_w], abab, [1, 0, 3, 2]),
            (true, abab, abab, [1, 0, 3, 2]),
            (false, aabb, aabb, [3, 2, 1, 0]),
        ] {
            let mut api = api_rich_side(rh);
            api.set_quad_by_direction(grouped);
            api.set_route_ways(&picks);
            assert_eq!(api.add_route(&ends(free(0.0, 0.0), free(3000.0, 0.0)), &[], 4, false), 0);
            let e = api.route_pieces[0];
            assert_eq!(api.w.net.slot_ways(e), expected);
            let recs = api.w.net.edge_recs[e as usize].recs();
            assert_eq!(recs.iter().map(|r| r.partner).collect::<Vec<_>>(), mates.map(Some));
        }

        // 2. Side-by-side merge of two double tracks into a 4-track bundle preserves W,E,W,E (no flat crossings).
        let mut b = api_rich_side(rh);
        assert_eq!(b.add_route(&ends(free(0.0, 0.0), free(4000.0, 0.0)), &[], 2, false), 0, "{}", b.issues());
        let d1 = piece(&b, node_near(&b, 0.0, 0.0), node_near(&b, 4000.0, 0.0));
        assert_eq!(b.add_route(&ends(free(0.0, -500.0), [2.0, d1 as f64, 2000.0, 0.0, 0.0]), &[], 2, false), 0, "{}", b.issues());
        let j = node_near(&b, 2000.0, 0.0);
        let d1_east = piece_to(&b, j, 4000.0, 0.0);
        assert_eq!(b.delete_edge(d1_east), 0, "{}", b.issues());
        assert_eq!(b.add_route(&ends(at_node(&b, j), free(4500.0, 0.0)), &[], 4, false), 0, "{}", b.issues());
        let q_side = piece_to(&b, j, 4500.0, 0.0);
        assert_eq!(b.w.net.slot_ways(q_side), vec![left_w, right_w, left_w, right_w], "rh {rh}: side-by-side merge preserves W,E,W,E");
        let side_partners: Vec<Option<u8>> = b.w.net.edge_recs[q_side as usize].recs().iter().map(|r| r.partner).collect();
        assert_eq!(side_partners, vec![Some(1), Some(0), Some(3), Some(2)], "rh {rh}: side-by-side merge partners 0-1 and 2-3");
        assert!(!has_crossing_move(&b, j), "rh {rh}: side-by-side merge has no flat crossings");

        // 3. Inner + outer merge of two doubles onto a 4-track end preserves W,W,E,E.
        let mut c = api_rich_side(rh);
        c.set_quad_by_direction(true);
        assert_eq!(c.add_route(&ends(free(0.0, 0.0), free(3000.0, 0.0)), &[], 4, false), 0, "{}", c.issues());
        let q_io = piece(&c, node_near(&c, 0.0, 0.0), node_near(&c, 3000.0, 0.0));
        let end = node_near(&c, 3000.0, 0.0);
        assert_eq!(c.add_route(&ends(at_node(&c, end), free(5000.0, 0.0)), &[], 2, false), 0, "{}", c.issues());
        assert_eq!(c.add_route(&ends(at_node(&c, end), free(5000.0, 700.0)), &[], 2, false), 0, "{}", c.issues());
        assert_eq!(c.w.net.slot_ways(q_io), vec![left_w, left_w, right_w, right_w], "rh {rh}: inner+outer merge keeps W,W,E,E");
    }
}

#[test]
fn t6817_a_double_onto_a_single_where_a_branch_meets() {
    #[derive(Debug, Copy, Clone)]
    enum Stroke { ToJoint, FromJoint, PickSingle, PickBranch }
    use Stroke::*;

    for stroke in [ToJoint, FromJoint, PickSingle, PickBranch] {
        let mut a = api_rich_side(true);
        let west = free(0.0, 0.0);
        assert_eq!(a.add_route(&ends(west, free(4000.0, 0.0)), &[], 1, false), 0, "{}", a.issues());
        let original = a.route_pieces[0];
        let split = [2.0, original as f64, 2000.0, 0.0, 0.0];
        assert_eq!(a.add_route(&ends(free(0.0, -500.0), split), &[], 1, false), 0, "{}", a.issues());
        let j = node_near(&a, 2000.0, 0.0);
        let west_half = piece(&a, node_near(&a, 0.0, 0.0), j);
        assert_eq!(a.delete_edge(west_half), 0, "{}", a.issues());
        let single = piece_to(&a, j, 4000.0, 0.0);
        let branch = piece(&a, node_near(&a, 0.0, -500.0), j);
        let joint = at_node(&a, j);
        match stroke {
            PickSingle => a.set_route_pick(&[-1.0, -1.0, -1.0, single as f64, 0.0, 0.0]),
            PickBranch => a.set_route_pick(&[-1.0, -1.0, -1.0, branch as f64, 0.0, a.w.net.edge_len[branch as usize]]),
            _ => {}
        }
        let route = if matches!(stroke, FromJoint) { ends(joint, west) } else { ends(west, joint) };
        assert_eq!(a.add_route(&route, &[], 2, false), 0, "{stroke:?} {:?}", a.issues());
        let double = a.route_pieces[0];
        for slot in 0..2 {
            assert!(mates(&a, double, slot, j).contains(&id_of(&a, single, 0, j)), "{stroke:?} slot {slot}");
        }
        let at = moves(&a, j);
        assert!((0..2).any(|i| at.contains(&((single, 0), (double, i))) && at.contains(&((double, 1 - i), (single, 0)))),
            "{stroke:?} moves {at:?}");
        assert_eq!(a.edge_way(single), 0, "{stroke:?}");
    }
}

/// T-6150 (R13): pieces of different track counts (3x2, 4x2, 4x3) meet in a fan; a full mesh (as her node 504) flags
/// every pair off Auto's fan in `off_track_pairs`, and pasting it as an old clip keeps Auto's fan with I6 clean and no
/// crossover-like lead.
#[test]
fn t6150_a_wider_end_meets_a_narrower_one_in_a_fan() {
    for (wide, narrow) in [(3u8, 2u8), (4, 2), (4, 3)] {
        let mut a = api();
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], wide, false), 0, "{}", a.issues());
        let n = node_near(&a, 2000.0, 0.0);
        a.set_route_join(&[2000.0, 0.0, f64::NAN, f64::NAN]);
        assert_eq!(a.add_route(&ends(at_node(&a, n), free(4000.0, 0.0)), &[], narrow, false), 0, "{}", a.issues());
        let w_edge = piece(&a, node_near(&a, 0.0, 0.0), n);
        let n_edge = piece_to(&a, n, 4000.0, 0.0);
        let w_ids: Vec<u32> = (0..wide as usize).map(|s| id_of(&a, w_edge, s, n)).collect();
        let n_ids: Vec<u32> = (0..narrow as usize).map(|s| id_of(&a, n_edge, s, n)).collect();

        // Inject full mesh (every wider track to every narrower one, as her node 504).
        let mut full = vec![];
        for &u in &w_ids {
            for &v in &n_ids {
                full.push((u.min(v), u.max(v)));
            }
        }
        full.sort_unstable();
        a.w.net.set_conns(n, full.clone());

        let bad = a.w.net.off_track_pairs(n);
        assert_eq!(bad.len(), (wide as usize) * (narrow as usize) - wide as usize, "{wide}x{narrow}: off_track_pairs drops non-fan pairs: {bad:?}");
        for pr in &bad {
            assert!(full.contains(pr), "{wide}x{narrow}: off_track pair {pr:?} not in full mesh");
        }

        // Paste as an old clip (below STORED_JOINS_LEVEL): extra non-meeting merges drop, leaving `narrow` 1-to-1 pairs, I6 clean.
        let clip = a.save();
        let mut b = api();
        assert_eq!(b.paste(&clip, crate::track::save::STORED_JOINS_LEVEL - 1), 0, "{}", b.issues());
        let pn = node_near(&b, 2000.0, 0.0);
        assert!(b.w.net.off_track_pairs(pn).is_empty(), "{wide}x{narrow}: I6 clean after paste: {:?}", b.w.net.off_track_pairs(pn));

        let ends_p = b.w.net.node_ends(pn);
        let pw = ends_p.iter().find(|e| b.w.net.edge_tracks[e.edge as usize] == wide).unwrap().edge;
        let pnr = ends_p.iter().find(|e| b.w.net.edge_tracks[e.edge as usize] == narrow).unwrap().edge;
        let pairs = b.w.net.conns_at(pn);
        if wide == 4 && narrow == 3 {
            // R9 (T-7209): end eases make wide slot 2 meet hand-linked narrow slot 1, so all 4 fan pairs join.
            assert_eq!(pairs, &[(1, 5), (2, 6), (3, 6), (4, 7)]);
        } else {
            assert_eq!(pairs.len(), narrow as usize, "{wide}x{narrow}: settled 1-to-1 pairs has {narrow} pairs, got {pairs:?}");

            let rank_of = |id: u32| {
                let me = ends_p.iter().find(|x| x.at.id == id).unwrap();
                ends_p.iter().filter(|x| x.at.port == me.at.port && x.at.pos < me.at.pos).count()
            };
            let mut mapped = vec![];
            for s in 0..narrow as usize {
                let nid = id_of(&b, pnr, s, pn);
                let ms: Vec<u32> = pairs.iter().filter_map(|&(x, y)| if x == nid { Some(y) } else if y == nid { Some(x) } else { None }).collect();
                assert_eq!(ms.len(), 1, "{wide}x{narrow}: narrower slot {s} meets 1 wider track, got {ms:?}");
                mapped.push((rank_of(ms[0]), rank_of(nid)));
            }
            mapped.sort_unstable();
            for w in mapped.windows(2) {
                assert!(w[0].1 < w[1].1, "{wide}x{narrow}: settled meetings cross: {mapped:?}");
            }
        }
        assert!(b.w.net.leads_at(&[pw, pnr]).iter().all(|l| l.node != pn), "{wide}x{narrow}: no diagonal lead at pn");
    }

    // T-6150: Auto 2-3-2 corridor (two doubles flanking a triple, unconverted): the odd extra track stays on the same
    // physical side at both ends of the triple, so no triple track meets d0 at one end and d1 at the other.
    for rh in [true, false] {
        let mut a = api_rich_side(rh);
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let x = node_near(&a, 2000.0, 0.0);
        assert_eq!(a.add_route(&ends(at_node(&a, x), free(4000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let y = node_near(&a, 4000.0, 0.0);
        assert_eq!(a.add_route(&ends(at_node(&a, y), free(6000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let (wx, xy, ye) = (piece(&a, node_near(&a, 0.0, 0.0), x), piece(&a, x, y), piece(&a, y, node_near(&a, 6000.0, 0.0)));
        lay_auto(&mut a, xy, &[3, 3, 3], &[]);
        for s in 0..3 {
            let at_x = a.w.net.joined_ends(xy, 0, s);
            let at_y = a.w.net.joined_ends(xy, 1, s);
            assert_eq!(at_x.len(), 1, "rh {rh} slot {s} at X: {at_x:?}");
            assert_eq!(at_y.len(), 1, "rh {rh} slot {s} at Y: {at_y:?}");
            assert_eq!(at_x[0].0, wx);
            assert_eq!(at_y[0].0, ye);
            assert_eq!(at_x[0].2, at_y[0].2, "rh {rh}: triple slot {s} meets the same double slot at both ends (X={}, Y={})", at_x[0].2, at_y[0].2);
        }
    }
}

/// T-6188 + T-6189 (R68, R66): a double branched mid-way off a quad joins whichever adjacent pair the pointer picked
/// (middle or either side), starts on their rails, copies their ways (unset, preview == laid), keeps unpicked lean
/// pairing unchanged, and pairs in lateral order even when the drawn double is wider spaced than the quad.
#[test]
fn t6188_t6189_branch_joins_picked_pair_and_copies_its_ways() {
    // The click points west, but after sliding west past the platform the target
    // lies east of the junction. Clearance still forces the branch to leave west.
    let mut a = api_rich_side(true);
    a.set_quad_by_direction(true);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(6000.0, 0.0)), &[], 4, false), 0);
    let host = a.route_pieces[0];
    assert_eq!(a.add_station_as(3, host, 3000.0, 0.0, 200, "S".into(), draw::TEMPLATE_ISLAND, 4, 3000.0, 0.0), 0, "{}", a.issues());
    let stroke = ends([2.0, host as f64, 3000.0, 0.0, 0.0], free(2950.0, -2000.0));
    a.set_route_pick(&[host as f64, 1.0, 3000.0, -1.0, -1.0, f64::NAN]);
    assert_eq!(a.add_route(&stroke, &[], 2, false), 0, "{}", a.issues());
    let branch = a.route_pieces[0];
    let net = &a.w.net;
    assert!(net.node_x[net.edge_a[branch as usize] as usize] < 2950.0);
    let pairs = [0, 1].map(|i| {
        let joined = net.joined_ends(branch, 0, i);
        assert_eq!(joined.len(), 1);
        (i, joined[0].2)
    });
    assert_eq!(pairs, [(0, 2), (1, 1)]);

    let rail_pt = |a: &TrackApi, e: u32, slot: usize, node: u32| -> [f64; 2] {
        let net = &a.w.net;
        let s = if net.edge_a[e as usize] == node { 0.0 } else { net.edge_len[e as usize] };
        let key = net.edge_recs[e as usize].recs()[slot].key;
        let p = net.rail(e, key).point(s);
        [p[0], p[1]]
    };

    for (rh, side) in [(true, 1.0), (true, -1.0), (false, 1.0), (false, -1.0)] {
        let (left_w, right_w) = if rh { (WAY_BA, WAY_AB) } else { (WAY_AB, WAY_BA) };
        let q_ways = [left_w, left_w, right_w, right_w];

        // Picked windows (0,1), (1,2), (2,3)
        let inner = if side > 0.0 { 0 } else { 1 };
        for (s0, s1, only_inner) in [(0usize, 1usize, false), (1, 2, false), (2, 3, false), (inner, inner + 1, true)] {
            let mut a = api_rich_side(rh);
            a.set_quad_by_direction(true);
            assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(6000.0, 0.0)), &[], 4, false), 0, "{}", a.issues());
            let q = piece(&a, node_near(&a, 0.0, 0.0), node_near(&a, 6000.0, 0.0));
            let stroke = ends([2.0, q as f64, 1000.0, 0.0, 0.0], free(3500.0, side * 1500.0));
            let (first, second) = if only_inner { (1.0, -1.0) } else { (s0 as f64, s1 as f64) };
            let pick = [q as f64, first, 1000.0, second, -1.0, -1.0, f64::NAN, -1.0];

            // Preview ways match laid ways (checked on one window per (rh, side))
            let preview_ways = if only_inner || (s0, s1) == (0, 1) {
                a.set_route_pick(&pick);
                let pv = a.preview_route(&stroke, &[], 2, false);
                assert_eq!(pv[0], 1.0, "rh {rh}, side {side}, ({s0},{s1}) preview: {}", a.issues());
                Some(a.route_slot_ways())
            } else {
                None
            };

            let dots = a.preview_dots();
            a.set_route_pick(&pick);
            assert_eq!(a.add_route(&stroke, &[], 2, false), 0, "rh {rh}, side {side}, ({s0},{s1}): {}", a.issues());
            let j = node_near(&a, 1000.0, 0.0);
            let q_behind = piece(&a, node_near(&a, 0.0, 0.0), j);
            let q_ahead = piece(&a, j, node_near(&a, 6000.0, 0.0));
            let br = piece(&a, j, node_near(&a, 3500.0, side * 1500.0));

            // Double pairs 1-to-1 in order with exactly the picked two of q_behind
            assert_eq!(
                (mates(&a, br, 0, j), mates(&a, br, 1, j)),
                (vec![id_of(&a, q_behind, s0, j)], vec![id_of(&a, q_behind, s1, j)]),
                "rh {rh}, side {side}, ({s0},{s1}): branch pairs with picked pair in order"
            );
            // Both quad halves still carry on slot to slot
            for sl in 0..4 {
                assert!(
                    mates(&a, q_behind, sl, j).contains(&id_of(&a, q_ahead, sl, j)),
                    "rh {rh}, side {side}, ({s0},{s1}): quad slot {sl} carries on"
                );
            }
            // For bend-side windows (R13/R66): the branch's two moves never cross each other, every crossing pair at `j`
            // is a branch move against the outer picked slot's through move (real flat double junction diamond), and no
            // unpicked slot's through move is crossed.
            if (side > 0.0 && (s0, s1) == (0, 1)) || (side < 0.0 && (s0, s1) == (2, 3)) {
                let net = &a.w.net;
                let nt = net.node_compiled(j);
                let end_ps = |ei: u16| -> (u32, usize) {
                    let tr = net.track(nt.ends[ei as usize].track);
                    (tr.piece, net.edge_recs[tr.piece as usize].slot_of(tr.key).unwrap() as usize)
                };
                let is_branch = |&(ea, eb): &(u16, u16)| {
                    let (pa, pb) = (end_ps(ea).0, end_ps(eb).0);
                    pa == br || pb == br
                };
                let through_slot = |&(ea, eb): &(u16, u16)| -> Option<usize> {
                    let ((pa, sa), (pb, sb)) = (end_ps(ea), end_ps(eb));
                    ((pa == q_behind && pb == q_ahead) || (pa == q_ahead && pb == q_behind)).then_some(sa.min(sb))
                };
                let outer_picked = if side > 0.0 { s0 } else { s1 };
                for (i, m0) in nt.moves.iter().enumerate() {
                    for m1 in &nt.moves[i + 1..] {
                        let ends = |m: &(u16, u16)| net.move_ends(j, (m.0 as usize, m.1 as usize));
                        if net.moves_cross(j, ends(m0), ends(m1)) {
                            assert!(!(is_branch(m0) && is_branch(m1)), "rh {rh}, side {side}, ({s0},{s1}): branch moves cross each other");
                            let ok = (is_branch(m0) && through_slot(m1) == Some(outer_picked))
                                || (is_branch(m1) && through_slot(m0) == Some(outer_picked));
                            assert!(ok, "rh {rh}, side {side}, ({s0},{s1}): unexpected crossing between {:?} and {:?}", (end_ps(m0.0), end_ps(m0.1)), (end_ps(m1.0), end_ps(m1.1)));
                        }
                    }
                }
            }
            // Double starts on the picked rails (within MEET_M = 1e-3)
            for (bi, qi) in [(0, s0), (1, s1)] {
                let p_br = rail_pt(&a, br, bi, j);
                let p_q = rail_pt(&a, q_behind, qi, j);
                if only_inner {
                    assert_eq!(dots.len(), 6);
                    let dot = &dots[3 * bi..];
                    assert_eq!(dot[2], 0.0);
                    assert!((dot[0] - p_q[0]).hypot(dot[1] - p_q[1]) <= 1e-3);
                }
                let d = (p_br[0] - p_q[0]).hypot(p_br[1] - p_q[1]);
                assert!(d <= 1e-3, "rh {rh}, side {side}, ({s0},{s1}): track {bi} starts on rail {qi}, gap {d:.4} m");
            }
            // Ways copied from the picked tracks, unset; preview matches laid
            let want_ways = vec![q_ways[s0], q_ways[s1]];
            assert_eq!(a.w.net.slot_ways(br), want_ways, "rh {rh}, side {side}, ({s0},{s1}): copied ways");
            assert!(a.w.net.edge_recs[br as usize].recs().iter().all(|r| !r.set), "rh {rh}, side {side}, ({s0},{s1}): copied ways unset");
            if let Some(pw) = preview_ways {
                assert_eq!(pw, want_ways, "rh {rh}, side {side}, ({s0},{s1}): preview ways == laid");
            }
        }

        // Unpicked branch keeps today's lean rule (north bend -> (0,1), south bend -> (2,3))
        let mut u = api_rich_side(rh);
        assert_eq!(u.add_route(&ends(free(0.0, 0.0), free(6000.0, 0.0)), &[], 4, false), 0, "{}", u.issues());
        let qu = piece(&u, node_near(&u, 0.0, 0.0), node_near(&u, 6000.0, 0.0));
        u.set_route_pick(&[]);
        assert_eq!(u.add_route(&ends([2.0, qu as f64, 1000.0, 0.0, 0.0], free(3500.0, side * 1500.0)), &[], 2, false), 0, "{}", u.issues());
        let ju = node_near(&u, 1000.0, 0.0);
        let q_beh = piece(&u, node_near(&u, 0.0, 0.0), ju);
        let bru = piece(&u, ju, node_near(&u, 3500.0, side * 1500.0));
        let (u0, u1) = if side > 0.0 { (0, 1) } else { (2, 3) };
        assert_eq!(
            (mates(&u, bru, 0, ju), mates(&u, bru, 1, ju)),
            (vec![id_of(&u, q_beh, u0, ju)], vec![id_of(&u, q_beh, u1, ju)]),
            "rh {rh}, side {side}: unpicked branch keeps lean pairing"
        );
    }

    // Turned middle pair on quad: branch off middle copies the turned ways (right_w, left_w), unset
    for rh in [true, false] {
        let (left_w, right_w) = if rh { (WAY_BA, WAY_AB) } else { (WAY_AB, WAY_BA) };
        let mut a = api_rich_side(rh);
        a.set_quad_by_direction(true);
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(6000.0, 0.0)), &[], 4, false), 0, "{}", a.issues());
        let q = piece(&a, node_near(&a, 0.0, 0.0), node_near(&a, 6000.0, 0.0));
        assert_eq!(a.set_tracks_way(&[q, q], &[1, 2], &[right_w, left_w]), 0, "{}", a.issues());
        a.set_route_pick(&[q as f64, 1.0, 1000.0, 2.0, -1.0, -1.0, f64::NAN, -1.0]);
        assert_eq!(a.add_route(&ends([2.0, q as f64, 1000.0, 0.0, 0.0], free(3500.0, 1500.0)), &[], 2, false), 0, "{}", a.issues());
        let j = node_near(&a, 1000.0, 0.0);
        let br = piece(&a, j, node_near(&a, 3500.0, 1500.0));
        assert_eq!(a.w.net.slot_ways(br), vec![right_w, left_w], "rh {rh}: turned middle pair copied");
        assert!(a.w.net.edge_recs[br as usize].recs().iter().all(|r| !r.set), "rh {rh}: turned middle pair unset");
    }

    // Wider-spaced double (16 m pitch) branching off a 4 m quad still joins the picked window (1, 2) in order
    let mut w = api_rich_side(true);
    assert_eq!(w.add_route(&ends(free(0.0, 0.0), free(6000.0, 0.0)), &[], 4, false), 0, "{}", w.issues());
    let qw = piece(&w, node_near(&w, 0.0, 0.0), node_near(&w, 6000.0, 0.0));
    w.set_track_spacing(16.0);
    w.set_route_pick(&[qw as f64, 1.0, 1000.0, 2.0, -1.0, -1.0, f64::NAN, -1.0]);
    assert_eq!(w.add_route(&ends([2.0, qw as f64, 1000.0, 0.0, 0.0], free(3500.0, 1500.0)), &[], 2, false), 0, "{}", w.issues());
    let jw = node_near(&w, 1000.0, 0.0);
    let q_beh = piece(&w, node_near(&w, 0.0, 0.0), jw);
    let brw = piece(&w, jw, node_near(&w, 3500.0, 1500.0));
    assert_eq!(
        (mates(&w, brw, 0, jw), mates(&w, brw, 1, jw)),
        (vec![id_of(&w, q_beh, 1, jw)], vec![id_of(&w, q_beh, 2, jw)]),
        "16 m double off 4 m quad joins picked window (1, 2) in order"
    );
}

/// T-6551: two 6-track strokes end to end, deleting slots 4 and 5 of the second piece leaves
/// no diagonal links, keeps tracks 0..3 running straight on, and refuses track 5 -> track 3.
#[test]
fn t6551_delete_tracks_keeps_straight_joins() {
    let mut a = api_rich_side(true);
    a.set_auto_crossovers(false);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1000.0, 0.0)), &[], 6, false), 0, "{}", a.issues());
    let j = node_near(&a, 1000.0, 0.0);
    assert_eq!(a.add_route(&ends(at_node(&a, j), free(2000.0, 0.0)), &[], 6, false), 0, "{}", a.issues());
    let n0 = node_near(&a, 0.0, 0.0);
    let n2 = node_near(&a, 2000.0, 0.0);
    let e0 = piece(&a, n0, j);
    let e1 = piece(&a, j, n2);
    // Make all tracks two-way so moves can be checked directly
    let all_edges = vec![e0; 6];
    let all_slots: Vec<u8> = (0..6).collect();
    let all_both = vec![WAY_AB | WAY_BA; 6];
    assert_eq!(a.set_tracks_way(&all_edges, &all_slots, &all_both), 0, "{}", a.issues());
    let all_edges1 = vec![e1; 6];
    assert_eq!(a.set_tracks_way(&all_edges1, &all_slots, &all_both), 0, "{}", a.issues());
    // Delete slots 4 and 5 of e1
    assert_eq!(a.delete_station_track(&[e1, e1], &[4, 5], &[], u32::MAX), 0, "{}", a.issues());
    assert!(a.w.net.leads_at(&[e0, e1]).is_empty(), "no diagonal leads: {:?}", a.w.net.leads_at(&[e0, e1]));
    let mv = moves(&a, j);
    for s in 0..4usize {
        assert!(mv.contains(&((e0, s), (e1, s))), "track {s} runs straight on: {mv:?}");
    }
    assert!(!mv.contains(&((e0, 5), (e1, 3))), "diagonal 5 -> 3 refused: {mv:?}");
    assert!(!mv.contains(&((e0, 4), (e1, 3))), "diagonal 4 -> 3 refused: {mv:?}");
    assert!(a.w.net.node_ends(j).iter().all(|x| x.at.id != 0), "all end ids stored");

    // 3 to 8 tracks, 1 or 2 outer tracks deleted, either side, either piece, blueprint and built, undo
    for n in 3u8..=8 {
        for built in [false, true] {
            for left_side in [true, false] {
                for del_first in [false, true] {
                    let mut a = api_rich_side(true);
                    a.set_auto_crossovers(false);
                    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1000.0, 0.0)), &[], n, false), 0, "{}", a.issues());
                    let j = node_near(&a, 1000.0, 0.0);
                    assert_eq!(a.add_route(&ends(at_node(&a, j), free(2000.0, 0.0)), &[], n, false), 0, "{}", a.issues());
                    let e0 = piece(&a, node_near(&a, 0.0, 0.0), j);
                    let e1 = piece(&a, j, node_near(&a, 2000.0, 0.0));
                    if built {
                        assert_eq!(a.construct_all(), 0, "{}", a.issues());
                    }
                    let target = if del_first { e0 } else { e1 };
                    let del_cnt = if n >= 4 { 2usize } else { 1 };
                    let slots: Vec<u8> = if left_side { (0..del_cnt as u8).collect() } else { (n - del_cnt as u8..n).collect() };
                    assert_eq!(a.delete_station_track(&vec![target; del_cnt], &slots, &[], u32::MAX), 0, "n={n} built={built}: {}", a.issues());
                    assert!(a.w.net.leads_at(&[e0, e1]).is_empty(), "n={n} built={built}: no leads");
                    assert!(a.w.net.off_track_pairs(j).is_empty(), "n={n} built={built}: no off-track pairs");
                    assert!(a.w.net.node_ends(j).iter().all(|x| x.at.id != 0), "n={n} built={built}: all end ids stored");
                    if !built {
                        assert_eq!(a.undo(), 0, "undo n={n}: {}", a.issues());
                        assert_eq!(a.w.net.edge_tracks[target as usize], n);
                    }
                }
            }
        }
    }

    // T-7868: a stretch of double narrowed in one edit, by either delete tool, keeps every joint of the kept track
    for minus in [false, true] {
        for side in 0..2u8 {
            let case = format!("minus={minus} side={side}");
            // auto crossovers on: a line between end stations gets its turnbacks, as in the game
            let mut a = api_rich_side(true);
            a.set_auto_crossovers(true);
            assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
            for k in 1..5 {
                let from = node_near(&a, k as f64 * 1000.0, 0.0);
                assert_eq!(a.add_route(&ends(at_node(&a, from), free((k + 1) as f64 * 1000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
            }
            let n: Vec<u32> = (0..6).map(|k| node_near(&a, k as f64 * 1000.0, 0.0)).collect();
            let stops = [tool_station(&mut a, n[0], 200, "W"), tool_station(&mut a, n[5], 200, "E")];
            let l = a.new_line_id();
            assert_eq!(a.set_line_with_trains(l, &stops, 4, 2, 0, 0, 0, "L".into()), 0, "{}", a.issues());
            assert_eq!(a.construct_all(), 0, "{}", a.issues());
            // the turnbacks split the end pieces; the three middle ones are whole
            let mid: Vec<u32> = (1..4).map(|k| piece(&a, n[k], n[k + 1])).collect();
            // how many of the four inner joints pass a train from one piece to another
            let joined = |a: &TrackApi| (1..5).filter(|&k| moves(a, n[k]).iter().any(|&((x, _), (y, _))| x != y)).count();
            let runs = |a: &TrackApi| [(0, 1), (1, 0)].map(|(i, j)| a.hop_way(stops[i], stops[j], false, true) == HopWay::Reaches);
            assert_eq!((joined(&a), runs(&a)), (4, [true, true]), "{case}");
            let r = if minus { a.remove_outer_track(&mid, side as i32 * 2 - 1) } else { a.delete_station_track(&mid, &[side; 3], &[], u32::MAX) };
            assert_eq!(r, 0, "{case}: {}", a.issues());
            assert!(mid.iter().all(|&x| a.w.net.edge_tracks[x as usize] == 1), "{case}");
            // one one-way track is left in the middle, so trains still get through, one way only
            let after = runs(&a);
            assert_eq!((joined(&a), after[0] != after[1]), (4, true), "{case}: {after:?}");
        }
    }
}

/// T-6551 (review finding 1): a 0.5.0.2-shaped passing-track station near a plain joint (where passing and line rails
/// meet each other at the joint while the outer track is pushed aside by T-6570's double push), island and side,
/// opened as an old save (`< STORED_JOINS_LEVEL`), keeps both joins and keeps every line running on its own track.
#[test]
fn t6551_old_save_0502_passing_tracks_stay_joined() {
    for template in [0u8, 1] {
        let mut a = api_rich_side(true);
        // Short middle piece (280 m) between two existing plain joints, 120 m platform (80 m to each joint -> triggers
        // T-6570 double push so passing + line rails meet each other at the joint while outer track is pushed away).
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(500.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let ja = node_near(&a, 500.0, 0.0);
        assert_eq!(a.add_route(&ends(at_node(&a, ja), free(780.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let jb = node_near(&a, 780.0, 0.0);
        assert_eq!(a.add_route(&ends(at_node(&a, jb), free(1300.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let e0 = piece(&a, node_near(&a, 0.0, 0.0), ja);
        let e1 = piece(&a, ja, jb);
        let e2 = piece(&a, jb, node_near(&a, 1300.0, 0.0));
        assert_eq!(a.add_station_as(2, e0, 250.0, 0.0, 120, "W".into(), template, 2, 250.0, 0.0), 0, "{}", a.issues());
        assert_eq!(a.add_station_as(2, e1, 640.0, 0.0, 120, "M".into(), template, 2, 640.0, 0.0), 0, "{}", a.issues());
        assert_eq!(a.add_station_as(2, e2, 1050.0, 0.0, 120, "E".into(), template, 2, 1050.0, 0.0), 0, "{}", a.issues());
        let sw = node_near(&a, 250.0, 0.0);
        let sm = node_near(&a, 640.0, 0.0);
        let se = node_near(&a, 1050.0, 0.0);
        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, &[sw, sm, se], 4, 2, 0, 0, 0, "L".into()), 0, "{}", a.issues());
        assert_eq!(a.add_passing_tracks(&[sm]), 0, "template={template}: {}", a.issues());
        let m_edge = a.w.net.anchor_of(sm).unwrap().0;
        let na = a.w.net.edge_a[m_edge as usize];
        let nb = a.w.net.edge_b[m_edge as usize];
        let conns_a_before = a.w.net.conns_at(na).to_vec();
        let conns_b_before = a.w.net.conns_at(nb).to_vec();
        let path_slots = |api: &TrackApi, l: u32| -> Vec<(u32, Option<u8>)> {
            api.w.net.line_path(l).iter().map(|&p| {
                let e = path_edge(p);
                let slot = api.w.net.entry_track(p).and_then(|t| api.w.net.edge_recs[e as usize].slot_of(api.w.net.track(t).key));
                (e, slot)
            }).collect()
        };
        let path_before = path_slots(&a, l);
        assert!(!a.w.net.line_broken[l as usize], "template={template}: line runs before save");

        // Open as an old save (< STORED_JOINS_LEVEL): co-located fan-ins stay joined, line keeps its track.
        let saved = a.save();
        let mut b = api_rich_side(true);
        b.set_load_level(crate::track::save::STORED_JOINS_LEVEL - 1);
        assert!(b.load(&saved), "template={template}: old save loads");
        assert!(!b.w.net.line_broken[l as usize], "template={template}: line stays running after old-save load");
        assert_eq!(path_slots(&b, l), path_before, "template={template}: line keeps its track");
        assert_eq!(b.w.net.conns_at(na), &conns_a_before[..], "template={template}: node na keeps passing+line joins");
        assert_eq!(b.w.net.conns_at(nb), &conns_b_before[..], "template={template}: node nb keeps passing+line joins");
        assert!(b.w.net.off_track_pairs(na).is_empty(), "template={template}: I6 accepts co-located fan-in at na");
        assert!(b.w.net.off_track_pairs(nb).is_empty(), "template={template}: I6 accepts co-located fan-in at nb");
    }
}

/// T-7286: legacy Left/Right side join codes (1/2) in an encoded save decode as `Join::Auto`, keeping stored pairs,
/// player-set one-way directions, and running lines; pre-level-94 saves without stored ids also load cleanly as `Auto`.
#[test]
fn t7286_old_side_joins_convert_to_link_on_load() {
    use crate::track::tracks::Join;
    let mut a = api_rich_side(true);
    // Double trunk a -> ja -> jb -> b, loop b -> c -> a, and a single bypass d1 -> pass -> d3 off ja..jb.
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let n_a = node_near(&a, 0.0, 0.0);
    let ja = node_near(&a, 1000.0, 0.0);
    assert_eq!(a.add_route(&ends(at_node(&a, ja), free(5000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let jb = node_near(&a, 5000.0, 0.0);
    assert_eq!(a.add_route(&ends(at_node(&a, jb), free(6000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let n_b = node_near(&a, 6000.0, 0.0);
    assert_eq!(a.add_route(&ends(at_node(&a, n_b), free(6800.0, 1500.0)), &[6800.0, 0.0, 120.0, 0.0], 2, false), 0, "{}", a.issues());
    let n_c = node_near(&a, 6800.0, 1500.0);
    assert_eq!(
        a.add_route(&ends(at_node(&a, n_c), at_node(&a, n_a)), &[6800.0, 8000.0, 120.0, 0.0, -800.0, 8000.0, 120.0, 0.0, -800.0, 0.0, 120.0, 0.0], 2, false),
        0,
        "{}",
        a.issues()
    );
    assert_eq!(a.add_route(&ends(at_node(&a, ja), free(2000.0, -400.0)), &[], 1, false), 0, "{}", a.issues());
    let p1 = node_near(&a, 2000.0, -400.0);
    assert_eq!(a.add_route(&ends(at_node(&a, p1), free(4000.0, -400.0)), &[], 1, false), 0, "{}", a.issues());
    let p2 = node_near(&a, 4000.0, -400.0);
    assert_eq!(a.add_route(&ends(at_node(&a, p2), at_node(&a, jb)), &[], 1, false), 0, "{}", a.issues());
    let a_ja = piece(&a, n_a, ja);
    let jb_b = piece(&a, jb, n_b);
    let d1 = piece(&a, ja, p1);
    let d3 = piece(&a, p2, jb);
    for (p, x, y, name) in [(a_ja, 500.0, 0.0, "A"), (jb_b, 5500.0, 0.0, "B")] {
        assert_eq!(a.add_station_as(2, p, x, y, 200, name.into(), 0, 2, x, y), 0, "{}", a.issues());
    }
    let sa = node_near(&a, 500.0, 0.0);
    let sb = node_near(&a, 5500.0, 0.0);
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[sa, sb], 4, 2, 0, 0, 0, "L".into()), 0, "{}", a.issues());
    assert!(!a.line_broken(l));

    // Reset d1 end a and d3 end b to Auto (no Link bit) and give each a fan pair to BOTH tracks of the 2+ piece
    // across, then patch legacy side join codes directly into the encoded TWT7 save: d1 end a = Right (2), d3 end b = Left (1).
    a.w.net.edge_recs[d1 as usize].set_join(0, Join::Auto);
    a.w.net.edge_recs[d3 as usize].set_join(1, Join::Auto);
    let across_2plus = |api: &TrackApi, n: u32, sgl_e: u32, sgl_w: usize| -> Vec<(u32, usize)> {
        let p = api.w.net.ports_at(n);
        let my_side = p.side[p.find(sgl_e, sgl_w as u32).unwrap()];
        (0..p.n as usize)
            .filter(|&k| p.side[k] != my_side && api.w.net.edge_tracks[(p.end[k] >> 1) as usize] >= 2)
            .map(|k| (p.end[k] >> 1, (p.end[k] & 1) as usize))
            .collect()
    };
    for (n, sgl_e, sgl_w) in [(ja, d1, 0usize), (jb, d3, 1usize)] {
        let sid = a.w.net.edge_recs[sgl_e as usize].recs()[0].end[sgl_w];
        let mut conns = a.w.net.conns_at(n).to_vec();
        for (dbl_e, dbl_w) in across_2plus(&a, n, sgl_e, sgl_w) {
            for r in a.w.net.edge_recs[dbl_e as usize].recs() {
                let oid = r.end[dbl_w];
                conns.push((sid.min(oid), sid.max(oid)));
            }
        }
        a.w.net.set_conns(n, conns);
    }
    let base = a.save();
    let patch_byte = |api: &mut TrackApi, base_bytes: &[u8], e: u32, end: usize, mask: u8| -> usize {
        let orig = api.w.net.edge_recs[e as usize].recs()[0].join[end];
        api.w.net.edge_recs[e as usize].set_join(end, Join::Loose);
        let loose = api.save();
        api.w.net.edge_recs[e as usize].set_join(end, orig);
        let diffs: Vec<usize> = (0..base_bytes.len().min(loose.len())).filter(|&i| base_bytes[i] != loose[i]).collect();
        assert_eq!(diffs.len(), 1, "single join code byte differs");
        let idx = diffs[0];
        assert_eq!(loose[idx], base_bytes[idx] | mask);
        idx
    };
    let idx_d1 = patch_byte(&mut a, &base, d1, 0, 3);
    let idx_d3 = patch_byte(&mut a, &base, d3, 1, 3 << 2);
    let mut legacy = base.clone();
    legacy[idx_d1] |= 2; // d1 end a: Right
    legacy[idx_d3] |= 1 << 2; // d3 end b: Left

    // 1. Legacy side join codes load as Join::Auto, keeping stored fan pairs, storing the joined one-way direction, and keeping the line running.
    let mut b = api_rich_side(true);
    b.set_load_level(crate::track::save::LEVEL);
    assert!(b.load(&legacy), "legacy side-join save loads cleanly");
    assert!(b.w.net.old_side_joins.is_empty(), "old_side_joins cleared after load pair repair");
    let ja_b = node_near(&b, 1000.0, 0.0);
    let jb_b_n = node_near(&b, 5000.0, 0.0);
    let p1_b = node_near(&b, 2000.0, -400.0);
    let p2_b = node_near(&b, 4000.0, -400.0);
    let d1_b = piece(&b, ja_b, p1_b);
    let pass_b = piece(&b, p1_b, p2_b);
    let d3_b = piece(&b, p2_b, jb_b_n);
    assert_eq!(b.w.net.end_join(d1_b << 1), Join::Auto, "d1 end a loads as Auto");
    assert_eq!(b.w.net.end_join(d3_b << 1 | 1), Join::Auto, "d3 end b loads as Auto");
    let d1_links: Vec<_> = b.w.net.linked_ends(d1_b << 1, 0).into_iter().filter(|&(o, _)| b.w.net.edge_tracks[(o >> 1) as usize] >= 2).collect();
    let d3_links: Vec<_> = b.w.net.linked_ends(d3_b << 1 | 1, 0).into_iter().filter(|&(o, _)| b.w.net.edge_tracks[(o >> 1) as usize] >= 2).collect();
    assert_eq!(d1_links.len(), 2, "d1 keeps its stored pairs");
    assert_eq!(d3_links.len(), 2, "d3 keeps its stored pairs");
    assert_eq!([b.w.net.edge_way(d1_b), b.w.net.edge_way(pass_b), b.w.net.edge_way(d3_b)], [1, 1, 1]);
    let joins = b.join_edges();
    let code_of = |e: u32| joins.chunks_exact(2).find(|c| c[0] == e).map_or(0, |c| c[1]);
    assert_eq!(code_of(d1_b), 0, "Auto end reports 0 join code");
    assert_eq!(code_of(d3_b), 0, "Auto end reports 0 join code");
    assert!(!b.line_broken(0), "line keeps running");

    // 2. Player-set one-way single (`way = 2`) with legacy Right side join loads as Auto and keeps its player-set way.
    a.w.net.edge_recs[d1 as usize].set_way(2);
    let rev_base = a.save();
    let idx_rev = patch_byte(&mut a, &rev_base, d1, 0, 3);
    let mut rev_legacy = rev_base.clone();
    rev_legacy[idx_rev] |= 2;
    let mut c = api_rich_side(true);
    assert!(c.load(&rev_legacy), "player one-way legacy save loads cleanly");
    let d1_c = piece(&c, node_near(&c, 1000.0, 0.0), node_near(&c, 2000.0, -400.0));
    assert_eq!(c.w.net.end_join(d1_c << 1), Join::Auto);
    assert_eq!(c.w.net.edge_way(d1_c), 2, "player-set way stays in the record");

    // 3. Pre-STORED_JOINS_LEVEL path: node `ja` has no end ids/conns yet; load pair repair uses the load-only
    // `old_side_joins` lock to pair `d1` onto its saved Right side (slot 1) as `Auto`, then clears `old_side_joins`.
    a.w.net.edge_recs[d1 as usize].set_way(0);
    a.w.net.edge_recs[d1 as usize].recs_mut()[0].end[0] = 0;
    for (dbl_e, dbl_w) in across_2plus(&a, ja, d1, 0) {
        for r in a.w.net.edge_recs[dbl_e as usize].recs_mut() {
            r.end[dbl_w] = 0;
        }
    }
    a.w.net.set_conns(ja, vec![]);
    let old_base = a.save();
    let idx_old = patch_byte(&mut a, &old_base, d1, 0, 3);
    let mut old_legacy = old_base.clone();
    old_legacy[idx_old] |= 2;
    let mut d = api_rich_side(true);
    d.set_load_level(crate::track::save::STORED_JOINS_LEVEL - 1);
    assert!(d.load(&old_legacy), "pre-level-94 side-join save loads cleanly");
    assert!(d.w.net.old_side_joins.is_empty(), "old_side_joins cleared after load repair");
    let d1_d = piece(&d, node_near(&d, 1000.0, 0.0), node_near(&d, 2000.0, -400.0));
    assert_eq!(d.w.net.end_join(d1_d << 1), Join::Auto);
    let d1_d_links: Vec<_> = d.w.net.linked_ends(d1_d << 1, 0).into_iter().filter(|&(o, _)| d.w.net.edge_tracks[(o >> 1) as usize] >= 2).collect();
    assert_eq!(d1_d_links.len(), 1, "load pair repair locked branch to saved Right side");
    assert_eq!(d1_d_links[0].1, 1, "paired to eastbound slot 1");
    assert!(!d.line_broken(0), "line keeps running on pre-level-94 load");
}

/// T-7286: drawing a single one-way onto a double's end (`finish_single_way`) links it to the carrying track with
/// the matching side code, and reversing it with One way keeps its link as laid (R12 / T-6487).
#[test]
fn t7286_laying_oneway_single_links_to_carrying_track() {
    use crate::track::tracks::Join;
    let mut a = api_rich_side(true);
    // Double 0..1000 meeting a single at j so j has port_count == 2 (not widened by R105 and not beside_through),
    // then a second single drawn one-way forward (1) from j through `finish_single_way`.
    assert_eq!(a.add_route(&ends(free(1000.0, 0.0), free(1800.0, 300.0)), &[], 1, false), 0, "{}", a.issues());
    let j = node_near(&a, 1000.0, 0.0);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), at_node(&a, j)), &[], 2, false), 0, "{}", a.issues());
    let dbl = piece(&a, node_near(&a, 0.0, 0.0), j);
    a.set_route_ways(&[1]);
    assert_eq!(a.add_route(&ends(at_node(&a, j), free(2000.0, -300.0)), &[], 1, false), 0, "{}", a.issues());
    a.set_route_ways(&[]);
    let sgl = piece(&a, j, node_near(&a, 2000.0, -300.0));

    assert_eq!(a.w.net.edge_tracks[sgl as usize], 1, "drawn route is single track");
    assert_eq!(a.w.net.end_join(sgl << 1), Join::Link, "laid one-way single is Link at double end");
    let links = a.w.net.linked_ends(sgl << 1, 0);
    assert_eq!(links, vec![(dbl << 1 | 1, 1)], "paired only to eastbound slot 1");
    let code_of = |api: &TrackApi, e: u32| api.join_edges().chunks_exact(2).find(|c| c[0] == e).map_or(0, |c| c[1]);
    assert_eq!(code_of(&a, sgl), 2, "right-hand eastbound slot 1 reports right (2)");

    // Add a station on the double and a station on the single: one-way line W -> E runs.
    assert_eq!(a.add_station_as(2, dbl, 400.0, 0.0, 120, "W".into(), 0, 2, 400.0, 0.0), 0, "{}", a.issues());
    assert_eq!(a.add_station_as(1, sgl, 1600.0, -180.0, 120, "E".into(), 2, 1, 1600.0, -180.0), 0, "{}", a.issues());
    let sw = node_near(&a, 400.0, 0.0);
    let se = (0..a.w.net.node_count() as u32).find(|&n| n != sw && a.w.net.station_data(n).is_some()).expect("station on single");
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[sw, se], 4, 2, 0, 0, 0, "L".into()), 0, "{}", a.issues());
    assert_eq!(a.set_line_one_way(l, true), 0, "{}", a.issues());
    assert!(!a.line_broken(l), "one-way line W -> E runs");

    // Reversing the single with One way (2) keeps its link on slot 1 as laid (R12 / T-6487).
    let before_rev = a.w.net.linked_ends(sgl << 1, 0);
    assert_eq!(before_rev.len(), 1);
    assert_eq!(before_rev[0].1, 1);
    assert_eq!(a.set_edges_oneway(&[sgl], &[2]), 0, "{}", a.issues());
    assert_eq!(a.w.net.end_join(sgl << 1), Join::Link);
    assert_eq!(a.w.net.linked_ends(sgl << 1, 0), before_rev, "R12: One way keeps link on slot 1");
    assert_eq!(code_of(&a, sgl), 2, "side code stays right (2)");
}

/// The double that ends at node `n` and which end of it.
fn dbl_at(api: &TrackApi, n: u32) -> (u32, usize) {
    let p = api.w.net.ports_at(n);
    (0..p.n as usize)
        .find_map(|k| {
            let c = p.end[k];
            let e = c >> 1;
            (api.w.net.edge_tracks[e as usize] == 2).then_some((e, (c & 1) as usize))
        })
        .unwrap_or_else(|| panic!("no double at node {n}"))
}

/// `a` saved as 0.4 (level 41) wrote a double split into two side-joined singles at `joints`: no end ids or pairs
/// there, and no direction on the singles unless `keep_ways`.
fn save_split_as_04(a: &mut TrackApi, joints: [u32; 2], south_leg: u32, north_leg: u32, keep_ways: bool) -> Vec<u8> {
    use crate::track::tracks::Join;
    // Strip ONLY at j0 and j1, leaving turnbacks and every other piece/node intact.
    for &n in &joints {
        let (de, dw) = dbl_at(a, n);
        a.w.net.edge_recs[de as usize].set_eases(vec![]);
        for r in a.w.net.edge_recs[de as usize].recs_mut() {
            r.end[dw] = 0;
            r.join[dw] = Join::Auto;
        }
        a.w.net.set_conns(n, vec![]);
    }
    for &leg in &[south_leg, north_leg] {
        a.w.net.edge_recs[leg as usize].set_eases(vec![]);
        for r in a.w.net.edge_recs[leg as usize].recs_mut() {
            r.end = [0, 0];
            r.join = [Join::Loose, Join::Loose];
            if !keep_ways {
                r.way = 0;
            }
        }
    }
    let base = a.save();
    let mut bytes = base.clone();
    // South leg: end a (j0) Right=2, end b (j1) Left=1 -> 2 | (1 << 2) = 6.
    // North leg: end a (j0) Left=1, end b (j1) Right=2 -> 1 | (2 << 2) = 9.
    for &(leg, code4) in &[(south_leg, 6u8), (north_leg, 9u8)] {
        a.w.net.edge_recs[leg as usize].set_join(0, Join::Auto);
        let toggled = a.save();
        a.w.net.edge_recs[leg as usize].set_join(0, Join::Loose);
        assert_eq!(base.len(), toggled.len(), "joins byte stays present for leg e{leg}");
        let diffs: Vec<usize> = (0..base.len()).filter(|&i| base[i] != toggled[i]).collect();
        assert_eq!(diffs.len(), 1, "single joins byte differs for leg e{leg}");
        bytes[diffs[0]] = (bytes[diffs[0]] & !0x0f) | code4;
    }
    bytes
}

/// T-7526: 0.4 served a stop on one-way track once a round trip and stored no mark for it, so its save loads such a stop
/// one way, on the run along its track, though a linked station serves the other way.
#[test]
fn t7526_a_04_stop_on_one_way_track_stays_one_way() {
    use crate::track::net::path_edge;
    // (the south leg carries the way out)
    for own in [0, 1] {
        let mut a = api_rich_side(true);
        for x in [0.0, 4000.0] {
            assert_eq!(a.add_route(&ends(free(x, 0.0), free(x + 2000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        }
        let joints = [2000.0, 4000.0].map(|x| node_near(&a, x, 0.0));
        super::test_util::scenes::legs(&mut a, joints[0], joints[1], 3000.0, 100.0, [2, 1]);
        let leg_of = |a: &TrackApi, south: bool| {
            let net = &a.w.net;
            (0..net.edge_count() as u32)
                .find(|&e| net.edge_ok(e) && net.edge_tracks[e as usize] == 1 && (super::test_util::mid_of(a, e).1 < 0.0) == south)
                .expect("leg")
        };
        let legs = [leg_of(&a, true), leg_of(&a, false)];
        let [bot, top] = legs.map(|e| super::test_util::mid_of(&a, e));
        let doubles = joints.map(|n| dbl_at(&a, n).0);
        let [w, e, bot, top] = [(doubles[0], (1200.0, 0.0), "W"), (doubles[1], (4800.0, 0.0), "E"), (legs[0], bot, "Bot"), (legs[1], top, "Top")].map(|(edge, (x, y), name)| {
            assert_eq!(a.add_station(2, edge, x, y, 120, name.into()), 0, "{}", a.issues());
            a.last_stations()[0]
        });
        assert_eq!(a.link_stations(bot, top), 0, "{}", a.issues());
        let st = [bot, top][own];
        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, &[w, st, e], 4, 2, 0, 0, 0, "L".into()), 0, "{}", a.issues());
        assert!(!a.line_broken(l), "{}", a.line_issue(l));

        // 0.4 stored the way out only.
        a.allow_invariant_breaks();
        a.w.net.set_line_runs(l, Default::default());
        a.w.net.line_back[l as usize] = None;
        let bytes = save_split_as_04(&mut a, joints, legs[0], legs[1], false);
        let mut b = api_rich_side(true);
        b.set_load_level(crate::track::save::LEGACY_04_LEVEL);
        assert!(b.load(&bytes));
        assert!(!b.line_broken(l), "{}", b.line_issue(l));
        let middle = |b: &TrackApi| {
            let runs = b.w.net.line_runs(l);
            [0, 1].map(|r| runs[r][1..runs[r].len() - 1].iter().map(|s| (s.node, s.serves, s.one)).collect::<Vec<_>>())
        };
        let mut want = [vec![], vec![]];
        want[own] = vec![(st, st, true)];
        assert_eq!(middle(&b), want, "station on leg {own}");
        let back = b.w.net.line_back[l as usize].as_ref().expect("a return").path.clone();
        for (path, uses) in [(b.w.net.line_path(l).to_vec(), [true, false]), (back, [false, true])] {
            let nodes: Vec<u32> = path.iter().map(|&p| b.w.net.path_nodes(p).1).collect();
            let distinct: std::collections::BTreeSet<u32> = nodes.iter().copied().collect();
            assert_eq!(distinct.len(), nodes.len(), "no node twice, so no reversal partway: {nodes:?}");
            assert_eq!(legs.map(|e| path.iter().any(|&p| path_edge(p) == e)), uses, "each way on its own leg");
        }

        let mut again = api_rich_side(true);
        assert!(again.load(&b.save()));
        assert_eq!(middle(&again), want, "kept by the next save");
        // R44: the station's only platform is on a one-way leg, so a shift-click can't have it served both ways.
        let line = |b: &TrackApi| {
            let net = &b.w.net;
            (net.line_stops(l).to_vec(), net.line_runs(l).clone(), net.line_path(l).to_vec(), net.line_back[l as usize].as_ref().map(|x| x.path.clone()))
        };
        let before = line(&b);
        assert_ne!(b.one_way_stop(l, st), 0);
        assert!(b.issue_kinds().starts_with("OneTrackStop"), "{}", b.issue_kinds());
        assert_eq!(line(&b), before, "a refused shift-click changes nothing");
    }
}

/// T-7360: a 0.4 save (level 41) where a double splits into two side-joined singles with no direction set stores
/// each single's 0.4 one-way direction, keeps lines with stops on both singles running, and keeps the double 4 m wide
/// at the split with each single meeting its own track. With directions already set, only the split drawing changes.
#[test]
fn t7360_04_split_singles_keep_direction_and_spacing() {
    use crate::track::tracks::Join;

    let st_by_name = |api: &TrackApi, name: &str| -> u32 {
        (0..api.w.net.node_count() as u32)
            .find(|&n| api.w.net.station_data(n).is_some_and(|s| s.name == name))
            .unwrap_or_else(|| panic!("station {name:?} missing"))
    };
    let dbl_end_offs = |api: &TrackApi, edge: u32, end: usize| -> Vec<f32> {
        let rows = api.track_rows();
        let n_tracks = rows[0] as usize;
        (0..n_tracks)
            .filter_map(|i| {
                let k = 1 + i * 7;
                (rows[k + 1] as u32 == edge).then_some(rows[k + 5 + end])
            })
            .collect()
    };

    let build_and_save = |keep_ways: bool| -> (Vec<u8>, u8, u8) {
        let mut a = api_rich_side(true);
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        assert_eq!(a.add_route(&ends(free(4000.0, 0.0), free(6000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let j0 = node_near(&a, 2000.0, 0.0);
        let j1 = node_near(&a, 4000.0, 0.0);
        super::test_util::scenes::legs(&mut a, j0, j1, 3000.0, 200.0, [2, 1]);

        let (dbl_w, _) = dbl_at(&a, j0);
        let (dbl_e, _) = dbl_at(&a, j1);
        let singles: Vec<u32> = (0..a.w.net.edge_count() as u32)
            .filter(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 1)
            .collect();
        assert_eq!(singles.len(), 2, "two split legs");
        let south_leg = singles.iter().copied().find(|&e| super::test_util::mid_of(&a, e).1 < 0.0).expect("south leg");
        let north_leg = singles.iter().copied().find(|&e| e != south_leg).expect("north leg");

        let (bx, by) = super::test_util::mid_of(&a, south_leg);
        let (tx, ty) = super::test_util::mid_of(&a, north_leg);
        assert_eq!(a.add_station(2, dbl_w, 1200.0, 0.0, 120, "W".into()), 0, "{}", a.issues());
        assert_eq!(a.add_station(2, dbl_e, 4800.0, 0.0, 120, "E".into()), 0, "{}", a.issues());
        assert_eq!(a.add_station(2, south_leg, bx, by, 120, "Bot".into()), 0, "{}", a.issues());
        assert_eq!(a.add_station(2, north_leg, tx, ty, 120, "Top".into()), 0, "{}", a.issues());

        let sw = st_by_name(&a, "W");
        let se = st_by_name(&a, "E");
        let st_bot = st_by_name(&a, "Bot");
        let st_top = st_by_name(&a, "Top");
        assert_eq!(a.w.net.anchor_of(st_bot).map(|x| x.0), Some(south_leg), "Bot anchored on south_leg");
        assert_eq!(a.w.net.anchor_of(st_top).map(|x| x.0), Some(north_leg), "Top anchored on north_leg");

        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, &[sw, st_bot, se], 4, 2, 0, 0, 0, "L".into()), 0, "{}", a.issues());
        assert!(!a.line_broken(l), "W-Bot-E line runs: {}", a.line_issue(l));
        assert_eq!(a.add_stop(l, st_top), 0, "{}", a.issues());
        assert!(!a.line_broken(l), "W-Bot-Top-E line runs: {}", a.line_issue(l));

        let saved_south_ow = a.w.net.oneway_of(south_leg);
        let saved_north_ow = a.w.net.oneway_of(north_leg);
        if keep_ways {
            assert!(matches!(saved_south_ow, 1 | 2) && matches!(saved_north_ow, 1 | 2), "keep_ways starts with set directions");
        }

        let bytes = save_split_as_04(&mut a, [j0, j1], south_leg, north_leg, keep_ways);
        (bytes, saved_south_ow, saved_north_ow)
    };

    // Case 1: unset directions on level-41 load -> stored one-way & opposite, line runs, 4 m spacing at both splits.
    let (bytes, _, _) = build_and_save(false);
    let mut b = api_rich_side(true);
    b.set_load_level(crate::track::save::LEGACY_04_LEVEL);
    assert!(b.load(&bytes), "level-41 split save loads");
    let j0_b = node_near(&b, 2000.0, 0.0);
    let j1_b = node_near(&b, 4000.0, 0.0);
    let st_bot_b = st_by_name(&b, "Bot");
    let st_top_b = st_by_name(&b, "Top");
    let s_bot_b = b.w.net.anchor_of(st_bot_b).expect("Bot anchor").0;
    let s_top_b = b.w.net.anchor_of(st_top_b).expect("Top anchor").0;
    assert!(matches!(b.w.net.oneway_of(s_bot_b), 1 | 2), "south leg stored one-way");
    assert!(matches!(b.w.net.oneway_of(s_top_b), 1 | 2), "north leg stored one-way");
    let bot_leaves_j0 = (b.w.net.edge_way(s_bot_b) == 1) == (b.w.net.edge_a[s_bot_b as usize] == j0_b);
    let top_leaves_j0 = (b.w.net.edge_way(s_top_b) == 1) == (b.w.net.edge_a[s_top_b as usize] == j0_b);
    assert!(bot_leaves_j0 && !top_leaves_j0, "legs run opposite ways at j0");
    assert!(!b.line_broken(0), "line runs after level-41 load: {}", b.line_issue(0));
    let runs = b.w.net.line_runs(0);
    let serves = |st: u32| runs[0].iter().filter(|s| s.serves == st).count() + runs[1].iter().filter(|s| s.serves == st).count();
    assert_eq!(serves(st_bot_b), 1, "south station served once per round trip");
    assert_eq!(serves(st_top_b), 1, "north station served once per round trip");
    for &(jn, label) in &[(j0_b, "west"), (j1_b, "east")] {
        let (de, dw) = dbl_at(&b, jn);
        let offs = dbl_end_offs(&b, de, dw);
        assert_eq!(offs.len(), 2);
        assert!((offs[0] - offs[1]).abs() >= 3.5, "double keeps 4 m spacing at {label} split: {offs:?}");
    }

    // Beta level (42, above LEGACY_04_LEVEL): same !keep_ways bytes store the same directions as level 41 (T-7381).
    let mut ctrl = api_rich_side(true);
    ctrl.set_load_level(crate::track::save::LEGACY_04_LEVEL + 1);
    assert!(ctrl.load(&bytes), "level-42 beta save loads");
    let ctrl_j0 = node_near(&ctrl, 2000.0, 0.0);
    let ctrl_bot = ctrl.w.net.anchor_of(st_by_name(&ctrl, "Bot")).expect("ctrl Bot").0;
    let ctrl_top = ctrl.w.net.anchor_of(st_by_name(&ctrl, "Top")).expect("ctrl Top").0;
    assert!(matches!(ctrl.w.net.oneway_of(ctrl_bot), 1 | 2), "level-42 south leg stored one-way");
    assert!(matches!(ctrl.w.net.oneway_of(ctrl_top), 1 | 2), "level-42 north leg stored one-way");
    let ctrl_bot_leaves = (ctrl.w.net.edge_way(ctrl_bot) == 1) == (ctrl.w.net.edge_a[ctrl_bot as usize] == ctrl_j0);
    let ctrl_top_leaves = (ctrl.w.net.edge_way(ctrl_top) == 1) == (ctrl.w.net.edge_a[ctrl_top as usize] == ctrl_j0);
    assert!(ctrl_bot_leaves && !ctrl_top_leaves, "level-42 legs run opposite ways at j0");

    // Case 2: directions already set before load -> directions untouched, double still 4 m wide at both splits.
    let (bytes_set, saved_south_ow, saved_north_ow) = build_and_save(true);
    let mut c = api_rich_side(true);
    c.set_load_level(crate::track::save::LEGACY_04_LEVEL);
    assert!(c.load(&bytes_set), "level-41 split save with set ways loads");
    let j0_c = node_near(&c, 2000.0, 0.0);
    let j1_c = node_near(&c, 4000.0, 0.0);
    let s_bot_c = c.w.net.anchor_of(st_by_name(&c, "Bot")).expect("Bot anchor c").0;
    let s_top_c = c.w.net.anchor_of(st_by_name(&c, "Top")).expect("Top anchor c").0;
    assert_eq!(c.w.net.oneway_of(s_bot_c), saved_south_ow, "south leg set direction untouched");
    assert_eq!(c.w.net.oneway_of(s_top_c), saved_north_ow, "north leg set direction untouched");
    for &(jn, label) in &[(j0_c, "west"), (j1_c, "east")] {
        let (de, dw) = dbl_at(&c, jn);
        let offs = dbl_end_offs(&c, de, dw);
        assert_eq!(offs.len(), 2);
        assert!((offs[0] - offs[1]).abs() >= 3.5, "double keeps 4 m spacing with set ways at {label} split: {offs:?}");
    }
    assert!(!c.line_broken(0), "line runs with set ways: {}", c.line_issue(0));

    // Case 3: a lone side-joined single meeting a double at level 41 is never locked to one track; both moves are
    // kept and a two-way line runs both ways.
    let mut d = api_rich_side(true);
    assert_eq!(d.add_route(&ends(free(2000.0, 0.0), free(3200.0, 0.0)), &[], 1, false), 0, "{}", d.issues());
    let ja = node_near(&d, 2000.0, 0.0);
    let ne = node_near(&d, 3200.0, 0.0);
    assert_eq!(d.add_route(&ends(free(0.0, 0.0), at_node(&d, ja)), &[], 2, false), 0, "{}", d.issues());
    let nw = node_near(&d, 0.0, 0.0);
    let dbl = piece(&d, nw, ja);
    let sgl = piece(&d, ja, ne);
    assert_eq!(d.add_station(2, dbl, 1200.0, 0.0, 120, "W".into()), 0, "{}", d.issues());
    assert_eq!(d.add_station(2, sgl, 2800.0, 0.0, 120, "E".into()), 0, "{}", d.issues());
    let sw = st_by_name(&d, "W");
    let se = st_by_name(&d, "E");
    let l = d.new_line_id();
    assert_eq!(d.set_line_with_trains(l, &[sw, se], 4, 2, 0, 0, 0, "L".into()), 0, "{}", d.issues());
    assert!(!d.line_broken(l), "initial two-way line runs: {}", d.line_issue(l));

    // Strip only at ja.
    let (de, dw) = dbl_at(&d, ja);
    d.w.net.edge_recs[de as usize].set_eases(vec![]);
    for r in d.w.net.edge_recs[de as usize].recs_mut() {
        r.end[dw] = 0;
        r.join[dw] = Join::Auto;
    }
    d.w.net.set_conns(ja, vec![]);
    let sgl_at_ja = usize::from(d.w.net.edge_b[sgl as usize] == ja);
    d.w.net.edge_recs[sgl as usize].set_eases(vec![]);
    d.w.net.edge_recs[sgl as usize].recs_mut()[0].end[sgl_at_ja] = 0;
    d.w.net.edge_recs[sgl as usize].set_join(sgl_at_ja, Join::Loose);
    let base = d.save();
    d.w.net.edge_recs[sgl as usize].set_join(1 - sgl_at_ja, Join::Loose);
    let both_loose = d.save();
    assert_eq!(base.len(), both_loose.len(), "joins byte stays present");
    let diffs: Vec<usize> = (0..base.len()).filter(|&i| base[i] != both_loose[i]).collect();
    assert_eq!(diffs.len(), 1);
    let mut legacy = base;
    legacy[diffs[0]] = (legacy[diffs[0]] & !(3 << (sgl_at_ja * 2))) | (2 << (sgl_at_ja * 2));

    let mut e_api = api_rich_side(true);
    e_api.set_load_level(crate::track::save::LEGACY_04_LEVEL);
    assert!(e_api.load(&legacy), "level-41 lone-single save loads");
    let ja_e = node_near(&e_api, 2000.0, 0.0);
    let p_ja = e_api.w.net.ports_at(ja_e);
    let (sgl_e, sgl_end_e) = (0..p_ja.n as usize)
        .find_map(|k| {
            let c = p_ja.end[k];
            let e = c >> 1;
            (e_api.w.net.edge_tracks[e as usize] == 1).then_some((e, (c & 1) as usize))
        })
        .expect("lone single at ja_e");
    assert_eq!(e_api.w.net.oneway_of(sgl_e), 0, "lone single stays automatic two-way");
    assert_eq!(e_api.w.net.edge_way(sgl_e), 0, "lone single runs both ways");
    let links = e_api.w.net.linked_ends(sgl_e << 1 | sgl_end_e as u32, 0);
    assert_eq!(links.len(), 2, "lone single keeps moves onto both tracks of the double: {links:?}");
    assert!(!e_api.line_broken(0), "two-way line keeps running: {}", e_api.line_issue(0));
}

/// T-7530: a line that ends at a stop on a split leg turns there and runs back against the leg's way to a crossover on
/// the double. It runs so after a 0.4 save with that split loads.
#[test]
fn t7530_a_line_turning_on_a_split_leg_runs_after_loading() {
    let mut a = api_rich_side(true);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    assert_eq!(a.add_route(&ends(free(4000.0, 0.0), free(6000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let joints = [2000.0, 4000.0].map(|x| node_near(&a, x, 0.0));
    super::test_util::scenes::legs(&mut a, joints[0], joints[1], 3000.0, 200.0, [2, 1]);
    let legs: Vec<u32> = (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 1).collect();
    let south = legs.iter().copied().find(|&e| super::test_util::mid_of(&a, e).1 < 0.0).expect("south leg");
    let north = legs.iter().copied().find(|&e| e != south).expect("north leg");
    let at = if a.w.net.end_node(south, 0) == joints[0] { 250.0 } else { a.w.net.edge_len[south as usize] - 250.0 };
    let (x, y, _) = crate::track::geom::pos_at(a.w.net.edge_pieces(south), at);
    let west = piece(&a, node_near(&a, 0.0, 0.0), joints[0]);
    assert_eq!(a.add_station(2, west, 1000.0, 0.0, 120, "W".into()), 0, "{}", a.issues());
    let w = a.last_stations()[0];
    assert_eq!(a.add_station(2, south, x, y, 120, "Leg".into()), 0, "{}", a.issues());
    let stops = [w, a.last_stations()[0]];
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &stops, 4, 2, 0, 0, 0, "L".into()), 0, "{}", a.issues());
    let against = |a: &TrackApi| a.w.net.stored_paths(l).into_iter().flatten().any(|&p| a.w.net.track_of(p).is_none());
    assert!(!a.line_broken(l) && against(&a), "it runs back against the leg's way: {}", a.line_issue(l));

    let bytes = save_split_as_04(&mut a, joints, south, north, false);
    let mut b = api_rich_side(true);
    b.set_load_level(crate::track::save::LEGACY_04_LEVEL);
    assert!(b.load(&bytes));
    let leg = b.w.net.anchor_of(stops[1]).expect("Leg anchor").0;
    assert!(matches!(b.w.net.oneway_of(leg), 1 | 2), "the leg is stored one-way");
    assert!(!b.line_broken(l) && against(&b), "it still does: {}", b.line_issue(l));
}

/// No pair of pieces is marked as lying one on the other.
#[track_caller]
fn assert_no_overlap(a: &TrackApi) {
    let on_top: Vec<_> = a.w.net.crossings.iter().filter(|c| matches!(c.kind, crate::track::net::CrossKind::Overlap))
        .map(|c| (c.e1, c.e2, [c.e1, c.e2].map(|p| a.w.net.edge_recs[p as usize].recs().iter().map(|r| r.join).collect::<Vec<_>>())))
        .collect();
    assert!(on_top.is_empty(), "pieces and their joins: {on_top:?}");
}

/// T-7360: a 0.4 split leg meeting a terminus spur or bare-end siding at an all-single junction stays automatic
/// two-way as in 0.4; a split leg with a bypass stores only the leg (leaving the bypass automatic) so changing
/// the running side after load flips both the whole leg and its bypass.
#[test]
fn t7360_04_split_with_spur_siding_and_bypass() {
    use crate::track::tracks::Join;

    let on_edge = |e: u32, x: f64, y: f64| -> [f64; 5] { [2.0, e as f64, x, y, 0.0] };
    let st_by_name = |api: &TrackApi, name: &str| -> u32 {
        (0..api.w.net.node_count() as u32)
            .find(|&n| api.w.net.station_data(n).is_some_and(|s| s.name == name))
            .unwrap_or_else(|| panic!("station {name:?} missing"))
    };
    // Strip j0/j1 doubles & all single pieces to 0.4 format and inject old side-join codes on ends touching j0/j1.
    let strip_and_encode_04 = |a: &mut TrackApi, j0: u32, j1: u32, single_codes: &[(u32, Option<u8>, Option<u8>)]| -> Vec<u8> {
        for &n in &[j0, j1] {
            let (de, dw) = dbl_at(a, n);
            a.w.net.edge_recs[de as usize].set_eases(vec![]);
            for r in a.w.net.edge_recs[de as usize].recs_mut() {
                r.end[dw] = 0;
                r.join[dw] = Join::Auto;
            }
            a.w.net.set_conns(n, vec![]);
        }
        for e in 0..a.w.net.edge_count() as u32 {
            // (the line's own crossovers keep their joins: 0.4 laid none, and this is about the legs)
            if !a.w.net.edge_ok(e) || a.w.net.edge_tracks[e as usize] != 1 || a.w.net.is_crossover_single(e) {
                continue;
            }
            a.w.net.edge_recs[e as usize].set_eases(vec![]);
            for r in a.w.net.edge_recs[e as usize].recs_mut() {
                r.end = [0, 0];
                r.join = [Join::Auto, Join::Auto];
                r.way = 0;
            }
        }
        // Prepare Loose on coded ends so every coded piece emits a joins byte in `base`.
        for &(e, c0, c1) in single_codes {
            if c0.is_some() {
                a.w.net.edge_recs[e as usize].set_join(0, Join::Loose);
            }
            if c1.is_some() {
                a.w.net.edge_recs[e as usize].set_join(1, Join::Loose);
            }
        }
        let base = a.save();
        let mut bytes = base.clone();
        for &(e, c0, c1) in single_codes {
            let toggle_end = if c0.is_some() && c1.is_some() {
                0
            } else if c0.is_some() {
                1
            } else {
                0
            };
            let was = a.w.net.edge_recs[e as usize].single_join(toggle_end);
            let alt = if was == Join::Loose { Join::Auto } else { Join::Loose };
            a.w.net.edge_recs[e as usize].set_join(toggle_end, alt);
            let toggled = a.save();
            a.w.net.edge_recs[e as usize].set_join(toggle_end, was);
            assert_eq!(base.len(), toggled.len(), "joins byte stays present for e{e}");
            let diffs: Vec<usize> = (0..base.len()).filter(|&i| base[i] != toggled[i]).collect();
            assert_eq!(diffs.len(), 1, "single joins byte differs for e{e}");
            let code4 = c0.unwrap_or(0) | (c1.unwrap_or(0) << 2);
            bytes[diffs[0]] = (bytes[diffs[0]] & !0x0f) | code4;
        }
        bytes
    };

    // Case 1 (terminus spur with station) & Case 2 (bare-end siding, no station):
    for with_station in [true, false] {
        let mut a = api_rich_side(true);
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        assert_eq!(a.add_route(&ends(free(4000.0, 0.0), free(6000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let j0 = node_near(&a, 2000.0, 0.0);
        let j1 = node_near(&a, 4000.0, 0.0);
        super::test_util::scenes::legs(&mut a, j0, j1, 3000.0, 200.0, [2, 1]);
        let singles: Vec<u32> = (0..a.w.net.edge_count() as u32)
            .filter(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 1)
            .collect();
        let south_leg = singles.iter().copied().find(|&e| super::test_util::mid_of(&a, e).1 < 0.0).expect("south leg");
        let north_leg = singles.iter().copied().find(|&e| e != south_leg).expect("north leg");
        let (mx, my) = super::test_util::mid_of(&a, south_leg);
        assert_eq!(a.add_route(&ends(on_edge(south_leg, mx, my), free(mx + 600.0, my - 300.0)), &[], 1, false), 0, "{}", a.issues());
        let bare_n = node_near(&a, mx + 600.0, my - 300.0);
        let spur = (0..a.w.net.edge_count() as u32)
            .find(|&e| a.w.net.edge_ok(e) && (a.w.net.edge_a[e as usize] == bare_n || a.w.net.edge_b[e as usize] == bare_n))
            .expect("spur edge");
        let branch_n = if a.w.net.edge_a[spur as usize] == bare_n { a.w.net.edge_b[spur as usize] } else { a.w.net.edge_a[spur as usize] };
        let s_west = piece(&a, j0, branch_n);
        let s_east = piece(&a, branch_n, j1);
        if with_station {
            let (sx, sy) = super::test_util::mid_of(&a, spur);
            assert_eq!(a.add_station(2, spur, sx, sy, 120, "Spur".into()), 0, "{}", a.issues());
        }
        let code_at = |api: &TrackApi, e: u32, n: u32, code: u8| -> (Option<u8>, Option<u8>) {
            if api.w.net.edge_a[e as usize] == n { (Some(code), None) } else { (None, Some(code)) }
        };
        let (sw0, sw1) = code_at(&a, s_west, j0, 2);
        let (se0, se1) = code_at(&a, s_east, j1, 1);
        let (nl0, nl1) = if a.w.net.edge_a[north_leg as usize] == j0 { (Some(1), Some(2)) } else { (Some(2), Some(1)) };
        let bytes = strip_and_encode_04(&mut a, j0, j1, &[(s_west, sw0, sw1), (s_east, se0, se1), (north_leg, nl0, nl1)]);

        let mut b = api_rich_side(true);
        b.set_load_level(crate::track::save::LEGACY_04_LEVEL);
        assert!(b.load(&bytes), "level-41 spur/siding save loads");
        assert_no_overlap(&b);
        let j0_b = node_near(&b, 2000.0, 0.0);
        let j1_b = node_near(&b, 4000.0, 0.0);
        let bare_b = node_near(&b, mx + 600.0, my - 300.0);
        let spur_b = (0..b.w.net.edge_count() as u32)
            .find(|&e| b.w.net.edge_ok(e) && (b.w.net.edge_a[e as usize] == bare_b || b.w.net.edge_b[e as usize] == bare_b))
            .expect("spur after load");
        let branch_b = if b.w.net.edge_a[spur_b as usize] == bare_b { b.w.net.edge_b[spur_b as usize] } else { b.w.net.edge_a[spur_b as usize] };
        let sw_b = piece(&b, j0_b, branch_b);
        let se_b = piece(&b, branch_b, j1_b);
        let nl_b = piece(&b, j0_b, j1_b);
        assert_eq!(b.w.net.oneway_of(sw_b), 0, "with_station={with_station}: south west leg stays automatic");
        assert_eq!(b.w.net.oneway_of(se_b), 0, "with_station={with_station}: south east leg stays automatic");
        assert_eq!(b.w.net.edge_way(sw_b), 0, "with_station={with_station}: south west leg runs two-way");
        assert_eq!(b.w.net.edge_way(se_b), 0, "with_station={with_station}: south east leg runs two-way");
        assert_eq!(b.w.net.oneway_of(spur_b), 0, "with_station={with_station}: spur/siding stays automatic");
        assert_eq!(b.w.net.edge_way(spur_b), 0, "with_station={with_station}: spur/siding runs two-way");
        assert!(matches!(b.w.net.oneway_of(nl_b), 1 | 2), "with_station={with_station}: plain north leg still stores one-way");
    }

    // Case 3: split leg with a bypass, then flip running side after load.
    let mut a = api_rich_side(true);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    assert_eq!(a.add_route(&ends(free(4000.0, 0.0), free(6000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let j0 = node_near(&a, 2000.0, 0.0);
    let j1 = node_near(&a, 4000.0, 0.0);
    super::test_util::scenes::legs(&mut a, j0, j1, 3000.0, 200.0, [2, 1]);
    let (dbl_w, _) = dbl_at(&a, j0);
    let (dbl_e, _) = dbl_at(&a, j1);
    let singles: Vec<u32> = (0..a.w.net.edge_count() as u32)
        .filter(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 1)
        .collect();
    let south_leg = singles.iter().copied().find(|&e| super::test_util::mid_of(&a, e).1 < 0.0).expect("south leg");
    let north_leg = singles.iter().copied().find(|&e| e != south_leg).expect("north leg");
    // Lay a bypass off south_leg from x=2600 to x=3400 curving south through (3000, -350).
    let slen = a.w.net.edge_len[south_leg as usize];
    let (p1x, p1y, _) = crate::track::geom::pos_at(a.w.net.edge_pieces(south_leg), slen * 0.3);
    let (p2x, p2y, _) = crate::track::geom::pos_at(a.w.net.edge_pieces(south_leg), slen * 0.7);
    assert_eq!(
        a.add_route(&ends(on_edge(south_leg, p1x, p1y), on_edge(south_leg, p2x, p2y)), &[3000.0, -350.0, 0.0, 0.0], 1, false),
        0,
        "{}",
        a.issues()
    );
    let m1 = node_near(&a, p1x, p1y);
    let m2 = node_near(&a, p2x, p2y);
    let s_west = piece(&a, j0, m1);
    let s_east = piece(&a, m2, j1);
    let between: Vec<u32> = (0..a.w.net.edge_count() as u32)
        .filter(|&e| {
            a.w.net.edge_ok(e)
                && ((a.w.net.edge_a[e as usize] == m1 && a.w.net.edge_b[e as usize] == m2)
                    || (a.w.net.edge_a[e as usize] == m2 && a.w.net.edge_b[e as usize] == m1))
        })
        .collect();
    assert_eq!(between.len(), 2, "mid leg and bypass between m1 and m2");
    let bypass = between
        .iter()
        .copied()
        .find(|&e| a.w.net.edge_recs[e as usize].is_branch_end(0) && a.w.net.edge_recs[e as usize].is_branch_end(1))
        .expect("bypass");
    let s_mid = between.iter().copied().find(|&e| e != bypass).expect("s_mid");

    let (bx, by) = super::test_util::mid_of(&a, s_mid);
    let (tx, ty) = super::test_util::mid_of(&a, north_leg);
    assert_eq!(a.add_station(2, dbl_w, 1200.0, 0.0, 120, "W".into()), 0, "{}", a.issues());
    assert_eq!(a.add_station(2, dbl_e, 4800.0, 0.0, 120, "E".into()), 0, "{}", a.issues());
    assert_eq!(a.add_station(2, s_mid, bx, by, 120, "Bot".into()), 0, "{}", a.issues());
    assert_eq!(a.add_station(2, north_leg, tx, ty, 120, "Top".into()), 0, "{}", a.issues());
    let l = a.new_line_id();
    assert_eq!(
        a.set_line_with_trains(l, &[st_by_name(&a, "W"), st_by_name(&a, "Bot"), st_by_name(&a, "E")], 4, 2, 0, 0, 0, "L".into()),
        0,
        "{}",
        a.issues()
    );
    assert_eq!(a.add_stop(l, st_by_name(&a, "Top")), 0, "{}", a.issues());
    assert!(!a.line_broken(l), "initial bypass line runs: {}", a.line_issue(l));

    let code_at = |api: &TrackApi, e: u32, n: u32, code: u8| -> (Option<u8>, Option<u8>) {
        if api.w.net.edge_a[e as usize] == n { (Some(code), None) } else { (None, Some(code)) }
    };
    let (sw0, sw1) = code_at(&a, s_west, j0, 2);
    let (se0, se1) = code_at(&a, s_east, j1, 1);
    let (nl0, nl1) = if a.w.net.edge_a[north_leg as usize] == j0 { (Some(1), Some(2)) } else { (Some(2), Some(1)) };
    let bytes = strip_and_encode_04(&mut a, j0, j1, &[(s_west, sw0, sw1), (s_east, se0, se1), (north_leg, nl0, nl1)]);

    let mut b = api_rich_side(true);
    b.set_load_level(crate::track::save::LEGACY_04_LEVEL);
    assert!(b.load(&bytes), "level-41 bypass save loads");
    assert_no_overlap(&b);
    let m1_b = node_near(&b, p1x, p1y);
    let m2_b = node_near(&b, p2x, p2y);
    let between_b: Vec<u32> = (0..b.w.net.edge_count() as u32)
        .filter(|&e| {
            b.w.net.edge_ok(e)
                && ((b.w.net.edge_a[e as usize] == m1_b && b.w.net.edge_b[e as usize] == m2_b)
                    || (b.w.net.edge_a[e as usize] == m2_b && b.w.net.edge_b[e as usize] == m1_b))
        })
        .collect();
    let bypass_b = between_b
        .iter()
        .copied()
        .find(|&e| b.w.net.edge_recs[e as usize].is_branch_end(0) && b.w.net.edge_recs[e as usize].is_branch_end(1))
        .expect("bypass after load");
    let s_mid_b = between_b.iter().copied().find(|&e| e != bypass_b).expect("s_mid after load");
    assert!(matches!(b.w.net.oneway_of(s_mid_b), 1 | 2), "main leg mid stored one-way");
    assert_eq!(b.w.net.oneway_of(bypass_b), 0, "bypass stays automatic");
    let was_mid = b.w.net.edge_way(s_mid_b);
    let was_byp = b.w.net.edge_way(bypass_b);
    assert!(matches!(was_mid, 1 | 2) && matches!(was_byp, 1 | 2), "both run one-way before flip");
    assert!(!b.line_broken(0), "line runs before flip: {}", b.line_issue(0));

    // Saving and loading the converted game again at today's level changes nothing.
    let saved_again = b.save();
    let mut r = api_rich_side(true);
    r.set_load_level(crate::track::save::LEVEL);
    assert!(r.load(&saved_again), "reloading converted save succeeds");
    assert_no_overlap(&r);
    let j0_b = node_near(&b, 2000.0, 0.0);
    let j1_b = node_near(&b, 4000.0, 0.0);
    let j0_r = node_near(&r, 2000.0, 0.0);
    let j1_r = node_near(&r, 4000.0, 0.0);
    let m1_r = node_near(&r, p1x, p1y);
    let m2_r = node_near(&r, p2x, p2y);
    let between_r: Vec<u32> = (0..r.w.net.edge_count() as u32)
        .filter(|&e| {
            r.w.net.edge_ok(e)
                && ((r.w.net.edge_a[e as usize] == m1_r && r.w.net.edge_b[e as usize] == m2_r)
                    || (r.w.net.edge_a[e as usize] == m2_r && r.w.net.edge_b[e as usize] == m1_r))
        })
        .collect();
    let bypass_r = between_r
        .iter()
        .copied()
        .find(|&e| r.w.net.edge_recs[e as usize].is_branch_end(0) && r.w.net.edge_recs[e as usize].is_branch_end(1))
        .expect("bypass after reload");
    let s_mid_r = between_r.iter().copied().find(|&e| e != bypass_r).expect("s_mid after reload");
    assert_eq!(r.w.net.oneway_of(s_mid_r), b.w.net.oneway_of(s_mid_b), "reload keeps main leg oneway");
    assert_eq!(r.w.net.edge_way(s_mid_r), was_mid, "reload keeps main leg way");
    assert_eq!(r.w.net.oneway_of(bypass_r), 0, "reload keeps bypass automatic");
    assert_eq!(r.w.net.edge_way(bypass_r), was_byp, "reload keeps bypass way");
    assert_eq!(r.w.net.conns_at(j0_r).len(), b.w.net.conns_at(j0_b).len(), "reload keeps j0 split pairs");
    assert_eq!(r.w.net.conns_at(j1_r).len(), b.w.net.conns_at(j1_b).len(), "reload keeps j1 split pairs");
    assert!(!r.line_broken(0), "line runs after reload: {}", r.line_issue(0));

    // Flip running side after loading: the whole leg and its automatic bypass turn round together.
    b.w.flip_right_hand();
    assert_eq!(b.w.net.edge_way(s_mid_b), 3 - was_mid, "main leg mid flips with running side");
    assert_eq!(b.w.net.oneway_of(bypass_b), 0, "bypass stays automatic after flip");
    assert_eq!(b.w.net.edge_way(bypass_b), 3 - was_byp, "bypass flips with its leg");
    assert!(!b.line_broken(0), "line still runs after flip: {}", b.line_issue(0));

    // Case 4: a side-joined connection from another double ending on a split leg that has a terminus spur.
    {
        let mut a = api_rich_side(true);
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        assert_eq!(a.add_route(&ends(free(4000.0, 0.0), free(6000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let j0 = node_near(&a, 2000.0, 0.0);
        let j1 = node_near(&a, 4000.0, 0.0);
        super::test_util::scenes::legs(&mut a, j0, j1, 3000.0, 200.0, [2, 1]);
        let singles: Vec<u32> = (0..a.w.net.edge_count() as u32)
            .filter(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 1)
            .collect();
        let south_leg = singles.iter().copied().find(|&e| super::test_util::mid_of(&a, e).1 < 0.0).expect("south leg");
        let north_leg = singles.iter().copied().find(|&e| e != south_leg).expect("north leg");
        let (mx, my) = super::test_util::mid_of(&a, south_leg);
        assert_eq!(a.add_route(&ends(on_edge(south_leg, mx, my), free(mx + 600.0, my - 300.0)), &[], 1, false), 0, "{}", a.issues());
        let bare_n = node_near(&a, mx + 600.0, my - 300.0);
        let spur = (0..a.w.net.edge_count() as u32)
            .find(|&e| a.w.net.edge_ok(e) && (a.w.net.edge_a[e as usize] == bare_n || a.w.net.edge_b[e as usize] == bare_n))
            .expect("spur");
        let branch_n = if a.w.net.edge_a[spur as usize] == bare_n { a.w.net.edge_b[spur as usize] } else { a.w.net.edge_a[spur as usize] };
        let (sx, sy) = super::test_util::mid_of(&a, spur);
        assert_eq!(a.add_station(2, spur, sx, sy, 120, "Spur".into()), 0, "{}", a.issues());
        let s_west0 = piece(&a, j0, branch_n);
        let (cx, cy) = super::test_util::mid_of(&a, s_west0);
        // Lay the single connection first, then meet it with double S at js so R105 doesn't widen the connection.
        assert_eq!(a.add_route(&ends(free(1800.0, -700.0), on_edge(s_west0, cx, cy)), &[], 1, false), 0, "{}", a.issues());
        let js = node_near(&a, 1800.0, -700.0);
        assert_eq!(a.add_route(&ends(free(0.0, -700.0), at_node(&a, js)), &[], 2, false), 0, "{}", a.issues());
        let k_conn = node_near(&a, cx, cy);
        let conn = piece(&a, js, k_conn);
        assert_eq!(a.w.net.edge_tracks[conn as usize], 1, "connection is single track");
        let s_west = piece(&a, j0, k_conn);
        let s_east = piece(&a, branch_n, j1);
        // Also strip js double before saving.
        let (dse, dsw) = dbl_at(&a, js);
        a.w.net.edge_recs[dse as usize].set_eases(vec![]);
        for r in a.w.net.edge_recs[dse as usize].recs_mut() {
            r.end[dsw] = 0;
            r.join[dsw] = Join::Auto;
        }
        a.w.net.set_conns(js, vec![]);
        let (sw0, sw1) = code_at(&a, s_west, j0, 2);
        let (se0, se1) = code_at(&a, s_east, j1, 1);
        let (cn0, cn1) = code_at(&a, conn, js, 2);
        let (nl0, nl1) = if a.w.net.edge_a[north_leg as usize] == j0 { (Some(1), Some(2)) } else { (Some(2), Some(1)) };
        let bytes = strip_and_encode_04(&mut a, j0, j1, &[(s_west, sw0, sw1), (s_east, se0, se1), (conn, cn0, cn1), (north_leg, nl0, nl1)]);

        let mut b = api_rich_side(true);
        b.set_load_level(crate::track::save::LEGACY_04_LEVEL);
        assert!(b.load(&bytes), "level-41 connection-to-spur save loads");
        assert_no_overlap(&b);
        let js_b = node_near(&b, 1800.0, -700.0);
        let k_conn_b = node_near(&b, cx, cy);
        let conn_b = piece(&b, js_b, k_conn_b);
        let j0_b = node_near(&b, 2000.0, 0.0);
        let j1_b = node_near(&b, 4000.0, 0.0);
        let nl_b = piece(&b, j0_b, j1_b);
        assert_eq!(b.w.net.oneway_of(conn_b), 0, "connection onto spur leg stays automatic");
        assert_eq!(b.w.net.edge_way(conn_b), 0, "connection onto spur leg runs two-way");
        assert!(matches!(b.w.net.oneway_of(nl_b), 1 | 2), "plain north leg still stores one-way");
    }

    // Case 5: a bare siding off a bypass leaves the whole connected group (main leg + bypass + siding) automatic two-way.
    {
        let mut a = api_rich_side(true);
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        assert_eq!(a.add_route(&ends(free(4000.0, 0.0), free(6000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let j0 = node_near(&a, 2000.0, 0.0);
        let j1 = node_near(&a, 4000.0, 0.0);
        super::test_util::scenes::legs(&mut a, j0, j1, 3000.0, 200.0, [2, 1]);
        let singles: Vec<u32> = (0..a.w.net.edge_count() as u32)
            .filter(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 1)
            .collect();
        let south_leg = singles.iter().copied().find(|&e| super::test_util::mid_of(&a, e).1 < 0.0).expect("south leg");
        let north_leg = singles.iter().copied().find(|&e| e != south_leg).expect("north leg");
        let slen = a.w.net.edge_len[south_leg as usize];
        let (q1x, q1y, _) = crate::track::geom::pos_at(a.w.net.edge_pieces(south_leg), slen * 0.3);
        let (q2x, q2y, _) = crate::track::geom::pos_at(a.w.net.edge_pieces(south_leg), slen * 0.7);
        assert_eq!(
            a.add_route(&ends(on_edge(south_leg, q1x, q1y), on_edge(south_leg, q2x, q2y)), &[3000.0, -350.0, 0.0, 0.0], 1, false),
            0,
            "{}",
            a.issues()
        );
        let m1 = node_near(&a, q1x, q1y);
        let m2 = node_near(&a, q2x, q2y);
        let between: Vec<u32> = (0..a.w.net.edge_count() as u32)
            .filter(|&e| {
                a.w.net.edge_ok(e)
                    && ((a.w.net.edge_a[e as usize] == m1 && a.w.net.edge_b[e as usize] == m2)
                        || (a.w.net.edge_a[e as usize] == m2 && a.w.net.edge_b[e as usize] == m1))
            })
            .collect();
        let byp = between
            .iter()
            .copied()
            .find(|&e| a.w.net.edge_recs[e as usize].is_branch_end(0) && a.w.net.edge_recs[e as usize].is_branch_end(1))
            .expect("bypass");
        let (bmx, bmy) = super::test_util::mid_of(&a, byp);
        assert_eq!(a.add_route(&ends(on_edge(byp, bmx, bmy), free(bmx + 400.0, bmy - 300.0)), &[], 1, false), 0, "{}", a.issues());
        let s_west = piece(&a, j0, m1);
        let s_east = piece(&a, m2, j1);
        let (sw0, sw1) = code_at(&a, s_west, j0, 2);
        let (se0, se1) = code_at(&a, s_east, j1, 1);
        let (nl0, nl1) = if a.w.net.edge_a[north_leg as usize] == j0 { (Some(1), Some(2)) } else { (Some(2), Some(1)) };
        let bytes = strip_and_encode_04(&mut a, j0, j1, &[(s_west, sw0, sw1), (s_east, se0, se1), (north_leg, nl0, nl1)]);

        let mut b = api_rich_side(true);
        b.set_load_level(crate::track::save::LEGACY_04_LEVEL);
        assert!(b.load(&bytes), "level-41 bypass-with-siding save loads");
        assert_no_overlap(&b);
        let j0_b = node_near(&b, 2000.0, 0.0);
        let j1_b = node_near(&b, 4000.0, 0.0);
        let m1_b = node_near(&b, q1x, q1y);
        let m2_b = node_near(&b, q2x, q2y);
        let sw_b = piece(&b, j0_b, m1_b);
        let sm_b = piece(&b, m1_b, m2_b);
        let se_b = piece(&b, m2_b, j1_b);
        let nl_b = piece(&b, j0_b, j1_b);
        assert_eq!(b.w.net.oneway_of(sw_b), 0, "main west leg stays automatic when bypass has bare siding");
        assert_eq!(b.w.net.oneway_of(sm_b), 0, "main mid leg stays automatic when bypass has bare siding");
        assert_eq!(b.w.net.oneway_of(se_b), 0, "main east leg stays automatic when bypass has bare siding");
        assert_eq!(b.w.net.edge_way(sw_b), 0, "main west leg runs two-way when bypass has bare siding");
        assert!(matches!(b.w.net.oneway_of(nl_b), 1 | 2), "plain north leg still stores one-way");
    }
    t7381_beta_split_singles_and_auto_crossovers();
    t7381_paste_beta_split_clip_keeps_directions();
    t7760_paste_marks_an_old_clips_crossover();
}

/// T-7381: saves written by 0.5 betas (e.g. level 105) still carry legacy side-join codes and get the same
/// one-way directions as level 41 (plain split, spur, siding, bypass); game-laid crossovers (`auto_turnbacks`)
/// are looked past while unmarked crossovers leave the legs automatic; a player two-way pin (3) stays 3;
/// level 18 (`OLD_STATION_WAYS`) stores nothing.
fn t7381_beta_split_singles_and_auto_crossovers() {
    use crate::track::tracks::Join;

    let on_edge = |e: u32, x: f64, y: f64| -> [f64; 5] { [2.0, e as f64, x, y, 0.0] };
    let patch_side_codes = |a: &mut TrackApi, auto_xos: &[u32], single_codes: &[(u32, Option<u8>, Option<u8>)]| -> Vec<u8> {
        for e in 0..a.w.net.edge_count() as u32 {
            if !a.w.net.edge_ok(e) || a.w.net.edge_tracks[e as usize] != 1 {
                continue;
            }
            for r in a.w.net.edge_recs[e as usize].recs_mut() {
                r.join = [Join::Auto, Join::Auto];
                if r.way != 3 {
                    r.way = 0;
                }
            }
        }
        for &(e, c0, c1) in single_codes {
            if c0.is_some() {
                a.w.net.edge_recs[e as usize].set_join(0, Join::Loose);
            }
            if c1.is_some() {
                a.w.net.edge_recs[e as usize].set_join(1, Join::Loose);
            }
        }
        a.w.net.placed_turnbacks = auto_xos.iter().map(|&xo| (xo, 0)).collect();
        let encode = |api: &TrackApi| crate::track::save::encode(&api.w.net);
        let base = encode(a);
        let mut bytes = base.clone();
        for &(e, c0, c1) in single_codes {
            let toggle_end = if c0.is_some() && c1.is_some() {
                0
            } else if c0.is_some() {
                1
            } else {
                0
            };
            let was = a.w.net.edge_recs[e as usize].single_join(toggle_end);
            let alt = if was == Join::Loose { Join::Auto } else { Join::Loose };
            a.w.net.edge_recs[e as usize].set_join(toggle_end, alt);
            let toggled = encode(a);
            a.w.net.edge_recs[e as usize].set_join(toggle_end, was);
            assert_eq!(base.len(), toggled.len(), "joins byte stays present for e{e}");
            let diffs: Vec<usize> = (0..base.len()).filter(|&i| base[i] != toggled[i]).collect();
            assert_eq!(diffs.len(), 1, "single joins byte differs for e{e}");
            let code4 = c0.unwrap_or(0) | (c1.unwrap_or(0) << 2);
            bytes[diffs[0]] = (bytes[diffs[0]] & !0x0f) | code4;
        }
        bytes
    };
    let code_at = |api: &TrackApi, e: u32, n: u32, code: u8| -> (Option<u8>, Option<u8>) {
        if api.w.net.edge_a[e as usize] == n { (Some(code), None) } else { (None, Some(code)) }
    };

    // 1. Plain split at level 105 vs level 41, plus level 18 (stores nothing) and player two-way pin (3 stays 3).
    {
        let mut a = api_rich_side(true);
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        assert_eq!(a.add_route(&ends(free(4000.0, 0.0), free(6000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let j0 = node_near(&a, 2000.0, 0.0);
        let j1 = node_near(&a, 4000.0, 0.0);
        super::test_util::scenes::legs(&mut a, j0, j1, 3000.0, 200.0, [2, 1]);
        let singles: Vec<u32> = (0..a.w.net.edge_count() as u32)
            .filter(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 1)
            .collect();
        let south = singles.iter().copied().find(|&e| super::test_util::mid_of(&a, e).1 < 0.0).expect("south");
        let north = singles.iter().copied().find(|&e| e != south).expect("north");
        let (s0, s1) = if a.w.net.edge_a[south as usize] == j0 { (Some(2), Some(1)) } else { (Some(1), Some(2)) };
        let (n0, n1) = if a.w.net.edge_a[north as usize] == j0 { (Some(1), Some(2)) } else { (Some(2), Some(1)) };
        let bytes = patch_side_codes(&mut a, &[], &[(south, s0, s1), (north, n0, n1)]);

        let load_ways = |lvl: u32| -> (u8, u8, bool, bool) {
            let mut b = api_rich_side(true);
            b.set_load_level(lvl);
            assert!(b.load(&bytes), "level {lvl} loads");
            let j0_b = node_near(&b, 2000.0, 0.0);
            let ss: Vec<u32> = (0..b.w.net.edge_count() as u32)
                .filter(|&e| b.w.net.edge_ok(e) && b.w.net.edge_tracks[e as usize] == 1)
                .collect();
            let sb = ss.iter().copied().find(|&e| super::test_util::mid_of(&b, e).1 < 0.0).expect("south");
            let nb = ss.iter().copied().find(|&e| e != sb).expect("north");
            let s_leaves = (b.w.net.edge_way(sb) == 1) == (b.w.net.edge_a[sb as usize] == j0_b);
            let n_leaves = (b.w.net.edge_way(nb) == 1) == (b.w.net.edge_a[nb as usize] == j0_b);
            (b.w.net.oneway_of(sb), b.w.net.oneway_of(nb), s_leaves, n_leaves)
        };
        let (s41, n41, sl41, nl41) = load_ways(crate::track::save::LEGACY_04_LEVEL);
        let (s105, n105, sl105, nl105) = load_ways(105);
        assert!(matches!(s105, 1 | 2) && matches!(n105, 1 | 2), "level 105 stores both legs");
        assert_eq!((s105, n105, sl105, nl105), (s41, n41, sl41, nl41), "level 105 matches level 41");
        assert!(sl105 && !nl105, "legs run opposite ways at j0");

        let (s18, n18, _, _) = load_ways(crate::track::save::OLD_STATION_WAYS);
        assert_eq!((s18, n18), (0, 0), "level 18 stores nothing");

        // Player-pinned two-way (way = 3) on south leg stays 3 at level 105.
        a.w.net.edge_recs[south as usize].set_way(3);
        let bytes_pin = patch_side_codes(&mut a, &[], &[(south, s0, s1), (north, n0, n1)]);
        let mut p = api_rich_side(true);
        p.set_load_level(105);
        assert!(p.load(&bytes_pin), "pinned-3 level 105 loads");
        let ss: Vec<u32> = (0..p.w.net.edge_count() as u32)
            .filter(|&e| p.w.net.edge_ok(e) && p.w.net.edge_tracks[e as usize] == 1)
            .collect();
        let sb = ss.iter().copied().find(|&e| super::test_util::mid_of(&p, e).1 < 0.0).expect("south");
        let nb = ss.iter().copied().find(|&e| e != sb).expect("north");
        assert_eq!(p.w.net.oneway_of(sb), 3, "player two-way pin (3) stays 3");
        assert_eq!(p.w.net.edge_way(sb), 0, "pinned-3 leg runs two-way");
        assert!(matches!(p.w.net.oneway_of(nb), 1 | 2), "unpinned north leg still stores one-way");
    }

    // 2. Spur with station & bare-end siding at level 105: same automatic two-way result as level 41.
    for with_station in [true, false] {
        let mut a = api_rich_side(true);
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        assert_eq!(a.add_route(&ends(free(4000.0, 0.0), free(6000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let j0 = node_near(&a, 2000.0, 0.0);
        let j1 = node_near(&a, 4000.0, 0.0);
        super::test_util::scenes::legs(&mut a, j0, j1, 3000.0, 200.0, [2, 1]);
        let singles: Vec<u32> = (0..a.w.net.edge_count() as u32)
            .filter(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 1)
            .collect();
        let south = singles.iter().copied().find(|&e| super::test_util::mid_of(&a, e).1 < 0.0).expect("south");
        let north = singles.iter().copied().find(|&e| e != south).expect("north");
        let (mx, my) = super::test_util::mid_of(&a, south);
        assert_eq!(a.add_route(&ends(on_edge(south, mx, my), free(mx + 600.0, my - 300.0)), &[], 1, false), 0, "{}", a.issues());
        let bare_n = node_near(&a, mx + 600.0, my - 300.0);
        let spur = (0..a.w.net.edge_count() as u32)
            .find(|&e| a.w.net.edge_ok(e) && (a.w.net.edge_a[e as usize] == bare_n || a.w.net.edge_b[e as usize] == bare_n))
            .expect("spur");
        let branch_n = if a.w.net.edge_a[spur as usize] == bare_n { a.w.net.edge_b[spur as usize] } else { a.w.net.edge_a[spur as usize] };
        let s_west = piece(&a, j0, branch_n);
        let s_east = piece(&a, branch_n, j1);
        if with_station {
            let (sx, sy) = super::test_util::mid_of(&a, spur);
            assert_eq!(a.add_station(2, spur, sx, sy, 120, "Spur".into()), 0, "{}", a.issues());
        }
        let (sw0, sw1) = code_at(&a, s_west, j0, 2);
        let (se0, se1) = code_at(&a, s_east, j1, 1);
        let (nl0, nl1) = if a.w.net.edge_a[north as usize] == j0 { (Some(1), Some(2)) } else { (Some(2), Some(1)) };
        let bytes = patch_side_codes(&mut a, &[], &[(s_west, sw0, sw1), (s_east, se0, se1), (north, nl0, nl1)]);

        let mut b = api_rich_side(true);
        b.set_load_level(105);
        assert!(b.load(&bytes), "level-105 spur/siding loads");
        let j0_b = node_near(&b, 2000.0, 0.0);
        let j1_b = node_near(&b, 4000.0, 0.0);
        let bare_b = node_near(&b, mx + 600.0, my - 300.0);
        let spur_b = (0..b.w.net.edge_count() as u32)
            .find(|&e| b.w.net.edge_ok(e) && (b.w.net.edge_a[e as usize] == bare_b || b.w.net.edge_b[e as usize] == bare_b))
            .expect("spur");
        let branch_b = if b.w.net.edge_a[spur_b as usize] == bare_b { b.w.net.edge_b[spur_b as usize] } else { b.w.net.edge_a[spur_b as usize] };
        assert_eq!(b.w.net.oneway_of(piece(&b, j0_b, branch_b)), 0, "with_station={with_station}: south west stays auto");
        assert_eq!(b.w.net.oneway_of(piece(&b, branch_b, j1_b)), 0, "with_station={with_station}: south east stays auto");
        assert_eq!(b.w.net.oneway_of(spur_b), 0, "with_station={with_station}: spur stays auto");
        assert!(matches!(b.w.net.oneway_of(piece(&b, j0_b, j1_b)), 1 | 2), "with_station={with_station}: north leg stored");
    }

    // 3. Bypass at level 105: main leg pieces (including middle) stored one-way, bypass stays automatic.
    {
        let mut a = api_rich_side(true);
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        assert_eq!(a.add_route(&ends(free(4000.0, 0.0), free(6000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let j0 = node_near(&a, 2000.0, 0.0);
        let j1 = node_near(&a, 4000.0, 0.0);
        super::test_util::scenes::legs(&mut a, j0, j1, 3000.0, 200.0, [2, 1]);
        let singles: Vec<u32> = (0..a.w.net.edge_count() as u32)
            .filter(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 1)
            .collect();
        let south = singles.iter().copied().find(|&e| super::test_util::mid_of(&a, e).1 < 0.0).expect("south");
        let north = singles.iter().copied().find(|&e| e != south).expect("north");
        let slen = a.w.net.edge_len[south as usize];
        let (p1x, p1y, _) = crate::track::geom::pos_at(a.w.net.edge_pieces(south), slen * 0.3);
        let (p2x, p2y, _) = crate::track::geom::pos_at(a.w.net.edge_pieces(south), slen * 0.7);
        assert_eq!(
            a.add_route(&ends(on_edge(south, p1x, p1y), on_edge(south, p2x, p2y)), &[3000.0, -350.0, 0.0, 0.0], 1, false),
            0,
            "{}",
            a.issues()
        );
        let m1 = node_near(&a, p1x, p1y);
        let m2 = node_near(&a, p2x, p2y);
        let s_west = piece(&a, j0, m1);
        let s_east = piece(&a, m2, j1);
        let (sw0, sw1) = code_at(&a, s_west, j0, 2);
        let (se0, se1) = code_at(&a, s_east, j1, 1);
        let (nl0, nl1) = if a.w.net.edge_a[north as usize] == j0 { (Some(1), Some(2)) } else { (Some(2), Some(1)) };
        let bytes = patch_side_codes(&mut a, &[], &[(s_west, sw0, sw1), (s_east, se0, se1), (north, nl0, nl1)]);

        let mut b = api_rich_side(true);
        b.set_load_level(105);
        assert!(b.load(&bytes), "level-105 bypass loads");
        let j0_b = node_near(&b, 2000.0, 0.0);
        let j1_b = node_near(&b, 4000.0, 0.0);
        let m1_b = node_near(&b, p1x, p1y);
        let m2_b = node_near(&b, p2x, p2y);
        let between_b: Vec<u32> = (0..b.w.net.edge_count() as u32)
            .filter(|&e| {
                b.w.net.edge_ok(e)
                    && ((b.w.net.edge_a[e as usize] == m1_b && b.w.net.edge_b[e as usize] == m2_b)
                        || (b.w.net.edge_a[e as usize] == m2_b && b.w.net.edge_b[e as usize] == m1_b))
            })
            .collect();
        let bypass_b = between_b
            .iter()
            .copied()
            .find(|&e| b.w.net.edge_recs[e as usize].is_branch_end(0) && b.w.net.edge_recs[e as usize].is_branch_end(1))
            .expect("bypass");
        let s_mid_b = between_b.iter().copied().find(|&e| e != bypass_b).expect("s_mid");
        assert!(matches!(b.w.net.oneway_of(piece(&b, j0_b, m1_b)), 1 | 2), "west leg stored");
        assert!(matches!(b.w.net.oneway_of(s_mid_b), 1 | 2), "middle leg stored");
        assert!(matches!(b.w.net.oneway_of(piece(&b, m2_b, j1_b)), 1 | 2), "east leg stored");
        assert_eq!(b.w.net.oneway_of(bypass_b), 0, "bypass stays automatic");
        assert!(matches!(b.w.net.edge_way(bypass_b), 1 | 2), "bypass derives one-way from main leg");
    }

    // 4. Crossover between two split legs: game-laid (`auto_turnbacks`) lets both legs store one-way;
    // the exact same crossover without the automatic mark leaves both legs automatic.
    {
        let mut a = api_rich_side(true);
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        assert_eq!(a.add_route(&ends(free(4000.0, 0.0), free(6000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let j0 = node_near(&a, 2000.0, 0.0);
        let j1 = node_near(&a, 4000.0, 0.0);
        super::test_util::scenes::legs(&mut a, j0, j1, 3000.0, 200.0, [2, 1]);
        let singles: Vec<u32> = (0..a.w.net.edge_count() as u32)
            .filter(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 1)
            .collect();
        let south = singles.iter().copied().find(|&e| super::test_util::mid_of(&a, e).1 < 0.0).expect("south");
        let north = singles.iter().copied().find(|&e| e != south).expect("north");
        let slen = a.w.net.edge_len[south as usize];
        let nlen = a.w.net.edge_len[north as usize];
        let (sx, sy, _) = crate::track::geom::pos_at(a.w.net.edge_pieces(south), slen * 0.35);
        let (nx, ny, _) = crate::track::geom::pos_at(a.w.net.edge_pieces(north), nlen * 0.65);
        assert_eq!(a.add_route(&ends(on_edge(south, sx, sy), on_edge(north, nx, ny)), &[], 1, false), 0, "{}", a.issues());
        // (built, as a load takes a planned one off that no line needs)
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        let m_s = node_near(&a, sx, sy);
        let m_n = node_near(&a, nx, ny);
        let xo = piece(&a, m_s, m_n);
        let s_w = piece(&a, j0, m_s);
        let s_e = piece(&a, m_s, j1);
        let n_w = piece(&a, j0, m_n);
        let n_e = piece(&a, m_n, j1);
        let (sw0, sw1) = code_at(&a, s_w, j0, 2);
        let (se0, se1) = code_at(&a, s_e, j1, 1);
        let (nw0, nw1) = code_at(&a, n_w, j0, 1);
        let (ne0, ne1) = code_at(&a, n_e, j1, 2);
        let codes = [(s_w, sw0, sw1), (s_e, se0, se1), (n_w, nw0, nw1), (n_e, ne0, ne1)];

        let bytes_auto = patch_side_codes(&mut a, &[xo], &codes);
        let bytes_manual = patch_side_codes(&mut a, &[], &codes);

        let mut ba = api_rich_side(true);
        ba.set_load_level(105);
        assert!(ba.load(&bytes_auto), "auto-crossover save loads");
        let (j0_a, j1_a, ms_a, mn_a) = (node_near(&ba, 2000.0, 0.0), node_near(&ba, 4000.0, 0.0), node_near(&ba, sx, sy), node_near(&ba, nx, ny));
        for (e, label) in [(piece(&ba, j0_a, ms_a), "s_w"), (piece(&ba, ms_a, j1_a), "s_e"), (piece(&ba, j0_a, mn_a), "n_w"), (piece(&ba, mn_a, j1_a), "n_e")] {
            assert!(matches!(ba.w.net.oneway_of(e), 1 | 2), "auto crossover: {label} stored one-way");
        }
        assert_eq!(ba.w.net.oneway_of(piece(&ba, ms_a, mn_a)), 0, "auto crossover itself stays automatic");

        let mut bm = api_rich_side(true);
        bm.set_load_level(105);
        assert!(bm.load(&bytes_manual), "unmarked-crossover save loads");
        let (j0_m, j1_m, ms_m, mn_m) = (node_near(&bm, 2000.0, 0.0), node_near(&bm, 4000.0, 0.0), node_near(&bm, sx, sy), node_near(&bm, nx, ny));
        for (e, label) in [(piece(&bm, j0_m, ms_m), "s_w"), (piece(&bm, ms_m, j1_m), "s_e"), (piece(&bm, j0_m, mn_m), "n_w"), (piece(&bm, mn_m, j1_m), "n_e")] {
            assert_eq!(bm.w.net.oneway_of(e), 0, "unmarked crossover: {label} stays automatic");
        }
    }

    // 5. Helsinki day-121 shape: when a player set the joined track of a double two-way (way = 3),
    // `join_vote_04` reads `slot_ways(q)` and leaves the split single meeting that track automatic two-way
    // so a two-way line over it keeps running, while the leg meeting the one-way track still stores one-way.
    {
        let mut a = api_rich_side(true);
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        assert_eq!(a.add_route(&ends(free(4000.0, 0.0), free(6000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let j0 = node_near(&a, 2000.0, 0.0);
        let j1 = node_near(&a, 4000.0, 0.0);
        super::test_util::scenes::legs(&mut a, j0, j1, 3000.0, 200.0, [2, 1]);
        let dbl_w = piece(&a, node_near(&a, 0.0, 0.0), j0);
        let dbl_e = piece(&a, j1, node_near(&a, 6000.0, 0.0));
        let singles: Vec<u32> = (0..a.w.net.edge_count() as u32)
            .filter(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 1)
            .collect();
        let south = singles.iter().copied().find(|&e| super::test_util::mid_of(&a, e).1 < 0.0).expect("south");
        let north = singles.iter().copied().find(|&e| e != south).expect("north");
        // Set slot 0 (north/westbound track) of both doubles to two-way (3), matching Helsinki day-121 (`ways=[3,1]`).
        for &d in &[dbl_w, dbl_e] {
            a.w.net.edge_recs[d as usize].recs_mut()[0].way = 3;
        }
        let (s0, s1) = if a.w.net.edge_a[south as usize] == j0 { (Some(2), Some(1)) } else { (Some(1), Some(2)) };
        let (n0, n1) = if a.w.net.edge_a[north as usize] == j0 { (Some(1), Some(2)) } else { (Some(2), Some(1)) };
        let bytes = patch_side_codes(&mut a, &[], &[(south, s0, s1), (north, n0, n1)]);

        let mut b = api_rich_side(true);
        b.set_load_level(93);
        assert!(b.load(&bytes), "level-93 two-way-double save loads");
        let ss: Vec<u32> = (0..b.w.net.edge_count() as u32)
            .filter(|&e| b.w.net.edge_ok(e) && b.w.net.edge_tracks[e as usize] == 1)
            .collect();
        let sb = ss.iter().copied().find(|&e| super::test_util::mid_of(&b, e).1 < 0.0).expect("south");
        let nb = ss.iter().copied().find(|&e| e != sb).expect("north");
        assert_eq!(b.w.net.oneway_of(nb), 0, "leg joining two-way track stays automatic");
        assert_eq!(b.w.net.edge_way(nb), 0, "leg joining two-way track runs two-way");
        assert!(matches!(b.w.net.oneway_of(sb), 1 | 2), "leg joining one-way track still stores one-way");
    }
}

/// T-7381: pasting a blueprint clip copied in 0.4 or a beta (with legacy side-join codes, level 105)
/// pastes both split singles one-way and opposite.
fn t7381_paste_beta_split_clip_keeps_directions() {
    use crate::track::tracks::Join;

    let mut a = api_rich_side(true);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    assert_eq!(a.add_route(&ends(free(4000.0, 0.0), free(6000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let j0 = node_near(&a, 2000.0, 0.0);
    let j1 = node_near(&a, 4000.0, 0.0);
    super::test_util::scenes::legs(&mut a, j0, j1, 3000.0, 200.0, [2, 1]);
    let singles: Vec<u32> = (0..a.w.net.edge_count() as u32)
        .filter(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 1)
        .collect();
    let south = singles.iter().copied().find(|&e| super::test_util::mid_of(&a, e).1 < 0.0).expect("south");
    let north = singles.iter().copied().find(|&e| e != south).expect("north");
    for &leg in &[south, north] {
        for r in a.w.net.edge_recs[leg as usize].recs_mut() {
            r.join = [Join::Loose, Join::Loose];
            r.way = 0;
        }
    }
    let base = a.save();
    let mut bytes = base.clone();
    let s_code = if a.w.net.edge_a[south as usize] == j0 { 2u8 | (1 << 2) } else { 1u8 | (2 << 2) };
    let n_code = if a.w.net.edge_a[north as usize] == j0 { 1u8 | (2 << 2) } else { 2u8 | (1 << 2) };
    for &(leg, code4) in &[(south, s_code), (north, n_code)] {
        a.w.net.edge_recs[leg as usize].set_join(0, Join::Auto);
        let toggled = a.save();
        a.w.net.edge_recs[leg as usize].set_join(0, Join::Loose);
        assert_eq!(base.len(), toggled.len());
        let diffs: Vec<usize> = (0..base.len()).filter(|&i| base[i] != toggled[i]).collect();
        assert_eq!(diffs.len(), 1);
        bytes[diffs[0]] = (bytes[diffs[0]] & !0x0f) | code4;
    }

    let mut dst = api_rich_side(true);
    assert_eq!(dst.paste(&bytes, 105), 0, "paste beta clip: {}", dst.issues());
    let j0_d = node_near(&dst, 2000.0, 0.0);
    let pasted_singles: Vec<u32> = (0..dst.w.net.edge_count() as u32)
        .filter(|&e| dst.w.net.edge_ok(e) && dst.w.net.edge_tracks[e as usize] == 1)
        .collect();
    assert_eq!(pasted_singles.len(), 2, "two split singles pasted");
    let sb = pasted_singles.iter().copied().find(|&e| super::test_util::mid_of(&dst, e).1 < 0.0).expect("south");
    let nb = pasted_singles.iter().copied().find(|&e| e != sb).expect("north");
    assert!(matches!(dst.w.net.oneway_of(sb), 1 | 2), "pasted south leg stored one-way");
    assert!(matches!(dst.w.net.oneway_of(nb), 1 | 2), "pasted north leg stored one-way");
    let s_leaves = (dst.w.net.edge_way(sb) == 1) == (dst.w.net.edge_a[sb as usize] == j0_d);
    let n_leaves = (dst.w.net.edge_way(nb) == 1) == (dst.w.net.edge_a[nb as usize] == j0_d);
    assert!(s_leaves && !n_leaves, "pasted legs run opposite ways at j0");

    // T-7758: pasting an old clip below CUT_JOINED_LEVEL joins a cut single joint and pastes the broken line running.
    {
        use crate::track::save::CUT_JOINED_LEVEL;
        use crate::track::wasm::test_util::auto_off;
        let mut a = api_rich_side(true);
        auto_off(&mut a);
        let run = |a: &mut TrackApi, y: f64, xs: &[f64]| -> Vec<u32> {
            assert_eq!(a.add_route(&ends(free(xs[0], y), free(xs[1], y)), &[], 1, false), 0, "{}", a.issues());
            for k in 2..xs.len() {
                let from = node_near(a, xs[k - 1], y);
                assert_eq!(a.add_route(&ends(at_node(a, from), free(xs[k], y)), &[], 1, false), 0, "{}", a.issues());
            }
            xs.iter().map(|&x| node_near(a, x, y)).collect()
        };
        let main = run(&mut a, 0.0, &[0.0, 1000.0, 2000.0, 3000.0, 4000.0]);
        assert_eq!(a.add_route(&ends(at_node(&a, main[1]), free(2000.0, 150.0)), &[], 1, false), 0, "{}", a.issues());
        let top = node_near(&a, 2000.0, 150.0);
        assert_eq!(a.add_route(&ends(at_node(&a, top), at_node(&a, main[3])), &[], 1, false), 0, "{}", a.issues());
        let stops = [tool_station(&mut a, main[0], 200, "W"), tool_station(&mut a, main[4], 200, "E")];
        let direct = a.new_line_id();
        assert_eq!(a.set_line_with_trains(direct, &stops, 4, 2, 0, 0, 0, "direct".into()), 0, "{}", a.issues());
        a.w.net.set_conns(main[2], vec![]);
        let t = a.w.net.take_touch();
        a.w.net.derive(&t);
        assert!(a.w.net.check_line(direct).is_err(), "the cut breaks the direct line");
        let raw = a.save();

        let mut dst = api_rich_side(true);
        assert_eq!(dst.paste(&raw, CUT_JOINED_LEVEL - 1), 0, "paste cut-single clip: {}", dst.issues());
        let joint = node_near(&dst, 2000.0, 0.0);
        assert!(!dst.w.net.conns_at(joint).is_empty(), "cut single joint joined on paste");
        let l = (0..dst.w.net.line_count() as u32)
            .find(|&l| dst.w.net.line_data(l).is_some_and(|d| d.name == "direct"))
            .expect("direct line pasted");
        assert!(dst.w.net.check_line(l).is_ok(), "direct line pasted running");
        let beside_joint: Vec<u32> = dst.w.net.node_ports[joint as usize].ends().iter().map(|&c| c >> 1).collect();
        let path_edges: Vec<u32> = dst.w.net.line_path(l).iter().map(|&p| crate::track::net::path_edge(p)).collect();
        assert!(beside_joint.iter().all(|e| path_edges.contains(e)), "direct line uses the joined joint: {path_edges:?} vs {beside_joint:?}");
    }

    // T-7758: pasting an old clip respects the player's auto_crossovers setting (lays no crossovers when off).
    {
        use crate::track::save::OLD_CYCLES;
        use crate::track::wasm::stubturn_tests::{double, draw_xo, station};
        use crate::track::wasm::test_util::auto_off;
        let mut a = double(8000.0, false);
        let stops = [station(&mut a, 2500.0, "W"), station(&mut a, 5500.0, "E")];
        draw_xo(&mut a, 500.0, 2.0, 350.0, -2.0);
        draw_xo(&mut a, 7500.0, -2.0, 7650.0, 2.0);
        auto_off(&mut a);
        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, &stops, 4, 2, 0, 0, 0, "shuttle".into()), 0, "{}", a.issues());
        let back = a.w.net.line_back[l as usize].take();
        let raw = a.save();
        a.w.net.line_back[l as usize] = back;
        let singles = |api: &TrackApi| {
            (0..api.w.net.edge_count() as u32)
                .filter(|&e| api.w.net.edge_ok(e) && api.w.net.edge_tracks[e as usize] == 1)
                .count()
        };
        assert_eq!(singles(&a), 2, "clip starts with only its two far crossovers");

        let mut off = api();
        auto_off(&mut off);
        assert_eq!(off.paste(&raw, OLD_CYCLES), 0, "paste with auto_crossovers off: {}", off.issues());
        assert_eq!(singles(&off), 2, "auto_crossovers off lays no crossovers on paste");

        let mut on = api();
        on.set_auto_crossovers(true);
        assert_eq!(on.paste(&raw, OLD_CYCLES), 0, "paste with auto_crossovers on: {}", on.issues());
        assert!(singles(&on) > 2, "auto_crossovers on lays crossovers on the same clip");
    }
}

/// A clip copied before crossovers were marked (body level 15) pastes its crossover marked.
fn t7760_paste_marks_an_old_clips_crossover() {
    use crate::track::save;
    let mut a = api_rich_side(true);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    super::test_util::draw_xo(&mut a, 1000.0, 2.0, 1110.0, -2.0);
    let bytes = save::encode_at_level(&a.w.net, 15);
    assert!(save::is_merc(&bytes), "pasted as it is, not converted");
    let mut dst = api_rich_side(true);
    assert_eq!(dst.paste(&bytes, save::LEVEL), 0, "{}", dst.issues());
    let singles: Vec<u32> = (0..dst.w.net.edge_count() as u32)
        .filter(|&e| dst.w.net.edge_ok(e) && dst.w.net.edge_tracks[e as usize] == 1)
        .collect();
    assert_eq!(singles.len(), 1, "the crossover is pasted");
    assert!(dst.edge_crossover(singles[0]), "and marked");
}

#[path = "join_tests.rs"]
mod join_tests;
