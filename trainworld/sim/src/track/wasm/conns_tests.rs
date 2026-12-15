//! T-4826 (notes/T-4826.md): connections saved track to track. A node's track ends have ids and the node holds pairs of
//! them (`net/conns.rs`); converting a node leaves its moves as they were, a pair decides a move, and a level 7 link
//! becomes ids and a pair on load.

use crate::track::wasm::test_util::lay_piece;
use super::trackpaths_tests::{api, at_node, chain, ends, free, lay, node_near, piece};
use super::*;
use crate::track::compile::{WAY_AB, WAY_BA};
use crate::track::wasm::test_util::{api_rich, api_rich_side};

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

/// The first edit at a junction changes no move: a double meeting 4 tracks (outer two loose), a double meeting a
/// double with swapped ways (no move), a single meeting a double, and 4 tracks meeting 4. A second conversion finds
/// nothing to do; an undo gives back the bytes; a save and load keep the moves and the ids.
#[test]
fn t4826_converting_a_node_keeps_its_moves() {
    let (ab, ba) = (WAY_AB, WAY_BA);
    for (case, xm_ways, my_ways, loose) in [
        ("double meets 4, outer loose", vec![ba, ab], vec![ba, ab, ab, ba], vec![0usize, 3]),
        ("swapped doubles", vec![ba, ab], vec![ab, ba], vec![]),
        ("4 meets 4", vec![ba, ab, ab, ba], vec![ba, ab, ab, ba], vec![]),
        ("one way single meets double", vec![ab], vec![ba, ab], vec![]),
        ("single meets 4", vec![ba, ab], vec![ab], vec![]),
    ] {
        let (mut a, [_, x, m, y, _]) = chain();
        let (xm, my) = (piece(&a, x, m), piece(&a, m, y));
        lay(&mut a, xm, &xm_ways, &[]);
        lay(&mut a, my, &my_ways, &loose);
        // Simulate an unconverted old joint to test `convert_node` itself.
        for r in a.w.net.edge_recs[xm as usize].recs_mut() { r.end[1] = 0; }
        for r in a.w.net.edge_recs[my as usize].recs_mut() { r.end[0] = 0; }
        a.w.net.set_conns(m, vec![]);
        a.w.reload();
        let before = moves(&a, m);
        let bytes0 = a.save();
        a.unchecked(|a| assert!(convert(a, m), "{case}"));
        assert_eq!(moves(&a, m), before, "{case}: the same moves after");
        assert!(a.w.net.node_ends(m).iter().all(|e| e.at.id != 0), "{case}: every end has an id");
        assert!(!convert(&mut a, m), "{case}: nothing left to convert");
        let bytes = a.save();
        assert_ne!(bytes, bytes0, "{case}: the ids are saved");
        let mut b = api_rich();
        assert!(b.load(&bytes), "{case}");
        assert_eq!(b.save(), bytes, "{case}: saved again the same");
        assert_eq!(moves(&b, m), before, "{case}: loaded with the same moves");
        assert_eq!(a.undo(), 0, "{}", a.issues());
        assert_eq!(a.save(), bytes0, "{case}: undone to the bytes");
        assert_eq!(moves(&a, m), before, "{case}: and the moves");
    }
}

/// A pair decides a move where both ends have ids: taking the pair of two tracks out of a converted joint cuts that
/// move and no other, and putting it back (an undo) restores it. A pair naming ends no longer there is left out of
/// a save.
#[test]
fn t4826_a_pair_decides_the_move() {
    let (mut a, [_, x, m, y, _]) = chain();
    let (xm, my) = (piece(&a, x, m), piece(&a, m, y));
    lay(&mut a, xm, &[WAY_BA, WAY_AB], &[]);
    lay(&mut a, my, &[WAY_BA, WAY_AB], &[]);
    assert!(!convert(&mut a, m), "T-6551: joint already converted on lay");
    let all = moves(&a, m);
    assert_eq!(all, vec![((xm, 1), (my, 1)), ((my, 0), (xm, 0))], "slot to slot, each way");
    let (p, q) = (id_of(&a, xm, 1, m), id_of(&a, my, 1, m));
    let kept: Vec<(u32, u32)> = a.w.net.conns_at(m).iter().copied().filter(|&c| c != (p.min(q), p.max(q))).collect();
    let before = a.save();
    assert_eq!(a.run(Op::Conns { node: m, conns: kept }), 0, "{}", a.issues());
    assert_eq!(moves(&a, m), vec![((my, 0), (xm, 0))], "the cut pair's move is gone, the other stays");
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(moves(&a, m), all);
    assert_eq!(a.save(), before);
    // a pair naming ends that are not there is inert and not saved
    a.w.net.set_conns(m, a.w.net.conns_at(m).iter().copied().chain([(9000, 9001)]).collect());
    assert_eq!(moves(&a, m), all);
    assert_eq!(a.save(), before, "left out of a save");
    assert!(a.w.net.next_end > 9001, "and its ids are never handed out");
}

/// A level 7 link (two linked ends holding one number, no ids) becomes ids and a pair on load, the node's other
/// connections as `Auto` made them.
#[test]
fn t4826_a_level_7_link_folds_into_a_pair() {
    let (mut a, [_, x, m, y, _]) = chain();
    let (xm, my) = (piece(&a, x, m), piece(&a, m, y));
    lay(&mut a, xm, &[WAY_BA, WAY_AB], &[]);
    lay(&mut a, my, &[WAY_AB, WAY_AB], &[]);
    let net = &mut a.w.net;
    for r in net.edge_recs[xm as usize].recs_mut() { r.end[1] = 0; }
    for r in net.edge_recs[my as usize].recs_mut() { r.end[0] = 0; }
    net.set_conns(m, vec![]);
    net.edge_recs[xm as usize].recs_mut()[1].join[1] = Join::Link;
    net.edge_recs[my as usize].recs_mut()[0].join[0] = Join::Link;
    a.w.reload();
    assert_eq!(moves(&a, m), vec![], "linked ends alone connect to nothing");
    let links = [(xm, 1, 1, 7u16), (my, 0, 0, 7u16)];
    crate::track::save::fold_links(&mut a.w.net, &links);
    a.w.reload();
    assert_eq!(moves(&a, m), vec![((xm, 1), (my, 0))], "the link is a move, the linked ends take none of `Auto`'s");
    assert!(a.w.net.node_ends(m).iter().all(|e| e.at.id != 0));
}

/// Construct keeps the track end ids of what it builds (the blueprint's ends carry them as the converted node's pairs
/// do), so the node's moves are the same before and after.
#[test]
fn t4826_construct_keeps_the_ends() {
    let (mut a, [_, x, m, y, _]) = chain();
    let (xm, my) = (piece(&a, x, m), piece(&a, m, y));
    lay(&mut a, xm, &[WAY_BA, WAY_AB], &[]);
    lay(&mut a, my, &[WAY_BA, WAY_AB], &[]);
    assert!(!convert(&mut a, m), "T-6551: joint already converted on lay");
    let (before, pairs) = (moves(&a, m), a.w.net.conns_at(m).to_vec());
    assert!(!pairs.is_empty() && !a.w.net.edge_data(xm).unwrap().built);
    assert_eq!(a.construct(&[xm, my], &[]), 0, "{}", a.issues());
    assert!(a.w.net.edge_data(xm).unwrap().built);
    assert!(a.w.net.node_ends(m).iter().all(|e| e.at.id != 0), "every end keeps its id");
    assert_eq!(a.w.net.conns_at(m), &pairs[..]);
    assert_eq!(moves(&a, m), before, "and the moves");
}

/// A save with body level 7 links loads with the links as pairs: the sides of a node's ends come from the derive, which
/// a decode leaves to the world, so the fold waits for one.
#[test]
fn t4826_a_level_7_save_with_links_loads_as_pairs() {
    let (mut a, [_, x, m, y, _]) = chain();
    let (xm, my) = (piece(&a, x, m), piece(&a, m, y));
    lay(&mut a, xm, &[WAY_BA, WAY_AB], &[]);
    lay(&mut a, my, &[WAY_AB, WAY_AB], &[]);
    a.w.net.edge_recs[xm as usize].recs_mut()[1].join[1] = Join::Link;
    a.w.net.edge_recs[my as usize].recs_mut()[0].join[0] = Join::Link;
    a.w.reload();
    let old = crate::track::save::encode_level7(&a.w.net);
    assert!(old != a.save());
    let (net, unread) = crate::track::save::decode_read(&old).unwrap();
    assert_eq!(unread, 0);
    let mut b = api_rich();
    b.w = TrackWorld::new(net);
    assert_eq!(moves(&b, m), vec![((xm, 1), (my, 0))], "the link is a move, the linked ends take none of `Auto`'s");
    assert!(b.w.net.node_ends(m).iter().all(|e| e.at.id != 0) && !b.w.net.conns_at(m).is_empty());
    // and written again at the current level, loaded again, the same
    let mut c = api_rich();
    assert!(c.load(&b.save()));
    assert_eq!(moves(&c, m), moves(&b, m));
}

/// A network not derived (what a decode and a frame conversion hold) writes its pairs as it was given them.
#[test]
fn t4826_pairs_survive_a_frame_conversion() {
    let (mut a, [_, x, m, y, _]) = chain();
    let (xm, my) = (piece(&a, x, m), piece(&a, m, y));
    lay(&mut a, xm, &[WAY_BA, WAY_AB], &[]);
    lay(&mut a, my, &[WAY_BA, WAY_AB], &[]);
    assert!(!convert(&mut a, m), "T-6551: joint already converted on lay");
    let bytes = a.save();
    let pairs = a.w.net.conns_at(m).to_vec();
    assert!(!pairs.is_empty());
    let there = crate::track::save::convert_frame(&bytes, crate::track::frame::FrameKind::Lcc).unwrap();
    assert_eq!(crate::track::save::decode(&there).unwrap().conns_at(m), &pairs[..], "in the other frame");
    let back = crate::track::save::convert_frame(&there, crate::track::frame::FrameKind::Merc).unwrap();
    assert_eq!(crate::track::save::decode(&back).unwrap().conns_at(m), &pairs[..], "and back");
    assert_eq!(crate::track::save::encode(&crate::track::save::decode(&bytes).unwrap()), bytes, "decoded and written again");
}

/// A pair between two ends on one side of a node is no partner: a Y at M (the branch leaving east beside the way on)
/// pairing two east ends does not make one the other's linked end.
#[test]
fn t4826_linked_ends_are_across_the_node() {
    let (mut a, [_, x, m, y, _]) = chain();
    let (xm, my) = (piece(&a, x, m), piece(&a, m, y));
    assert_eq!(a.add_route(&ends(at_node(&a, m), free(6000.0, 800.0)), &[], 1, false), 0, "{}", a.issues());
    let br = a.route_pieces[0];
    assert!(!convert(&mut a, m), "drawing the branch converted M (T-4913)");
    let (p, q) = (id_of(&a, xm, 0, m), id_of(&a, my, 0, m));
    let r = id_of(&a, br, 0, m);
    let mut conns = a.w.net.conns_at(m).to_vec();
    conns.push((p.min(q), p.max(q)));
    conns.push((q.min(r), q.max(r)));
    a.w.net.set_conns(m, conns);
    let side = |e: u32| a.w.net.node_ports[m as usize].side[a.w.net.node_ports[m as usize].find(e, if a.w.net.edge_a[e as usize] == m { 0 } else { 1 }).unwrap()];
    assert_eq!(side(my), side(br), "the branch and the way on leave on one side");
    let end = |e: u32| e << 1 | (a.w.net.edge_a[e as usize] != m) as u32;
    let partners: Vec<u32> = a.w.net.linked_ends(end(my), 0).iter().map(|x| x.0 >> 1).collect();
    assert!(!partners.is_empty() && partners.iter().all(|&e| e == xm), "only across the node, not the branch: {partners:?}");
}

/// Pieces join past a joint one is drawn the other way round (the second joint's tracks meet end to end, not end to
/// start), by the node's pairs slot to slot, and not past a joint holding a pair between other slots.
#[test]
fn t4826_unjoin_reads_each_joint_by_its_own_ends() {
    let scene = |extra: bool| {
        let mut a = api_rich();
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let x = node_near(&a, 2000.0, 0.0);
        // M to X: drawn the other way, so its end b meets W - X's end b at X
        assert_eq!(a.add_route(&ends(free(4000.0, 0.0), at_node(&a, x)), &[], 2, false), 0, "{}", a.issues());
        let m = node_near(&a, 4000.0, 0.0);
        assert_eq!(a.add_route(&ends(at_node(&a, m), free(6000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let (wx, mx, my) = (piece(&a, node_near(&a, 0.0, 0.0), x), piece(&a, m, x), piece(&a, m, node_near(&a, 6000.0, 0.0)));
        assert!(!convert(&mut a, x) && !convert(&mut a, m), "T-6551: joints already converted on lay");
        if extra {
            // drop one of the two straight pairs at M so only one track connects across: M is no longer a plain
            // slot-for-slot continuation, while still obeying R13/I6
            let mut conns = a.w.net.conns_at(m).to_vec();
            conns.pop();
            a.w.net.set_conns(m, conns);
        }
        (a, wx, mx, my)
    };
    let live = |a: &TrackApi| (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e)).count();
    for (extra, left) in [(false, 1), (true, 2)] {
        let (mut a, wx, ..) = scene(extra);
        let len = a.w.net.edge_len[wx as usize];
        let (ops, _) = a.w.unjoin_near(wx, len / 2.0, 1e9).expect("a joint to join");
        assert_eq!(a.run(Op::Batch(ops)), 0, "{}", a.issues());
        assert_eq!(live(&a), left, "extra pair {extra}");
    }
}

/// The network as a save from before T-4826 holds it: no track end ids, no pairs, every node `Auto`'s
/// (with `Join::Link` single ends onto doubles converted back to legacy `Join::Left`/`Join::Right`).
pub(super) fn as_old_save(a: &mut TrackApi) {
    use crate::track::compile::{WAY_AB, WAY_BA};
    let live: Vec<usize> = (0..a.w.net.edge_count()).filter(|&p| a.w.net.edge_ok(p as u32)).collect();
    let rh = a.w.net.right_hand;
    let mut legacy_joins: Vec<(usize, usize, Join)> = vec![];
    for &p in &live {
        if a.w.net.edge_recs[p].n() != 1 {
            continue;
        }
        for w in 0..2usize {
            if a.w.net.edge_recs[p].recs()[0].join[w] != Join::Link {
                continue;
            }
            let linked = a.w.net.linked_ends((p as u32) << 1 | w as u32, 0);
            if let Some(&(o, slot)) = linked.iter().find(|&&(o, _)| a.w.net.edge_recs[(o >> 1) as usize].n() == 2) {
                let way = a.w.net.slot_ways(o >> 1)[slot];
                let (arrive, leave) = if o & 1 == 1 { (WAY_AB, WAY_BA) } else { (WAY_BA, WAY_AB) };
                let away = (way & arrive != 0) && (way & leave == 0);
                legacy_joins.push((p, w, crate::track::ways::join_for(away, rh)));
            } else {
                legacy_joins.push((p, w, Join::Auto));
            }
        }
    }
    for (p, w, j) in legacy_joins {
        a.w.net.edge_recs[p].recs_mut()[0].join[w] = j;
    }
    for p in live {
        for t in a.w.net.edge_recs[p].recs_mut() {
            t.end = [0; 2];
        }
    }
    for n in 0..a.w.net.node_count() as u32 {
        a.w.net.set_conns(n, vec![]);
    }
    a.w.reload();
}

/// The live piece from node `m` to the node nearest (x, y).
fn piece_to(a: &TrackApi, m: u32, x: f64, y: f64) -> u32 {
    piece(a, m, node_near(a, x, y))
}

/// Straight 4 tracks from (0, 0) east to (3000, 0), one piece.
fn four() -> (TrackApi, u32) {
    let mut a = api();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(3000.0, 0.0)), &[], 4, false), 0, "{}", a.issues());
    let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
    assert_eq!(a.w.net.edge_recs[e as usize].n(), 4);
    (a, e)
}

/// T-4913: a double drawn off the middle of 4 tracks (A B A B from the right) joins the two tracks nearest it on the side
/// it leaves to, one each way, and the halves carry on slot to slot: `Auto` met every track across both ways. An undo gives
/// back the bytes, a save and load keep the moves, and with the double deleted the halves join again.
#[test]
fn t4913_a_double_off_4_tracks_joins_the_two_nearest() {
    // (where it goes, the slots it joins from the left looking east: the one running west, then east)
    for (to_y, [west, east]) in [(700.0, [0usize, 1]), (-700.0, [2, 3])] {
        let (mut a, e) = four();
        assert_eq!(a.set_tracks_way(&[e, e], &[1, 2], &[WAY_AB, WAY_BA]), 0, "{}", a.issues());
        let before = a.save();
        assert_eq!(a.add_route(&ends([2.0, e as f64, 1500.0, 0.0, 0.0], free(2500.0, to_y)), &[], 2, false), 0, "{}", a.issues());
        let j = node_near(&a, 1500.0, 0.0);
        let (w, x, b) = (piece(&a, node_near(&a, 0.0, 0.0), j), piece(&a, j, node_near(&a, 3000.0, 0.0)), piece_to(&a, j, 2500.0, to_y));
        // the double drawn out from the junction runs east on its right track (slot 1)
        let mut want = vec![((w, 1), (x, 1)), ((w, 3), (x, 3)), ((x, 0), (w, 0)), ((x, 2), (w, 2)), ((w, east), (b, 1)), ((b, 0), (w, west))];
        want.sort();
        assert_eq!(moves(&a, j), want, "to y {to_y}");
        let after = a.save();
        let mut c = api_rich();
        assert!(c.load(&after));
        assert_eq!(moves(&c, j), want, "loaded");
        assert_eq!(a.undo(), 0, "{}", a.issues());
        assert_eq!(a.save(), before, "undone to the bytes");
        assert_eq!(a.redo(), 0, "{}", a.issues());
        assert_eq!(moves(&a, j), want, "redone");
        assert_eq!(a.delete_edge(b), 0, "{}", a.issues());
        assert!(a.w.unjoin_near(w, a.w.net.edge_len[w as usize] - 10.0, 100.0).is_some(), "the halves join again");
    }
}

/// T-4913: a single drawn from a double's end carries on the track the pointer picked. Its pairs name both of the double's
/// tracks (the other one its lead, should it run both ways), so its moves follow its way: one way, onto the picked track
/// only, and One way the other way moves it to the other track, as `Auto` did.
#[test]
fn t4913_a_single_from_a_doubles_end_joins_the_picked_track() {
    let mut a = api();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let n = node_near(&a, 2000.0, 0.0);
    let d = piece(&a, node_near(&a, 0.0, 0.0), n);
    // the pointer on the north track (slot 0, running west)
    a.set_route_join(&[2000.0, 3.0, f64::NAN, f64::NAN]);
    assert_eq!(a.add_route(&ends(at_node(&a, n), free(3000.0, 300.0)), &[], 1, false), 0, "{}", a.issues());
    let s = piece_to(&a, n, 3000.0, 300.0);
    let mate = |a: &TrackApi| {
        let id = id_of(a, s, 0, n);
        a.w.net.conns_at(n).iter().filter_map(|&(p, q)| if p == id { Some(q) } else if q == id { Some(p) } else { None }).collect::<Vec<u32>>()
    };
    assert_eq!(mate(&a), vec![id_of(&a, d, 0, n)], "paired with picked track only (no auto-crossover)");
    assert_eq!(moves(&a, n), vec![((s, 0), (d, 0))], "onto the north track only");
    assert_eq!(a.set_edge_oneway(s, 1), 0, "{}", a.issues());
    assert_eq!(moves(&a, n), vec![((d, 1), (s, 0))], "and the south one after One way");
}

/// T-4913: at a junction as a save from before the pairs holds it (no ids, `Auto`: a single joined to one track of a
/// double, and one unjoined meeting both), a double drawn on converts it first, so the moves among its own ends stay.
#[test]
fn t4913_drawing_at_an_old_junction_keeps_its_moves() {
    let mut a = api();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(3000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
    assert_eq!(a.add_route(&ends([2.0, e as f64, 1500.0, 0.0, 0.0], free(2500.0, 700.0)), &[], 1, false), 0, "{}", a.issues());
    let j = node_near(&a, 1500.0, 0.0);
    assert_eq!(a.add_route(&ends(at_node(&a, j), free(2500.0, -700.0)), &[], 1, false), 0, "{}", a.issues());
    let s2 = piece_to(&a, j, 2500.0, -700.0);
    a.w.net.edge_recs[s2 as usize].recs_mut()[0].join[0] = Join::Auto;
    as_old_save(&mut a);
    let old = moves(&a, j);
    // T-6146: `s2` beside the continuing double meets only its own track under Auto (4 moves, not 5).
    assert!(old.iter().filter(|m| m.1 .0 == s2).count() == 1 && old.len() == 4, "{old:?}");
    assert_eq!(a.add_route(&ends(at_node(&a, j), free(500.0, -700.0)), &[], 2, false), 0, "{}", a.issues());
    let b = piece_to(&a, j, 500.0, -700.0);
    let now = moves(&a, j);
    let kept: Vec<_> = now.iter().copied().filter(|m| m.0 .0 != b && m.1 .0 != b).collect();
    assert_eq!(kept, old, "the junction's own moves stay");
    assert!(now.len() > kept.len(), "and the double connects");
}

/// T-4913: a double drawn from a crossover's node (T-3974) joins the half's tracks across, not the crossover's single,
/// which lies on the track it is linked onto (`MeetEnd::onto`). The double leaves west, on the side of the half the
/// single is linked onto, so the single is across from it.
#[test]
fn t4913_a_double_from_a_crossover_node_skips_its_single() {
    let mut a = api();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(4000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let e = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e)).unwrap();
    a.set_route_join(&[1500.0, 2.0, 2500.0, -2.0]);
    assert_eq!(a.add_route(&ends([2.0, e as f64, 1500.0, 2.0, 0.0], [2.0, e as f64, 2500.0, -2.0, 0.0]), &[], 1, false), 0, "{}", a.issues());
    let net = &a.w.net;
    let single = (0..net.edge_count() as u32).find(|&e| net.edge_ok(e) && net.edge_tracks[e as usize] == 1).unwrap();
    let n = node_near(&a, 1500.0, 0.0);
    assert!((0..2).any(|k| a.w.net.end_node(single, k) == n), "the crossover starts at the node near 1500");
    let n2 = node_near(&a, 2500.0, 0.0);
    let east = (0..a.w.net.edge_count() as u32).find(|&p| a.w.net.edge_ok(p) && a.w.net.edge_a[p as usize] == n && a.w.net.edge_b[p as usize] == n2 && a.w.net.edge_tracks[p as usize] == 2).unwrap();
    assert_eq!(a.add_route(&ends(at_node(&a, n), free(500.0, 700.0)), &[], 2, false), 0, "{}", a.issues());
    let b = piece_to(&a, n, 500.0, 700.0);
    let ids = |p: u32| (0..a.w.net.edge_recs[p as usize].n()).map(|s| id_of(&a, p, s as usize, n)).collect::<Vec<u32>>();
    let (mine, theirs, single_id) = (ids(b), ids(east), id_of(&a, single, 0, n));
    let pairs = a.w.net.conns_at(n);
    let with = |x: u32| pairs.iter().filter(move |&&(p, q)| p == x || q == x).map(move |&(p, q)| if p == x { q } else { p });
    assert!(mine.iter().all(|&m| with(m).count() == 1 && with(m).all(|o| theirs.contains(&o))), "each drawn track joins exactly one track of the half east: {pairs:?}");
    let ends = a.w.net.node_ends(n);
    let rank_of = |id: u32| {
        let me = ends.iter().find(|x| x.at.id == id).unwrap();
        ends.iter().filter(|x| x.at.port == me.at.port && x.at.pos < me.at.pos).count()
    };
    for &m in &mine {
        for o in with(m) {
            assert_eq!(rank_of(m), rank_of(o), "drawn double pairs rank to rank with half east: {pairs:?}");
        }
    }
    assert!(!with(single_id).any(|o| mine.contains(&o)), "and not the crossover's single");
    assert!(moves(&a, n).iter().any(|m| m.0 .0 == b || m.1 .0 == b), "and it connects");
}

/// T-6146 (R13, node 623's shape): a double and a linked single leaving a node to the east; drawing a double into
/// that node from the west pairs the two doubles rank to rank and pairs the single with only the one drawn track on
/// its side of the continuing double, with I6 clean.
#[test]
fn t6146_a_double_drawn_past_a_branch_pairs_the_single_once() {
    let mut a = api();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let n = node_near(&a, 2000.0, 0.0);
    assert_eq!(a.add_route(&ends(at_node(&a, n), free(4000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    assert_eq!(a.add_route(&ends(at_node(&a, n), free(4000.0, 600.0)), &[], 1, false), 0, "{}", a.issues());
    let east = piece_to(&a, n, 4000.0, 0.0);
    let single = piece_to(&a, n, 4000.0, 600.0);
    assert_eq!(a.add_route(&ends(at_node(&a, n), free(0.0, -600.0)), &[], 2, false), 0, "{}", a.issues());
    let west = piece_to(&a, n, 0.0, -600.0);
    let ids = |p: u32| (0..a.w.net.edge_recs[p as usize].n()).map(|s| id_of(&a, p, s as usize, n)).collect::<Vec<u32>>();
    let (mine, theirs, single_id) = (ids(west), ids(east), id_of(&a, single, 0, n));
    let pairs = a.w.net.conns_at(n);
    let with = |x: u32| pairs.iter().filter(move |&&(p, q)| p == x || q == x).map(move |&(p, q)| if p == x { q } else { p });
    let ends = a.w.net.node_ends(n);
    let rank_of = |id: u32| {
        let me = ends.iter().find(|x| x.at.id == id).unwrap();
        ends.iter().filter(|x| x.at.port == me.at.port && x.at.pos < me.at.pos).count()
    };
    for &m in &mine {
        let on_east: Vec<u32> = with(m).filter(|o| theirs.contains(o)).collect();
        assert_eq!(on_east.len(), 1, "each drawn track pairs with one track of east: {pairs:?}");
        assert_eq!(rank_of(m), rank_of(on_east[0]), "drawn double pairs rank to rank with east: {pairs:?}");
    }
    let single_on_west: Vec<u32> = with(single_id).filter(|o| mine.contains(o)).collect();
    assert_eq!(single_on_west.len(), 1, "single pairs with exactly one drawn track: {pairs:?}");
    // Independently check real geometry: `single` runs north (+y), so the paired track of `west` must be the north
    // one (looking along `node_heading`, `pos` grows left = `(-sin h, cos h)`, so north is +pos iff `cos h > 0`).
    let north_rank = if a.w.net.node_heading[n as usize].cos() > 0.0 { 1 } else { 0 };
    assert_eq!(rank_of(single_on_west[0]), north_rank, "single pairs with the north drawn track: {pairs:?}");
    assert!(a.w.net.off_track_pairs(n).is_empty(), "I6 clean at junction: {:?}", a.w.net.off_track_pairs(n));
}

/// T-6146 (R13): a 2-port passing-loop end (double meeting single) keeps both pairs while it is a 2-port turnout;
/// drawing a double onward beside the single makes the first double carry on, dropping the single's far-track pair
/// so I6 stays clean and no undeletable lead is drawn.
#[test]
fn t6146_doubling_past_a_passing_loop_end_drops_far_pair() {
    let mut a = api();
    assert_eq!(a.add_route(&ends(free(2000.0, 0.0), free(4000.0, 600.0)), &[], 1, false), 0, "{}", a.issues());
    let n = node_near(&a, 2000.0, 0.0);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), at_node(&a, n)), &[], 2, false), 0, "{}", a.issues());
    let west = piece(&a, node_near(&a, 0.0, 0.0), n);
    let single = piece_to(&a, n, 4000.0, 600.0);
    assert_eq!(a.w.net.joined_ends(single, 0, 0).len(), 2, "precondition: 2-port passing-loop end connects single to both tracks");
    assert!(a.w.net.off_track_pairs(n).is_empty(), "2-port passing-loop end is I6 clean");

    // Double onward east beside the single: `west` now carries on into `east`.
    assert_eq!(a.add_route(&ends(at_node(&a, n), free(4000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let east = piece_to(&a, n, 4000.0, 0.0);
    let single_id = id_of(&a, single, 0, n);
    let west_ids: Vec<u32> = (0..2).map(|s| id_of(&a, west, s, n)).collect();
    let pairs = a.w.net.conns_at(n);
    let kept: Vec<u32> = west_ids.iter().copied().filter(|&w| pairs.contains(&(single_id.min(w), single_id.max(w)))).collect();
    assert_eq!(kept.len(), 1, "far-track pair dropped once west carries on: {pairs:?}");
    let ends = a.w.net.node_ends(n);
    let rank_of = |id: u32| {
        let me = ends.iter().find(|x| x.at.id == id).unwrap();
        ends.iter().filter(|x| x.at.port == me.at.port && x.at.pos < me.at.pos).count()
    };
    let north_rank = if a.w.net.node_heading[n as usize].cos() > 0.0 { 1 } else { 0 };
    assert_eq!(rank_of(kept[0]), north_rank, "kept track is the north track on single's side");
    assert!(a.w.net.off_track_pairs(n).is_empty(), "I6 clean after doubling past loop end: {:?}", a.w.net.off_track_pairs(n));
    let leads: Vec<_> = a.w.net.leads_at(&[west, east, single]).into_iter().filter(|l| l.node == n && (l.piece == single || l.single == single)).collect();
    assert!(leads.is_empty(), "no lead on single at n: {leads:?}");
}


/// T-4674: the live pieces with an end at node `n`.
fn pieces_at(a: &TrackApi, n: u32) -> Vec<u32> {
    let net = &a.w.net;
    (0..net.edge_count() as u32).filter(|&e| net.edge_ok(e) && (net.edge_a[e as usize] == n || net.edge_b[e as usize] == n)).collect()
}

/// T-4674: the ids node `n` pairs track `slot` of piece `p`'s end there with.
fn mates(a: &TrackApi, p: u32, slot: usize, n: u32) -> Vec<u32> {
    let id = id_of(a, p, slot, n);
    a.w.net.conns_at(n).iter().filter_map(|&(x, y)| if x == id { Some(y) } else if y == id { Some(x) } else { None }).collect()
}

/// T-4674 (T-4758 stage G), her end, middle first: a double drawn on from the bare end of 4 tracks with no pointer takes
/// the middle two, each track linked to one; a second double drawn to the same end takes the outer two, the only ones free,
/// so it parts back along its stroke into two singles, each linked onto its own outer track (the far one over the middle
/// double). The 4 tracks take their ways from what joins them, B B A A from the left (stage E). A save and load keep the
/// moves, an undo gives back the bytes, and with the first double deleted its two tracks are free again.
#[test]
fn t4674_a_double_into_the_middle_two_then_the_outer_two() {
    let (mut a, q) = four();
    let end = node_near(&a, 3000.0, 0.0);
    assert_eq!(a.add_route(&ends(at_node(&a, end), free(5000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let d1 = piece_to(&a, end, 5000.0, 0.0);
    assert_eq!(mates(&a, d1, 0, end), vec![id_of(&a, q, 1, end)], "the north track onto the inner north one");
    assert_eq!(mates(&a, d1, 1, end), vec![id_of(&a, q, 2, end)]);
    assert!(mates(&a, q, 0, end).is_empty() && mates(&a, q, 3, end).is_empty(), "the outer two free");
    let before = a.save();
    a.set_route_outer_parting(true);
    assert_eq!(a.add_route(&ends(at_node(&a, end), free(5000.0, 700.0)), &[], 2, false), 0, "{}", a.issues());
    let at_end = pieces_at(&a, end);
    let singles: Vec<u32> = at_end.iter().copied().filter(|&e| a.w.net.edge_recs[e as usize].n() == 1).collect();
    assert_eq!((at_end.len(), singles.len()), (4, 2), "{at_end:?}");
    let p = {
        let e = singles[0] as usize;
        if a.w.net.edge_a[e] == end { a.w.net.edge_b[e] } else { a.w.net.edge_a[e] }
    };
    let net = &a.w.net;
    assert!(singles.iter().all(|&s| net.edge_recs[s as usize].recs()[0].join == [Join::Link; 2]), "linked at both ends");
    assert!(singles.iter().all(|&s| [net.edge_a[s as usize], net.edge_b[s as usize]].contains(&p)), "both from one parting node");
    let d2 = pieces_at(&a, p).into_iter().find(|e| !singles.contains(e)).unwrap();
    assert_eq!(net.edge_recs[d2 as usize].n(), 2);
    let len = net.edge_len[singles[0] as usize];
    assert!(len > 100.0 && len < 400.0, "the parting's S: {len} m");
    // the single onto the north outer track, and the one onto the south outer track, which crosses the middle double
    let onto = |slot: usize| *singles.iter().find(|&&s| mates(&a, s, 0, end) == vec![id_of(&a, q, slot, end)]).unwrap_or_else(|| panic!("slot {slot}"));
    let (north, south) = (onto(0), onto(3));
    let mut want = vec![((q, 2), (d1, 1)), ((d1, 0), (q, 1)), ((q, 3), (south, 0)), ((north, 0), (q, 0))];
    want.sort();
    assert_eq!(moves(&a, end), want);
    assert!(crate::track::capacity::junction_crosses(&a.w.net, end), "T-3969: far single crossing the middle double is a flat crossing");
    assert!(!crate::track::capacity::junction_crosses(&a.w.net, p), "no crossing at the parting node");
    assert_eq!(a.w.net.slot_ways(q), vec![WAY_BA, WAY_BA, WAY_AB, WAY_AB], "B B A A from the left");
    let after = a.save();
    let mut c = api_rich();
    assert!(c.load(&after));
    assert_eq!(moves(&c, end), want, "loaded");
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(a.save(), before, "undone to the bytes");
    assert_eq!(a.redo(), 0, "{}", a.issues());
    assert_eq!(moves(&a, end), want, "redone");
    assert_eq!(a.delete_edge(d1), 0, "{}", a.issues());
    assert_eq!(a.add_route(&ends(at_node(&a, end), free(5000.0, -700.0)), &[], 2, false), 0, "{}", a.issues());
    let d3 = piece_to(&a, end, 5000.0, -700.0);
    let mut got = [mates(&a, d3, 0, end), mates(&a, d3, 1, end)].concat();
    got.sort();
    assert_eq!(got, vec![id_of(&a, q, 1, end), id_of(&a, q, 2, end)], "the middle two free again");
}

/// T-4674: the pointer on the north side of a bare end of 4 tracks picks the two north tracks, side by side, so the double
/// stays one piece, each track drawn where its own meets the node. A single drawn there takes one track, linked to it alone.
#[test]
fn t4674_the_pointer_picks_the_tracks() {
    let (mut a, q) = four();
    assert_eq!(a.set_tracks_way(&[q, q], &[1, 2], &[WAY_AB, WAY_BA]), 0, "{}", a.issues());
    let end = node_near(&a, 3000.0, 0.0);
    a.set_route_join(&[3000.0, 5.0, f64::NAN, f64::NAN]);
    assert_eq!(a.add_route(&ends(at_node(&a, end), free(5000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let d = piece_to(&a, end, 5000.0, 0.0);
    assert_eq!((mates(&a, d, 0, end), mates(&a, d, 1, end)), (vec![id_of(&a, q, 0, end)], vec![id_of(&a, q, 1, end)]));
    let net = &a.w.net;
    let drawn = super::offset_tests::stored_ends(net);
    let mut at: Vec<f32> = net.piece_tracks(d).map(|t| drawn[t.0 as usize][0]).collect();
    at.sort_by(f32::total_cmp);
    assert_eq!(at, vec![2.0, 6.0], "drawn onto the two north tracks");
    let (mut a, q) = four();
    let end = node_near(&a, 3000.0, 0.0);
    a.set_route_join(&[3000.0, -6.5, f64::NAN, f64::NAN]);
    assert_eq!(a.add_route(&ends(at_node(&a, end), free(5000.0, -500.0)), &[], 1, false), 0, "{}", a.issues());
    let s = piece_to(&a, end, 5000.0, -500.0);
    assert_eq!(mates(&a, s, 0, end), vec![id_of(&a, q, 3, end)], "the south track alone");
    assert_eq!(a.w.net.edge_recs[s as usize].recs()[0].join[0], Join::Link);
}

/// T-4674: a double parting where the stroke is too short for the S at 40 km/h is refused, as a spread with no room is.
#[test]
fn t4674_a_parting_with_no_room_is_refused() {
    let (mut a, _) = four();
    let end = node_near(&a, 3000.0, 0.0);
    assert_eq!(a.add_route(&ends(at_node(&a, end), free(5000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let before = a.save();
    a.set_route_outer_parting(true);
    assert_ne!(a.add_route(&ends(at_node(&a, end), free(3050.0, 10.0)), &[], 2, false), 0);
    assert!(a.issues().contains("StrokeTooShort"), "{}", a.issues());
    assert_eq!(a.save(), before);
}

/// T-4674 / T-3969: with the ramp switch on, the second double to the end of 4 tracks lays a flying split: its far
/// single goes over the middle double on a flyover, leaving no flat crossing at the end.
#[test]
fn t4674_the_parting_with_flyovers_on() {
    let (mut a, q) = four();
    let end = node_near(&a, 3000.0, 0.0);
    assert_eq!(a.add_route(&ends(at_node(&a, end), free(5000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    a.set_route_outer_parting(true);
    assert_eq!(a.add_route(&ends(at_node(&a, end), free(5000.0, 700.0)), &[], 2, true), 0, "{}", a.issues());
    assert_eq!(a.route_flyovers_flat(), 0);
    let at_end = pieces_at(&a, end);
    let singles: Vec<u32> = at_end.iter().copied().filter(|&e| a.w.net.edge_recs[e as usize].n() == 1).collect();
    assert_eq!(singles.len(), 2, "{at_end:?}");
    assert!(singles.iter().any(|&e| a.w.net.edge_vert(e).iter().any(|v| v[1] >= LEVEL_H - 0.01)), "far leg ramped up");
    assert!(!crate::track::capacity::junction_crosses(&a.w.net, end), "no flat crossing at the end");
    assert!([0, 3].iter().all(|&s| mates(&a, q, s, end).len() == 1), "each outer track joined once");
    assert_eq!(a.w.net.slot_ways(q), vec![WAY_BA, WAY_BA, WAY_AB, WAY_AB]);
}

/// Whether any two moves at node `n` cross each other (same check `capacity::move_conflicts` runs).
fn has_crossing_move(a: &TrackApi, n: u32) -> bool {
    let nt = a.w.net.node_compiled(n);
    let side = a.w.net.node_ports[n as usize].side;
    let pos_pair = |(i, j): (u8, u8)| {
        let (x, y) = (&nt.ends[i as usize], &nt.ends[j as usize]);
        if side[x.port as usize] == 0 { (x.pos, y.pos) } else { (y.pos, x.pos) }
    };
    let ps: Vec<(f32, f32)> = nt.moves.iter().copied().map(pos_pair).collect();
    ps.iter().enumerate().any(|(i, x)| ps[i + 1..].iter().any(|y| (x.0 - y.0) * (x.1 - y.1) < 0.0))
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
                let (x, y) = (a.w.net.node_x[end as usize], a.w.net.node_y[end as usize]);
                assert_eq!(a.add_station(1, end, x, y, 200, "S".into()), 0, "{}", a.issues());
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

/// T-4994: the preview of a double parting into outer tracks of 4 draws the parted singles and the double half from the
/// same plan, with dots on the picked tracks; a side-by-side pick shifts the double's end onto them; a short-stroke
/// refusal still reports the picked tracks' dots.
#[test]
fn t4994_ghost_shows_parting_and_picked_dots() {
    let (mut a, q) = four();
    assert_eq!(a.set_tracks_way(&[q, q], &[1, 2], &[WAY_AB, WAY_BA]), 0, "{}", a.issues());
    let end = node_near(&a, 3000.0, 0.0);
    // side-by-side pick with pointer north: slots 0 (+6 m) and 1 (+2 m), centre shifted to +4 m at the node
    a.set_route_join(&[3000.0, 5.0, f64::NAN, f64::NAN]);
    let pv = a.preview_route(&ends(at_node(&a, end), free(5000.0, 0.0)), &[], 2, false);
    assert_eq!(pv[0], 1.0, "{}", a.issues());
    let p0 = 5 + 4 * pv[3] as usize;
    let pts = &pv[p0..];
    let speeds = a.preview_render_speeds();
    let lanes = a.preview_render_lanes();
    assert_eq!(speeds.len(), pts.len() / 3 - 1);
    assert_eq!(lanes.len(), speeds.len());
    assert!(!speeds.contains(&-1.0), "side-by-side stays one double");
    assert!((pts[1] - 4.0).abs() < 0.2, "double end shifted to middle of slots 0-1 (+4 m), got {}", pts[1]);
    let mut dots: Vec<f64> = a.preview_dots().chunks_exact(3).map(|d| d[1]).collect();
    dots.sort_by(f64::total_cmp);
    assert_eq!(dots.len(), 2);
    assert!((dots[0] - 2.0).abs() < 0.1 && (dots[1] - 6.0).abs() < 0.1, "dots on slots 0 and 1: {dots:?}");

    // lay the middle double, then preview the second double curving north (parts into two singles onto +6 m and -6 m)
    assert_eq!(a.add_route(&ends(at_node(&a, end), free(5000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    a.set_route_outer_parting(true);
    let pv = a.preview_route(&ends(at_node(&a, end), free(5000.0, 700.0)), &[], 2, false);
    assert_eq!(pv[0], 1.0, "{}", a.issues());
    let p0 = 5 + 4 * pv[3] as usize;
    let pts = &pv[p0..];
    let speeds = a.preview_render_speeds();
    let lanes = a.preview_render_lanes();
    assert_eq!(speeds.len(), pts.len() / 3 - 1);
    assert_eq!(lanes.len(), speeds.len());
    // three polylines separated by two -1.0 breaks: two singles (lane 0) and one double (lane 255)
    let breaks: Vec<usize> = speeds.iter().enumerate().filter_map(|(i, &s)| (s < 0.0).then_some(i)).collect();
    assert_eq!(breaks.len(), 2, "two singles + one double = 2 breaks, got {breaks:?}");
    let mut ranges = vec![];
    let mut from = 0;
    for b in breaks {
        ranges.push(from..b);
        from = b + 1;
    }
    ranges.push(from..speeds.len());
    let singles: Vec<_> = ranges.iter().filter(|r| lanes[(*r).clone()].iter().all(|&l| l == 0)).collect();
    let doubles: Vec<_> = ranges.iter().filter(|r| lanes[(*r).clone()].iter().all(|&l| l == 255)).collect();
    assert_eq!((singles.len(), doubles.len()), (2, 1), "2 single polylines and 1 double");
    let mut at_end_y: Vec<f64> = singles.iter().map(|r| pts[r.start * 3 + 1]).collect();
    at_end_y.sort_by(f64::total_cmp);
    assert!((at_end_y[0] - -6.0).abs() < 0.2 && (at_end_y[1] - 6.0).abs() < 0.2, "singles start on outer tracks: {at_end_y:?}");
    let mut dots: Vec<(f64, f64)> = a.preview_dots().chunks_exact(3).map(|d| (d[1], d[2])).collect();
    dots.sort_by(|x, y| x.0.total_cmp(&y.0));
    assert_eq!(dots.len(), 2);
    assert!((dots[0].0 - -6.0).abs() < 0.1 && (dots[1].0 - 6.0).abs() < 0.1 && dots.iter().all(|d| d.1 == 0.0), "dots on outer tracks at start: {dots:?}");

    // drawing TO the 4-track end reports end = 1 on the dots
    let pv = a.preview_route(&ends(free(5000.0, 700.0), at_node(&a, end)), &[], 2, false);
    assert_eq!(pv[0], 1.0, "{}", a.issues());
    let dots: Vec<f64> = a.preview_dots().chunks_exact(3).map(|d| d[2]).collect();
    assert_eq!(dots, vec![1.0, 1.0], "end_k = 1 when joining at the destination");

    // short stroke refused with StrokeTooShort still reports the picked tracks' dots
    let pv = a.preview_route(&ends(at_node(&a, end), free(3050.0, 10.0)), &[], 2, false);
    assert_eq!(pv[0], 0.0);
    assert!(a.issues().contains("StrokeTooShort"), "{}", a.issues());
    assert_eq!(a.preview_dots().len(), 6, "2 dots still reported on short-stroke refusal");
}

/// T-3969 (the flying split): with the ramp switch on, the outer double drawn after the middle one at a 4-track end
/// flies its crossing track over the middle double on either side and for both running sides, with no flat crossing
/// anywhere, B B A A / A A B B ways by stage E, and save/load + undo/redo intact. Where there is no room for a
/// flyover, it falls back to flat parting (`route_flyovers_flat() == 1`) with the flat crossing counted.
#[test]
fn t3969_flying_split_at_quad_end() {
    for (rh, side) in [(true, 1.0), (true, -1.0), (false, 1.0), (false, -1.0)] {
        let mut a = api_rich_side(rh);
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(3000.0, 0.0)), &[], 4, false), 0, "{}", a.issues());
        let end = node_near(&a, 3000.0, 0.0);
        let q = piece(&a, node_near(&a, 0.0, 0.0), end);
        assert_eq!(a.add_route(&ends(at_node(&a, end), free(5000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let before = a.save();
        a.set_route_outer_parting(true);
        assert_eq!(a.add_route(&ends(at_node(&a, end), free(5000.0, side * 900.0)), &[], 2, true), 0, "{}", a.issues());
        assert_eq!(a.route_flyovers_flat(), 0, "rh {rh}, side {side}");
        let singles: Vec<u32> = pieces_at(&a, end).into_iter().filter(|&e| a.w.net.edge_recs[e as usize].n() == 1).collect();
        assert_eq!(singles.len(), 2, "rh {rh}, side {side}");
        assert!(singles.iter().any(|&e| a.w.net.edge_vert(e).iter().any(|v| v[1] >= LEVEL_H - 0.01)), "rh {rh}, side {side}: ramped");
        let j3 = {
            let e = singles[0] as usize;
            if a.w.net.edge_a[e] == end { a.w.net.edge_b[e] } else { a.w.net.edge_a[e] }
        };
        assert!(!crate::track::capacity::junction_crosses(&a.w.net, end), "rh {rh}, side {side}: no crossing at end");
        assert!(!crate::track::capacity::junction_crosses(&a.w.net, j3), "rh {rh}, side {side}: no crossing at J3");
        let (left_w, right_w) = if rh { (WAY_BA, WAY_AB) } else { (WAY_AB, WAY_BA) };
        assert_eq!(a.w.net.slot_ways(q), vec![left_w, left_w, right_w, right_w], "rh {rh}, side {side}: grouped ways");
        let want = moves(&a, end);
        let after = a.save();
        let mut c = api_rich();
        assert!(c.load(&after));
        assert_eq!(moves(&c, end), want, "rh {rh}, side {side}: loaded");
        assert!(!crate::track::capacity::junction_crosses(&c.w.net, end), "rh {rh}, side {side}: loaded clean");
        assert_eq!(a.undo(), 0, "{}", a.issues());
        assert_eq!(a.save(), before, "rh {rh}, side {side}: undone");
        assert_eq!(a.redo(), 0, "{}", a.issues());
        assert_eq!(moves(&a, end), want, "rh {rh}, side {side}: redone");
    }
    // No room for a flyover (stroke too short for ramps): falls back to flat parting with the flat crossing counted
    let (mut a, _) = four();
    let end = node_near(&a, 3000.0, 0.0);
    assert_eq!(a.add_route(&ends(at_node(&a, end), free(5000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    a.set_route_outer_parting(true);
    assert_eq!(a.add_route(&ends(at_node(&a, end), free(3350.0, 120.0)), &[], 2, true), 0, "{}", a.issues());
    assert_eq!(a.route_flyovers_flat(), 1, "reported as flat fallback");
    assert!(crate::track::capacity::junction_crosses(&a.w.net, end), "flat fallback counts as a flat crossing");
}

/// T-5246 (superseding T-3969's mid-way 4-track auto-flyover): a double branching mid-way off a 4-track A A B B piece
/// stays flat even with the ramp switch on (automatic flyovers trigger only for 2-track from 2-track branches).
#[test]
fn t3969_branch_off_aabb_quad_flies_over() {
    for (rh, side) in [(true, 1.0), (true, -1.0), (false, 1.0), (false, -1.0)] {
        let mut a = api_rich_side(rh);
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(6000.0, 0.0)), &[], 4, false), 0, "{}", a.issues());
        let q = piece(&a, node_near(&a, 0.0, 0.0), node_near(&a, 6000.0, 0.0));
        // Set A A B B (flip slots 1 and 2)
        let (left_w, right_w) = if rh { (WAY_BA, WAY_AB) } else { (WAY_AB, WAY_BA) };
        assert_eq!(a.set_tracks_way(&[q, q], &[1, 2], &[left_w, right_w]), 0, "{}", a.issues());
        a.set_route_ramp(true);
        assert_eq!(a.add_route(&ends([2.0, q as f64, 1000.0, 0.0, 0.0], free(3500.0, side * 1500.0)), &[], 2, true), 0, "{}", a.issues());
        a.set_route_ramp(false);
        assert_eq!(a.route_flyovers_flat(), 0, "rh {rh}, side {side}");
        let j = node_near(&a, 1000.0, 0.0);
        let singles: Vec<u32> = pieces_at(&a, j).into_iter().filter(|&e| a.w.net.edge_recs[e as usize].n() == 1).collect();
        assert!(singles.is_empty(), "rh {rh}, side {side}: no auto-flyover off 4-track main: {singles:?}");
    }
}

/// T-3969 (03-tools' A A B B end rule): on a 4-track end whose ways pair 0-3 and 1-2 (A A B B), a double with the
/// pointer on a side band takes the outer pair (0, 3) and on the middle band takes the inner pair (1, 2).
#[test]
fn t3969_aabb_end_pointer_on_side_takes_outer_pair() {
    let make_aabb = || {
        let (mut a, q) = four();
        assert_eq!(a.set_tracks_way(&[q, q], &[1, 2], &[WAY_BA, WAY_AB]), 0, "{}", a.issues());
        let end = node_near(&a, 3000.0, 0.0);
        (a, q, end)
    };
    // Pointer on north side band (+5.5 m): picks outer pair (0, 3) when outer-pair parting is opted in
    let (mut a, q, end) = make_aabb();
    a.set_route_outer_parting(true);
    a.set_route_join(&[3000.0, 5.5, f64::NAN, f64::NAN]);
    assert_eq!(a.add_route(&ends(at_node(&a, end), free(5000.0, 700.0)), &[], 2, false), 0, "{}", a.issues());
    assert_eq!(mates(&a, q, 0, end).len(), 1, "north outer track joined");
    assert_eq!(mates(&a, q, 3, end).len(), 1, "south outer track joined");
    assert!(mates(&a, q, 1, end).is_empty() && mates(&a, q, 2, end).is_empty(), "inner pair still free");
    assert!(!crate::track::capacity::junction_crosses(&a.w.net, end), "no crossing with nothing between");
    // Pointer on middle band (+2.5 m, off-centre but inside the middle band): picks inner pair (1, 2), never (0, 1)
    let (mut a, q, end) = make_aabb();
    a.set_route_outer_parting(true);
    a.set_route_join(&[3000.0, 2.5, f64::NAN, f64::NAN]);
    assert_eq!(a.add_route(&ends(at_node(&a, end), free(5000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let d = piece_to(&a, end, 5000.0, 0.0);
    assert_eq!((mates(&a, d, 0, end), mates(&a, d, 1, end)), (vec![id_of(&a, q, 1, end)], vec![id_of(&a, q, 2, end)]));
}

/// T-5255: outer-pair parting is gated off by default; hovering/clicking adjacent tracks of a 4-track AABB end
/// (both 4 m and 16 m spacing) locks those exact adjacent tracks with 2 preview dots and never parts/pinches onto (0, 3).
#[test]
fn t5255_quad_adjacent_double_locks_pair_and_gates_outer_parting() {
    for pitch in [4.0, 16.0] {
        for (s0, s1) in [(0usize, 1usize), (1, 2), (2, 3)] {
            let mut a = api();
            a.set_track_spacing(pitch);
            assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(3000.0, 0.0)), &[], 4, false), 0, "{}", a.issues());
            let end = node_near(&a, 3000.0, 0.0);
            let q = piece(&a, node_near(&a, 0.0, 0.0), end);
            // Set AABB ways (previously triggered outer-pair override)
            assert_eq!(a.set_tracks_way(&[q, q], &[1, 2], &[WAY_BA, WAY_AB]), 0, "{}", a.issues());
            let len = a.w.net.edge_len[q as usize];
            // Drag sharply south even when picking north pair (0, 1) to verify explicit lock beats lean
            a.set_route_pick(&[q as f64, s0 as f64, len, s1 as f64, -1.0, -1.0, f64::NAN, -1.0]);
            let pv = a.preview_route(&ends(at_node(&a, end), free(5000.0, -700.0)), &[], 2, false);
            assert_eq!(pv[0], 1.0, "pitch {pitch}, slots ({s0},{s1}): {}", a.issues());
            assert_eq!(a.preview_dots().len(), 6, "2 yellow dots on chosen adjacent tracks");
            a.set_route_pick(&[q as f64, s0 as f64, len, s1 as f64, -1.0, -1.0, f64::NAN, -1.0]);
            assert_eq!(a.add_route(&ends(at_node(&a, end), free(5000.0, -700.0)), &[], 2, false), 0, "{}", a.issues());
            let singles: Vec<u32> = pieces_at(&a, end).into_iter().filter(|&e| a.w.net.edge_recs[e as usize].n() == 1).collect();
            assert!(singles.is_empty(), "pitch {pitch}, slots ({s0},{s1}): no parting singles");
            let d = piece_to(&a, end, 5000.0, -700.0);
            assert_eq!(
                (mates(&a, d, 0, end), mates(&a, d, 1, end)),
                (vec![id_of(&a, q, s0, end)], vec![id_of(&a, q, s1, end)]),
                "pitch {pitch}: locked exact adjacent pair ({s0}, {s1})"
            );
        }
    }
    // Even with middle tracks (1, 2) already connected, default (outer-pair parting off) never parts onto (0, 3)
    let (mut a, _) = four();
    let end = node_near(&a, 3000.0, 0.0);
    assert_eq!(a.add_route(&ends(at_node(&a, end), free(5000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    assert_eq!(a.add_route(&ends(at_node(&a, end), free(5000.0, 700.0)), &[], 2, false), 0, "{}", a.issues());
    let singles: Vec<u32> = pieces_at(&a, end).into_iter().filter(|&e| a.w.net.edge_recs[e as usize].n() == 1).collect();
    assert!(singles.is_empty(), "no outer-pair parting singles when gated off by default");
}

/// T-5255: when outer-pair parting is opted in and fails on a sloped segment, report the ramp/slope issue
/// (`SplitRamp` / `RampTooShort`) instead of swallowing it as `StrokeTooShort`.
#[test]
fn t5255_parting_slope_refusal_is_not_stroke_too_short() {
    let (mut a, _) = four();
    let end = node_near(&a, 3000.0, 0.0);
    assert_eq!(a.add_route(&ends(at_node(&a, end), free(5000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    a.set_route_outer_parting(true);
    // Flat short segment -> S-curve refusal (`StrokeTooShort`)
    assert_ne!(a.add_route(&ends(at_node(&a, end), free(3050.0, 10.0)), &[], 2, false), 0);
    assert!(a.issue_kinds().contains("StrokeTooShort"), "flat short: {}", a.issue_kinds());
    // Sloped segment whose parting split falls on the ramp -> slope refusal (`SplitRamp`), not `StrokeTooShort`
    let sloped_end = [0.0, 0.0, 3400.0, 20.0, 1.0];
    assert_ne!(a.add_route(&ends(at_node(&a, end), sloped_end), &[], 2, false), 0);
    let kinds = a.issue_kinds();
    assert!(kinds.contains("SplitRamp") || kinds.contains("RampTooShort"), "sloped refusal: {kinds}");
    assert!(!kinds.contains("StrokeTooShort"), "sloped refusal must not report StrokeTooShort: {kinds}");
}

/// T-4860: snapping a 4th leg into a Y junction (making a 4-port tangent X) pairs it with every port across,
/// supporting both single-track double-reversal X switchbacks (with a bare headshunt) and double-track X junctions.
#[test]
fn t4860_x_junction_connects_fourth_leg_to_both_across() {
    // 1. Single-track tangent X: A (west) -- J -- B (east), branch J -- S (NE, side 1), 4th leg C -- J (SW, side 0).
    let mut a = api();
    a.set_auto_crossovers(false);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(4000.0, 0.0)), &[], 1, false), 0, "{}", a.issues());
    let main_e = piece(&a, node_near(&a, 0.0, 0.0), node_near(&a, 4000.0, 0.0));
    // Branch S northeast from x=2000 (creates Y junction J)
    assert_eq!(a.add_route(&ends([2.0, main_e as f64, 2000.0, 0.0, 0.0], free(3200.0, 600.0)), &[], 1, false), 0, "{}", a.issues());
    let j = node_near(&a, 2000.0, 0.0);
    assert_eq!(a.w.net.node_ports[j as usize].n, 3);
    // 4th leg C (bare headshunt, shorter than A) snapping to J from southwest (side 0, alongside A)
    assert_eq!(a.add_route(&ends(free(1200.0, -200.0), at_node(&a, j)), &[], 1, false), 0, "{}", a.issues());
    assert_eq!(a.w.net.node_ports[j as usize].n, 4);
    let eb = piece_to(&a, j, 4000.0, 0.0);
    let es = piece_to(&a, j, 3200.0, 600.0);
    let nc = node_near(&a, 1200.0, -200.0);
    let ec = piece(&a, nc, j);
    let cm = mates(&a, ec, 0, j);
    assert!(cm.contains(&id_of(&a, eb, 0, j)), "C connects to B across J: {cm:?}");
    assert!(cm.contains(&id_of(&a, es, 0, j)), "C connects to S across J: {cm:?}");
    assert!(crate::track::capacity::junction_crosses(&a.w.net, j), "X junction counts flat crossing");

    // Double-reversal X switchback: A -> S [reverse] -> C (bare headshunt) [reverse] -> B
    let na = node_near(&a, 0.0, 0.0);
    let nb = node_near(&a, 4000.0, 0.0);
    let ns = node_near(&a, 3200.0, 600.0);
    assert_eq!(a.add_station(1, na, 0.0, 0.0, 120, "A".into()), 0, "{}", a.issues());
    assert_eq!(a.add_station(1, nb, 0.0, 0.0, 120, "B".into()), 0, "{}", a.issues());
    // T-5049: single-track switchback stub station S uses 1 platform (two-way single track, no 1-way passing loop)
    a.set_station_one(&[3200.0, 600.0]);
    assert_eq!(a.add_station(1, ns, 0.0, 0.0, 120, "S".into()), 0, "{}", a.issues());
    a.set_station_one(&[]);
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[na, nb], 4, 2, 0, 30.0, 180.0, 0, 0, "X".into()), 0, "{}", a.issues());
    assert_eq!(a.set_line_exact(l, true), 0, "{}", a.issues());
    assert_eq!(a.set_stops(l, &[na, ns, nb]), 0, "{}", a.issues());
    assert!(!a.line_broken(l));
    let revs: Vec<u32> = a.w.net.path_reversals(a.w.net.line_path(l)).into_iter().map(|k| a.w.net.path_nodes(a.w.net.line_path(l)[k]).0).collect();
    assert_eq!(revs, vec![ns, nc], "reverses at stub station S then bare headshunt C");

    // 2. Double-track tangent X: 4th leg C connects both of its tracks to both B and S across J.
    let mut a = api();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(4000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let main_e = piece(&a, node_near(&a, 0.0, 0.0), node_near(&a, 4000.0, 0.0));
    assert_eq!(a.add_route(&ends([2.0, main_e as f64, 2000.0, 0.0, 0.0], free(3200.0, 600.0)), &[], 2, false), 0, "{}", a.issues());
    let j = node_near(&a, 2000.0, 0.0);
    assert_eq!(a.add_route(&ends(free(800.0, -600.0), at_node(&a, j)), &[], 2, false), 0, "{}", a.issues());
    assert_eq!(a.w.net.node_ports[j as usize].n, 4);
    let eb = piece_to(&a, j, 4000.0, 0.0);
    let es = piece_to(&a, j, 3200.0, 600.0);
    let ec = piece(&a, node_near(&a, 800.0, -600.0), j);
    let c_all: Vec<u32> = [0, 1].into_iter().flat_map(|s| mates(&a, ec, s, j)).collect();
    assert!(c_all.contains(&id_of(&a, eb, 0, j)) && c_all.contains(&id_of(&a, eb, 1, j)), "double C connects to both tracks of B: {c_all:?}");
    assert!(c_all.contains(&id_of(&a, es, 0, j)) && c_all.contains(&id_of(&a, es, 1, j)), "double C connects to both tracks of S: {c_all:?}");
}

/// T-4914: a double-on-double flyover keeps the pairs on both single-track legs at the converted junction `j`,
/// keeping their `Left`/`Right` joins and leaving no end falling back to `Auto`.
#[test]
fn t4914_flyover_on_double_keeps_end_ids_and_pairs() {
    let mut a = api();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(4000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let main = piece(&a, node_near(&a, 0.0, 0.0), node_near(&a, 4000.0, 0.0));
    let before = a.save();
    assert_eq!(a.add_route(&ends([2.0, main as f64, 1500.0, 0.0, 0.0], free(3500.0, 800.0)), &[], 2, true), 0, "{}", a.issues());
    assert_eq!(a.route_flyovers_flat(), 0, "flyover laid");
    let j = node_near(&a, 1500.0, 0.0);
    let ends_j = a.w.net.node_ends(j);
    let singles: Vec<u32> = pieces_at(&a, j).into_iter().filter(|&e| a.w.net.edge_recs[e as usize].n() == 1).collect();
    assert_eq!(singles.len(), 2, "two flyover legs at j: {singles:?}");
    let back = piece(&a, node_near(&a, 0.0, 0.0), j);
    let back_ids = [id_of(&a, back, 0, j), id_of(&a, back, 1, j)];
    let live_ids: Vec<u32> = ends_j.iter().map(|e| e.at.id).collect();
    for &(x, y) in a.w.net.conns_at(j) {
        assert!(live_ids.contains(&x) && live_ids.contains(&y), "no stale pairs at j: ({x}, {y})");
    }
    for &s in &singles {
        let w = usize::from(a.w.net.edge_a[s as usize] != j);
        let jn = a.w.net.edge_recs[s as usize].recs()[0].join[w];
        assert_eq!(jn, Join::Link, "flyover legs link track-to-track, got {jn:?}");
        let ms = mates(&a, s, 0, j);
        assert_eq!(ms.len(), 1, "each leg paired with its one matching track: {ms:?}");
        assert!(back_ids.contains(&ms[0]), "paired with back: {ms:?}");
    }
    assert!(!crate::track::capacity::junction_crosses(&a.w.net, j), "no flat crossing at j");
    let want = moves(&a, j);
    let after = a.save();
    let mut c = api_rich();
    assert!(c.load(&after));
    assert_eq!(moves(&c, j), want, "loaded");
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(a.save(), before, "undone to bytes");
    assert_eq!(a.redo(), 0, "{}", a.issues());
    assert_eq!(moves(&a, j), want, "redone");
}

/// T-4914: rebuilding a branch off 4 tracks between double and single, in the blueprint (undoable) and constructed,
/// keeps its pairs at the converted junction: it stays paired with only the tracks it joined (a double's two, the north
/// pair; a single's one, w slot 0 under T-5121) instead of falling back to `Auto` (all 4 tracks). Two converted singles
/// at a plain joint rebuilt to double pair slot-to-slot and stay joinable.
#[test]
fn t4914_rebuild_keeps_converted_pairs() {
    for (from, to) in [(2u8, 1u8), (1, 2)] {
        let (mut a, e) = four();
        if from == 2 {
            assert_eq!(a.set_tracks_way(&[e, e], &[1, 2], &[WAY_AB, WAY_BA]), 0, "{}", a.issues());
        }
        assert_eq!(a.add_route(&ends([2.0, e as f64, 1500.0, 0.0, 0.0], free(2500.0, 700.0)), &[], from, false), 0, "{}", a.issues());
        let j = node_near(&a, 1500.0, 0.0);
        let w = piece(&a, node_near(&a, 0.0, 0.0), j);
        let b = piece_to(&a, j, 2500.0, 700.0);
        let w0 = id_of(&a, w, 0, j);
        // T-6146 / T-6150: a branch beside a continuing 4-track piece keeps 1-to-1 pairs (`w0` on slot 0, none on a
        // widened slot 1 that has no second stored mate, no hidden merge).
        let check = |a: &TrackApi, what: &str| {
            assert_eq!(a.w.net.edge_recs[b as usize].n(), to, "{what}");
            for slot in 0..to as usize {
                let mut got = mates(a, b, slot, j);
                got.sort();
                let want_mates = if slot == 0 { vec![w0] } else { vec![] };
                assert_eq!(got, want_mates, "{what}: slot {slot} keeps the converted pairs, not all 4");
            }
        };
        let before = a.save();
        assert_eq!(a.set_edges_tracks(&[b], to), 0, "{}", a.issues());
        check(&a, &format!("{from} to {to} in the blueprint"));
        assert_eq!(a.undo(), 0, "{}", a.issues());
        assert_eq!(a.save(), before, "undone to bytes");
        let all_edges: Vec<u32> = (0..a.w.net.edge_count() as u32).filter(|&p| a.w.net.edge_ok(p)).collect();
        assert_eq!(a.construct(&all_edges, &[]), 0, "{}", a.issues());
        assert_eq!(a.rebuild_parts(&[b], &[], &[], 99.0, 0, to as i32), 0, "{}", a.issues());
        check(&a, &format!("{from} to {to} rebuilt"));
        let b_moves: Vec<_> = moves(&a, j).into_iter().filter(|m| m.0 .0 == b || m.1 .0 == b).collect();
        let want_moves = vec![((b, 0), (w, 0))];
        assert_eq!(b_moves, want_moves, "{from} to {to}: moves only onto the paired tracks");
        let mut c = api_rich();
        assert!(c.load(&a.save()));
        assert_eq!(moves(&c, j), moves(&a, j), "loaded");
    }

    // Two converted singles at a plain joint rebuilt to double together pair slot-to-slot and stay joinable.
    let mut a = api();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 1, false), 0, "{}", a.issues());
    let m = node_near(&a, 2000.0, 0.0);
    assert_eq!(a.add_route(&ends(at_node(&a, m), free(4000.0, 0.0)), &[], 1, false), 0, "{}", a.issues());
    let (p1, p2) = (piece(&a, node_near(&a, 0.0, 0.0), m), piece(&a, m, node_near(&a, 4000.0, 0.0)));
    assert!(!convert(&mut a, m), "T-6551: joint already converted on lay");
    assert_eq!(a.construct(&[p1, p2], &[]), 0, "{}", a.issues());
    assert_eq!(a.rebuild_parts(&[p1, p2], &[], &[], 99.0, 0, 2), 0, "{}", a.issues());
    assert_eq!(mates(&a, p1, 0, m), vec![id_of(&a, p2, 0, m)]);
    assert_eq!(mates(&a, p1, 1, m), vec![id_of(&a, p2, 1, m)]);
    assert!(a.w.unjoin_near(p1, a.w.net.edge_len[p1 as usize] - 10.0, 100.0).is_some(), "slot-to-slot joint stays joinable");
}

/// T-4914: One way moving a single's join to the other track of a double (or partner track of 4 tracks) moves that
/// end's pair too; a `Join::Link` end stays linked to its picked track.
#[test]
fn t4914_oneway_moves_single_pair_at_converted_junction() {
    // 1. Single paired with only one track (slot 0, westbound) of a double: One way eastbound moves its pair to slot 1.
    let mut a = api();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let n = node_near(&a, 2000.0, 0.0);
    let d = piece(&a, node_near(&a, 0.0, 0.0), n);
    a.set_route_join(&[2000.0, 3.0, f64::NAN, f64::NAN]);
    assert_eq!(a.add_route(&ends(at_node(&a, n), free(3000.0, 300.0)), &[], 1, false), 0, "{}", a.issues());
    let s = piece_to(&a, n, 3000.0, 300.0);
    let (sid, d0, d1) = (id_of(&a, s, 0, n), id_of(&a, d, 0, n), id_of(&a, d, 1, n));
    assert_eq!(a.run(Op::Conns { node: n, conns: vec![(sid.min(d0), sid.max(d0))] }), 0, "{}", a.issues());
    assert_eq!(moves(&a, n), vec![((s, 0), (d, 0))]);
    let before = a.save();
    assert_eq!(a.set_edge_oneway(s, 1), 0, "{}", a.issues());
    assert_eq!(mates(&a, s, 0, n), vec![d1], "pair moved from d0 to d1");
    assert_eq!(moves(&a, n), vec![((d, 1), (s, 0))], "eastbound move onto s");
    assert_eq!(a.undo(), 0, "{}", a.issues());
    assert_eq!(a.save(), before, "undo restores old pair");

    // 2. T-6146 (R12, R13): beside a 4-track piece that carries on, an unlinked single stays on its drawn track when set one way.
    let (mut a, q) = four();
    assert_eq!(a.set_tracks_way(&[q, q], &[1, 2], &[WAY_AB, WAY_BA]), 0, "{}", a.issues());
    assert_eq!(a.add_route(&ends([2.0, q as f64, 1500.0, 0.0, 0.0], free(2500.0, 700.0)), &[], 1, false), 0, "{}", a.issues());
    let j = node_near(&a, 1500.0, 0.0);
    let w = piece(&a, node_near(&a, 0.0, 0.0), j);
    let s = piece_to(&a, j, 2500.0, 700.0);
    let (sid, w0) = (id_of(&a, s, 0, j), id_of(&a, w, 0, j));
    let mut sd = a.w.net.edge_data(s).unwrap();
    let sw = (sd.b == j) as usize;
    sd.tracks.set_join(sw, Join::Auto);
    let mut conns: Vec<(u32, u32)> = a.w.net.conns_at(j).iter().copied().filter(|&(x, y)| x != sid && y != sid).collect();
    conns.push((sid.min(w0), sid.max(w0)));
    assert_eq!(a.run(Op::Batch(vec![lay_piece(&a.w.net, s, sd), Op::Conns { node: j, conns }])), 0, "{}", a.issues());
    assert_eq!(a.set_edge_oneway(s, 1), 0, "{}", a.issues());
    assert_eq!(mates(&a, s, 0, j), vec![w0], "unlinked single beside continuing 4-track piece stays on w0");
    assert_eq!(a.w.net.end_join(s << 1 | sw as u32), Join::Auto, "join stays Auto");

    // 3. T-5219 (G3): A `Join::Link` single connected to an unlinked 4-track piece re-pairs to its partner when
    // One way reverses it (matching 2-track pieces); when the 4-track end itself is explicitly linked, it stays pinned.
    let (mut a, q) = four();
    assert_eq!(a.set_tracks_way(&[q, q], &[1, 2], &[WAY_AB, WAY_BA]), 0, "{}", a.issues());
    let end = node_near(&a, 3000.0, 0.0);
    a.set_route_join(&[3000.0, -6.5, f64::NAN, f64::NAN]);
    assert_eq!(a.add_route(&ends(at_node(&a, end), free(5000.0, -500.0)), &[], 1, false), 0, "{}", a.issues());
    let s = piece_to(&a, end, 5000.0, -500.0);
    assert_eq!(a.w.net.edge_recs[s as usize].recs()[0].join[0], Join::Link);
    let (q2, q3) = (id_of(&a, q, 2, end), id_of(&a, q, 3, end));
    assert_eq!(mates(&a, s, 0, end), vec![q3]);
    assert_eq!(a.set_edge_oneway(s, 2), 0, "{}", a.issues());
    assert_eq!(mates(&a, s, 0, end), vec![q2], "linked single on unlinked 4-track end re-pairs to partner slot 2");
    assert_eq!(a.undo(), 0, "{}", a.issues());
    // Pin q's slot 3 end as Join::Link -> reversing keeps its pair
    let mut qd = a.w.net.edge_data(q).unwrap();
    qd.tracks.recs_mut()[3].join[1] = Join::Link;
    assert_eq!(a.run(lay_piece(&a.w.net, q, qd)), 0, "{}", a.issues());
    assert_eq!(a.set_edge_oneway(s, 2), 0, "{}", a.issues());
    assert_eq!(mates(&a, s, 0, end), vec![q3], "mutually linked 4-track end keeps its pair");
}

/// T-5169: `track_on` traces each track individually across a node via saved track-to-track links:
/// - a branch on slot 0 stops slot 0 in both directions (mutual 1-to-1) while slots 1..3 carry straight through;
/// - mixed track counts (4-track narrowing to 2-track, or splitting cleanly into two 2-track pieces) carry each
///   linked track onto its unique partner, and dead-ended tracks report `has_track_partner == false`;
/// - a node station stops `track_on` while `track_partner` still reads the continuing track;
/// - a crossover stops `track_on` only on the turnout track while `track_on_past_crossover` passes straight through.
#[test]
fn t5169_track_on_traces_each_track_via_saved_links() {
    // 1. 4-track with a single-track branch on slot 0 at x = 1500
    let (mut a, q) = four();
    a.set_route_join(&[1500.0, 6.5, f64::NAN, f64::NAN]);
    assert_eq!(a.add_route(&ends([2.0, q as f64, 1500.0, 0.0, 0.0], free(2500.0, 700.0)), &[], 1, false), 0, "{}", a.issues());
    let j = node_near(&a, 1500.0, 0.0);
    let w = piece(&a, node_near(&a, 0.0, 0.0), j);
    let e = piece(&a, j, node_near(&a, 3000.0, 0.0));
    let (ww, ew) = ((a.w.net.edge_b[w as usize] == j) as usize, (a.w.net.edge_b[e as usize] == j) as usize);
    let net = &a.w.net;
    assert_eq!(net.track_on(w, ww, 0), None, "slot 0 stops at branch turnout (facing)");
    assert_eq!(net.track_on(e, ew, 0), None, "slot 0 stops at branch turnout (trailing, mutual 1-to-1)");
    assert!(net.has_track_partner(w, ww, 0) && net.has_track_partner(e, ew, 0), "turnout is not a loose end");
    for s in 1..4 {
        let (oe, ow, os) = net.track_on(w, ww, s).unwrap_or_else(|| panic!("slot {s} carries on past branch on slot 0"));
        assert_eq!((oe, ow), (e, ew));
        assert_eq!(net.track_on(e, ew, os), Some((w, ww, s)), "slot {s} symmetric");
    }

    // 2. 4-track narrowing to 2-track (slots 0-1 linked, slots 2-3 dead-end) and then splitting into two 2-track pieces
    let (mut b, q4) = four();
    assert_eq!(b.set_tracks_way(&[q4, q4], &[1, 2], &[WAY_AB, WAY_BA]), 0, "{}", b.issues());
    let end = node_near(&b, 3000.0, 0.0);
    b.set_route_join(&[3000.0, 4.0, f64::NAN, f64::NAN]);
    assert_eq!(b.add_route(&ends(at_node(&b, end), free(5000.0, 0.0)), &[], 2, false), 0, "{}", b.issues());
    let d1 = piece_to(&b, end, 5000.0, 0.0);
    let q4w = (b.w.net.edge_b[q4 as usize] == end) as usize;
    let d1w = (b.w.net.edge_b[d1 as usize] == end) as usize;
    {
        let net = &b.w.net;
        for s in 0..2 {
            let (oe, ow, os) = net.track_on(q4, q4w, s).unwrap_or_else(|| panic!("slot {s} continues into 2-track"));
            assert_eq!((oe, ow), (d1, d1w));
            assert_eq!(net.track_on(d1, d1w, os), Some((q4, q4w, s)));
        }
        for s in 2..4 {
            assert_eq!(net.track_on(q4, q4w, s), None, "dead-ended slot {s} stops");
            assert!(!net.has_track_partner(q4, q4w, s), "dead-ended slot {s} has no partner");
        }
    }
    // Add a second 2-track piece on slots 2-3: now all 4 tracks carry cleanly onto their respective double
    b.set_route_join(&[3000.0, -4.0, f64::NAN, f64::NAN]);
    assert_eq!(b.add_route(&ends(at_node(&b, end), free(5000.0, -600.0)), &[], 2, false), 0, "{}", b.issues());
    let d2 = piece_to(&b, end, 5000.0, -600.0);
    let d2w = (b.w.net.edge_b[d2 as usize] == end) as usize;
    {
        let net = &b.w.net;
        for s in 0..2 {
            assert_eq!(net.track_on(q4, q4w, s).map(|x| (x.0, x.1)), Some((d1, d1w)));
        }
        for s in 2..4 {
            assert_eq!(net.track_on(q4, q4w, s).map(|x| (x.0, x.1)), Some((d2, d2w)));
        }
    }

    // 3. Node station stops `track_on` but `track_partner` still finds the continuing track across it
    let mut c = api();
    assert_eq!(c.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 2, false), 0, "{}", c.issues());
    let m = node_near(&c, 2000.0, 0.0);
    assert_eq!(c.add_route(&ends(at_node(&c, m), free(4000.0, 0.0)), &[], 2, false), 0, "{}", c.issues());
    let (p1, p2) = (piece(&c, node_near(&c, 0.0, 0.0), m), piece(&c, m, node_near(&c, 4000.0, 0.0)));
    assert_eq!(c.add_station(1, m, 2000.0, 0.0, 120, "M".into()), 0, "{}", c.issues());
    let p1w = (c.w.net.edge_b[p1 as usize] == m) as usize;
    let p2w = (c.w.net.edge_b[p2 as usize] == m) as usize;
    assert_eq!(c.w.net.track_on(p1, p1w, 0), None, "node station stops track_on");
    assert_eq!(c.w.net.track_partner(p1, p1w, 0).map(|x| (x.0, x.1)), Some((p2, p2w)), "track_partner steps across node station");

    // 4. Crossover on slots 0-1 of a 4-track piece: `track_on` stops on slot 0 at its turnout node while slots 1..3
    // continue, and `track_on_past_crossover` steps straight through on all 4 slots.
    let (mut d, q4) = four();
    d.set_route_join(&[1400.0, 6.0, 1600.0, 2.0]);
    assert_eq!(d.add_route(&ends([2.0, q4 as f64, 1400.0, 6.0, 0.0], [2.0, q4 as f64, 1600.0, 2.0, 0.0]), &[], 1, false), 0, "{}", d.issues());
    let n1 = node_near(&d, 1400.0, 0.0);
    let n2 = node_near(&d, 1600.0, 0.0);
    let left = piece(&d, node_near(&d, 0.0, 0.0), n1);
    let mid = piece(&d, n1, n2);
    let lw = (d.w.net.edge_b[left as usize] == n1) as usize;
    let mw = (d.w.net.edge_b[mid as usize] == n1) as usize;
    let net = &d.w.net;
    assert_eq!(net.track_on(left, lw, 0), None, "crossover turnout stops slot 0 at n1");
    for s in 1..4 {
        assert_eq!(net.track_on(left, lw, s).map(|x| (x.0, x.1)), Some((mid, mw)), "slot {s} carries through n1");
    }
    for s in 0..4 {
        assert_eq!(net.track_on_past_crossover(left, lw, s).map(|x| (x.0, x.1)), Some((mid, mw)), "slot {s} passes crossover node");
    }
}

/// T-5186: bare drawn 4-track bundles default to W,W,E,E (same-direction local/express pairs); merging two double
/// tracks into a quad track preserves the incoming tracks' directions (side-by-side -> W,E,W,E; inner+outer -> W,W,E,E).
#[test]
fn t5186_bare_quad_defaults_wwee_and_double_merges_preserve_directions() {
    for rh in [true, false] {
        let (left_w, right_w) = if rh { (WAY_BA, WAY_AB) } else { (WAY_AB, WAY_BA) };

        // 1. Bare 4-track defaults to [left, left, right, right] with partners 0-3 and 1-2.
        let mut a = api_rich_side(rh);
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(3000.0, 0.0)), &[], 4, false), 0, "{}", a.issues());
        let q = piece(&a, node_near(&a, 0.0, 0.0), node_near(&a, 3000.0, 0.0));
        assert_eq!(a.w.net.slot_ways(q), vec![left_w, left_w, right_w, right_w], "rh {rh}: bare 4-track default");
        let partners: Vec<Option<u8>> = a.w.net.edge_recs[q as usize].recs().iter().map(|r| r.partner).collect();
        assert_eq!(partners, vec![Some(3), Some(2), Some(1), Some(0)], "rh {rh}: partners 0-3 and 1-2");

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
        assert_eq!(c.add_route(&ends(free(0.0, 0.0), free(3000.0, 0.0)), &[], 4, false), 0, "{}", c.issues());
        let q_io = piece(&c, node_near(&c, 0.0, 0.0), node_near(&c, 3000.0, 0.0));
        let end = node_near(&c, 3000.0, 0.0);
        assert_eq!(c.add_route(&ends(at_node(&c, end), free(5000.0, 0.0)), &[], 2, false), 0, "{}", c.issues());
        assert_eq!(c.add_route(&ends(at_node(&c, end), free(5000.0, 700.0)), &[], 2, false), 0, "{}", c.issues());
        assert_eq!(c.w.net.slot_ways(q_io), vec![left_w, left_w, right_w, right_w], "rh {rh}: inner+outer merge keeps W,W,E,E");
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
        assert!(b.w.net.non_meeting_multi_joins(pn).is_empty(), "{wide}x{narrow}: no non-meeting multi-joins after paste");

        let ends_p = b.w.net.node_ends(pn);
        let pw = ends_p.iter().find(|e| b.w.net.edge_tracks[e.edge as usize] == wide).unwrap().edge;
        let pnr = ends_p.iter().find(|e| b.w.net.edge_tracks[e.edge as usize] == narrow).unwrap().edge;
        let pairs = b.w.net.conns_at(pn);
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
        lay(&mut a, xy, &[3, 3, 3], &[]);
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

/// T-6150 (R13, R57): a double drawn mid-way off a grouped (W W E E) 4-track main to one side pairs each branch track
/// with one track of the quad half across (the two tracks nearest the click, in order, each drawn track running the way
/// of the track it joins), while that quad half carries on into the other track for track, I6 clean, with no lead
/// across a quad track.
#[test]
fn t6150_a_double_off_a_grouped_quad_meets_one_track_each() {
    let mut s = crate::track::wasm::test_util::scenes::four_track();
    // Precondition: bare 4-track in right-hand running is W W E E.
    assert_eq!(s.a.w.net.slot_ways(s.main), vec![WAY_BA, WAY_BA, WAY_AB, WAY_AB], "four_track main is W W E E");
    s.a.set_route_ramp(false);
    // Branch north (+y, left of east-bound main) mid-way at s = 1200 (between station A at 500 and B at 2000).
    assert_eq!(s.a.add_route(&ends([2.0, s.main as f64, 1200.0, 0.0, 0.0], free(2500.0, 1200.0)), &[], 2, true), 0, "{}", s.a.issues());
    let j = node_near(&s.a, 1200.0, 0.0);
    assert!(s.a.w.net.off_track_pairs(j).is_empty(), "I6 clean at branch node: {:?}", s.a.w.net.off_track_pairs(j));

    let ps = pieces_at(&s.a, j);
    let branch = *ps.iter().find(|&&e| s.a.w.net.edge_tracks[e as usize] == 2).expect("2-track branch");
    let quads: Vec<u32> = ps.iter().copied().filter(|&e| s.a.w.net.edge_tracks[e as usize] == 4).collect();
    assert_eq!(quads.len(), 2, "two quad halves at branch node");

    let p = &s.a.w.net.node_ports[j as usize];
    let ends_j = s.a.w.net.node_ends(j);
    let b_port = ends_j.iter().find(|e| e.edge == branch).unwrap().at.port as usize;
    let b_side = p.side[b_port];
    let q_across = *quads.iter().find(|&&q| p.side[ends_j.iter().find(|e| e.edge == q).unwrap().at.port as usize] != b_side).expect("quad half across");
    let q_same = *quads.iter().find(|&&q| q != q_across).expect("quad half on same side");

    let pairs = s.a.w.net.conns_at(j);
    let rank_of = |id: u32| {
        let me = ends_j.iter().find(|x| x.at.id == id).unwrap();
        ends_j.iter().filter(|x| x.at.port == me.at.port && x.at.pos < me.at.pos).count()
    };

    // The quad half across carries on into the other quad half track for track.
    for sl in 0..4 {
        let a_id = id_of(&s.a, q_across, sl, j);
        let on_other: Vec<u32> = ends_j
            .iter()
            .filter(|e| e.edge == q_same && pairs.contains(&(a_id.min(e.at.id), a_id.max(e.at.id))))
            .map(|e| e.at.id)
            .collect();
        assert_eq!(on_other.len(), 1, "quad slot {sl} carries on to 1 track of other half, got {on_other:?}");
        assert_eq!(rank_of(a_id), rank_of(on_other[0]), "quad halves pair track for track at slot {sl}");
    }

    // Branch joins the two north tracks (slots 0 and 1, nearest the click) of `q_across`, one each, in order, and
    // copies their ways (WAY_BA, WAY_BA) via T-6188 (R68).
    let q_ends: Vec<_> = ends_j.iter().filter(|e| e.edge == q_across).collect();
    let north_ids: Vec<u32> = (0..2).map(|sl| id_of(&s.a, q_across, sl, j)).collect();
    assert_eq!(s.a.w.net.slot_ways(branch), vec![WAY_BA, WAY_BA], "mid-piece branch copies joined north tracks' ways (R68)");
    let mut mapped = vec![];
    for bsl in 0..2 {
        let bid = id_of(&s.a, branch, bsl, j);
        let on_q: Vec<_> = q_ends
            .iter()
            .filter(|qe| pairs.contains(&(bid.min(qe.at.id), bid.max(qe.at.id))))
            .collect();
        assert_eq!(on_q.len(), 1, "branch slot {bsl} has 1 mate on quad half across, got {on_q:?}");
        let qe = on_q[0];
        assert!(north_ids.contains(&qe.at.id), "branch slot {bsl} joins a north quad track (slot {})", qe.slot);
        mapped.push((rank_of(bid), rank_of(qe.at.id)));
    }
    mapped.sort_unstable();
    assert!(mapped[0].1 < mapped[1].1, "branch joins the two north tracks in lateral order: {mapped:?}");

    // No lead at `j` crosses over another quad track.
    let leads = s.a.w.net.leads_at(&ps);
    for l in leads.iter().filter(|l| l.node == j && quads.contains(&l.piece)) {
        let s_end = if l.end == 0 { 0.0 } else { s.a.w.net.edge_len[l.piece as usize] };
        let (lo, hi) = (l.from.min(l.to) as f64, l.from.max(l.to) as f64);
        for rec in s.a.w.net.edge_recs[l.piece as usize].recs() {
            let off = s.a.w.net.track_off_at(l.piece, rec.key, s_end);
            assert!(!(off > lo + 1e-2 && off < hi - 1e-2), "lead {l:?} crosses quad track key {} at off {off}", rec.key);
        }
    }

    // Old-save branch repair (Findings 1 & 5): injecting the old A A B B crossing pairs onto slot 2 flags only the two
    // crossing pairs and keeps the branch's 1-to-1 window on slots 0 and 1.
    let q2_id = id_of(&s.a, q_across, 2, j);
    let b0_id = id_of(&s.a, branch, 0, j);
    let b1_id = id_of(&s.a, branch, 1, j);
    let mut bad_conns = pairs.to_vec();
    let stray = [(b0_id.min(q2_id), b0_id.max(q2_id)), (b1_id.min(q2_id), b1_id.max(q2_id))];
    bad_conns.extend(stray);
    s.a.w.net.set_conns(j, bad_conns);
    let mut want_bad = stray.to_vec();
    want_bad.sort_unstable();
    assert_eq!(s.a.w.net.off_track_pairs(j), want_bad, "branch repair drops only the two crossing pairs onto slot 2");

    // Drawing a double off a bare W W E E quad end (north side) joins the two north tracks in order and copies their
    // ways (WAY_BA, WAY_BA) via T-6080.
    let mut e_api = api_rich_side(true);
    assert_eq!(e_api.add_route(&ends(free(0.0, 0.0), free(3000.0, 0.0)), &[], 4, false), 0, "{}", e_api.issues());
    let q_end = piece(&e_api, node_near(&e_api, 0.0, 0.0), node_near(&e_api, 3000.0, 0.0));
    assert_eq!(e_api.w.net.slot_ways(q_end), vec![WAY_BA, WAY_BA, WAY_AB, WAY_AB]);
    let end_n = node_near(&e_api, 3000.0, 0.0);
    e_api.set_route_join(&[3000.0, 4.0, f64::NAN, f64::NAN]);
    assert_eq!(e_api.add_route(&ends(at_node(&e_api, end_n), free(5000.0, 400.0)), &[], 2, false), 0, "{}", e_api.issues());
    let d_end = piece_to(&e_api, end_n, 5000.0, 400.0);
    assert_eq!(e_api.w.net.slot_ways(d_end), vec![WAY_BA, WAY_BA], "quad-end draw matches joined north tracks' ways");
    assert!(e_api.w.net.off_track_pairs(end_n).is_empty(), "quad-end draw is I6 clean");
}

/// T-6188 + T-6189 (R68, R69): a double branched mid-way off a quad joins whichever adjacent pair the pointer picked
/// (middle or either side), starts on their rails, copies their ways (unset, preview == laid), keeps unpicked lean
/// pairing unchanged, and pairs in lateral order even when the drawn double is wider spaced than the quad.
#[test]
fn t6188_t6189_branch_joins_picked_pair_and_copies_its_ways() {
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
        for (s0, s1) in [(0usize, 1usize), (1, 2), (2, 3)] {
            let mut a = api_rich_side(rh);
            assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(6000.0, 0.0)), &[], 4, false), 0, "{}", a.issues());
            let q = piece(&a, node_near(&a, 0.0, 0.0), node_near(&a, 6000.0, 0.0));
            let stroke = ends([2.0, q as f64, 1000.0, 0.0, 0.0], free(3500.0, side * 1500.0));
            let pick = [q as f64, s0 as f64, 1000.0, s1 as f64, -1.0, -1.0, f64::NAN, -1.0];

            // Preview ways match laid ways (checked on one window per (rh, side))
            let preview_ways = if (s0, s1) == (0, 1) {
                a.set_route_pick(&pick);
                let pv = a.preview_route(&stroke, &[], 2, false);
                assert_eq!(pv[0], 1.0, "rh {rh}, side {side}, ({s0},{s1}) preview: {}", a.issues());
                Some(a.route_slot_ways())
            } else {
                None
            };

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
            // For bend-side windows (R13/R57): the branch's two moves never cross each other, every crossing pair at `j`
            // is a branch move against the outer picked slot's through move (real flat double junction diamond), and no
            // unpicked slot's through move is crossed.
            if (side > 0.0 && (s0, s1) == (0, 1)) || (side < 0.0 && (s0, s1) == (2, 3)) {
                let net = &a.w.net;
                let nt = net.node_compiled(j);
                let places = net.node_move_places(j);
                let end_ps = |ei: u8| -> (u32, usize) {
                    let tr = net.track(nt.ends[ei as usize].track);
                    (tr.piece, net.edge_recs[tr.piece as usize].slot_of(tr.key).unwrap() as usize)
                };
                let is_branch = |&(ea, eb): &(u8, u8)| {
                    let (pa, pb) = (end_ps(ea).0, end_ps(eb).0);
                    pa == br || pb == br
                };
                let through_slot = |&(ea, eb): &(u8, u8)| -> Option<usize> {
                    let ((pa, sa), (pb, sb)) = (end_ps(ea), end_ps(eb));
                    ((pa == q_behind && pb == q_ahead) || (pa == q_ahead && pb == q_behind)).then_some(sa.min(sb))
                };
                let outer_picked = if side > 0.0 { s0 } else { s1 };
                for (i, m0) in nt.moves.iter().enumerate() {
                    for (k, m1) in nt.moves[i + 1..].iter().enumerate() {
                        let (p0, p1) = (places[i], places[i + 1 + k]);
                        if (p0.0 - p1.0) * (p0.1 - p1.1) < 0.0 {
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

/// T-6551: adding tracks beside a 6-track station and deleting some again leaves lines running,
/// with no diagonal links, no shifted rails, and undo restoring everything.
#[test]
fn t6551_station_add_and_delete_keeps_lines() {
    for add_side in [-1i32, 1] {
        for del_count in [1usize, 2] {
            let mut a = api_rich_side(true);
            // Three 6-track pieces end to end: W --(e0)-- A --(e1)-- B --(e2)-- E
            assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1000.0, 0.0)), &[], 6, false), 0, "{}", a.issues());
            let na = node_near(&a, 1000.0, 0.0);
            assert_eq!(a.add_route(&ends(at_node(&a, na), free(2000.0, 0.0)), &[], 6, false), 0, "{}", a.issues());
            let nb = node_near(&a, 2000.0, 0.0);
            assert_eq!(a.add_route(&ends(at_node(&a, nb), free(3000.0, 0.0)), &[], 6, false), 0, "{}", a.issues());
            let nw = node_near(&a, 0.0, 0.0);
            let ne = node_near(&a, 3000.0, 0.0);
            let e0 = piece(&a, nw, na);
            let e1 = piece(&a, na, nb);
            let e2 = piece(&a, nb, ne);
            // Stations on all three pieces
            assert_eq!(a.add_station_as(2, e0, 500.0, 0.0, 200, "W".into(), 1, 6, 500.0, 0.0), 0, "{}", a.issues());
            assert_eq!(a.add_station_as(2, e1, 1500.0, 0.0, 200, "M".into(), 1, 6, 1500.0, 0.0), 0, "{}", a.issues());
            assert_eq!(a.add_station_as(2, e2, 2500.0, 0.0, 200, "E".into(), 1, 6, 2500.0, 0.0), 0, "{}", a.issues());
            let sw = node_near(&a, 500.0, 0.0);
            let sm = node_near(&a, 1500.0, 0.0);
            let se = node_near(&a, 2500.0, 0.0);
            // Three lines on the 3 pairs of tracks
            let mut lines = vec![];
            for k in 0..3u32 {
                let l = a.new_line_id();
                assert_eq!(a.set_line_with_trains(l, &[sw, sm, se], 4, 2, 0, 30.0, 180.0, 0, 0, format!("L{k}")), 0, "add line failed: {}", a.issues());
                lines.push(l);
            }
            a.set_auto_crossovers(false);
            for &l in &lines {
                assert!(!a.w.net.line_broken[l as usize], "line {l} runs before");
            }
            // Add 3 tracks beside the middle piece e1
            for _ in 0..3 {
                assert_eq!(a.add_track(&[e1], add_side), 0, "add_track side={add_side}: {}", a.issues());
            }
            assert_eq!(a.w.net.edge_tracks[e1 as usize], 9);
            for &l in &lines {
                assert!(!a.w.net.line_broken[l as usize], "line {l} runs after adding 3 tracks (side={add_side})");
            }
            let before_paths: Vec<_> = lines.iter().map(|&l| a.w.net.line_path(l).to_vec()).collect();
            // Delete 1 or 2 of the newly added outer tracks on e1 (`add_side == 1` is left/slot 0, `-1` is right/slot n-1)
            let slots: Vec<u8> = if add_side > 0 {
                (0..del_count as u8).collect()
            } else {
                (9 - del_count as u8..9).collect()
            };
            let del_edges = vec![e1; del_count];
            assert_eq!(a.delete_tracks(&del_edges, &slots), 0, "delete_tracks side={add_side} cnt={del_count}: {}", a.issues());
            assert!(a.w.net.leads_at(&[e0, e1, e2]).is_empty(), "side={add_side} cnt={del_count}: no diagonal leads: {:?}", a.w.net.leads_at(&[e0, e1, e2]));
            for (idx, &l) in lines.iter().enumerate() {
                assert!(!a.w.net.line_broken[l as usize], "side={add_side} cnt={del_count}: line {l} stays running");
                assert_eq!(a.w.net.line_path(l), &before_paths[idx][..], "side={add_side} cnt={del_count}: line {l} keeps path");
            }
            for j in [na, nb] {
                assert!(a.w.net.node_ends(j).iter().all(|x| x.at.id != 0), "joint {j} has all end ids");
            }
            // Undo restores 9 tracks and lines
            assert_eq!(a.undo(), 0, "undo: {}", a.issues());
            assert_eq!(a.w.net.edge_tracks[e1 as usize], 9);
            for &l in &lines {
                assert!(!a.w.net.line_broken[l as usize], "line {l} runs after undo");
            }
        }
    }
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
    assert_eq!(a.delete_tracks(&[e1, e1], &[4, 5]), 0, "{}", a.issues());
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
                    assert_eq!(a.delete_tracks(&vec![target; del_cnt], &slots), 0, "n={n} built={built}: {}", a.issues());
                    assert!(a.w.net.leads_at(&[e0, e1]).is_empty(), "n={n} built={built}: no leads");
                    assert!(a.w.net.non_meeting_multi_joins(j).is_empty(), "n={n} built={built}: no non-meeting multi-joins");
                    assert!(a.w.net.node_ends(j).iter().all(|x| x.at.id != 0), "n={n} built={built}: all end ids stored");
                    if !built {
                        assert_eq!(a.undo(), 0, "undo n={n}: {}", a.issues());
                        assert_eq!(a.w.net.edge_tracks[target as usize], n);
                    }
                }
            }
        }
    }
}

/// T-6551: shift sequences (delete, add, add-then-delete on opposite side) on 4 and 6 tracks
/// leave no diagonal links and never move rails of tracks that stayed.
#[test]
fn t6551_shift_sequences_keep_rails_and_joins() {
    for n in [4u8, 6] {
        let mut a = api_rich_side(true);
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1000.0, 0.0)), &[], n, false), 0, "{}", a.issues());
        let j = node_near(&a, 1000.0, 0.0);
        assert_eq!(a.add_route(&ends(at_node(&a, j), free(2000.0, 0.0)), &[], n, false), 0, "{}", a.issues());
        let e0 = piece(&a, node_near(&a, 0.0, 0.0), j);
        let e1 = piece(&a, j, node_near(&a, 2000.0, 0.0));
        // Record initial rail offsets of e1's middle tracks (keys 1..n-1) that are never deleted
        let kept_keys: Vec<(u8, f64)> = (1..n - 1)
            .map(|s| {
                let k = a.w.net.edge_recs[e1 as usize].recs()[s as usize].key;
                (k, a.w.net.track_off_at(e1, k, 0.0))
            })
            .collect();
        // Add 1 track on left (+1), then delete 1 track on right (slot n)
        assert_eq!(a.add_track(&[e1], 1), 0, "{}", a.issues());
        assert_eq!(a.delete_tracks(&[e1], &[n]), 0, "{}", a.issues());
        assert!(a.w.net.leads_at(&[e0, e1]).is_empty(), "n={n}: no diagonal leads after add-left + delete-right");
        assert!(a.w.net.non_meeting_multi_joins(j).is_empty(), "n={n}: no non-meeting multi-joins");
        for &(k, want_off) in &kept_keys {
            let got = a.w.net.track_off_at(e1, k, 0.0);
            assert!((got - want_off).abs() <= 1e-3, "n={n} key={k}: rail moved from {want_off} to {got}");
        }
    }
}

/// T-6551: panel track count changes (6->4, 4->2, 6->3, 4->3, 2->4, 4->6, 2->1, 1->2):
/// kept tracks keep joins and rails, newly widened outer tracks never merge into already-joined tracks,
/// 2->1 still joins both tracks of a double, and 1->2 clears the single's old ends.
#[test]
fn t6551_panel_track_count_changes() {
    for (from, to) in [(6u8, 4u8), (4, 2), (6, 3), (4, 3), (2, 4), (4, 6)] {
        let mut a = api_rich_side(true);
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1000.0, 0.0)), &[], from, false), 0, "{}", a.issues());
        let j = node_near(&a, 1000.0, 0.0);
        assert_eq!(a.add_route(&ends(at_node(&a, j), free(2000.0, 0.0)), &[], from, false), 0, "{}", a.issues());
        let e0 = piece(&a, node_near(&a, 0.0, 0.0), j);
        let e1 = piece(&a, j, node_near(&a, 2000.0, 0.0));
        assert_eq!(a.set_edges_tracks(&[e1], to), 0, "{from}->{to}: {}", a.issues());
        assert!(a.w.net.leads_at(&[e0, e1]).is_empty(), "{from}->{to}: no diagonal leads: {:?}", a.w.net.leads_at(&[e0, e1]));
        assert!(a.w.net.non_meeting_multi_joins(j).is_empty(), "{from}->{to}: no non-meeting multi-joins");
        assert!(a.w.net.node_ends(j).iter().all(|x| x.at.id != 0), "{from}->{to}: all end ids stored");
        let kept_n = from.min(to) as usize;
        let live_ids: Vec<u32> = a.w.net.node_ends(j).into_iter().map(|x| x.at.id).collect();
        let live_pairs: Vec<(u32, u32)> = a.w.net.conns_at(j).iter().copied().filter(|(u, v)| live_ids.contains(u) && live_ids.contains(v)).collect();
        assert_eq!(live_pairs.len(), kept_n, "{from}->{to}: expected {kept_n} live pairs, got {live_pairs:?}");
    }
    // 2 -> 1 still joins both tracks of a double; 1 -> 2 pairs 1-to-1 with the double
    let mut a = api_rich_side(true);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let j = node_near(&a, 1000.0, 0.0);
    assert_eq!(a.add_route(&ends(at_node(&a, j), free(2000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let e1 = piece(&a, j, node_near(&a, 2000.0, 0.0));
    assert_eq!(a.set_edges_tracks(&[e1], 1), 0, "2->1: {}", a.issues());
    let live_ids: Vec<u32> = a.w.net.node_ends(j).into_iter().map(|x| x.at.id).collect();
    let live_pairs: Vec<(u32, u32)> = a.w.net.conns_at(j).iter().copied().filter(|(u, v)| live_ids.contains(u) && live_ids.contains(v)).collect();
    assert_eq!(live_pairs.len(), 2, "2->1 joins both tracks of double: {live_pairs:?}");
    assert_eq!(a.set_edges_tracks(&[e1], 2), 0, "1->2: {}", a.issues());
    assert!(a.w.net.off_track_pairs(j).is_empty(), "1->2 off_track_pairs empty");
    assert!(a.w.net.non_meeting_multi_joins(j).is_empty(), "1->2 non_meeting_multi_joins empty");
    let live_ids2: Vec<u32> = a.w.net.node_ends(j).into_iter().map(|x| x.at.id).collect();
    let live_pairs2: Vec<(u32, u32)> = a.w.net.conns_at(j).iter().copied().filter(|(u, v)| live_ids2.contains(u) && live_ids2.contains(v)).collect();
    assert_eq!(live_pairs2.len(), 2, "1->2 pairs 1-to-1: {live_pairs2:?}");
}

/// T-6551: after deleting slots 4 and 5 of the south 6-track piece, drawing a double from the loose pair
/// succeeds with no unusable badge (`node_unusable == 0`), joins the 2 loose tracks, and keeps all 4 straight tracks running.
#[test]
fn t6551_redraw_from_loose_pair_no_badge() {
    let mut a = api_rich_side(true);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1000.0, 0.0)), &[], 6, false), 0, "{}", a.issues());
    let j = node_near(&a, 1000.0, 0.0);
    assert_eq!(a.add_route(&ends(at_node(&a, j), free(2000.0, 0.0)), &[], 6, false), 0, "{}", a.issues());
    let e0 = piece(&a, node_near(&a, 0.0, 0.0), j);
    let e1 = piece(&a, j, node_near(&a, 2000.0, 0.0));
    assert_eq!(a.delete_tracks(&[e1, e1], &[4, 5]), 0, "{}", a.issues());
    assert_eq!(a.add_route(&ends(at_node(&a, j), free(2000.0, -400.0)), &[], 2, false), 0, "{}", a.issues());
    let br = piece(&a, j, node_near(&a, 2000.0, -400.0));
    assert_eq!(a.w.net.node_unusable(j), 0, "no converging/diverging badge at joint");
    assert!(a.w.net.leads_at(&[e0, e1, br]).is_empty(), "no diagonal leads");
    assert!(a.w.net.node_ends(j).iter().all(|x| x.at.id != 0), "all end ids stored");
}

/// T-6551 (check item 5): two new tracks of one edit following the same neighbour across a joint join each other
/// whatever their spacing (10 m out beside a side platform, 4 m past it).
#[test]
fn t6551_add_track_joins_across_plain_joint_beside_side_platform() {
    let mut a = api_rich_side(true);
    // Two 2-track pieces meeting at plain joint j, side-platform station 130 m before j (platform end 30 m before j)
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(600.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let j = node_near(&a, 600.0, 0.0);
    assert_eq!(a.add_route(&ends(at_node(&a, j), free(1200.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let e0 = piece(&a, node_near(&a, 0.0, 0.0), j);
    let e1 = piece(&a, j, node_near(&a, 1200.0, 0.0));
    // Side platforms (template 0 = side) on e0, 200 m platform centred at 470 m -> ends at 570 m (30 m before j)
    assert_eq!(a.add_station_as(2, e0, 470.0, 0.0, 200, "S".into(), 0, 2, 470.0, 0.0), 0, "{}", a.issues());
    // Add one track along the segment [e0, e1] on the left (side = 1)
    assert_eq!(a.add_track(&[e0, e1], 1), 0, "{}", a.issues());
    assert_eq!(a.w.net.edge_tracks[e0 as usize], 3);
    assert_eq!(a.w.net.edge_tracks[e1 as usize], 3);
    let new0 = id_of(&a, e0, 0, j);
    let new1 = id_of(&a, e1, 0, j);
    assert_ne!(new0, 0);
    assert_ne!(new1, 0);
    assert!(
        a.w.net.conns_at(j).contains(&(new0.min(new1), new0.max(new1))),
        "new track on e0 ({new0}) and e1 ({new1}) must join across plain joint j: {:?}",
        a.w.net.conns_at(j)
    );
}

/// T-6551 (check item 5): Add passing tracks still joins the line at both ends, even when snapped to existing plain joints.
/// Joints are placed 150 m past the 120 m platform so the station spread closes before them (avoiding T-6570's near-joint double-push).
#[test]
fn t6551_add_passing_tracks_still_joins_line_at_both_ends() {
    let mut a = api_rich_side(true);
    // Middle piece 420 m (500..920) between two existing plain joints, 120 m island platform centred at 710 (150 m to each joint)
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(500.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let ja = node_near(&a, 500.0, 0.0);
    assert_eq!(a.add_route(&ends(at_node(&a, ja), free(920.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let jb = node_near(&a, 920.0, 0.0);
    assert_eq!(a.add_route(&ends(at_node(&a, jb), free(1500.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let e0 = piece(&a, node_near(&a, 0.0, 0.0), ja);
    let e1 = piece(&a, ja, jb);
    let e2 = piece(&a, jb, node_near(&a, 1500.0, 0.0));
    assert_eq!(a.add_station_as(2, e0, 250.0, 0.0, 120, "W".into(), 1, 2, 250.0, 0.0), 0, "{}", a.issues());
    assert_eq!(a.add_station_as(2, e1, 710.0, 0.0, 120, "M".into(), 1, 2, 710.0, 0.0), 0, "{}", a.issues());
    assert_eq!(a.add_station_as(2, e2, 1200.0, 0.0, 120, "E".into(), 1, 2, 1200.0, 0.0), 0, "{}", a.issues());
    let sm = node_near(&a, 710.0, 0.0);
    // Add passing tracks at M
    assert_eq!(a.add_passing_tracks(&[sm]), 0, "add_passing_tracks: {}", a.issues());
    let m_edge = a.w.net.anchor_of(sm).unwrap().0;
    assert_eq!(a.w.net.edge_tracks[m_edge as usize], 4, "passing tracks added");
    let na = a.w.net.edge_a[m_edge as usize];
    let nb = a.w.net.edge_b[m_edge as usize];
    for &(node, slot) in &[(na, 0usize), (na, 3), (nb, 0), (nb, 3)] {
        let pid = id_of(&a, m_edge, slot, node);
        assert_ne!(pid, 0, "passing track slot {slot} at node {node} has id");
        let partners: Vec<u32> = a.w.net.conns_at(node).iter().filter_map(|&(u, v)| if u == pid { Some(v) } else if v == pid { Some(u) } else { None }).collect();
        assert!(!partners.is_empty(), "passing track slot {slot} at node {node} must join the line across, not be a dead end");
    }
}

/// T-6551: a circle of two pieces where both ends of one piece meet the same other piece stores joins at both ends
/// in one edit (`store_joins` merges end `a` and end `b` on the same edge), and deleting a track on one piece leaves
/// no diagonal leads and keeps straight-through joins at both joints.
#[test]
fn t6551_two_piece_circle_keeps_joins() {
    let mut a = api_rich_side(true);
    a.set_auto_crossovers(false);
    // Top arc (0,0) -> (800,800) -> (1600,0) and bottom arc (1600,0) -> (800,-800) -> (0,0) (one piece each, 1 PI stride 4)
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1600.0, 0.0)), &[800.0, 800.0, 500.0, 0.0], 4, false), 0, "{}", a.issues());
    let nw = node_near(&a, 0.0, 0.0);
    let ne = node_near(&a, 1600.0, 0.0);
    assert_eq!(a.add_route(&ends(at_node(&a, ne), at_node(&a, nw)), &[800.0, -800.0, 500.0, 0.0], 4, false), 0, "{}", a.issues());
    let edges: Vec<u32> = (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e)).collect();
    assert_eq!(edges.len(), 2, "two-piece circle");
    for j in [nw, ne] {
        assert!(a.w.net.node_ends(j).iter().all(|x| x.at.id != 0), "joint {j} has all end ids after closing circle");
        assert_eq!(a.w.net.conns_at(j).len(), 4, "joint {j} has 4 stored pairs");
    }
    // Delete outer track (slot 3) on the second piece
    let e1 = edges[1];
    assert_eq!(a.delete_tracks(&[e1], &[3]), 0, "delete outer track on circle piece: {}", a.issues());
    assert!(a.w.net.leads_at(&edges).is_empty(), "no diagonal leads on two-piece circle: {:?}", a.w.net.leads_at(&edges));
    for j in [nw, ne] {
        assert!(a.w.net.non_meeting_multi_joins(j).is_empty(), "joint {j} has no non-meeting multi-joins");
        assert!(a.w.net.node_ends(j).iter().all(|x| x.at.id != 0), "joint {j} keeps all end ids");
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
        assert_eq!(a.set_line_with_trains(l, &[sw, sm, se], 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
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
        assert!(b.w.net.non_meeting_multi_joins(na).is_empty(), "template={template}: I6 accepts co-located fan-in at na");
        assert!(b.w.net.non_meeting_multi_joins(nb).is_empty(), "template={template}: I6 accepts co-located fan-in at nb");
    }
}

/// T-6551 (review finding 2): after shifting a joint (deleting on opposite sides so counts are equal again, shifted by
/// one slot), `track_trace`, `way_conns`, `joint_slot`, `home_mate`, and `corridor_step` all follow the stored joins.
#[test]
fn t6551_shifted_joint_reverse_and_station_follow_stored_joins() {
    let mut a = api_rich_side(true);
    a.set_auto_crossovers(false);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1000.0, 0.0)), &[], 4, false), 0, "{}", a.issues());
    let j = node_near(&a, 1000.0, 0.0);
    assert_eq!(a.add_route(&ends(at_node(&a, j), free(2000.0, 0.0)), &[], 4, false), 0, "{}", a.issues());
    let e0 = piece(&a, node_near(&a, 0.0, 0.0), j);
    let e1 = piece(&a, j, node_near(&a, 2000.0, 0.0));
    // Shift the joint: delete slot 0 on e0 (keeps old slots 1,2,3 -> new 0,1,2) and slot 3 on e1 (keeps old slots 0,1,2 -> new 0,1,2).
    // Now e0(0) joins e1(1), e0(1) joins e1(2); e0(2) and e1(0) are loose.
    assert_eq!(a.delete_tracks(&[e0, e1], &[0, 3]), 0, "{}", a.issues());
    assert_eq!(a.w.net.joint_slot(e0, 1, e1, 0, 0), Some(1), "joint_slot follows shifted pair 0 -> 1");
    assert_eq!(a.w.net.joint_slot(e0, 1, e1, 0, 1), Some(2), "joint_slot follows shifted pair 1 -> 2");
    assert_eq!(a.w.net.joint_slot(e0, 1, e1, 0, 2), None, "joint_slot returns None for loose outer track");
    assert_eq!(a.w.net.corridor_step(e0, 1), None, "corridor_step does not invent slot-to-slot across shifted joint");
    assert_eq!(a.w.net.track_trace(e0, 0), vec![(e0, 0, true), (e1, 1, true)], "track_trace follows shifted pair");
    assert_eq!(a.w.net.track_trace(e0, 2), vec![(e0, 2, true)], "track_trace stops at loose shifted track");

    // Reverse track slot 0 on e0: flips e0(0) and e1(1) (NOT e1(0)), and `way_conns` adds no diagonal pair.
    let before_e1_0 = a.w.net.slot_ways(e1)[0];
    let before_e1_1 = a.w.net.slot_ways(e1)[1];
    let flip = a.w.net.slot_ways(e0)[0] ^ (WAY_AB | WAY_BA);
    assert_eq!(a.set_tracks_way(&[e0], &[0], &[flip]), 0, "{}", a.issues());
    assert_eq!(a.w.net.slot_ways(e1)[0], before_e1_0, "unpaired e1(0) keeps its direction");
    assert_eq!(a.w.net.slot_ways(e1)[1], before_e1_1 ^ (WAY_AB | WAY_BA), "paired e1(1) flips with e0(0)");
    assert!(a.w.net.leads_at(&[e0, e1]).is_empty(), "way_conns adds no diagonal lead on reverse");
    assert!(a.w.net.non_meeting_multi_joins(j).is_empty(), "no non-meeting multi-joins after reverse");

    // Repeat with a station on the joint: `home_mate` maps e1(1) to e0(0) and e1(2) to e0(1).
    let (c_from, c_to) = (e1 << 1, e0 << 1 | 1);
    assert_eq!(a.w.net.home_mate(j, c_from, 1, c_to), Some(0), "home_mate maps e1(1) -> e0(0)");
    assert_eq!(a.w.net.home_mate(j, c_from, 2, c_to), Some(1), "home_mate maps e1(2) -> e0(1)");
    assert_eq!(a.w.net.home_mate(j, c_from, 0, c_to), None, "home_mate returns None for loose e1(0)");
}

/// T-6551 (review finding 3): Add passing tracks on one-way double track (fresh cuts, 3 vs 2 tracks) pairs the line's
/// original tracks by track key (never shifting the line) and joins the new passing track to its neighbour's partner.
#[test]
fn t6551_passing_tracks_fresh_cut_on_oneway_double_keeps_line() {
    for rh in [true, false] {
        let mut a = api_rich_side(rh);
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let nw = node_near(&a, 0.0, 0.0);
        let ne = node_near(&a, 2000.0, 0.0);
        let e = piece(&a, nw, ne);
        // Set both tracks one-way WAY_AB so `passing_sides` adds only 1 passing track (3 vs 2 at fresh cuts).
        assert_eq!(a.set_tracks_way(&[e, e], &[0, 1], &[WAY_AB, WAY_AB]), 0, "{}", a.issues());
        assert_eq!(a.add_station_as(2, e, 1000.0, 0.0, 120, "M".into(), 1, 2, 1000.0, 0.0), 0, "{}", a.issues());
        let sm = node_near(&a, 1000.0, 0.0);
        assert_eq!(a.add_passing_tracks(&[sm]), 0, "rh={rh}: {}", a.issues());
        let m_edge = a.w.net.anchor_of(sm).unwrap().0;
        assert_eq!(a.w.net.edge_tracks[m_edge as usize], 3, "rh={rh}: 1 passing track added");
        let na = a.w.net.edge_a[m_edge as usize];
        let nb = a.w.net.edge_b[m_edge as usize];
        for (node, w, opp_w) in [(na, 0usize, 1usize), (nb, 1usize, 0usize)] {
            let (oe, _) = a.w.net.plain_joint_other(node, m_edge).expect("fresh cut plain joint");
            let conns = a.w.net.conns_at(node);
            // Both original keys (0 and 1) on m_edge must pair with the exact same key on oe.
            for k in [0u8, 1] {
                let ms = a.w.net.edge_recs[m_edge as usize].slot_of(k).unwrap() as usize;
                let os = a.w.net.edge_recs[oe as usize].slot_of(k).unwrap() as usize;
                let mid = a.w.net.edge_recs[m_edge as usize].recs()[ms].end[w];
                let oid = a.w.net.edge_recs[oe as usize].recs()[os].end[opp_w];
                assert!(
                    conns.contains(&(mid.min(oid), mid.max(oid))),
                    "rh={rh} node={node}: original key {k} must stay paired with key {k} across fresh cut: {conns:?}"
                );
            }
            // The new passing track (key 2) must also be joined to oe.
            let ps = a.w.net.edge_recs[m_edge as usize].slot_of(2).unwrap() as usize;
            let pid = a.w.net.edge_recs[m_edge as usize].recs()[ps].end[w];
            assert!(
                conns.iter().any(|&(u, v)| u == pid || v == pid),
                "rh={rh} node={node}: passing track key 2 must join across fresh cut"
            );
        }
    }
}
