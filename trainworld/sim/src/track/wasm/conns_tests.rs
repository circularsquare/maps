//! T-4826 (notes/T-4826.md): connections saved track to track. A node's track ends have ids and the node holds pairs of
//! them (`net/conns.rs`); converting a node leaves its moves as they were, a pair decides a move, and a level 7 link
//! becomes ids and a pair on load.

use super::trackpaths_tests::{at_node, chain, ends, free, lay, node_near, piece};
use super::*;
use crate::track::compile::{WAY_AB, WAY_BA};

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
fn convert(a: &mut TrackApi, n: u32) -> bool {
    let mut next = a.w.net.next_end;
    let Some(cv) = a.w.net.convert_node(n, &mut next) else { return false };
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
        let before = moves(&a, m);
        let bytes0 = a.save();
        assert!(convert(&mut a, m), "{case}");
        assert_eq!(moves(&a, m), before, "{case}: the same moves after");
        assert!(a.w.net.node_ends(m).iter().all(|e| e.at.id != 0), "{case}: every end has an id");
        assert!(!convert(&mut a, m), "{case}: nothing left to convert");
        let bytes = a.save();
        assert_ne!(bytes, bytes0, "{case}: the ids are saved");
        let mut b = api_like(&a);
        assert!(b.load(&bytes), "{case}");
        assert_eq!(b.save(), bytes, "{case}: saved again the same");
        assert_eq!(moves(&b, m), before, "{case}: loaded with the same moves");
        assert_eq!(a.undo(), 0, "{}", a.issues());
        assert_eq!(a.save(), bytes0, "{case}: undone to the bytes");
        assert_eq!(moves(&a, m), before, "{case}: and the moves");
    }
}

fn api_like(_: &TrackApi) -> TrackApi {
    let mut b = TrackApi::new(-73.985, 40.758, true);
    b.set_cash(1e9);
    b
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
    assert!(convert(&mut a, m));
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
    assert!(convert(&mut a, m));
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
    let mut b = api_like(&a);
    b.w = TrackWorld::new(net);
    assert_eq!(moves(&b, m), vec![((xm, 1), (my, 0))], "the link is a move, the linked ends take none of `Auto`'s");
    assert!(b.w.net.node_ends(m).iter().all(|e| e.at.id != 0) && !b.w.net.conns_at(m).is_empty());
    // and written again at the current level, loaded again, the same
    let mut c = api_like(&a);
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
    assert!(convert(&mut a, m));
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
    assert!(convert(&mut a, m));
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
        let mut a = api_like(&TrackApi::new(0.0, 0.0, true));
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let x = node_near(&a, 2000.0, 0.0);
        // M to X: drawn the other way, so its end b meets W - X's end b at X
        assert_eq!(a.add_route(&ends(free(4000.0, 0.0), at_node(&a, x)), &[], 2, false), 0, "{}", a.issues());
        let m = node_near(&a, 4000.0, 0.0);
        assert_eq!(a.add_route(&ends(at_node(&a, m), free(6000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let (wx, mx, my) = (piece(&a, node_near(&a, 0.0, 0.0), x), piece(&a, m, x), piece(&a, m, node_near(&a, 6000.0, 0.0)));
        assert!(convert(&mut a, x) && convert(&mut a, m));
        if extra {
            // a pair M - X's slot 0 with M - Y's slot 0 as well as its slot 1: the way in has a move across tracks
            let (p, q) = (id_of(&a, mx, 0, m), id_of(&a, my, 0, m));
            let mut conns = a.w.net.conns_at(m).to_vec();
            conns.push((p.min(q), p.max(q)));
            a.w.net.set_conns(m, conns);
        }
        (a, wx, mx, my)
    };
    let live = |a: &TrackApi| (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e)).count();
    for (extra, left) in [(false, 1), (true, 2)] {
        let (mut a, wx, ..) = scene(extra);
        let len = a.w.net.edge_len[wx as usize];
        let (ops, _) = a.unjoin_near(wx, len / 2.0, 1e9).expect("a joint to join");
        assert_eq!(a.run(Op::Batch(ops)), 0, "{}", a.issues());
        assert_eq!(live(&a), left, "extra pair {extra}");
    }
}
