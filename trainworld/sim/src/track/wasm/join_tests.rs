use super::*;
use crate::track::ends::{LaidEnds, MEET_M};
use crate::track::lateral::MAX_RECS;

fn assert_meet(a: &TrackApi, node: u32) {
    let net = &a.w.net;
    let ends = net.node_ends(node);
    let pos = |id| net.end_pos_m(node, ends.iter().find(|e| e.at.id == id).unwrap());
    assert!(!net.conns_at(node).is_empty());
    for &(x, y) in net.conns_at(node) {
        assert!((pos(x) - pos(y)).abs() <= MEET_M, "{node}: {x} at {} vs {y} at {}", pos(x), pos(y));
    }
}

#[test]
fn t6726_a_join_onto_a_full_track_lays_its_ramp() {
    let mut a = api();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 3, false), 0, "{}", a.issues());
    let full = a.route_pieces[0];
    super::super::offset_tests::t5427_bumps(&mut a, full, MAX_RECS, 0);
    let nodes = [node_near(&a, 0.0, 0.0), node_near(&a, 2000.0, 0.0)];
    let doubles = [0, 1].map(|i| {
        let n = nodes[i];
        assert_eq!(a.add_route(&ends(at_node(&a, n), free([-2000.0, 4000.0][i], 0.0)), &[], 2, false), 0, "{}", a.issues());
        assert_meet(&a, n);
        assert_eq!(a.w.net.edge_recs[full as usize].eases().len(), 3 * MAX_RECS);
        a.route_pieces[0]
    });
    // Move both targets so the full piece itself owes both ramps, including on each repeat.
    for _ in 0..=5 {
        let mut laid = LaidEnds::of(&[full]);
        for (e, n) in doubles.into_iter().zip(nodes) {
            let c = e << 1 | (a.w.net.edge_b[e as usize] == n) as u32;
            laid.moves.extend(a.w.net.edge_recs[e as usize].recs().iter().map(|r| (c, r.key, 0.1)));
        }
        a.w.lay_joins(&[], &laid, false, false, &mut Op::Batch(vec![]), &mut Default::default(), &mut Default::default()).unwrap();
        let tracks = &a.w.net.edge_recs[full as usize];
        assert!(tracks.eases().len() > 3 * MAX_RECS);
        for r in tracks.recs() {
            assert!(tracks.eases().iter().filter(|e| e.key == r.key).count() <= MAX_RECS + 1);
        }
        for n in nodes { assert_meet(&a, n); }
    }
    let bytes = a.save();
    let mut b = api();
    assert!(b.load(&bytes));
    assert_eq!(b.save(), bytes);
    for n in nodes { assert_meet(&b, n); }
}

fn three_to_two() -> (TrackApi, u32, u32, u32) {
    let mut a = api();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 3, false), 0, "{}", a.issues());
    let n = node_near(&a, 2000.0, 0.0);
    assert_eq!(a.add_route(&ends(at_node(&a, n), free(4000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let wide = piece(&a, node_near(&a, 0.0, 0.0), n);
    let narrow = piece_to(&a, n, 4000.0, 0.0);
    (a, n, wide, narrow)
}

#[test]
fn t6726_an_unmarked_join_gets_its_ramp() {
    let (mut a, n, wide, narrow) = three_to_two();
    let free = (0..3).find(|&s| mates(&a, wide, s, n).is_empty()).unwrap();
    let w = id_of(&a, wide, free, n);
    let thin = id_of(&a, narrow, if free == 0 { 0 } else { 1 }, n);
    let mut conns = a.w.net.conns_at(n).to_vec();
    conns.retain(|&(x, y)| x != thin && y != thin);
    assert_eq!(a.run(Op::Conns { node: n, conns: conns.clone() }), 0, "{}", a.issues());
    let pair = (thin.min(w), thin.max(w));
    conns.push(pair);
    assert_eq!(a.run(Op::Conns { node: n, conns }), 0, "{}", a.issues());
    assert!(a.w.net.conns_at(n).contains(&pair));
    assert_meet(&a, n);
}

#[test]
fn t6726_a_join_its_rail_cannot_reach_is_left_out() {
    let (mut a, n, wide, narrow) = three_to_two();
    let before = a.w.net.conns_at(n).to_vec();
    let mut conns = before.clone();
    // The other narrow rail is one track away from the wide rail's existing partner.
    let left = id_of(&a, narrow, 0, n);
    let right = id_of(&a, narrow, 1, n);
    let (x, y) = before[0];
    let (u, v) = if x == left || x == right { (y, x) } else { (x, y) };
    assert!((0..3).any(|s| id_of(&a, wide, s, n) == u));
    let other = if v == left { right } else { left };
    let pair = (u.min(other), u.max(other));
    assert!(!before.contains(&pair));
    conns.push(pair);
    assert_eq!(a.run(Op::Conns { node: n, conns }), 0, "{}", a.issues());
    assert_eq!(a.w.net.conns_at(n), before);
    assert_meet(&a, n);
}
