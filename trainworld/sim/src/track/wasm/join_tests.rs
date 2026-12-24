use super::*;
use crate::track::ends::MEET_M;

fn assert_meet(a: &TrackApi, node: u32) {
    let net = &a.w.net;
    let ends = net.node_ends(node);
    let pos = |id| net.end_pos_m(node, ends.iter().find(|e| e.at.id == id).unwrap()).node_left_m();
    assert!(!net.conns_at(node).is_empty());
    for &(x, y) in net.conns_at(node) {
        assert!((pos(x) - pos(y)).abs() <= MEET_M, "{node}: {x} at {} vs {y} at {}", pos(x), pos(y));
    }
}

fn three_to_two() -> (TrackApi, u32, u32, u32) {
    let mut a = api();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 3, false), 0, "{}", a.issues());
    let n = node_near(&a, 2000.0, 0.0);
    a.set_route_join(&[2000.0, 0.0, f64::NAN, f64::NAN]);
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
    let pair = (thin.min(w), thin.max(w));
    conns.push(pair);
    assert_eq!(a.run(Op::Conns { node: n, conns }), 0, "{}", a.issues());
    assert!(a.w.net.conns_at(n).contains(&pair));
    assert_meet(&a, n);
}

#[test]
fn t7118_an_edit_joins_rails_that_meet() {
    let mut a = api();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let n = node_near(&a, 2000.0, 0.0);
    assert_eq!(a.add_route(&ends(at_node(&a, n), free(4000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let before = a.w.net.conns_at(n).to_vec();
    assert_eq!(before.len(), 2);
    let cut = before[..1].to_vec();
    assert_eq!(a.run(Op::Conns { node: n, conns: cut }), 0, "{}", a.issues());
    assert_eq!(a.w.net.conns_at(n), &before[..]);
}

#[test]
fn t7118_a_merge_that_meets_is_joined() {
    let mut a = api();
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(2000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let n = node_near(&a, 2000.0, 0.0);
    assert_eq!(a.add_route(&ends(at_node(&a, n), free(4000.0, 0.0)), &[], 4, false), 0, "{}", a.issues());
    let double = piece(&a, node_near(&a, 0.0, 0.0), n);
    let quad = piece_to(&a, n, 4000.0, 0.0);
    let before = a.w.net.conns_at(n).to_vec();
    assert_eq!(before.len(), 4, "quad off double end starts with 4 pairs: {before:?}");
    let outer = id_of(&a, quad, 0, n);
    let cut: Vec<(u32, u32)> = before.iter().copied().filter(|&(u, v)| u != outer && v != outer).collect();
    assert_eq!(cut.len(), 3, "removing outer quad track's pair leaves 3: {cut:?}");
    assert_eq!(a.run(Op::Conns { node: n, conns: cut }), 0, "{}", a.issues());
    assert_eq!(a.w.net.conns_at(n), &before[..]);
    let m = moves(&a, n);
    assert!(
        m.iter().any(|&(u, v)| (u == (quad, 0) && v.0 == double) || (v == (quad, 0) && u.0 == double)),
        "outer quad track has a move onto double: got {m:?}"
    );
}

#[test]
fn t7209_a_hand_linked_end_that_meets_is_joined() {
    use crate::track::tracks::Join;
    let (mut a, n, wide, _narrow) = three_to_two();
    let end_w = if a.w.net.edge_a[wide as usize] == n { 0 } else { 1 };
    let before = a.w.net.conns_at(n).to_vec();
    assert_eq!(before.len(), 2, "three_to_two starts with 2 pairs: {before:?}");
    a.unchecked(|a| {
        let d = a.w.net.edge_data(wide).unwrap();
        let mut tracks = d.tracks.clone();
        for r in tracks.recs_mut() {
            r.join[end_w] = Join::Link;
        }
        a.w.apply(crate::track::wasm::test_util::from_old_save(wide, EdgeData { tracks, ..d })).unwrap();
    });
    assert_eq!(a.w.net.conns_at(n), &before[..]);
    let mid = id_of(&a, wide, 1, n);
    let cut: Vec<(u32, u32)> = before.iter().copied().filter(|&(u, v)| u == mid || v == mid).collect();
    assert!(cut.len() < before.len(), "removing outer pairs leaves fewer pairs: {cut:?} vs {before:?}");
    assert_eq!(a.run(Op::Conns { node: n, conns: cut }), 0, "{}", a.issues());
    assert_eq!(a.w.net.conns_at(n), &before[..]);
    for slot in 0..3 {
        assert_eq!(a.w.net.edge_recs[wide as usize].recs()[slot].join[end_w], Join::Link, "slot {slot} stays Link");
    }
}
