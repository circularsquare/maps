//! T-3956 (track rework stage 3e): single track carried on from one track of a double, merging singles manually, and
//! one track of a double removed.

use super::*;

fn api(right_hand: bool) -> TrackApi {
    let mut a = TrackApi::new(-73.985, 40.758, right_hand);
    a.set_auto_crossovers(false);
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
fn edge_near(a: &TrackApi, x: f64, y: f64) -> u32 {
    let n = &a.w.net;
    (0..n.edge_count() as u32).filter(|&e| n.edge_ok(e)).min_by(|&p, &q| n.project(p, x, y).1.total_cmp(&n.project(q, x, y).1)).unwrap()
}
fn on_edge(a: &TrackApi, x: f64, y: f64) -> [f64; 5] {
    let n = &a.w.net;
    let e = edge_near(a, x, y);
    let (px, py, _) = crate::track::geom::pos_at(n.edge_pieces(e), n.project(e, x, y).0);
    [2.0, e as f64, px, py, 0.0]
}
fn singles(a: &TrackApi) -> Vec<u32> {
    (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 1).collect()
}
/// Piece `e`'s join at its end at node `n` (1 left, 2 right, or 3 linked).
fn join_at(a: &TrackApi, e: u32, n: u32) -> Join {
    a.w.net.end_join(e << 1 | (a.w.net.end_node(e, 1) == n) as u32)
}
/// Track slot of the 2+ track piece across node `n` that single piece `e` is linked to.
fn linked_slot(a: &TrackApi, e: u32, n: u32) -> Option<usize> {
    let w = (a.w.net.end_node(e, 1) == n) as u32;
    a.w.net.linked_ends(e << 1 | w, 0).into_iter().find(|&(o, _)| a.w.net.edge_recs[(o >> 1) as usize].n() >= 2).map(|(_, s)| s)
}
fn station(a: &mut TrackApi, x: f64, y: f64, name: &str) -> u32 {
    let n = node_near(a, x, y);
    let (nx, ny) = (a.w.net.node_x[n as usize], a.w.net.node_y[n as usize]);
    assert_eq!(a.add_station(1, n, nx, ny, 200, name.into()), 0, "{}", a.issues());
    node_near(a, x, y)
}
fn line(a: &mut TrackApi, stops: &[u32]) -> u32 {
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, stops, 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    l
}

/// A double's loose end at (6000, 0), its far end at (0, 0).
fn double_end(right_hand: bool) -> (TrackApi, u32) {
    let mut a = api(right_hand);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(6000.0, 0.0)), &[], 2, false), 0);
    let n = node_near(&a, 6000.0, 0.0);
    (a, n)
}

/// A single from a double's loose end with no point named carries on the track on the side it bends to, never both.
#[test]
fn a_single_from_a_loose_end_takes_the_track_it_bends_to() {
    for right_hand in [true, false] {
        for (to, want_slot) in [((7500.0, 1500.0), 0usize), ((7500.0, -1500.0), 1)] {
            let (mut a, n) = double_end(right_hand);
            assert_eq!(a.add_route(&ends(at_node(&a, n), free(to.0, to.1)), &[], 1, false), 0, "{}", a.issues());
            let s = singles(&a)[0];
            assert_eq!(join_at(&a, s, n), Join::Link, "right hand {right_hand}, to {to:?}");
            assert_eq!(linked_slot(&a, s, n), Some(want_slot), "right hand {right_hand}, to {to:?}");
            assert_ne!(a.w.net.edge_way(s), 0, "it runs one way, the way of its track");
        }
    }
}

/// Each track of a double carried on as its own single: both joined, to different tracks, running opposite ways.
#[test]
fn each_track_of_a_double_extends() {
    for right_hand in [true, false] {
        let (mut a, n) = double_end(right_hand);
        a.set_route_join(&[6000.0, 2.0, f64::NAN, f64::NAN]);
        assert_eq!(a.add_route(&ends(at_node(&a, n), free(8000.0, 800.0)), &[], 1, false), 0, "{}", a.issues());
        a.set_route_join(&[6000.0, -2.0, f64::NAN, f64::NAN]);
        assert_eq!(a.add_route(&ends(at_node(&a, n), free(8000.0, -800.0)), &[], 1, false), 0, "{}", a.issues());
        let s = singles(&a);
        assert_eq!(s.len(), 2);
        let j: Vec<Join> = s.iter().map(|&e| join_at(&a, e, n)).collect();
        let slots: Vec<Option<usize>> = s.iter().map(|&e| linked_slot(&a, e, n)).collect();
        assert!(j.iter().all(|&x| x == Join::Link) && slots[0].is_some() && slots[1].is_some() && slots[0] != slots[1], "right hand {right_hand}: joins {j:?} slots {slots:?}");
        // both run away from or into the node, one each
        let away: Vec<bool> = s.iter().map(|&e| (a.w.net.edge_way(e) == 1) == (a.w.net.end_node(e, 0) == n)).collect();
        assert_ne!(away[0], away[1], "right hand {right_hand}");
    }
}

/// Two singles carried on from a double's tracks and merged manually, the second drawn into the first: a line runs
/// out on one and back on the other.
#[test]
fn two_singles_merge_manually() {
    for right_hand in [true, false] {
        let (mut a, n) = double_end(right_hand);
        let north = if right_hand { 2.0 } else { -2.0 };
        // the first carries on the track trains leave the node by, out to (10000, 0)
        a.set_route_join(&[6000.0, -north, f64::NAN, f64::NAN]);
        assert_eq!(a.add_route(&ends(at_node(&a, n), free(10000.0, 0.0)), &[], 1, false), 0, "{}", a.issues());
        // the second off the other track, round through (7500, 300) and into the first at (9000, 0)
        a.set_route_join(&[6000.0, north, f64::NAN, f64::NAN]);
        let into = on_edge(&a, 9000.0, 0.0);
        assert_eq!(a.add_route(&ends(at_node(&a, n), into), &[7500.0, 300.0 * north.signum(), 0.0, 0.0], 1, false), 0, "{}", a.issues());
        let w = station(&mut a, 0.0, 0.0, "W");
        let e = station(&mut a, 10000.0, 0.0, "E");
        let l = line(&mut a, &[w, e]);
        let net = &a.w.net;
        let path = net.line_path(l).to_vec();
        let back = net.back_path(l).expect("a way back");
        let out: std::collections::HashSet<u32> = path.iter().map(|&p| crate::track::net::path_edge(p)).collect();
        let home: std::collections::HashSet<u32> = back.iter().map(|&p| crate::track::net::path_edge(p)).collect();
        let only_out = out.difference(&home).count();
        let only_back = home.difference(&out).count();
        assert!(only_out > 0 && only_back > 0, "right hand {right_hand}: out {path:?}, back {back:?}, ways {:?}", singles(&a).iter().map(|&e| (e, net.edge_way(e))).collect::<Vec<_>>());
    }
}

/// One track of a double removed where a line has another way: the line takes it, keeps its way back, and both stay
/// through a save.
#[test]
fn a_line_on_the_removed_track_is_rerouted() {
    for right_hand in [true, false] {
        let mut a = api(right_hand);
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1000.0, 0.0)), &[], 2, false), 0);
        let j1 = node_near(&a, 1000.0, 0.0);
        assert_eq!(a.add_route(&ends(at_node(&a, j1), free(5000.0, 0.0)), &[], 2, false), 0);
        let j2 = node_near(&a, 5000.0, 0.0);
        assert_eq!(a.add_route(&ends(at_node(&a, j2), free(6000.0, 0.0)), &[], 2, false), 0);
        assert_eq!(a.add_route(&ends(at_node(&a, j1), at_node(&a, j2)), &[3000.0, 1500.0, 0.0, 0.0], 2, false), 0, "{}", a.issues());
        let w = station(&mut a, 0.0, 0.0, "W");
        let e = station(&mut a, 6000.0, 0.0, "E");
        let l = line(&mut a, &[w, e]);
        let straight = edge_near(&a, 3000.0, 0.0);
        let entry = *a.w.net.line_path(l).iter().find(|&&p| crate::track::net::path_edge(p) == straight).expect("the line runs the straight way");
        assert_eq!(a.delete_track(straight, crate::track::net::path_dir(entry) as u8), 0, "{}", a.issues());
        let path = a.w.net.line_path(l).to_vec();
        assert!(!path.iter().any(|&p| crate::track::net::path_edge(p) == straight), "right hand {right_hand}: out the other way: {path:?}");
        // (back by the partners of the way out, T-3954)
        let back = a.w.net.back_path(l).expect("a way back");
        let mut b = api(right_hand);
        assert!(b.load(&a.save()));
        assert_eq!(b.w.net.line_path(l), &path[..]);
        let edges_of = |p: &[crate::track::net::PathEntry]| -> Vec<u32> { p.iter().map(|&x| crate::track::net::path_edge(x)).collect() };
        assert_eq!(b.w.net.back_path(l).as_deref().map(edges_of), Some(edges_of(&back)));
        assert!(b.w.net.check_line(l).is_ok());
        assert_eq!(b.w.net.edge_tracks[straight as usize], 1);
    }
}

/// One track of a double removed: the piece is single track running the other track's way, joined to its side at a
/// node of double track; a line that needs the removed track is refused, naming it.
#[test]
fn one_track_of_a_double_removed() {
    for right_hand in [true, false] {
        let mut a = api(right_hand);
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(3000.0, 0.0)), &[], 2, false), 0);
        let m = node_near(&a, 3000.0, 0.0);
        assert_eq!(a.add_route(&ends(at_node(&a, m), free(6000.0, 0.0)), &[], 2, false), 0);
        let e = edge_near(&a, 1500.0, 0.0);
        for dir in [0u8, 1] {
            let mut b = api(right_hand);
            assert!(b.load(&a.save()));
            assert_eq!(b.delete_track(e, dir), 0, "{}", b.issues());
            let net = &b.w.net;
            assert_eq!(net.edge_tracks[e as usize], 1);
            assert_eq!(net.edge_way(e), if dir == 0 { 2 } else { 1 }, "the other track's way");
            let c = e << 1 | (net.end_node(e, 1) == m) as u32;
            assert!(net.join_applies(c), "edge {e} ends {} {}, m {m} ports {:?}", net.end_node(e, 0), net.end_node(e, 1), net.node_ports[m as usize].ends());
            assert_eq!(net.join_away(c), Some((net.edge_way(e) == 1) == (c & 1 == 0)), "joined to the track that runs its way");
            assert_eq!(b.undo(), 0);
            assert_eq!(b.w.net.edge_tracks[e as usize], 2, "one undo");
        }
        let w = station(&mut a, 0.0, 0.0, "W");
        let east = station(&mut a, 6000.0, 0.0, "E");
        let l = line(&mut a, &[w, east]);
        // Re-fetch the mid-span edge: `line` may have split the original edge for a turnback near W.
        let e = edge_near(&a, 1500.0, 0.0);
        // T-5417: deleting one track of a double with a line on it succeeds and reports Broken; undo restores
        assert_eq!(a.delete_track(e, 0), 0, "{}", a.issues());
        assert!(a.line_broken(l));
        assert_eq!(a.edit_impact(), vec![l as f64, 1.0, 0.0]);
        assert_eq!(a.undo(), 0);
        assert_eq!(a.w.net.edge_tracks[e as usize], 2, "undo restores");
        assert_eq!(a.delete_track(singles(&a).first().copied().unwrap_or(u32::MAX), 0), 1);
    }
}
