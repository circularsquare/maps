//! T-3103: the flat-junction badge only where moves can cross; T-3092: real flyovers.

use super::*;
use crate::track::capacity::junction_crosses;
use crate::track::wasm::test_util::{api_rich as api, ends, free, live as alive, tool_station};

/// The node nearest (x, y) with 3+ edge ends.
fn junction_near(a: &TrackApi, x: f64, y: f64) -> u32 {
    let n = &a.w.net;
    (0..n.node_count() as u32)
        .filter(|&k| n.node_ok(k) && n.node_ports[k as usize].n >= 3)
        .min_by(|&p, &q| {
            let d = |k: u32| (n.node_x[k as usize] - x).hypot(n.node_y[k as usize] - y);
            d(p).total_cmp(&d(q))
        })
        .unwrap()
}
/// The flags column of `nodes_info` for node `k`.
fn flags(a: &TrackApi, k: u32) -> u8 {
    a.nodes_info().chunks_exact(10).find(|c| c[0] == k as f64).unwrap()[6] as u8
}

/// A main from (0, y) to (3000, y) of `main` tracks, and a branch of `branch` tracks leaving it at
/// x = 1000 for (2000, y - 600) (to the right looking along the main); the junction.
fn y_junction(a: &mut TrackApi, y: f64, main: u8, branch: u8) -> u32 {
    assert_eq!(a.add_route(&ends(free(0.0, y), free(3000.0, y)), &[], main, false), 0, "{}", a.issues());
    let e = *alive(a).iter().find(|&&e| a.w.net.project(e, 1000.0, y).1 < 1.0).unwrap();
    assert_eq!(a.add_route(&ends([2.0, e as f64, 1000.0, y, 0.0], free(2000.0, y - 600.0)), &[], branch, false), 0, "{}", a.issues());
    junction_near(a, 1000.0, y)
}

#[test]
fn t3103_badge_only_where_moves_cross() {
    let mut a = api();
    // double track splitting: one direction's branch move crosses the other's main track,
    // but with no active running lines the map badge flag stays 0 (T-5204)
    let j = y_junction(&mut a, 0.0, 2, 2);
    assert!(junction_crosses(&a.w.net, j));
    assert_eq!(flags(&a, j) & 2, 0);
    assert_eq!(flags(&a, j) & 16, 16);
    // T-3137: a single stub off double track joins the track on its own side, so runs one way and
    // crosses nothing; a station at its end makes it a two-way branch, whose trains back cross
    let j = y_junction(&mut a, 3000.0, 2, 1);
    assert!(!junction_crosses(&a.w.net, j));
    // (the stub's track ends at the click, its centre line 2 m off it: T-4727)
    let end = *dead_ends(&a).iter().find(|&&n| (a.w.net.node_x[n as usize] - 2000.0).hypot(a.w.net.node_y[n as usize] - 2400.0) < 3.0).unwrap();
    tool_station(&mut a, end, 200, "Branch");
    // T-5121: no automatic single-lead crossover to the far track, so no move crosses
    assert!(!junction_crosses(&a.w.net, j));
    // joined to the far track, the stub's one way crosses the near one
    assert_eq!(a.add_route(&ends(free(0.0, 15000.0), free(3000.0, 15000.0)), &[], 2, false), 0, "{}", a.issues());
    let e = *alive(&a).iter().find(|&&e| a.w.net.project(e, 1000.0, 15000.0).1 < 1.0).unwrap();
    a.set_route_join(&[1000.0, 15002.0, f64::NAN, f64::NAN]);
    assert_eq!(a.add_route(&ends([2.0, e as f64, 1000.0, 15000.0, 0.0], free(2000.0, 14400.0)), &[], 1, false), 0, "{}", a.issues());
    assert_eq!(a.w.net.end_join(a.route_pieces[0] << 1), Join::Link, "linked to the north track");
    assert!(junction_crosses(&a.w.net, junction_near(&a, 1000.0, 15000.0)));
    // single track throughout: every move shares the one track; merges only
    let j = y_junction(&mut a, 6000.0, 1, 1);
    assert!(!junction_crosses(&a.w.net, j));
    assert_eq!(flags(&a, j), 0);
    // The near-track branch cannot cross unless its link changes.
    let j = y_junction(&mut a, 9000.0, 2, 1);
    let leg = a.w.net.node_ports[j as usize].ends().iter().map(|&c| c >> 1).find(|&e| a.w.net.edge_tracks[e as usize] == 1).unwrap();
    let pairs = a.w.net.conns_at(j).to_vec();
    assert!(!pairs.is_empty());
    let mut crossing = vec![];
    for dir in [1, 2] {
        assert_eq!(a.set_edge_oneway(leg, dir), 0, "{}", a.issues());
        assert_eq!(a.w.net.conns_at(j), pairs);
        crossing.push(junction_crosses(&a.w.net, j));
    }
    assert_eq!(crossing, [false, false]);
    // a flying junction has no badge
    let j = y_junction(&mut a, 12000.0, 2, 2);
    assert_eq!(a.set_flying(j, true), 0, "{}", a.issues());
    assert_eq!(flags(&a, j), 1);

    // a branch whose rails cross the main's only past the node's first 200 m, or past its own first piece
    let (r, th) = (7183.0, 0.1_f64);
    let t = r * (th / 2.0).tan();
    let y = 18000.0;
    assert_eq!(a.add_route(&ends(free(0.0, y), free(3000.0, y)), &[], 2, false), 0, "{}", a.issues());
    let e = *alive(&a).iter().find(|&&e| a.w.net.project(e, 1000.0, y).1 < 1.0).unwrap();
    let to = free(1000.0 + t + 800.0 * th.cos(), y - 800.0 * th.sin());
    assert_eq!(a.add_route(&ends([2.0, e as f64, 1000.0, y, 0.0], to), &[1000.0 + t, y, r, 0.0], 2, false), 0, "{}", a.issues());
    let slow = junction_near(&a, 1000.0, y);

    let y = 21000.0;
    assert_eq!(a.add_route(&ends(free(0.0, y), free(3000.0, y)), &[], 2, false), 0, "{}", a.issues());
    let e = *alive(&a).iter().find(|&&e| a.w.net.project(e, 1000.0, y).1 < 1.0).unwrap();
    assert_eq!(a.add_route(&ends([2.0, e as f64, 1000.0, y, 0.0], free(1050.0, y - 3.0)), &[], 2, false), 0, "{}", a.issues());
    let joint = test_util::node_near(&a, 1050.0, y - 3.0);
    assert_eq!(a.add_route(&ends(test_util::at_node(&a, joint), free(2000.0, y - 600.0)), &[], 2, false), 0, "{}", a.issues());
    let short = junction_near(&a, 1000.0, y);

    assert_eq!([slow, short].map(|j| junction_crosses(&a.w.net, j)), [true; 2], "a gentle branch, a short first piece");
}

/// Every node with 3+ edge ends.
fn junctions(a: &TrackApi) -> Vec<u32> {
    let n = &a.w.net;
    (0..n.node_count() as u32).filter(|&k| n.node_ok(k) && n.node_ports[k as usize].n >= 3).collect()
}
fn dead_ends(a: &TrackApi) -> Vec<u32> {
    let n = &a.w.net;
    (0..n.node_count() as u32).filter(|&k| n.node_ok(k) && n.node_ports[k as usize].n == 1).collect()
}

/// A double main from (-3000, y) to (5000, y), and a double branch drawn with ramps on and real
/// flyovers from x = 1000 for (3500, y + side 1500).
fn flyover_y(a: &mut TrackApi, y: f64, side: f64, to: (f64, f64)) -> u32 {
    assert_eq!(a.add_route(&ends(free(-3000.0, y), free(5000.0, y)), &[], 2, false), 0, "{}", a.issues());
    let e = *alive(a).iter().find(|&&e| a.w.net.project(e, 1000.0, y).1 < 1.0).unwrap();
    a.set_route_ramp(true);
    let r = a.add_route(&ends([2.0, e as f64, 1000.0, y, 0.0], free(to.0, y + side * to.1)), &[], 2, true);
    a.set_route_ramp(false);
    r
}

#[test]
fn t3092_flyover_lays_two_one_way_legs() {
    // T-3117: also long straight branches, J3 on the straight
    for (right_hand, side, to) in [(true, 1.0, (3500.0, 1500.0)), (true, -1.0, (3500.0, 1500.0)), (false, 1.0, (3500.0, 1500.0)), (true, 1.0, (9000.0, 2500.0)), (true, -1.0, (4000.0, 4000.0))] {
        let mut a = TrackApi::new(-73.985, 40.758, right_hand);
        a.set_cash(1e9);
        assert_eq!(flyover_y(&mut a, 0.0, side, to), 0, "{}", a.issues());
        assert_eq!(a.route_flyovers_flat(), 0, "right hand {right_hand}, side {side}, to {to:?}");
        let net = &a.w.net;
        let js = junctions(&a);
        assert_eq!(js.len(), 2, "J, where both legs leave the main, and J3");
        for &j in &js {
            assert!(!junction_crosses(net, j), "right hand {right_hand}, side {side}: moves cross at {j}");
            assert!(!net.node_flying[j as usize]);
        }
        // T-3120: J is the point clicked
        assert!(js.iter().any(|&j| (net.node_x[j as usize] - 1000.0).abs() < 1.0 && net.node_y[j as usize].abs() < 1.0 && net.node_ports[j as usize].n == 4));
        let singles: Vec<u32> = alive(&a).into_iter().filter(|&e| net.edge_tracks[e as usize] == 1).collect();
        assert!(singles.len() >= 2 && singles.iter().all(|&e| net.oneway_of(e) != 0), "{singles:?}");
        // the leg goes a level up over the main
        let up = singles.iter().any(|&e| net.edge_vert(e).iter().any(|v| v[1] >= LEVEL_H - 0.01));
        assert!(up, "the crossing leg is ramped");
        // T-3117, T-3120: from J3 the leg only parts from the plain leg, to GAP, and stays that far
        // or more until it nears the main
        let leg = *singles.iter().find(|&&e| net.edge_vert(e).iter().any(|v| v[1] >= LEVEL_H - 0.01)).unwrap();
        let len = net.edge_len[leg as usize];
        let k = net.k_at(0.0);
        let gap = |s: f64| {
            let (x, y, _) = geom::pos_at(net.edge_pieces(leg), len - s);
            singles.iter().filter(|&&e| e != leg).map(|&e| net.project(e, x, y).1).fold(f64::MAX, f64::min) / k
        };
        let mut was: f64 = 0.0;
        let mut s = 2.0;
        while s < 200.0 {
            let g = gap(s);
            assert!(g >= was.min(flyover::GAP - 0.5) - 0.01, "to {to:?}: the legs close in {s} m from J3: {g} after {was}");
            was = was.max(g);
            s += 2.0;
        }
        assert!(was >= flyover::GAP - 0.5, "to {to:?}: the legs part to {was} m");
        assert_eq!(net.crossings.iter().filter(|c| matches!(c.kind, CrossKind::Flat(_) | CrossKind::Bad)).count(), 0, "to {to:?}: {:?}", net.crossings);
        // a line from the main's west end to the branch runs out and back on different legs, and a
        // line along the main meets it at no crossing move
        let ends_ = dead_ends(&a);
        let at = |x: f64, y: f64| *ends_.iter().min_by(|&&p, &&q| {
            let d = |k: u32| (a.w.net.node_x[k as usize] - x).hypot(a.w.net.node_y[k as usize] - y);
            d(p).total_cmp(&d(q))
        }).unwrap();
        let (w, e, b) = (at(-3000.0, 0.0), at(5000.0, 0.0), at(to.0, side * to.1));
        let (w, e, b) = (tool_station(&mut a, w, 200, "W"), tool_station(&mut a, e, 200, "E"), tool_station(&mut a, b, 200, "B"));
        let branch = a.new_line_id();
        assert_eq!(a.set_line_with_trains(branch, &[w, b], 4, 2, 0, 30.0, 180.0, 0, 0, "Branch".into()), 0, "{}", a.issues());
        let main = a.new_line_id();
        assert_eq!(a.set_line_with_trains(main, &[w, e], 4, 2, 0, 30.0, 180.0, 0, 0, "Main".into()), 0, "{}", a.issues());
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        let ls = &a.w.svc.lines[branch as usize];
        let used = |r: usize| -> Vec<u32> { ls.runs[r].piece_path(&a.w.net).iter().map(|&p| crate::track::net::path_edge(p)).filter(|e| a.w.net.edge_tracks[*e as usize] == 1).collect() };
        let (out, back) = (used(0), used(1));
        assert!(!out.is_empty() && !back.is_empty());
        assert!(out.iter().all(|e| !back.contains(e)), "each direction its own leg: {out:?} {back:?}");
        assert!(crate::track::capacity::move_conflicts(&a.w.net, &a.w.svc.lines).is_empty());
    }
}
