//! T-3103: the flat-junction badge only where moves can cross; T-3092: real flyovers.

use super::*;
use crate::track::capacity::junction_crosses;
use crate::track::wasm::test_util::{api_rich as api, ends, free, live as alive, node_near, tool_station};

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
        assert_eq!(a.set_edges_oneway(&[leg], &[dir]), 0, "{}", a.issues());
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
        assert_eq!(a.set_line_with_trains(branch, &[w, b], 4, 2, 0, 0, 0, "Branch".into()), 0, "{}", a.issues());
        let main = a.new_line_id();
        assert_eq!(a.set_line_with_trains(main, &[w, e], 4, 2, 0, 0, 0, "Main".into()), 0, "{}", a.issues());
        assert_eq!(a.construct_all(), 0, "{}", a.issues());
        let ls = &a.w.svc.lines[branch as usize];
        let used = |r: usize| -> Vec<u32> { ls.runs[r].piece_path(&a.w.net).iter().map(|&p| crate::track::net::path_edge(p)).filter(|e| a.w.net.edge_tracks[*e as usize] == 1).collect() };
        let (out, back) = (used(0), used(1));
        assert!(!out.is_empty() && !back.is_empty());
        assert!(out.iter().all(|e| !back.contains(e)), "each direction its own leg: {out:?} {back:?}");
        assert!(crate::track::capacity::move_conflicts(&a.w.net, &a.w.svc.lines).is_empty());
    }
    t8221_flyovers_go_to_the_branchs_level();
}

/// The rows of T-8221: a branch that ends on another level than the main has both its legs ramp once, to the first level
/// that way, and meet there. Where that doesn't fit, or it ends on the main's level, the crossing leg goes over and back.
fn t8221_flyovers_go_to_the_branchs_level() {
    let world = |right_hand: bool| {
        let mut a = TrackApi::new(-73.985, 40.758, right_hand);
        a.set_cash(1e9);
        a.set_auto_crossovers(false);
        a
    };
    let to = |x: f64, y: f64, level: f64| [0.0, 0.0, x, y, level];
    let double = |a: &mut TrackApi, from: [f64; 5], end: [f64; 5]| {
        assert_eq!(a.add_route(&ends(from, end), &[], 2, false), 0, "{}", a.issues());
        a.route_pieces[0]
    };
    // Draws a branch with flyovers on, `into` the main or out of it, and gives the crossing leg and the route's pieces
    // from the main on, each with its ramps as it goes from there, m from its near end, and the levels they reach.
    type Laid = Vec<(f64, f64, i8)>;
    let from_main = |a: &TrackApi, e: u32, at: u32| -> Laid {
        let l = a.w.net.edge_line(e);
        let l = if a.w.net.edge_a[e as usize] == at { l } else { l.flipped(a.w.net.edge_len[e as usize]) };
        l.ramps.iter().map(|r| (r.span().0, r.span().1, r.to.whole())).collect()
    };
    let draw = |a: &mut TrackApi, main: u32, level: f64, far: [f64; 5], into: bool| {
        let near = [2.0, main as f64, 1000.0, 0.0, level];
        let line = if into { ends(far, near) } else { ends(near, far) };
        a.set_route_ramp(true);
        let shown = a.preview_route(&line, &[], 2, true)[0];
        let labels = a.preview_ramp_labels();
        let r = a.add_route(&line, &[], 2, true);
        a.set_route_ramp(false);
        assert_eq!((shown, r, a.route_flyovers_flat()), (1.0, 0, 0), "to {far:?}, into {into}: {}", a.issues());
        labels
    };
    // The junction at the main, J3, the plain leg, the crossing leg and the rest of the route.
    let parts = |a: &TrackApi| {
        let net = &a.w.net;
        let leg = a.route_flyover_edges[1];
        let j = junction_near(a, 1000.0, 0.0);
        let j3 = if net.edge_a[leg as usize] == j { net.edge_b[leg as usize] } else { net.edge_a[leg as usize] };
        let at = |e: u32, n: u32| net.edge_a[e as usize] == n || net.edge_b[e as usize] == n;
        let plain = alive(a).into_iter().find(|&e| e != leg && at(e, j) && at(e, j3)).unwrap();
        let rest = alive(a).into_iter().find(|&e| e != leg && e != plain && at(e, j3)).unwrap();
        for n in [j, j3] {
            assert!(!junction_crosses(net, n), "moves cross at {n}");
        }
        assert!(net.crossings.is_empty(), "{:?}", net.crossings);
        (j, j3, plain, leg, rest)
    };
    let levels = |l: &Laid| l.iter().map(|r| r.2).collect::<Vec<_>>();

    let curve = |a: &mut TrackApi, line: &[f64], pis: &[f64], reverse: bool| -> Laid {
        let before = a.blueprint_cost();
        let preview = a.preview_route(line, pis, 2, false);
        assert_eq!(preview[0], 1.0, "{}", a.issues());
        assert_eq!(a.add_route(line, pis, 2, false), 0, "{}", a.issues());
        assert!((a.blueprint_cost() - before - preview[1]).abs() < 1e-6);
        let net = &a.w.net;
        let drawn = super::draw::preview_route_pieces(net, &a.route_pieces).0;
        assert_eq!(&preview[5 + 4 * preview[3] as usize..], drawn.as_slice());
        let mut pieces = a.route_pieces.clone();
        if reverse {
            pieces.reverse();
        }
        let mut ramps = vec![];
        let mut off = 0.0;
        for e in pieces {
            let start = if reverse { net.edge_b[e as usize] } else { net.edge_a[e as usize] };
            ramps.extend(from_main(a, e, start).into_iter().map(|(s, t, l)| (s + off, t + off, l)));
            off += net.edge_len[e as usize];
        }
        ramps
    };
    for (level, between, both) in [(-1.0, false, false), (-1.0, true, false), (1.0, false, false), (1.0, true, false), (-1.0, true, true)] {
        let [forward, backward] = [false, true].map(|reverse| {
            let mut a = world(true);
            let main = double(&mut a, to(-3000.0, 0.0, level), to(5000.0, 0.0, level));
            let near = [2.0, main as f64, 1000.0, 0.0, level];
            let far = if between {
                let other = double(&mut a, free(0.0, 1500.0), free(6000.0, 1500.0));
                [2.0, other as f64, 3500.0, 1500.0, 0.0]
            } else {
                free(3500.0, 1500.0)
            };
            if both {
                double(&mut a, to(0.0, 400.0, level), to(6000.0, 400.0, level));
            }
            double(&mut a, free(0.0, 1100.0), free(6000.0, 1100.0));
            let line = if reverse { ends(far, near) } else { ends(near, far) };
            a.set_route_ramp(true);
            let ramps = curve(&mut a, &line, &[], reverse);
            let expected = if both { vec![0, -1, 0] } else { vec![0] };
            assert_eq!((levels(&ramps), flat_crossings(&a)), (expected, 0), "level {level}, between {between}, both {both}, reverse {reverse}");
            ramps
        });
        for (f, b) in forward.iter().zip(&backward) {
            assert!((f.0 - b.0).abs() < 0.1 && (f.1 - b.1).abs() < 0.1, "{forward:?} vs {backward:?}");
        }
    }

    for reverse in [false, true] {
        for (enabled, bend) in [(false, -1.0), (true, -1.0), (true, 0.0)] {
            let mut a = world(true);
            double(&mut a, free(3500.0, -600.0), free(3500.0, 1200.0));
            let (near, far) = (to(0.0, 0.0, -1.0), free(4200.0, 600.0));
            let line = if reverse { ends(far, near) } else { ends(near, far) };
            a.set_route_ramp(enabled);
            let ramps = curve(&mut a, &line, &[1400.0, 0.0, 0.0, bend], reverse);
            assert_eq!((levels(&ramps), flat_crossings(&a)), (vec![0], usize::from(!enabled)));
            assert!(a.route_pieces.iter().any(|&e| a.w.net.edge_line(e).v.iter().any(|p| (p.x, p.y) == (1400.0, 0.0))));
            if enabled {
                assert!(ramps[0].0 > 3500.0);
            }
        }

        // The last crossing leaves room for a shorter ramp or none, but the open end must reach ground.
        for curved in [false, true] {
            for short in [false, true] {
                let mut a = world(true);
                let (near, far) = if curved {
                    let main = double(&mut a, to(-3000.0, 0.0, -1.0), to(5000.0, 0.0, -1.0));
                    let y = if short { 1400.0 } else { 1450.0 };
                    double(&mut a, free(0.0, y), free(6000.0, y));
                    ([2.0, main as f64, 1000.0, 0.0, -1.0], free(3500.0, 1500.0))
                } else {
                    let x = if short { 4040.0 } else { 4100.0 };
                    double(&mut a, free(x, -600.0), free(x, 600.0));
                    (to(0.0, 0.0, -1.0), free(4200.0, 0.0))
                };
                let line = if reverse { ends(far, near) } else { ends(near, far) };
                a.set_route_ramp(true);
                let ramps = curve(&mut a, &line, &[], reverse);
                assert_eq!((levels(&ramps), flat_crossings(&a)), (vec![0], usize::from(!short)), "curved {curved}, short {short}, reverse {reverse}");
                if short {
                    assert!(ramps[0].1 - ramps[0].0 < RAMP_PER_LEVEL, "{ramps:?}");
                }
            }
        }

        // Staying down hits the middle double. Going up early instead would move the flat crossing to the first.
        let mut a = world(true);
        let main = double(&mut a, to(-3000.0, 0.0, -1.0), to(5000.0, 0.0, -1.0));
        for (y, level) in [(400.0, 0.0), (900.0, -1.0), (1100.0, 0.0)] {
            double(&mut a, to(0.0, y, level), to(6000.0, y, level));
        }
        let (near, far) = ([2.0, main as f64, 1000.0, 0.0, -1.0], free(3500.0, 1500.0));
        let line = if reverse { ends(far, near) } else { ends(near, far) };
        a.set_route_ramp(true);
        let ramps = curve(&mut a, &line, &[], reverse);
        assert_eq!((levels(&ramps), flat_crossings(&a)), (vec![0], 1));
    }
    let mut a = world(true);
    a.set_route_ramp(true);
    let ramps = curve(&mut a, &ends(free(0.0, 0.0), to(4200.0, 600.0, -1.0)), &[1800.0, 0.0, 0.0, 1.0], false);
    assert_eq!(levels(&ramps), [1, -1]);

    let mut a = world(true);
    double(&mut a, free(3500.0, -600.0), free(3500.0, 1200.0));
    a.set_route_ramp(true);
    let ramps = curve(&mut a, &ends(free(0.0, 0.0), free(4200.0, 600.0)), &[1400.0, 0.0, 0.0, 0.0], false);
    assert_eq!((levels(&ramps), flat_crossings(&a)), (vec![1, 0], 0));

    for gap in [40.0, 900.0] {
        for end in [-1.0, 1.0] {
            for reverse in [false, true] {
                let mut a = world(true);
                for x in [600.0, 600.0 + gap] {
                    double(&mut a, free(x, -600.0), free(x, 600.0));
                }
                let (near, far) = (free(0.0, 0.0), to(4200.0, 0.0, end));
                a.set_route_ramp(true);
                let e = if reverse { double(&mut a, far, near) } else { double(&mut a, near, far) };
                let n = if reverse { a.w.net.edge_b[e as usize] } else { a.w.net.edge_a[e as usize] };
                assert_eq!((levels(&from_main(&a, e, n)), flat_crossings(&a)), (vec![end as i8], 0), "gap {gap}, to {end}, reversed {reverse}");
            }
        }
    }

    // Ground level clears the raised double but would put the route in the river.
    for reverse in [false, true] {
        let mut a = world(true);
        a.w.net.set_water_mask(Box::new(|x: f64, _: f64| (1450.0..1570.0).contains(&x)));
        a.w.reload();
        double(&mut a, to(600.0, -600.0, 1.0), to(600.0, 600.0, 1.0));
        let (high, low) = (to(0.0, 0.0, 1.0), free(4200.0, 0.0));
        a.set_route_ramp(true);
        let e = if reverse { double(&mut a, low, high) } else { double(&mut a, high, low) };
        let n = if reverse { a.w.net.edge_b[e as usize] } else { a.w.net.edge_a[e as usize] };
        assert_eq!((levels(&from_main(&a, e, n)), flat_crossings(&a)), (vec![0, 1, 0], 0), "river, reversed {reverse}");
    }

    // The station's span starts before the 420 m crossing and ends beyond it.
    let mut a = world(true);
    double(&mut a, free(420.0, -600.0), free(420.0, 900.0));
    let station = double(&mut a, free(500.0, -600.0), free(500.0, 900.0));
    assert_eq!(a.add_station(0, station, 500.0, 395.0, 200, "A".into()), 0, "{}", a.issues());
    assert!(a.w.net.stops_cut_on(station).next().is_some());
    assert!(a.w.net.grid.in_box([100.0, -400.0, 900.0, 400.0]).is_some());
    a.set_route_ramp(true);
    let e = double(&mut a, to(0.0, 0.0, 1.0), free(2400.0, 0.0));
    let ramps = a.w.net.ramp_spans(e);
    assert!(ramps.len() == 1 && ramps[0].0 >= 610.0 && flat_crossings(&a) == 0, "{ramps:?}");

    // Staying down would cross the second double flat.
    let mut a = world(true);
    double(&mut a, free(600.0, -600.0), free(600.0, 600.0));
    double(&mut a, to(1400.0, -600.0, -1.0), to(1400.0, 600.0, -1.0));
    a.set_route_ramp(true);
    let e = double(&mut a, free(0.0, 0.0), to(4200.0, 0.0, -1.0));
    assert_eq!((levels(&from_main(&a, e, a.w.net.edge_a[e as usize])), flat_crossings(&a)), (vec![-1, 0, -1], 0));

    let mut a = world(true);
    let main = double(&mut a, free(-200.0, 0.0), free(4200.0, 0.0));
    double(&mut a, free(-200.0, 40.0), free(4200.0, 40.0));
    draw(&mut a, main, 0.0, to(3300.0, 800.0, -1.0), false);
    let (j, _, plain, leg, rest) = parts(&a);
    assert_eq!([plain, leg].map(|e| levels(&from_main(&a, e, j))), [vec![-1], vec![-1]]);
    assert!(a.w.net.ramp_spans(rest).is_empty());

    // (the main's level, the branch's)
    for (level, end) in [(0i8, -1i8), (0, 1), (-1, 0)] {
        for (right_hand, side, into) in [(true, 1.0, false), (true, -1.0, false), (false, 1.0, false), (false, -1.0, false), (true, 1.0, true), (true, -1.0, true), (false, 1.0, true), (false, -1.0, true)] {
            let id = format!("{level} to {end}, right hand {right_hand}, side {side}, into {into}");
            let mut a = world(right_hand);
            let main = double(&mut a, to(-3000.0, 0.0, level as f64), to(5000.0, 0.0, level as f64));
            draw(&mut a, main, level as f64, to(3500.0, side * 1500.0, end as f64), into);
            let (j, j3, plain, leg, rest) = parts(&a);
            let net = &a.w.net;
            assert_eq!((net.node_level[j as usize], net.node_level[j3 as usize]), (Lv::of(level), Lv::of(end)), "{id}");
            assert_eq!([leg, plain].map(|e| levels(&from_main(&a, e, j))), [vec![end], vec![end]], "{id}: one ramp each");
            assert!(from_main(&a, rest, j3).is_empty(), "{id}: level from J3 on");
            // (the route is looked at every 5 m)
            let start = from_main(&a, plain, j)[0].0;
            let y = geom::pos_at(net.edge_pieces(plain), if net.edge_a[plain as usize] == j { start } else { net.edge_len[plain as usize] - start }).1.abs();
            assert!((12.0..13.0).contains(&y), "{id}: the route's ramp starts {y} m off the main");
            let far = other_end(&a, rest, j3);
            assert!((net.node_x[far as usize] - 3500.0).abs() < 0.1 && (net.node_y[far as usize] - side * 1500.0).abs() < 0.1 && net.node_level[far as usize] == Lv::of(end), "{id}: the far end");
            // A line out and back runs on different legs.
            let (w, b) = (node_near(&a, -3000.0, 0.0), far);
            let (w, b) = (tool_station(&mut a, w, 200, "W"), tool_station(&mut a, b, 200, "B"));
            let line = a.new_line_id();
            assert_eq!(a.set_line_with_trains(line, &[w, b], 4, 2, 0, 0, 0, "Branch".into()), 0, "{id}: {}", a.issues());
            assert_eq!(a.construct_all(), 0, "{id}: {}", a.issues());
            let used = [0, 1].map(|r| {
                let path = a.w.svc.lines[line as usize].runs[r].piece_path(&a.w.net);
                let path: Vec<u32> = path.iter().map(|&p| crate::track::net::path_edge(p)).collect();
                [leg, plain].map(|e| path.contains(&e))
            });
            assert!(used == [[true, false], [false, true]] || used == [[false, true], [true, false]], "{id}: {used:?}");
        }
    }

    // A steep branch, with room on the crossing leg to come back up after the main: it stays down.
    let mut a = world(true);
    let main = double(&mut a, free(-3000.0, 0.0), free(5000.0, 0.0));
    draw(&mut a, main, 0.0, to(2500.0, 2500.0, -1.0), false);
    let (j, _, _, leg, _) = parts(&a);
    assert!(a.w.net.edge_len[leg as usize] > 900.0 && levels(&from_main(&a, leg, j)) == [-1], "{:?}", from_main(&a, leg, j));

    // Two levels down: the first of them early, the legs meet, and the rest is where it is drawn without a flyover.
    for into in [false, true] {
        let mut a = world(true);
        let main = double(&mut a, free(-3000.0, 0.0), free(5000.0, 0.0));
        let e = double(&mut a, [2.0, main as f64, 1000.0, 0.0, 0.0], to(3500.0, 1500.0, -2.0));
        let drawn = a.w.net.ramp_spans(e)[0];
        a.undo();
        draw(&mut a, main, 0.0, to(3500.0, 1500.0, -2.0), into);
        let (j, j3, plain, leg, rest) = parts(&a);
        assert_eq!(a.w.net.node_level[j3 as usize], Lv::of(-1));
        assert_eq!([leg, plain].map(|e| levels(&from_main(&a, e, j))), [vec![-1], vec![-1]], "into {into}");
        let (second, off) = (from_main(&a, rest, j3), a.w.net.edge_len[plain as usize]);
        assert!(second.len() == 1 && second[0].2 == -2, "into {into}: {second:?}");
        assert!((second[0].0 + off - (drawn.0 + drawn.1) / 2.0).abs() < 0.1 && (second[0].1 + off - drawn.1).abs() < 0.1, "into {into}: {second:?} past {off}, drawn {drawn:?}");
    }

    // Other track at -1 under the main: over and back, and the route's ramp where it is drawn without a flyover.
    let mut a = world(true);
    let main = double(&mut a, free(-3000.0, 0.0), free(5000.0, 0.0));
    double(&mut a, to(1150.0, 0.0, -1.0), to(4000.0, 0.0, -1.0));
    let e = double(&mut a, [2.0, main as f64, 1000.0, 0.0, 0.0], to(3500.0, 1500.0, -1.0));
    let drawn = a.w.net.ramp_spans(e)[0];
    a.undo();
    draw(&mut a, main, 0.0, to(3500.0, 1500.0, -1.0), false);
    let (j, j3, plain, leg, rest) = parts(&a);
    assert_eq!((levels(&from_main(&a, leg, j)), levels(&from_main(&a, plain, j))), (vec![1, 0], vec![]), "other track at -1");
    let ramp = from_main(&a, rest, j3)[0];
    assert!((ramp.0 + a.w.net.edge_len[plain as usize] - drawn.0).abs() < 0.1, "{ramp:?}, drawn {drawn:?}");

    // To -1 the branch stays on the ground over the double, so only the crossing leg goes over and back.
    // To -2 the early ramp still leaves a flat crossing beyond the second ramp.
    for (x, end, leg_levels, rest_levels, crossed) in [(2800.0, -1i8, vec![1, 0], vec![-1], 0), (2800.0, -2, vec![-1], vec![-2], 1), (2380.0, -1, vec![1, 0], vec![-1], 0)] {
        for into in [false, true] {
            let mut a = world(true);
            let main = double(&mut a, free(-3000.0, 0.0), free(5000.0, 0.0));
            double(&mut a, to(x, 400.0, end as f64), to(x, 1800.0, end as f64));
            draw(&mut a, main, 0.0, to(3500.0, 1500.0, end as f64), into);
            let (leg, j) = (a.route_flyover_edges[1], junction_near(&a, 1000.0, 0.0));
            let j3 = other_end(&a, leg, j);
            let rest = alive(&a).into_iter().find(|&e| e != leg && [a.w.net.edge_a[e as usize], a.w.net.edge_b[e as usize]].contains(&j3) && a.w.net.edge_tracks[e as usize] == 2).unwrap();
            let [to_j3, on] = [from_main(&a, leg, j), from_main(&a, rest, j3)].map(|l| levels(&l));
            assert_eq!((to_j3, on, flat_crossings(&a)), (leg_levels.clone(), rest_levels.clone(), crossed), "crossing track at {end}, {x} m along, into {into}");
        }
    }

    // A double beside the main on the main's level, which the branch crosses on one level as drawn: one ramp on each leg,
    // under it, though 40 m away only a ramp shorter than the drawn one fits before it.
    for y in [40.0, 100.0, 300.0] {
        let mut a = world(true);
        let main = double(&mut a, free(-3000.0, 0.0), free(5000.0, 0.0));
        double(&mut a, free(-1000.0, y), free(5000.0, y));
        let line = ends([2.0, main as f64, 1000.0, 0.0, 0.0], to(3500.0, 1500.0, -1.0));
        assert_eq!(a.add_route(&line, &[], 2, false), 0, "{}", a.issues());
        assert_eq!(flat_crossings(&a), 1, "as drawn");
        a.undo();
        assert_eq!((a.add_route(&line, &[], 2, true), a.route_flyovers_flat()), (0, 0), "{}", a.issues());
        let (leg, j) = (a.route_flyover_edges[1], junction_near(&a, 1000.0, 0.0));
        let rest = from_main(&a, a.route_flyover_edges[0], other_end(&a, leg, j));
        assert_eq!((levels(&from_main(&a, leg, j)), rest.len(), flat_crossings(&a)), (vec![-1], 0, 0), "a double {y} m beside the main");
    }

    // The moved ramp starts no nearer the main than where the route is 12 m off it, though a place 150 m nearer would keep
    // it clear of the ground track it then meets on one level.
    let mut a = world(true);
    let main = double(&mut a, free(-3000.0, 0.0), free(5000.0, 0.0));
    let e = double(&mut a, [2.0, main as f64, 1000.0, 0.0, 0.0], to(4500.0, 250.0, -1.0));
    double(&mut a, to(1300.0, -400.0, 0.0), to(1300.0, 400.0, 0.0));
    let j = junction_near(&a, 1000.0, 0.0);
    let net = &a.w.net;
    let p = net.ports_at(j);
    let at_j = || (0..3).map(|k| (p.end[k] >> 1, p.side[k]));
    let side = at_j().find(|x| x.0 == e).unwrap().1;
    let ahead = at_j().find(|x| x.0 != e && x.1 == side).unwrap().0;
    let (level, d) = flyover::early_ramp(net, [j, e, ahead], side, &[geom::Ramps::of(200, net.edge_kind[e as usize])]).unwrap();
    let d = &d[0];
    assert_eq!((level, d.ramps.len(), d.ramps[0].span().0.round()), (Lv::of(-1), 1, 302.0), "{:?}", d.ramps);

    // Too short for a 200 m ramp before J3: a shorter one, and the preview marks it where it is laid.
    for into in [false, true] {
        let mut a = world(true);
        let main = double(&mut a, free(-3000.0, 0.0), free(5000.0, 0.0));
        let labels = draw(&mut a, main, 0.0, to(1300.0, 60.0, -1.0), into);
        let (j, _, plain, leg, _) = parts(&a);
        let ramp = from_main(&a, plain, j)[0];
        assert_eq!(levels(&from_main(&a, leg, j)), vec![-1], "into {into}");
        assert!((ramp.1 - ramp.0 - 120.0).abs() < 0.1, "into {into}: {ramp:?}");
        let mid = (ramp.0 + ramp.1) / 2.0;
        let mid = if a.w.net.edge_a[plain as usize] == j { mid } else { a.w.net.edge_len[plain as usize] - mid };
        let (x, y, _) = geom::pos_at(a.w.net.edge_pieces(plain), mid);
        assert!(labels.len() == 3 && (labels[0] - x).hypot(labels[1] - y) < 1.0 && labels[2] == 96.0, "into {into}: {labels:?}, laid at {x}, {y}");
    }

    // From one double to another on its level: a flyover at each end.
    let mut a = world(true);
    let main = double(&mut a, free(-3000.0, 0.0), free(5000.0, 0.0));
    let other = double(&mut a, free(-1000.0, 2000.0), free(9000.0, 2000.0));
    a.set_route_ramp(true);
    assert_eq!(a.add_route(&ends([2.0, main as f64, 1000.0, 0.0, 0.0], [2.0, other as f64, 6000.0, 2000.0, 0.0]), &[], 2, true), 0, "{}", a.issues());
    assert_eq!((a.route_flyovers_flat(), a.route_legs.len(), junctions(&a).len()), (0, 2, 4), "a flyover at each end");
    assert!(a.w.net.crossings.is_empty() && junctions(&a).iter().all(|&j| !junction_crosses(&a.w.net, j)));

    // Trains run on through a branch that is given another level, and past the junctions of a flyover drawn on from it to
    // another double, before it is built and after; then a line runs over it.
    for (flying, end) in [(false, 0.0), (true, 0.0), (true, -1.0)] {
        for (level, id) in [(Some(1.0), "a level up"), (None, "a second flyover")] {
            let id = format!("{id}, first flyover {flying}, to {end}");
            let mut a = world(true);
            let main = double(&mut a, free(-3000.0, 0.0), free(5000.0, 0.0));
            double(&mut a, free(-1000.0, 4000.0), free(9000.0, 4000.0));
            a.set_route_ramp(true);
            assert_eq!(a.add_route(&ends([2.0, main as f64, 1000.0, 0.0, 0.0], to(3500.0, 1500.0, end)), &[], 2, flying), 0, "{id}: {}", a.issues());
            let branch = a.route_pieces.iter().chain(&a.route_flyover_edges).copied().max_by(|&x, &y| a.w.net.edge_len[x as usize].total_cmp(&a.w.net.edge_len[y as usize])).unwrap();
            let [w, b, n, e] = [(-3000.0, 0.0, "W"), (3500.0, 1500.0, "B"), (-1000.0, 4000.0, "N"), (9000.0, 4000.0, "E")].map(|(x, y, name)| {
                let at = node_near(&a, x, y);
                tool_station(&mut a, at, 200, name)
            });
            let mut lines = [0; 2];
            for (line, stops) in lines.iter_mut().zip([[w, b], [n, e]]) {
                *line = a.new_line_id();
                assert_eq!(a.set_line_with_trains(*line, &stops, 4, 2, 0, 0, 0, "L".into()), 0, "{id}: {}", a.issues());
            }
            let run = |a: &TrackApi, when: &str| assert!(lines.iter().all(|&l| a.line_running(l) && !a.line_broken(l) && a.w.svc.lines[l as usize].trains[0] == 4), "{id}, {when}");
            assert_eq!(a.construct_all(), 0, "{id}: {}", a.issues());
            run(&a, "at first");
            if let Some(l) = level {
                assert_eq!(a.rebuild_pieces(&[branch], &[b], l, 0, &[]), 0, "{id}: {}", a.issues());
                run(&a, "rebuilt");
                continue;
            }
            // (the lines' turning tracks have cut the double at its ends)
            let other = alive(&a).into_iter().find(|&e| a.w.net.edge_len[e as usize] > 5000.0 && a.w.net.project(e, 7000.0, 4000.0).1 < 1.0).unwrap();
            assert_eq!(a.add_route(&ends([1.0, b as f64, 0.0, 0.0, 0.0], [2.0, other as f64, 7000.0, 4000.0, 0.0]), &[], 2, true), 0, "{id}: {}", a.issues());
            assert_eq!((a.route_flyovers_flat(), a.route_legs.len()), (0, 1), "{id}");
            run(&a, "drawn");
            assert_eq!(a.construct_all(), 0, "{id}: {}", a.issues());
            run(&a, "built");
            assert_eq!(a.set_line_with_trains(lines[0], &[w, b, e], 4, 2, 0, 0, 0, "L".into()), 0, "{id}: {}", a.issues());
            run(&a, "over the new flyover");
        }
    }
}

fn flat_crossings(a: &TrackApi) -> usize {
    a.w.net.crossings.iter().filter(|c| matches!(c.kind, crate::track::net::CrossKind::Flat(_))).count()
}

/// The end of piece `e` that isn't `n`.
fn other_end(a: &TrackApi, e: u32, n: u32) -> u32 {
    let ends = [a.w.net.edge_a[e as usize], a.w.net.edge_b[e as usize]];
    if ends[0] == n { ends[1] } else { ends[0] }
}
