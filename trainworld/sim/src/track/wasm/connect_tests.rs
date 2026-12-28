use super::*;
use crate::track::compile::{WAY_AB, WAY_BA};
use crate::track::net::{path_edge, path_key, PathEntry};
use crate::track::wasm::test_util::{api_rich_side as api, at_node, dist_to, ends, free, node_near, plat_of};

fn outer_single() -> (TrackApi, u32, u32) {
    let mut a = api(true);
    assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(6000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
    let host = a.route_pieces[0];
    let joint = node_near(&a, 6000.0, 0.0);
    a.set_route_join(&[6000.0, 2.0, f64::NAN, f64::NAN]);
    assert_eq!(a.add_route(&ends(at_node(&a, joint), free(8000.0, 800.0)), &[], 1, false), 0, "{}", a.issues());
    let single = a.route_pieces[0];
    assert_eq!(a.w.net.linked_ends(single << 1, 0), vec![(host << 1 | 1, 0)]);
    (a, host, single)
}

#[test]
fn t6580_a_single_keeps_its_end_when_its_track_goes() {
    let (mut a, host, single) = outer_single();
    let key = a.w.net.edge_recs[single as usize].recs()[0].key;
    let sample = |a: &TrackApi| {
        let rail = a.w.net.rail(single, key);
        let steps = (rail.len() / 5.0).ceil() as usize;
        (0..=steps).map(|i| rail.point(rail.len() * i as f64 / steps as f64)).collect::<Vec<_>>()
    };
    let before = sample(&a);
    assert_eq!(a.delete_tracks(&[host], &[0]), 0, "{}", a.issues());
    assert!(a.w.net.linked_ends(single << 1, 0).is_empty());
    assert!(a.loose_track_ends().chunks_exact(3).any(|c| c == [single, 0, 0]));
    let after = sample(&a);
    assert_eq!(before.len(), after.len());
    for (p, q) in before.iter().zip(after) {
        assert!((p[0] - q[0]).hypot(p[1] - q[1]) / a.w.net.k_at(p[1]) <= 1e-3, "{p:?} -> {q:?}");
    }
}

#[test]
fn t6416_four_singles_between_quads_cross_nothing() {
    let mut a = api(true);
    for x in [0.0, 2100.0] {
        assert_eq!(a.add_route(&ends(free(x, 0.0), free(x + 1500.0, 0.0)), &[], 4, false), 0, "{}", a.issues());
    }
    let (l, r) = (node_near(&a, 1500.0, 0.0), node_near(&a, 2100.0, 0.0));
    let left = piece(&a, node_near(&a, 0.0, 0.0), l);
    let right = piece(&a, r, node_near(&a, 3600.0, 0.0));
    let targets = [0, 3, 2, 1].map(|slot: usize| {
        [(left, a.w.net.edge_len[left as usize]), (right, 0.0)].map(|(e, s)| {
            let key = a.w.net.edge_recs[e as usize].recs()[slot].key;
            a.w.net.rail(e, key).point(s)
        })
    });
    for [[x, y, _], [u, v, _]] in targets {
        a.set_route_join(&[x, y, u, v]);
        assert_eq!(a.add_route(&ends(at_node(&a, l), at_node(&a, r)), &[], 1, false), 0, "{}", a.issues());
        a.set_route_join(&[]);
    }
    let n = &a.w.net;
    assert!(n.crossings.is_empty(), "{:?}", n.crossings);
    for v in [l, r] {
        assert!(!crate::track::capacity::junction_crosses(n, v), "false junction at {v}");
    }
    let mut rails = vec![];
    for i in 0..n.edge_count() {
        let e = i as u32;
        if !n.edge_ok(e) || e == left || e == right {
            continue;
        }
        for rec in n.edge_recs[i].recs() {
            let rail = n.rail(e, rec.key);
            rails.push([l, r].map(|node| rail.point(if n.edge_a[i] == node { 0.0 } else { rail.len() })));
        }
    }
    assert_eq!(rails.len(), 4);
    for pair in targets {
        assert!(rails.iter().any(|ends| ends.iter().zip(pair).all(|(p, q)| (p[0] - q[0]).hypot(p[1] - q[1]) < 0.001)), "{pair:?} vs {rails:?}");
    }
    assert_eq!(a.add_route(&ends(free(1600.0, -1000.0), free(2000.0, 1000.0)), &[], 2, false), 0, "{}", a.issues());
    assert_eq!(a.w.net.crossings.len(), 4, "{:?}", a.w.net.crossings);
    for pair in [(2, 6), (3, 6), (4, 6), (5, 6)] {
        let c = a.w.net.crossings.iter().find(|c| (c.e1, c.e2) == pair).unwrap_or_else(|| panic!("missing crossing {pair:?}"));
        assert!(matches!(c.kind, crate::track::net::CrossKind::Flat(_)), "{c:?}");
        assert!((c.x - 1800.0 - c.y / 5.0).abs() < 0.001 && (c.y - a.w.net.line_end(c.e1, 0).1).abs() < 0.001, "{c:?}");
    }
    let found = [0.0, 40.0].map(throat);
    assert_eq!(found, [vec![], vec![]], "moves on tracks 1-3 crossing moves on 4-7, throat straight and curved");
}

/// Seven platform tracks ending at one node: a quad on from tracks 4-7, and singles from 1, 2 and 3 meeting again
/// within 110 m in a double beside it. The quad turns `turn` degrees left, over the end of the singles' own pieces.
/// The track pairs (one of 1-3, one of 4-7) whose moves cross.
fn throat(turn: f64) -> Vec<(usize, usize)> {
    let mut a = api(true);
    let k = kk(a.w.net.frame().scaled(), 0.0);
    let at = |(x, y): (f64, f64)| free(x * k, y * k);
    let (r, th) = (400.0, turn.to_radians());
    assert_eq!(a.add_route(&ends(at((-1200.0, 0.0)), at((0.0, 0.0))), &[], 7, false), 0, "{}", a.issues());
    let n = node_near(&a, 0.0, 0.0);
    let half = r * (th / 2.0).tan();
    let start = 200.0 - half;
    let far = |c: (f64, f64)| (c.0 + 900.0 * th.cos(), c.1 + 900.0 * th.sin());
    let corner = |c: (f64, f64), r: f64| if turn == 0.0 { vec![] } else { vec![c.0 * k, c.1 * k, r * k, 0.0] };
    a.set_route_join(&[0.0, -6.0 * k, f64::NAN, f64::NAN]);
    assert_eq!(a.add_route(&ends(at_node(&a, n), at(far((200.0, -6.0)))), &corner((200.0, -6.0), r), 4, false), 0, "{turn}: {}", a.issues());
    // the double's line runs 14 m left of the quad's, from 110 m out
    let rd = r - 14.0;
    let bent = if turn == 0.0 { 0.0 } else { ((110.0 - start) / rd).asin() };
    let from = (110.0, 8.0 + rd * (1.0 - bent.cos()));
    let leg = rd * ((th - bent) / 2.0).tan();
    let mid = (from.0 + leg * bent.cos(), from.1 + leg * bent.sin());
    a.set_route_join(&[]);
    assert_eq!(a.add_route(&ends(at(from), at(far(mid))), &corner(mid, rd), 2, false), 0, "{turn}: {}", a.issues());
    let m = node_near(&a, from.0 * k, from.1 * k);
    let mut first = 0;
    for (y, side) in [(12.0, 2.0), (4.0, -2.0)] {
        let to = (from.0 - side * bent.sin(), from.1 + side * bent.cos());
        a.set_route_join(&[0.0, y * k, to.0 * k, to.1 * k]);
        assert_eq!(a.add_route(&ends(at_node(&a, n), at_node(&a, m)), &[], 1, false), 0, "{turn}, {y}: {}", a.issues());
        if side > 0.0 { first = a.route_pieces[0]; }
    }
    let (x, y, _) = a.w.net.track_pos_at(first, a.w.net.edge_recs[first as usize].recs()[0].key, 35.0);
    a.set_route_join(&[0.0, 8.0 * k, f64::NAN, f64::NAN]);
    assert_eq!(a.add_route(&ends(at_node(&a, n), [2.0, first as f64, x, y, 0.0]), &[], 1, false), 0, "{turn}: {}", a.issues());
    a.set_route_join(&[]);
    let e = seven_end(&a, n);
    assert_eq!(a.add_station_as(2, e, -160.0 * k, 0.0, 200, "Throat".into(), super::stations::TEMPLATE_OUTER, 7, -160.0 * k, 0.0), 0, "{turn}: {}", a.issues());

    let net = &a.w.net;
    let e = seven_end(&a, n);
    let nt = net.node_compiled(n);
    let slot = |(i, j): (usize, usize)| [i, j].iter().map(|&i| net.track(nt.ends[i].track)).find(|t| t.piece == e).map(|t| net.edge_recs[e as usize].slot_of(t.key).unwrap() as usize + 1).unwrap();
    let moves: Vec<_> = net.junction_moves(n).map(|m| (slot(m), net.move_ends(n, m))).collect();
    let mut out = vec![];
    for &(s, x) in &moves {
        for &(t, y) in &moves {
            if s <= 3 && t >= 4 && net.moves_cross(n, x, y) {
                out.push((s, t));
            }
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

/// The seven-track piece ending at `n`.
fn seven_end(a: &TrackApi, n: u32) -> u32 {
    a.w.net.node_ports[n as usize].ends().iter().map(|&c| c >> 1).find(|&e| a.w.net.edge_tracks[e as usize] == 7).unwrap()
}

/// The point on track nearest (x, y), as a route end there.
fn on_track(a: &TrackApi, x: f64, y: f64) -> [f64; 5] {
    let n = &a.w.net;
    let e = (0..n.edge_count() as u32).filter(|&e| n.edge_ok(e)).min_by(|&p, &q| n.project(p, x, y).1.total_cmp(&n.project(q, x, y).1)).unwrap();
    [2.0, e as f64, x, y, 0.0]
}
fn piece(a: &TrackApi, m: u32, n: u32) -> u32 {
    let net = &a.w.net;
    (0..net.edge_count() as u32).find(|&e| net.edge_ok(e) && [net.edge_a[e as usize], net.edge_b[e as usize]] == [m, n] && net.edge_tracks[e as usize] >= 2).unwrap()
}

#[test]
fn t6452_a_stroke_lays_each_track_as_a_single_would() {
    use crate::track::params::HEADING_TOL;
    // The stroke's tracks keep their plain spacing around its line all the way.
    let on_its_line = |a: &TrackApi, pieces: &[u32], case: &str| for &e in pieces {
        let recs = &a.w.net.edge_recs[e as usize];
        assert!(recs.eases().is_empty() && recs.recs().iter().all(|t| t.off.is_none()), "{case} piece {e}: {recs:?}");
    };

    let sample_stroke = |a: &TrackApi, pieces: &[u32], slot: usize| -> Vec<[f64; 2]> {
        let net = &a.w.net;
        let mut pts = vec![];
        for &e in pieces {
            let key = net.edge_recs[e as usize].recs()[slot].key;
            let len = net.edge_len[e as usize];
            let steps = (len / 5.0).ceil() as usize;
            for i in 0..=steps {
                let s = (i as f64 * 5.0).min(len);
                let (x, y, _) = net.track_pos_at(e, key, s);
                pts.push([x, y]);
            }
        }
        pts
    };
    let hausdorff_m = |a_pts: &[[f64; 2]], b_pts: &[[f64; 2]], k: f64| -> f64 {
        let one_way = |from: &[[f64; 2]], to: &[[f64; 2]]| {
            from.iter().map(|&p| dist_to(p, to) / k).fold(0.0_f64, f64::max)
        };
        one_way(a_pts, b_pts).max(one_way(b_pts, a_pts))
    };

    // 1 & 2. Double off 8-track lower pair (-12 m) to centred double: straight and with a click at (1800, -40).
    for (tag, click) in [("straight", &[][..]), ("clicked", &[1800.0, -40.0, 0.0, 0.0][..])] {
        let mut a = api(true);
        let k = kk(a.w.net.frame().scaled(), 0.0);
        let pis: Vec<f64> = click.chunks(4).flat_map(|c| [c[0], c[1] * k, c[2], c[3]]).collect();
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1500.0, 0.0)), &[], 8, false), 0, "{tag}: {}", a.issues());
        let bundle = a.route_pieces[0];
        assert_eq!(a.add_route(&ends(free(2100.0, 0.0), free(4000.0, 0.0)), &[], 2, false), 0, "{tag}: {}", a.issues());
        let (l, r) = (node_near(&a, 1500.0, 0.0), node_near(&a, 2100.0, 0.0));
        let far = piece(&a, r, node_near(&a, 4000.0, 0.0));
        a.set_route_join(&[1500.0, -12.0 * k, 2100.0, 0.0]);
        assert_eq!(a.add_route(&ends(at_node(&a, l), at_node(&a, r)), &pis, 2, false), 0, "{tag}: {}", a.issues());
        assert!(!a.issues().contains("NodeHeading"), "{tag}: {}", a.issues());
        let pieces = a.route_pieces.clone();

        // Reference world: one track drawn with the same clicks between loose ends where the pair's middle runs.
        let mut ref_a = api(true);
        for (y, x0, x1) in [(-12.0, 0.0, 1500.0), (0.0, 2100.0, 4000.0)] {
            assert_eq!(ref_a.add_route(&ends(free(x0, y * k), free(x1, y * k)), &[], 1, false), 0, "{tag} ref: {}", ref_a.issues());
        }
        let (rl, rr) = (node_near(&ref_a, 1500.0, -12.0 * k), node_near(&ref_a, 2100.0, 0.0));
        assert_eq!(ref_a.add_route(&ends(at_node(&ref_a, rl), at_node(&ref_a, rr)), &pis, 1, false), 0, "{tag} ref: {}", ref_a.issues());
        let beside = |left: f64| -> Vec<[f64; 2]> {
            let net = &ref_a.w.net;
            ref_a.route_pieces.iter().flat_map(|&e| {
                let (key, len) = (net.edge_recs[e as usize].recs()[0].key, net.edge_len[e as usize]);
                (0..=(len / 5.0).ceil() as usize).map(move |i| {
                    let (x, y, th) = net.track_pos_at(e, key, (i as f64 * 5.0).min(len));
                    let k = net.k_at(y);
                    [x - th.sin() * left * k, y + th.cos() * left * k]
                })
            }).collect()
        };
        let ref_pts_by_slot = [beside(2.0), beside(-2.0)];

        let net = &a.w.net;
        let bundle_len = net.edge_len[bundle as usize];
        for slot in 0..2 {
            let pts = sample_stroke(&a, &pieces, slot);
            let err = hausdorff_m(&pts, &ref_pts_by_slot[slot], k);
            assert!(err < 0.01, "{tag} slot {slot}: rail deviates {err:.4} m from reference single");
            if !click.is_empty() {
                let d_click = dist_to([1800.0, -40.0 * k], &pts) / k;
                assert!(d_click < 15.0, "{tag} slot {slot}: rail passes {d_click:.2} m from click (1800, -40)");
            }

            // Starts on bundle's lower pair (slots 6, 7) and ends on far double within 1 mm, at the joined rail's heading.
            let b_key = net.edge_recs[bundle as usize].recs()[6 + slot].key;
            let (bx, by, bh) = net.track_pos_at(bundle, b_key, bundle_len);
            let k0 = net.edge_recs[pieces[0] as usize].recs()[slot].key;
            let (sx, sy, sh) = net.track_pos_at(pieces[0], k0, 0.0);
            assert!((sx - bx).hypot(sy - by) / k < 0.001, "{tag} slot {slot}: misses bundle rail");
            assert!(geom::wrap(sh - bh).abs() <= HEADING_TOL, "{tag} slot {slot}: start heading off by {}", geom::wrap(sh - bh).abs());

            let f_key = net.edge_recs[far as usize].recs()[slot].key;
            let (fx, fy, fh) = net.track_pos_at(far, f_key, 0.0);
            let last = *pieces.last().unwrap();
            let kl = net.edge_recs[last as usize].recs()[slot].key;
            let (ex, ey, eh) = net.track_pos_at(last, kl, net.edge_len[last as usize]);
            assert!((ex - fx).hypot(ey - fy) / k < 0.001, "{tag} slot {slot}: misses far rail");
            assert!(geom::wrap(eh - fh).abs() <= HEADING_TOL, "{tag} slot {slot}: end heading off by {}", geom::wrap(eh - fh).abs());
        }
        on_its_line(&a, &pieces, tag);
    }

    // 3. Single off a quad's outer track (+6 m) to a centred single.
    {
        let mut a = api(true);
        let k = kk(a.w.net.frame().scaled(), 0.0);
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1500.0, 0.0)), &[], 4, false), 0, "{}", a.issues());
        let quad = a.route_pieces[0];
        assert_eq!(a.add_route(&ends(free(2100.0, 0.0), free(4000.0, 0.0)), &[], 1, false), 0, "{}", a.issues());
        let far = a.route_pieces[0];
        let (q, p) = (node_near(&a, 1500.0, 0.0), node_near(&a, 2100.0, 0.0));
        a.set_route_join(&[1500.0, 6.0 * k, 2100.0, 0.0]);
        assert_eq!(a.add_route(&ends(at_node(&a, q), at_node(&a, p)), &[], 1, false), 0, "{}", a.issues());
        let e = a.route_pieces[0];
        let net = &a.w.net;
        let key = net.edge_recs[e as usize].recs()[0].key;
        let len = net.edge_len[e as usize];
        let q_key = net.edge_recs[quad as usize].recs()[0].key;
        let (qx, qy, qh) = net.track_pos_at(quad, q_key, net.edge_len[quad as usize]);
        let (sx, sy, sh) = net.track_pos_at(e, key, 0.0);
        assert!((sx - qx).hypot(sy - qy) / k < 0.001, "single misses quad outer rail");
        assert!(geom::wrap(sh - qh).abs() <= HEADING_TOL);
        let f_key = net.edge_recs[far as usize].recs()[0].key;
        let (fx, fy, fh) = net.track_pos_at(far, f_key, 0.0);
        let (ex, ey, eh) = net.track_pos_at(e, key, len);
        assert!((ex - fx).hypot(ey - fy) / k < 0.001, "single misses far rail");
        assert!(geom::wrap(eh - fh).abs() <= HEADING_TOL);
        on_its_line(&a, &[e], "single off quad");
    }

    // 4. Single drawn into a 3-way junction node (picked and unpicked) ends on its joined rail.
    for picked in [true, false] {
        let mut a = api(true);
        let k = kk(a.w.net.frame().scaled(), 0.0);
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let west = a.route_pieces[0];
        let j = node_near(&a, 1000.0, 0.0);
        assert_eq!(a.add_route(&ends(at_node(&a, j), free(2000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        assert_eq!(a.add_route(&ends(at_node(&a, j), free(2000.0, 400.0 * k)), &[], 2, false), 0, "{}", a.issues());
        assert_eq!(a.add_route(&ends(free(2200.0, -300.0 * k), free(2600.0, -300.0 * k)), &[], 1, false), 0, "{}", a.issues());
        let s_node = node_near(&a, 2200.0, -300.0 * k);
        let w_key = a.w.net.edge_recs[west as usize].recs()[1].key;
        let (wx, wy, _) = a.w.net.track_pos_at(west, w_key, a.w.net.edge_len[west as usize]);
        if picked {
            a.set_route_join(&[2200.0, -300.0 * k, wx, wy]);
        } else {
            a.set_route_join(&[]);
        }
        assert_eq!(a.add_route(&ends(at_node(&a, s_node), at_node(&a, j)), &[], 1, false), 0, "picked={picked}: {}", a.issues());
        let last = *a.route_pieces.last().unwrap();
        let net = &a.w.net;
        let key = net.edge_recs[last as usize].recs()[0].key;
        let end_w = u32::from(net.edge_b[last as usize] == j);
        let end_s = if end_w == 1 { net.edge_len[last as usize] } else { 0.0 };
        let (ex, ey, _) = net.track_pos_at(last, key, end_s);
        let linked = net.linked_ends(last << 1 | end_w, 0);
        let &(oc, oslot) = linked.iter().find(|&&(oc, _)| (oc >> 1) == west).expect("single must join a rail on west");
        let okey = net.edge_recs[west as usize].recs()[oslot].key;
        let os = if (oc & 1) == 1 { net.edge_len[west as usize] } else { 0.0 };
        let (ox, oy, _) = net.track_pos_at(west, okey, os);
        assert!((ex - ox).hypot(ey - oy) / k < 0.001, "picked={picked}: single misses joined rail slot {oslot} by {:.4} m", (ex - ox).hypot(ey - oy) / k);
        if picked {
            assert!((ox - wx).hypot(oy - wy) / k < 0.001, "picked single joined wrong rail");
        }
    }

    // 5. Two-piece tram stroke (two clicks) off one track of a tram double to a centred tram single: both ends on their rails.
    {
        let mut a = api(true);
        let k = kk(a.w.net.frame().scaled(), 0.0);
        a.set_route_kind(TrackKind::Tram as u8);
        a.set_design_speed(40.0);
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(300.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let tram_d = a.route_pieces[0];
        assert_eq!(a.add_route(&ends(free(900.0, 0.0), free(1200.0, 0.0)), &[], 1, false), 0, "{}", a.issues());
        let tram_s = a.route_pieces[0];
        let (l, r) = (node_near(&a, 300.0, 0.0), node_near(&a, 900.0, 0.0));
        let d_key = a.w.net.edge_recs[tram_d as usize].recs()[0].key;
        let (dx, dy, _) = a.w.net.track_pos_at(tram_d, d_key, a.w.net.edge_len[tram_d as usize]);
        a.set_route_join(&[dx, dy, 900.0, 0.0]);
        assert_eq!(a.add_route(&ends(at_node(&a, l), at_node(&a, r)), &[500.0, 80.0 * k, 0.0, 0.0, 700.0, 80.0 * k, 0.0, 0.0], 1, false), 0, "{}", a.issues());
        let pieces = a.route_pieces.clone();
        assert_eq!(pieces.len(), 2);
        let net = &a.w.net;
        let pts = sample_stroke(&a, &pieces, 0);
        assert!((pts[0][0] - dx).hypot(pts[0][1] - dy) / k < 0.001, "tram misses start rail");
        let s_key = net.edge_recs[tram_s as usize].recs()[0].key;
        let (fx, fy, _) = net.track_pos_at(tram_s, s_key, 0.0);
        let [ex, ey] = *pts.last().unwrap();
        assert!((ex - fx).hypot(ey - fy) / k < 0.001, "tram misses far rail");
        on_its_line(&a, &pieces, "tram");
    }

    // 6. Second double drawn to the same 4-track end joins its free pair cleanly with both ends on their rails.
    {
        let mut a = api(true);
        let k = kk(a.w.net.frame().scaled(), 0.0);
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1500.0, 0.0)), &[], 4, false), 0, "{}", a.issues());
        let quad = a.route_pieces[0];
        let q = node_near(&a, 1500.0, 0.0);
        assert_eq!(a.add_route(&ends(at_node(&a, q), free(2500.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        assert_eq!(a.add_route(&ends(free(2500.0, 400.0 * k), free(3500.0, 400.0 * k)), &[], 2, false), 0, "{}", a.issues());
        let far_n = node_near(&a, 2500.0, 400.0 * k);
        let far = a.route_pieces[0];
        a.set_route_join(&[]);
        assert_eq!(a.add_route(&ends(at_node(&a, q), at_node(&a, far_n)), &[], 2, false), 0, "{}", a.issues());
        let e = a.route_pieces[0];
        let net = &a.w.net;
        for (slot, r) in net.edge_recs[e as usize].recs().iter().enumerate() {
            let (sx, sy, _) = net.track_pos_at(e, r.key, 0.0);
            let linked = net.linked_ends(e << 1, slot);
            let &(oc, oslot) = linked.iter().find(|&&(oc, _)| (oc >> 1) == quad).expect("second double must join quad");
            let q_key = net.edge_recs[quad as usize].recs()[oslot].key;
            let qs = if (oc & 1) == 1 { net.edge_len[quad as usize] } else { 0.0 };
            let (qx, qy, _) = net.track_pos_at(quad, q_key, qs);
            assert!((sx - qx).hypot(sy - qy) / k < 0.001, "second double slot {slot} misses joined quad slot {oslot}");
            let f_key = net.edge_recs[far as usize].recs()[slot].key;
            let (fx, fy, _) = net.track_pos_at(far, f_key, 0.0);
            let (ex, ey, _) = net.track_pos_at(e, r.key, net.edge_len[e as usize]);
            assert!((ex - fx).hypot(ey - fy) / k < 0.001, "second double slot {slot} misses far rail");
        }
    }

    // 7. Three-piece double stroke + corner edit on the middle piece: no rail jumps, headings hold, midpoint stays on blend.
    {
        let mut a = api(true);
        let k = kk(a.w.net.frame().scaled(), 0.0);
        a.set_design_speed(80.0);
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1500.0, 0.0)), &[], 8, false), 0, "{}", a.issues());
        assert_eq!(a.add_route(&ends(free(3000.0, 0.0), free(4000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let (l, r) = (node_near(&a, 1500.0, 0.0), node_near(&a, 3000.0, 0.0));
        a.set_route_join(&[1500.0, -12.0 * k, 3000.0, 0.0]);
        let clicks = [1800.0, -40.0 * k, 0.0, 0.0, 2250.0, -100.0 * k, 0.0, 0.0, 2700.0, -40.0 * k, 0.0, 0.0];
        assert_eq!(a.add_route(&ends(at_node(&a, l), at_node(&a, r)), &clicks, 2, false), 0, "{}", a.issues());
        let pieces = a.route_pieces.clone();
        assert_eq!(pieces.len(), 3, "expected 3-piece double stroke, got {}", pieces.len());
        let mid = pieces[1];
        let mid_before: [f64; 2] = [0, 1].map(|slot| {
            let key = a.w.net.edge_recs[mid as usize].recs()[slot].key;
            a.w.net.track_off_at(mid, key, a.w.net.edge_len[mid as usize] * 0.5).own_line_m()
        });
        let mut pis: Vec<f64> = a.w.net.edge_data(mid).unwrap().pis.iter().flat_map(|p| [p.x, p.y, p.radius]).collect();
        assert!(!pis.is_empty(), "middle piece should have a corner PI");
        pis[1] -= 20.0 * k;
        assert_eq!(a.set_edge_pis(mid, &pis), 0, "corner edit on middle piece: {}", a.issues());
        let net = &a.w.net;
        for w in pieces.windows(2) {
            let (e0, e1) = (w[0], w[1]);
            let len0 = net.edge_len[e0 as usize];
            for slot in 0..2 {
                let k0 = net.edge_recs[e0 as usize].recs()[slot].key;
                let k1 = net.edge_recs[e1 as usize].recs()[slot].key;
                let (x0, y0, h0) = net.track_pos_at(e0, k0, len0);
                let (x1, y1, h1) = net.track_pos_at(e1, k1, 0.0);
                assert!((x0 - x1).hypot(y0 - y1) / k < 0.001, "joint {e0}-{e1} slot {slot} jumped by {:.4} m", (x0 - x1).hypot(y0 - y1) / k);
                assert!(geom::wrap(h0 - h1).abs() <= HEADING_TOL, "joint {e0}-{e1} slot {slot} heading off by {}", geom::wrap(h0 - h1).abs());
            }
        }
        for (slot, &want_mid) in mid_before.iter().enumerate() {
            let key = net.edge_recs[mid as usize].recs()[slot].key;
            let got_mid = net.track_off_at(mid, key, net.edge_len[mid as usize] * 0.5).own_line_m();
            assert!((got_mid - want_mid).abs() < 0.01, "middle piece slot {slot} midpoint drifted: {got_mid:.4} vs {want_mid:.4}");
        }
    }
}

pub(super) use super::addtrack_tests::Scene;

pub(super) fn scene(right_hand: bool) -> (Scene, u32) {
    let (mut s, st_m) = super::addtrack_tests::scene(right_hand);
    for _ in 0..2 {
        assert_eq!(s.a.add_track(&[s.xm], 1), 0, "{}", s.a.issue_kinds());
    }
    (s, st_m)
}

/// The key of the new track (key 2 or 3) of piece `p` running `way`.
pub(super) fn new_key(a: &TrackApi, p: u32, way: u8) -> u8 {
    let net = &a.w.net;
    net.edge_recs[p as usize].recs().iter().zip(net.slot_ways(p)).find(|(r, w)| r.key >= 2 && *w == way).unwrap().0.key
}

/// The join at node `n` of piece `p`'s track keyed `key`.
fn join_at(a: &TrackApi, p: u32, key: u8, n: u32) -> Join {
    let net = &a.w.net;
    let end = if net.edge_a[p as usize] == n { 0 } else { 1 };
    net.edge_recs[p as usize].recs().iter().find(|r| r.key == key).unwrap().join[end]
}

/// Entries from `start` (included) over the network's moves to the first that `goal` takes, fewest first.
fn reach(a: &TrackApi, start: PathEntry, goal: impl Fn(PathEntry) -> bool) -> Option<Vec<PathEntry>> {
    let net = &a.w.net;
    let mut from = std::collections::HashMap::new();
    let mut queue = std::collections::VecDeque::from([start]);
    from.insert(start, start);
    while let Some(p) = queue.pop_front() {
        if goal(p) {
            let mut path = vec![p];
            while *path.last().unwrap() != start {
                path.push(from[path.last().unwrap()]);
            }
            path.reverse();
            return Some(path);
        }
        for (q, _) in net.moves_from(p) {
            if !from.contains_key(&q) {
                from.insert(q, p);
                queue.push_back(q);
            }
        }
    }
    None
}

/// A path from station `from` onto piece `p`'s track keyed `key` (its way `dir`).
fn path_to(a: &TrackApi, from: u32, p: u32, key: u8, dir: u32) -> Option<Vec<PathEntry>> {
    let net = &a.w.net;
    let out = net.node_ports[from as usize].ends()[0];
    let start = net.port_entries(out).next()?;
    reach(a, start, |q| path_edge(q) == p && path_key(q) == key && crate::track::net::path_dir(q) == dir)
}

fn line(a: &mut TrackApi, stops: &[u32]) -> u32 {
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, stops, 4, 2, 0, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    l
}

fn runs(a: &TrackApi, l: u32) -> bool {
    !a.w.net.line_broken[l as usize] && a.w.net.check_line(l).is_ok()
}

/// A single from junction `j` (the pointer `lift` north of it, on the new track there) to the double beyond at
/// (`tx`, its track on the side `ty` names), bowed `bow` north at `cx`.
/// Its piece at the junction.
pub(super) fn connect(a: &mut TrackApi, j: u32, lift: f64, tx: f64, ty: f64, cx: f64, bow: f64) -> u32 {
    let (jx, jy) = (a.w.net.node_x[j as usize], a.w.net.node_y[j as usize]);
    a.set_route_join(&[jx, jy + lift, tx, ty]);
    let to = on_track(a, tx, 0.0);
    assert_eq!(a.add_route(&ends(at_node(a, j), to), &[cx, bow, 0.0, 0.0], 1, false), 0, "{}", a.issues());
    a.route_pieces[0]
}

#[test]
fn t4067_four_tracks_connected_by_singles() {
    for rh in [true, false] {
        let (Scene { mut a, nodes, stations: [st_w, st_e], xm, my }, st_m) = scene(rh);
        let [w, x, _, y, _] = nodes;
        let l = line(&mut a, &[st_w, st_m, st_e]);
        let (east, west) = (new_key(&a, xm, WAY_AB), new_key(&a, xm, WAY_BA));
        assert_eq!((new_key(&a, my, WAY_AB), new_key(&a, my, WAY_BA)), (east, west), "the segment's new tracks carry on at M");
        // (the pair's slots from the north: on the right-hand side the new eastbound one is the inner, slot 1)
        let k = kk(a.w.net.frame().scaled(), a.w.net.node_y[x as usize]);
        let off = |p: u32, key: u8| {
            let net = &a.w.net;
            net.piece_tracks(p).map(|t| net.track(t)).find(|t| t.key == key).unwrap().off.own_line_m() * k
        };
        let (oe, ow) = (off(xm, east), off(xm, west));
        assert!(oe > 0.0 && ow > 0.0, "both north of the centre line: {oe} {ow}");
        for (p, key) in [(xm, east), (xm, west)] {
            assert_eq!(join_at(&a, p, key, x), Join::Loose);
        }
        assert!(path_to(&a, w, xm, east, 0).is_none(), "nothing reaches a loose track");
        let bytes0 = a.save();

        // each new track's end at X and Y to the double's track running its way beyond: eastbound onto the south one
        // west of X, off it east of Y; westbound the north one
        let (s, n) = if rh { (-2.0, 2.0) } else { (2.0, -2.0) };
        let singles = [
            (connect(&mut a, x, oe, 1300.0, s, 1700.0, 60.0), x, xm, east),
            (connect(&mut a, x, ow, 900.0, n, 1400.0, 150.0), x, xm, west),
            (connect(&mut a, y, oe, 6700.0, s, 6300.0, 60.0), y, my, east),
            (connect(&mut a, y, ow, 7100.0, n, 6600.0, 150.0), y, my, west),
        ];
        // each single runs the way of the track it is linked to, and is drawn meeting it at the junction
        for &(sp, j, p, key) in &singles {
            let net = &a.w.net;
            let end = if net.edge_a[sp as usize] == j { 0 } else { 1 };
            // trains leave the junction on the eastbound track at X and come in on it at Y; the westbound the other way
            let out_of_single = (key == east) == (j == x);
            assert_eq!(net.edge_way(sp), if out_of_single == (end == 1) { 1 } else { 2 }, "single {sp} one way, into or out of its junction");
            let at = |e: u32, key: u8| net.track_pos_at(e, key, if net.edge_a[e as usize] == j { 0.0 } else { net.edge_len[e as usize] });
            let ((x, y, _), (u, v, _)) = (at(sp, net.edge_recs[sp as usize].recs()[0].key), at(p, key));
            assert!((x - u).hypot(y - v) / k < 1e-3, "drawn meeting its track");
        }
        let links: Vec<Join> = [(xm, east, x), (xm, west, x), (my, east, y), (my, west, y)].iter().map(|&(p, k, n)| join_at(&a, p, k, n)).collect();
        assert!(links.iter().all(|j| j.is_link()), "{links:?}");
        // each junction holds its pairs: the node's ends all have ids, the four new ones paired with their single
        for n in [x, y] {
            assert!(a.w.net.node_ends(n).iter().all(|e| e.at.id != 0) && a.w.net.conns_at(n).len() >= 2, "{:?}", a.w.net.conns_at(n));
        }
        // the old tracks keep their moves: the line through M (its path cut at the singles' turnouts) still runs on them
        assert!(runs(&a, l));
        assert!(a.w.net.line_path(l).iter().all(|&p| ![xm, my].contains(&path_edge(p)) || path_key(p) < 2));

        // lines set on the new tracks run, each way on its own new track (closing the cycle over l's turnbacks at W and E)
        let l_fwd = a.w.net.line_path(l).to_vec();
        let l_bwd = a.w.net.back_path(l).unwrap();
        let via = |base: &[PathEntry], p: u32, key: u8, dir: u32| -> Option<Vec<PathEntry>> {
            let end = *base.last()?;
            for i in 0..base.len() {
                if let Some(mut leg) = reach(&a, base[i], |q| path_edge(q) == p && path_key(q) == key && crate::track::net::path_dir(q) == dir) {
                    if let Some(rest) = reach(&a, *leg.last().unwrap(), |q| q == end) {
                        leg.extend(&rest[1..]);
                        let mut full = base[..i].to_vec();
                        full.extend(leg);
                        return Some(full);
                    }
                }
            }
            None
        };
        let east_path = via(&l_fwd, xm, east, 0).expect("eastbound on the new track");
        let west_path = via(&l_bwd, my, west, 1).expect("westbound on the new track");
        for (stops, p, back, key) in [([st_w, st_e], east_path.clone(), west_path.clone(), east), ([st_e, st_w], west_path, east_path, west)] {
            let l2 = line(&mut a, &stops);
            let mut d = a.w.net.line_data(l2).unwrap();
            d.path = p;
            let back_stops: Vec<u32> = stops.iter().rev().copied().collect();
            d.back = Some(crate::track::net::RoutedBack { stops: back_stops, path: back });
            assert_eq!(a.run(Op::Line { id: l2, data: Some(d) }), 0, "{}", a.issues());
            assert!(runs(&a, l2), "{:?}", a.w.net.check_line(l2));
            for q in [xm, my] {
                assert!(a.w.net.line_path(l2).iter().any(|&p| path_edge(p) == q && path_key(p) == key), "on the new track");
            }
            assert!(!a.w.svc.lines[l2 as usize].runs.is_empty(), "with runs");
        }

        // saved and loaded the same, the links kept (keys become slots; links name neither)
        let bytes = a.save();
        let mut b = api(rh);
        assert!(b.load(&bytes));
        assert_eq!(b.save(), bytes);
        let lines = a.w.net.line_count() as u32;
        for l in 0..lines {
            if a.w.net.line_ok(l) {
                assert!(runs(&b, l), "line {l} after a load");
            }
        }

        // undone back to before the singles, bytes and all
        let mut undos = 0;
        while a.save() != bytes0 && undos < 8 {
            assert_eq!(a.undo(), 0, "{}", a.issues());
            undos += 1;
        }
        assert_eq!(a.save(), bytes0, "right hand {rh}");
    }
}

/// T-4772 (notes/T-4758.md, "A feeder removed"): an anchor S on X - M with a platform on each of its four tracks, the new
/// eastbound track fed by singles linked at X and Y. Two lines W - S - E stop on the two eastbound platforms, the second
/// on the new track (no line uses it); the single at X deleted, the second line can no longer reach its pick, so it stops
/// on the platform it reaches, still runs, and its pick follows.
#[test]
fn t4772_a_feeder_deleted_moves_a_line_to_the_platform_it_reaches() {
    let (Scene { mut a, nodes, stations: [st_w, st_e], xm, .. }, _) = scene(true);
    let [_, x, _, y, _] = nodes;
    let east = new_key(&a, xm, WAY_AB);
    let k = kk(a.w.net.frame().scaled(), a.w.net.node_y[x as usize]);
    let oe = {
        let net = &a.w.net;
        net.piece_tracks(xm).map(|t| net.track(t)).find(|t| t.key == east).unwrap().off.own_line_m() * k
    };
    let feeder = connect(&mut a, x, oe, 1300.0, -2.0, 1700.0, 60.0);
    connect(&mut a, y, oe, 6700.0, -2.0, 6300.0, 60.0);
    let s = super::plats_tests::anchor_on_every_track(&mut a, xm, 1000.0);
    let old = a.w.net.edge_recs[xm as usize].recs().iter().zip(a.w.net.slot_ways(xm)).find(|(r, w)| r.key < 2 && *w == WAY_AB).unwrap().0.key;
    let pick = |a: &TrackApi, l: u32| plat_of(&a.w.net,l).iter().find(|p| p.0 == s && p.1 == 0).map(|p| p.2);
    let l1 = line(&mut a, &[st_w, s, st_e]);
    let l2 = line(&mut a, &[st_w, s, st_e]);
    assert_eq!(a.platform_stop(l2, s, 0, east as u32), 0, "{}", a.issues());
    assert_eq!(a.set_line_exact(l2, true), 0, "{}", a.issues());
    assert_eq!(a.set_line_exact(l2, false), 0, "{}", a.issues());
    assert!(runs(&a, l1) && runs(&a, l2));
    assert_eq!((pick(&a, l1), pick(&a, l2)), (Some(old), Some(east)), "one line on each eastbound platform: {:?} {:?}", plat_of(&a.w.net,l1), plat_of(&a.w.net,l2));
    assert!(a.w.net.line_path(l2).iter().any(|&p| path_edge(p) == feeder), "the second line comes in over the single");
    assert_eq!(a.delete_edge(feeder), 0, "{}", a.issues());
    assert!(runs(&a, l2), "the second line still runs");
    assert_eq!(pick(&a, l2), Some(old), "on the eastbound platform it reaches: {:?}", plat_of(&a.w.net,l2));
    assert!(a.w.net.line_path(l2).iter().all(|&p| path_edge(p) != feeder));
    assert_eq!(pick(&a, l1), Some(old), "the first line untouched");
}

/// T-8175 (R1): a single drawn alongside another track stays its own piece, never refused or overlapping,
/// with its preview where it is laid, its direction derived from its two ends (R55), a station placed on
/// one single covering both (R92) so a line runs out on one and back on the other, and clean undo.
#[test]
fn t8175_singles_beside_track_stay_own_pieces() {
    let slot_pt = |a: &TrackApi, e: u32, slot: usize, s: f64| -> (f64, f64) {
        let key = a.w.net.edge_recs[e as usize].recs()[slot].key;
        let (x, y, _) = a.w.net.track_pos_at(e, key, s);
        (x, y)
    };
    let sample_rail = |a: &TrackApi, e: u32, key: u8| -> Vec<[f64; 2]> {
        let len = a.w.net.edge_len[e as usize];
        (0..=(len / 5.0).ceil() as usize)
            .map(|i| {
                let (x, y, _) = a.w.net.track_pos_at(e, key, (i as f64 * 5.0).min(len));
                [x, y]
            })
            .collect()
    };
    let assert_rails_apart = |label: &str, a: &TrackApi, e1: u32, k1: u8, e2: u32, k2: u8| {
        let p1 = sample_rail(a, e1, k1);
        let p2 = sample_rail(a, e2, k2);
        let min_gap = p1
            .iter()
            .map(|&pt| dist_to(pt, &p2) / a.w.net.k_at(pt[1]))
            .fold(f64::INFINITY, f64::min);
        assert!(min_gap >= 3.85, "{label}: rails pinch to {min_gap:.4} m");
    };
    let pieces_between = |a: &TrackApi, n0: u32, n1: u32| -> Vec<u32> {
        (0..a.w.net.edge_count() as u32)
            .filter(|&e| {
                a.w.net.edge_ok(e)
                    && ((a.w.net.edge_a[e as usize] == n0 && a.w.net.edge_b[e as usize] == n1)
                        || (a.w.net.edge_a[e as usize] == n1 && a.w.net.edge_b[e as usize] == n0))
            })
            .collect()
    };
    let peers = |a: &TrackApi, node: u32, id: u32| -> Vec<u32> {
        a.w.net
            .conns_at(node)
            .iter()
            .filter_map(|&(u, v)| if u == id { Some(v) } else if v == id { Some(u) } else { None })
            .collect()
    };

    // 1. Shape A: double to quad, 60 m and 600 m gaps, both drawing orders.
    for gap_m in [60.0_f64, 600.0] {
        for (order, first_pair, second_pair) in [
            ("left-then-right", (0usize, 1usize), (1usize, 2usize)),
            ("right-then-left", (1usize, 2usize), (0usize, 1usize)),
        ] {
            let label = format!("shapeA gap={gap_m:.0}m {order}");
            let label = label.as_str();
            let qx = 1500.0 + gap_m;
            let mut a = api(true);
            a.set_quad_by_direction(true);
            assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1500.0, 0.0)), &[], 2, false), 0, "{label}: {}", a.issues());
            assert_eq!(a.add_route(&ends(free(qx, 0.0), free(qx + 1900.0, 0.0)), &[], 4, false), 0, "{label}: {}", a.issues());
            let d_node = node_near(&a, 1500.0, 0.0);
            let q_node = node_near(&a, qx, 0.0);
            let e_dbl = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 2).unwrap();
            let e_quad = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 4).unwrap();
            let dbl_ways = a.w.net.slot_ways(e_dbl);

            let (x0, y0) = slot_pt(&a, e_dbl, first_pair.0, a.w.net.edge_len[e_dbl as usize]);
            let (x1, y1) = slot_pt(&a, e_quad, first_pair.1, 0.0);
            a.set_route_join(&[x0, y0, x1, y1]);
            assert_eq!(a.add_route(&ends(at_node(&a, d_node), at_node(&a, q_node)), &[], 1, false), 0, "{label} first: {}", a.issues());
            a.set_route_join(&[]);

            let p1 = pieces_between(&a, d_node, q_node)[0];
            let kept_key = a.w.net.edge_recs[p1 as usize].recs()[0].key;
            let kept_way = a.w.net.slot_ways(p1)[0];
            let kept_set = a.w.net.edge_recs[p1 as usize].recs()[0].set;
            let before = vec![(p1, kept_key, sample_rail(&a, p1, kept_key))];

            let (sx0, sy0) = slot_pt(&a, e_dbl, second_pair.0, a.w.net.edge_len[e_dbl as usize]);
            let (sx1, sy1) = slot_pt(&a, e_quad, second_pair.1, 0.0);
            let route_ends = ends(at_node(&a, d_node), at_node(&a, q_node));
            a.set_route_join(&[sx0, sy0, sx1, sy1]);
            let prev = a.preview_route(&route_ends, &[], 1, false);
            assert_eq!(prev[0], 1.0, "{label} preview refused: {}", a.issues());
            assert!((prev[5] - sx0).hypot(prev[6] - sy0) < 0.05, "{label} preview starts off laid line: ({}, {}) vs ({sx0}, {sy0})", prev[5], prev[6]);

            a.set_route_join(&[sx0, sy0, sx1, sy1]);
            assert_eq!(a.add_route(&route_ends, &[], 1, false), 0, "{label} second: {}", a.issues());
            a.set_route_join(&[]);

            let between = pieces_between(&a, d_node, q_node);
            assert_eq!(between.len(), 2, "{label}: expected two separate single pieces between D and Q: {between:?}");
            let p2 = between.iter().copied().find(|&e| e != p1).unwrap();
            assert_eq!(a.w.net.edge_tracks[p1 as usize], 1, "{label}: p1 stays single");
            assert_eq!(a.w.net.edge_tracks[p2 as usize], 1, "{label}: p2 is single");
            assert!(a.w.net.crossings.is_empty(), "{label}: unexpected crossing: {:?}", a.w.net.crossings);

            let k2 = a.w.net.edge_recs[p2 as usize].recs()[0].key;
            assert_rails_apart(label, &a, p1, kept_key, p2, k2);
            super::offset_tests::assert_rails_kept(label, &a.w.net, &before, 1.0);
            assert_eq!(a.w.net.slot_ways(p1)[0], kept_way, "{label}: kept way changed");
            assert_eq!(a.w.net.edge_recs[p1 as usize].recs()[0].set, kept_set, "{label}: kept set changed");

            // R55: each single derives its direction from the two ends it joins, running opposite ways.
            assert_eq!(a.w.net.slot_ways(p1)[0], dbl_ways[first_pair.0], "{label}: p1 way");
            assert_eq!(a.w.net.slot_ways(p2)[0], dbl_ways[second_pair.0], "{label}: p2 way");
            assert_ne!(a.w.net.slot_ways(p1)[0], a.w.net.slot_ways(p2)[0], "{label}: singles run opposite ways");

            let new_rec = a.w.net.edge_recs[p2 as usize].recs()[0];
            assert_eq!(new_rec.join, [Join::Link; 2], "{label}: new track joins");
            let w_d = if a.w.net.edge_a[p2 as usize] == d_node { 0 } else { 1 };
            let w_q = 1 - w_d;
            let dbl_end_id = a.w.net.edge_recs[e_dbl as usize].recs()[second_pair.0].end[1];
            let quad_end_id = a.w.net.edge_recs[e_quad as usize].recs()[second_pair.1].end[0];
            assert_eq!(peers(&a, d_node, new_rec.end[w_d]), vec![dbl_end_id], "{label}: D pairing");
            assert_eq!(peers(&a, q_node, new_rec.end[w_q]), vec![quad_end_id], "{label}: Q pairing");

            // R92: a station placed on one single covers both, and a line runs out on one and back on the other.
            if gap_m == 600.0 && order == "left-then-right" {
                use crate::track::net::PlatformAt;
                use crate::track::wasm::test_util::scenes::station_named;

                let (mx, my, _) = a.w.net.track_pos_at(p1, kept_key, a.w.net.edge_len[p1 as usize] * 0.5);
                assert_eq!(a.add_station_as(2, p1, mx, my, 200, "Mid".into(), super::stations::TEMPLATE_SIDE, 2, mx, my), 0, "{label} mid station: {}", a.issues());
                let mid_anchors: Vec<u32> = (0..a.w.net.node_count() as u32)
                    .filter(|&n| a.w.net.node_ok(n) && a.w.net.anchor_of(n).is_some() && a.w.net.platform_len(n) > 0 && a.w.net.station_name(n) == "Mid")
                    .collect();
                assert_eq!(mid_anchors.len(), 2, "{label}: station on one single puts an anchor on both singles: {mid_anchors:?}");
                assert_eq!(a.w.net.station_of(mid_anchors[0]), a.w.net.station_of(mid_anchors[1]), "{label}: both anchors share one station");
                let mut covered: Vec<u32> = mid_anchors
                    .iter()
                    .flat_map(|&n| a.w.net.station_data(n).unwrap().at.all().map(|&PlatformAt::On { piece, .. }| piece).collect::<Vec<_>>())
                    .collect();
                covered.sort();
                let mut want_pair = vec![p1, p2];
                want_pair.sort();
                assert_eq!(covered, want_pair, "{label}: station covers both singles");

                assert_eq!(a.add_station_as(2, e_dbl, 700.0, 0.0, 200, "West".into(), super::stations::TEMPLATE_SIDE, 2, 700.0, 0.0), 0, "{label} west: {}", a.issues());
                assert_eq!(a.add_station_as(2, e_quad, qx + 900.0, 0.0, 200, "East".into(), super::stations::TEMPLATE_SIDE, 4, qx + 900.0, 0.0), 0, "{label} east: {}", a.issues());
                let (west, mid, east) = (station_named(&a, "West"), mid_anchors[0], station_named(&a, "East"));

                let l = line(&mut a, &[west, mid, east]);
                assert!(runs(&a, l), "{label}: line through mid station broken: {:?}", a.w.net.check_line(l));
                let single_used = |path: &[PathEntry]| -> Vec<u32> {
                    let mut hit: Vec<u32> = [p1, p2]
                        .into_iter()
                        .filter(|&e| path.iter().any(|&p| path_edge(p) == e))
                        .collect();
                    hit.sort();
                    hit
                };
                let fwd = single_used(a.w.net.line_path(l));
                let bwd = single_used(&a.w.net.line_data(l).unwrap().back.as_ref().expect("back path").path);
                assert_eq!(fwd.len(), 1, "{label}: forward run uses one single: {fwd:?}");
                assert_eq!(bwd.len(), 1, "{label}: back run uses one single: {bwd:?}");
                assert_ne!(fwd[0], bwd[0], "{label}: line runs out on one single and back on the other: fwd={fwd:?} bwd={bwd:?}");
                for _ in 0..4 {
                    assert_eq!(a.undo(), 0, "{label}: undo station/line: {}", a.issues());
                }
            }

            assert_eq!(a.undo(), 0, "{label}: undo failed: {}", a.issues());
            assert_eq!(pieces_between(&a, d_node, q_node), vec![p1], "{label}: after undo");
        }
    }

    // 1b. Shape A with the quad's default alternating layout (quad_by_direction = false):
    // middle slots (1, 2) disagree with the double's ends so both singles stay two-way and the line runs;
    // matching slots (0, 1) agree so the singles derive opposite ways and the line goes out on one and back on the other.
    for (tag, pairs, ends_agree) in [
        ("default-quad middle (1,2)", [(0usize, 1usize), (1usize, 2usize)], false),
        ("default-quad matching (0,1)", [(0usize, 0usize), (1usize, 1usize)], true),
    ] {
        use crate::track::net::PlatformAt;
        use crate::track::wasm::test_util::scenes::station_named;

        let qx = 2100.0;
        let mut a = api(true);
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1500.0, 0.0)), &[], 2, false), 0, "{tag}: {}", a.issues());
        assert_eq!(a.add_route(&ends(free(qx, 0.0), free(qx + 1900.0, 0.0)), &[], 4, false), 0, "{tag}: {}", a.issues());
        let d_node = node_near(&a, 1500.0, 0.0);
        let q_node = node_near(&a, qx, 0.0);
        let e_dbl = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 2).unwrap();
        let e_quad = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 4).unwrap();
        let dbl_ways = a.w.net.slot_ways(e_dbl);

        for (d_slot, q_slot) in pairs {
            let (x0, y0) = slot_pt(&a, e_dbl, d_slot, a.w.net.edge_len[e_dbl as usize]);
            let (x1, y1) = slot_pt(&a, e_quad, q_slot, 0.0);
            a.set_route_join(&[x0, y0, x1, y1]);
            assert_eq!(a.add_route(&ends(at_node(&a, d_node), at_node(&a, q_node)), &[], 1, false), 0, "{tag} single ({d_slot},{q_slot}): {}", a.issues());
            a.set_route_join(&[]);
        }
        let between = pieces_between(&a, d_node, q_node);
        assert_eq!(between.len(), 2, "{tag}: two singles: {between:?}");
        let (p1, p2) = (between[0], between[1]);
        let k1 = a.w.net.edge_recs[p1 as usize].recs()[0].key;
        if ends_agree {
            assert_eq!(a.w.net.slot_ways(p1)[0], dbl_ways[pairs[0].0], "{tag}: p1 way");
            assert_eq!(a.w.net.slot_ways(p2)[0], dbl_ways[pairs[1].0], "{tag}: p2 way");
            assert_ne!(a.w.net.slot_ways(p1)[0], a.w.net.slot_ways(p2)[0], "{tag}: singles run opposite ways");
        } else {
            assert_eq!(a.w.net.slot_ways(p1)[0], WAY_AB | WAY_BA, "{tag}: p1 is two-way");
            assert_eq!(a.w.net.slot_ways(p2)[0], WAY_AB | WAY_BA, "{tag}: p2 is two-way");
        }

        let (mx, my, _) = a.w.net.track_pos_at(p1, k1, a.w.net.edge_len[p1 as usize] * 0.5);
        assert_eq!(a.add_station_as(2, p1, mx, my, 200, "Mid".into(), super::stations::TEMPLATE_SIDE, 2, mx, my), 0, "{tag} mid: {}", a.issues());
        let mid_anchors: Vec<u32> = (0..a.w.net.node_count() as u32)
            .filter(|&n| a.w.net.node_ok(n) && a.w.net.anchor_of(n).is_some() && a.w.net.platform_len(n) > 0 && a.w.net.station_name(n) == "Mid")
            .collect();
        assert_eq!(mid_anchors.len(), 2, "{tag}: station covers both singles: {mid_anchors:?}");
        assert_eq!(a.w.net.station_of(mid_anchors[0]), a.w.net.station_of(mid_anchors[1]), "{tag}: one station");
        let mut covered: Vec<u32> = mid_anchors
            .iter()
            .flat_map(|&n| a.w.net.station_data(n).unwrap().at.all().map(|&PlatformAt::On { piece, .. }| piece).collect::<Vec<_>>())
            .collect();
        covered.sort();
        let mut want_pair = vec![p1, p2];
        want_pair.sort();
        assert_eq!(covered, want_pair, "{tag}: station covers both singles");

        assert_eq!(a.add_station_as(2, e_dbl, 700.0, 0.0, 200, "West".into(), super::stations::TEMPLATE_SIDE, 2, 700.0, 0.0), 0, "{tag} west: {}", a.issues());
        assert_eq!(a.add_station_as(2, e_quad, qx + 900.0, 0.0, 200, "East".into(), super::stations::TEMPLATE_SIDE, 4, qx + 900.0, 0.0), 0, "{tag} east: {}", a.issues());
        let (west, mid, east) = (station_named(&a, "West"), mid_anchors[0], station_named(&a, "East"));
        let l = line(&mut a, &[west, mid, east]);
        assert!(runs(&a, l), "{tag}: line broken: {:?}", a.w.net.check_line(l));
        if ends_agree {
            let single_used = |path: &[PathEntry]| -> Vec<u32> {
                let mut hit: Vec<u32> = [p1, p2]
                    .into_iter()
                    .filter(|&e| path.iter().any(|&p| path_edge(p) == e))
                    .collect();
                hit.sort();
                hit
            };
            let fwd = single_used(a.w.net.line_path(l));
            let bwd = single_used(&a.w.net.line_data(l).unwrap().back.as_ref().expect("back path").path);
            assert_eq!(fwd.len(), 1, "{tag}: forward run uses one single: {fwd:?}");
            assert_eq!(bwd.len(), 1, "{tag}: back run uses one single: {bwd:?}");
            assert_ne!(fwd[0], bwd[0], "{tag}: line runs out on one single and back on the other: fwd={fwd:?} bwd={bwd:?}");
        }
    }

    // 2. Shape B: two offset, 10°-angled doubles, second drawn backwards (Q -> D) with picked direction.
    {
        let mut a = api(true);
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1500.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let ang = 10.0_f64.to_radians();
        let (qx, qy) = (2100.0, 150.0);
        assert_eq!(a.add_route(&ends(free(qx, qy), free(qx + 1500.0 * ang.cos(), qy + 1500.0 * ang.sin())), &[], 2, false), 0, "{}", a.issues());
        let d_node = node_near(&a, 1500.0, 0.0);
        let q_node = node_near(&a, qx, qy);
        let e_d = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_b[e as usize] == d_node).unwrap();
        let e_q = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_a[e as usize] == q_node).unwrap();

        let (x0, y0) = slot_pt(&a, e_d, 0, a.w.net.edge_len[e_d as usize]);
        let (x1, y1) = slot_pt(&a, e_q, 0, 0.0);
        a.set_route_join(&[x0, y0, x1, y1]);
        assert_eq!(a.add_route(&ends(at_node(&a, d_node), at_node(&a, q_node)), &[], 1, false), 0, "shapeB first: {}", a.issues());
        a.set_route_join(&[]);

        let p1 = pieces_between(&a, d_node, q_node)[0];
        assert_eq!(a.set_tracks_way(&[p1], &[0], &[WAY_BA]), 0, "arrow tool: {}", a.issues());
        let kept_key = a.w.net.edge_recs[p1 as usize].recs()[0].key;
        let kept_way = a.w.net.slot_ways(p1)[0];
        let kept_set = a.w.net.edge_recs[p1 as usize].recs()[0].set;
        let before = vec![(p1, kept_key, sample_rail(&a, p1, kept_key))];

        let (sx0, sy0) = slot_pt(&a, e_q, 1, 0.0);
        let (sx1, sy1) = slot_pt(&a, e_d, 1, a.w.net.edge_len[e_d as usize]);
        let route_ends = ends(at_node(&a, q_node), at_node(&a, d_node));
        a.set_route_ways(&[WAY_BA]);
        a.set_route_join(&[sx0, sy0, sx1, sy1]);
        let prev = a.preview_route(&route_ends, &[], 1, false);
        assert_eq!(prev[0], 1.0, "shapeB preview refused: {}", a.issues());
        assert!((prev[5] - sx0).hypot(prev[6] - sy0) < 0.05, "shapeB preview starts off laid line: ({}, {}) vs ({sx0}, {sy0})", prev[5], prev[6]);
        assert_eq!(a.route_slot_ways(), vec![WAY_BA], "shapeB preview slot_ways");

        a.set_route_join(&[sx0, sy0, sx1, sy1]);
        assert_eq!(a.add_route(&route_ends, &[], 1, false), 0, "shapeB second: {}", a.issues());
        a.set_route_join(&[]);
        a.set_route_ways(&[]);

        let between = pieces_between(&a, d_node, q_node);
        assert_eq!(between.len(), 2, "shapeB: expected two pieces between D and Q: {between:?}");
        let p2 = between.iter().copied().find(|&e| e != p1).unwrap();
        assert_eq!(a.w.net.edge_tracks[p1 as usize], 1);
        assert_eq!(a.w.net.edge_tracks[p2 as usize], 1);
        assert!(a.w.net.crossings.is_empty(), "shapeB unexpected crossing: {:?}", a.w.net.crossings);

        let k2 = a.w.net.edge_recs[p2 as usize].recs()[0].key;
        assert_rails_apart("shapeB", &a, p1, kept_key, p2, k2);
        super::offset_tests::assert_rails_kept("shapeB", &a.w.net, &before, 1.0);
        assert_eq!(a.w.net.slot_ways(p1)[0], kept_way, "shapeB kept way changed");
        assert_eq!(a.w.net.edge_recs[p1 as usize].recs()[0].set, kept_set, "shapeB kept set changed");

        let new_rec = a.w.net.edge_recs[p2 as usize].recs()[0];
        assert_eq!(new_rec.join, [Join::Link; 2]);
        assert_ne!(new_rec.end[0], 0);
        assert_ne!(new_rec.end[1], 0);
        assert_eq!(a.w.net.slot_ways(p2)[0], WAY_BA, "shapeB picked direction in its own Q->D frame");
        assert_eq!(new_rec.way, WAY_BA, "shapeB picked direction is stored");
        let w_d = if a.w.net.edge_a[p2 as usize] == d_node { 0 } else { 1 };
        let w_q = 1 - w_d;
        let d_end_id = a.w.net.edge_recs[e_d as usize].recs()[1].end[1];
        let q_end_id = a.w.net.edge_recs[e_q as usize].recs()[1].end[0];
        assert_eq!(peers(&a, d_node, new_rec.end[w_d]), vec![d_end_id], "shapeB D pairing");
        assert_eq!(peers(&a, q_node, new_rec.end[w_q]), vec![q_end_id], "shapeB Q pairing");

        assert_eq!(a.undo(), 0, "shapeB undo failed: {}", a.issues());
        assert_eq!(pieces_between(&a, d_node, q_node), vec![p1]);
    }

    // 3. Unequal-end singles (same-sign and opposite-sign) and a third single beside a ramped double.
    for (label, q_slot) in [("unequal-same-sign", 2usize), ("unequal-opposite-sign", 3usize)] {
        let mut a = api(true);
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1500.0, 0.0)), &[], 2, false), 0, "{label}: {}", a.issues());
        assert_eq!(a.add_route(&ends(free(2100.0, 0.0), free(4000.0, 0.0)), &[], 4, false), 0, "{label}: {}", a.issues());
        let d_node = node_near(&a, 1500.0, 0.0);
        let q_node = node_near(&a, 2100.0, 0.0);
        let e_dbl = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 2).unwrap();
        let e_quad = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 4).unwrap();

        let (x0, y0) = slot_pt(&a, e_dbl, 0, a.w.net.edge_len[e_dbl as usize]);
        let (x1, y1) = slot_pt(&a, e_quad, 0, 0.0);
        a.set_route_join(&[x0, y0, x1, y1]);
        assert_eq!(a.add_route(&ends(at_node(&a, d_node), at_node(&a, q_node)), &[], 1, false), 0, "{label} first: {}", a.issues());
        a.set_route_join(&[]);

        let p1 = pieces_between(&a, d_node, q_node)[0];
        assert!(a.w.net.edge_recs[p1 as usize].eases().is_empty(), "{label}: the first single is its line");
        let kept_key = a.w.net.edge_recs[p1 as usize].recs()[0].key;
        let before = vec![(p1, kept_key, sample_rail(&a, p1, kept_key))];

        let (sx0, sy0) = slot_pt(&a, e_dbl, 1, a.w.net.edge_len[e_dbl as usize]);
        let (sx1, sy1) = slot_pt(&a, e_quad, q_slot, 0.0);
        a.set_route_join(&[sx0, sy0, sx1, sy1]);
        assert_eq!(a.add_route(&ends(at_node(&a, d_node), at_node(&a, q_node)), &[], 1, false), 0, "{label} second: {}", a.issues());
        a.set_route_join(&[]);

        let between = pieces_between(&a, d_node, q_node);
        assert_eq!(between.len(), 2, "{label}: two separate singles");
        let p2 = between.iter().copied().find(|&e| e != p1).unwrap();
        assert!(a.w.net.crossings.is_empty(), "{label}: no crossing");
        assert_rails_apart(label, &a, p1, kept_key, p2, a.w.net.edge_recs[p2 as usize].recs()[0].key);
        super::offset_tests::assert_rails_kept(label, &a.w.net, &before, 1.0);
    }

    {
        let mut a = api(true);
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1500.0, 0.0)), &[], 4, false), 0, "q1: {}", a.issues());
        assert_eq!(a.add_route(&ends(free(2100.0, 0.0), free(4000.0, 0.0)), &[], 4, false), 0, "q2: {}", a.issues());
        let n1 = node_near(&a, 1500.0, 0.0);
        let n2 = node_near(&a, 2100.0, 0.0);
        let q1 = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_b[e as usize] == n1).unwrap();
        let q2 = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_a[e as usize] == n2).unwrap();

        let (d0x, d0y) = (1500.0, 4.0 * kk(a.w.net.frame().scaled(), 0.0));
        let (d1x, d1y) = (2100.0, 0.0);
        a.set_route_join(&[d0x, d0y, d1x, d1y]);
        assert_eq!(a.add_route(&ends(at_node(&a, n1), at_node(&a, n2)), &[], 2, false), 0, "double: {}", a.issues());
        a.set_route_join(&[]);

        let p1 = pieces_between(&a, n1, n2)[0];
        assert!(a.w.net.edge_recs[p1 as usize].eases().is_empty(), "the double is its line");
        let before: Vec<_> = a.w.net.edge_recs[p1 as usize].recs().iter().map(|r| (p1, r.key, sample_rail(&a, p1, r.key))).collect();

        let (sx0, sy0) = slot_pt(&a, q1, 2, a.w.net.edge_len[q1 as usize]);
        let (sx1, sy1) = slot_pt(&a, q2, 3, 0.0);
        a.set_route_join(&[sx0, sy0, sx1, sy1]);
        assert_eq!(a.add_route(&ends(at_node(&a, n1), at_node(&a, n2)), &[], 1, false), 0, "third track: {}", a.issues());
        a.set_route_join(&[]);

        let between = pieces_between(&a, n1, n2);
        assert_eq!(between.len(), 2, "third-beside-double: double and single stay separate");
        let p2 = between.iter().copied().find(|&e| e != p1).unwrap();
        assert_eq!(a.w.net.edge_tracks[p1 as usize], 2);
        assert_eq!(a.w.net.edge_tracks[p2 as usize], 1);
        assert!(a.w.net.crossings.is_empty(), "no crossing beside double");
        let k_adj = a.w.net.edge_recs[p1 as usize].recs()[1].key;
        let k_new = a.w.net.edge_recs[p2 as usize].recs()[0].key;
        assert_rails_apart("third-beside-double", &a, p1, k_adj, p2, k_new);
        super::offset_tests::assert_rails_kept("third-beside-double", &a.w.net, &before, 1.0);
    }

    // 4. T-7434: a second single drawn on top of one that splits into a double at both ends is refused, straight, curved
    // and 40 m long; a passing loop drawn by hand between the same two nodes is laid.
    let mut wrong = vec![];
    for (label, len, rise, loops) in [("straight", 1000.0, 0.0, &[40.0, 4.0][..]), ("curved", 2000.0, 300.0, &[40.0]), ("40 m", 40.0, 0.0, &[]), ("200 m", 200.0, 0.0, &[10.0])] {
        let pis: &[f64] = if rise == 0.0 { &[] } else { &[700.0, 0.0, 0.0, 0.0, 1300.0, rise, 0.0, 0.0] };
        let split = || {
            let mut a = api(true);
            assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(len, rise)), pis, 1, false), 0, "{label}: {}", a.issues());
            let (m, n) = (node_near(&a, 0.0, 0.0), node_near(&a, len, rise));
            assert_eq!(a.add_route(&ends(at_node(&a, m), free(-1500.0, 0.0)), &[], 2, false), 0, "{label}: {}", a.issues());
            assert_eq!(a.add_route(&ends(at_node(&a, n), free(len + 1500.0, rise)), &[], 2, false), 0, "{label}: {}", a.issues());
            (a, m, n)
        };
        for pick in [None, Some((0.0, 0.0)), Some((0.0, 1.0)), Some((1.0, 0.0)), Some((1.0, 1.0))] {
            let (mut a, m, n) = split();
            if let Some((i, j)) = pick {
                let double_at = |node: u32| (0..a.w.net.edge_count() as u32)
                    .find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 2 && a.w.net.piece_nodes(e).any(|x| x == node))
                    .unwrap();
                let at = |e: u32, node: u32| if a.w.net.edge_a[e as usize] == node { 0.0 } else { a.w.net.edge_len[e as usize] };
                let (u, v) = (double_at(m), double_at(n));
                a.set_route_pick(&[u as f64, i, at(u, m), -1.0, v as f64, j, at(v, n), -1.0]);
            }
            let live = |a: &TrackApi| (0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e)).count();
            let pieces = live(&a);
            let code = a.add_route(&ends(at_node(&a, m), at_node(&a, n)), pis, 1, false);
            if code == 0 || !a.issues().contains("overlap: true") || live(&a) != pieces {
                wrong.push(format!("{label}, picked {pick:?}: {code} {}", a.issues()));
            }
        }
        for &bulge in loops {
            let (mut a, m, n) = split();
            let around = [len * 0.25, rise * 0.25 + bulge, 0.0, 0.0, len * 0.75, rise * 0.75 + bulge, 0.0, 0.0];
            let code = a.add_route(&ends(at_node(&a, m), at_node(&a, n)), &around, 1, false);
            if code != 0 {
                wrong.push(format!("{label} passing loop {bulge} m out: {code} {}", a.issues()));
            }
        }
    }
    // A single between a double's own two ends: from a track to the other one it is a crossover, however long; from a
    // track to the same one it lies on top.
    for (from, to) in [(0.0, 1.0), (0.0, 0.0)] {
        let mut a = api(true);
        assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(1000.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let (m, n) = (node_near(&a, 0.0, 0.0), node_near(&a, 1000.0, 0.0));
        assert_eq!(a.add_route(&ends(at_node(&a, m), free(-1500.0, 0.0)), &[], 1, false), 0, "{}", a.issues());
        assert_eq!(a.add_route(&ends(at_node(&a, n), free(2500.0, 0.0)), &[], 1, false), 0, "{}", a.issues());
        let double = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_a[e as usize] == m && a.w.net.edge_b[e as usize] == n).unwrap();
        a.set_route_pick(&[double as f64, from, 0.0, -1.0, double as f64, to, a.w.net.edge_len[double as usize], -1.0]);
        let before = a.w.net.edge_count() as u32;
        let code = a.add_route(&ends(at_node(&a, m), at_node(&a, n)), &[], 1, false);
        let laid: Vec<u32> = (before..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e)).collect();
        if from != to {
            let hosted = code == 0 && laid.iter().any(|&e| a.w.net.host_run(e).is_some_and(|r| r.chain.iter().any(|h| h.piece == double)));
            if !hosted {
                wrong.push(format!("track {from} to {to}: {code}, laid {laid:?} {}", a.issues()));
            }
        } else if code == 0 || !(a.issues().contains("overlap: true") || a.issues().contains("CrossingOverlap")) || !laid.is_empty() {
            wrong.push(format!("track {from} to {to}: {code}, laid {laid:?} {}", a.issues()));
        }
    }
    // Two doubles joined by a single from track to track: a second from the other track is laid where it changes track
    // all the way along, and refused where a corner 60 m in puts it on the first.
    for corner in [false, true] {
        let mut a = api(true);
        let k = a.w.net.k_at(0.0);
        assert_eq!(a.add_route(&ends(free(-1500.0, 0.0), free(0.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        assert_eq!(a.add_route(&ends(free(1000.0, 0.0), free(2500.0, 0.0)), &[], 2, false), 0, "{}", a.issues());
        let (m, n) = (node_near(&a, 0.0, 0.0), node_near(&a, 1000.0, 0.0));
        a.set_route_join(&[0.0, 2.0 * k, 1000.0, 2.0 * k]);
        assert_eq!(a.add_route(&ends(at_node(&a, m), at_node(&a, n)), &[], 1, false), 0, "{}", a.issues());
        a.set_route_join(&[0.0, -2.0 * k, 1000.0, 2.0 * k]);
        let pis = if corner { vec![60.0, 2.0 * k, 0.0, 0.0] } else { vec![] };
        let code = a.add_route(&ends(at_node(&a, m), at_node(&a, n)), &pis, 1, false);
        let as_wanted = if corner { code != 0 && a.issues().contains("overlap: true") } else { code == 0 };
        if !as_wanted {
            wrong.push(format!("track to track, corner {corner}: {code} {}", a.issues()));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}
