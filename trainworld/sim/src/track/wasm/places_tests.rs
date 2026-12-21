//! Tests for redraw 1a (`places::near`, `places::bundle`, `wasm::bundles`).

use super::*;
use crate::track::places::bundle::strands;
use crate::track::places::near::{Grid, Hit, Tracks};
use crate::track::places::{fine_step_m, px_per_unit, REACH_PX, TOL_PX};
use crate::track::wasm::bundles::{bundle_probe, LINE_LAYOUT};
use crate::track::wasm::polylines::{LINE_PAIR, LINE_PT_STRIDE, LINE_STRIDE};
use crate::track::wasm::test_util::{api_rich, free};

fn pack_rows(rows: &[(u32, u32, &[(f64, f64, f64)])]) -> Vec<f64> {
    let n = rows.len();
    let mut out = Vec::new();
    out.push(n as f64);
    let mut first = 0usize;
    for &(line, flags, pts) in rows {
        out.extend([
            line as f64,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            flags as f64,
            -1.0,
            0.0,
            0.0,
            0.0,
            -1.0,
            -1.0,
            first as f64,
            pts.len() as f64,
        ]);
        first += pts.len();
    }
    for &(_, _, pts) in rows {
        for &(x, y, lane) in pts {
            out.extend([x, y, 0.0, lane, 0.0, 1.0, 0.0]);
        }
    }
    out
}

/// Reverse the row list and turn every second row's point list in a packed `line_polylines` buffer.
fn scramble_polylines(buf: &[f64]) -> Vec<f64> {
    let n = buf[0] as usize;
    let pts_start = 1 + n * LINE_STRIDE;
    let mut out = Vec::with_capacity(buf.len());
    out.push(n as f64);
    let mut pts_out = Vec::new();
    for (out_idx, i) in (0..n).rev().enumerate() {
        let r = 1 + i * LINE_STRIDE;
        let first = buf[r + 15] as usize;
        let count = buf[r + 16] as usize;
        let new_first = pts_out.len() / LINE_PT_STRIDE;
        let mut row = buf[r..r + LINE_STRIDE].to_vec();
        row[15] = new_first as f64;
        out.extend(row);
        if out_idx % 2 == 1 {
            for k in (0..count).rev() {
                let p = pts_start + (first + k) * LINE_PT_STRIDE;
                pts_out.extend_from_slice(&buf[p..p + LINE_PT_STRIDE]);
            }
        } else {
            for k in 0..count {
                let p = pts_start + (first + k) * LINE_PT_STRIDE;
                pts_out.extend_from_slice(&buf[p..p + LINE_PT_STRIDE]);
            }
        }
    }
    out.extend(pts_out);
    out
}

/// Assert that `buf` and `scramble_polylines(buf)` produce identical chains, ties, strands, and grid hits.
fn assert_order_and_dir_invariant(buf: &[f64], zoom: f64) {
    let scrambled = scramble_polylines(buf);
    let mut t1 = Tracks::from_polylines(buf, LINE_LAYOUT);
    let mut t2 = Tracks::from_polylines(&scrambled, LINE_LAYOUT);

    assert!(!t1.chains.is_empty());
    assert_eq!(t1.strokes.len(), t2.strokes.len());
    assert_eq!(t1.chains.len(), t2.chains.len());
    assert_eq!(t1.ties, t2.ties);
    for (c1, c2) in t1.chains.iter().zip(&t2.chains) {
        assert_eq!(c1.real_line, c2.real_line);
        assert_eq!(c1.parts, c2.parts);
        assert_eq!(c1.x.len(), c2.x.len());
        assert!((c1.tot_m - c2.tot_m).abs() < 1e-6);
        for k in 0..c1.x.len() {
            assert!((c1.x[k] - c2.x[k]).abs() < 1e-9, "x mismatch at {k}");
            assert!((c1.y[k] - c2.y[k]).abs() < 1e-9, "y mismatch at {k}");
        }
    }

    let s1 = strands(&mut t1);
    let s2 = strands(&mut t2);
    assert_eq!(s1.split_chains, s2.split_chains);
    assert_eq!(s1.questions, s2.questions);
    assert_eq!(s1.hits, s2.hits);
    for (c1, c2) in t1.chains.iter().zip(&t2.chains) {
        assert_eq!(c1.line, c2.line);
    }

    let px_u = px_per_unit(zoom);
    let step_m = fine_step_m(zoom);
    let reach = REACH_PX / px_u;
    let cell = 50.0 / px_u;
    let tol = TOL_PX / px_u;
    let g1 = Grid::new(&t1, cell, step_m, tol);
    let g2 = Grid::new(&t2, cell, step_m, tol);
    let mut h1: Vec<Hit> = Vec::new();
    let mut h2: Vec<Hit> = Vec::new();
    let mut checked = 0usize;
    for ch in &t1.chains {
        ch.for_each_sample(step_m, false, |_, x, y, nx, ny| {
            g1.crossing(x, y, nx, ny, reach, tol, &mut h1);
            g2.crossing(x, y, nx, ny, reach, tol, &mut h2);
            assert_eq!(h1.len(), h2.len(), "hit count differed at ({x:.1}, {y:.1})");
            for (p, q) in h1.iter().zip(&h2) {
                assert_eq!(p.chain, q.chain);
                assert_eq!(p.stroke, q.stroke);
                assert!((p.d - q.d).abs() < 1e-9);
                assert!((p.chain_m - q.chain_m).abs() < 1e-9);
                assert!((p.c - q.c).abs() < 1e-9);
            }
            checked += 1;
        });
    }
    assert!(checked > 0);
}

fn edge_over_y(a: &TrackApi, x: f64, y: f64) -> u32 {
    let n = &a.w.net;
    (0..n.edge_count() as u32)
        .filter(|&e| n.edge_ok(e))
        .min_by(|&e1, &e2| n.project(e1, x, y).1.total_cmp(&n.project(e2, x, y).1))
        .unwrap()
}

fn station_near(a: &TrackApi, x: f64, y: f64) -> u32 {
    let n = &a.w.net;
    (0..n.node_count() as u32)
        .filter(|&k| n.node_ok(k) && n.platform_len(k) > 0)
        .min_by(|&p, &q| {
            let dp = (n.node_x[p as usize] - x).hypot(n.node_y[p as usize] - y);
            let dq = (n.node_x[q as usize] - x).hypot(n.node_y[q as usize] - y);
            dp.total_cmp(&dq)
        })
        .unwrap()
}

/// Lay a curved double-track corridor with two lines sharing it so `line_polylines` has real arcs.
fn lay_curved_corridor(a: &mut TrackApi, dy: f64) -> (u32, u32) {
    let ends = [free(0.0, dy), free(3000.0, 1200.0 + dy)].concat();
    let mid = [1500.0, dy, 0.0, 0.0];
    assert_eq!(a.add_route(&ends, &mid, 2, false), 0, "{}", a.issues());
    for (i, &(x, y)) in [(400.0, dy), (1500.0, 120.0 + dy), (2600.0, 960.0 + dy)].iter().enumerate() {
        let e = edge_over_y(a, x, y);
        assert_eq!(a.add_station(3, e, x, y, 200, format!("C{dy:.0}_{i}")), 0, "{}", a.issues());
    }
    let st: Vec<u32> = [(400.0, dy), (1500.0, 120.0 + dy), (2600.0, 960.0 + dy)]
        .iter()
        .map(|&(x, y)| station_near(a, x, y))
        .collect();
    let l1 = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l1, &st, 4, 2, 0, 30.0, 180.0, 0, 0, format!("L{l1}")), 0, "{}", a.issues());
    assert!(!a.line_broken(l1));
    let l2 = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l2, &st, 4, 2, 0, 30.0, 180.0, 0, 0, format!("L{l2}")), 0, "{}", a.issues());
    assert!(!a.line_broken(l2));
    (l1, l2)
}

// docs/ui-map.md "High-speed track and lines sharing track"
#[test]
fn places_chains_hits_and_strands_independent_of_row_direction_on_curve() {
    let mut a = api_rich();
    lay_curved_corridor(&mut a, 0.0);
    let buf = a.line_polylines();
    assert_order_and_dir_invariant(&buf, 13.0);

    // Symmetric loop with a straight incoming stroke: both branches share endpoints, length and tangent at (0, 0),
    // so one joins the incoming stroke and the other becomes a tie; reversing and turning rows must keep the exact same choice.
    let sym = pack_rows(&[
        (7, 0, &[(-150.0, 0.0, 0.0), (0.0, 0.0, 0.0)]),
        (7, 0, &[(0.0, 0.0, 0.0), (100.0, 20.0, 0.0), (200.0, 0.0, 0.0)]),
        (7, 0, &[(0.0, 0.0, 0.0), (100.0, -20.0, 0.0), (200.0, 0.0, 0.0)]),
    ]);
    let t_sym = Tracks::from_polylines(&sym, LINE_LAYOUT);
    assert_eq!(t_sym.ties.len(), 1, "symmetric loop with incoming stroke should leave one loose-end tie");
    assert_order_and_dir_invariant(&sym, 15.0);

    // Also check `bundle_probe` returns all 14 fields including `grid_ms`.
    let res = bundle_probe(&buf, &[15.0, 14.0, 13.0], &[8.0, 6.0, 4.5], &[1.0, 0.9, 0.7]);
    assert_eq!(res.len(), 14);
    assert!(res[0] > 4.0, "expected >4 km for two curved lines, got {}", res[0]);
    assert_eq!(res[1] as usize, Tracks::from_polylines(&buf, LINE_LAYOUT).chains.len());
    assert!(res[3] > 0.0 && res[4] > 0.0 && res[5] > 0.0);
}

// docs/ui-map.md "High-speed track and lines sharing track"
#[test]
fn places_grid_matches_brute_force_with_long_and_edge_segments() {
    let cell = 50.0;
    let tol = 0.6;
    let reach = 120.0;
    let buf = pack_rows(&[
        (1, 0, &[(0.0, 10.0, 0.0), (400.0, 10.0, 0.0)]),
        (2, 0, &[(0.0, 50.0, 0.0), (400.0, 50.0, 0.0)]),
        (3, 0, &[(100.0, -50.0, 0.0), (100.0, 150.0, 0.0)]),
        (4, 0, &[(0.0, 0.0, 0.0), (300.0, 150.0, 0.0)]),
        (5, 0, &[(50.0, 49.7, 0.0), (250.0, 49.7, 0.0)]),
    ]);
    let tracks = Tracks::from_polylines(&buf, LINE_LAYOUT);
    let grid = Grid::new(&tracks, cell, 0.0, tol);

    let mut fast: Vec<Hit> = Vec::new();
    let mut brute: Vec<Hit> = Vec::new();
    let mut checked = 0usize;

    for chain in &tracks.chains {
        chain.for_each_sample(17.0, false, |_, x, y, nx, ny| {
            let sq = grid.crossing(x, y, nx, ny, reach, tol, &mut fast);
            grid.crossing_all(x, y, nx, ny, reach, tol, &mut brute);
            assert!(sq > 0);
            assert_eq!(
                fast.len(),
                brute.len(),
                "hit count mismatch at ({x:.2}, {y:.2}) n=({nx:.2}, {ny:.2}): fast={fast:?} brute={brute:?}"
            );
            for (a, b) in fast.iter().zip(&brute) {
                assert_eq!(a.stroke, b.stroke);
                assert_eq!(a.chain, b.chain);
                assert!((a.d - b.d).abs() < 1e-9);
                assert!((a.chain_m - b.chain_m).abs() < 1e-9);
                assert!((a.c - b.c).abs() < 1e-9);
            }
            checked += 1;
        });
    }
    assert!(checked > 40);
}

// docs/ui-map.md "High-speed track and lines sharing track"
#[test]
fn places_single_eases_only_to_double_and_stops_at_slope() {
    // A 100 m single at y = 2.0 meets a double at y = 0.0 at x = 0.0.
    // Ease length is 2.0 / 0.08 = 25 m; beyond x = 25 m the single must sit on y = 2.0.
    let buf = pack_rows(&[
        (1, LINE_PAIR, &[(-100.0, 0.0, 1.0), (0.0, 0.0, 1.0)]),
        (1, 0, &[(0.0, 2.0, 0.0), (100.0, 2.0, 0.0)]),
    ]);
    let tracks = Tracks::from_polylines(&buf, LINE_LAYOUT);
    let single = tracks.strokes.iter().find(|s| !s.is_double).unwrap();
    assert!((single.y[0] - 0.0).abs() < 1e-6, "single end must meet double at y=0, got {}", single.y[0]);
    assert!(single.x.len() >= 3, "ease-end vertex must be inserted");
    let at_25 = single.x.iter().zip(&single.y).find(|&(x, _)| (*x - 25.0).abs() < 0.5).unwrap();
    assert!((*at_25.1 - 2.0).abs() < 1e-6, "single must return to y=2 at 25 m, got {}", at_25.1);

    // Two singles 2 m apart at x = 0 must NOT swap onto each other.
    let two_singles = pack_rows(&[
        (1, 0, &[(-100.0, 0.0, 0.0), (0.0, 0.0, 0.0)]),
        (1, 0, &[(0.0, 2.0, 0.0), (100.0, 2.0, 0.0)]),
    ]);
    let ts = Tracks::from_polylines(&two_singles, LINE_LAYOUT);
    assert!(ts.strokes.iter().all(|s| (s.y[0] - s.y[s.y.len() - 1]).abs() < 1e-9));
}

// docs/ui-map.md "High-speed track and lines sharing track"
#[test]
fn places_strands_pairs_apart_and_wrap_once() {
    // Case 1: two pairs side by side (interleaved A, B, A, B) over 240 m -> A's two tracks count apart.
    let pairs_buf = pack_rows(&[
        (1, 0, &[(0.0, 0.0, 0.0), (240.0, 0.0, 0.0)]),
        (2, 0, &[(0.0, 6.0, 0.0), (240.0, 6.0, 0.0)]),
        (1, 0, &[(0.0, 12.0, 0.0), (240.0, 12.0, 0.0)]),
        (2, 0, &[(0.0, 18.0, 0.0), (240.0, 18.0, 0.0)]),
    ]);
    let mut t_pairs = Tracks::from_polylines(&pairs_buf, LINE_LAYOUT);
    let st_pairs = strands(&mut t_pairs);
    let a_lines: Vec<u32> = t_pairs.chains.iter().filter(|c| c.real_line == 1).map(|c| c.line).collect();
    let b_lines: Vec<u32> = t_pairs.chains.iter().filter(|c| c.real_line == 2).map(|c| c.line).collect();
    assert_eq!(a_lines.len(), 2);
    assert_eq!(b_lines.len(), 2);
    assert_ne!(a_lines[0], a_lines[1], "interleaved pair A must split into two strands");
    assert_ne!(b_lines[0], b_lines[1], "interleaved pair B must split into two strands");
    assert_eq!(st_pairs.split_chains, 2);

    // Also verify scrambled rows give identical strand assignments.
    let mut t_pairs_rev = Tracks::from_polylines(&scramble_polylines(&pairs_buf), LINE_LAYOUT);
    let st_pairs_rev = strands(&mut t_pairs_rev);
    assert_eq!(st_pairs.split_chains, st_pairs_rev.split_chains);
    for (c1, c2) in t_pairs.chains.iter().zip(&t_pairs_rev.chains) {
        assert_eq!(c1.line, c2.line);
    }

    // Case 2: line A runs round the outside of line B (A at 0 and 16, B at 8) without parting -> A counts once.
    let wrap_buf = pack_rows(&[
        (1, 0, &[(0.0, 0.0, 0.0), (240.0, 0.0, 0.0)]),
        (2, 0, &[(0.0, 8.0, 0.0), (240.0, 8.0, 0.0)]),
        (1, 0, &[(0.0, 16.0, 0.0), (240.0, 16.0, 0.0)]),
    ]);
    let mut t_wrap = Tracks::from_polylines(&wrap_buf, LINE_LAYOUT);
    let st_wrap = strands(&mut t_wrap);
    let wrap_a: Vec<u32> = t_wrap.chains.iter().filter(|c| c.real_line == 1).map(|c| c.line).collect();
    assert_eq!(wrap_a.len(), 2);
    assert_eq!(wrap_a[0], wrap_a[1], "line wrapping another without parting must count once");
    assert_eq!(st_wrap.split_chains, 0);
}
