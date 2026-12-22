//! Tests for redraw 1a (`places::near`, `places::bundle`, `wasm::bundles`).

use super::*;
use crate::track::places::bundle::{chain_order, find_bundles, strands, BundleParams, BundleResult};
use crate::track::places::near::{Grid, Hit, Tracks};
use crate::track::places::{
    far_step_m, fine_step_m, px_per_unit, sideways_tol_m, JOIN_STEP_M, REACH_PX, TOL_PX,
};
use crate::track::wasm::bundles::{bundle_probe, LINE_LAYOUT};
use crate::track::wasm::polylines::{LINE_BLUEPRINT, LINE_PAIR, LINE_PT_STRIDE, LINE_STRIDE};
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

    // Also check `bundle_probe` returns all 18 header fields + 4 per zoom.
    let res = bundle_probe(&buf, &[15.0, 14.0, 13.0], &[6.864, 5.928, 4.992], &[1.0, 0.89, 0.75]);
    assert_eq!(res.len(), 18 + 3 * 4);
    assert!(res[0] > 4.0, "expected >4 km for two curved lines, got {}", res[0]);
    assert_eq!(res[1] as usize, Tracks::from_polylines(&buf, LINE_LAYOUT).chains.len());
    assert!(res[3] > 0.0 && res[4] > 0.0 && res[5] > 0.0);
    assert!(res[14] >= 3.0, "expected bundles across 3 zooms, got {}", res[14]);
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

/// Match Line-view bundle slot pitch (`BAND_SHARE * lineRampPx(z, 1, 1)`) for zooms 12..=15.
fn slot_w_px_for(zoom: f64) -> f64 {
    let t = ((zoom - 12.0) / 3.0).clamp(0.0, 1.0);
    0.8 * (3.9 + (6.6 - 3.9) * t) * 1.3
}

fn run_bundles_zoom(
    tracks: &Tracks,
    order: &[usize],
    zoom: f64,
    fine_m: f64,
    far_m: f64,
    s0_offset_m: f64,
) -> BundleResult {
    let px_u = px_per_unit(zoom);
    let cell = 50.0 / px_u;
    let tol = TOL_PX / px_u;
    let grid = Grid::new(tracks, cell, JOIN_STEP_M, tol);
    let params = BundleParams {
        zoom,
        px_u,
        slot_w_px: slot_w_px_for(zoom),
        fine_step_m: fine_m,
        far_step_m: far_m,
        sideways_tol_m: sideways_tol_m(zoom),
        s0_offset_m,
    };
    find_bundles(tracks, order, &grid, &params)
}

fn assert_bundles_identical(a: &BundleResult, b: &BundleResult, px_u: f64) {
    assert_eq!(a.runs.len(), b.runs.len(), "bundle count differed");
    assert_eq!(a.owners.owner, b.owners.owner, "ownership (including strays) differed");
    for (&sa, &sb) in a.owners.own_s.iter().zip(&b.owners.own_s) {
        assert!((sa - sb).abs() < 1e-6, "own_s differed: {sa} vs {sb}");
    }
    for (ra, rb) in a.runs.iter().zip(&b.runs) {
        assert_eq!(ra.lead, rb.lead);
        assert_eq!(ra.s_m.len(), rb.s_m.len());
        for (&sa, &sb) in ra.s_m.iter().zip(&rb.s_m) {
            assert!((sa - sb).abs() < 1e-6, "place s_m differed: {sa} vs {sb}");
        }
        assert!((ra.len_m() - rb.len_m()).abs() < 1e-6);
        assert_eq!(ra.mem, rb.mem);
        assert_eq!(ra.lines.len(), rb.lines.len());
        for (la, lb) in ra.lines.iter().zip(&rb.lines) {
            assert_eq!(la.line, lb.line);
        }
        for &s in &ra.s_m {
            let ma = ra.mid_at_m(s, px_u).unwrap();
            let mb = rb.mid_at_m(s, px_u).unwrap();
            assert!((ma.0 - mb.0).hypot(ma.1 - mb.1) * px_u < 1e-6, "mid mismatch at s={s}");
        }
    }
}

// docs/ui-map.md "High-speed track and lines sharing track"
#[test]
fn places_bundles_zoom_spacing_hook_crossing_tram_planned_prymasa_and_order() {
    // 1. Tracks too close to fit at z13 are one bundle, and at z15 are not.
    let pair_22m = pack_rows(&[
        (1, 0, &[(0.0, 0.0, 0.0), (800.0, 0.0, 0.0)]),
        (2, 0, &[(0.0, 22.0, 0.0), (800.0, 22.0, 0.0)]),
    ]);
    let mut t_sp = Tracks::from_polylines(&pair_22m, LINE_LAYOUT);
    strands(&mut t_sp);
    let o_sp = chain_order(&t_sp);
    let r13 = run_bundles_zoom(&t_sp, &o_sp, 13.0, fine_step_m(13.0), far_step_m(13.0), 0.0);
    let r15 = run_bundles_zoom(&t_sp, &o_sp, 15.0, fine_step_m(15.0), far_step_m(15.0), 0.0);
    assert_eq!(r13.runs.len(), 1, "22 m apart must bundle at z13");
    assert_eq!(r13.runs[0].lines.len(), 2);
    assert_eq!(r15.runs.len(), 0, "22 m apart must NOT bundle at z15");

    // 2. A hook / open-end turn-back inside a bundle stays in it (`strays`), even where `cos = 0`
    //    prevents clustering and gap filling from claiming it.
    let hook_buf = pack_rows(&[
        (1, 0, &[(0.0, 0.0, 0.0), (900.0, 0.0, 0.0)]),
        (
            2,
            0,
            &[
                (0.0, 4.0, 0.0),
                (760.0, 4.0, 0.0),
                (760.0, 22.0, 0.0),
                (730.0, 22.0, 0.0),
            ],
        ),
    ]);
    let mut t_hook = Tracks::from_polylines(&hook_buf, LINE_LAYOUT);
    strands(&mut t_hook);
    let o_hook = chain_order(&t_hook);
    let r_hook = run_bundles_zoom(&t_hook, &o_hook, 15.0, fine_step_m(15.0), far_step_m(15.0), 0.0);
    assert_eq!(r_hook.runs.len(), 1, "hook must stay one bundle");
    let ch2 = t_hook.chains.iter().position(|c| c.real_line == 2).unwrap();
    let hook_end_m = t_hook.chains[ch2].tot_m;
    assert_eq!(
        r_hook.owners.owner_at(ch2, hook_end_m),
        0,
        "perpendicular/reversed hook end must be absorbed into the bundle by strays"
    );
    let stray_s = r_hook.owners.own_s_at(ch2, hook_end_m);
    assert!(
        (stray_s - 730.0).abs() <= 15.0,
        "strays must record exact spine metres (~730 m), got {stray_s:.1}"
    );
    let mut t_hook_scr = Tracks::from_polylines(&scramble_polylines(&hook_buf), LINE_LAYOUT);
    strands(&mut t_hook_scr);
    let r_hook_scr = run_bundles_zoom(
        &t_hook_scr,
        &chain_order(&t_hook_scr),
        15.0,
        fine_step_m(15.0),
        far_step_m(15.0),
        0.0,
    );
    assert_bundles_identical(&r_hook, &r_hook_scr, px_per_unit(15.0));

    // 3. A line crossing at a right angle never joins.
    let cross_buf = pack_rows(&[
        (1, 0, &[(0.0, 0.0, 0.0), (800.0, 0.0, 0.0)]),
        (2, 0, &[(0.0, 4.0, 0.0), (800.0, 4.0, 0.0)]),
        (3, 0, &[(400.0, -300.0, 0.0), (400.0, 300.0, 0.0)]),
    ]);
    let mut t_cross = Tracks::from_polylines(&cross_buf, LINE_LAYOUT);
    strands(&mut t_cross);
    let o_cross = chain_order(&t_cross);
    let r_cross =
        run_bundles_zoom(&t_cross, &o_cross, 15.0, fine_step_m(15.0), far_step_m(15.0), 0.0);
    assert_eq!(r_cross.runs.len(), 1);
    let lines_in: Vec<u32> = r_cross.runs[0].lines.iter().map(|l| l.line).collect();
    assert_eq!(lines_in, vec![1, 2], "right-angle crossing line 3 must never join");

    // 4. Tram beside train line (same Line-view slot pitch passed by caller), and planned beside
    //    built, bundle like two built lines.
    let bp_buf = pack_rows(&[
        (1, 0, &[(0.0, 0.0, 0.0), (600.0, 0.0, 0.0)]),
        (2, LINE_BLUEPRINT, &[(0.0, 4.0, 0.0), (600.0, 4.0, 0.0)]),
    ]);
    let mut t_bp = Tracks::from_polylines(&bp_buf, LINE_LAYOUT);
    strands(&mut t_bp);
    let o_bp = chain_order(&t_bp);
    let r_bp = run_bundles_zoom(&t_bp, &o_bp, 15.0, fine_step_m(15.0), far_step_m(15.0), 0.0);
    assert_eq!(r_bp.runs.len(), 1, "planned beside built must bundle like two built lines");
    assert_eq!(r_bp.runs[0].lines.len(), 2);

    // 5. Prymasa (Warsaw): two interleaved pairs separated by a gap give two groups at z15.
    let prymasa_buf = pack_rows(&[
        (1, 0, &[(0.0, 0.0, 0.0), (600.0, 0.0, 0.0)]),
        (2, 0, &[(0.0, 4.0, 0.0), (600.0, 4.0, 0.0)]),
        (1, 0, &[(0.0, 36.0, 0.0), (600.0, 36.0, 0.0)]),
        (2, 0, &[(0.0, 40.0, 0.0), (600.0, 40.0, 0.0)]),
    ]);
    let mut t_pr = Tracks::from_polylines(&prymasa_buf, LINE_LAYOUT);
    let st_pr = strands(&mut t_pr);
    assert_eq!(st_pr.split_chains, 2, "Prymasa two pairs must split into 2 strands each");
    let o_pr = chain_order(&t_pr);
    let r_pr = run_bundles_zoom(&t_pr, &o_pr, 15.0, fine_step_m(15.0), far_step_m(15.0), 0.0);
    assert_eq!(r_pr.runs.len(), 2, "Prymasa two pairs must give two groups at z15");
    assert_eq!(r_pr.runs[0].lines.len(), 2);
    assert_eq!(r_pr.runs[1].lines.len(), 2);

    // 6. Order and direction of rows in input change nothing.
    let mut t_pr_scr = Tracks::from_polylines(&scramble_polylines(&prymasa_buf), LINE_LAYOUT);
    strands(&mut t_pr_scr);
    let o_pr_scr = chain_order(&t_pr_scr);
    let r_pr_scr =
        run_bundles_zoom(&t_pr_scr, &o_pr_scr, 15.0, fine_step_m(15.0), far_step_m(15.0), 0.0);
    assert_bundles_identical(&r_pr, &r_pr_scr, px_per_unit(15.0));

    let mut api = api_rich();
    lay_curved_corridor(&mut api, 0.0);
    let curved_buf = api.line_polylines();
    let mut tc1 = Tracks::from_polylines(&curved_buf, LINE_LAYOUT);
    let mut tc2 = Tracks::from_polylines(&scramble_polylines(&curved_buf), LINE_LAYOUT);
    strands(&mut tc1);
    strands(&mut tc2);
    let rc1 = run_bundles_zoom(&tc1, &chain_order(&tc1), 14.0, fine_step_m(14.0), far_step_m(14.0), 0.0);
    let rc2 = run_bundles_zoom(&tc2, &chain_order(&tc2), 14.0, fine_step_m(14.0), far_step_m(14.0), 0.0);
    assert!(!rc1.runs.is_empty());
    assert_bundles_identical(&rc1, &rc2, px_per_unit(14.0));
}

// docs/ui-map.md "High-speed track and lines sharing track"
#[test]
fn places_wider_steps_within_one_px_on_curve_split_merge() {
    // Build a 2.4 km curved corridor (radius 1200 m) with 2 continuous lines and a 3rd line that
    // merges in smoothly at s=600 m and splits out smoothly at s=1800 m.
    let r0 = 1200.0_f64;
    let n_pts = 241usize;
    let mut p1 = Vec::with_capacity(n_pts);
    let mut p2 = Vec::with_capacity(n_pts);
    let mut p3 = Vec::with_capacity(n_pts);
    for i in 0..n_pts {
        let s = i as f64 * 10.0;
        let th = s / r0;
        let (ct, st) = (th.cos(), th.sin());
        p1.push((r0 * st, r0 * (1.0 - ct), 0.0));
        p2.push(((r0 + 4.0) * st, r0 - (r0 + 4.0) * ct, 0.0));
        let off3 = if s < 600.0 {
            8.0 + (600.0 - s) * 0.25
        } else if s > 1800.0 {
            8.0 + (s - 1800.0) * 0.25
        } else {
            8.0
        };
        p3.push(((r0 + off3) * st, r0 - (r0 + off3) * ct, 0.0));
    }
    let buf = pack_rows(&[(1, 0, &p1), (2, 0, &p2), (3, 0, &p3)]);
    let mut tracks = Tracks::from_polylines(&buf, LINE_LAYOUT);
    strands(&mut tracks);
    let order = chain_order(&tracks);

    for &z in &[14.0, 13.0] {
        let px_u = px_per_unit(z);
        let fine_m = fine_step_m(z);
        let far_m = far_step_m(z);
        let base = run_bundles_zoom(&tracks, &order, z, 10.0, 10.0, 0.0);
        let wide = run_bundles_zoom(&tracks, &order, z, fine_m, far_m, 0.0);

        assert_eq!(base.runs.len(), 1, "z{z} 10 m baseline should have 1 bundle");
        assert_eq!(wide.runs.len(), 1, "z{z} px-step layout should have 1 bundle");
        let rb = &base.runs[0];
        let rw = &wide.runs[0];
        assert_eq!(rb.lead, rw.lead);

        // Bundle ends may slide along the track by up to one fine step.
        assert!(
            (rb.s_m[0] - rw.s_m[0]).abs() <= fine_m + 1e-6,
            "z{z} start end slid by {} m > {fine_m} m",
            (rb.s_m[0] - rw.s_m[0]).abs()
        );
        assert!(
            (rb.s_m[rb.s_m.len() - 1] - rw.s_m[rw.s_m.len() - 1]).abs() <= fine_m + 1e-6,
            "z{z} finish end slid by {} m > {fine_m} m",
            (rb.s_m[rb.s_m.len() - 1] - rw.s_m[rw.s_m.len() - 1]).abs()
        );

        let s_lo = rb.s_m[0].max(rw.s_m[0]) + fine_m;
        let s_hi = rb.s_m[rb.s_m.len() - 1].min(rw.s_m[rw.s_m.len() - 1]) - fine_m;
        let mut s = s_lo;
        let mut checked = 0usize;
        while s <= s_hi {
            let lb = rb.lines_at_m(s);
            let lw = rw.lines_at_m(s);
            let mb = rb.mid_at_m(s, px_u).unwrap();
            let mw = rw.mid_at_m(s, px_u).unwrap();
            let d_px = (mb.0 - mw.0).hypot(mb.1 - mw.1) * px_u;
            assert!(
                d_px < 1.0,
                "z{z} at s={s:.1} m: middle moved by {d_px:.3} px (>= 1 px)"
            );
            assert_eq!(lb, lw, "z{z} at s={s:.1} m: members differed ({lb:?} vs {lw:?})");
            checked += 1;
            s += JOIN_STEP_M;
        }
        assert!(checked > 100);
    }
}

/// Compare two bundle layouts on the same `Tracks` at every 10 m interior place of shared bundles.
/// Returns `(total_checked, over_1px, member_diff, worst_10)`.
#[cfg(test)]
fn compare_layouts(
    tracks: &Tracks,
    base: &BundleResult,
    cand: &BundleResult,
    px_u: f64,
    end_margin_m: f64,
) -> (usize, usize, usize, Vec<(f64, usize, f64)>) {
    let mut total = 0usize;
    let mut over_1px = 0usize;
    let mut member_diff = 0usize;
    let mut worst: Vec<(f64, usize, f64)> = Vec::new();

    for (ch_idx, ch) in tracks.chains.iter().enumerate() {
        let mut s = 0.0;
        while s <= ch.tot_m {
            let ob = base.owners.owner_at(ch_idx, s);
            let oc = cand.owners.owner_at(ch_idx, s);
            if ob >= 0 && oc >= 0 {
                let rb = &base.runs[ob as usize];
                let rc = &cand.runs[oc as usize];
                let sb = base.owners.own_s_at(ch_idx, s);
                let sc = cand.owners.own_s_at(ch_idx, s);
                let in_b = sb >= rb.s_m[0] + end_margin_m
                    && sb <= rb.s_m[rb.s_m.len() - 1] - end_margin_m;
                let in_c = sc >= rc.s_m[0] + end_margin_m
                    && sc <= rc.s_m[rc.s_m.len() - 1] - end_margin_m;
                if in_b && in_c {
                    if let (Some(mb), Some(mc)) = (rb.mid_at_m(sb, px_u), rc.mid_at_m(sc, px_u)) {
                        total += 1;
                        let d_px = (mb.0 - mc.0).hypot(mb.1 - mc.1) * px_u;
                        if d_px > 1.0 {
                            over_1px += 1;
                        }
                        if rb.lines_at_m(sb) != rc.lines_at_m(sc) {
                            member_diff += 1;
                        }
                        if worst.len() < 10 || d_px > worst.last().unwrap().0 {
                            worst.push((d_px, ch_idx, s));
                            worst.sort_by(|a, b| b.0.total_cmp(&a.0));
                            worst.truncate(10);
                        }
                    }
                }
            }
            s += 10.0;
        }
    }
    (total, over_1px, member_diff, worst)
}

// docs/ui-map.md "High-speed track and lines sharing track"
#[test]
#[ignore]
fn places_nyc_px_steps_and_single_owner() {
    let path = std::env::var("TW_REAL_SAVE")
        .unwrap_or_else(|_| format!("{}/../T-007-real-nyc.save", env!("CARGO_MANIFEST_DIR")));
    let Some(api) = crate::track::wasm::mend::mend_tests::load_real(&path) else {
        panic!("missing {path}");
    };
    let buf = api.line_polylines();
    let mut tracks = Tracks::from_polylines(&buf, LINE_LAYOUT);
    strands(&mut tracks);
    let order = chain_order(&tracks);
    println!("NYC tracks: {:.1} km, {} chains", tracks.total_km(), tracks.chains.len());

    // 1. Every place is in at most one bundle at z15, z14, z13.
    for &z in &[15.0, 14.0, 13.0] {
        let res = run_bundles_zoom(&tracks, &order, z, fine_step_m(z), far_step_m(z), 0.0);
        println!(
            "z{z:.0}: bundles={} km={:.1} avg_lines={:.2} questions={} places={}",
            res.stats.bundles,
            res.stats.bundle_km,
            if res.stats.bundles > 0 {
                res.stats.total_lines_in_bundles as f64 / res.stats.bundles as f64
            } else {
                0.0
            },
            res.stats.questions,
            res.stats.places
        );
        for (ch_idx, _) in tracks.chains.iter().enumerate() {
            let b = res.owners.base[ch_idx];
            let l = res.owners.len[ch_idx];
            for &o in &res.owners.owner[b..b + l] {
                assert!(o >= -1 && (o as usize) < res.runs.len() || o == -1);
            }
        }
    }

    // 2. Compare z14 and z13 px steps against 10 m everywhere, using 10 m vs 10 m + 5 m as yardstick.
    let mut failures: Vec<String> = Vec::new();
    for &z in &[14.0, 13.0] {
        let px_u = px_per_unit(z);
        let fine_m = fine_step_m(z);
        let far_m = far_step_m(z);
        let base10 = run_bundles_zoom(&tracks, &order, z, 10.0, 10.0, 0.0);
        let half10 = run_bundles_zoom(&tracks, &order, z, 10.0, 10.0, 5.0);
        let px_res = run_bundles_zoom(&tracks, &order, z, fine_m, far_m, 0.0);

        let (ytot, y_over, y_mem, _) = compare_layouts(&tracks, &base10, &half10, px_u, fine_m);
        let (ctot, c_over, c_mem, worst) = compare_layouts(&tracks, &base10, &px_res, px_u, fine_m);
        println!(
            "z{z:.0} yardstick (10m vs 10m+5m): checked={ytot} over_1px={y_over} mem_diff={y_mem}"
        );
        println!(
            "z{z:.0} px-steps ({fine_m:.0}m/{far_m:.0}m vs 10m): checked={ctot} over_1px={c_over} mem_diff={c_mem}"
        );
        for (rank, &(d_px, ch, s_m)) in worst.iter().enumerate() {
            println!("  worst #{}: {:.3} px at chain {} s={:.0} m", rank + 1, d_px, ch, s_m);
        }
        if c_over > y_over {
            failures.push(format!("z{z:.0}: px-steps had {c_over} places > 1 px vs yardstick {y_over}"));
        }
        if c_mem > y_mem {
            failures.push(format!("z{z:.0}: px-steps had {c_mem} member diffs vs yardstick {y_mem}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("; "));
}
