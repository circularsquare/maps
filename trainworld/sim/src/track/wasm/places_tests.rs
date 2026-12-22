//! Tests for where lines are drawn (`places::*`, `wasm::bundles`).

use std::collections::{BTreeMap, BTreeSet};

use super::*;
use crate::track::frame::merc_k;
use crate::track::places::bundle::{chain_order, find_bundles, strands, BundleParams, BundleResult, Run};
use crate::track::places::near::{Grid, Hit, Tracks};
use crate::track::places::order::{cheapest_sides, BundleOrder};
use crate::track::places::slots::{bundled_middles, slot_px};
use crate::track::places::{
    self, far_step_m, fine_step_m, px_per_unit, sideways_tol_m, Laid, LaidZoom, Widths, JOIN_STEP_M, LAYOUT_ZOOMS,
    OWN_BACK_M, OWN_OVER_M, REACH_PX, SAME_TRACK_M, STRAND_STRIDE, TOL_PX, TURN_COST,
};
use crate::track::wasm::bundles::LINE_LAYOUT;
use crate::track::wasm::polylines::{LINE_BLUEPRINT, LINE_PAIR, LINE_PT_STRIDE, LINE_STRIDE, LINE_STROKE};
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

    let (a, b) = (lay_out(buf), lay_out(&scrambled));
    for (za, zb) in a.zooms.iter().zip(&b.zooms) {
        assert_eq!(za.orders, zb.orders, "orders or their cuts differed at z{}", za.zoom);
    }
    assert_eq!(a.opens, b.opens, "opening zooms differed");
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
        lone_w_px: widths_for(zoom).lone_px,
        fine_step_m: fine_m,
        far_step_m: far_m,
        sideways_tol_m: sideways_tol_m(zoom),
        s0_offset_m,
        keeps_far: zoom == LAYOUT_ZOOMS[0],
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
    let pair_30m = pack_rows(&[
        (1, 0, &[(0.0, 0.0, 0.0), (800.0, 0.0, 0.0)]),
        (2, 0, &[(0.0, 30.0, 0.0), (800.0, 30.0, 0.0)]),
    ]);
    let mut t_sp = Tracks::from_polylines(&pair_30m, LINE_LAYOUT);
    strands(&mut t_sp);
    let o_sp = chain_order(&t_sp);
    let r13 = run_bundles_zoom(&t_sp, &o_sp, 13.0, fine_step_m(13.0), far_step_m(13.0), 0.0);
    let r15 = run_bundles_zoom(&t_sp, &o_sp, 15.0, fine_step_m(15.0), far_step_m(15.0), 0.0);
    assert_eq!(r13.runs.len(), 1, "30 m apart must bundle at z13");
    assert_eq!(r13.runs[0].lines.len(), 2);
    assert_eq!(r15.runs.len(), 0, "30 m apart must NOT bundle at z15");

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

// docs/ui-map.md "High-speed track and lines sharing track"
#[test]
fn places_metres_along_a_bundle_go_on_with_a_line_that_leaves_it() {
    let laid = lay_out(&curve_with_a_line_joining());
    let c = laid.tracks.chains.iter().position(|c| c.real_line == 3).unwrap();
    for z in &laid.zooms {
        let owners = &z.res.owners;
        let at = owners.base[c]..owners.base[c] + owners.len[c];
        let (owner, along) = (&owners.owner[at.clone()], &owners.own_s[at]);
        // At zoom 13 the line is still in the bundle where its track ends, 150 m off.
        assert!(z.zoom > 13.0 || owner.iter().all(|&o| o == 0), "{owner:?}");
        let mut inside = 0;
        for i in (1..owner.len()).filter(|&i| owner[i] >= 0 && owner[i - 1] == owner[i]) {
            // Past an end of the bundle there are no more metres to give.
            let run = &z.res.runs[owner[i] as usize].s_m;
            if [along[i - 1], along[i]].iter().any(|&s| s <= run[0] || s >= run[run.len() - 1]) {
                continue;
            }
            inside += 1;
            let own = |i: usize| (i as f64 * owners.step_m).min(laid.tracks.chains[c].tot_m);
            let (on, track) = (along[i] - along[i - 1], own(i) - own(i - 1));
            // A place takes the metres of the nearest one read, up to half a step off.
            assert!((on - track).abs() < 0.5 * owners.step_m, "z{}: {on:.1} m on from {:.1} m, {:.0} m along the line", z.zoom, along[i - 1], own(i));
        }
        assert!(inside > 100, "z{}: {inside} steps read", z.zoom);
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

impl Laid {
    /// The layout a map zoom is drawn from.
    fn at(&self, zoom: f64) -> &LaidZoom {
        &self.zooms[if zoom >= 14.75 { 0 } else if zoom >= 13.75 { 1 } else { 2 }]
    }
}

/// The app's widths at a layout zoom, Line view at 100% line size.
fn widths_for(zoom: f64) -> Widths {
    let slot_px = slot_w_px_for(zoom);
    Widths { line_px: slot_px / 0.8, slot_px, lone_px: 1.24 * slot_px / 0.8 }
}

fn lay_out(buf: &[f64]) -> Laid {
    places::lay_out(buf, LINE_LAYOUT, LAYOUT_ZOOMS.map(widths_for))
}

/// Pairs of lines that change sides from one stretch of a bundle to the next.
fn side_changes(o: &BundleOrder) -> usize {
    o.lines
        .windows(2)
        .map(|w| {
            let next: Vec<usize> = w[0].iter().filter_map(|l| w[1].iter().position(|m| m == l)).collect();
            next.iter().enumerate().map(|(i, a)| next[i + 1..].iter().filter(|b| *b < a).count()).sum::<usize>()
        })
        .sum()
}

// docs/ui-map.md "High-speed track and lines sharing track"
#[test]
fn places_order_puts_a_line_on_the_side_it_leaves_to() {
    let trunk = [(0.0, 0.0, 0.0), (2000.0, 0.0, 0.0), (3000.0, 0.0, 0.0)];
    let up = [(0.0, 0.0, 0.0), (2000.0, 0.0, 0.0), (2800.0, 200.0, 0.0)];
    let down = [(0.0, 0.0, 0.0), (2000.0, 0.0, 0.0), (2800.0, -200.0, 0.0)];
    // Left of a bundle running east is north, the higher side.
    for (leaves, line, want) in [(&up, 1, [2, 1]), (&up, 2, [1, 2]), (&down, 1, [1, 2]), (&down, 2, [2, 1])] {
        let laid = lay_out(&pack_rows(&[(3 - line, 0, &trunk), (line, 0, leaves)]));
        for z in &laid.zooms {
            assert_eq!(z.res.runs.len(), 1);
            assert!(z.res.runs[0].nx[0].abs() < 0.1 && z.res.runs[0].ny[0] > 0.9, "the bundle runs east");
            assert_eq!(z.orders[0].cuts, vec![0]);
            assert_eq!(z.orders[0].lines, vec![want.to_vec()], "line {line} at z{}", z.zoom);
        }
    }

    // Each of two lines comes in on one side and leaves on the other: they change sides once, where the tracks cross.
    let buf = pack_rows(&[
        (1, 0, &[(-800.0, 204.0, 0.0), (0.0, 4.0, 0.0), (900.0, 4.0, 0.0), (1100.0, -4.0, 0.0), (2000.0, -4.0, 0.0), (2800.0, -204.0, 0.0)]),
        (2, 0, &[(-800.0, -204.0, 0.0), (0.0, -4.0, 0.0), (900.0, -4.0, 0.0), (1100.0, 4.0, 0.0), (2000.0, 4.0, 0.0), (2800.0, 204.0, 0.0)]),
    ]);
    let laid = lay_out(&buf);
    let z = &laid.zooms[0];
    assert_eq!(z.res.runs.len(), 1);
    let o = &z.orders[0];
    assert_eq!(o.lines, vec![vec![2, 1], vec![1, 2]]);
    assert_eq!(side_changes(o), 1);
    let x = z.res.runs[0].x[o.cuts[1]];
    assert!((x - 1000.0).abs() <= 15.0, "changed sides at x={x:.0}, the tracks cross at 1000");
    assert_order_and_dir_invariant(&buf, 15.0);
}

// docs/ui-map.md "High-speed track and lines sharing track"
#[test]
fn places_order_sides_cost_the_least_of_every_combination() {
    let total = |cost: &[[f64; 2]], sides: &[usize]| -> f64 {
        cost.iter().zip(sides).map(|(c, &s)| c[s]).sum::<f64>()
            + sides.windows(2).filter(|w| w[0] != w[1]).count() as f64 * TURN_COST
    };
    let mut lists: Vec<Vec<[f64; 2]>> = vec![
        vec![[0.0, 1.0]],
        vec![[0.0, 1.0], [1.0, 0.0]],
        vec![[0.0, 1.1], [1.1, 0.0]],
        vec![[0.0, 3.0], [1.0, 0.0], [0.0, 3.0]],
        vec![[2.0, 0.0], [0.0, 1.0], [0.0, 1.0], [3.0, 0.0]],
    ];
    let mut seed = 7u32;
    for n in 1..=11 {
        lists.push(
            (0..n)
                .map(|_| {
                    [0, 1].map(|_| {
                        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                        f64::from(seed >> 24) / 100.0
                    })
                })
                .collect(),
        );
    }
    for cost in &lists {
        let n = cost.len();
        let got = total(cost, &cheapest_sides(cost, TURN_COST));
        let best = (0..1usize << n)
            .map(|bits| total(cost, &(0..n).map(|i| bits >> i & 1).collect::<Vec<_>>()))
            .fold(f64::INFINITY, f64::min);
        assert!((got - best).abs() < 1e-9, "{got} against {best} for {cost:?}");
    }
}

/// Three lines round a 1,200 m curve: two all the way, a third that comes in at 600 m and goes at 1,800 m.
fn curve_with_a_line_joining() -> Vec<f64> {
    let r0 = 1200.0_f64;
    let arc = |off: &dyn Fn(f64) -> f64| -> Vec<(f64, f64, f64)> {
        (0..=240)
            .map(|i| {
                let s = f64::from(i) * 10.0;
                let (st, ct) = (s / r0).sin_cos();
                ((r0 + off(s)) * st, r0 - (r0 + off(s)) * ct, 0.0)
            })
            .collect()
    };
    let out = |s: f64| 8.0 + 0.25 * (600.0 - s).max(s - 1800.0).max(0.0);
    pack_rows(&[(1, 0, &arc(&|_| 0.0)), (2, 0, &arc(&|_| 4.0)), (3, 0, &arc(&out))])
}

// docs/ui-map.md "High-speed track and lines sharing track"
#[test]
fn places_slots_bundled_lines_are_one_slot_apart() {
    let laid = lay_out(&curve_with_a_line_joining());
    let mut checked = 0usize;
    for step in 0..=20 {
        let zoom = 13.0 + 0.2 * f64::from(step);
        let (px_u, slot) = (px_per_unit(zoom), slot_w_px_for(zoom));
        let z = laid.at(zoom);
        assert_eq!(z.res.runs.len(), 1);
        let (run, order) = (&z.res.runs[0], &z.orders[0]);
        let middle = bundled_middles(run, order, px_per_unit(z.zoom), px_u);
        for (a, b, lines) in order.stretches(run.s_m.len()) {
            // Each line's drawn points every 10 m of the stretch, clear of the cuts.
            let (s0, s1) = (run.s_m[a] + 60.0, run.s_m[b - 1] - 60.0);
            let drawn: Vec<Vec<(f64, f64)>> = (0..lines.len())
                .map(|i| {
                    let mut v = Vec::new();
                    let mut s = s0;
                    while s < s1 {
                        let j = run.s_m.partition_point(|&q| q <= s) - 1;
                        let f = (s - run.s_m[j]) / (run.s_m[j + 1] - run.s_m[j]);
                        let d = middle[j] + (middle[j + 1] - middle[j]) * f + slot_px(i, lines.len(), slot);
                        let (x, y, nx, ny) = run.spine_at_m(s);
                        v.push((x * px_u + nx * d, y * px_u + ny * d));
                        s += 10.0;
                    }
                    v
                })
                .collect();
            for w in drawn.windows(2) {
                for p in &w[0][1.min(w[0].len())..w[0].len().max(1) - 1] {
                    let apart = w[1]
                        .windows(2)
                        .map(|q| {
                            let (dx, dy) = (q[1].0 - q[0].0, q[1].1 - q[0].1);
                            let f = (((p.0 - q[0].0) * dx + (p.1 - q[0].1) * dy) / (dx * dx + dy * dy)).clamp(0.0, 1.0);
                            (q[0].0 + dx * f - p.0).hypot(q[0].1 + dy * f - p.1)
                        })
                        .fold(f64::INFINITY, f64::min);
                    assert!((apart - slot).abs() < 0.02 * slot, "z{zoom:.1}: {apart:.2} px apart, a slot is {slot:.2}");
                    checked += 1;
                }
            }
        }
    }
    assert!(checked > 2000, "{checked} places checked");
}

// docs/ui-map.md "High-speed track and lines sharing track"
#[test]
fn places_own_look_moves_only_lines_without_room() {
    // Two lines on one track, and a third 20 m north: one bundle at zoom 15, with room between the tracks at 17.
    let buf = pack_rows(&[
        (1, 0, &[(0.0, 0.0, 0.0), (1500.0, 0.0, 0.0)]),
        (2, 0, &[(0.0, 0.0, 0.0), (1500.0, 0.0, 0.0)]),
        (3, 0, &[(0.0, 20.0, 0.0), (1500.0, 20.0, 0.0)]),
    ]);
    let laid = lay_out(&buf);
    let z = &laid.zooms[0];
    assert_eq!(z.res.runs.len(), 1);
    let (run, slot, px_u) = (&z.res.runs[0], slot_w_px_for(17.0), px_per_unit(17.0));
    let mut at = Vec::new();
    for j in 0..run.s_m.len() {
        laid.looks[0].places_px(j, run.per_m(px_u), px_u, widths_for(17.0).lone_px, |_| slot, &mut at);
        let groups = laid.looks[0].groups_at(j);
        let lines: Vec<u32> = groups.iter().map(|g| g.real_line).collect();
        assert_eq!(lines, z.orders[0].lines_at(j), "a shared track keeps the bundle's order");
        assert!((at[2] - groups[2].d * px_u).abs() < 1e-9, "a line with room stays on its track");
        assert!((at[1] - at[0] - slot).abs() < 1e-9, "side by side on one track");
        assert!((at[0] + at[1] - (groups[0].d + groups[1].d) * px_u).abs() < 1e-9, "either side of that track");
    }
    assert_order_and_dir_invariant(&buf, 15.0);
}

// docs/ui-map.md "High-speed track and lines sharing track"
#[test]
fn places_order_reads_past_the_bundle_to_where_two_lines_part() {
    for (one, two, want) in [(0.25, 0.1, [2, 1]), (0.1, 0.25, [1, 2])] {
        // Lines 1 and 2 leave line 3 on one track, are out of its bundle about 480 m on, and part 600 m after that.
        let past = |slope: f64| [(0.0, 3.0, 0.0), (4000.0, 3.0, 0.0), (5100.0, 168.0, 0.0), (7500.0, 168.0 + 2400.0 * slope, 0.0)];
        let (a, b) = (past(one), past(two));
        let laid = lay_out(&pack_rows(&[(1, 0, &a), (2, 0, &b), (3, 0, &[(0.0, 0.0, 0.0), (12000.0, 0.0, 0.0)])]));
        for z in &laid.zooms {
            let r = z.res.runs.iter().position(|r| r.lines.len() == 3).expect("the three lines share a bundle");
            let end = z.res.runs[r].x[z.res.runs[r].x.len() - 1];
            assert!(z.zoom > 13.0 || (4400.0..4600.0).contains(&end), "the bundle ends at x={end:.0} at z13");
            let v = z.orders[r].lines_at(0);
            assert_eq!(v[0], 3, "z{}: both leave to the north of line 3", z.zoom);
            assert_eq!(v[1..], want, "z{}: ordered by where they part", z.zoom);
        }
    }
}

// docs/ui-map.md "High-speed track and lines sharing track"
#[test]
fn places_order_is_the_same_at_every_layout_zoom() {
    // Lines 1 and 2 share a track. Line 3 has its own 40 m north, in their bundle only from zoom 14 out, and goes over
    // to the south 1,500 m on. By itself, zoom 13 would have it south of them from the start.
    let buf = pack_rows(&[
        (1, 0, &[(0.0, 0.0, 0.0), (4000.0, 0.0, 0.0)]),
        (2, 0, &[(0.0, 0.0, 0.0), (3000.0, 0.0, 0.0), (4000.0, 250.0, 0.0)]),
        (3, 0, &[(0.0, 40.0, 0.0), (1500.0, 40.0, 0.0), (1900.0, -60.0, 0.0), (3000.0, -900.0, 0.0)]),
    ]);
    for buf in [scramble_polylines(&buf), buf] {
        let laid = lay_out(&buf);
        let south_to_north = |z: &LaidZoom, x: f64| -> Vec<u32> {
            let run = z.res.runs.iter().position(|r| r.lines.len() > 1 && r.x[0].min(r.x[r.x.len() - 1]) < 100.0).unwrap();
            let (order, run) = (&z.orders[run], &z.res.runs[run]);
            let j = (0..run.x.len()).min_by(|&a, &b| (run.x[a] - x).abs().total_cmp(&(run.x[b] - x).abs())).unwrap();
            let mut v = order.lines_at(j).to_vec();
            if run.ny[j] < 0.0 {
                v.reverse();
            }
            v
        };
        assert_eq!(south_to_north(&laid.zooms[0], 800.0), [1, 2], "line 3 is by itself at z15");
        for z in &laid.zooms[1..] {
            assert_eq!(south_to_north(z, 800.0), [1, 2, 3], "z{}", z.zoom);
        }
        for (near, far) in [(0, 1), (1, 2)] {
            let v = swapped(&laid, near, far);
            assert!(v.iter().all(|s| s.clear_m == 0.0), "another order at z{} than at z{}: {v:?}", LAYOUT_ZOOMS[far], LAYOUT_ZOOMS[near]);
        }
    }
}

// docs/ui-map.md "High-speed track and lines sharing track"
#[test]
fn places_own_look_keeps_the_bundles_order_on_a_shared_track() {
    // One line comes onto the other's track from 6 m north and leaves it 6 m south, all in one bundle.
    let straight = [(0.0, 0.0, 0.0), (2400.0, 0.0, 0.0)];
    let over = [(0.0, 6.0, 0.0), (700.0, 6.0, 0.0), (800.0, 0.0, 0.0), (1600.0, 0.0, 0.0), (1700.0, -6.0, 0.0), (2400.0, -6.0, 0.0)];
    for (a, b) in [(1, 2), (2, 1)] {
        let laid = lay_out(&pack_rows(&[(a, 0, &straight), (b, 0, &over)]));
        let z = &laid.zooms[0];
        assert_eq!(z.res.runs.len(), 1);
        let (run, order, look) = (&z.res.runs[0], &z.orders[0], &laid.looks[0]);
        let mut shared = 0;
        for j in 0..run.s_m.len() {
            let v = look.groups_at(j);
            if (v[1].d - v[0].d).abs() < 0.1 {
                shared += 1;
                assert_eq!([v[0].real_line, v[1].real_line], order.lines_at(j), "at {:.0} m, line {b} goes over", run.s_m[j]);
            }
        }
        assert!(shared > 5, "{shared} places on the shared track");
        assert_eq!(opened_swaps(&laid)[1..], [0.0; 2]);
    }
}

// docs/ui-map.md "High-speed track and lines sharing track"
#[test]
fn places_order_is_the_same_whichever_line_has_the_lower_number() {
    // Two lines leave line 3 to the north and go on together. The one that turns off first, and so is out of
    // the bundle first, lies 3 m south of the other until then: only the vote on where they part puts it north.
    for east in [1.0, -1.0] {
        let row = |v: [(f64, f64); 3]| v.map(|(x, y)| (x * east, y, 0.0));
        let (outer, inner) = (row([(0.0, 0.0), (600.0, 0.0), (1200.0, 180.0)]), row([(0.0, 3.0), (700.0, 3.0), (1300.0, 183.0)]));
        for (out_line, in_line) in [(1, 2), (2, 1)] {
            let through = [(0.0, 0.0, 0.0), (6000.0 * east, 0.0, 0.0)];
            let laid = lay_out(&pack_rows(&[(out_line, 0, &outer), (in_line, 0, &inner), (3, 0, &through)]));
            let z = &laid.zooms[0];
            let r = z.res.runs.iter().position(|r| r.lines.len() == 3).expect("the three lines share a bundle");
            let run = &z.res.runs[r];
            let stays = |line: u32| run.lines[run.lines.binary_search_by_key(&line, |l| l.line).unwrap()].d_px.iter().filter(|d| !d.is_nan()).count();
            assert!(stays(out_line) < stays(in_line), "{} and {} places in the bundle", stays(out_line), stays(in_line));
            let j = run.x.iter().position(|x| (x.abs() - 300.0).abs() < 50.0).expect("a place before the turn");
            let mut south_to_north = z.orders[r].lines_at(j).to_vec();
            if run.ny[j] < 0.0 {
                south_to_north.reverse();
            }
            assert_eq!(south_to_north, [3, in_line, out_line], "going {east}, first out is line {out_line}");
        }
    }
}

/// A real save on the plane the map draws, as the app loads it.
fn load_on_map_plane(path: &str) -> TrackApi {
    let (level, raw) = crate::track::wasm::mend::mend_tests::save_net(path).unwrap_or_else(|| panic!("missing {path}"));
    let moved = TrackApi::convert_save_frame(&raw, 2);
    let mut a = TrackApi::new(0.0, 0.0, true);
    a.set_load_level(level);
    assert!(a.load(if moved.is_empty() { &raw } else { &moved }), "{path} loads");
    a
}

/// Pairs of lines that change sides within `radius_m` of a point at `zoom`, following each track from
/// one bundle on into the next, with each bundle drawn in the look it has at that zoom.
fn side_changes_near(laid: &Laid, zoom: f64, at: (f64, f64), radius_m: f64) -> Vec<(u32, u32, f64, f64)> {
    let z = laid.at(zoom);
    let k = crate::track::frame::merc_k(at.1);
    let owners = &z.res.owners;
    let mut out = Vec::new();
    for (c, ch) in laid.tracks.chains.iter().enumerate() {
        let mut was: BTreeMap<u32, f64> = BTreeMap::new();
        let mut k0 = 0;
        let mut gap = 0usize;
        // The last bundle and its normal there, and whether this one reads the other way from the first. Sides
        // are a bundle's own, not the track's: a track can double back inside a bundle, where nothing crosses.
        let mut last: Option<(i32, f64, f64)> = None;
        let mut way = 1.0;
        for slot in 0..owners.len[c] {
            let s = (slot as f64 * owners.step_m).min(ch.tot_m);
            let (x, y) = ch.pos_at(s, &mut k0);
            let r = owners.owner[owners.base[c] + slot];
            gap = if r < 0 { gap + 1 } else { 0 };
            if (x - at.0).hypot(y - at.1) > radius_m * k || gap > 20 {
                was.clear();
            }
            if r < 0 {
                continue;
            }
            let run = &z.res.runs[r as usize];
            let j = run.place_near(owners.own_s[owners.base[c] + slot]);
            if last.is_some_and(|(q, nx, ny)| q != r && nx * run.nx[j] + ny * run.ny[j] < 0.0) {
                way = -way;
            }
            last = Some((r, run.nx[j], run.ny[j]));
            if (x - at.0).hypot(y - at.1) > radius_m * k {
                continue;
            }
            let open = zoom >= 15.0 && laid.opens_at(r as usize, j) <= zoom;
            let lines: Vec<u32> = if open {
                laid.looks[r as usize].groups_at(j).iter().map(|g| g.real_line).collect()
            } else {
                z.orders[r as usize].lines_at(j).iter().map(|l| l % STRAND_STRIDE).collect()
            };
            let Some(me) = lines.iter().position(|&l| l == ch.real_line) else { continue };
            let mut now: BTreeMap<u32, f64> = BTreeMap::new();
            for (i, &l) in lines.iter().enumerate().filter(|x| *x.1 != ch.real_line) {
                let side = if i > me { way } else { -way };
                now.entry(l).and_modify(|v| *v = if *v == side { side } else { 0.0 }).or_insert(side);
            }
            for (&l, &side) in &now {
                if was.get(&l).is_some_and(|&w| w * side < 0.0) {
                    out.push((ch.real_line.min(l), ch.real_line.max(l), x, y));
                }
            }
            was.extend(now);
        }
    }
    out
}

/// A stretch where two lines in one bundle lie the other way round at the next layout zoom in.
#[derive(Debug)]
struct Swapped {
    lines: [u32; 2],
    /// Where it starts, on the first line's track.
    at: (f64, f64),
    len_m: f64,
    /// The part of it further than one place of the bundle from where the two change sides.
    clear_m: f64,
    /// One of them has two tracks in the bundle somewhere along it.
    two_tracks: bool,
}

/// Every such stretch between the layouts `near` and `far` (by `LAYOUT_ZOOMS`), read every 10 m along the lower line's
/// tracks. At `near` two lines have the order of the bundle they are both in, and else lie as their tracks do.
fn swapped(laid: &Laid, near: usize, far: usize) -> Vec<Swapped> {
    let (zn, zf) = (&laid.zooms[near], &laid.zooms[far]);
    let place = |z: &LaidZoom, c: usize, slot: usize| {
        let owners = &z.res.owners;
        let q = owners.base[c] + slot;
        let r = usize::try_from(owners.owner[q]).ok()?;
        Some((r, z.res.runs[r].place_near(owners.own_s[q])))
    };
    let side = |v: &[u32], a: u32, b: u32| {
        let at = |l: u32| v.iter().position(|&x| x == l);
        at(a).zip(at(b)).map(|(a, b)| if b > a { 1.0 } else { -1.0 })
    };
    let mut out = Vec::new();
    for (c, ch) in laid.tracks.chains.iter().enumerate() {
        let mut open: BTreeMap<u32, Swapped> = BTreeMap::new();
        let mut k = 0;
        for slot in 0..zf.res.owners.len[c] {
            let at = ch.pos_at((slot as f64 * JOIN_STEP_M).min(ch.tot_m), &mut k);
            let mut still = BTreeMap::new();
            if let Some((r, j)) = place(zf, c, slot) {
                let (run, order) = (&zf.res.runs[r], &zf.orders[r]);
                let inner = place(zn, c, slot).map(|(o, i)| {
                    let q = &zn.res.runs[o];
                    (zn.orders[o].lines_at(i), (q.nx[i] * run.nx[j] + q.ny[i] * run.ny[j]).signum())
                });
                let d_px = |l: u32| run.lines[run.lines.binary_search_by_key(&l, |x| x.line).unwrap()].d_px[j];
                let tracks = |l: u32| {
                    let v: std::collections::BTreeSet<u32> =
                        run.hits[j].iter().map(|q| q.chain).filter(|&q| laid.tracks.chains[q as usize].line == l).collect();
                    v.len()
                };
                for &l in order.lines_at(j).iter().filter(|&&l| l > ch.line) {
                    let Some(there) = side(order.lines_at(j), ch.line, l) else { continue };
                    let here = inner.and_then(|(v, way)| side(v, ch.line, l).map(|s| s * way)).unwrap_or_else(|| {
                        let d = d_px(l) - d_px(ch.line);
                        if d.abs() > SAME_TRACK_M * merc_k(run.y[j]) * px_per_unit(zf.zoom) { d.signum() } else { 0.0 }
                    });
                    if here * there >= 0.0 {
                        continue;
                    }
                    let by_turn = [j.saturating_sub(1), (j + 1).min(run.s_m.len() - 1)]
                        .iter()
                        .any(|&q| side(order.lines_at(q), ch.line, l) == Some(here));
                    let mut s = open.remove(&l).unwrap_or(Swapped { lines: [ch.line, l], at, len_m: 0.0, clear_m: 0.0, two_tracks: false });
                    s.len_m += JOIN_STEP_M;
                    s.clear_m += if by_turn { 0.0 } else { JOIN_STEP_M };
                    s.two_tracks |= tracks(ch.line) > 1 || tracks(l) > 1;
                    still.insert(l, s);
                }
            }
            out.extend(std::mem::replace(&mut open, still).into_values());
        }
        out.extend(open.into_values());
    }
    out
}

/// Metres along which two tracks lie the other way round once their bundle opens, over all pairs: where the tracks lie
/// more than `SAME_TRACK_M` apart that way; on one track between ends that lie two ways; and on one track otherwise.
fn opened_swaps(laid: &Laid) -> [f64; 3] {
    let z = &laid.zooms[0];
    let mut out = [0.0; 3];
    for ((run, order), look) in z.res.runs.iter().zip(&z.orders).zip(&laid.looks) {
        let n = run.s_m.len();
        // How far track `b` lies above track `a` at a place: 0 where they count as one, none where either is gone.
        let above = |q: usize, a: u32, b: u32| {
            let d = |c: u32| look.groups_at(q).iter().find(|g| g.chain == c).map(|g| g.d);
            let by = d(b)? - d(a)?;
            Some(if by.abs() > SAME_TRACK_M * merc_k(run.y[q]) { by.signum() } else { 0.0 })
        };
        for j in 0..n {
            let (v, groups) = (order.lines_at(j), look.groups_at(j));
            let rank = |c: u32| v.iter().position(|&l| l == laid.tracks.chains[c as usize].line);
            let len_m = 0.5 * (run.s_m[(j + 1).min(n - 1)] - run.s_m[j.saturating_sub(1)]);
            for (i, a) in groups.iter().enumerate() {
                for b in groups[i + 1..].iter().filter(|b| b.real_line != a.real_line && rank(b.chain) < rank(a.chain)) {
                    let end = |mut places: Box<dyn Iterator<Item = usize>>| {
                        places.find_map(|q| match above(q, a.chain, b.chain) {
                            Some(0.0) => None,
                            side => Some(side.unwrap_or(0.0)),
                        })
                    };
                    let why = if above(j, a.chain, b.chain) != Some(0.0) {
                        0
                    } else if end(Box::new((0..j).rev())).unwrap_or(0.0) * end(Box::new(j + 1..n)).unwrap_or(0.0) < 0.0 {
                        1
                    } else {
                        2
                    };
                    out[why] += len_m;
                }
            }
        }
    }
    out
}

/// A place where two tracks of a bundle change sides once it opens.
#[derive(Debug)]
struct OwnTurn {
    lines: [u32; 2],
    at: (f64, f64),
    /// Metres since the same two last did, and how far the tracks went past each other in between (m, below 0 if they
    /// never did).
    back: Option<(f64, f64)>,
}

/// Every such place, and the furthest any two tracks lie apart where they are drawn the other way round (m).
fn own_turns(laid: &Laid) -> (Vec<OwnTurn>, f64) {
    struct Pair {
        place: usize,
        side: f64,
        /// Metres along the bundle of the last change of side, and how far past each other since.
        turn: Option<(f64, f64)>,
    }
    let (mut out, mut wrong_m) = (Vec::new(), 0.0_f64);
    for (run, look) in laid.zooms[0].res.runs.iter().zip(&laid.looks) {
        let mut pairs: BTreeMap<(u32, u32), Pair> = BTreeMap::new();
        for j in 0..run.s_m.len() {
            let v = look.groups_at(j);
            for (i, low) in v.iter().enumerate() {
                for high in v[i + 1..].iter().filter(|g| g.real_line != low.real_line) {
                    let past_m = (high.d - low.d) / merc_k(run.y[j]);
                    wrong_m = wrong_m.max(-past_m);
                    let side = if low.chain < high.chain { 1.0 } else { -1.0 };
                    let key = (low.chain.min(high.chain), low.chain.max(high.chain));
                    let p = pairs.entry(key).or_insert(Pair { place: j, side, turn: None });
                    if p.place + 1 < j {
                        *p = Pair { place: j, side, turn: None };
                    }
                    if p.side != side {
                        let s_m = 0.5 * (run.s_m[j - 1] + run.s_m[j]);
                        out.push(OwnTurn {
                            lines: [low.real_line.min(high.real_line), low.real_line.max(high.real_line)],
                            at: (run.x[j], run.y[j]),
                            back: p.turn.map(|(from, over)| (s_m - from, over)),
                        });
                        (p.side, p.turn) = (side, Some((s_m, f64::NEG_INFINITY)));
                    }
                    p.place = j;
                    if let Some(t) = &mut p.turn {
                        t.1 = t.1.max(past_m);
                    }
                }
            }
        }
    }
    (out, wrong_m)
}

// docs/ui-map.md "High-speed track and lines sharing track"
#[test]
fn places_own_look_ignores_a_short_shallow_cross() {
    // Three lines share a track. A fourth beside them, 4 m north, goes over to their south for a while and comes back.
    let straight = [(0.0, 0.0, 0.0), (3000.0, 0.0, 0.0)];
    for (over, long, turns) in [(4.0, 200.0, false), (4.0, 600.0, true), (8.0, 200.0, true)] {
        let (out, back) = (1000.0, 1000.0 + long);
        let beside = [
            (0.0, 4.0, 0.0), (out - 20.0, 4.0, 0.0), (out + 20.0, -over, 0.0),
            (back - 20.0, -over, 0.0), (back + 20.0, 4.0, 0.0), (3000.0, 4.0, 0.0),
        ];
        for line in [1, 4] {
            let others = [1, 2, 3, 4].into_iter().filter(|&l| l != line);
            let mut rows: Vec<(u32, u32, &[(f64, f64, f64)])> = others.map(|l| (l, 0, &straight[..])).collect();
            rows.push((line, 0, &beside));
            let buf = pack_rows(&rows);
            let laid = lay_out(&buf);
            assert_eq!(laid.zooms[0].res.runs.len(), 1);
            let (at, _) = own_turns(&laid);
            let case = format!("line {line} goes {over} m over for {long} m");
            assert_eq!(at.len(), if turns { 6 } else { 0 }, "{case}: {at:?}");
            for t in &at {
                assert!([out, back].iter().any(|x| (t.at.0 - x).abs() <= 25.0), "{case}, away from where the tracks cross: {t:?}");
            }

            let order = |laid: &Laid| -> Vec<Vec<u32>> {
                (0..laid.zooms[0].res.runs[0].s_m.len()).map(|j| laid.looks[0].groups_at(j).iter().map(|g| g.real_line).collect()).collect()
            };
            assert_eq!(order(&laid), order(&lay_out(&scramble_polylines(&buf))), "{case}, rows shuffled and turned");
        }
    }
}

// docs/ui-map.md "High-speed track and lines sharing track"
#[test]
#[ignore]
fn places_nyc_woodside_is_one_bundle_until_it_opens() {
    let path = std::env::var("T6179_SAVE")
        .unwrap_or_else(|_| format!("{}/../T-007-real-nyc.save", env!("CARGO_MANIFEST_DIR")));
    let api = load_on_map_plane(&path);
    let laid = lay_out(&api.line_polylines());
    let at = api.from_lonlat(-73.9012, 40.745);
    let at = (at[0], at[1]);
    for z in &laid.zooms {
        let turns: usize = z.orders.iter().map(side_changes).sum();
        println!("z{}: bundles={} side changes={turns}", z.zoom, z.res.runs.len());
    }

    // The bundle with the most lines at the station.
    let z = &laid.zooms[0];
    let k = crate::track::frame::merc_k(at.1);
    let (r, j) = z
        .res
        .runs
        .iter()
        .enumerate()
        .flat_map(|(r, run)| (0..run.s_m.len()).map(move |j| (r, j)))
        .filter(|&(r, j)| (z.res.runs[r].x[j] - at.0).hypot(z.res.runs[r].y[j] - at.1) < 100.0 * k)
        .max_by_key(|&(r, j)| (z.orders[r].lines_at(j).len(), usize::MAX - r, usize::MAX - j))
        .expect("a bundle at Woodside");
    let opens = laid.opens_at(r, j);
    println!("Woodside: bundle {r}, {} lines, opens at {opens:.2}", z.orders[r].lines_at(j).len());
    assert_eq!(z.orders[r].lines_at(j).len(), 17, "Woodside's lines are one bundle");
    assert!(opens > 16.0 && opens < 17.0, "closed at 16 and open at 17, opens at {opens:.2}");
    for zoom in [14.0, 15.0, 16.0] {
        let v = side_changes_near(&laid, zoom, at, 1000.0);
        assert!(v.is_empty(), "z{zoom}: lines cross within 1 km of Woodside: {v:?}");
    }
}

// docs/ui-map.md "High-speed track and lines sharing track"
#[test]
#[ignore]
fn places_warsaw_lone_line_stays_out_of_bundles() {
    let path = std::env::var("T6179_SAVE").expect("pass the Warsaw day-382 save with --save");
    let api = load_on_map_plane(&path);
    let laid = lay_out(&api.line_polylines());
    let at = api.from_lonlat(20.9604, 52.2193);
    let k = crate::track::frame::merc_k(at[1]);
    let z = &laid.zooms[0];

    // Line 4 is the green one, alone on its track where it crosses al. Prymasa.
    let mut near = 0usize;
    for (c, ch) in laid.tracks.chains.iter().enumerate().filter(|(_, ch)| ch.real_line == 4) {
        ch.for_each_sample(10.0, false, |s, x, y, _, _| {
            if (x - at[0]).hypot(y - at[1]) < 60.0 * k {
                near += 1;
                assert!(!z.res.owners.is_owned(c, s), "the lone green line is in a bundle {s:.0} m along");
            }
        });
    }
    assert!(near > 0, "line 4 passes Zachodnia");

    let mut zooms: Vec<f64> = laid.opens.iter().flatten().map(|p| p.opens).collect();
    zooms.sort_by(f64::total_cmp);
    println!("Warsaw opening zooms, {} pieces (the design note has 15.5-16.3):", zooms.len());
    for share in [0, 10, 25, 50, 75, 90, 100] {
        println!("  {share}%: {:.2}", zooms[(zooms.len() - 1) * share / 100]);
    }
}

/// The first of the two `keys` round `zoom`, and how far on it is to the next by how many line widths a metre takes
/// (`linePlace.ts` `placeScale`).
fn between_keys(keys: &[f64], zoom: f64) -> (usize, f64) {
    let scale = |z: f64| 2.0_f64.powf(z) / widths_for(z).line_px;
    let last = keys.len() - 2;
    let i = (0..last).find(|&i| zoom <= keys[i + 1]).unwrap_or(last);
    (i, ((scale(zoom) - scale(keys[i])) / (scale(keys[i + 1]) - scale(keys[i]))).clamp(0.0, 1.0))
}

/// Rows and their places in one view, read the way the app reads them (`linePlace.ts` `placeAt`).
#[derive(Clone)]
struct Drawn {
    lines: Vec<f64>,
    places: Vec<i16>,
    /// Each row's width in Traffic, line widths. None in Line view.
    riders: Option<Vec<f64>>,
}

impl Drawn {
    fn of(buf: &[f64]) -> Drawn {
        let t = places::place_lines(buf, LINE_LAYOUT, LAYOUT_ZOOMS.map(widths_for), None);
        assert_eq!(t.places.len() % 22, 0);
        Drawn { lines: t.polylines, places: t.places, riders: None }
    }

    /// Line view's and Traffic's, of one table.
    fn both(buf: &[f64], riders: &[f64]) -> [Drawn; 2] {
        let t = places::place_lines(buf, LINE_LAYOUT, LAYOUT_ZOOMS.map(widths_for), Some(riders));
        assert_eq!(t.places.len() % 44, 0);
        [None, Some(riders.to_vec())].map(|riders| {
            let from = if riders.is_some() { 22 } else { 0 };
            let places = t.places.chunks_exact(44).flat_map(|r| &r[from..][..22]).copied().collect();
            Drawn { lines: t.polylines.clone(), places, riders }
        })
    }

    /// How wide row `i` is drawn at a share, in line widths: `bandWidth` in `bandConstants.ts`, or its riders' width.
    fn width(&self, i: usize, share: f64) -> f64 {
        self.riders.as_ref().map_or((1.24 - 0.24 * share) * (1.0 - 0.2 * share), |r| r[i])
    }

    fn row(&self, i: usize) -> &[f64] {
        &self.lines[1 + i * LINE_STRIDE..][..LINE_STRIDE]
    }

    /// Row `i`'s points in the packed order.
    fn points(&self, i: usize) -> std::ops::Range<usize> {
        let r = self.row(i);
        r[15] as usize..(r[15] + r[16]) as usize
    }

    fn point(&self, p: usize) -> &[f64] {
        &self.lines[1 + self.lines[0] as usize * LINE_STRIDE + p * LINE_PT_STRIDE..][..LINE_PT_STRIDE]
    }

    fn place(&self, p: usize) -> &[i16] {
        &self.places[22 * p..][..22]
    }

    /// The zoom point `p`'s bundle opens at.
    fn swap(&self, p: usize) -> f64 {
        13.0 + f64::from(self.place(p)[21]) / 1024.0
    }

    /// Where point `p` is drawn at `zoom` (plane units), and its share.
    fn at(&self, p: usize, zoom: f64) -> (f64, f64, f64) {
        let layout = TrackApi::line_place_layout();
        assert_eq!(layout, [22, 1024]);
        let row = self.place(p);
        let word = |i: usize| f64::from(row[i]) / f64::from(layout[1]);
        let swap = self.swap(p);
        let (i, f) = between_keys(&[13.0, 14.0, 15.0, swap - 0.1, swap + 0.1, 17.2, 18.5], zoom);
        let read = |a: usize, b: usize| word(a) * (1.0 - f) + word(b) * f;
        let (east, south) = (read(2 * i, 2 * i + 2), read(2 * i + 1, 2 * i + 3));
        let unit = widths_for(zoom).line_px / px_per_unit(zoom);
        let own = self.point(p);
        (own[0] + east * unit, own[1] - south * unit, read(14 + i, 15 + i))
    }
}

/// The zooms a place is read at: every 0.2, and round a swap at `swap`.
fn zooms_round(swap: f64) -> Vec<f64> {
    let mut v: Vec<f64> = (0..=27).map(|i| 13.0 + 0.2 * f64::from(i)).collect();
    v.extend([swap - 0.1, swap - 0.05, swap, swap + 0.05, swap + 0.1, 18.5]);
    v
}

// docs/ui-map.md "High-speed track and lines sharing track"
#[test]
fn places_table_keeps_bundled_lines_a_slot_apart_and_turns_gently() {
    let buf = curve_with_a_line_joining();
    let laid = lay_out(&buf);
    let d = Drawn::of(&buf);
    let swap = d.swap(d.points(0).start);
    assert!(laid.opens[0].iter().any(|p| (p.opens - swap).abs() < 0.01), "{:?} {swap}", laid.opens);
    let faults = curve_faults(&laid, &d, [0.8; 3]);
    assert!(faults.is_empty(), "{faults:#?}");
}

// docs/ui-map.md "High-speed track and lines sharing track"
#[test]
fn places_traffic_lines_touch_in_a_bundle_whatever_their_riders() {
    let buf = curve_with_a_line_joining();
    let laid = lay_out(&buf);
    let mut faults: Vec<String> = Vec::new();
    for riders in [[1.0, 3.0, 0.4], [2.5, 0.33, 1.6]] {
        let [_, d] = Drawn::both(&buf, &riders);
        faults.extend(curve_faults(&laid, &d, riders).into_iter().map(|f| format!("{riders:?} {f}")));
        for zoom in zooms_round(d.swap(d.points(0).start)) {
            // A limit we accept for now, not the wanted result: a line that joins or leaves is halfway through its move
            // there, so over no more than that move's length it may lie up to 4 px under its neighbour.
            let px_u = px_per_unit(zoom);
            let off = |p: usize| (d.at(p, zoom).0 - d.point(p)[0]).hypot(d.at(p, zoom).1 - d.point(p)[1]) * px_u;
            let move_px = 2.0 * places::table::spread_px(d.points(2).map(off).fold(0.0, f64::max));
            for o in overlaps(&laid, &d, zoom, OVERLAP_PX) {
                // The third line's track comes beside the others at 600 m and parts from them at 1,800 m.
                let m = o.at.0.atan2(1200.0 - o.at.1) * 1200.0;
                let far_px = (m - 600.0).abs().min((m - 1800.0).abs()) * px_u;
                let joins = o.lines[1] == 3 && far_px < move_px && o.len_m * px_u < move_px;
                if !joins || o.most_px > 4.0 {
                    faults.push(format!("{riders:?} z{zoom:.2}: {o:?}"));
                }
            }
        }
    }
    assert!(faults.is_empty(), "{faults:#?}");
}

/// From one point of a stroke to the next, as drawn.
struct Step {
    /// Metres along the stroke's chain, the lower first.
    chain_m: [f64; 2],
    /// px it goes the way its own track does, below 0 for back.
    ahead_px: f64,
    /// Its bundle ends there, so there are no more metres to give.
    past_end: bool,
    /// Its place along the bundle stands still while its track goes on.
    stands_still: bool,
    /// The spine turns more there than the line, this far off it, can follow going ahead.
    turns_back: bool,
    /// Its two ends begin to open at zooms of their own, and one of them has.
    opening: bool,
}

fn steps(laid: &Laid, d: &Drawn, s: &places::near::Stroke, zoom: f64) -> Vec<Step> {
    let ps: Vec<usize> = d.points(s.orig_row as usize).collect();
    let mut m = 0.0;
    let mut out = Vec::new();
    for w in ps.windows(2) {
        let (a, b, p, q) = (d.point(w[0]), d.point(w[1]), d.at(w[0], zoom), d.at(w[1], zoom));
        let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
        let len = dx.hypot(dy);
        let on = [m, m + len / merc_k(0.5 * (a[1] + b[1]))];
        m = on[1];
        if len < 1e-9 {
            continue;
        }
        let chain_m = if s.turned == (s.chain_dir > 0) { [s.tot_m - on[1], s.tot_m - on[0]] } else { on };
        let chain_m = chain_m.map(|v| s.chain_off_m + v);
        let ahead_px = ((q.0 - p.0) * dx + (q.1 - p.1) * dy) / len * px_per_unit(zoom);
        let opens = [w[0], w[1]].map(|p| d.swap(p));
        let opening = (opens[0] - opens[1]).abs() > 1e-3 && zoom > opens[0].min(opens[1]) - 0.1 && zoom < opens[0].max(opens[1]) + 0.1;
        let mut step = Step { chain_m, ahead_px, past_end: false, stands_still: false, turns_back: false, opening };
        for z in [zoom.ceil(), zoom.floor()].map(|z| (15.0 - z).clamp(0.0, 2.0) as usize) {
            let res = &laid.zooms[z].res;
            let owners = &res.owners;
            let (base, last) = (owners.base[s.chain as usize], owners.len[s.chain as usize] - 1);
            let slot = |v: f64| base + (v as usize).min(last);
            let slots = slot((chain_m[0] / owners.step_m).floor())..slot((chain_m[1] / owners.step_m).ceil());
            for i in slots.filter(|&i| owners.owner[i] >= 0 && owners.owner[i] == owners.owner[i + 1]) {
                let run = &res.runs[owners.owner[i] as usize];
                let [a, b] = [i, i + 1].map(|i| run.spine_at_m(owners.own_s[i]));
                let off = ((p.0 - a.0) * a.2 + (p.1 - a.1) * a.3).abs();
                step.past_end |= owners.own_s[i..i + 2].iter().any(|&m| m <= run.s_m[0] || m >= run.s_m[run.s_m.len() - 1]);
                step.stands_still |=(owners.own_s[i + 1] - owners.own_s[i]).abs() < 0.5 * owners.step_m;
                step.turns_back |= off * (a.2 * b.3 - a.3 * b.2).abs() > (a.0 - b.0).hypot(a.1 - b.1);
            }
        }
        out.push(step);
    }
    out
}

/// Where the lines of `curve_with_a_line_joining` don't lie side by side with nothing between them until their bundle
/// opens, or don't come and go gently. `wide` has the room each takes, in line widths.
fn curve_faults(laid: &Laid, d: &Drawn, wide: [f64; 3]) -> Vec<String> {
    let mut faults: Vec<String> = Vec::new();
    let (cx, cy) = (0.0, 1200.0);
    let swap = d.swap(d.points(0).start);
    for zoom in zooms_round(swap) {
        let px_u = px_per_unit(zoom);
        // Each line's drawn radius along the curve (px), by angle.
        let radius: Vec<Vec<(f64, f64)>> = (0..3)
            .map(|i| {
                d.points(i)
                    .map(|p| {
                        let (x, y, _) = d.at(p, zoom);
                        ((x - cx).atan2(cy - y), (x - cx).hypot(y - cy) * px_u)
                    })
                    .collect()
            })
            .collect();
        for (i, v) in radius.iter().enumerate() {
            let own: Vec<f64> = d.points(i).map(|p| (d.point(p)[0] - cx).hypot(d.point(p)[1] - cy) * px_u).collect();
            let steps = steps(laid, d, laid.tracks.strokes.iter().find(|s| s.orig_row as usize == i).unwrap(), zoom);
            assert_eq!(steps.len() + 1, v.len());
            for (k, (w, step)) in v.windows(2).zip(&steps).enumerate() {
                let at = format!("z{zoom:.2} line {i} at {:.0} m (past its bundle's end {})", w[0].0 * 1200.0, step.past_end);
                // Each end is stored to about 0.01 px.
                if step.ahead_px <= -0.02 {
                    faults.push(format!("{at}: {:.2} px back", -step.ahead_px));
                }
                let along = ((w[1].0 - w[0].0) * 1200.0 * px_u).max(1e-9);
                // What the easing adds: a line leaving the bundle turns between its direction and its own track's anyway.
                let (turn, track) = ((w[1].1 - w[0].1) / along, (own[k + 1] - own[k]) / along);
                let added = (turn - track.max(0.0)).max(track.min(0.0) - turn);
                if added >= 1.0 / 2.5 {
                    faults.push(format!("{at}: turns 1 in {:.2}", 1.0 / added));
                }
            }
        }
        let read = |i: usize, angle: f64| {
            let v = &radius[i];
            let k = v.partition_point(|q| q.0 < angle).clamp(1, v.len() - 1);
            let f = (angle - v[k - 1].0) / (v[k].0 - v[k - 1].0);
            v[k - 1].1 + (v[k].1 - v[k - 1].1) * f
        };
        // The third line is beside the others from 600 to 1,800 m; those two run together all the way.
        for m in (300..=2100).step_by(25) {
            let at: Vec<f64> = (0..3).map(|i| read(i, f64::from(m) / 1200.0)).collect();
            let mut gaps = vec![at[1] - at[0]];
            if (1150..=1250).contains(&m) {
                gaps.push(at[2] - at[1]);
            }
            // Once the bundle is open, tracks that lie more than a slot apart stay where they are. That holds at the
            // stored zooms, and between two of them the gap is at most what a blend of theirs gives.
            for (k, (out, two)) in gaps.into_iter().zip(wide.windows(2)).enumerate() {
                // Edges touch square to the lines, and a bundle's middle slants where a line leaves it. Between narrow
                // slots reading straight out from the curve's centre is as good.
                let slant = |i: usize| (read(i, f64::from(m + 10) / 1200.0) - read(i, f64::from(m - 10) / 1200.0)) / (20.0 * px_u);
                let gap = if d.riders.is_some() { out / 1.0_f64.hypot(0.5 * (slant(k) + slant(k + 1))) } else { out };
                let slot = 0.5 * (two[0] + two[1]) * widths_for(zoom).line_px;
                let (least, most) = if zoom <= swap - 0.1 + 1e-9 {
                    (slot, slot)
                } else {
                    let keys = [swap - 0.1, swap + 0.1, 17.2, 18.5];
                    let (i, f) = between_keys(&keys, zoom);
                    let widths = |z: f64| {
                        let apart = if z > swap { 4.0 * px_per_unit(z) / widths_for(z).line_px } else { 0.0 };
                        apart.max(0.5 * (two[0] + two[1]))
                    };
                    (slot - 0.3, (widths(keys[i]) * (1.0 - f) + widths(keys[i + 1]) * f) * widths_for(zoom).line_px)
                };
                // Each of the two may lie 0.1 px off between its stored points.
                if gap <= least - 0.25 || gap >= most + 0.25 {
                    faults.push(format!("z{zoom:.2} at {m} m: {gap:.2} px, not {least:.2} to {most:.2}"));
                }
            }
        }
    }
    for p in d.points(0) {
        assert_eq!(d.place(p)[14..18], [1024; 4], "bundled up to the swap");
    }
    faults
}

// docs/ui-map.md "High-speed track and lines sharing track"
#[test]
fn places_line_view_is_the_same_whatever_the_riders() {
    let buf = curve_with_a_line_joining();
    let alone = Drawn::of(&buf);
    let [even, traffic] = Drawn::both(&buf, &[0.8; 3]);
    let far = even.places.iter().zip(&traffic.places).map(|(a, b)| (i32::from(*a) - i32::from(*b)).abs()).max();
    assert!(far <= Some(1), "riders as wide as a slot give Line's places: {far:?} off");
    let [line, traffic] = Drawn::both(&buf, &[1.0, 3.0, 0.4]);
    assert_ne!(line.places, traffic.places);
    for d in [&even, &line] {
        assert_kept(&buf, d);
        for i in 0..3 {
            let mut at = d.points(i);
            // Traffic's bends add points, so some of Line's own added ones may go.
            for (p, own) in packed_points(&buf, i).enumerate() {
                let q = at.find(|&q| d.point(q) == own).expect("the row keeps its own points");
                let was = alone.points(i).find(|&q| alone.point(q) == own).expect("the row keeps its own points");
                assert_eq!(d.place(q), alone.place(was), "row {i} point {p}");
            }
        }
    }
}

// docs/ui-map.md "High-speed track and lines sharing track"
#[test]
fn places_traffic_moves_neighbours_gently_where_a_line_gets_wider() {
    // Two lines on one track, and at the station halfway the first gets three times as wide.
    let (west, east) = (straight(0.0)[..=20].to_vec(), straight(0.0)[20..].to_vec());
    let buf = pack_rows(&[(1, 0, &west), (1, 0, &east), (2, 0, &west), (2, 0, &east)]);
    let [_, d] = Drawn::both(&buf, &[1.0, 3.0, 1.0, 1.0]);
    let swap = d.swap(d.points(0).start);
    for zoom in zooms_round(swap) {
        let (px_u, line_px) = (px_per_unit(zoom), widths_for(zoom).line_px);
        let ys = |rows: [usize; 2]| -> Vec<(f64, f64)> {
            rows.into_iter().flat_map(|i| d.points(i)).map(|p| (d.point(p)[0] * px_u, d.at(p, zoom).1 * px_u)).collect()
        };
        let lines = [ys([0, 1]), ys([2, 3])];
        for w in lines.iter().flat_map(|v| v.windows(2)) {
            let (along, by) = (w[1].0 - w[0].0, (w[1].1 - w[0].1).abs());
            assert!(by < 0.4 * along + 0.1, "z{zoom:.2} at {:.0} px: {by:.2} px in {along:.2}", w[0].0);
        }
        let gap = |e: usize| {
            let at = |v: &Vec<(f64, f64)>| if e == 0 { v[0].1 } else { v[v.len() - 1].1 };
            (at(&lines[0]) - at(&lines[1])).abs()
        };
        assert!((gap(0) - line_px).abs() < 0.25, "z{zoom:.2}: {:.2} px apart at the thin end", gap(0));
        assert!((gap(1) - 2.0 * line_px).abs() < 0.25, "z{zoom:.2}: {:.2} px apart at the wide end", gap(1));
    }
}

// docs/ui-map.md "High-speed track and lines sharing track"
#[test]
fn places_table_leaves_a_lone_line_on_its_track_and_keeps_every_point() {
    let lone: Vec<(f64, f64, f64)> =
        (0..60).map(|i| (f64::from(i) * 50.0, 40_000.0 + f64::from(i * i), 0.0)).collect();
    let a: Vec<(f64, f64, f64)> = (0..=40).map(|i| (f64::from(i) * 60.0, 0.0, 0.0)).collect();
    let b: Vec<(f64, f64, f64)> =
        (0..=40).map(|i| (f64::from(i) * 60.0, 4.0 + 20.0 * f64::from((i - 20).max(0)), 0.0)).collect();
    let buf = pack_rows(&[(9, 0, &lone), (1, 0, &a), (2, 0, &b)]);
    let d = Drawn::of(&buf);
    assert_eq!(d.points(0).len(), lone.len(), "no point is added to a line that never leaves its track");
    for p in d.points(0) {
        assert!(d.place(p)[..21].iter().all(|&w| w == 0));
    }
    assert!(d.points(1).len() + d.points(2).len() > a.len() + b.len(), "points are added where the two part");
    assert_kept(&buf, &d);
    let [_, traffic] = Drawn::both(&buf, &[4.3, 1.0, 2.0]);
    assert!(traffic.points(0).all(|p| traffic.place(p)[..21].iter().all(|&w| w == 0)), "in Traffic too, however wide");
    assert_kept(&buf, &traffic);
}

/// Row `i`'s points in packed rows.
fn packed_points(buf: &[f64], i: usize) -> impl Iterator<Item = &[f64]> {
    let r = &buf[1 + i * LINE_STRIDE..][..LINE_STRIDE];
    let from = 1 + buf[0] as usize * LINE_STRIDE + r[15] as usize * LINE_PT_STRIDE;
    buf[from..][..r[16] as usize * LINE_PT_STRIDE].chunks_exact(LINE_PT_STRIDE)
}

/// Every point of `buf` is in `d` as it was, in order, with a table row for each point.
fn assert_kept(buf: &[f64], d: &Drawn) {
    let n = buf[0] as usize;
    assert_eq!(d.lines[0], buf[0]);
    let mut next = 0;
    for i in 0..n {
        assert_eq!(buf[1 + i * LINE_STRIDE..][..15], d.row(i)[..15]);
        let mut at = d.points(i);
        assert_eq!(at.start, next);
        next = at.end;
        for (q, p) in packed_points(buf, i).enumerate() {
            assert!(at.any(|k| d.point(k) == p), "row {i} lost its point {q}");
        }
    }
    assert_eq!(d.places.len(), 22 * next);
    assert_eq!(d.lines.len(), 1 + n * LINE_STRIDE + next * LINE_PT_STRIDE);
}

// docs/ui-map.md "High-speed track and lines sharing track"
#[test]
fn places_table_is_the_same_for_shuffled_and_turned_rows() {
    let buf = curve_with_a_line_joining();
    let (d, t) = (Drawn::of(&buf), Drawn::of(&scramble_polylines(&buf)));
    let n = buf[0] as usize;
    for i in 0..n {
        let a: Vec<usize> = d.points(i).collect();
        let mut b: Vec<usize> = t.points(n - 1 - i).collect();
        if (n - 1 - i) % 2 == 1 {
            b.reverse();
        }
        assert_eq!(a.len(), b.len(), "row {i}");
        for (&p, &q) in a.iter().zip(&b) {
            let far = (d.point(p)[0] - t.point(q)[0]).hypot(d.point(p)[1] - t.point(q)[1]);
            assert!(far < 1e-6, "row {i}: a point {far} away");
            assert_eq!(d.place(p), t.place(q), "row {i}");
        }
    }
}

// docs/ui-map.md "High-speed track and lines sharing track"
#[test]
fn places_table_eases_a_single_onto_a_double_until_its_rails_part() {
    let single: Vec<(f64, f64, f64)> = (0..=20).map(|i| (f64::from(i) * 25.0, 2.0, 0.0)).collect();
    let double: Vec<(f64, f64, f64)> = (20..=40).map(|i| (f64::from(i) * 25.0, 0.0, 1.0)).collect();
    let d = Drawn::of(&pack_rows(&[(1, 0, &single), (1, LINE_PAIR, &double)]));
    let end = d.points(0).end - 1;
    let start = d.points(1).start;
    for (zoom, far) in [(13.0, 0.0), (15.0, 0.0), (18.5, 2.0)] {
        let ((_, y, _), (_, to, _)) = (d.at(end, zoom), d.at(start, zoom));
        // A table unit is about 0.008 px.
        assert!((y - to - far).abs() * px_per_unit(zoom) < 0.02, "z{zoom}: the single ends {:.2} m off the double's middle", y - to);
    }
    // The ease is over within 25 m, 2 m at 1 in 12.5.
    for p in d.points(0).filter(|&p| d.point(p)[0] < 474.0) {
        assert!(d.place(p)[..21].iter().all(|&w| w == 0));
    }
}

// docs/ui-map.md "High-speed track and lines sharing track"
#[test]
fn places_table_draws_a_branch_from_where_its_line_is_drawn() {
    let along = |a: i32, b: i32, y: f64| -> Vec<(f64, f64, f64)> {
        (a..=b).map(|i| (f64::from(i) * 50.0, y, 0.0)).collect()
    };
    // Line 1 runs on through 1,200 m, where a stub of it goes off to the other side from lines 2 and 3.
    let stub: Vec<(f64, f64, f64)> = (0..=4).map(|i| (1200.0 + 10.0 * f64::from(i), -4.0 * f64::from(i), 0.0)).collect();
    let buf = pack_rows(&[
        (1, 0, &along(-16, 24, 0.0)),
        (1, 0, &along(24, 60, 0.0)),
        (1, 0, &stub),
        (2, 0, &along(-16, 60, 4.0)),
        (3, 0, &along(-16, 60, 8.0)),
    ]);
    let d = Drawn::of(&buf);
    assert_eq!(lay_out(&buf).tracks.ties.len(), 1, "no chain runs on into the stub");

    let (through, stub) = (d.points(0).end - 1, d.points(2).start);
    let swap = d.swap(through);
    let mut most = 0.0_f64;
    for zoom in zooms_round(swap) {
        let px_u = px_per_unit(zoom);
        let (p, q) = (d.at(through, zoom), d.at(stub, zoom));
        let gap = (p.0 - q.0).hypot(p.1 - q.1) * px_u;
        assert!(gap < 0.05, "z{zoom:.2}: the stub starts {gap:.2} px off its line");
        most = most.max((p.0 - 1200.0).hypot(p.1) * px_u);
    }
    assert!(most > 3.0, "the line is drawn {most:.2} px off its track there");
}

/// A stroke's end that meets others: the stroke, its point on the ground, and its point in `d`.
#[derive(Clone, Copy)]
struct End {
    stroke: usize,
    own: (f64, f64),
    p: usize,
}

/// Every two stroke ends that meet.
fn meetings(laid: &Laid, d: &Drawn) -> Vec<[End; 2]> {
    let mut at: BTreeMap<usize, Vec<End>> = BTreeMap::new();
    for (e, meet) in laid.tracks.meets.iter().enumerate() {
        let s = &laid.tracks.strokes[e / 2];
        let row = d.points(s.orig_row as usize);
        let p = if (e % 2 == 1) != s.turned { row.end - 1 } else { row.start };
        let own = s.own_at(if e % 2 == 0 { 0 } else { s.x.len() - 1 });
        if let Some(m) = meet {
            at.entry(*m).or_default().push(End { stroke: e / 2, own, p });
        }
    }
    at.values().flat_map(|v| (0..v.len()).flat_map(move |i| v[i + 1..].iter().map(move |b| [v[i], *b]))).collect()
}

/// How much further apart two ends are drawn than they lie on the ground, px, at each of `zooms_round`.
fn wider_px(d: &Drawn, [a, b]: [End; 2]) -> Vec<(f64, f64)> {
    let ground = (a.own.0 - b.own.0).hypot(a.own.1 - b.own.1);
    zooms_round(d.swap(a.p))
        .into_iter()
        .map(|zoom| {
            let (p, q) = (d.at(a.p, zoom), d.at(b.p, zoom));
            (zoom, ((p.0 - q.0).hypot(p.1 - q.1) - ground) * px_per_unit(zoom))
        })
        .collect()
}

// docs/ui-map.md "High-speed track and lines sharing track"
#[test]
fn places_table_eases_every_end_at_a_double_together() {
    let along = |a: (f64, f64), b: (f64, f64)| -> Vec<(f64, f64, f64)> {
        (0..=20).map(|i| f64::from(i) / 20.0).map(|f| (a.0 + (b.0 - a.0) * f, a.1 + (b.1 - a.1) * f, 0.0)).collect()
    };
    // The third end meets the double only through the first: it leaves almost the way the double does.
    let branch = pack_rows(&[
        (1, 0, &along((-500.0, 1.0), (0.0, 1.0))),
        (1, LINE_PAIR, &along((0.0, 0.0), (500.0, 0.0))),
        (1, 0, &along((0.0, 1.0), (400.0, -299.0))),
    ]);
    // A single 2 m long between two doubles, all of it at one joint.
    let short = pack_rows(&[
        (1, LINE_PAIR, &along((-500.0, 0.0), (0.0, 0.0))),
        (1, 0, &[(0.0, 1.0, 0.0), (2.0, 1.0, 0.0)]),
        (1, LINE_PAIR, &along((2.0, 0.5), (500.0, 0.5))),
    ]);
    for (buf, pairs) in [(branch, 3), (short, 6)] {
        let (laid, d) = (lay_out(&buf), Drawn::of(&buf));
        assert_kept(&buf, &d);
        let met = meetings(&laid, &d);
        assert_eq!(met.len(), pairs);
        for pair in met {
            for (zoom, over) in wider_px(&d, pair) {
                assert!(over < 0.05, "z{zoom:.2}: ends of {} and {} {over:.2} px wider", pair[0].stroke, pair[1].stroke);
            }
            let (p, q) = (d.at(pair[0].p, 15.0), d.at(pair[1].p, 15.0));
            assert!((p.0 - q.0).hypot(p.1 - q.1) * px_per_unit(15.0) < 0.05, "z15: apart");
        }
    }
}

// docs/ui-map.md "High-speed track and lines sharing track"
#[test]
fn places_table_pushes_lines_apart_where_they_are_drawn() {
    // Lines 1 and 2 share a track. Line 1 eases off it onto its double from 36 m before the end, and goes back to
    // the shared track zoomed in, so line 2 has to be beside it there all the way.
    let along = |a: f64, b: f64, y: f64| -> Vec<(f64, f64, f64)> {
        (0..=40).map(|i| (a + (b - a) * f64::from(i) / 40.0, y, 0.0)).collect()
    };
    let d = Drawn::of(&pack_rows(&[
        (1, 0, &along(-1000.0, 0.0, 2.9)),
        (1, LINE_PAIR, &along(0.0, 1000.0, 0.0)),
        (2, 0, &along(-1000.0, 1000.0, 2.9)),
    ]));
    let y_at = |row: usize, x: f64, zoom: f64| {
        let v: Vec<(f64, f64, f64)> = d.points(row).map(|p| d.at(p, zoom)).collect();
        let w = v.windows(2).find(|w| w[0].0 <= x && x <= w[1].0).expect("a point either side");
        w[0].1 + (w[1].1 - w[0].1) * (x - w[0].0) / (w[1].0 - w[0].0)
    };
    // Nearer the double, line 1 is on its way from this push to none.
    for (zoom, near) in [(17.2, 25), (18.5, 12)] {
        for back in near..=60 {
            let x = -f64::from(back);
            let gap = (y_at(2, x, zoom) - y_at(0, x, zoom)).abs() * px_per_unit(zoom);
            // The push is read every 10 m, which misses the corner where the ease begins by up to 0.25 px, and each
            // line may lie 0.1 px off between its stored points.
            assert!(gap > slot_w_px_for(zoom) - 0.5, "z{zoom} at {x} m: {gap:.2} px apart");
        }
    }
}

// docs/ui-map.md "High-speed track and lines sharing track"
#[test]
fn places_table_keeps_two_places_that_lie_within_one_step() {
    let line = |v: &[(f64, f64)]| -> Vec<(f64, f64, f64)> {
        let mut out = vec![(v[0].0, v[0].1, 0.0)];
        for w in v.windows(2) {
            out.extend((1..=14).map(|i| f64::from(i) / 14.0).map(|f| {
                (w[0].0 + (w[1].0 - w[0].0) * f, w[0].1 + (w[1].1 - w[0].1) * f, 0.0)
            }));
        }
        out
    };
    // Two long branches of line 1 end 6 m apart on a shorter piece of it. Line 2 pushes the one to one side, line 3
    // the other to the other.
    let mut buf = pack_rows(&[
        (1, LINE_STROKE, &line(&[(300.0, 8000.0), (300.0, 100.0), (1002.0, 0.0)])),
        (1, 0, &line(&[(1008.0, 0.0), (1710.0, -100.0), (1710.0, -8000.0)])),
        (1, 0, &line(&[(0.0, 0.0), (1002.0, 0.0)])),
        (1, LINE_STROKE, &[(1002.0, 0.0, 0.0), (1008.0, 0.0, 0.0)]),
        (1, 0, &line(&[(1008.0, 0.0), (1700.0, 0.0)])),
        (2, 0, &line(&[(300.0, 104.0), (1002.0, 4.0)])),
        (3, 0, &line(&[(1008.0, -4.0), (1710.0, -104.0)])),
        (1, 0, &[(1002.0, 0.0, 0.0), (1005.0, 0.0, 0.0), (1008.0, 0.0, 0.0)]),
    ]);
    // The short piece draws the last row: it is its line's second stroke.
    buf[1 + 7 * LINE_STRIDE + 14] = 1.0;
    let (laid, d) = (lay_out(&buf), Drawn::of(&buf));
    assert_kept(&buf, &d);
    let (by, row) = (d.points(3), d.points(7).start);
    assert_eq!(d.place(row), d.place(by.start), "the drawn row starts where its stroke does");
    assert_eq!(d.place(row + 2), d.place(by.end - 1), "and ends where it does");
    for ((&a, &m), &b) in d.place(row).iter().zip(d.place(row + 1)).zip(d.place(row + 2)) {
        assert!((f64::from(a) + f64::from(b) - 2.0 * f64::from(m)).abs() <= 1.0, "halfway: {a} {m} {b}");
    }
    let chain = |row: u32| laid.tracks.strokes.iter().find(|s| s.orig_row == row).unwrap().chain as usize;
    let turn = |row: u32| laid.chains.iter().position(|&c| c == chain(row)).unwrap();
    assert_eq!(laid.tracks.chains[chain(3)].parts.len(), 3, "the short piece is inside a chain");
    assert!(turn(3) > turn(0) && turn(3) > turn(1), "both places are set before that chain");
    let off = |p: usize| d.at(p, 15.0).1 * px_per_unit(15.0);
    let (a, b) = (off(d.points(3).start), off(d.points(3).end - 1));
    assert!((a - b).abs() > 3.0, "the two places lie {a:.2} and {b:.2} px off the track");
    for pair in meetings(&laid, &d) {
        for (zoom, over) in wider_px(&d, pair) {
            assert!(over < 0.05, "z{zoom:.2}: ends of {} and {} {over:.2} px apart", pair[0].stroke, pair[1].stroke);
        }
    }
}

/// How two lines are drawn at a zoom.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Look {
    /// They are in no bundle together.
    Apart,
    /// Where their bundle begins to open, or past that on their own tracks.
    Own,
    /// In one bundle, near a place where its lines or their order change.
    Easing,
    /// Between two layout zooms, only one of which bundles them.
    OneZoom,
    /// Between two layout zooms that have the two in different orders.
    OtherOrder,
    /// In one bundle and clear of all that.
    Settled,
}

/// A stretch along which the strokes of two lines overlap as drawn.
#[derive(Debug)]
struct Overlap {
    lines: [u32; 2],
    /// Where it is worst, on the first line's own track (plane units).
    at: (f64, f64),
    len_m: f64,
    most_px: f64,
    /// The least the two tracks lie apart there, px.
    tracks_px: f64,
    /// The last of `Look` along it.
    look: Look,
    /// How far the other line gets to the right (below 0) and to the left, px.
    sides: [f64; 2],
}

impl Overlap {
    /// The one line goes over to the other's other side, half a slot clear of it on both.
    fn crosses(&self, zoom: f64) -> bool {
        let clear = 0.5 * slot_w_px_for(zoom);
        self.sides[0] < -clear && self.sides[1] > clear
    }
}

/// Every place where two lines that go the same way are drawn overlapping by more than `over_px` at `zoom`, outside
/// their swaps, read every 10 m.
fn overlaps(laid: &Laid, d: &Drawn, zoom: f64, over_px: f64) -> Vec<Overlap> {
    struct Spot {
        line: u32,
        at: (f64, f64),
        own: (f64, f64),
        width: f64,
        /// Of the table's points before and after it, which open at zooms of their own.
        swaps: [f64; 2],
        strand: u32,
        /// By layout: the bundle, and metres along it.
        runs: [(i32, f64); 2],
        /// The next spot is on the same stroke.
        goes_on: bool,
    }
    let px_u = px_per_unit(zoom);
    let line_px = widths_for(zoom).line_px;
    // The layouts of the zooms either side, one layout twice at its own zoom.
    let layouts = [zoom.ceil(), zoom.floor()].map(|z| (15.0 - z).clamp(0.0, 2.0) as usize);
    // Where a line of a bundle gets wider or narrower, its slots move as they do where its lines change.
    let mut widths_change: std::collections::HashMap<(usize, i32), Vec<f64>> = Default::default();
    for (c, chain) in laid.tracks.chains.iter().enumerate() {
        for w in chain.parts.windows(2) {
            let [a, b] = [w[0].0, w[1].0].map(|s| &laid.tracks.strokes[s]);
            if d.width(a.orig_row as usize, 1.0) != d.width(b.orig_row as usize, 1.0) {
                for z in layouts {
                    let owners = &laid.zooms[z].res.owners;
                    widths_change.entry((z, owners.owner_at(c, b.chain_off_m))).or_default().push(owners.own_s_at(c, b.chain_off_m));
                }
            }
        }
    }
    let look = |p: &Spot, q: &Spot, opens: bool| {
        let one: Vec<bool> = p.runs.iter().zip(&q.runs).map(|(a, b)| a.0 == b.0 && a.0 >= 0).collect();
        if !one.contains(&true) {
            return Look::Apart;
        }
        if opens {
            return Look::Own;
        }
        if one.contains(&false) {
            return Look::OneZoom;
        }
        // A jump is spread over 120 px at most of the times (`EASE_LONG_PX`), at the key zoom below this one.
        let clear_m = 240.0 / (px_u * merc_k(p.own.1));
        let (mut settled, mut first) = (true, Vec::new());
        for ((&z, a), b) in layouts.iter().zip(&p.runs).zip(&q.runs) {
            let (run, order) = (&laid.zooms[z].res.runs[a.0 as usize], &laid.zooms[z].orders[a.0 as usize]);
            let ends = order.cuts.iter().map(|&c| run.s_m[c.min(run.s_m.len() - 1)]).chain(run.s_m.last().copied());
            let ends = ends.chain(widths_change.get(&(z, a.0)).into_iter().flatten().copied());
            settled &= ends.into_iter().all(|e| (e - a.1).abs() > clear_m && (e - b.1).abs() > clear_m);
            let lines = order.lines_at(run.place_from(a.1, None));
            first.push(lines.iter().find(|&&l| l == p.strand || l == q.strand).copied());
        }
        if first[0] != first[1] { Look::OtherOrder } else if settled { Look::Settled } else { Look::Easing }
    };
    let mut spots: Vec<Spot> = Vec::new();
    for s in &laid.tracks.strokes {
        let ps: Vec<usize> = d.points(s.orig_row as usize).collect();
        let mut on = vec![0.0];
        for w in ps.windows(2) {
            let (a, b) = (d.point(w[0]), d.point(w[1]));
            on.push(on.last().unwrap() + (a[0] - b[0]).hypot(a[1] - b[1]) / merc_k(0.5 * (a[1] + b[1])));
        }
        let drawn: Vec<(f64, f64, f64)> = ps.iter().map(|&p| d.at(p, zoom)).collect();
        let tot = *on.last().unwrap();
        let n = (tot / 10.0).ceil().max(1.0) as usize;
        let mut k = 0;
        for i in 0..=n {
            let m = tot * i as f64 / n as f64;
            while k + 2 < on.len() && on[k + 1] < m {
                k += 1;
            }
            let f = if on[k + 1] > on[k] { ((m - on[k]) / (on[k + 1] - on[k])).clamp(0.0, 1.0) } else { 0.0 };
            let mix = |a: f64, b: f64| a + (b - a) * f;
            let (a, b, p, q) = (drawn[k], drawn[k + 1], d.point(ps[k]), d.point(ps[k + 1]));
            let share = mix(a.2, b.2);
            let along = if s.turned == (s.chain_dir > 0) { s.tot_m - m } else { m };
            spots.push(Spot {
                line: s.real_line,
                at: (mix(a.0, b.0) * px_u, mix(a.1, b.1) * px_u),
                own: (mix(p[0], q[0]), mix(p[1], q[1])),
                width: d.width(s.orig_row as usize, share) * line_px,
                swaps: [d.swap(ps[k]), d.swap(ps[k + 1])],
                strand: s.line,
                runs: layouts.map(|z: usize| {
                    let (owners, c, m) = (&laid.zooms[z].res.owners, s.chain as usize, s.chain_off_m + along);
                    (owners.owner_at(c, m), owners.own_s_at(c, m))
                }),
                goes_on: i < n,
            });
        }
    }

    let widest = spots.iter().map(|s| s.width).fold(widths_for(zoom).lone_px, f64::max);
    let cell = 5.0 * px_u * 1.7 + widest;
    let cell_of = |p: (f64, f64)| ((p.0 / cell).floor() as i64, (p.1 / cell).floor() as i64);
    let mut grid: std::collections::HashMap<(i64, i64), Vec<usize>> = Default::default();
    for i in (0..spots.len()).filter(|&i| spots[i].goes_on) {
        let (a, b) = (spots[i].at, spots[i + 1].at);
        grid.entry(cell_of((0.5 * (a.0 + b.0), 0.5 * (a.1 + b.1)))).or_default().push(i);
    }
    let ahead = |i: usize| {
        let i = if spots[i].goes_on { i } else { i - 1 };
        let (a, b) = (spots[i].at, spots[i + 1].at);
        let len = (b.0 - a.0).hypot(b.1 - a.1).max(1e-9);
        ((b.0 - a.0) / len, (b.1 - a.1) / len)
    };

    // By spot and other line: how far to the left that line's nearest drawn place is, and between which spots.
    let nearest: Vec<BTreeMap<u32, (f64, usize, f64)>> = (0..spots.len())
        .map(|i| {
            let (p, u) = (&spots[i], ahead(i));
            let mut near: BTreeMap<u32, (f64, usize, f64)> = BTreeMap::new();
            let (cx, cy) = cell_of(p.at);
            for j in (-1..=1).flat_map(|x| (-1..=1).map(move |y| (cx + x, cy + y))).filter_map(|c| grid.get(&c)).flatten() {
                let v = ahead(*j);
                if spots[*j].line <= p.line || (u.0 * v.0 + u.1 * v.1).abs() < 0.85 {
                    continue;
                }
                let (a, b) = (spots[*j].at, spots[*j + 1].at);
                let len = (b.0 - a.0).hypot(b.1 - a.1);
                let f = ((p.at.0 - a.0) * v.0 + (p.at.1 - a.1) * v.1) / len.max(1e-9);
                let past_end = (f < 0.0 && (*j == 0 || !spots[*j - 1].goes_on)) || (f > 1.0 && !spots[*j + 1].goes_on);
                if past_end {
                    continue;
                }
                let f = f.clamp(0.0, 1.0);
                let (x, y) = (a.0 + (b.0 - a.0) * f - p.at.0, a.1 + (b.1 - a.1) * f - p.at.1);
                let here = (x.hypot(y).copysign(u.0 * y - u.1 * x), *j, f);
                near.entry(spots[*j].line).and_modify(|n| if here.0.abs() < n.0.abs() { *n = here }).or_insert(here);
            }
            near
        })
        .collect();

    let mut out = Vec::new();
    let mut open: BTreeMap<u32, Overlap> = BTreeMap::new();
    for i in 0..spots.len() {
        let p = &spots[i];
        let mut still: BTreeMap<u32, Overlap> = BTreeMap::new();
        for (&line, &(left, j, f)) in &nearest[i] {
            let (a, b) = (&spots[j], &spots[j + 1]);
            let mix = |a: f64, b: f64| a + (b - a) * f;
            let q = if f > 0.5 { b } else { a };
            let over = 0.5 * (p.width + mix(a.width, b.width)) - left.abs();
            if over <= over_px || [p, q].iter().any(|s| s.swaps.iter().all(|w| (zoom - w).abs() < 0.1 - 1e-6)) {
                continue;
            }
            let mut o = open.remove(&line).unwrap_or(Overlap {
                lines: [p.line, line], at: p.own, len_m: 0.0, most_px: 0.0, tracks_px: f64::INFINITY, look: Look::Apart, sides: [0.0; 2],
            });
            if over > o.most_px {
                (o.most_px, o.at) = (over, p.own);
            }
            o.len_m += 10.0;
            o.tracks_px = o.tracks_px.min((p.own.0 - mix(a.own.0, b.own.0)).hypot(p.own.1 - mix(a.own.1, b.own.1)) * px_u);
            // The other line is read between two spots, so an opening at either one moves it.
            let opens = [p, a, b].iter().flat_map(|s| s.swaps).any(|s| zoom > s - 0.1 + 1e-6);
            o.look = o.look.max(look(p, q, opens));
            // The spots just before and after count too: the strokes overlap no more once they are well past each other.
            for n in (i.saturating_sub(2)..(i + 3).min(spots.len())).filter_map(|k| nearest[k].get(&line)) {
                o.sides = [o.sides[0].min(n.0), o.sides[1].max(n.0)];
            }
            still.insert(line, o);
        }
        out.extend(std::mem::take(&mut open).into_values());
        if p.goes_on {
            open = still;
        } else {
            out.extend(still.into_values());
        }
    }
    out
}

/// A straight line of 2,000 m along `y`.
fn straight(y: f64) -> Vec<(f64, f64, f64)> {
    (0..=40).map(|i| (f64::from(i) * 50.0, y, 0.0)).collect()
}

/// What two strokes may overlap by, px: lines that shift over together at 1 in 2.5 come 7% of a slot nearer each other,
/// and each may lie 0.1 px off between its stored points. The app leaves 1 px between two bands (`BAND_GAP_PX`).
const OVERLAP_PX: f64 = 0.75;

/// No two lines in `buf` overlap outside a swap.
fn assert_no_overlap(buf: &[f64]) -> Drawn {
    let (laid, d) = (lay_out(buf), Drawn::of(buf));
    for zoom in zooms_round(d.swap(d.points(0).start)) {
        let over = overlaps(&laid, &d, zoom, OVERLAP_PX);
        assert!(over.is_empty(), "z{zoom:.2}: {over:?}");
    }
    d
}

// docs/ui-map.md "High-speed track and lines sharing track"
#[test]
fn places_table_two_lines_are_only_as_thin_as_they_must_be() {
    // Closer than a slot at zoom 15, between a slot and full width there, and further than full width at zoom 13.
    let [w13, w15] = [13.0, 15.0].map(|z| (widths_for(z), px_per_unit(z)));
    let gaps = [0.5 * w15.0.slot_px / w15.1, 0.5 * (w15.0.slot_px + w15.0.lone_px) / w15.1, 1.1 * w13.0.lone_px / w13.1];
    for (i, gap) in gaps.into_iter().enumerate() {
        let d = assert_no_overlap(&pack_rows(&[(1, 0, &straight(0.0)), (2, 0, &straight(gap))]));
        let still = (0..2).flat_map(|r| d.points(r)).all(|p| d.place(p)[..21].iter().all(|&w| w == 0));
        assert_eq!(still, i == 2, "{gap:.0} m apart");
    }
}

// docs/ui-map.md "High-speed track and lines sharing track"
#[test]
fn places_table_four_tracks_get_their_full_width_when_there_is_room() {
    let rows: Vec<Vec<(f64, f64, f64)>> = (0..4).map(|i| straight(4.0 * f64::from(i))).collect();
    let d = assert_no_overlap(&pack_rows(&[(1, 0, &rows[0]), (2, 0, &rows[1]), (3, 0, &rows[2]), (4, 0, &rows[3])]));
    let w = widths_for(17.2);
    let share = (w.lone_px - 4.0 * px_per_unit(17.2)) / (w.lone_px - w.slot_px);
    assert!(share > 0.1 && share < 0.9);
    for p in (0..4).flat_map(|r| d.points(r)) {
        let (at, own) = (d.at(p, 17.2), d.point(p));
        assert!((at.0 - own[0]).hypot(at.1 - own[1]) * px_per_unit(17.2) < 0.02, "on its own track at 17.2");
        assert!((at.2 - share).abs() < 0.01, "a share of {:.2} at 17.2, not {share:.2}", at.2);
        assert_eq!(d.at(p, 18.5).2, 0.0, "full width at 18.5");
    }
}

// docs/ui-map.md "High-speed track and lines sharing track"
#[test]
fn places_table_lines_dont_overlap_while_one_joins_and_leaves() {
    assert_no_overlap(&curve_with_a_line_joining());
}

// docs/ui-map.md "High-speed track and lines sharing track"
#[test]
fn places_table_one_line_on_two_tracks_stays_full_width() {
    let d = Drawn::of(&pack_rows(&[(1, 0, &straight(0.0)), (1, 0, &straight(4.0))]));
    for p in (0..2).flat_map(|r| d.points(r)) {
        assert_eq!(d.place(p)[14..21], [0; 7]);
    }
}

// docs/ui-map.md "High-speed track and lines sharing track"
#[test]
#[ignore]
fn places_real_save_settled_lines_dont_overlap() {
    let path = std::env::var("T6179_SAVE")
        .unwrap_or_else(|_| format!("{}/../T-007-real-nyc.save", env!("CARGO_MANIFEST_DIR")));
    let api = load_on_map_plane(&path);
    let buf = api.line_polylines();
    let (laid, d) = (lay_out(&buf), Drawn::of(&buf));
    for (near, far) in [(0, 1), (1, 2)] {
        let mut all = swapped(&laid, near, far);
        println!("OTHER SIDE at z{} from z{}:", LAYOUT_ZOOMS[far], LAYOUT_ZOOMS[near]);
        for two in [false, true] {
            let v: Vec<&Swapped> = all.iter().filter(|s| s.two_tracks == two).collect();
            let km = |f: &dyn Fn(&Swapped) -> f64| v.iter().map(|s| f(s)).sum::<f64>() / 1000.0;
            println!(
                "  {}: {} stretches of {:.2} km, {:.2} km of it clear of a change of side",
                if two { "a line has two tracks" } else { "one track each" }, v.len(), km(&|s| s.len_m), km(&|s| s.clear_m)
            );
        }
        all.sort_by(|a, b| b.clear_m.total_cmp(&a.clear_m));
        for s in all.iter().take(10) {
            let at = api.to_lonlat(s.at.0, s.at.1);
            println!("  {:?} at {:.5}, {:.5}: {:.0} m, {:.0} m clear, two tracks {}", s.lines, at[0], at[1], s.len_m, s.clear_m, s.two_tracks);
        }
    }
    let opened = opened_swaps(&laid).map(|m| m / 1000.0);
    println!(
        "OTHER SIDE once open: {:.2} km where the tracks lie so, {:.2} km on one track between ends that lie two ways, {:.2} km on one track otherwise",
        opened[0], opened[1], opened[2]
    );
    let (turns, wrong_m) = own_turns(&laid);
    let mut short: Vec<(f64, f64, &OwnTurn)> =
        turns.iter().filter_map(|t| t.back.filter(|b| b.0 < OWN_BACK_M).map(|(len_m, over_m)| (over_m, len_m, t))).collect();
    short.sort_by(|a, b| a.0.total_cmp(&b.0));
    let (barely, less) = (short.partition_point(|t| t.0 <= OWN_OVER_M), short.partition_point(|t| t.0 <= 2.0 * OWN_OVER_M));
    println!(
        "ONCE OPEN: {} changes of side; back within 300 m {}: {barely} up to 5.5 m over, {} up to 11 m, {} further; at most {wrong_m:.1} m on the wrong side",
        turns.len(), short.len(), less - barely, short.len() - less
    );
    for (over_m, len_m, t) in &short[..barely] {
        let at = api.to_lonlat(t.at.0, t.at.1);
        println!("  {:?} at {:.5}, {:.5}: {len_m:.0} m, {over_m:.1} m over", t.lines, at[0], at[1]);
    }
    println!("PIECES at z15: {:?}", laid.opens.iter().flatten().fold(BTreeMap::new(), |mut n: BTreeMap<i64, u32>, p| {
        *n.entry((p.opens * 10.0).round() as i64).or_default() += 1;
        n
    }));
    for zoom in LAYOUT_ZOOMS {
        println!("SIDE CHANGES along the tracks at z{zoom}: {}", side_changes_near(&laid, zoom, (0.0, 0.0), f64::INFINITY).len());
    }
    for (why, (n, m)) in ["an earlier bundle has it", "short crossing", "neither"].iter().zip(holes(&laid)) {
        println!("HOLES at z15, {why}: {n} of {:.2} km", m / 1000.0);
    }
    let mut worst: Vec<(f64, Overlap)> = Vec::new();
    for zoom in [13.0, 13.4, 14.0, 14.4, 15.0, 15.4, 15.8, 16.2, 16.6, 17.2, 17.8, 18.5] {
        let slot = slot_w_px_for(zoom);
        let all = overlaps(&laid, &d, zoom, OVERLAP_PX);
        let sum = |what: &dyn Fn(&Overlap) -> bool| {
            let v: Vec<&Overlap> = all.iter().filter(|o| what(o)).collect();
            let km = v.iter().map(|o| o.len_m).sum::<f64>() / 1000.0;
            format!("{} of {km:.1} km, most {:.1} px", v.len(), v.iter().fold(0.0_f64, |m, o| m.max(o.most_px)))
        };
        // Lines settled in one bundle don't cross.
        let crosses = |o: &Overlap| o.look != Look::Settled && o.crosses(zoom);
        println!("OVERLAP z{zoom:.1}: crossing {}", sum(&crosses));
        for look in [Look::Settled, Look::OtherOrder, Look::OneZoom, Look::Easing, Look::Own] {
            println!("  one bundle, {look:?}: {}", sum(&|o| !crosses(o) && o.look == look));
        }
        println!("  two bundles, with room: {}", sum(&|o| !crosses(o) && o.look == Look::Apart && o.tracks_px >= slot));
        println!("  two bundles, without: {}", sum(&|o| !crosses(o) && o.look == Look::Apart && o.tracks_px < slot));
        worst.extend(all.into_iter().filter(|o| !crosses(o)).map(|o| (zoom, o)));
    }
    worst.sort_by(|a, b| (b.1.len_m * b.1.most_px).total_cmp(&(a.1.len_m * a.1.most_px)));
    for look in [Look::Settled, Look::OtherOrder, Look::OneZoom, Look::Easing, Look::Own, Look::Apart] {
        let has_room = |o: &&(f64, Overlap)| look != Look::Apart || o.1.tracks_px >= slot_w_px_for(o.0);
        for (zoom, o) in worst.iter().filter(|o| o.1.look == look).filter(has_room).take(10) {
            let at = api.to_lonlat(o.at.0, o.at.1);
            println!(
                "WORST {look:?} z{zoom:.1} lines {:?} at {:.5}, {:.5}: {:.0} m, {:.1} px over, tracks {:.1} px apart",
                o.lines, at[0], at[1], o.len_m, o.most_px, o.tracks_px
            );
        }
    }
    // Known fault, New York at Woodside: these tracks jog 5 to 10 m sideways within 25 m. The table has a place every
    // `JOIN_STEP_M` and a straight line between, so the lines keep some of the jog and come up to 1.8 px too near.
    let jog = api.from_lonlat(-73.90255, 40.74563);
    let known = |o: &Overlap| {
        [[36, 59], [42, 55]].contains(&o.lines) && (o.at.0 - jog[0]).hypot(o.at.1 - jog[1]) < 50.0 * merc_k(jog[1])
    };
    let settled: Vec<_> = worst.iter().filter(|o| o.1.look == Look::Settled && !known(&o.1)).collect();
    assert!(settled.is_empty(), "lines overlap in a bundle where nothing changes: {settled:?}");
}

/// Made-up riders for a save, which holds none: 0.33 to 4.3 line widths, apart from line to line and a little from one
/// stretch to the next. A return run counts its stretches from the other end (`run0StretchOf` in `railPolylines.ts`).
fn made_up_riders(buf: &[f64]) -> Vec<f64> {
    let rows = || buf[1..][..buf[0] as usize * LINE_STRIDE].chunks_exact(LINE_STRIDE);
    let mut last: BTreeMap<u32, f64> = BTreeMap::new();
    for r in rows().filter(|r| r[1] == 0.0) {
        let most = last.entry(r[0] as u32).or_default();
        *most = most.max(r[10]);
    }
    rows()
        .map(|r| {
            let most = last.get(&(r[0] as u32)).copied().unwrap_or_default();
            let returning = r[1] != 0.0 && r[8] as u32 & 64 == 0;
            let stretch = if returning { (most - r[10]).max(0.0) } else { r[10] };
            let share = 1.0 - (2.0 * (r[0] * 0.618_034 + stretch * 0.05).fract() - 1.0).abs();
            0.33 * (4.3_f64 / 0.33).powf(share)
        })
        .collect()
}

// docs/ui-map.md "High-speed track and lines sharing track"
#[test]
fn places_past_the_limit_are_counted() {
    let buf = curve_with_a_line_joining();
    let held = |wide: f64| Drawn::both(&buf, &[1.0, wide, 1.0]).map(|d| places::table::held(&d.places));
    assert_eq!(held(4.3), [0, 0]);
    let [line, traffic] = held(80.0);
    assert!(line == 0 && traffic > 0, "{line} {traffic}");
}

// docs/ui-map.md "High-speed track and lines sharing track"
#[test]
#[ignore]
fn places_real_save_traffic_covers_less_in_its_own_slots() {
    let path = std::env::var("T6179_SAVE")
        .unwrap_or_else(|_| format!("{}/../T-007-real-nyc.save", env!("CARGO_MANIFEST_DIR")));
    let api = load_on_map_plane(&path);
    let buf = api.line_polylines();
    let riders = made_up_riders(&buf);
    let (laid, alone) = (lay_out(&buf), Drawn::of(&buf));
    let [line, traffic] = Drawn::both(&buf, &riders);
    let at_limit = places::table::held(&traffic.places);
    let furthest = traffic.places.chunks_exact(22).flat_map(|r| &r[..14]).map(|w| f64::from(*w).abs() / 1024.0).fold(0.0, f64::max);
    println!("values at the limit of 32 line widths: {at_limit}; the furthest move {furthest:.1}");
    for past in [8.0, 16.0, 24.0] {
        let there = laid.tracks.strokes.iter().filter(|s| {
            let moves = traffic.points(s.orig_row as usize).flat_map(|p| &traffic.place(p)[..14]);
            moves.map(|w| f64::from(*w).abs() / 1024.0).fold(0.0, f64::max) > past
        });
        let lines: BTreeSet<u32> = there.map(|s| s.real_line).collect();
        println!("  past {past}: {} lines, {:?}", lines.len(), lines.iter().take(12).collect::<Vec<_>>());
    }
    let mb = |d: &Drawn, views: usize| (d.places.len() * 2 * views + d.lines.len() * 8) as f64 / 1e6;
    println!("points {} -> {}, {:.1} -> {:.1} MB with the rows", alone.places.len() / 22, line.places.len() / 22, mb(&alone, 1), mb(&line, 2));

    // Every line at its riders' width: on its own track as Traffic has it with places off, in Line's slots, in its own.
    let still = Drawn { places: vec![0; traffic.places.len()], ..traffic.clone() };
    let in_lines = Drawn { places: line.places, ..traffic.clone() };
    // Where a line is drawn going back along its track, step after step as one, and why.
    for zoom in [13.0, 13.5, 14.0, 14.5, 15.0, 15.5, 16.0, 16.5, 17.2, 18.5] {
        for (what, d) in [("Line view", &Drawn { riders: None, ..in_lines.clone() }), ("Traffic", &traffic)] {
            let mut back: Vec<(f64, [bool; 4], u32, f64)> = Vec::new();
            for s in &laid.tracks.strokes {
                let mut on = false;
                for step in steps(&laid, d, s, zoom) {
                    if step.ahead_px >= -0.02 {
                        on = false;
                        continue;
                    }
                    if !std::mem::replace(&mut on, true) {
                        back.push((0.0, [false; 4], s.chain, step.chain_m[0]));
                    }
                    let b = back.last_mut().unwrap();
                    b.0 -= step.ahead_px;
                    b.1 = [b.1[0] | step.past_end, b.1[1] | step.stands_still, b.1[2] | step.turns_back, b.1[3] | step.opening];
                }
            }
            back.retain(|b| b.0 >= 0.5);
            back.sort_by(|a, b| b.0.total_cmp(&a.0));
            let sum = |what: &str, f: &dyn Fn([bool; 4]) -> bool| {
                let v: Vec<f64> = back.iter().filter(|b| f(b.1)).map(|b| b.0).collect();
                let most = v.first().copied().unwrap_or_default();
                format!("{what} {} ({:.0} px, middle {:.1}, most {most:.1})", v.len(), v.iter().sum::<f64>(), v.get(v.len() / 2).copied().unwrap_or_default())
            };
            println!(
                "BACK z{zoom} {what}: {}; {}; {}; {}; {}; {}",
                sum("all", &|_| true), sum("past a bundle's end", &|b| b[0]), sum("stands still", &|b| !b[0] && b[1]),
                sum("spine turns", &|b| b[..3] == [false, false, true]), sum("opening", &|b| b == [false, false, false, true]),
                sum("else", &|b| b == [false; 4])
            );
            for b in back.iter().take(3) {
                let p = laid.tracks.chains[b.2 as usize].pos_at(b.3, &mut 0);
                let at = api.to_lonlat(p.0, p.1);
                println!("  {:.1} px at {:.5}, {:.5}, past an end, still, turns, opening: {:?}", b.0, at[0], at[1], b.1);
            }
        }
    }
    let midtown = api.from_lonlat(-73.985, 40.755);
    let near = |o: &Overlap| (o.at.0 - midtown[0]).hypot(o.at.1 - midtown[1]) < 9000.0 * merc_k(midtown[1]);
    for zoom in [14.0, 15.0, 16.0] {
        let [_, before, after] = [("its own track", &still), ("Line's slots", &in_lines), ("riders' slots", &traffic)].map(|(what, d)| {
            let over = overlaps(&laid, d, zoom, OVERLAP_PX);
            let km = |v: &mut dyn Iterator<Item = &Overlap>| v.map(|o| o.len_m).sum::<f64>() / 1000.0;
            let all = km(&mut over.iter());
            println!("COVERED z{zoom}, {what}: {all:.1} km, {:.1} km near Midtown", km(&mut over.iter().filter(|o| near(o))));
            for look in [Look::Settled, Look::OtherOrder, Look::OneZoom, Look::Easing, Look::Own, Look::Apart] {
                let of = |swap: bool| over.iter().filter(move |o| o.look == look && o.crosses(zoom) == swap);
                let most = |swap: bool| of(swap).map(|o| o.most_px).fold(0.0, f64::max);
                println!(
                    "  {look:?}: where the two swap sides {:.1} km, most {:.1} px; elsewhere {:.1} km, {:.1} km near Midtown, most {:.1} px",
                    km(&mut of(true)), most(true), km(&mut of(false)), km(&mut of(false).filter(|o| near(o))), most(false)
                );
            }
            all
        });
        assert!(after < before, "z{zoom}: {after:.1} km covered in riders' slots, {before:.1} in Line's");
    }
    assert_eq!(at_limit, 0);
}

// docs/ui-map.md "High-speed track and lines sharing track"
#[test]
#[ignore]
fn places_nyc_table_closes_every_joint_and_eases_the_swap() {
    let path = std::env::var("T6179_SAVE")
        .unwrap_or_else(|_| format!("{}/../T-007-real-nyc.save", env!("CARGO_MANIFEST_DIR")));
    let api = load_on_map_plane(&path);
    let buf = api.line_polylines();
    let laid = lay_out(&buf);
    let d = Drawn::of(&buf);
    assert_kept(&buf, &d);
    println!("points {} -> {}", (buf.len() - 1 - buf[0] as usize * LINE_STRIDE) / LINE_PT_STRIDE, d.places.len() / 22);

    let woodside = api.from_lonlat(-73.9012, 40.745);
    let (mut near, mut wide, mut apart, mut moved, mut loose) = (0, 0, 0, 0, 0);
    let mut worst = (0.0, String::new());
    let met = meetings(&laid, &d);
    for &[a, b] in &met {
        near += usize::from((a.own.0 - woodside[0]).hypot(a.own.1 - woodside[1]) < 1000.0);
        let mut shift = 0.0_f64;
        for (zoom, over) in wider_px(&d, [a, b]) {
            assert!(over.is_finite(), "z{zoom:.2} at {:?}", a.own);
            let p = d.at(a.p, zoom);
            shift = shift.max((p.0 - a.own.0).hypot(p.1 - a.own.1) * px_per_unit(zoom));
            wide += usize::from(over > 0.05);
            if over > worst.0 {
                worst = (over, format!("z{zoom:.2} line {} at {:?} and {:?}", laid.tracks.strokes[a.stroke].real_line, a.own, b.own));
            }
        }
        apart += usize::from((a.own.0 - b.own.0).hypot(a.own.1 - b.own.1) > 0.01);
        moved += usize::from(shift > 1.0);
        loose += usize::from(shift > 1.0 && laid.tracks.strokes[a.stroke].chain != laid.tracks.strokes[b.stroke].chain);
    }
    println!("pairs of ends that meet {}, {near} near Woodside; {apart} apart on the ground, {moved} drawn off their track, {loose} of those on two chains", met.len());
    let eased: Vec<f64> = laid
        .tracks
        .strokes
        .iter()
        .flat_map(|s| s.own.iter().enumerate().map(|(k, o)| (s.x[k] - o.0).hypot(s.y[k] - o.1) / merc_k(o.1)))
        .collect();
    println!("eased points over 0.5 m {}, most {:.2} m", eased.iter().filter(|&&m| m > 0.5).count(), eased.iter().fold(0.0, |a: f64, &b| a.max(b)));
    println!("drawn wider than on the ground: {wide}, worst {:.3} px, {}", worst.0, worst.1);

    // Steps within 60 m of a joint that turn a line more than 1 in 2.5 off its own track, and the steepest.
    let (mut steep, mut worst_turn) = (0, 0.0_f64);
    for [a, b] in &met {
        for e in [a, b] {
            let row = d.points(laid.tracks.strokes[e.stroke].orig_row as usize);
            let mut ps: Vec<usize> = row.clone().collect();
            if e.p != row.start {
                ps.reverse();
            }
            let ground = |p: usize, o: (f64, f64)| (d.point(p)[0] - o.0).hypot(d.point(p)[1] - o.1) / merc_k(o.1);
            for w in ps.windows(2).take_while(|w| ground(w[1], e.own) < 60.0) {
                let len = ground(w[0], (d.point(w[1])[0], d.point(w[1])[1]));
                if len < 0.5 {
                    continue;
                }
                for zoom in [15.0, 16.0, 18.5] {
                    let off = |p: usize| (d.at(p, zoom).0 - d.point(p)[0], d.at(p, zoom).1 - d.point(p)[1]);
                    let (p, q) = (off(w[0]), off(w[1]));
                    let turn = (p.0 - q.0).hypot(p.1 - q.1) / merc_k(e.own.1) / len;
                    steep += usize::from(turn > 0.4);
                    worst_turn = worst_turn.max(turn);
                }
            }
        }
    }
    println!("steps by a joint over 1 in 2.5: {steep}, the steepest 1 in {:.2}", 1.0 / worst_turn);
    let folds = laid.tracks.strokes.iter().filter(|s| {
        s.own.windows(2).enumerate().any(|(k, w)| {
            let (dx, dy) = (w[1].0 - w[0].0, w[1].1 - w[0].1);
            dx * (s.x[k + 1] - s.x[k]) + dy * (s.y[k + 1] - s.y[k]) < -1e-6 * dx.hypot(dy)
        })
    });
    println!("strokes the easing folds back: {} of {}", folds.count(), laid.tracks.strokes.len());

    // Steps over 4 px along a line at zooms where bundles open, with the swap zoom eased and as the bundles have it.
    let placed = places::table::places(&laid, &[places::table::View::line(&laid)]);
    let mut steps = [0usize; 2];
    for (c, stored) in placed.views[0].stored.iter().enumerate().filter(|x| !x.1.is_empty()) {
        let raw = places::table::raw_swaps(&laid, c);
        for (n, swaps) in steps.iter_mut().zip([&placed.swap[c], &raw]) {
            for zoom in [15.8, 16.0, 16.2, 16.4, 16.6] {
                let at = |i: usize| {
                    let (z, v) = (swaps[i], &stored[i]);
                    let (k, f) = between_keys(&[15.0, z - 0.1, z + 0.1, 17.2], zoom);
                    let unit = widths_for(zoom).line_px / 1024.0;
                    [4, 5].map(|q| (f64::from(v[q + 2 * k]) * (1.0 - f) + f64::from(v[q + 2 * k + 2]) * f) * unit)
                };
                *n += (1..stored.len())
                    .filter(|&i| {
                        let (a, b) = (at(i - 1), at(i));
                        (a[0] - b[0]).hypot(a[1] - b[1]) > 4.0
                    })
                    .count();
            }
        }
    }
    println!("steps over 4 px: {} with the swap zoom eased, {} without", steps[0], steps[1]);
    assert_eq!(wide, 0, "worst {:.3} px, {}", worst.0, worst.1);
    if std::env::var("T6179_SAVE").is_err() {
        assert!(near > 0);
        assert!(steps[0] < steps[1]);
    }
}

// docs/ui-map.md "High-speed track and lines sharing track"
#[test]
fn places_bundle_holds_every_track_between_its_own() {
    let row = |corners: &[(f64, f64)]| -> Vec<(f64, f64, f64)> {
        let mut out = vec![(corners[0].0, corners[0].1, 0.0)];
        for w in corners.windows(2) {
            out.extend((1..=20).map(|i| f64::from(i) / 20.0).map(|f| {
                (w[0].0 + (w[1].0 - w[0].0) * f, w[0].1 + (w[1].1 - w[0].1) * f, 0.0)
            }));
        }
        out
    };
    // Line 1's two tracks run 4 m either side of line 2, and 18 px apart at zoom 15 for a while. The further one is the
    // longest, so it leads the bundle, and line 2 is too far from it there to be in its bundle by itself.
    let bow = |by: f64, out: f64| row(&[(-1000.0, by), (0.0, by), (300.0, out), (600.0, out), (900.0, by), (1900.0, by)]);
    let (far, near, between) = (bow(4.0, 27.0), bow(-4.0, -16.5), row(&[(-1000.0, 0.0), (1900.0, 0.0)]));
    let split = [(1, 0, far.as_slice()), (1, 0, near.as_slice()), (2, 0, between.as_slice())];
    // Line 3 goes over all of them halfway, 30 degrees off their way.
    let over = row(&[(150.0, -168.2), (750.0, 178.2)]);
    let crossed: Vec<_> = split.iter().copied().chain([(3, 0, over.as_slice())]).collect();

    assert_no_overlap(&pack_rows(&split));
    for rows in [&split[..], &crossed] {
        let buf = pack_rows(rows);
        assert_order_and_dir_invariant(&buf, 15.0);
        let laid = lay_out(&buf);
        let z = &laid.zooms[0];
        let split_in = |r: &Run| r.lines[0].line == 1 && r.x.iter().any(|x| (x - 450.0).abs() < 60.0);
        let run = z.res.runs.iter().position(split_in).expect("line 1 has a bundle in the split");
        let (order, run) = (&z.orders[run], &z.res.runs[run]);
        let inside: Vec<usize> = (0..run.x.len()).filter(|&j| (0.0..=900.0).contains(&run.x[j])).collect();
        assert!(inside.len() > 10, "{} places in the split", inside.len());
        for j in inside {
            let mut lines = order.lines_at(j).to_vec();
            lines.sort_unstable();
            assert_eq!(lines, [1, 2], "{:.0} m into the split", run.x[j]);
        }
    }
}

// docs/ui-map.md "High-speed track and lines sharing track"
#[test]
#[ignore]
fn places_warsaw_line_between_another_ones_tracks_is_beside_it() {
    let path = std::env::var("T6179_SAVE").expect("pass the Warsaw day-382 save with --save");
    let api = load_on_map_plane(&path);
    let buf = api.line_polylines();
    let (laid, d) = (lay_out(&buf), Drawn::of(&buf));
    // Line 6's two tracks run either side of line 5's here.
    let at = api.from_lonlat(20.9871, 52.1803);
    let near = |x: f64, y: f64| (x - at[0]).hypot(y - at[1]) < 300.0 * merc_k(at[1]);
    for line in [5, 6] {
        let passes = laid.tracks.chains.iter().any(|c| c.real_line == line && c.x.iter().zip(&c.y).any(|(&x, &y)| near(x, y)));
        assert!(passes, "line {line} passes here");
    }
    let over: Vec<_> = overlaps(&laid, &d, 15.0, OVERLAP_PX).into_iter().filter(|o| o.lines == [5, 6] && near(o.at.0, o.at.1)).collect();
    assert!(over.is_empty(), "one hides the other: {over:?}");
}

/// Where tracks go a bundle's way between its outermost ones and aren't in it: how many stretches, and their metres.
/// First those an earlier bundle has, then the ones that only cross, then the rest.
fn holes(laid: &Laid) -> [(usize, f64); 3] {
    let z = &laid.zooms[0];
    let px_u = px_per_unit(z.zoom);
    let mut out = [(0, 0.0); 3];
    for run in &z.res.runs {
        // By track: the stretch's first place, its last, and how far off the leading track it is at each.
        let mut open: BTreeMap<u32, (usize, usize, f64, f64)> = BTreeMap::new();
        for j in 0..=run.s_m.len() {
            let mut still = BTreeMap::new();
            if let Some(hits) = run.hits.get(j) {
                let (lo, hi) = hits.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), h| (lo.min(h.d), hi.max(h.d)));
                for q in &run.far[run.far_j0 + j] {
                    let inside = q.c > places::COS_MIN && lo < q.d && q.d < hi;
                    if inside && !still.contains_key(&q.chain) && hits.iter().all(|h| h.chain != q.chain) {
                        let (from, d) = open.remove(&q.chain).map_or((j, q.d), |s| (s.0, s.2));
                        still.insert(q.chain, (from, j, d, q.d));
                    }
                }
            }
            for (c, (a, b, da, db)) in std::mem::replace(&mut open, still) {
                let len_m = run.s_m[b] - run.s_m[a];
                let mid = &run.far[run.far_j0 + (a + b) / 2];
                let owner = mid.iter().find(|q| q.chain == c).map_or(-1, |q| z.res.owners.owner_at(c as usize, q.chain_m));
                let why = if owner >= 0 && (owner as usize) < run.id {
                    0
                } else if da * db < 0.0 && len_m * run.per_m(px_u) < places::SHORT_PX {
                    1
                } else {
                    2
                };
                out[why].0 += 1;
                out[why].1 += len_m;
            }
        }
    }
    out
}
