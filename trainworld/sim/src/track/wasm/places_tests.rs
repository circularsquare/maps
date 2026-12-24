//! Tests for where lines are drawn (`places::*`, `wasm::bundles`).

use std::collections::{BTreeMap, BTreeSet};

use super::*;
use crate::track::frame::merc_k;
use crate::track::params::{PAIR_COVER_M, TRACK_PITCH_M};
use crate::track::places::bundle::{chain_order, find_bundles, BundleParams, BundleResult, Run};
use crate::track::places::near::{Grid, Hit, Stroke, Tracks};
use crate::track::places::order::{cheapest_sides, BundleOrder};
use crate::track::places::slots::{bundled_middles, slot_px};
use crate::track::places::table::STRIDE;
use crate::track::places::{
    self, far_step_m, fine_step_m, px_per_unit, sideways_tol_m, Laid, LaidZoom, Widths, JOIN_STEP_M, LAYOUT_ZOOMS,
    REACH_PX, SAME_TRACK_M, TOL_PX, TURN_COST,
};
use crate::track::wasm::bundles::LINE_LAYOUT;
use crate::track::wasm::polylines::{LINE_BLUEPRINT, LINE_PAIR, LINE_PT_STRIDE, LINE_STRIDE, LINE_STROKE};
use crate::track::wasm::test_util::{api_rich, free};

/// Packed rows, each a run of its own.
fn pack_rows(rows: &[(u32, u32, &[(f64, f64, f64)])]) -> Vec<f64> {
    let n = rows.len();
    let mut out = Vec::new();
    out.push(n as f64);
    let mut first = 0usize;
    for (i, &(line, flags, pts)) in rows.iter().enumerate() {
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
            i as f64,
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

/// Turn round the order of the runs in packed rows, and every second run with its rows, points and entries. A stroke row
/// counts as a run of its own.
fn scramble_polylines(buf: &[f64]) -> Vec<f64> {
    let n = buf[0] as usize;
    let row = |i: usize| &buf[1 + i * LINE_STRIDE..][..LINE_STRIDE];
    let is_stroke = |i: usize| row(i)[8] as u32 & LINE_STROKE != 0;
    let mut runs: Vec<Vec<usize>> = Vec::new();
    let mut strokes: BTreeMap<u32, f64> = BTreeMap::new();
    for i in 0..n {
        if is_stroke(i) {
            *strokes.entry(row(i)[0] as u32).or_default() += 1.0;
        }
        match runs.last_mut() {
            Some(run) if !is_stroke(i) && !is_stroke(i - 1) && [0, 1, 13].iter().all(|&c| row(i)[c] == row(i - 1)[c]) => run.push(i),
            _ => runs.push(vec![i]),
        }
    }
    let mut out = vec![n as f64];
    let mut pts_out: Vec<f64> = Vec::new();
    for (at, run) in runs.iter_mut().rev().enumerate() {
        let turn = at % 2 == 1;
        if turn {
            run.reverse();
        }
        for &i in run.iter() {
            let mut r = row(i).to_vec();
            r[15] = (pts_out.len() / LINE_PT_STRIDE) as f64;
            if r[14] >= 0.0 {
                r[14] = strokes[&(r[0] as u32)] - 1.0 - r[14];
            }
            let mut pts: Vec<&[f64]> = packed_points(buf, i).collect();
            if turn {
                r[2] = -r[2];
                pts.reverse();
            }
            out.extend(r);
            pts_out.extend(pts.concat());
        }
    }
    out.extend(pts_out);
    out
}

/// Assert that `buf` and `scramble_polylines(buf)` produce identical chains, ties, and grid hits.
fn assert_order_and_dir_invariant(buf: &[f64], zoom: f64) {
    let scrambled = scramble_polylines(buf);
    let t1 = Tracks::from_polylines(buf, LINE_LAYOUT);
    let t2 = Tracks::from_polylines(&scrambled, LINE_LAYOUT);

    assert!(!t1.chains.is_empty());
    assert_eq!(t1.strokes.len(), t2.strokes.len());
    assert_eq!(t1.chains.len(), t2.chains.len());
    assert_eq!(t1.ties, t2.ties);
    for (c1, c2) in t1.chains.iter().zip(&t2.chains) {
        assert_eq!(c1.line, c2.line);
        assert_eq!(c1.parts, c2.parts);
        assert_eq!(c1.x.len(), c2.x.len());
        assert!((c1.tot_m - c2.tot_m).abs() < 1e-6);
        for k in 0..c1.x.len() {
            assert!((c1.x[k] - c2.x[k]).abs() < 1e-9, "x mismatch at {k}");
            assert!((c1.y[k] - c2.y[k]).abs() < 1e-9, "y mismatch at {k}");
        }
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
        ch.for_each_sample(step_m, |_, x, y, nx, ny| {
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
fn places_chains_and_hits_independent_of_row_direction_on_curve() {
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
        chain.for_each_sample(17.0, |_, x, y, nx, ny| {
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

/// Match Line-view bundle slot pitch (`BAND_SHARE * lineRampPx(z, 1, 1)`).
fn slot_w_px_for(zoom: f64) -> f64 {
    let ramp = |from: f64| ((zoom - from) / 3.0).clamp(0.0, 1.0);
    0.8 * (0.85 + (3.9 - 0.85) * ramp(9.0) + (6.6 - 3.9) * ramp(12.0)) * 1.3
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
    let t_sp = Tracks::from_polylines(&pair_30m, LINE_LAYOUT);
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
    let t_hook = Tracks::from_polylines(&hook_buf, LINE_LAYOUT);
    let o_hook = chain_order(&t_hook);
    let r_hook = run_bundles_zoom(&t_hook, &o_hook, 15.0, fine_step_m(15.0), far_step_m(15.0), 0.0);
    assert_eq!(r_hook.runs.len(), 1, "hook must stay one bundle");
    let ch2 = t_hook.chains.iter().position(|c| c.line == 2).unwrap();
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
    let t_hook_scr = Tracks::from_polylines(&scramble_polylines(&hook_buf), LINE_LAYOUT);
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
    let t_cross = Tracks::from_polylines(&cross_buf, LINE_LAYOUT);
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
    let t_bp = Tracks::from_polylines(&bp_buf, LINE_LAYOUT);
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
    let t_pr = Tracks::from_polylines(&prymasa_buf, LINE_LAYOUT);
    let o_pr = chain_order(&t_pr);
    let r_pr = run_bundles_zoom(&t_pr, &o_pr, 15.0, fine_step_m(15.0), far_step_m(15.0), 0.0);
    assert_eq!(r_pr.runs.len(), 2, "Prymasa two pairs must give two groups at z15");
    assert_eq!(r_pr.runs[0].lines.len(), 2);
    assert_eq!(r_pr.runs[1].lines.len(), 2);

    // 6. Order and direction of rows in input change nothing.
    let t_pr_scr = Tracks::from_polylines(&scramble_polylines(&prymasa_buf), LINE_LAYOUT);
    let o_pr_scr = chain_order(&t_pr_scr);
    let r_pr_scr =
        run_bundles_zoom(&t_pr_scr, &o_pr_scr, 15.0, fine_step_m(15.0), far_step_m(15.0), 0.0);
    assert_bundles_identical(&r_pr, &r_pr_scr, px_per_unit(15.0));

    let mut api = api_rich();
    lay_curved_corridor(&mut api, 0.0);
    let curved_buf = api.line_polylines();
    let tc1 = Tracks::from_polylines(&curved_buf, LINE_LAYOUT);
    let tc2 = Tracks::from_polylines(&scramble_polylines(&curved_buf), LINE_LAYOUT);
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
    let tracks = Tracks::from_polylines(&buf, LINE_LAYOUT);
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
    let c = laid.tracks.chains.iter().position(|c| c.line == 3).unwrap();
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
    let tracks = Tracks::from_polylines(&buf, LINE_LAYOUT);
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
            assert!(v.iter().all(|s| s.clear_m + s.joins_m == 0.0), "another order at z{} than at z{}: {v:?}", LAYOUT_ZOOMS[far], LAYOUT_ZOOMS[near]);
        }
    }
}

// docs/ui-map.md "High-speed track and lines sharing track"
#[test]
fn places_order_line_with_two_tracks_goes_by_the_fuller_bundle() {
    // Lines 1 and 2 have a track each among four and share another 110 m north, which joins that bundle only at zoom 13.
    // A line's tracks are numbered from the west, so line 1's first is among the four and line 2's is the one north. The
    // track north has to slide over lines 3 and 4 as it joins (`joins_m`), whichever order holds.
    let row = |from: f64, y: f64| [(from, y, 0.0), (4000.0, y, 0.0)];
    let four = [(1, row(-60.0, 0.0)), (3, row(0.0, 4.0)), (2, row(0.0, 8.0)), (4, row(0.0, 12.0))];
    let north = [(1, row(0.0, 122.0)), (2, row(-60.0, 122.0))];
    let rows: Vec<(u32, u32, &[(f64, f64, f64)])> = four.iter().chain(&north).map(|(line, r)| (*line, 0, &r[..])).collect();
    let laid = lay_out(&pack_rows(&rows));
    assert_eq!([0, 1, 2].map(|z: usize| laid.zooms[z].res.runs.len()), [2, 2, 1], "the track north joins at z13");
    for (near, far) in [(0, 1), (1, 2)] {
        let v = swapped(&laid, near, far);
        assert!(v.iter().all(|s| s.clear_m == 0.0), "another order at z{} than at z{}: {v:?}", LAYOUT_ZOOMS[far], LAYOUT_ZOOMS[near]);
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
    let (level, bytes) = crate::track::wasm::mend::mend_tests::save_net(path).unwrap_or_else(|| panic!("missing {path}"));
    let mut a = TrackApi::new(0.0, 0.0, true);
    a.set_load_level(level);
    assert!(a.load(&bytes), "{path} loads");
    a
}

/// Pairs of lines that change sides within `radius_m` of a point at `zoom`, following each track from
/// one bundle on into the next.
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
            let lines: Vec<u32> = z.orders[r as usize].lines_at(j).to_vec();
            let Some(me) = lines.iter().position(|&l| l == ch.line) else { continue };
            let mut now: BTreeMap<u32, f64> = BTreeMap::new();
            for (i, &l) in lines.iter().enumerate().filter(|x| *x.1 != ch.line) {
                let side = if i > me { way } else { -way };
                now.entry(l).and_modify(|v| *v = if *v == side { side } else { 0.0 }).or_insert(side);
            }
            for (&l, &side) in &now {
                if was.get(&l).is_some_and(|&w| w * side < 0.0) {
                    out.push((ch.line.min(l), ch.line.max(l), x, y));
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
    /// The part of it further than one place of the bundle from where the two change sides, where they are in one bundle
    /// at the nearer zoom too.
    clear_m: f64,
    /// The same where they are in no bundle together at the nearer zoom, so that a far track slides over its neighbours as
    /// it joins them.
    joins_m: f64,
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
                    let in_bundle = inner.and_then(|(v, way)| side(v, ch.line, l).map(|s| s * way));
                    let here = in_bundle.unwrap_or_else(|| {
                        let d = d_px(l) - d_px(ch.line);
                        if d.abs() > SAME_TRACK_M * merc_k(run.y[j]) * px_per_unit(zf.zoom) { d.signum() } else { 0.0 }
                    });
                    if here * there >= 0.0 {
                        continue;
                    }
                    let by_turn = [j.saturating_sub(1), (j + 1).min(run.s_m.len() - 1)]
                        .iter()
                        .any(|&q| side(order.lines_at(q), ch.line, l) == Some(here));
                    let new = Swapped { lines: [ch.line, l], at, len_m: 0.0, clear_m: 0.0, joins_m: 0.0, two_tracks: false };
                    let mut s = open.remove(&l).unwrap_or(new);
                    s.len_m += JOIN_STEP_M;
                    if !by_turn {
                        *(if in_bundle.is_some() { &mut s.clear_m } else { &mut s.joins_m }) += JOIN_STEP_M;
                    }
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
    assert_eq!(z.orders[r].lines_at(j).len(), 17, "Woodside's lines are one bundle");
    for zoom in [14.0, 15.0] {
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
    for (c, ch) in laid.tracks.chains.iter().enumerate().filter(|(_, ch)| ch.line == 4) {
        ch.for_each_sample(10.0, |s, x, y, _, _| {
            if (x - at[0]).hypot(y - at[1]) < 60.0 * k {
                near += 1;
                assert!(!z.res.owners.is_owned(c, s), "the lone green line is in a bundle {s:.0} m along");
            }
        });
    }
    assert!(near > 0, "line 4 passes Zachodnia");
}

/// How closed bundles are at `zoom` and plane `y` (`rendererParts.ts` `placesClosed`): 1 as they are stored, 0 with
/// every line on its own track.
fn closed(zoom: f64, y: f64) -> f64 {
    let end = (1.24 * 0.75 * widths_for(zoom).line_px).min(7.0);
    let start = end * (4.0_f64 / 7.0).sqrt();
    ((end - 4.0 * px_per_unit(zoom) * merc_k(y)) / (end - start)).clamp(0.0, 1.0)
}

/// The first of a row's two moves to read at `zoom`, and how far on it is to the next, by how many line widths a metre
/// takes (`linePlace.ts` `placeScale`). The first move is for where a metre takes none.
fn between_moves(zoom: f64) -> (usize, f64) {
    let scale = |z: f64| 2.0_f64.powf(z) / widths_for(z).line_px;
    let scales = [0.0, scale(13.0), scale(14.0), scale(15.0), scale(17.2)];
    let i = (0..3).find(|&i| scale(zoom) <= scales[i + 1]).unwrap_or(3);
    (i, ((scale(zoom) - scales[i]) / (scales[i + 1] - scales[i])).min(1.0))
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
        assert_eq!(t.places.len() % STRIDE, 0);
        Drawn { lines: t.polylines, places: t.places, riders: None }
    }

    /// Line view's and Traffic's, of one table.
    fn both(buf: &[f64], riders: &[f64]) -> [Drawn; 2] {
        let t = places::place_lines(buf, LINE_LAYOUT, LAYOUT_ZOOMS.map(widths_for), Some(riders));
        assert_eq!(t.places.len() % (2 * STRIDE), 0);
        [None, Some(riders.to_vec())].map(|riders| {
            let from = if riders.is_some() { STRIDE } else { 0 };
            let places = t.places.chunks_exact(2 * STRIDE).flat_map(|r| &r[from..][..STRIDE]).copied().collect();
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
        &self.places[STRIDE * p..][..STRIDE]
    }

    /// Where point `p` is drawn at `zoom` (plane units), and its share.
    fn at(&self, p: usize, zoom: f64) -> (f64, f64, f64) {
        let layout = TrackApi::line_place_layout();
        assert_eq!(layout, [14, 1024]);
        let (row, own) = (self.place(p), self.point(p));
        let word = |i: usize| f64::from(row[i]) / f64::from(layout[1]);
        let (i, f) = between_moves(zoom);
        let on = closed(zoom, own[1]);
        let read = |a: usize, b: usize| on * (word(a) * (1.0 - f) + word(b) * f);
        let (east, south) = (read(2 * i, 2 * i + 2), read(2 * i + 1, 2 * i + 3));
        let unit = widths_for(zoom).line_px / px_per_unit(zoom);
        (own[0] + east * unit, own[1] - south * unit, read(10 + i.saturating_sub(1), 10 + i))
    }
}

/// The zooms a place is read at.
fn zooms() -> Vec<f64> {
    (0..=27).map(|i| 13.0 + 0.2 * f64::from(i)).chain([18.5]).collect()
}

/// Those with every bundle closed on the equator, where the tests' own tracks are.
fn closed_zooms() -> Vec<f64> {
    zooms().into_iter().filter(|&z| closed(z, 0.0) == 1.0).collect()
}

// docs/ui-map.md "High-speed track and lines sharing track"
#[test]
fn places_table_keeps_bundled_lines_a_slot_apart_and_turns_gently() {
    let buf = curve_with_a_line_joining();
    let laid = lay_out(&buf);
    let d = Drawn::of(&buf);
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
        for zoom in closed_zooms() {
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
        let mut step = Step { chain_m, ahead_px, past_end: false, stands_still: false, turns_back: false };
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

/// Where the lines of `curve_with_a_line_joining` don't lie side by side with nothing between them while bundles are
/// closed, or don't come and go gently. `wide` has the room each takes, in line widths.
fn curve_faults(laid: &Laid, d: &Drawn, wide: [f64; 3]) -> Vec<String> {
    let mut faults: Vec<String> = Vec::new();
    let (cx, cy) = (0.0, 1200.0);
    for zoom in closed_zooms() {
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
            for (k, (out, two)) in gaps.into_iter().zip(wide.windows(2)).enumerate() {
                // Edges touch square to the lines, and a bundle's middle slants where a line leaves it. Between narrow
                // slots reading straight out from the curve's centre is as good.
                let slant = |i: usize| (read(i, f64::from(m + 10) / 1200.0) - read(i, f64::from(m - 10) / 1200.0)) / (20.0 * px_u);
                let gap = if d.riders.is_some() { out / 1.0_f64.hypot(0.5 * (slant(k) + slant(k + 1))) } else { out };
                let slot = 0.5 * (two[0] + two[1]) * widths_for(zoom).line_px;
                // Each of the two may lie 0.1 px off between its stored points.
                if (gap - slot).abs() >= 0.25 {
                    faults.push(format!("z{zoom:.2} at {m} m: {gap:.2} px, not {slot:.2}"));
                }
            }
        }
    }
    for p in d.points(0) {
        assert_eq!(d.place(p)[10..14], [1024; 4], "bundled at every stored zoom");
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
    for zoom in closed_zooms() {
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
        assert!(d.place(p).iter().all(|&w| w == 0));
    }
    assert!(d.points(1).len() + d.points(2).len() > a.len() + b.len(), "points are added where the two part");
    assert_kept(&buf, &d);
    let [_, traffic] = Drawn::both(&buf, &[4.3, 1.0, 2.0]);
    assert!(traffic.points(0).all(|p| traffic.place(p).iter().all(|&w| w == 0)), "in Traffic too, however wide");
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
    assert_eq!(d.places.len(), STRIDE * next);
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
        assert!(d.place(p).iter().all(|&w| w == 0));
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
    let mut most = 0.0_f64;
    for zoom in zooms() {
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

/// How much further apart two ends are drawn than they lie on the ground, px, at each of `zooms`.
fn wider_px(d: &Drawn, [a, b]: [End; 2]) -> Vec<(f64, f64)> {
    let ground = (a.own.0 - b.own.0).hypot(a.own.1 - b.own.1);
    zooms()
        .into_iter()
        .map(|zoom| {
            let (p, q) = (d.at(a.p, zoom), d.at(b.p, zoom));
            (zoom, ((p.0 - q.0).hypot(p.1 - q.1) - ground) * px_per_unit(zoom))
        })
        .collect()
}

// docs/ui-map.md "High-speed track and lines sharing track"
#[test]
fn places_drawn_gap_none_where_a_double_meets_its_singles() {
    // Line 1's tracks part from a double as wide as one gets. Its singles are in a bundle with other lines, the double in
    // none, as at Astangu in Helsinki.
    let along = |a: i32, b: i32, y: f64, lane: f64| -> Vec<(f64, f64, f64)> {
        (a..=b).map(|i| (f64::from(i) * 25.0, y, lane)).collect()
    };
    let double = along(0, 100, 0.0, PAIR_COVER_M / TRACK_PITCH_M);
    let singles = [0.5, -0.5].map(|side| along(-60, 0, side * PAIR_COVER_M, 0.0));
    let beside = [10.0, 14.0, 18.0, 22.0].map(|y| along(-60, 0, y, 0.0));
    let d = Drawn::of(&pack_rows(&[
        (1, LINE_PAIR, &double), (1, 0, &singles[0]), (1, 0, &singles[1]),
        (2, 0, &beside[0]), (3, 0, &beside[1]), (4, 0, &beside[2]), (5, 0, &beside[3]),
    ]));
    let over = over_the_gap_limit_px(&d, d.points(0).start, &[1, 2].map(|row| d.points(row).end - 1));
    assert!(over <= 0.0, "a single is {over:.2} px over the limit off the double");
}

/// The most that the ends `singles` are drawn off the end `double` of a double with tracks `PAIR_COVER_M` apart, past
/// what the map's own check lets go (`drawnJoins.ts` `joinGapPx`), px, over `zooms`.
fn over_the_gap_limit_px(d: &Drawn, double: usize, singles: &[usize]) -> f64 {
    let mut most = f64::NEG_INFINITY;
    for zoom in zooms() {
        let (px_u, w) = (px_per_unit(zoom), widths_for(zoom));
        let (x, y, share) = d.at(double, zoom);
        let rails_px = PAIR_COVER_M * px_u * merc_k(0.0);
        let spread_px = (rails_px * (1.0 - closed(zoom, 0.0))).max(rails_px - w.lone_px) * (1.0 - share);
        for &p in singles {
            let single = d.at(p, zoom);
            let gap_px = (x - single.0).hypot(y - single.1) * px_u - 0.5 * spread_px;
            let limit_px = (0.25 * w.line_px * d.width(0, share).min(d.width(0, single.2))).max(1.0);
            most = most.max(gap_px - limit_px);
        }
    }
    most
}

/// Put packed rows on a line's spines: by row, its run, its entry and the stroke row that draws it (-1 for its own).
fn put_on_route(buf: &mut [f64], rows: &[[f64; 3]]) {
    for (i, &[run, entry, drawn_by]) in rows.iter().enumerate() {
        let r = &mut buf[1 + i * LINE_STRIDE..][..LINE_STRIDE];
        (r[1], r[2], r[13], r[14]) = (run, entry, -1.0, drawn_by);
    }
}

/// The rows with every one a run of its own, so ends meet by the distance and angle rule alone.
fn off_route(buf: &[f64]) -> Vec<f64> {
    let mut out = buf.to_vec();
    for i in 0..buf[0] as usize {
        out[1 + i * LINE_STRIDE + 13] = i as f64;
    }
    out
}

// docs/ui-map.md "High-speed track and lines sharing track"
#[test]
fn places_route_joins_a_double_and_singles_at_a_sharp_corner() {
    // A wide station's end: line 1's singles turn 65 degrees off the double, into a bundle with other lines.
    let (sin, cos) = 115.0_f64.to_radians().sin_cos();
    let rail = |side: f64| -> Vec<(f64, f64, f64)> { (0..=100).map(|i| (f64::from(i) * 25.0, side * PAIR_COVER_M, 0.0)).collect() };
    let away = |x: f64, y: f64| -> Vec<(f64, f64, f64)> {
        (0..=60).map(|i| f64::from(i) * 25.0).map(|m| (x + cos * m, y + sin * m, 0.0)).collect()
    };
    let turned = |mut v: Vec<(f64, f64, f64)>| {
        v.reverse();
        v
    };
    let middle: Vec<(f64, f64, f64)> = rail(0.0).into_iter().map(|(x, y, _)| (x, y, PAIR_COVER_M / TRACK_PITCH_M)).collect();
    let beside = [10.0, 14.0, 18.0, 22.0].map(|m| away(-sin * m, cos * m));
    let mut buf = pack_rows(&[
        (1, 0, &turned(away(0.0, 0.5 * PAIR_COVER_M))), (1, 0, &rail(0.5)),
        (1, 0, &turned(rail(-0.5))), (1, 0, &away(0.0, -0.5 * PAIR_COVER_M)),
        (1, LINE_PAIR | LINE_STROKE, &middle),
        (2, 0, &beside[0]), (3, 0, &beside[1]), (4, 0, &beside[2]), (5, 0, &beside[3]),
    ]);
    put_on_route(&mut buf, &[[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, -1.0]]);
    let over = |buf: &[f64]| {
        let d = Drawn::of(buf);
        assert_kept(buf, &d);
        over_the_gap_limit_px(&d, d.points(4).start, &[d.points(0).end - 1, d.points(3).start])
    };
    let (by_route, by_angle) = (over(&buf), over(&off_route(&buf)));
    assert!(by_route <= 0.0, "a single is {by_route:.2} px over the limit off the double");
    assert!(by_angle > 0.0, "the corner is not sharp enough to test: {by_angle:.2} px");
    assert_order_and_dir_invariant(&buf, 15.0);
}

// docs/ui-map.md "High-speed track and lines sharing track"
#[test]
fn places_route_joins_a_run_that_turns_back() {
    let out: Vec<(f64, f64, f64)> = (0..=40).map(|i| (f64::from(i) * 25.0, 0.0, 0.0)).collect();
    let back: Vec<(f64, f64, f64)> = out.iter().rev().copied().collect();
    let beside: Vec<(f64, f64, f64)> = out.iter().map(|p| (p.0, 4.0, 0.0)).collect();
    let mut buf = pack_rows(&[(1, 0, &out), (1, 0, &back), (2, 0, &beside)]);
    put_on_route(&mut buf, &[[0.0, 0.0, -1.0], [0.0, 1.0, -1.0]]);
    let (laid, d) = (lay_out(&buf), Drawn::of(&buf));
    // The first and last end of row `i`.
    let ends = |laid: &Laid, i: usize| {
        let si = laid.tracks.stroke_of[i].unwrap();
        let turned = usize::from(laid.tracks.strokes[si].turned);
        [2 * si + turned, 2 * si + 1 - turned].map(|e| laid.tracks.meets[e])
    };
    let ([start, there], [here, end]) = (ends(&laid, 0), ends(&laid, 1));
    assert!(there.is_some() && there == here, "{there:?} and {here:?} are one point");
    assert_eq!([start, end], [None; 2], "the far ends are tied");
    assert_eq!(d.place(d.points(0).end - 1), d.place(d.points(1).start));
    assert_eq!(ends(&lay_out(&off_route(&buf)), 0), [None; 2], "the angle rule ties them already");
}

// docs/ui-map.md "High-speed track and lines sharing track"
#[test]
#[ignore]
fn places_real_save_route_joints_against_the_angle_rule() {
    let path = std::env::var("T6179_SAVE").expect("pass a player's save with --save");
    let api = load_on_map_plane(&path);
    let buf = api.line_polylines();
    let bufs = [off_route(&buf), buf];
    let [was, now] = [0, 1].map(|k| lay_out(&bufs[k]));
    let [d_was, d_now] = [0, 1].map(|k| Drawn::of(&bufs[k]));
    let strokes = &now.tracks.strokes;
    let own_at = |e: usize| strokes[e / 2].own_at(if e % 2 == 0 { 0 } else { strokes[e / 2].x.len() - 1 });

    let mut points: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (e, meet) in now.tracks.meets.iter().enumerate() {
        match meet {
            Some(m) => points.entry(*m).or_default().push(e),
            None => assert_eq!(was.tracks.meets[e], None, "a point lost an end"),
        }
    }
    let gains = |ends: &[usize]| ends.iter().any(|&e| was.tracks.meets[e].is_none() || was.tracks.meets[e] != was.tracks.meets[ends[0]]);
    let (gained, kept): (Vec<_>, Vec<_>) = points.values().partition(|ends| gains(ends));
    let lonlat = |e: usize| api.to_lonlat(own_at(e).0, own_at(e).1);
    for ends in &gained {
        let at = lonlat(ends[0]);
        println!("gained: line {} at {:.5}, {:.5}, {} ends", strokes[ends[0] / 2].line, at[0], at[1], ends.len());
    }
    println!("points {}, gained {}", points.len(), gained.len());
    if gained.is_empty() {
        assert!(d_was.places == d_now.places && d_was.lines == off_route(&d_now.lines));
        println!("the two tables are the same");
        return;
    }

    let through: BTreeSet<u32> = gained.iter().map(|ends| strokes[ends[0] / 2].line).collect();
    let mut near = through.clone();
    for run in [&was, &now].into_iter().flat_map(|laid| &laid.zooms).flat_map(|z| &z.res.runs) {
        if run.lines.iter().any(|l| through.contains(&l.line)) {
            near.extend(run.lines.iter().map(|l| l.line));
        }
    }
    let place = |d: &Drawn, s: &Stroke, e: usize| {
        let row = d.points(s.orig_row as usize);
        d.place(if (e % 2 == 1) != s.turned { row.end - 1 } else { row.start }).to_vec()
    };
    let (mut differ, mut strangers) = (0, 0);
    for ends in &kept {
        let (e, s) = (ends[0], &strokes[ends[0] / 2]);
        let (a, b) = (place(&d_was, s, e), place(&d_now, s, e));
        if a == b {
            continue;
        }
        differ += 1;
        let stranger = !near.contains(&s.line);
        strangers += usize::from(stranger);
        let widths = a.iter().zip(&b).map(|(p, q)| (f64::from(*p) - f64::from(*q)).abs()).fold(0.0, f64::max) / 1024.0;
        let (at, p) = (lonlat(e), own_at(e));
        let far = gained.iter().map(|g| (own_at(g[0]).0 - p.0).hypot(own_at(g[0]).1 - p.1) / merc_k(p.1)).fold(f64::INFINITY, f64::min);
        println!("differs: line {} at {:.5}, {:.5}, {widths:.3} line widths, {far:.0} m from a gained point{}", s.line, at[0], at[1], if stranger { ", IN NO BUNDLE WITH ITS LINES" } else { "" });
    }
    println!("other points that differ {differ} of {}, {strangers} of them on lines in no bundle with a gained point's; lines through gained points {through:?}", kept.len());
    assert_eq!(strangers, 0);
}

// docs/ui-map.md "High-speed track and lines sharing track"
#[test]
fn places_ends_meet_only_within_their_own_widths() {
    // Two doubles 4 m apart share the rail between them; two singles as far apart are two tracks.
    for (flags, lane, met) in [(LINE_PAIR, 1.0, 1), (0, 0.0, 0)] {
        let along = |a: i32, y: f64| -> Vec<(f64, f64, f64)> { (a..=a + 20).map(|i| (f64::from(i) * 25.0, y, lane)).collect() };
        let buf = pack_rows(&[(1, flags, &along(-20, 0.0)), (1, flags, &along(0, TRACK_PITCH_M))]);
        assert_eq!(meetings(&lay_out(&buf), &Drawn::of(&buf)).len(), met, "width {lane}");
    }
}

// docs/ui-map.md "High-speed track and lines sharing track"
#[test]
fn places_table_eases_every_end_at_a_double_together() {
    let along = |a: (f64, f64), b: (f64, f64), lane: f64| -> Vec<(f64, f64, f64)> {
        (0..=20).map(|i| f64::from(i) / 20.0).map(|f| (a.0 + (b.0 - a.0) * f, a.1 + (b.1 - a.1) * f, lane)).collect()
    };
    // Each double's rails are 1 m off its middle, where the singles run.
    let double = 2.0 / TRACK_PITCH_M;
    // The third end meets the double only through the first: it leaves almost the way the double does.
    let branch = pack_rows(&[
        (1, 0, &along((-500.0, 1.0), (0.0, 1.0), 0.0)),
        (1, LINE_PAIR, &along((0.0, 0.0), (500.0, 0.0), double)),
        (1, 0, &along((0.0, 1.0), (400.0, -299.0), 0.0)),
    ]);
    // A single 2 m long between two doubles, all of it at one joint.
    let short = pack_rows(&[
        (1, LINE_PAIR, &along((-500.0, 0.0), (0.0, 0.0), double)),
        (1, 0, &[(0.0, 1.0, 0.0), (2.0, 1.0, 0.0)]),
        (1, LINE_PAIR, &along((2.0, 0.5), (500.0, 0.5), double)),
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
    /// In one bundle, near a place where its lines or their order change, or still going over to their places from one.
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

/// Every place where two lines that go the same way are drawn overlapping by more than `over_px` at `zoom`, read every
/// 10 m. Past zoom 15, where bundles open and every line goes to its own track, only where the two tracks are far enough
/// apart there for both.
fn overlaps(laid: &Laid, d: &Drawn, zoom: f64, over_px: f64) -> Vec<Overlap> {
    struct Spot {
        line: u32,
        at: (f64, f64),
        own: (f64, f64),
        width: f64,
        chain: u32,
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
                line: s.line,
                at: (mix(a.0, b.0) * px_u, mix(a.1, b.1) * px_u),
                own: (mix(p[0], q[0]), mix(p[1], q[1])),
                width: d.width(s.orig_row as usize, share) * line_px,
                chain: s.chain,
                runs: layouts.map(|z: usize| {
                    let (owners, c, m) = (&laid.zooms[z].res.owners, s.chain as usize, s.chain_off_m + along);
                    (owners.owner_at(c, m), owners.own_s_at(c, m))
                }),
                goes_on: i < n,
            });
        }
    }

    // By layout, bundle and chain: how far across the bundle the chain is drawn, px, by metres along the bundle.
    let mut across: std::collections::HashMap<(usize, i32, u32), Vec<(f64, f64)>> = Default::default();
    for s in &spots {
        for (&z, &(r, m)) in layouts.iter().zip(&s.runs).filter(|(_, run)| run.0 >= 0) {
            let (x, y, nx, ny) = laid.zooms[z].res.runs[r as usize].spine_at_m(m);
            across.entry((z, r, s.chain)).or_default().push((m, (s.at.0 - x * px_u) * nx + (s.at.1 - y * px_u) * ny));
        }
    }
    across.values_mut().for_each(|v| v.sort_by(|a, b| a.0.total_cmp(&b.0)));
    let across_at = |z: usize, r: i32, chain: u32, m: f64| {
        let v = across.get(&(z, r, chain))?;
        let i = v.partition_point(|a| a.0 < m);
        [i.checked_sub(1), Some(i)].into_iter().flatten().filter_map(|i| v.get(i)).map(|a| ((a.0 - m).abs(), a.1)).min_by(|a, b| a.0.total_cmp(&b.0)).filter(|a| a.0 <= 20.0).map(|a| a.1)
    };
    // Whether two lines are still going over to their places: from a change of the bundle's lines, where they are drawn
    // the other way round from its order, all the way to here they have not been clear of each other in that order, and
    // further on they are, before the bundle ends or its lines change again.
    let going_over = |z: usize, p: &Spot, q: &Spot, (r, m): (i32, f64)| {
        let (run, order) = (&laid.zooms[z].res.runs[r as usize], &laid.zooms[z].orders[r as usize]);
        let j = run.place_from(m, None);
        let place = |l: u32| order.lines_at(j).iter().position(|&x| x == l);
        let Some((a, b)) = place(p.line).zip(place(q.line)) else { return false };
        let way = if b > a { 1.0 } else { -1.0 };
        let gap = |m: f64| Some(way * (across_at(z, r, q.chain, m)? - across_at(z, r, p.chain, m)?));
        let stretch = order.stretch_at(j);
        let last = order.cuts.get(stretch + 1).map_or(run.s_m.len(), |&c| c) - 1;
        let clear = 0.5 * (p.width + q.width) - over_px;
        // The gaps from here to an end of the stretch, every 10 m, as far as both lines are drawn in the bundle.
        let gaps_to = |end: f64| {
            let steps = ((end - m).abs() / 10.0).ceil().max(1.0) as usize;
            (0..=steps).map(move |i| m + (end - m) * i as f64 / steps as f64).map(&gap)
        };
        let (start, end) = (run.s_m[order.cuts[stretch]], run.s_m[last]);
        [(start, end), (end, start)].into_iter().any(|(from, on)| {
            gap(from).is_some_and(|g| g < 0.0)
                && gaps_to(from).all(|g| g.is_some_and(|g| g < clear))
                && gaps_to(on).map_while(|g| g).any(|g| g >= clear)
        })
    };
    let look = |p: &Spot, q: &Spot| {
        let one: Vec<bool> = p.runs.iter().zip(&q.runs).map(|(a, b)| a.0 == b.0 && a.0 >= 0).collect();
        if !one.contains(&true) {
            return Look::Apart;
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
            settled = settled && !going_over(z, p, q, *a);
            let lines = order.lines_at(run.place_from(a.1, None));
            first.push(lines.iter().find(|&&l| l == p.line || l == q.line).copied());
        }
        if first[0] != first[1] { Look::OtherOrder } else if settled { Look::Settled } else { Look::Easing }
    };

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
            let room = 0.5 * (p.width + mix(a.width, b.width));
            let tracks = (p.own.0 - mix(a.own.0, b.own.0)).hypot(p.own.1 - mix(a.own.1, b.own.1)) * px_u;
            let over = room - left.abs();
            let opening = zoom > LAYOUT_ZOOMS[0] && closed(zoom, p.own.1) < 1.0;
            if over <= over_px || (opening && tracks < room) {
                continue;
            }
            let mut o = open.remove(&line).unwrap_or(Overlap {
                lines: [p.line, line], at: p.own, len_m: 0.0, most_px: 0.0, tracks_px: f64::INFINITY, look: Look::Apart, sides: [0.0; 2],
            });
            if over > o.most_px {
                (o.most_px, o.at) = (over, p.own);
            }
            o.len_m += 10.0;
            o.tracks_px = o.tracks_px.min(tracks);
            // Settled is the last of `Look`, and `look` is slow.
            if o.look != Look::Settled {
                o.look = o.look.max(look(p, q));
            }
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

/// No two lines in `buf` overlap while bundles are closed.
fn assert_no_overlap(buf: &[f64]) -> Drawn {
    let (laid, d) = (lay_out(buf), Drawn::of(buf));
    for zoom in closed_zooms() {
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
        let still = (0..2).flat_map(|r| d.points(r)).all(|p| d.place(p).iter().all(|&w| w == 0));
        assert_eq!(still, i == 2, "{gap:.0} m apart");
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
        assert_eq!(d.place(p)[10..14], [0; 4]);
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
                "  {}: {} stretches of {:.2} km, {:.2} km of it clear of a change of side, and {:.2} km where a far track joins",
                if two { "a line has two tracks" } else { "one track each" }, v.len(), km(&|s| s.len_m), km(&|s| s.clear_m), km(&|s| s.joins_m)
            );
        }
        all.sort_by(|a, b| (b.clear_m, b.joins_m).partial_cmp(&(a.clear_m, a.joins_m)).unwrap());
        for s in all.iter().take(10) {
            let at = api.to_lonlat(s.at.0, s.at.1);
            println!(
                "  {:?} at {:.5}, {:.5}: {:.0} m, {:.0} m clear, {:.0} m joining, two tracks {}",
                s.lines, at[0], at[1], s.len_m, s.clear_m, s.joins_m, s.two_tracks
            );
        }
    }
    for zoom in LAYOUT_ZOOMS {
        println!("SIDE CHANGES along the tracks at z{zoom}: {}", side_changes_near(&laid, zoom, (0.0, 0.0), f64::INFINITY).len());
    }
    for (why, (n, m)) in ["an earlier bundle has it", "short crossing", "neither"].iter().zip(holes(&laid)) {
        println!("HOLES at z15, {why}: {n} of {:.2} km", m / 1000.0);
    }
    let mut worst: Vec<(f64, Overlap)> = Vec::new();
    for zoom in [13.0, 13.4, 14.0, 14.4, 15.0, 15.4, 15.8] {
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
        for look in [Look::Settled, Look::OtherOrder, Look::OneZoom, Look::Easing] {
            println!("  one bundle, {look:?}: {}", sum(&|o| !crosses(o) && o.look == look));
        }
        println!("  two bundles, with room: {}", sum(&|o| !crosses(o) && o.look == Look::Apart && o.tracks_px >= slot));
        println!("  two bundles, without: {}", sum(&|o| !crosses(o) && o.look == Look::Apart && o.tracks_px < slot));
        worst.extend(all.into_iter().filter(|o| !crosses(o)).map(|o| (zoom, o)));
    }
    worst.sort_by(|a, b| (b.1.len_m * b.1.most_px).total_cmp(&(a.1.len_m * a.1.most_px)));
    for look in [Look::Settled, Look::OtherOrder, Look::OneZoom, Look::Easing, Look::Apart] {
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
    // Past zoom 15.4 a line with a track on each side of another splits around it as the bundle opens, so overlaps there are
    // printed, not held to anything. Known fault among them, T-7523: two lines whose order in the bundle is the reverse of
    // their tracks' pass through each other.
    let settled: Vec<_> = worst.iter().filter(|o| o.0 <= 15.4 && o.1.look == Look::Settled && !known(&o.1)).collect();
    assert!(settled.is_empty(), "lines overlap in a bundle where nothing changes: {settled:?}");
}

// docs/ui-map.md "High-speed track and lines sharing track"
#[test]
fn places_table_slot_part_eases_where_the_whole_move_stands_still() {
    // Tracks a slot apart at zoom 13, so each line's slot is on its own track there. Where the third line starts, the others'
    // slots move over by half a slot and the bundle's middle by as much back.
    let gap = slot_w_px_for(13.0) / px_per_unit(13.0);
    let third: Vec<(f64, f64, f64)> = straight(2.0 * gap)[20..].to_vec();
    let d = Drawn::of(&pack_rows(&[(1, 0, &straight(0.0)), (2, 0, &straight(gap)), (3, 0, &third)]));
    for zoom in [9.0, 10.0, 12.0] {
        let (px_u, slot) = (px_per_unit(zoom), slot_w_px_for(zoom));
        let drawn = |row: usize| d.points(row).map(|p| d.at(p, zoom)).map(|(x, y, _)| (x * px_u, y * px_u)).collect::<Vec<_>>();
        for (row, from, to) in [(0, 0.5, 1.0), (1, -0.5, 0.0)] {
            let ys = drawn(row);
            let (first, last) = (ys[0].1, ys[ys.len() - 1].1);
            assert!((first - (0.5 * gap * px_u - from * slot)).abs() < 0.05, "z{zoom} line {row} starts at {first:.2} px");
            assert!((last - (gap * px_u - to * slot)).abs() < 0.05, "z{zoom} line {row} ends at {last:.2} px");
            for w in ys.windows(2) {
                let (along, by) = (w[1].0 - w[0].0, (w[1].1 - w[0].1).abs());
                assert!(by < 0.4 * along + 0.02, "z{zoom} line {row} at {:.0} px: {by:.2} px in {along:.2}", w[0].0);
            }
        }
    }
}

// docs/ui-map.md "High-speed track and lines sharing track"
#[test]
#[ignore]
fn places_real_save_zoomed_out_lines_keep_their_slots() {
    let path = std::env::var("T6179_SAVE")
        .unwrap_or_else(|_| format!("{}/../T-007-real-nyc.save", env!("CARGO_MANIFEST_DIR")));
    let api = load_on_map_plane(&path);
    let buf = api.line_polylines();
    let (laid, d) = (lay_out(&buf), Drawn::of(&buf));
    println!("points {} -> {}", (buf.len() - 1 - buf[0] as usize * LINE_STRIDE) / LINE_PT_STRIDE, d.places.len() / STRIDE);
    let z = &laid.zooms[2];
    let (px_u, owners) = (px_per_unit(z.zoom), &z.res.owners);
    let middles: Vec<Vec<f64>> = z.res.runs.iter().zip(&z.orders).map(|(r, o)| bundled_middles(r, o, px_u, px_u)).collect();
    // Within a quarter of a slot of its place each, no two lines of a bundle are the wrong way round.
    let zooms: Vec<f64> = (28..=52).map(|i| 0.25 * f64::from(i)).collect();
    let (mut read, mut near_change) = (0usize, 0usize);
    let mut worst = vec![(0.0_f64, String::new()); zooms.len()];
    let mut faults = 0usize;
    for s in &laid.tracks.strokes {
        let c = s.chain as usize;
        let mut m = 0.0;
        let mut was: Option<(f64, f64)> = None;
        for p in d.points(s.orig_row as usize) {
            let own = d.point(p);
            if let Some(w) = was.replace((own[0], own[1])) {
                m += (own[0] - w.0).hypot(own[1] - w.1) / merc_k(0.5 * (own[1] + w.1));
            }
            let along = s.chain_off_m + if s.turned == (s.chain_dir > 0) { s.tot_m - m } else { m };
            let (r, at) = (owners.owner_at(c, along), owners.own_s_at(c, along));
            if r < 0 {
                continue;
            }
            let (run, order, mid) = (&z.res.runs[r as usize], &z.orders[r as usize], &middles[r as usize]);
            let clear_m = 240.0 / (px_u * merc_k(own[1]));
            let mut ends = order.cuts.iter().map(|&c| run.s_m[c.min(run.s_m.len() - 1)]).chain(run.s_m.last().copied());
            if ends.any(|e| (e - at).abs() < clear_m) {
                near_change += 1;
                continue;
            }
            let j = run.place_from(at, None);
            let lines = order.lines_at(j);
            let Some(i) = lines.iter().position(|&l| l == s.line) else { continue };
            read += 1;
            let k = run.s_m.partition_point(|&x| x <= at).clamp(1, run.s_m.len() - 1);
            let f = ((at - run.s_m[k - 1]) / (run.s_m[k] - run.s_m[k - 1])).clamp(0.0, 1.0);
            let middle = (mid[k - 1] + (mid[k] - mid[k - 1]) * f) / px_u;
            let (x, y, nx, ny) = run.spine_at_m(at);
            for (n, &zoom) in zooms.iter().enumerate() {
                let (u, slot) = (px_per_unit(zoom), slot_w_px_for(zoom));
                let (qx, qy, _) = d.at(p, zoom);
                let off = ((qx - x) * nx + (qy - y) * ny - middle) * u - slot_px(i, lines.len(), slot);
                if off.abs() > worst[n].0 {
                    let at = api.to_lonlat(own[0], own[1]);
                    worst[n] = (off.abs(), format!("line {} at {:.5}, {:.5}, {:.2} slots", s.line, at[0], at[1], off / slot));
                }
                faults += usize::from(off.abs() > 0.5_f64.min(0.25 * slot));
            }
        }
    }
    println!("points in bundles {read}, and {near_change} near a change of lines");
    for (zoom, w) in zooms.iter().zip(&worst) {
        println!("z{zoom:.2}: at most {:.2} px off its slot, {}", w.0, w.1);
    }
    // Two bundles on streets near each other can cover each other far out: said here, not held to anything.
    for zoom in [10.0, 11.0, 12.0, 13.0] {
        let km = overlaps(&laid, &d, zoom, OVERLAP_PX).iter().filter(|o| o.look == Look::Apart).map(|o| o.len_m).sum::<f64>() / 1000.0;
        println!("COVERED z{zoom}: {km:.1} km of lines in different bundles");
    }
    assert!(read > 0 && faults == 0, "{faults} of {} readings off their slots", read * zooms.len());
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
    let furthest = traffic.places.chunks_exact(STRIDE).flat_map(|r| &r[..10]).map(|w| f64::from(*w).abs() / 1024.0).fold(0.0, f64::max);
    println!("values at the limit of 32 line widths: {at_limit}; the furthest move {furthest:.1}");
    for past in [8.0, 16.0, 24.0] {
        let there = laid.tracks.strokes.iter().filter(|s| {
            let moves = traffic.points(s.orig_row as usize).flat_map(|p| &traffic.place(p)[..10]);
            moves.map(|w| f64::from(*w).abs() / 1024.0).fold(0.0, f64::max) > past
        });
        let lines: BTreeSet<u32> = there.map(|s| s.line).collect();
        println!("  past {past}: {} lines, {:?}", lines.len(), lines.iter().take(12).collect::<Vec<_>>());
    }
    let mb = |d: &Drawn, views: usize| (d.places.len() * 2 * views + d.lines.len() * 8) as f64 / 1e6;
    println!("points {} -> {}, {:.1} -> {:.1} MB with the rows", alone.places.len() / STRIDE, line.places.len() / STRIDE, mb(&alone, 1), mb(&line, 2));

    // Every line at its riders' width: on its own track as Traffic has it with places off, in Line's slots, in its own.
    let still = Drawn { places: vec![0; traffic.places.len()], ..traffic.clone() };
    let in_lines = Drawn { places: line.places, ..traffic.clone() };
    // Where a line is drawn going back along its track, step after step as one, and why.
    for zoom in [13.0, 13.5, 14.0, 14.5, 15.0, 15.5, 15.8] {
        for (what, d) in [("Line view", &Drawn { riders: None, ..in_lines.clone() }), ("Traffic", &traffic)] {
            let mut back: Vec<(f64, [bool; 3], u32, f64)> = Vec::new();
            for s in &laid.tracks.strokes {
                let mut on = false;
                for step in steps(&laid, d, s, zoom) {
                    if step.ahead_px >= -0.02 {
                        on = false;
                        continue;
                    }
                    if !std::mem::replace(&mut on, true) {
                        back.push((0.0, [false; 3], s.chain, step.chain_m[0]));
                    }
                    let b = back.last_mut().unwrap();
                    b.0 -= step.ahead_px;
                    b.1 = [b.1[0] | step.past_end, b.1[1] | step.stands_still, b.1[2] | step.turns_back];
                }
            }
            back.retain(|b| b.0 >= 0.5);
            back.sort_by(|a, b| b.0.total_cmp(&a.0));
            let sum = |what: &str, f: &dyn Fn([bool; 3]) -> bool| {
                let v: Vec<f64> = back.iter().filter(|b| f(b.1)).map(|b| b.0).collect();
                let most = v.first().copied().unwrap_or_default();
                format!("{what} {} ({:.0} px, middle {:.1}, most {most:.1})", v.len(), v.iter().sum::<f64>(), v.get(v.len() / 2).copied().unwrap_or_default())
            };
            println!(
                "BACK z{zoom} {what}: {}; {}; {}; {}; {}",
                sum("all", &|_| true), sum("past a bundle's end", &|b| b[0]), sum("stands still", &|b| !b[0] && b[1]),
                sum("spine turns", &|b| b == [false, false, true]), sum("else", &|b| b == [false; 3])
            );
            for b in back.iter().take(3) {
                let p = laid.tracks.chains[b.2 as usize].pos_at(b.3, &mut 0);
                let at = api.to_lonlat(p.0, p.1);
                println!("  {:.1} px at {:.5}, {:.5}, past an end, still, turns: {:?}", b.0, at[0], at[1], b.1);
            }
        }
    }
    let midtown = api.from_lonlat(-73.985, 40.755);
    let near = |o: &Overlap| (o.at.0 - midtown[0]).hypot(o.at.1 - midtown[1]) < 9000.0 * merc_k(midtown[1]);
    for zoom in [14.0, 15.0, 15.8] {
        let [_, before, after] = [("its own track", &still), ("Line's slots", &in_lines), ("riders' slots", &traffic)].map(|(what, d)| {
            let over = overlaps(&laid, d, zoom, OVERLAP_PX);
            let km = |v: &mut dyn Iterator<Item = &Overlap>| v.map(|o| o.len_m).sum::<f64>() / 1000.0;
            let all = km(&mut over.iter());
            println!("COVERED z{zoom}, {what}: {all:.1} km, {:.1} km near Midtown", km(&mut over.iter().filter(|o| near(o))));
            for look in [Look::Settled, Look::OtherOrder, Look::OneZoom, Look::Easing, Look::Apart] {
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
fn places_nyc_table_closes_every_joint() {
    let path = std::env::var("T6179_SAVE")
        .unwrap_or_else(|_| format!("{}/../T-007-real-nyc.save", env!("CARGO_MANIFEST_DIR")));
    let api = load_on_map_plane(&path);
    let buf = api.line_polylines();
    let laid = lay_out(&buf);
    let d = Drawn::of(&buf);
    assert_kept(&buf, &d);
    println!("points {} -> {}", (buf.len() - 1 - buf[0] as usize * LINE_STRIDE) / LINE_PT_STRIDE, d.places.len() / STRIDE);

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
                worst = (over, format!("z{zoom:.2} line {} at {:?} and {:?}", laid.tracks.strokes[a.stroke].line, a.own, b.own));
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

    assert_eq!(wide, 0, "worst {:.3} px, {}", worst.0, worst.1);
    assert!(near > 0 || std::env::var("T6179_SAVE").is_ok());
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
        let passes = laid.tracks.chains.iter().any(|c| c.line == line && c.x.iter().zip(&c.y).any(|(&x, &y)| near(x, y)));
        assert!(passes, "line {line} passes here");
    }
    let over: Vec<_> = overlaps(&laid, &d, 15.0, OVERLAP_PX).into_iter().filter(|o| o.lines == [5, 6] && near(o.at.0, o.at.1)).collect();
    assert!(over.is_empty(), "one hides the other: {over:?}");
}

/// Every pass of row `i` over `x` as drawn: its `y` in px.
fn drawn_over(d: &Drawn, i: usize, x: f64, zoom: f64) -> Vec<f64> {
    let row: Vec<usize> = d.points(i).collect();
    row.windows(2)
        .filter(|w| (d.point(w[0])[0] <= x) != (d.point(w[1])[0] <= x))
        .map(|w| {
            let [a, b] = [w[0], w[1]].map(|p| (d.point(p)[0], d.at(p, zoom).1 * px_per_unit(zoom)));
            a.1 + (b.1 - a.1) * (x - a.0) / (b.0 - a.0)
        })
        .collect()
}

/// Line by line (1 first), `rows` draws every pass over each of `at` in one slot, and the lines a slot apart.
fn assert_one_slot_each(rows: &[(u32, u32, &[(f64, f64, f64)])], at: &[f64], passes: &[usize]) {
    let buf = pack_rows(rows);
    assert_order_and_dir_invariant(&buf, 15.0);
    let d = Drawn::of(&buf);
    for zoom in closed_zooms() {
        for &x in at {
            let mut slots: Vec<f64> = Vec::new();
            for (line, &n) in passes.iter().enumerate() {
                let of_line = (0..rows.len()).filter(|&i| rows[i].0 as usize == line + 1);
                let ys: Vec<f64> = of_line.flat_map(|i| drawn_over(&d, i, x, zoom)).collect();
                assert_eq!(ys.len(), n, "line {} passes {x} m", line + 1);
                assert!(ys.iter().all(|y| (y - ys[0]).abs() < 0.25), "z{zoom:.2} at {x} m: line {} is drawn at {ys:?}", line + 1);
                slots.push(ys[0]);
            }
            slots.sort_by(f64::total_cmp);
            for w in slots.windows(2) {
                assert!((w[1] - w[0] - slot_w_px_for(zoom)).abs() < 0.25, "z{zoom:.2} at {x} m: lines at {slots:?}");
            }
        }
    }
}

// docs/ui-map.md "High-speed track and lines sharing track"
#[test]
fn places_line_with_tracks_either_side_of_another_has_one_slot() {
    // Line 1's two tracks run either side of line 2's, then part for good.
    let parting = |way: f64| -> Vec<(f64, f64, f64)> {
        (-20..=60).map(|i| f64::from(i) * 50.0).map(|x| (x, way * (4.0 + 0.6 * (x - 2000.0).max(0.0)), 0.0)).collect()
    };
    let (north, south) = (parting(1.0), parting(-1.0));
    let between: Vec<(f64, f64, f64)> = (-20..=60).map(|i| (f64::from(i) * 50.0, 0.0, 0.0)).collect();
    assert_one_slot_each(&[(1, 0, &north), (1, 0, &south), (2, 0, &between)], &[0.0, 500.0, 1000.0], &[2, 1]);

    // Two lines, each with a track between the other's two.
    let rows = [0.0, 4.0, 8.0, 12.0].map(straight);
    let both = [(1, 0, &rows[0][..]), (2, 0, &rows[1][..]), (1, 0, &rows[2][..]), (2, 0, &rows[3][..])];
    assert_one_slot_each(&both, &[500.0, 1000.0, 1500.0], &[2, 2]);
}

/// As line 31 at Hoboken: line 2 comes in beside lines 1 and 3, which begin at `from` and end at `to`, turns in a tight
/// loop and goes back.
fn assert_loop_has_one_slot(from: f64, to: f64) {
    let leg = |y: f64| (0..=50).map(move |i| (f64::from(i) * 50.0 - 1500.0, y, 0.0));
    let turn = |a: i32, b: i32| {
        (a..=b).map(|i| f64::from(i) * std::f64::consts::PI / 12.0).map(|r| (1000.0 + 6.0 * r.sin(), 10.0 - 6.0 * r.cos(), 0.0))
    };
    let out: Vec<_> = leg(4.0).chain(turn(1, 6)).collect();
    let back: Vec<_> = turn(6, 11).chain(leg(16.0).rev()).collect();
    let whole: Vec<_> = out.iter().chain(&back[1..]).copied().collect();
    let through = |y: f64| -> Vec<(f64, f64, f64)> { (0..=100).map(|i| (from + (to - from) * f64::from(i) / 100.0, y, 0.0)).collect() };
    let (one, three) = (through(0.0), through(-4.0));
    // Clear of where line 2 joins and leaves at zoom 13.
    let at = [-700.0, -250.0, 200.0];
    assert_one_slot_each(&[(1, 0, &one), (2, 0, &whole), (3, 0, &three)], &at, &[1, 2, 1]);
    assert_one_slot_each(&[(1, 0, &one), (2, 0, &out), (2, 0, &back), (3, 0, &three)], &at, &[1, 2, 1]);
}

// docs/ui-map.md "High-speed track and lines sharing track"
#[test]
fn places_track_that_comes_back_beside_itself_has_one_slot() {
    assert_loop_has_one_slot(-5000.0, 5000.0);
}

// docs/ui-map.md "High-speed track and lines sharing track"
#[test]
fn places_leading_track_that_comes_back_beside_itself_has_one_slot() {
    // Both legs make line 2's track the longest, so it leads the bundle.
    assert_loop_has_one_slot(-1500.0, 1000.0);

    // With legs that bend, the places along one lie elsewhere than those along the other.
    let bend = |off: f64| -> Vec<(f64, f64, f64)> {
        let r = 900.0 + off;
        (0..=90).map(|i| f64::from(i) / 60.0).map(|a| (r * a.sin(), 900.0 - r * a.cos(), 0.0)).collect()
    };
    let (inner, outer) = (bend(-4.0), bend(-16.0));
    let whole: Vec<_> = inner.iter().chain(outer.iter().rev()).copied().collect();
    let buf = pack_rows(&[(1, 0, &bend(0.0)), (2, 0, &whole), (3, 0, &bend(4.0))]);
    let laid = lay_out(&buf);
    for z in &laid.zooms {
        let c = laid.tracks.chains.iter().position(|c| c.line == 2).unwrap();
        let owners = &z.res.owners;
        let at = owners.base[c]..owners.base[c] + owners.len[c];
        let (owner, along) = (&owners.owner[at.clone()], &owners.own_s[at]);
        // (Around the turn the bundle's middle cuts the corner, so its places lie closer than the track's metres.)
        let from_turn_m = |i: usize| (i as f64 * owners.step_m - laid.tracks.chains[c].tot_m / 2.0).abs();
        let legs = (1..owner.len()).filter(|&i| from_turn_m(i) * px_per_unit(z.zoom) > places::OWN_LINK_PX);
        for i in legs.filter(|&i| owner[i] >= 0 && owner[i] == owner[i - 1]) {
            let by = (along[i] - along[i - 1]).abs();
            assert!(by <= 3.0 * owners.step_m, "z{}: {by:.0} m along the bundle from one place of the loop to the next, at {i}", z.zoom);
        }
    }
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
