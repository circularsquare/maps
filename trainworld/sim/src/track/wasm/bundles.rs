//! WASM export for the redraw's timing and counts (T-7398 replaces it with the real one).

use std::hint::black_box;

use wasm_bindgen::prelude::*;

use crate::clock::now_ms;
use crate::track::places::bundle::{chain_order, find_bundles, strands, BundleParams, BundleResult};
use crate::track::places::near::{Grid, PolylineLayout, Tracks};
use crate::track::places::order::{order_bundles, BundleOrder, Nearer};
use crate::track::places::slots::{bundled_middles, opening_zooms, own_looks};
use crate::track::places::{
    far_step_m, fine_step_m, px_per_unit, sideways_tol_m, JOIN_STEP_M, TOL_PX,
};

use super::polylines::{LINE_BLUEPRINT, LINE_PAIR, LINE_PT_STRIDE, LINE_STRIDE, LINE_STROKE};

/// Packed `line_polylines` column and flag layout (matches `polylines.rs` `LineRow::put` and `sample_into`).
pub(super) const LINE_LAYOUT: PolylineLayout = PolylineLayout {
    row_stride: LINE_STRIDE,
    pt_stride: LINE_PT_STRIDE,
    col_line: 0,
    col_flags: 8,
    col_drawn_by: 14,
    col_first: 15,
    col_count: 16,
    pt_col_lane: 3,
    flag_blueprint: LINE_BLUEPRINT,
    flag_pair: LINE_PAIR,
    flag_stroke: LINE_STROKE,
};

/// The zoom whose layout is drawn from there in, and opens.
const OPENING_LAYOUT_ZOOM: f64 = 15.0;
/// Zooms the lines' own-track places are made at past the opening (notes/T-7302-build-plan.md "Keys").
const OWN_KEY_ZOOMS: [f64; 2] = [17.2, 18.5];

/// Run the redraw's layout so far on packed `line_polylines` rows: bundles, their orders, both looks and
/// the opening zooms. `zooms` runs from the nearest out, since each keeps the order of the one before it.
///
/// `slot_w_px` is each zoom's per-line bundle slot pitch in CSS px (e.g. `BAND_SHARE * lineRampPx`).
///
/// Returns `[km, chains, split_chains, questions, squares, hits, tracks_ms, strands_ms, grid_ms,
/// bundles_ms, total_ms, strands_questions, strands_squares, strands_hits, total_bundles,
/// total_bundle_km, avg_lines_per_bundle, total_places, order_ms, looks_ms, opening_ms, pairs,
/// side_changes, pieces, (bundles, bundle_km, avg_lines, questions) * zooms.len()]`.
#[wasm_bindgen]
pub fn bundle_probe(polylines: &[f64], zooms: &[f64], slot_w_px: &[f64], _gap_px: &[f64]) -> Vec<f64> {
    let t0 = now_ms();
    let mut tracks = Tracks::from_polylines(polylines, LINE_LAYOUT);
    let t1 = now_ms();

    let order = chain_order(&tracks);
    let st = strands(&mut tracks);
    let t2 = now_ms();

    let mut questions = 0u64;
    let mut places = 0u64;
    let mut squares = 0u64;
    let mut total_hits = 0u64;
    let mut grid_ms = 0.0;
    let mut bundles_ms = 0.0;
    let mut total_bundles = 0usize;
    let mut total_bundle_km = 0.0;
    let mut total_lines = 0usize;
    let mut per_zoom = Vec::with_capacity(zooms.len() * 4);
    let (mut order_ms, mut looks_ms, mut opening_ms) = (0.0, 0.0, 0.0);
    let (mut pairs, mut side_changes, mut pieces) = (0usize, 0usize, 0usize);
    let mut nearer: Option<(BundleResult, Vec<BundleOrder>)> = None;

    for (zi, &z) in zooms.iter().enumerate() {
        let tg0 = now_ms();
        let px_u = px_per_unit(z);
        let step_m = fine_step_m(z);
        // 50 px squares walk ~8-12 squares across the 400 px (-200..+200) reach.
        let cell = 50.0 / px_u;
        let tol = TOL_PX / px_u;
        let grid = Grid::new(&tracks, cell, JOIN_STEP_M, tol);
        let tg1 = now_ms();
        grid_ms += tg1 - tg0;

        let sw = slot_w_px.get(zi).copied().unwrap_or(4.8);
        let params = BundleParams {
            zoom: z,
            px_u,
            slot_w_px: sw,
            fine_step_m: step_m,
            far_step_m: far_step_m(z),
            sideways_tol_m: sideways_tol_m(z),
            s0_offset_m: 0.0,
        };
        let res = find_bundles(&tracks, &order, &grid, &params);
        let tg2 = now_ms();
        bundles_ms += tg2 - tg1;

        let s = res.stats;
        questions += s.questions;
        places += s.places;
        squares += s.squares;
        total_hits += s.hits;
        total_bundles += s.bundles;
        total_bundle_km += s.bundle_km;
        total_lines += s.total_lines_in_bundles;

        let z_avg_lines = if s.bundles > 0 {
            s.total_lines_in_bundles as f64 / s.bundles as f64
        } else {
            0.0
        };
        per_zoom.extend([s.bundles as f64, s.bundle_km, z_avg_lines, s.questions as f64]);

        let list: Vec<usize> = (0..res.runs.len()).collect();
        let near = nearer.as_ref().map(|(bundles, orders)| Nearer { bundles, orders });
        let orders = order_bundles(&tracks, &res, &list, px_u, near);
        let tg3 = now_ms();
        order_ms += tg3 - tg2;
        pairs += orders.iter().map(|o| o.pairs).sum::<usize>();
        side_changes += orders.iter().map(|o| o.side_changes).sum::<usize>();

        for (run, order) in res.runs.iter().zip(&orders) {
            black_box(bundled_middles(run, order, px_u, px_u));
        }
        if z == OPENING_LAYOUT_ZOOM {
            let looks = own_looks(&tracks, &res, &list, &orders);
            let mut own = Vec::new();
            for px_u in OWN_KEY_ZOOMS.map(px_per_unit) {
                for (run, look) in res.runs.iter().zip(&looks) {
                    for j in 0..run.s_m.len() {
                        look.places_px(j, run.per_m(px_u), px_u, sw, &mut own);
                        black_box(&own);
                    }
                }
            }
            let tg4 = now_ms();
            looks_ms += tg4 - tg3;
            let opens = opening_zooms(&tracks, &res, &list, &orders, &looks, z, sw);
            pieces += opens.iter().map(Vec::len).sum::<usize>();
            opening_ms += now_ms() - tg4;
        } else {
            looks_ms += now_ms() - tg3;
        }
        nearer = Some((res, orders));
    }
    let t3 = now_ms();

    let avg_lines = if total_bundles > 0 {
        total_lines as f64 / total_bundles as f64
    } else {
        0.0
    };

    let mut out = Vec::with_capacity(24 + per_zoom.len());
    out.extend([
        tracks.total_km(),
        tracks.chains.len() as f64,
        st.split_chains as f64,
        questions as f64,
        squares as f64,
        total_hits as f64,
        t1 - t0,
        t2 - t1,
        grid_ms,
        bundles_ms,
        t3 - t0,
        st.questions as f64,
        st.squares as f64,
        st.hits as f64,
        total_bundles as f64,
        total_bundle_km,
        avg_lines,
        places as f64,
        order_ms,
        looks_ms,
        opening_ms,
        pairs as f64,
        side_changes as f64,
        pieces as f64,
    ]);
    out.extend(per_zoom);
    out
}
