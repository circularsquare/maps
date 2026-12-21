//! WASM export for redraw 1a timing and neighbour counts (replaced in landing 3).

use wasm_bindgen::prelude::*;

use crate::clock::now_ms;
use crate::track::places::bundle::{chain_order, strands};
use crate::track::places::near::{Grid, Hit, PolylineLayout, Tracks};
use crate::track::places::{fine_step_m, px_per_unit, REACH_PX, TOL_PX};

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

/// Probe the redraw 1a neighbour search on packed `line_polylines` rows.
///
/// Returns `[km, chains, split_chains, questions, squares, hits, tracks_ms, strands_ms, grid_ms,
/// search_ms, total_ms, strands_questions, strands_squares, strands_hits]`.
#[wasm_bindgen]
pub fn bundle_probe(polylines: &[f64], zooms: &[f64], _line_px: &[f64], _gap_px: &[f64]) -> Vec<f64> {
    let t0 = now_ms();
    let mut tracks = Tracks::from_polylines(polylines, LINE_LAYOUT);
    let t1 = now_ms();

    let _order = chain_order(&tracks);
    let st = strands(&mut tracks);
    let t2 = now_ms();

    let mut questions = 0u64;
    let mut squares = 0u64;
    let mut total_hits = 0u64;
    let mut grid_ms = 0.0;
    let mut search_ms = 0.0;
    let mut hits: Vec<Hit> = Vec::new();

    for &z in zooms {
        let tg0 = now_ms();
        let px_u = px_per_unit(z);
        let step_m = fine_step_m(z);
        let reach = REACH_PX / px_u;
        // 50 px squares walk ~8-12 squares across the 400 px (-200..+200) reach.
        let cell = 50.0 / px_u;
        let tol = TOL_PX / px_u;
        let grid = Grid::new(&tracks, cell, step_m, tol);
        let tg1 = now_ms();
        grid_ms += tg1 - tg0;

        for chain in &tracks.chains {
            chain.for_each_sample(step_m, false, |_, x, y, nx, ny| {
                questions += 1;
                squares += grid.crossing(x, y, nx, ny, reach, tol, &mut hits) as u64;
                total_hits += hits.len() as u64;
            });
        }
        let tg2 = now_ms();
        search_ms += tg2 - tg1;
    }
    let t3 = now_ms();

    vec![
        tracks.total_km(),
        tracks.chains.len() as f64,
        st.split_chains as f64,
        questions as f64,
        squares as f64,
        total_hits as f64,
        t1 - t0,
        t2 - t1,
        grid_ms,
        search_ms,
        t3 - t0,
        st.questions as f64,
        st.squares as f64,
        st.hits as f64,
    ]
}
