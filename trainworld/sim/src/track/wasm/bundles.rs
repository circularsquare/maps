//! WASM export for where lines are drawn (`places`).

use crate::track::places::near::PolylineLayout;
use crate::track::places::table::{held, Table};
use crate::track::places::{place_lines, Widths};

use super::wasm_bindgen;
use super::polylines::{LINE_BLUEPRINT, LINE_PAIR, LINE_PT_STRIDE, LINE_ROUND, LINE_STRIDE, LINE_STROKE};

/// Packed `line_polylines` column and flag layout (matches `polylines.rs` `LineRow::put` and `sample_into`).
pub(super) const LINE_LAYOUT: PolylineLayout = PolylineLayout {
    row_stride: LINE_STRIDE,
    pt_stride: LINE_PT_STRIDE,
    col_line: 0,
    col_run: 1,
    col_entry: 2,
    col_flags: 8,
    col_branch: 13,
    col_drawn_by: 14,
    col_first: 15,
    col_count: 16,
    pt_col_lane: 3,
    flag_blueprint: LINE_BLUEPRINT,
    flag_pair: LINE_PAIR,
    flag_stroke: LINE_STROKE,
    flag_unplaced: LINE_ROUND,
};

/// Rows and their place table. Each is handed over once.
#[wasm_bindgen]
pub struct PlacedLines(Table);

#[wasm_bindgen]
impl PlacedLines {
    /// `table::held` of the table, before it is taken.
    pub fn held(&self) -> usize {
        held(&self.0.places)
    }

    /// The packed rows, with points added where a place bends.
    pub fn take_polylines(&mut self) -> Vec<f64> {
        std::mem::take(&mut self.0.polylines)
    }

    /// A table row (`line_place_layout`) a point in packed order, or two with `riders`: Line view's, then Traffic's.
    pub fn take_places(&mut self) -> Vec<i16> {
        std::mem::take(&mut self.0.places)
    }
}

/// Where every line of packed `line_polylines` rows is drawn. `widths` holds a line's width, a slot in a bundle and a
/// line alone (CSS px) at zooms 15, 14 and 13 in turn, and `riders` each row's width in Traffic (line widths).
#[wasm_bindgen]
pub fn line_places(polylines: &[f64], widths: &[f64], riders: Option<Vec<f64>>) -> PlacedLines {
    let at = |z: usize| Widths { line_px: widths[3 * z], slot_px: widths[3 * z + 1], lone_px: widths[3 * z + 2] };
    PlacedLines(place_lines(polylines, LINE_LAYOUT, [at(0), at(1), at(2)], riders.as_deref()))
}
