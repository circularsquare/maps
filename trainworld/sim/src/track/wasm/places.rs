use super::polylines::{line_polylines_in, LINE_PT_STRIDE, LINE_STRIDE};
use super::{wasm_bindgen, TrackApi};

const STRIDE: usize = 22;
const SCALE: i16 = 1024;

fn constant_place() -> [i16; STRIDE] {
    let mut row = [0; STRIDE];
    for k in 0..7 {
        let share = (6 - k) as f64 / 6.0;
        row[2 * k] = (2.0 * share * SCALE as f64).round() as i16;
        row[2 * k + 1] = (share * SCALE as f64).round() as i16;
        row[14 + k] = row[2 * k + 1];
    }
    row[21] = (16 - 13) * SCALE;
    row
}

#[wasm_bindgen]
impl TrackApi {
    pub fn line_place_layout() -> Vec<u32> {
        vec![STRIDE as u32, SCALE as u32]
    }

    /// One row per point in packed travel order, including routed rows absorbed into pairs.
    pub fn line_places_of(&self, ids: &[u32]) -> Vec<i16> {
        let lines = line_polylines_in(self, ids);
        let first = 1 + lines[0] as usize * LINE_STRIDE;
        constant_place().repeat((lines.len() - first) / LINE_PT_STRIDE)
    }
}

#[cfg(test)]
#[path = "line_places_tests.rs"]
mod line_places_tests;
