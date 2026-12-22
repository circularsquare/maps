use super::{wasm_bindgen, TrackApi};
use crate::track::places::table::{SCALE, STRIDE};

#[wasm_bindgen]
impl TrackApi {
    pub fn line_place_layout() -> Vec<u32> {
        vec![STRIDE as u32, SCALE as u32]
    }
}
