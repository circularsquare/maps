//! Several real networks as one save (docs/architecture.md "Real networks").

use super::saves::split_eras;
use super::*;

/// The networks added so far as one, at this build's save level; `add` reads one file at a time and lets it go.
#[wasm_bindgen]
#[derive(Default)]
pub struct NetworkJoin {
    net: Option<Network>,
}

#[wasm_bindgen]
impl NetworkJoin {
    #[wasm_bindgen(constructor)]
    pub fn new() -> NetworkJoin {
        NetworkJoin::default()
    }

    /// Add a save's track, of save level `level`. Gives the id of its first line, or throws why it can't be joined.
    pub fn add(&mut self, bytes: &[u8], level: u32) -> Result<u32, String> {
        // an older save is opened and saved again on its own, so its load's repairs are made before it is joined
        let part = if level < save::LEVEL {
            let mut a = TrackApi::new(0.0, 0.0, true);
            a.set_load_level(level);
            if !a.open_save(bytes) {
                return Err("its track doesn't open".into());
            }
            save::decode(split_eras(&a.save()).0)?
        } else {
            save::decode(split_eras(bytes).0)?
        };
        match &mut self.net {
            Some(net) => net.append(part),
            None => {
                self.net = Some(part);
                Ok(0)
            }
        }
    }

    /// The joined track, as a save holds it.
    pub fn bytes(&self) -> Vec<u8> {
        self.net.as_ref().map_or_else(Vec::new, save::encode)
    }
}
