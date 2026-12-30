//! T-5477: the runtime invariants (`track/invariants.rs`) for the clock worker: on for 8800 and dev builds, the lines an
//! edit touched after it, and an idle sweep a few lines at a time.

use super::*;
use crate::track::invariants::{self, Break};

#[wasm_bindgen]
impl TrackApi {
    /// Turns on the checks that cost an edit time (I3 placed rails, I4 preview against edit, I6 to I8); I0 is always noted, and I1
    /// and I2 run only when asked (`check_invariants_lines`).
    pub fn set_invariants(&mut self, on: bool) {
        invariants::set_on(on);
    }

    /// The breaks of lines `ids` (I1, I2) and those noted since the last call (I0, I3, I4, I6 to I8), as a JSON array of
    /// `{ inv, line, node, detail, name }`, or "" when there are none. Lines are not checked while edits owe their
    /// services (their runs are the ones from before the edits until then).
    pub fn check_invariants_lines(&self, ids: &[u32]) -> String {
        let (mut out, dropped) = invariants::take_noted();
        if dropped > 0 {
            out.push(Break { inv: "I0", line: invariants::NONE, node: invariants::NONE, detail: format!("{dropped} more breaks not kept") });
        }
        if !self.w.owes() {
            for &l in ids {
                out.extend(self.w.net.line_breaks(l));
            }
        }
        invariants::breaks_json(&out, |l| self.line_name(l))
    }

    /// `check_invariants_lines` for the lines the last edit changed (its own, those rebuilt and rerouted).
    pub fn check_invariants_edit(&self) -> String {
        let mut ids: Vec<u32> = self.last.as_ref().map_or(vec![], |r| r.dirty.lines.iter().chain(&r.dirty.service.rebuilt).copied().collect());
        ids.sort_unstable();
        ids.dedup();
        self.check_invariants_lines(&ids)
    }

    /// I8's breaks on every piece a station pushes tracks of, as `check_invariants_lines` gives them: once, as a game opens.
    pub fn check_invariants_pushes(&self) -> String {
        let mut pieces: Vec<u32> = self.w.net.spread_all().pieces.iter().copied().collect();
        pieces.sort_unstable();
        invariants::breaks_json(&self.w.net.push_end_breaks(pieces, true), |_| String::new())
    }

    /// The lines the invariants check (`Network::invariant_line`), for the idle sweep.
    pub fn invariant_lines(&self) -> Vec<u32> {
        let net = &self.w.net;
        (0..net.line_count() as u32).filter(|&l| net.invariant_line(l)).collect()
    }
}
