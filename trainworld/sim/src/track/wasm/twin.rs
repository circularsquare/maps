//! T-3333: a rail line run on both pairs of quad track (`track/twin.rs`): the switch, and what the
//! app asks to show one line for the two.

use super::*;
use crate::track::twin::{double, rescale_shares, Twin};

#[wasm_bindgen]
impl TrackApi {
    /// Switch line `line`'s trains onto both pairs of quad track (or every parallel track when `shares_on`),
    /// or back onto one. On: the switch is stored, and where the line can run on multiple tracks its hidden
    /// twin / share slots are made in the same edit, the line keeping one share's trains; off: the shares go
    /// and the line takes the whole line's back. One undoable edit.
    pub fn set_line_pairs(&mut self, line: u32, on: bool) -> u32 {
        let net = &self.w.net;
        let Some(mut d) = net.line_data(line).filter(|d| d.bus.is_none() && d.ferry.is_none() && !net.is_twin(line) && (!on || net.daily_of(line as usize).is_none())) else {
            return self.refuse(Issue::NoSuchLine { line });
        };
        if net.shares_on {
            let n = net.line_share_n(line);
            match (n > 0, on) {
                (true, true) | (false, false) => return 0,
                (true, false) => {
                    if n > 1 {
                        rescale_shares(&mut d, n, 1);
                    }
                    d.twin = Twin::None;
                    return self.run_line_turnbacks(line, d, Some(Op::LineShares { id: line, shares: 0 }));
                }
                (false, true) => {
                    d.twin = Twin::Parent { split: false };
                    return self.run_line_turnbacks(line, d, Some(Op::LineShares { id: line, shares: 1 }));
                }
            }
        }
        match (d.twin, on) {
            (Twin::Parent { .. }, true) | (Twin::None, false) => return 0,
            (Twin::Parent { split }, false) => {
                if split {
                    double(&mut d);
                }
                d.twin = Twin::None;
            }
            _ => d.twin = Twin::Parent { split: false },
        }
        self.run_line_turnbacks(line, d, None)
    }

    /// 0 the switch off, 1 the line runs on multiple tracks, 2 the switch is on and it runs on one track
    /// for now (`line_pairs_why`).
    pub fn line_pairs(&self, line: u32) -> u32 {
        if self.w.net.shares_on {
            return match self.w.net.line_share_n(line) {
                0 => 0,
                1 => 2,
                _ => 1,
            };
        }
        match self.w.net.line_twin_of(line) {
            Twin::Parent { split: true } => 1,
            Twin::Parent { split: false } => 2,
            _ => 0,
        }
    }

    /// Whether line `line` could run on multiple tracks now (the app offers the switch only then, or while
    /// it is on).
    pub fn line_pairs_ok(&self, line: u32) -> bool {
        let net = &self.w.net;
        if net.shares_on {
            return !net.is_twin(line)
                && net.daily_of(line as usize).is_none()
                && (net.line_share_n(line) > 1 || !net.share_plan(line).routes.is_empty());
        }
        !net.is_twin(line) && net.daily_of(line as usize).is_none() && (net.line_twin_of(line) == (Twin::Parent { split: true }) || net.twin_plan(line).is_ok())
    }

    /// Why line `line`, its switch on, runs on one pair: `[kind, index]` (`twin::Why::code`: 1 stop
    /// `index` has no station beside it on another track, 2 no track joins the stations beside stops
    /// `index` and `index + 1`, 3 its route there turns back elsewhere or has no way back, 4 the
    /// track or stations beside are not built, 5 not a rail line); empty when it runs on both or the
    /// switch is off.
    pub fn line_pairs_why(&self, line: u32) -> Vec<f64> {
        self.w.net.twin_why(line).map_or(vec![], |w| w.code().to_vec())
    }

    /// The hidden twin of line `line` (a line run on both pairs), else -1.
    pub fn line_twin(&self, line: u32) -> i32 {
        self.w.net.twin_line(line).map_or(-1, |t| t as i32)
    }

    /// Line `line`'s settled trains and its trains an hour at high, medium and low demand (`lines_info`'s
    /// columns), the line and its hidden twin added up: the whole line as its panel shows it (T-5001). Six
    /// numbers, empty for no line.
    pub fn line_totals(&self, line: u32) -> Vec<f64> {
        let n = &self.w.net;
        if !n.line_ok(line) {
            return vec![];
        }
        let mut out = vec![0.0; 6];
        for l in n.line_shares(line) {
            for (k, t) in self.line_trains_now(l as usize).into_iter().enumerate() {
                out[k] += t as f64;
            }
            for (k, t) in self.line_tph_now(l as usize).into_iter().enumerate() {
                out[3 + k] += t as f64;
            }
        }
        out
    }

    /// The line a hidden twin or derived share runs for, else -1.
    pub fn line_twin_of(&self, line: u32) -> i32 {
        if self.w.net.line_ok(line) && self.w.net.is_twin(line) {
            self.w.net.line_parent(line) as i32
        } else {
            -1
        }
    }
}

impl TrackApi {
    /// Line `i`'s trains at each level as the service runs them, else as set (`lines_info`'s).
    /// Where the line's hours mix a slot or move a row out of its default slot, each row reads
    /// its own allocated trains rather than the mixed slot's max (`line_rows_of`).
    pub(super) fn line_trains_now(&self, i: usize) -> [u32; 3] {
        let n = &self.w.net;
        match self.w.svc.lines.get(i).filter(|s| s.ok) {
            Some(s) => std::array::from_fn(|r| {
                let slot = n.row_slot(i, r);
                match n.line_trains[i] {
                    Some(t) if n.mixed(i, slot).is_some() || n.place(i, slot) != r => t[r],
                    _ => s.trains[slot],
                }
            }),
            None => n.line_trains[i].unwrap_or([0; 3]),
        }
    }

    /// Line `i`'s weekday trains an hour at high, medium and low (`lines_info`, `line_totals`).
    /// Where the line's hours mix slots, each row reads its own rate across the slots it covers
    /// (`Network::place_tph`, as `line_rows_of`).
    pub(super) fn line_tph_now(&self, i: usize) -> [f32; 3] {
        let n = &self.w.net;
        if n.mix(i).is_none() {
            return n.rows_of(n.line_tph[i]);
        }
        let svc = self.w.svc.lines.get(i).filter(|s| s.ok);
        std::array::from_fn(|r| {
            let mut best = f32::INFINITY;
            for s in n.slots().filter(|&s| n.place_in(i, s, r)) {
                let trip = svc.map_or(0.0, |ls| ls.round_trip[s]);
                best = best.min(n.place_tph(i, s, r, n.line_tph[i][s], trip));
            }
            if best.is_finite() { best } else { 0.0 }
        })
    }
}
