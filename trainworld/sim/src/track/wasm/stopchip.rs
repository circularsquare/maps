//! The stop list's track chip (T-3962, notes/T-3444-design/04-stops.md "The track chip in the stop list"): which
//! station each run of a line stops at where the two differ or a run could stop at another, and the edit that picks one.

use super::*;

#[wasm_bindgen]
impl TrackApi {
    /// Rail line `id`'s stops the chip shows (`Network::stop_ways`), each as: stop index, run 0's heading through it
    /// (radians, world frame), the station run 0 and run 1 stop at (-1: it passes), then per run a count and the
    /// stations it could stop at. Empty for none, and for a bus or ferry line.
    pub fn line_stop_picks(&self, id: u32) -> Vec<f64> {
        let n = &self.w.net;
        if !n.line_ok(id) || n.is_bus(id) || n.line_ferry.get(id as usize).is_some_and(|f| f.is_some()) {
            return vec![];
        }
        let mut out = vec![];
        for w in n.stop_ways(id) {
            let st = |m: u32| if m == u32::MAX { -1.0 } else { m as f64 };
            out.extend([w.index as f64, w.heading, st(w.at[0]), st(w.at[1])]);
            for c in &w.choices {
                out.push(c.len() as f64);
                out.extend(c.iter().map(|&m| m as f64));
            }
        }
        out
    }

    /// Line `id`'s stop at station `stop`, for its run heading `heading` (radians, world frame), to stop at station
    /// `at`: its own platform, or one beside serving that way. One undoable edit; 0 done, 1 so already, otherwise
    /// refused.
    pub fn set_stop_pick(&mut self, id: u32, stop: u32, heading: f64, at: u32) -> u32 {
        let Some(mut d) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        if d.bus.is_some() || d.ferry.is_some() || !d.stops.contains(&stop) || !self.w.net.serves_heading(at, heading) {
            return self.refuse(Issue::LinePath { line: id });
        }
        // T-5416 §1.6: set the stop's `node` (keeping `serves`) and `pin = Pinned` in the run matching `heading`.
        let ways = self.w.net.stop_ways(id);
        let run_idx = ways
            .iter()
            .find(|w| d.stops.get(w.index) == Some(&stop))
            .map(|w| if (w.heading - heading).cos() >= 0.0 { 0usize } else { 1usize })
            .unwrap_or(1);
        if d.circuit.runs()[run_idx].iter().any(|rs| rs.serves == stop && rs.node == at) {
            return 1;
        }
        let at_stop: Vec<usize> = (0..d.circuit.runs()[run_idx].len()).filter(|&i| d.circuit.runs()[run_idx][i].serves == stop).collect();
        for &i in &at_stop {
            d.circuit.change_stop(run_idx, i, |rs| *rs = crate::track::runs::RunStop {
                node: at,
                side: crate::track::runs::EXACT_ONLY,
                place: None,
                pin: crate::track::runs::Pin::Pinned,
                ..*rs
            });
        }
        if at_stop.is_empty() && !crate::track::runs::exact_closed(&d.circuit.runs()[0]) {
            // where the stop comes in the run's own order: run 1 goes through the stops the other way
            let k = d.stops.iter().position(|&x| x == stop).unwrap_or(0);
            let rank = |st: u32| d.stops.iter().position(|&x| x == st);
            let run = &d.circuit.runs()[run_idx];
            let pos = run.iter().position(|rs| rank(rs.serves).is_some_and(|i| if run_idx == 0 { i > k } else { i < k })).unwrap_or(run.len());
            d.circuit.update_runs(&self.w.net, |runs| {
                runs[run_idx].insert(pos, crate::track::runs::RunStop {
                    node: at,
                    side: crate::track::runs::EXACT_ONLY,
                    place: None,
                    pin: crate::track::runs::Pin::Pinned,
                    one: false,
                    serves: stop,
                });
                for rs in &mut runs[1 - run_idx] {
                    if rs.serves == stop {
                        rs.one = false;
                    }
                }
            });
        }
        self.commit_line_edit(id, d, crossovers::EditKind::Add, false)
    }
}
