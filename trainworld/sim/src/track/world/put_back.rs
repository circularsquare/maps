//! T-7859: a stop or waypoint clicked back to how it was before the click just made takes that click back, by its own
//! inverse, as an edit of its own: settled again as a new edit, the line would find its room on full track taken.

use super::*;
use std::collections::BTreeMap;

/// What a click changes on a line: the stops it takes off and adds, or the waypoint it takes out (its place in `vias`).
pub(crate) enum LineClick<'a> {
    Stops { off: &'a [u32], on: &'a [u32] },
    ViaOut(usize),
}

impl LineClick<'_> {
    /// Whether the click makes `then` of `now`.
    fn turns(&self, now: &LineData, then: &LineData) -> bool {
        let lacks = |stops: &[u32], other: &[u32]| -> Vec<u32> {
            let mut v: Vec<u32> = stops.iter().copied().filter(|s| !other.contains(s)).collect();
            v.sort_unstable();
            v.dedup();
            v
        };
        let same = |got: Vec<u32>, asked: &[u32]| {
            let mut asked = asked.to_vec();
            asked.sort_unstable();
            got == asked
        };
        match *self {
            LineClick::Stops { off, on } => same(lacks(&now.stops, &then.stops), off) && same(lacks(&then.stops, &now.stops), on),
            LineClick::ViaOut(k) => {
                let mut vias = now.circuit.vias().to_vec();
                k < vias.len() && {
                    vias.remove(k);
                    now.stops == then.stops && vias == then.circuit.vias()
                }
            }
        }
    }
}

/// What an inverse leaves of each line, piece and station it sets (the last op on it wins).
#[derive(Default)]
struct Left<'a> {
    lines: BTreeMap<u32, Option<&'a LineData>>,
    pieces: BTreeMap<u32, Option<&'a EdgeData>>,
    stations: BTreeMap<u32, bool>,
}

impl<'a> Left<'a> {
    fn read(&mut self, op: &'a Op) {
        match op {
            Op::Line { id, data } | Op::RestoreLine { id, data } | Op::CarryLine { id, data } => {
                self.lines.insert(*id, data.as_ref());
            }
            Op::Edge { id, data } => {
                self.pieces.insert(*id, data.as_ref());
            }
            Op::Station { node, data } => {
                self.stations.insert(*node, data.as_ref().is_some_and(|d| d.platform > 0));
            }
            Op::Batch(v) => v.iter().for_each(|o| self.read(o)),
            _ => {}
        }
    }
}

impl TrackWorld {
    /// What a line edit lays has changed (Auto-build crossovers): no edit made so far is taken back by a click, which lays
    /// what the setting now asks for.
    pub(crate) fn line_edits_changed(&mut self) {
        let undo = self.undo.iter_mut().map(|b| &mut b.step.1);
        undo.chain(self.redo.iter_mut().map(|r| &mut r.0.1)).for_each(|r| r.other_setting = true);
    }

    /// The inverse of the newest edit, where `click` on line `id` asks for just what that edit changed. None where the
    /// edit made or removed a station or track of the player's, changed another line's stops, or was worked out together
    /// with others (its rates are then not its own) or under another setting, and where the line did not run before it.
    pub(crate) fn click_undone(&self, id: u32, click: &LineClick) -> Option<Op> {
        let last = self.undo.last()?;
        let (inv, rates) = &last.step;
        let own_rates = match &self.owed {
            Some(o) => {
                o.later == 0 && matches!(o.from, OwedFrom::Click { first } | OwedFrom::Redo { first, .. } if first + 1 == self.undo.len())
            }
            None => !rates.unknown,
        };
        if last.again.is_some() || !own_rates || rates.other_setting {
            return None;
        }
        let net = &self.net;
        let mut left = Left::default();
        left.read(inv);
        let then = (*left.lines.get(&id)?)?;
        if then.path.is_empty() || !click.turns(&net.line_data(id)?, then) {
            return None;
        }
        let others_keep = left.lines.iter().all(|(&l, d)| l == id || net.line_ok(l) && d.is_some_and(|d| d.stops == net.line_stops(l)));
        let stations_stay = left.stations.iter().all(|(&n, &there)| there == net.is_station(n));
        // (a crossover cuts its host, so the halves come and go with it)
        let mut moved = left.pieces.iter().filter(|(&e, d)| net.edge_ok(e) != d.is_some()).peekable();
        let track_stays = moved.peek().is_none()
            || moved.any(|(&e, d)| d.map_or_else(|| net.edge_recs[e as usize].is_crossover(), |d| d.tracks.is_crossover()));
        (others_keep && stations_stay && track_stays).then(|| inv.clone())
    }
}
