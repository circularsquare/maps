//! T-7859: a stop or waypoint clicked back to how it was before the click just made takes that click back, by its own
//! inverse, as an edit of its own: settled again as a new edit, the line would find its room on full track taken.
//! T-7966: and a click undone before its train work is worked out leaves the owed run, which then has one click fewer.

use super::*;
use super::ops::sets_rates;
use super::reroute::Apply;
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
                let mut without = now.circuit.clone();
                without.remove_via(k).is_some() && now.stops == then.stops && without.all_vias().eq(then.circuit.all_vias())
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
                o.clicks == 1 && matches!(o.from, OwedFrom::Click { first } | OwedFrom::Redo { first, .. } if first + 1 == self.undo.len())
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

    /// Whether the newest edit is the newest click of the owed run `o`, and can leave it. One whose inverse sets a line's
    /// service can't (T-6567: restoring it needs the whole undo to put its rates back).
    pub(super) fn takes_back(&self, o: &Owed) -> bool {
        matches!(o.from, OwedFrom::Click { first } if o.clicks > 0 && self.undo.len() == first + o.clicks as usize)
            && self.undo.last().is_some_and(|b| !sets_rates(&self.net, &b.step.0))
    }

    /// T-6460, T-7966: takes the newest click out of the owed run, without running services or buying trains. Train work
    /// begun begins again without it, and with no click left puts the rates back and settles nothing. None where it can't
    /// (`takes_back`, `owed_rejoins`). `to_redo`: it goes on the redo history.
    pub fn take_back_local(&mut self, to_redo: bool) -> Option<EditResult> {
        if !self.takes_back(self.owed.as_ref()?) || !self.owed_rejoins() {
            return None;
        }
        let (again, mut t, der) = self.apply_and_derive_raw(self.undo.last()?.step.0.clone(), true).ok()?;
        t.cuts.clear();
        let (_, back) = self.undo.pop()?.step;
        self.impact.clear();
        let dirty = Dirty { edges: der.edges.clone(), nodes: der.nodes.clone(), crossings: der.crossings.clone(), ..Default::default() };
        let trains = self.trains_read(&t, &der);
        let o = self.owed.as_mut()?;
        o.clicks -= 1;
        if o.clicks == 0 && o.part.is_none() {
            self.owed = None;
        } else {
            o.join(t, der, trains);
            o.reset_stops();
        }
        if to_redo {
            self.redo.push(((again, back), self.undo.len(), vec![]));
        }
        Some(EditResult::unpriced(dirty))
    }

    /// T-7966: the redo of a click undone before its train work was worked out is the click again, its train work owed.
    /// None where the redo goes another way (nothing changed).
    pub fn redo_click(&mut self) -> Option<Result<EditResult, Vec<Issue>>> {
        let last = self.redo.last()?;
        if !last.0.1.unknown || last.1 != self.undo.len() || !last.2.is_empty() || !self.owed_rejoins() {
            return None;
        }
        let entry = self.redo.pop()?;
        match self.commit_local_with(entry.0.0.clone(), Apply::Restore, true) {
            Ok(Local::Answered(r)) => {
                self.undo.last_mut()?.step.1.other_setting = entry.0.1.other_setting;
                Some(Ok(r))
            }
            Ok(Local::Whole) => {
                self.redo.push(entry);
                None
            }
            Err(e) => {
                self.redo.push(entry);
                Some(Err(e))
            }
        }
    }

    /// `put_back_run` for the run's begun work, which keeps the lines put back until it begins again.
    pub(super) fn put_back_part(&mut self, p: &mut Part, o: &Owed) {
        let put = self.put_back_run(&o.snap, &o.set_rates);
        p.begun.put.extend(put);
        p.begun.put.sort_unstable();
        p.begun.put.dedup();
    }

    /// T-4442: owed train work begun again after its settle set rates (`Part::stage`): every line's rates, trains,
    /// what the settle kept and departures as they were before the run (`snap`), the weekends settled on their own or
    /// not as then, and no weekend service if there was none, so the work begun again starts
    /// where one piece for every click owed would. The lines put back, which the rebuild reschedules (as an undo's).
    fn put_back_run(&mut self, snap: &RunSnap, set_rates: &[(u32, [f32; SLOTS], LineAsk)]) -> Vec<u32> {
        self.first = None;
        let mut set = Vec::new();
        for l in 0..self.net.line_count() {
            let id = l as u32;
            if !self.net.line_ok(id) || !snap.line_ok(id) {
                continue;
            }
            let sr = set_rates.iter().find(|e| e.0 == id);
            if sr.is_none() && snap.same_rates(self, l) {
                continue;
            }
            let Some(mut want) = snap.line_rates_of(id) else { continue };
            if let Some((_, tph, ask)) = sr {
                (want.tph, want.ask) = (*tph, ask.clone());
            }
            if self.line_rates_of(id).as_ref() != Some(&want) {
                set.push((id, want));
            }
        }
        let lines = self.put_rates(&set);
        self.net.rest_solved = snap.tables.rest_solved;
        self.put_phases(&set);
        if snap.rest_none {
            self.svc_rest = None;
        }
        self.svc.note_changed(&lines);
        lines
    }
}
