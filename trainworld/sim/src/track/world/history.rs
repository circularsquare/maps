use super::*;

impl Owed {
    fn reset_stops(&mut self) {
        self.stored_stops.clear();
        self.stored_stops.resize_with(self.t.lines.len(), Default::default);
    }

    fn line_index(&self, line: u32) -> Option<usize> {
        self.t.lines.binary_search(&line).ok()
    }
}

fn construction_charge(rise: f64) -> f64 {
    if rise > EditResult::CHARGE_EPSILON { rise } else { 0.0 }
}

impl EditResult {
    fn unpriced(dirty: Dirty) -> Self {
        Self { dirty, cost_before: 0.0, cost_after: 0.0, built_before: 0.0, built_after: 0.0, rise: 0.0, charge: 0.0 }
    }

    // Re-summing the same shapes can differ by a thousandth of a dollar.
    pub(crate) const CHARGE_EPSILON: f64 = 1e-9;

    pub(crate) fn replacement_charge(&self, moved: f64) -> f64 {
        construction_charge(self.rise + moved)
    }
}

/// Incremental cost reader for `TrackWorld::commit_edit` (`wasm/kept.rs`).
pub(crate) trait CostReader {
    fn before(&mut self, w: &mut TrackWorld);
    /// Note `dirty`, refresh on `w`, and return `(cost_before, built_before, cost_after, built_after, built_rise)`.
    fn after(&mut self, w: &mut TrackWorld, dirty: &Dirty) -> (f64, f64, f64, f64, f64);
    /// Note records touched when rolling back an edit refused for money.
    fn rollback(&mut self, dirty: &Dirty);
}

enum Pricing<'a> {
    None,
    Whole,
    Bill(&'a mut net::ConstructionBill),
    Reader(&'a mut dyn CostReader),
}

/// How `TrackWorld::commit_edit` updates the undo/redo stacks and checks capacity/extra charges.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HistoryMode {
    /// Push onto undo and clear redo.
    Recorded,
    /// Clear both undo and redo (a constructed / final edit, SPEC 6.4).
    Final,
    /// Off-history follow-up: never clears redo, charges only the increase in `extra`,
    /// and with `with_edit` attaches to the preceding edit when history is non-empty.
    Off { with_edit: bool },
    /// `Recorded`, for the newest entry's own inverse (`click_undone`): the rates that entry moved come back too.
    PutBack,
}

/// How an op goes onto the network (`TrackWorld::apply_checked`).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Apply {
    /// a real edit: refused for the problems it adds, the lines it touches routed again, those broken before mended
    Edit,
    /// an edit's inverse made as an edit: checked as one, but mending no line, as its undo and the hover before it
    PutBack,
    /// an undo, a redo or a rollback: neither checked nor routed
    Restore,
    /// `Edit`, rolled back by the caller (`dry_apply`), mending only where `mend` (T-5417: hover previews skip routing
    /// every broken line)
    Trial { mend: bool },
}

/// Kept-trial rollback stack for planners that apply accepted ops one after another so later
/// tries see what will be built with them. The caller must call `TrackWorld::roll_back_kept`
/// before reading the network or returning.
#[derive(Default)]
pub(crate) struct KeptTrial {
    inverses: Vec<Op>,
    saved_flags: Option<Vec<bool>>,
}

impl TrackWorld {

    pub fn can_undo(&self) -> bool {
        // T-4260: not counting the steps an undo drops (`drop_done_steps`), which would leave the button on for nothing
        self.undo.iter().any(|b| b.again.is_none() && !pairs_as_set(&self.net, &b.step.0))
    }
    pub fn can_redo(&self) -> bool {
        !self.redo.is_empty()
    }
    #[cfg(feature = "track-api")]
    pub(crate) fn clear_redo(&mut self) {
        self.redo.clear();
    }
    /// T-1073: whether the edit an undo (or redo) would apply changes only train counts or headways.
    pub fn step_is_service(&self, redo: bool) -> bool {
        fn only_counts(op: &Op) -> bool {
            match op {
                Op::TrainCounts { .. } | Op::AutoTrains { .. } | Op::Weekend { .. } | Op::Rows { .. } | Op::Extra { .. } | Op::Hours { .. } | Op::Nudge(_) | Op::MoveTrain { .. } | Op::AutoSpace { .. } | Op::DailySchedule { .. } => true,
                Op::Batch(ops) => !ops.is_empty() && ops.iter().all(only_counts),
                _ => false,
            }
        }
        if redo {
            self.redo.last().is_some_and(|s| only_counts(&s.0 .0))
        } else {
            // past the steps an undo drops (`drop_done_steps`)
            self.undo.iter().rev().filter(|b| b.again.is_none()).find(|b| !pairs_as_set(&self.net, &b.step.0)).is_some_and(|b| only_counts(&b.step.0))
        }
    }

    /// Apply, validate, recompute. On problems nothing changes and the problems come back.
    pub fn apply(&mut self, op: Op) -> Result<EditResult, Vec<Issue>> {
        debug_assert!(!self.net.cycle_lenient, "an edit while a load judges cycles leniently");
        let (r, inv) = self.commit_recorded(op, None, Apply::Edit, Pricing::Whole)?;
        self.undo.push(Back { step: inv, again: None });
        self.redo.clear();
        Ok(r)
    }

    /// The departures as placed (phases and splits, weekdays and weekends), to put back where an
    /// edit is rolled back (T-1925).
    fn phases(&self) -> [Vec<[f32; SLOTS]>; 4] {
        let n = &self.net;
        [n.line_phase.clone(), n.line_split.clone(), n.line_phase_rest.clone(), n.line_split_rest.clone()]
    }
    fn set_phases(&mut self, p: [Vec<[f32; SLOTS]>; 4]) {
        let n = &mut self.net;
        [n.line_phase, n.line_split, n.line_phase_rest, n.line_split_rest] = p;
    }

    /// Apply an edit, charge its construction price (`price` if given, else the built-value rise)
    /// plus `extra` on the edited network, and update undo/redo per `mode`. Refused with nothing
    /// changed if the total exceeds `cash` (a zero charge is never refused for money).
    pub(crate) fn commit_edit(
        &mut self,
        op: Op,
        mode: HistoryMode,
        cash: f64,
        extra: &dyn Fn(&TrackWorld) -> f64,
        price: Option<&dyn Fn(&TrackWorld, &EditResult) -> f64>,
        mut reader: Option<&mut dyn CostReader>,
    ) -> Result<(EditResult, f64), ChargeError> {
        #[cfg(test)]
        let _ce = crate::track::scans::scope("commit_edit");
        let again = matches!(mode, HistoryMode::Off { with_edit: true }).then(|| op.clone());
        self.settle_owed_here();
        let phases = self.phases();
        self.counts_lowered = false;
        // Automatic follow-ups belong to the line edit and pay only for the trains they add.
        let prior = matches!(mode, HistoryMode::Off { .. }).then(|| extra(self));
        let pricing = match reader.as_deref_mut() {
            Some(r) => Pricing::Reader(r),
            None => Pricing::Whole,
        };
        let back = matches!(mode, HistoryMode::PutBack).then(|| self.undo.last().map(|b| b.step.1.clone())).flatten();
        let how = if back.is_some() { Apply::PutBack } else { Apply::Edit };
        let (mut r, inv) = self.commit_recorded(op, back.as_ref(), how, pricing).map_err(ChargeError::Issues)?;
        if let Some(p) = price { r.charge = p(self, &r); }
        #[cfg(test)]
        let mut t_extra = crate::track::scans::start();
        let x = extra(self);
        #[cfg(test)]
        crate::track::scans::lap(&mut t_extra, "tw.extra");
        let x = prior.map_or(x, |x0| (x - x0).max(0.0));
        let need = r.charge + x;
        if need > 1e-9 && need > cash + 1e-6 {
            let restored = self.restore(inv);
            self.set_phases(phases);
            self.counts_lowered = false;
            if let (Some(reader), Ok((rr, _))) = (reader, restored) {
                reader.rollback(&rr.dirty);
            }
            return Err(ChargeError::Money { need, have: cash });
        }
        match mode {
            HistoryMode::Recorded | HistoryMode::PutBack => {
                self.undo.push(Back { step: inv, again: None });
                self.redo.clear();
            }
            HistoryMode::Final => {
                self.undo.clear();
                self.redo.clear();
            }
            HistoryMode::Off { with_edit } => {
                if with_edit && (!self.undo.is_empty() || !self.redo.is_empty()) {
                    self.undo.push(Back { step: inv, again });
                }
            }
        }
        Ok((r, x))
    }

    /// Undo (or redo) and pay `extra` as `apply_paid` does: undoing a line's removal can need
    /// trains again. Nothing changes if it is refused.
    pub fn step_paid(&mut self, redo: bool, cash: f64, extra: &dyn Fn(&TrackWorld) -> f64) -> Option<Result<(EditResult, f64), ChargeError>> {
        self.settle_owed_here();
        let phases = self.phases();
        Some(match self.step(redo)? {
            Ok(mut r) => {
                // what an undo or redo restores was paid for or removed before: only the trains
                // it needs are charged, never the track (a removed built stretch comes back free)
                let need = extra(self);
                if need > 1e-9 && need > cash + 1e-6 {
                    // the step the other way takes it back as exactly
                    let _ = self.step(!redo);
                    self.set_phases(phases);
                    Err(ChargeError::Money { need, have: cash })
                } else {
                    r.charge = 0.0;
                    Ok((r, need))
                }
            }
            Err(e) => Err(ChargeError::Issues(e)),
        })
    }

    /// One undo (or redo). T-3646: the edits off the history made since the step's edit (above it on
    /// the undo stack) are taken back exactly first, so the step finds the state it left and puts back
    /// exactly what it moved. An undo then makes them again (T-3528: an undo takes back the player's
    /// edit, not the game's), but for those setting a line the undone edit set, or all where that
    /// edit changed more than lines, as they were made for the edit's state; its redo takes back the
    /// ones made since and makes them all again after the edit, on the state they were made on.
    /// The result covers all of it. On problems nothing changes.
    fn step(&mut self, redo: bool) -> Option<Result<EditResult, Vec<Issue>>> {
        self.settle_owed_here();
        if !redo {
            self.drop_done_steps();
        }
        let base = if redo { self.redo.last()?.1 } else { self.undo.iter().rposition(|b| b.again.is_none())? + 1 };
        let mut all: Option<EditResult> = None;
        let mut again = vec![];
        while self.undo.len() > base {
            let Some(b) = self.undo.pop() else { break };
            let Some(op) = b.again.clone() else { self.undo.push(b); break };
            match self.restore(b.step.clone()) {
                Ok((r, _)) => {
                    merge_results(&mut all, r);
                    again.push(op);
                }
                Err(e) => {
                    self.undo.push(b);
                    self.make_again(&mut all, again);
                    return Some(Err(e));
                }
            }
        }
        again.reverse();
        let (step, after) = if redo { self.redo.pop().map(|s| (s.0, s.2))? } else { (self.undo.pop()?.step, vec![]) };
        match self.restore(step.clone()) {
            Ok((r, inv)) => {
                merge_results(&mut all, r);
                if redo {
                    self.undo.push(Back { step: inv, again: None });
                    self.make_again(&mut all, after);
                } else {
                    if step.1.unknown && step.1.run != 0 {
                        self.note_run_undo(step.1.run, &inv.1.lines);
                    }
                    let set = op_lines(&step.0);
                    let keep = again.iter().filter_map(|op| {
                        let set = set.as_ref()?;
                        let untouched = |lines: &[u32]| lines.iter().all(|l| !set.contains(l));
                        // A load round can span unrelated lines. Keep non-service edits indivisible.
                        let lines = op_lines(op)?;
                        if untouched(&lines) { return Some(op.clone()); }
                        let Op::Batch(batch) = op else { return None };
                        let rest: Vec<_> = batch.iter().filter(|o| op_lines(o).is_some_and(|l| untouched(&l))).cloned().collect();
                        (!rest.is_empty()).then_some(Op::Batch(rest))
                    }).collect();
                    self.redo.push((inv, self.undo.len(), again));
                    self.make_again(&mut all, keep);
                }
                Some(Ok(all.expect("a step's result")))
            }
            Err(e) => {
                if redo { self.redo.push((step, base, after)) } else { self.undo.push(Back { step, again: None }) }
                self.make_again(&mut all, again);
                Some(Err(e))
            }
        }
    }

    /// T-4048: undo steps that would change nothing are dropped, so an undo takes the edit before them: a passage
    /// removed and then paid for again (`link_stations`, off the history) leaves its removal's undo nothing to do.
    /// Only links and separated pairs change off the history that way, and only by adding a link, which no redo
    /// step puts back, so the redo stack needs no such care.
    fn drop_done_steps(&mut self) {
        while let Some(i) = self.undo.iter().rposition(|b| b.again.is_none()) {
            if !pairs_as_set(&self.net, &self.undo[i].step.0) {
                return;
            }
            self.undo.remove(i);
            for r in &mut self.redo {
                if r.1 > i {
                    r.1 -= 1;
                }
            }
        }
    }

    /// Edits off the history made again in order, each kept on the undo stack.
    fn make_again(&mut self, all: &mut Option<EditResult>, again: Vec<Op>) {
        for mut op in again {
            // T-3655: a count edit's rates as they stand here, not as on the state it was first made
            // on, or a line would start from the other state's rate
            let net = &self.net;
            let fresh = |o: &mut Op| if let Op::TrainCounts { id, tph, .. } = o { if net.line_ok(*id) { *tph = net.rows_of(net.line_tph[*id as usize]); } };
            match &mut op { Op::Batch(v) => v.iter_mut().for_each(fresh), o => fresh(o) }
            if let Ok((r, inv)) = self.commit_recorded(op.clone(), None, Apply::Edit, Pricing::None) {
                merge_results(all, r);
                self.undo.push(Back { step: inv, again: Some(op) });
            }
        }
    }

    /// What an edit would do to the track, without doing it: applied, measured and rolled back. The
    /// drawing tool's preview, with every check a real edit gets (crossings, ports, platforms). The
    /// services are left as they are (T-1779: rebuilding a long line's took 0.4-0.8 s each way on a
    /// shared real network), so the result's `dirty` has no lines, resources or service.
    pub fn trial(&mut self, op: Op) -> Result<EditResult, Vec<Issue>> {
        self.trial_light(op, |_| ()).map(|(r, ())| r)
    }

    /// `trial_with` without the services (as `trial`): for a planner that tries many edits, on
    /// track that lines run on (T-3059).
    pub fn trial_light<T>(&mut self, op: Op, inspect: impl FnOnce(&TrackWorld) -> T) -> Result<(EditResult, T), Vec<Issue>> {
        #[cfg(test)]
        let _trial = crate::track::scans::scope("tw.trial");
        let can_partial = !has_other_cost_op(&self.net, &op) && !op_moves_linked_station(&self.net, &op);
        let mut longer = vec![];
        longer_stations(&self.net, &op, &mut longer);
        let held = self.held_spreads(&op);
        let mp_before = self.move_plan_before(&op);
        let flags = self.net.line_broken.clone();
        let (inv, t, der, _) = self.apply_checked(op, Apply::Trial { mend: false })?;
        let crossings = flat_crossings_of(&self.net, mp_before.as_ref(), &t.cuts);
        let use_partial = can_partial && t.stations.iter().all(|n| longer.contains(n));
        let (edges, nodes) = if use_partial {
            self.trial_cost_scope(&t, &der, &inv, &longer)
        } else {
            (vec![], vec![])
        };
        let (cost_after, built_after) = if use_partial {
            self.net.partial_cost(&edges, &nodes)
        } else {
            self.net.total_and_built_cost()
        };
        let refund = self.held_refund(&held, mp_before.as_ref(), der.refresh_delta, None);
        let mp_add = mp_before.as_ref().map_or(0.0, |b| self.move_plan_adjust(b, &crossings));
        let value = inspect(self);
        self.roll_back([inv], &flags);
        let (cost_before, built_before) = if use_partial {
            self.net.partial_cost(&edges, &nodes)
        } else {
            self.net.total_and_built_cost()
        };
        let rise = built_after - built_before + refund + mp_add;
        let charge = construction_charge(rise);
        let dirty = Dirty { edges: der.edges, nodes: der.nodes, crossings: der.crossings, ..Default::default() };
        Ok((EditResult { dirty, cost_before, cost_after, built_before, built_after, rise, charge }, value))
    }

    /// What the player would pay for the blueprint `op` lays: the network's cost rise minus its constructed part's,
    /// which can fall where track is cut and is not paid back. Read by `reader` as a commit is priced, then rolled back;
    /// unlike `trial` it takes no whole sum beside a station.
    #[cfg(feature = "track-api")]
    pub(crate) fn trial_cost(&mut self, op: Op, reader: &mut dyn CostReader) -> Result<f64, Vec<Issue>> {
        let flags = self.net.line_broken.clone();
        reader.before(self);
        let (inv, _, der, _) = self.apply_checked(op, Apply::Trial { mend: false })?;
        let dirty = Dirty { edges: der.edges, nodes: der.nodes, crossings: der.crossings, ..Default::default() };
        let (cost_before, _, cost_after, _, built_rise) = reader.after(self, &dirty);
        self.roll_back([inv], &flags);
        reader.rollback(&dirty);
        // a rollback is only noted: reading again brings the reader's figures back to the network's
        reader.before(self);
        Ok(cost_after - cost_before - built_rise)
    }

    fn trial_cost_scope(&self, t: &super::net::Touch, der: &super::net::Derived, inv: &Op, longer: &[u32]) -> (Vec<u32>, Vec<u32>) {
        let mut edges: Vec<u32> = t.edges.iter().chain(&der.edges).chain(&t.spread_edges).copied().collect();
        edges.sort_unstable();
        edges.dedup();
        let mut nodes: Vec<u32> = t.nodes.iter().chain(&der.nodes).copied().collect();
        let mut scope: Vec<u32> = edges.clone();
        for &n in &nodes {
            if self.net.node_ok(n) {
                scope.extend(self.net.node_ports[n as usize].ends().iter().map(|&c| c >> 1));
            }
        }
        for &e in &edges {
            if self.net.edge_ok(e) {
                nodes.push(self.net.edge_a[e as usize]);
                nodes.push(self.net.edge_b[e as usize]);
            }
        }
        nodes.extend(self.net.anchors_touching(&scope));
        for &n in longer {
            let cover: Vec<u32> = self.net.platform_cover(n).into_iter().map(|c| c.piece).collect();
            crate::track::loops::beside_nodes(&self.net, &[n], &cover, &mut nodes);
        }
        let mut spread_owners = std::collections::BTreeSet::new();
        collect_spread_nodes(inv, &mut spread_owners);
        if !edges.is_empty() {
            spread_owners.extend(self.net.spread_all().owners_on(&edges));
            for m in self.net.stations_near(&edges) {
                if self.net.station_planned(m) {
                    spread_owners.insert(m);
                }
            }
        }
        for &n in &nodes {
            if self.net.node_ok(n) && self.net.station_faced(n) {
                spread_owners.insert(self.net.spread_node(n));
            }
        }
        for owner in spread_owners {
            if !self.net.node_ok(owner) {
                continue;
            }
            let sn = self.net.spread_node(owner);
            nodes.push(owner);
            nodes.push(sn);
            let (_, members) = self.net.stored_spread_group(sn);
            for m in members {
                nodes.push(m);
                nodes.push(self.net.spread_node(m));
                if self.net.station_planned(m) {
                    nodes.extend(self.net.held_members(m, None).0);
                }
            }
        }
        nodes.sort_unstable();
        nodes.dedup();
        (edges, nodes)
    }

    /// Apply `op` as a checked trial without touching history or services, returning its inverse and impact rows.
    /// The caller saves `net.line_broken` before the trial and passes it to `roll_back`.
    pub(crate) fn dry_apply(&mut self, op: Op, mend: bool) -> Result<(Op, Vec<LineImpact>), Vec<Issue>> {
        #[cfg(test)]
        let _dry = crate::track::scans::scope("tw.dry");
        self.apply_checked(op, Apply::Trial { mend }).map(|(inv, _, _, rows)| (inv, rows))
    }

    /// Apply `op` on top of what `stack` has kept (mend off); keep on accept, or roll back that
    /// one apply when `check` returns issues. The caller must call `roll_back_kept` before reading
    /// the network or returning.
    pub(crate) fn keep_trial(
        &mut self,
        stack: &mut KeptTrial,
        op: Op,
        check: impl FnOnce(&TrackWorld) -> Vec<Issue>,
    ) -> Result<(), Vec<Issue>> {
        let flags = self.net.line_broken.clone();
        let (inv, _) = self.dry_apply(op, false)?;
        let issues = check(self);
        if !issues.is_empty() {
            self.roll_back([inv], &flags);
            return Err(issues);
        }
        if stack.saved_flags.is_none() {
            stack.saved_flags = Some(flags);
        }
        stack.inverses.push(inv);
        Ok(())
    }

    /// Roll back everything `stack` kept, in reverse, once, restoring `line_broken`. Does nothing
    /// when nothing was kept.
    pub(crate) fn roll_back_kept(&mut self, stack: KeptTrial) {
        if let Some(flags) = stack.saved_flags {
            self.roll_back(stack.inverses.into_iter().rev(), &flags);
        }
    }

    /// Validate `op` against all track rules without pricing the whole network before and after,
    /// then roll back (for fast hover previews that ignore cost).
    pub fn trial_check<T>(&mut self, op: Op, inspect: impl FnOnce(&TrackWorld) -> T) -> Result<T, Vec<Issue>> {
        let flags = self.net.line_broken.clone();
        let (inv, _) = self.dry_apply(op, false)?;
        let value = inspect(self);
        self.roll_back([inv], &flags);
        Ok(value)
    }

    /// Inspect the derived constructed state, then restore it without spending or undo edits.
    /// T-4132: no line is timed train by train in between (what `inspect` reads keeps the means):
    /// the variants are put back after, and worked out again only where the rollback left what
    /// they read otherwise.
    pub fn trial_with<T>(&mut self, op: Op, inspect: impl FnOnce(&TrackWorld) -> T) -> Result<(EditResult, T), Vec<Issue>> {
        self.trial_with_bill(op, inspect, None)
    }

    pub(crate) fn trial_with_bill<T>(&mut self, op: Op, inspect: impl FnOnce(&TrackWorld) -> T, bill: Option<&mut net::ConstructionBill>) -> Result<(EditResult, T), Vec<Issue>> {
        self.settle_owed_here();
        let phases = self.phases();
        // T-4149: the rollback leaves every line where it ran, so the lines the trial moved are not the next edit's
        let (moved, spans) = (self.svc.moved.clone(), self.svc.spans.clone());
        self.svc.timing_held = Some(vec![]);
        let pricing = match bill { Some(b) => Pricing::Bill(b), None => Pricing::Whole };
        let out = self.commit_recorded(op, None, Apply::Edit, pricing).map(|(r, inv)| {
            let value = inspect(self);
            if self.restore(inv).is_ok() {
                self.svc.moved = moved;
                self.svc.spans = spans;
            }
            self.set_phases(phases);
            (r, value)
        });
        let held = self.svc.timing_held.take().unwrap_or_default();
        super::timing::put_back(&mut self.svc, held);
        self.retime();
        out
    }

    /// Re-check only the edges, nodes and lines named in `issues` on the current network (used after undoing a
    /// refused sketch to drop pre-existing problems without re-checking the full edit scope).
    #[cfg(feature = "track-api")]
    fn recheck_issues(&self, issues: &[Issue]) -> Vec<Issue> {
        let (mut edges, mut nodes, mut lines) = (vec![], vec![], vec![]);
        for i in issues {
            match *i {
                Issue::Geom { edge, .. } | Issue::GroundOverWater { edge, .. } | Issue::WaterTooLong { edge } | Issue::Tracks { edge } => edges.push(edge),
                Issue::Crossing { e1, e2, .. } | Issue::FlatCrossing { e1, e2 } => edges.extend([e1, e2]),
                Issue::NodeHeading { node, .. }
                | Issue::JoinsOwnOnly { node, .. }
                | Issue::BuswayStation { node }
                | Issue::StationFamily { node }
                | Issue::NodeOneSided { node }
                | Issue::NotAtPort { node }
                | Issue::PortBerth { node }
                | Issue::NotAtBrtStation { node }
                | Issue::PlatformLength { node }
                | Issue::StationJunction { node }
                | Issue::PlatformRoom { node, .. }
                | Issue::PlatformNotLevel { node }
                | Issue::PlatformCrossing { node }
                | Issue::TrackPlatformBlock { node }
                | Issue::StationGroundOverWater { node }
                | Issue::PlatformOffTrack { node } => nodes.push(node),
                Issue::LinePath { line }
                | Issue::PlatformTwice { line }
                | Issue::LineStops { line }
                | Issue::StopNotStation { line, .. }
                | Issue::StopTwice { line, .. }
                | Issue::StopsOffPath { line }
                | Issue::NoWayBack { line }
                | Issue::NoLapBack { line }
                | Issue::OneTrackStop { line, .. }
                | Issue::TurnsBackHere { line }
                | Issue::TramTrack { line }
                | Issue::NoTrackStop { line, .. } => lines.push(line),
                _ => {}
            }
        }
        for v in [&mut edges, &mut nodes, &mut lines] {
            v.sort_unstable();
            v.dedup();
        }
        edges.retain(|&e| self.net.edge_ok(e));
        nodes.retain(|&n| self.net.node_ok(n));
        lines.retain(|&l| self.net.line_ok(l));
        if edges.is_empty() && nodes.is_empty() && lines.is_empty() {
            return vec![];
        }
        self.net.validate_only(&edges, &nodes, &lines)
    }

    /// Apply an edit with no services, undo or (unless `checked`) checks, to plan a follow-on edit
    /// against the edited track (T-733). Returns the inverse, for `unsketch`; a checked sketch
    /// with problems is rolled back.
    #[cfg(feature = "track-api")]
    pub(crate) fn sketch(&mut self, op: Op, checked: bool) -> Result<Op, Vec<Issue>> {
        if !checked {
            return self.sketch_cuts(op).map(|(inv, _)| inv);
        }
        let again = op.clone();
        let (inv, t, der) = self.apply_and_derive_with(op, false, false)?;
        let issues = self.check(&t, &der, None, &der.checked);
        if issues.is_empty() {
            return Ok(inv);
        }
        self.unsketch(inv);
        let before = self.recheck_issues(&issues);
        let added: Vec<Issue> = issues.into_iter().filter(|i| !before.iter().any(|b| same_issue(i, b))).collect();
        if !added.is_empty() {
            return Err(added);
        }
        self.apply_and_derive_with(again, false, false).map(|(inv, _, _)| inv)
    }

    /// Unchecked `sketch`, with the cuts it made, in order.
    #[cfg(feature = "track-api")]
    pub(crate) fn sketch_cuts(&mut self, op: Op) -> Result<(Op, Vec<super::TrackRemap>), Vec<Issue>> {
        self.apply_and_derive_trial(op).map(|(inv, t, _)| (inv, t.cuts))
    }

    /// Unchecked `sketch` followed by the op's laid ends eased in the drawn frame,
    /// for a refused preview's ghost; returns one inverse (`Op::Batch`, eases first) for `unsketch`.
    #[cfg(feature = "track-api")]
    pub(crate) fn sketch_ended(&mut self, op: Op) -> Result<Op, Vec<Issue>> {
        let (mut inv, mut t, mut der) = self.apply_and_derive_trial(op)?;
        let laid = std::mem::take(&mut t.laid);
        let _ = self.lay_joins(&[], &laid, None, false, false, &mut inv, &mut t, &mut der);
        Ok(inv)
    }
    /// T-5226: checked `sketch` that also computes, validates, and stores station spreads so sequential
    /// trials (e.g. bulk legacy station upgrade) validate against previously accepted spreads.
    #[cfg(feature = "track-api")]
    pub(crate) fn sketch_spread(&mut self, op: Op) -> Result<Op, Vec<Issue>> {
        let again = op.clone();
        let plan = super::ops::plan_spread_edits(&self.net, &op);
        let (mut inv, mut t, mut der) = self.apply_and_derive_with(op, false, false)?;
        let spread_issues = self.apply_spread_updates(plan.clone(), &[], None, true, false, &mut inv, &mut t, &mut der);
        if !spread_issues.is_empty() {
            self.unsketch(inv);
            return Err(spread_issues);
        }
        let issues = self.check(&t, &der, None, &der.checked);
        if issues.is_empty() {
            return Ok(inv);
        }
        self.unsketch(inv);
        let before = self.recheck_issues(&issues);
        let added: Vec<Issue> = issues.into_iter().filter(|i| !before.iter().any(|b| same_issue(i, b))).collect();
        if !added.is_empty() {
            return Err(added);
        }
        let (mut inv, mut t, mut der) = self.apply_and_derive_with(again, false, false)?;
        let _ = self.apply_spread_updates(plan, &[], None, true, false, &mut inv, &mut t, &mut der);
        Ok(inv)
    }
    #[cfg(feature = "track-api")]
    /// T-4628: `sketch` (unchecked) with the anchors on the pieces it lays again moved as the edit itself moves them
    /// (`anchor_follow_ops`, `planned` as there), so a plan made on it sees their platforms where they will be.
    pub(crate) fn sketch_followed(&mut self, op: Op, planned: bool) -> Result<Op, Vec<Issue>> {
        let (inv, _, der) = self.apply_and_derive_trial(op)?;
        let ops = self.anchor_follow_ops(&der, planned);
        if ops.is_empty() {
            return Ok(inv);
        }
        Ok(match self.apply_and_derive_trial(Op::Batch(ops)) {
            Ok((inv2, _, _)) => Op::Batch(vec![inv2, inv]),
            Err(_) => inv,
        })
    }
    /// Takes back plans of `apply_plan`, the last applied first. No line's flag moved while they were on.
    pub(crate) fn take_back_plans(&mut self, inverses: impl IntoIterator<Item = Op>) {
        #[cfg(test)]
        let inverses: Vec<Op> = inverses.into_iter().collect();
        #[cfg(test)]
        {
            self.plans_on -= inverses.len();
        }
        self.roll_back(inverses, &[]);
    }

    /// The saved flags describe only the final state, even if take_back already emptied the stack.
    pub(crate) fn roll_back(&mut self, inverses: impl IntoIterator<Item = Op>, flags: &[bool]) {
        #[cfg(test)]
        let mut lines = Vec::new();
        for inv in inverses {
            let _ = self.apply_raw(inv);
            let t = self.net.take_touch();
            let _der = self.net.derive_with(&t, super::net::LineChecks::Kept);
            #[cfg(test)]
            {
                lines.extend(t.lines);
                lines.extend(t.backs);
                for e in _der.edges {
                    lines.extend_from_slice(self.net.lines_on_edge(e));
                }
            }
        }
        for (slot, &was) in self.net.line_broken.iter_mut().zip(flags) { *slot = was; }
        // (under a plan still applied, the flags describe the network without it)
        #[cfg(test)]
        if self.plans_on == 0 {
            lines.sort_unstable();
            lines.dedup();
            for l in lines {
                if self.net.line_ok(l) { self.net.assert_line_flag(l); }
            }
        }
    }

    pub(crate) fn unsketch(&mut self, inv: Op) {
        let _ = self.apply_and_derive_trial(inv);
    }

    pub fn undo(&mut self) -> Option<Result<EditResult, Vec<Issue>>> {
        self.step(false)
    }

    pub fn redo(&mut self) -> Option<Result<EditResult, Vec<Issue>>> {
        self.step(true)
    }

    /// T-1649: an undo, a redo or a trial's rollback puts back what an edit took, so it is not
    /// checked afresh: track the saved game already had problems on (an old save under a newer
    /// water mask) would otherwise make the restore refuse, leaving a trial's deletions in place.
    /// T-3646: and the rates and departures the edit moved, as they were, where it finds
    /// them as the edit left them.
    fn restore(&mut self, step: (Op, Rates)) -> Result<(EditResult, (Op, Rates)), Vec<Issue>> {
        let (op, rates) = step;
        self.commit_recorded(op, Some(&rates), Apply::Restore, Pricing::None)
    }

    /// `commit_with` with services, and what it moved (`Rates`) for its inverse to put back;
    /// `back`: what this commit itself puts back (an undo, redo, rollback or `PutBack`).
    fn commit_recorded(&mut self, op: Op, back: Option<&Rates>, how: Apply, pricing: Pricing<'_>) -> Result<(EditResult, (Op, Rates)), Vec<Issue>> {
        self.settle_owed_here();
        let before = self.line_rates_all();
        let solved = self.net.rest_solved;
        self.restore_to = back.and_then(|b| self.found(b, |l| before.get(l as usize).cloned().flatten(), before.len()));
        if let (None, Some(b)) = (&self.restore_to, back) {
            self.end_k_owed = b.searched.clone();
        }
        let r = self.commit_with(op, how, pricing);
        self.restore_to = None;
        self.end_k_owed.clear();
        let (r, inv) = r?;
        let lines = rates_moved(&before, &self.line_rates_all());
        let other_setting = back.is_some_and(|b| b.other_setting);
        Ok((r, (inv, Rates { lines, rest_solved: (self.net.rest_solved, solved), other_setting, ..Default::default() })))
    }

    /// T-4272: an edit answered from what it touches (a station placed, track deleted, or a line deleted on the map). Applied and checked
    /// where it lands; it constructs nothing, so it charges for no construction (`run_free`'s price: the pieces a split
    /// or a join re-prices are no purchase), and the trains its services need are bought once they are worked out
    /// (`settle_owed`), whatever the cash, so it is never refused for money. It goes on the undo history at once. At a
    /// run's first click, `RunSnap` keeps the pre-apply `LineSvcs` pointers, moves, and flat rate tables (T-7316). One
    /// that sets schedules or weekend rows goes the whole way (`Local::Whole`). T-4442: the rest are owed together, those
    /// that can move a running line's trains too, so a click that comes before the train work of the one before has run,
    /// or between its pieces (`settle_owed_step`), never waits for it: they are worked out as one edit.
    pub fn commit_local(&mut self, op: Op) -> Result<Local, Vec<Issue>> {
        debug_assert!(self.owed_rejoins(), "a click owed with train work it cannot begin again (`owed_rejoins`)");
        let snap = self.owed.is_none().then(|| RunSnap::capture(self));
        let (inv, mut t, der, rows) = self.apply_checked(op, Apply::Edit)?;
        t.cuts.clear();
        if !t.schedules.is_empty() || !t.weekend.is_empty() {
            let _ = self.apply_and_derive_raw(inv, true);
            return Ok(Local::Whole);
        }
        self.impact = rows;
        let trains = self.trains_read(&t, &der);
        let sets = sets_rates(&self.net, &inv);
        let run = match &self.owed {
            Some(o) => o.run,
            None => {
                self.runs += 1;
                self.runs
            }
        };
        self.undo.push(Back { step: (inv, Rates { unknown: true, run, local: !trains && !sets, ..Default::default() }), again: None });
        self.redo.clear();
        let dirty = Dirty { edges: der.edges.clone(), nodes: der.nodes.clone(), crossings: der.crossings.clone(), ..Default::default() };
        match &mut self.owed {
            Some(o) => {
                merge_derived(&mut o.t, &mut o.der, t, der);
                o.trains |= trains;
                o.later += 1;
                #[cfg(test)]
                {
                    o.full_before = None;
                }
                if let Some(p) = &mut o.part {
                    p.stale = true;
                }
            }
            None => {
                self.owed = Some(Owed {
                    t,
                    der,
                    from: OwedFrom::Click { first: self.undo.len() - 1 },
                    trains,
                    later: 0,
                    run,
                    snap: snap.unwrap(),
                    set_rates: vec![],
                    part: None,
                    stored_stops: vec![],
                    #[cfg(test)]
                    full_before: None,
                });
            }
        }
        let o = self.owed.as_mut().unwrap();
        if sets {
            collect_set_rates(&self.net, &self.undo.last().unwrap().step.0, &mut o.set_rates);
        }
        o.reset_stops();
        // (no cost sums: it charges nothing, and an answer's costs are read by no one, as `settle_owed`'s)
        Ok(Local::Answered(EditResult::unpriced(dirty)))
    }

    /// T-6560: an undo or redo of an edit marked `Rates::local` (changed nothing running trains read),
    /// answered from what it touches without running services first; `Local::Whole` otherwise (nothing changed).
    pub fn step_local(&mut self, redo: bool) -> Option<Result<Local, Vec<Issue>>> {
        debug_assert!(self.owed.is_none(), "step_local with owed services");
        if !redo {
            self.drop_done_steps();
        }
        if redo {
            let last = self.redo.last()?;
            if !last.0.1.local || last.1 != self.undo.len() || !last.2.is_empty() {
                return Some(Ok(Local::Whole));
            }
        } else {
            let top = self.undo.last()?;
            if top.again.is_some() {
                return self.undo.iter().any(|b| b.again.is_none()).then_some(Ok(Local::Whole));
            }
            if !top.step.1.local {
                return Some(Ok(Local::Whole));
            }
        }
        let snap = RunSnap::capture(self);
        let (op, back) = if redo { self.redo.pop()?.0 } else { self.undo.pop()?.step };
        let (inv, t, der, _) = match self.apply_checked(op.clone(), Apply::Restore) {
            Ok(x) => x,
            Err(e) => {
                if redo {
                    self.redo.push(((op, back), self.undo.len(), vec![]));
                } else {
                    self.undo.push(Back { step: (op, back), again: None });
                }
                return Some(Err(e));
            }
        };
        let whole = !t.schedules.is_empty() || !t.weekend.is_empty() || sets_rates(&self.net, &inv) || self.trains_read(&t, &der);
        debug_assert!(!whole, "Rates::local set on a step that reads trains or sets schedules/rates");
        if whole {
            let _ = self.apply_and_derive_raw(inv, true);
            if redo {
                self.redo.push(((op, back), self.undo.len(), vec![]));
            } else {
                self.undo.push(Back { step: (op, back), again: None });
            }
            return Some(Ok(Local::Whole));
        }
        self.impact.clear();
        self.runs += 1;
        let run = self.runs;
        let inv_rates = Rates { unknown: true, run, local: true, other_setting: back.other_setting, ..Default::default() };
        let from = if redo {
            self.undo.push(Back { step: (inv, inv_rates), again: None });
            OwedFrom::Redo { first: self.undo.len() - 1, back }
        } else {
            let at = self.redo.len();
            self.redo.push(((inv, inv_rates), self.undo.len(), vec![]));
            OwedFrom::Undo { at, back }
        };
        let dirty = Dirty { edges: der.edges.clone(), nodes: der.nodes.clone(), crossings: der.crossings.clone(), ..Default::default() };
        self.owed = Some(Owed {
            t,
            der,
            from,
            trains: false,
            later: 0,
            run,
            snap,
            set_rates: vec![],
            part: None,
            stored_stops: vec![],
            #[cfg(test)]
            full_before: None,
        });
        self.owed.as_mut().unwrap().reset_stops();
        Some(Ok(Local::Answered(EditResult::unpriced(dirty))))
    }

    /// T-4272: whether edits answered from what they touch still owe their services.
    pub fn owes(&self) -> bool {
        self.owed.is_some()
    }

    /// T-4272: whether what is owed can move a running line's trains.
    pub fn owes_trains(&self) -> bool {
        self.owed.as_ref().is_some_and(|o| o.trains)
    }

    /// T-6460: whether line `l`'s service is owed by an answered edit (`Owed.t.lines` is kept sorted).
    pub fn owed_line(&self, l: u32) -> bool {
        self.owed.as_ref().and_then(|o| o.line_index(l)).is_some()
    }

    pub(crate) fn owed_stops(&self, line: u32, build: impl FnOnce() -> Option<LineSvc>) -> Option<&LineSvc> {
        let o = self.owed.as_ref()?;
        o.stored_stops[o.line_index(line)?].get_or_init(|| build().map(Box::new)).as_deref()
    }

    /// T-6460: take back the newest click of the owed run without running services or buying trains,
    /// when either its train work has not begun (`o.part.is_none()`) or it joined an earlier owed click
    /// (`o.later > 0`), and its inverse does not set a line's service (T-6567: restoring a line's service
    /// needs the whole undo to put its rates back). Drops `self.owed` if it was the only click; otherwise
    /// decrements `o.later` (leaving merged touches and `p.stale = true` if work had begun). Returns `None` otherwise.
    pub fn take_back_local(&mut self) -> Option<EditResult> {
        let o = self.owed.as_ref()?;
        let OwedFrom::Click { first } = o.from else { return None };
        if o.part.is_some() && o.later == 0 {
            return None;
        }
        if self.undo.len() != first + 1 + o.later as usize {
            return None;
        }
        if sets_rates(&self.net, &self.undo.last()?.step.0) {
            return None;
        }
        let inv = self.undo.pop()?.step.0;
        let der = self.apply_and_derive_raw(inv, true).map(|(_, _, der)| der).unwrap_or_default();
        self.impact.clear();
        if let Some(o) = &mut self.owed {
            if o.later == 0 {
                self.owed = None;
            } else {
                o.later -= 1;
                o.reset_stops();
            }
        }
        let dirty = Dirty { edges: der.edges, nodes: der.nodes, crossings: der.crossings, ..Default::default() };
        Some(EditResult::unpriced(dirty))
    }

    /// T-4442: the run owed (`Owed::run`), 0 when nothing is.
    pub fn owed_run(&self) -> u64 {
        self.owed.as_ref().map_or(0, |o| o.run)
    }

    /// T-4442: whether a click can be owed together with the train work owed now: always, but once its settle has dropped
    /// the weekend service it began from (the weekends worked out on their own or not otherwise than before the run),
    /// which `put_back_run` cannot put back; then the work is finished before the click.
    pub fn owed_rejoins(&self) -> bool {
        let Some(o) = self.owed.as_ref() else { return true };
        if !matches!(o.from, OwedFrom::Click { .. }) {
            return false;
        }
        match o.part.as_ref() {
            Some(p) if p.stage >= RATES_SET => o.snap.rest_none || (self.svc_rest.is_some() && self.net.rest_solved == o.snap.tables.rest_solved),
            _ => true,
        }
    }

    /// T-4442: the piece of the owed train work `settle_owed_step` runs next: 0 the weekdays' services (begun or begun
    /// again), 1 their weekend copy, 2 the settle and placing, 3 the timing.
    pub fn owed_piece(&self) -> u32 {
        match self.owed.as_ref().and_then(|o| o.part.as_ref()) {
            Some(p) if !p.stale => p.stage as u32,
            _ => 0,
        }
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
            if let Some(&(_, tph, ask)) = sr {
                (want.tph, want.ask) = (tph, ask);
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

    /// T-4272: `settle_owed` where a commit, an undo or redo or a trial reaches owed services its caller did not work out
    /// first (`TrackApi::pay_owed`): what they touched still reaches the caller (`take_owed_done`), but no train running
    /// now is noted, so only services that move none may be left to this.
    fn settle_owed_here(&mut self) {
        debug_assert!(!self.owed.as_ref().is_some_and(|o| o.trains), "owed services that move running trains reached a commit");
        self.settle_owed();
    }

    /// T-4272: the services edits answered from what they touch left owed (`commit_local`), worked out as for one edit
    /// making all their changes; what they touched waits in `take_owed_done`. The first of them on the undo history
    /// takes back what the services moved (T-4442: for a run of several, `Rates::out`); an undo of a later one settles
    /// as an edit does. The track model's caller runs it before anything that reads or changes the services, with the
    /// trains running now noted and the trains the services need bought (`TrackApi::pay_owed`). Whether any were owed.
    pub fn settle_owed(&mut self) -> bool {
        if self.owed.is_none() {
            return false;
        }
        while self.settle_owed_step() {}
        true
    }

    /// T-4442: one piece of the owed train work (`settle_owed`), so a click can come between them: the weekdays' services
    /// rebuilt, their weekend copy, the settle and placing, then the timing. Whether more is left. T-7237/T-7316: ends
    /// after `services_begin` when no train runs otherwise (`Begun::idle`).
    /// A click owed together before the last piece begins it again over every click owed, from `Owed::snap`.
    pub fn settle_owed_step(&mut self) -> bool {
        self.settle_owed_step_at(f64::NAN).is_none()
    }

    /// T-7316: `settle_owed_step` with the game time `at` when the train work began: notes in-flight
    /// train changes only for changed lines before dropping `Owed`. Returns `None` while more pieces
    /// remain, or `Some(rises)` (changed lines' `(line, old_cars, new_cars)` for `by_rise`) on finish.
    pub fn settle_owed_step_at(&mut self, at: f64) -> Option<Vec<(u32, u32, u32)>> {
        let Some(mut o) = self.owed.take() else { return Some(vec![]) };
        let edit = EditAhead::default();
        match o.part.take() {
            Some(mut p) if !p.stale && p.stage < RATES_SET => {
                if p.stage == 1 {
                    self.services_weekend(&p.begun, &o.der);
                } else {
                    self.services_settle(&mut p.begun, &o.t, &o.snap, &edit);
                }
                p.stage += 1;
                o.part = Some(p);
                self.owed = Some(o);
                None
            }
            Some(p) if !p.stale => {
                let der = std::mem::take(&mut o.der);
                let (dirty, searched) = self.services_time(p.begun, &o.t, der, &edit, Some(&o.snap));
                Some(self.owed_worked(o, dirty, searched, at))
            }
            p => {
                let prev = match p {
                    Some(mut p) => {
                        if p.stage >= RATES_SET {
                            let put = self.put_back_run(&o.snap, &o.set_rates);
                            p.begun.put.extend(put);
                            p.begun.put.sort_unstable();
                            p.begun.put.dedup();
                        }
                        Some(p.begun)
                    }
                    None => None,
                };
                #[cfg(test)]
                if o.full_before.is_none() {
                    let check_at = if at.is_finite() { at } else { 86400.0 + 12.0 * 3600.0 };
                    o.full_before = Some(o.snap.with_old(self, |w| w.svc.before_edit(&w.net, check_at, None)));
                }
                if prev.is_none() {
                    if let OwedFrom::Undo { back, .. } | OwedFrom::Redo { back, .. } = &o.from {
                        self.restore_to = self.found(back, |l| o.snap.line_rates_of(l), o.snap.line_ok.len());
                    }
                }
                let begun = self.services_begin(&o.t, &o.der, &o.snap, &edit, prev);
                self.restore_to = None;
                match begun {
                    Ok(b) if b.idle(self, &o.t, &o.snap, &edit) => {
                        let dirty = self.services_idle(b, std::mem::take(&mut o.der));
                        Some(self.owed_worked(o, dirty, vec![], at))
                    }
                    Ok(begun) => {
                        o.part = Some(Part { stage: 1, stale: false, begun });
                        self.owed = Some(o);
                        None
                    }
                    Err(dirty) => Some(self.owed_worked(o, dirty, vec![], at)),
                }
            }
        }
    }

    /// T-4442/T-7316: owed train work finished: note in-flight train changes for changed lines,
    /// compute per-line car rises, record what moved on the run's entry, and queue `owed_done`.
    fn owed_worked(&mut self, mut o: Owed, dirty: Dirty, searched: Vec<u32>, at: f64) -> Vec<(u32, u32, u32)> {
        let changed = o.snap.changed_lines(self);
        let rises: Vec<(u32, u32, u32)> = changed.iter().filter_map(|&l| {
            let cars = |ls: Option<&LineSvc>, ok: bool| -> u32 {
                ls.filter(|s| s.built && ok).map_or(0, |s| s.trains.iter().copied().max().unwrap_or(0) * s.cars)
            };
            let old = cars(o.snap.lines.get(l), l < o.snap.line_ok.len());
            let new = cars(self.svc.lines.get(l), l < self.net.line_count());
            (new > old).then_some((l as u32, old, new))
        }).collect();
        let real = at.is_finite();
        #[cfg(test)]
        let check = o.full_before.as_ref().map(|_| (self.svc.eras.clone(), self.svc.shifts.clone()));
        #[cfg(test)]
        let run_at = if real { Some(at) } else { o.full_before.as_ref().map(|_| 86400.0 + 12.0 * 3600.0) };
        #[cfg(not(test))]
        let run_at = real.then_some(at);
        if let Some(t) = run_at {
            if !changed.is_empty() {
                let before = o.snap.with_old(self, |w| w.svc.before_edit(&w.net, t, Some(&changed)));
                self.svc.note_changes(&self.net, &before, t);
            }
            #[cfg(test)]
            if let (Some(full), Some((orig_eras, orig_shifts))) = (o.full_before.as_ref(), check) {
                let (mut got_eras, mut got_shifts) = (self.svc.eras.clone(), self.svc.shifts.clone());
                got_eras.resize(self.svc.lines.len(), vec![]);
                got_shifts.resize(self.svc.lines.len(), vec![]);
                self.svc.eras = orig_eras.clone();
                self.svc.shifts = orig_shifts.clone();
                self.svc.note_changes(&self.net, full, t);
                assert_eq!(got_eras, self.svc.eras, "late scoped eras differ from whole before_edit");
                assert_eq!(got_shifts, self.svc.shifts, "late scoped shifts differ from whole before_edit");
                if !real {
                    self.svc.eras = orig_eras;
                    self.svc.shifts = orig_shifts;
                }
            }
        }
        let n = o.snap.line_ok.len().max(self.net.line_count());
        let lines: Vec<(u32, Option<LineRates>, Option<LineRates>)> = (0..n)
            .filter(|&l| !o.snap.same_rates(self, l))
            .map(|l| (l as u32, self.line_rates_of(l as u32), o.snap.line_rates_of(l as u32)))
            .collect();
        let out = if o.later > 0 {
            (0..self.net.line_count() as u32).map(|l| rates_print(&self.line_rates_of(l))).collect()
        } else {
            vec![]
        };
        if let OwedFrom::Undo { back, .. } = &o.from {
            if back.unknown && back.run != 0 {
                self.note_run_undo(back.run, &lines);
            }
        }
        let target = match &o.from {
            OwedFrom::Click { first } | OwedFrom::Redo { first, .. } => self.undo.get_mut(*first).map(|b| &mut b.step.1),
            OwedFrom::Undo { at, .. } => self.redo.get_mut(*at).map(|r| &mut r.0.1),
        };
        if let Some(r) = target {
            // A run's first entry carries the whole run's Rates, so drop `local` if any click in the run read trains.
            let local = r.local && !o.trains;
            *r = Rates { lines, rest_solved: (self.net.rest_solved, o.snap.tables.rest_solved), unknown: false, run: o.run, out, local, searched: vec![], other_setting: r.other_setting };
        }
        if o.later > 0 && !searched.is_empty() && matches!(o.from, OwedFrom::Click { .. }) {
            self.undo.iter_mut().filter(|b| b.step.1.run == o.run).for_each(|b| b.step.1.searched = searched.clone());
        }
        match &mut self.owed_done {
            Some(d) => merge_dirty(d, dirty),
            None => self.owed_done = Some(dirty),
        }
        rises
    }

    /// T-4442: a later click of run `run` undone, as an edit: the lines its undo moved (`moved`, as `rates_moved` gives
    /// them) that the run's train work did not, as they were before it, on the run's first click, for its undo to put
    /// back too (`Rates::out`). A line moved since the run is left out, so that undo settles as an edit.
    fn note_run_undo(&mut self, run: u64, moved: &[(u32, Option<LineRates>, Option<LineRates>)]) {
        let Some(b) = self.undo.iter_mut().rev().find(|b| b.step.1.run == run && !b.step.1.out.is_empty()) else { return };
        let r = &mut b.step.1;
        for (l, _, was) in moved {
            if !r.lines.iter().any(|e| e.0 == *l) && r.out.get(*l as usize).is_some_and(|&p| p == rates_print(was)) {
                r.lines.push((*l, was.clone(), was.clone()));
            }
        }
    }

    /// T-4272: what owed services touched once worked out (`settle_owed`), since the last call.
    pub fn take_owed_done(&mut self) -> Option<Dirty> {
        self.owed_done.take()
    }

    fn lines_ending_over(&self, mut covered: Vec<u32>) -> Vec<u32> {
        let net = &self.net;
        let mut lines = vec![];
        if !covered.is_empty() {
            covered.sort_unstable();
            let hit = |n: u32| covered.binary_search(&n).is_ok();
            for l in 0..net.line_count() as u32 {
                if !net.line_ok(l) {
                    continue;
                }
                let end_hit = net.line_runs(l).iter().any(|r| r.first().is_some_and(|s| hit(s.node)) || r.last().is_some_and(|s| hit(s.node)))
                    || net.line_stops(l).first().is_some_and(|&s| hit(s))
                    || net.line_stops(l).last().is_some_and(|&s| hit(s));
                if end_hit {
                    lines.push(l);
                }
            }
        }
        lines
    }

    pub(in crate::track) fn trains_read(&self, t: &super::net::Touch, der: &super::net::Derived) -> bool {
        let built = |&l: &u32| self.svc.lines.get(l as usize).is_some_and(|s| s.built);
        !t.built_edges.is_empty() || !t.built_nodes.is_empty() || !t.built_lines.is_empty()
            || !der.built_moved.is_empty() || der.built_crossings
            || !t.keeps.is_empty() || !t.bus_routes.is_empty() || t.station_places.iter().any(|p| p.1)
            // Built changes on the anchor piece already count above. Blueprint hops can still shorten the stand.
            || self.lines_ending_over(self.net.anchors_covering_with(&der.moved, Some(&t.nodes))).iter().any(built)
    }

    /// T-3646: what `back` puts back, if the lines it names are as it expects (`get`, `len`);
    /// None otherwise, and the commit settles as an edit does.
    fn found(&self, back: &Rates, get: impl Fn(u32) -> Option<LineRates>, len: usize) -> Option<(Vec<(u32, LineRates)>, bool)> {
        if back.unknown || back.rest_solved.0 != self.net.rest_solved {
            return None;
        }
        // T-4442: a run's first click, its later clicks undone: the network is the one before the run, so the lines the run
        // and their undos moved go back as they were before it, if no other line moved since
        let listed = |l: usize| back.lines.iter().any(|e| e.0 as usize == l);
        let found = if back.out.is_empty() {
            back.lines.iter().all(|(l, want, _)| get(*l) == *want)
        } else {
            let none = rates_print(&None);
            (0..len.max(back.out.len())).all(|l| listed(l) || rates_print(&get(l as u32)) == back.out.get(l).copied().unwrap_or(none))
        };
        if !found {
            return None;
        }
        #[cfg(test)]
        if !back.out.is_empty() {
            RUNS_PUT_BACK.with(|c| c.set(c.get() + 1));
        }
        Some((back.lines.iter().filter_map(|(l, _, set)| set.clone().map(|s| (*l, s))).collect(), back.rest_solved.1))
    }

    /// T-6567: line `l`'s `LineRates`, None for a line not there.
    pub(super) fn line_rates_of(&self, l: u32) -> Option<LineRates> {
        let n = &self.net;
        let i = l as usize;
        if !n.line_ok(l) {
            return None;
        }
        let z = [0.0; SLOTS];
        Some(LineRates {
            tph: n.line_tph[i],
            tph_rest: n.line_tph_rest.get(i).copied().unwrap_or(z),
            ask: n.schedule().ask_of(i),
            phases: n.schedule().phases_of(i),
            kept: [net::kept_slice(&n.settle_kept, l).to_vec(), net::kept_slice(&n.settle_kept_rest, l).to_vec()],
            end_k: n.end_k_of(i),
        })
    }

    /// T-3646: each line's `LineRates`, None for a line not there.
    pub(super) fn line_rates_all(&self) -> Vec<Option<LineRates>> {
        (0..self.net.line_count() as u32).map(|l| self.line_rates_of(l)).collect()
    }

    /// T-3646: `restore_to`'s rates, trains and what the settle kept put back; the lines.
    #[deny(unused_variables)]
    pub(super) fn put_rates(&mut self, set: &[(u32, LineRates)]) -> Vec<u32> {
        let count = self.net.line_count();
        let lines: Vec<u32> = set.iter().map(|e| e.0).filter(|&l| (l as usize) < count).collect();
        let n = &mut self.net;
        n.settle_kept.retain(|e| !lines.contains(&e.0));
        n.settle_kept_rest.retain(|e| !lines.contains(&e.0));
        for (l, r) in set.iter().filter(|e| (e.0 as usize) < count) {
            let i = *l as usize;
            let &LineRates { tph, tph_rest, ask, phases: _, ref kept, end_k } = r;
            n.line_tph[i] = tph;
            put_at(&mut n.line_tph_rest, i, tph_rest, [0.0; SLOTS]);
            put_at(&mut n.line_end_k, i, end_k, [None; SLOTS]);
            n.put_ask(i, ask);
            n.settle_kept.extend_from_slice(&kept[0]);
            n.settle_kept_rest.extend_from_slice(&kept[1]);
        }
        // in line order, as a settle leaves them (and a save writes them)
        n.settle_kept.sort_unstable();
        n.settle_kept_rest.sort_unstable();
        lines
    }

    /// T-3646: the departures `put_rates` left to the placing, as they were. The weekends' only where they are settled on
    /// their own (`rest_solved`, set before this), for every line, as `place_weekend` keeps them.
    #[deny(unused_variables)]
    pub(super) fn put_phases(&mut self, set: &[(u32, LineRates)]) {
        let count = self.net.line_count();
        let set = || set.iter().filter(|e| (e.0 as usize) < count);
        for (l, r) in set() {
            let &LineRates { phases: [phase, split, ..], tph: _, tph_rest: _, ask: _, kept: _, end_k: _ } = r;
            put_at(&mut self.net.line_phase, *l as usize, phase, [0.0; SLOTS]);
            put_at(&mut self.net.line_split, *l as usize, split, SPLIT_NONE);
        }
        if self.clear_weekend_if_shared() {
            return;
        }
        let n = &mut self.net;
        for l in n.line_phase_rest.len()..count {
            n.line_phase_rest.push(n.line_phase_of(l as u32));
        }
        for l in n.line_split_rest.len()..count {
            n.line_split_rest.push(n.line_split_of(l as u32));
        }
        for (l, r) in set() {
            (n.line_phase_rest[*l as usize], n.line_split_rest[*l as usize]) = (r.phases[2], r.phases[3]);
        }
    }

    /// T-4829: the held spread groups that `op` sets (a Station edit at any depth of Batches: Construct with a held
    /// way nests one, `plan_ops`), each group recorded once as its active members with each member's laid spread price
    /// now; empty unless a built station has held sides, so most edits cost nothing here.
    fn held_spreads(&self, op: &Op) -> Vec<Vec<(u32, f64)>> {
        fn walk(net: &Network, op: &Op, out: &mut Vec<u32>) {
            match op {
                Op::Batch(v) => v.iter().for_each(|o| walk(net, o, out)),
                Op::Station { node, .. } if net.station_built(*node) && net.station_planned(*node) => {
                    let n = net.spread_node(*node);
                    if !out.contains(&n) {
                        out.push(n);
                    }
                }
                _ => {}
            }
        }
        let mut nodes = vec![];
        walk(&self.net, op, &mut nodes);
        let mut seen: Vec<u32> = vec![];
        let mut groups = vec![];
        for n in nodes {
            if seen.contains(&n) {
                continue;
            }
            let members = self.net.held_members(n, None).0;
            seen.extend(&members);
            groups.push(members.into_iter().map(|m| (m, self.net.built_spread_price(m))).collect());
        }
        groups
    }

    fn held_refund(&self, held: &[Vec<(u32, f64)>], mp_before: Option<&MovePlanBefore>, refresh_delta: f64, mut bill: Option<&mut net::ConstructionBill>) -> f64 {
        let neighbours = if held.is_empty() { 0.0 } else { (-refresh_delta).max(0.0) };
        neighbours + held.iter().enumerate()
            .map(|(i, group)| {
                let (laid, after) = group
                    .iter()
                    .filter(|&&(n, _)| mp_before.is_none_or(|b| !b.stations.iter().any(|s| s.node == n)))
                    .fold((0.0, 0.0), |(l, a), &(n, b)| (l + b, a + self.net.built_spread_price(n)));
                let add = (laid - after).max(0.0);
                if let (Some(items), Some(&(n, _))) = (bill.as_deref_mut(), group.first()) {
                    items.held(&self.net, n as usize, add + if i == 0 { neighbours } else { 0.0 });
                }
                add
            })
            .sum::<f64>()
    }

    /// T-4864: when `op` applies items from `net.move_plan` (Construct or its quote), capture the pre-edit built
    /// costs of moved built pieces, moved built stations, crossings, passages, and junctions so `commit_with`
    /// charges Option A (full new price of moved pieces + base price of moved stations + new crossings/spreads,
    /// free upgrades, nothing refunded).
    fn move_plan_before(&self, op: &Op) -> Option<MovePlanBefore> {
        let net = &self.net;
        if net.move_plan.is_empty() {
            return None;
        }
        fn find_plan<'a>(op: &'a Op, has_geom: &mut bool, splits: &mut Vec<(u32, u32)>) -> Option<&'a super::net::MovePlan> {
            match op {
                Op::MovePlan(p) => Some(p),
                Op::Node { .. } | Op::Edge { .. } | Op::Station { .. } => { *has_geom = true; None }
                Op::Split { edge, new_edge, .. } => { splits.push((*edge, *new_edge)); None }
                Op::Batch(v) => v.iter().fold(None, |acc, o| find_plan(o, has_geom, splits).or(acc)),
                _ => None,
            }
        }
        let (mut has_geom, mut splits) = (false, vec![]);
        let next = find_plan(op, &mut has_geom, &mut splits)?;
        if !has_geom {
            return None;
        }
        let applied_edges: Vec<u32> = net
            .move_plan
            .edges
            .keys()
            .copied()
            .filter(|e| !next.edges.contains_key(e) && net.edge_ok(*e))
            .collect();
        let applied_nodes: Vec<u32> = net
            .move_plan
            .nodes
            .keys()
            .copied()
            .filter(|n| !next.nodes.contains_key(n) && net.node_ok(*n))
            .collect();
        let applied_anchors: Vec<u32> = net
            .move_plan
            .anchors
            .keys()
            .copied()
            .filter(|m| !next.anchors.contains_key(m) && net.node_ok(*m))
            .collect();
        if applied_edges.is_empty() && applied_nodes.is_empty() && applied_anchors.is_empty() {
            return None;
        }
        let old_edges_built: f64 = applied_edges
            .iter()
            .filter(|&&e| net.edge_built[e as usize])
            .map(|&e| net.built_edge_cost(e))
            .sum();
        let mut cand_stations: Vec<u32> = vec![];
        for &n in applied_nodes.iter().chain(applied_anchors.iter()) {
            if net.platform_len(n) > 0 && net.station_built(n) {
                cand_stations.push(n);
            }
        }
        let mut scope_edges: Vec<u32> = applied_edges.clone();
        for &n in &applied_nodes {
            if net.node_ok(n) {
                scope_edges.extend(net.node_ports[n as usize].ends().iter().map(|&c| c >> 1));
            }
        }
        for m in net.anchors_touching(&scope_edges) {
            if net.station_built(m) {
                cand_stations.push(m);
            }
        }
        cand_stations.sort_unstable();
        cand_stations.dedup();
        let stations: Vec<MovedStationBefore> = cand_stations
            .into_iter()
            .map(|n| {
                let i = n as usize;
                let wet = || net.node_is_wet(i);
                MovedStationBefore {
                    node: n,
                    x: net.node_x[i],
                    y: net.node_y[i],
                    level: net.node_level[i],
                    base_built: net.station_base_built(i, wet),
                    spread_built: net.spread_split(n).1,
                    upgrades: net.upgrades_cost(i),
                }
            })
            .collect();
        let old_crossings_built = flat_crossings_built(net, &[], &[]);
        let old_passages_built = net.passages_cost(true);
        let junctions: Vec<(u32, f64)> = applied_nodes
            .iter()
            .filter(|&&n| net.priced_ends(n, |e| net.edge_built[e]) >= 3)
            .map(|&n| (n, super::cost::junction_cost(net.node_level[n as usize], net.node_flying[n as usize], net.node_is_wet(n as usize))))
            .collect();
        Some(MovePlanBefore { old_edges_built, stations, old_crossings_built, splits, old_passages_built, junctions })
    }

    /// `crossings`: what the built flat crossings of each of `before`'s pairs cost after the edit, read before its
    /// platform join (`flat_crossings_of`), which carries a piece's crossings onto the piece it joins.
    fn move_plan_adjust(&self, before: &MovePlanBefore, crossings: &[f64]) -> f64 {
        let net = &self.net;
        let mut add = before.old_edges_built;
        for s in &before.stations {
            if !net.node_ok(s.node) {
                continue;
            }
            let i = s.node as usize;
            let moved = (net.node_x[i] - s.x).hypot(net.node_y[i] - s.y) > 0.5 || net.node_level[i] != s.level;
            // Upgrades are free on moved built stations (zero net effect even if dry/wet changed).
            let new_upgrades = net.upgrades_cost(i);
            add += s.upgrades - new_upgrades;
            // Spread never refunds if it shrank.
            let new_spread = net.spread_split(s.node).1;
            add += (s.spread_built - new_spread).max(0.0);
            if moved {
                // Full new base price of every moved built station.
                add += s.base_built;
            } else {
                let new_base = net.station_base_built(i, || net.node_is_wet(i));
                add += (s.base_built - new_base).max(0.0);
            }
        }
        for (&old_c, &new_c) in before.old_crossings_built.values().zip(crossings) {
            add += (old_c - new_c).max(0.0);
        }
        add += (before.old_passages_built - net.passages_cost(true)).max(0.0);
        for &(n, old_j) in &before.junctions {
            if net.node_ok(n) && net.priced_ends(n, |e| net.edge_built[e]) >= 3 {
                let new_j = super::cost::junction_cost(net.node_level[n as usize], net.node_flying[n as usize], net.node_is_wet(n as usize));
                add += (old_j - new_j).max(0.0);
            } else {
                add += old_j;
            }
        }
        add
    }

    fn commit_with(&mut self, op: Op, how: Apply, mut pricing: Pricing<'_>) -> Result<(EditResult, Op), Vec<Issue>> {
        #[cfg(test)]
        let mut t_step = crate::track::scans::start();
        #[cfg(test)]
        let whole_before = if matches!(pricing, Pricing::Reader(_)) {
            let mut c = (0.0, 0.0);
            crate::track::scans::without_counting(|| c = self.net.total_and_built_cost());
            Some(c)
        } else {
            None
        };
        let priced = match &mut pricing {
            Pricing::None => None,
            Pricing::Whole => Some((self.net.total_and_built_cost(), self.held_spreads(&op), self.move_plan_before(&op))),
            Pricing::Bill(items) => Some((items.tally(&self.net, false), self.held_spreads(&op), self.move_plan_before(&op))),
            Pricing::Reader(reader) => {
                reader.before(self);
                Some(((0.0, 0.0), self.held_spreads(&op), self.move_plan_before(&op)))
            }
        };
        let ahead = self.ahead(&op);
        #[cfg(test)]
        crate::track::scans::lap(&mut t_step, "tw.reads");
        let (inv, t, der, rows) = self.apply_checked(op, how)?;
        let crossings = flat_crossings_of(&self.net, priced.as_ref().and_then(|(_, _, p)| p.as_ref()), &t.cuts);
        self.impact = rows;
        #[cfg(test)]
        crate::track::scans::lap(&mut t_step, "tw.apply_check");
        let refresh_delta = der.refresh_delta;
        let dirty = self.services_after(&t, der, &ahead.snap, &ahead.edit);
        #[cfg(test)]
        self.test_lines_clean(&dirty);
        let Some(((mut cost_before, mut built_before), held, mp_before)) = priced else {
            return Ok((EditResult::unpriced(dirty), inv));
        };
        #[cfg(test)]
        let mut t_step = crate::track::scans::start();
        let (cost_after, built_after, built_rise, mut bill) = match pricing {
            Pricing::None => unreachable!(),
            Pricing::Whole => {
                let (c, b) = self.net.total_and_built_cost();
                (c, b, b - built_before, None)
            }
            Pricing::Bill(items) => {
                let (c, b) = items.tally(&self.net, true);
                (c, b, b - built_before, Some(items))
            }
            Pricing::Reader(reader) => {
                let (cb, bb, ca, ba, br) = reader.after(self, &dirty);
                cost_before = cb;
                built_before = bb;
                (ca, ba, br, None)
            }
        };
        // T-4829: a spread a held change takes away (an island taken back to side platforms) refunds nothing against the rest of the batch
        let refund = self.held_refund(&held, mp_before.as_ref(), refresh_delta, bill.as_deref_mut());
        let mp_add = mp_before.as_ref().map_or(0.0, |b| self.move_plan_adjust(b, &crossings));
        let rise = built_rise + refund + mp_add;
        #[cfg(test)]
        if let Some((wc0, wb0)) = whole_before {
            let mut whole_after = (0.0, 0.0);
            crate::track::scans::without_counting(|| whole_after = self.net.total_and_built_cost());
            let whole_rise = whole_after.1 - wb0 + refund + mp_add;
            let scale = wc0.abs().max(whole_after.0.abs()).max(1e-6);
            assert!((rise - whole_rise).abs() <= 1e-9 * scale, "kept rise {rise} != whole rise {whole_rise} (diff {}, tol {})", (rise - whole_rise).abs(), 1e-9 * scale);
        }
        let charge = construction_charge(rise);
        if let Some(items) = bill {
            items.move_charge(mp_add);
        }
        #[cfg(test)]
        crate::track::scans::lap(&mut t_step, "tw.costs_after");
        Ok((EditResult { dirty, cost_before, cost_after, built_before, built_after, rise, charge }, inv))
    }

    /// What the services read before a whole-path edit (`Ahead`).
    fn ahead(&self, op: &Op) -> Ahead {
        let game_hours = |o: &Op| matches!(o, Op::Hours { line: None, .. });
        let hours_game = match op { Op::Batch(v) => v.iter().any(game_hours), o => game_hours(o) };
        let auto_op = match op {
            Op::Batch(ops) => ops.iter().find(|o| matches!(o, Op::AutoTrains { .. })),
            o => Some(o),
        };
        let switch = match auto_op {
            Some(Op::AutoTrains { id, auto, .. }) if self.net.line_auto.get(*id as usize).is_some_and(|a| a.is_some() != auto.is_some()) => {
                Some((*id, self.net.trains_of(*id as usize).unwrap_or_default().map(|n| n == 0)))
            }
            _ => None,
        };
        let mut nudged = vec![];
        super::nudge::lines_of(op, &mut nudged);
        nudged.sort_unstable();
        nudged.dedup();
        Ahead { snap: RunSnap::capture(self), edit: EditAhead { switch, hours_game, nudged } }
    }

    /// The edit applied and derived as `how` says; nothing changed where it is refused. Problems
    /// already there (an old save under a newer water mask, say) must not block fixing things nearby.
    fn apply_checked(&mut self, op: Op, how: Apply) -> Result<(Op, super::net::Touch, super::net::Derived, Vec<LineImpact>), Vec<Issue>> {
        let probe = if how != Apply::Restore { crate::track::invariants::EditProbe::before(&self.net, &op, matches!(how, Apply::Trial { .. }), (self.undo.len(), self.redo.len()), self as *const TrackWorld as usize) } else { None };
        let r = self.apply_checked_core(op, how);
        if let Some(mut p) = probe {
            if let Ok(x) = &r { p.follow_cuts(&x.1.cuts); }
            p.after(&self.net, &r, r.as_ref().map_or(&[][..], |x| &x.2.edges));
        }
        #[cfg(test)]
        self.test_noted_clean();
        r
    }

    /// T-8103 step 1, to be taken out again: each fault `issues` refuses, its place `look`, and what the piece it was cut
    /// from had there before the edit (the network now).
    #[cfg(feature = "track-api")]
    fn look_at_refused(&self, issues: &[Issue], look: &[(Issue, Option<[f64; 2]>)], cuts: &[super::TrackRemap]) {
        let net = &self.net;
        let from = |mut e: u32| {
            for c in cuts.iter().rev() {
                if let super::TrackRemap::Split { edge, new_edge, .. } = *c {
                    if new_edge == e { e = edge; }
                }
            }
            e
        };
        let at = |p: [f64; 2]| {
            let (lon, lat) = net.frame().to_lonlat(p[0], p[1]);
            format!("{lat:.6},{lon:.6}")
        };
        for i in issues {
            let same = |b: &Issue| match (i, b) {
                (Issue::Geom { issue: a, .. }, Issue::Geom { issue: b, .. }) => std::mem::discriminant(a) == std::mem::discriminant(b),
                _ => std::mem::discriminant(i) == std::mem::discriminant(b),
            };
            match *i {
                Issue::Geom { edge, issue } => {
                    let Some(p) = look.iter().find(|x| x.0 == *i).and_then(|x| x.1) else { continue };
                    let host = from(edge);
                    let mut near: Vec<(f64, String)> = net.validate_only(&[host], &[], &[]).iter().filter(|b| same(b)).filter_map(|b| match *b {
                        Issue::Geom { edge, issue } => Some((edge, issue)),
                        _ => None,
                    }).filter(|b| b.0 == host).map(|(e, g)| {
                        let q = net.fault_place(e, g);
                        ((p[0] - q[0]).hypot(p[1] - q[1]) / net.k_at(p[1]), format!("{g:?} at {}", at(q)))
                    }).collect();
                    near.sort_by(|a, b| a.0.total_cmp(&b.0));
                    let long = net.edge_len.get(host as usize).copied().filter(|_| net.edge_ok(host)).unwrap_or(0.0);
                    let verdict = if long == 0.0 { "CAN'T TELL" } else if near.first().is_some_and(|n| n.0 <= 1.0) { "THERE BEFORE" } else { "NEW" };
                    let tracks = net.built_tracks(host);
                    let list: Vec<String> = near.iter().take(3).map(|(d, g)| format!("{g}, {d:.3} m away")).collect();
                    eprintln!("LOOK {verdict}: piece {edge} {issue:?} at {}; cut from piece {host} ({tracks} constructed tracks, {:.0} m), which had {} of that kind: [{}]", at(p), long, near.len(), list.join("; "));
                }
                Issue::GroundOverWater { edge, .. } => {
                    let host = from(edge);
                    let had = net.validate_only(&[host], &[], &[]).iter().any(|b| matches!(b, Issue::GroundOverWater { edge, .. } if *edge == host));
                    eprintln!("LOOK {}: {i:?}; cut from piece {host}", if had { "THERE BEFORE" } else if net.edge_ok(host) { "NEW" } else { "CAN'T TELL" });
                }
                _ => {
                    let had: Vec<Issue> = self.recheck_issues(std::slice::from_ref(i)).into_iter().filter(|b| same(b)).collect();
                    eprintln!("LOOK {}: {i:?}; before: {had:?}", if had.is_empty() { "NEW" } else { "SAME KIND THERE BEFORE" });
                }
            }
        }
    }

    fn apply_checked_core(&mut self, op: Op, how: Apply) -> Result<(Op, super::net::Touch, super::net::Derived, Vec<LineImpact>), Vec<Issue>> {
        let (checked, trial) = (how != Apply::Restore, matches!(how, Apply::Trial { .. }));
        let mend = !matches!(how, Apply::PutBack | Apply::Trial { mend: false });
        let drawn_xos = if trial { vec![] } else { std::mem::take(&mut self.drawn_xos) };
        let info = checked.then(|| impact::op_info(&self.net, &op));
        let op_lines = info.as_ref().map(|i| i.lines.clone());
        let again = op.clone();
        let (inv, t, der, edit_issues, rows) = self.apply_rerouted_inner(op, checked, trial, &drawn_xos, mend, info.clone())?;
        let mut issues = if checked { self.check(&t, &der, op_lines.as_deref(), &der.checked) } else { vec![] };
        let mut edit_issues = edit_issues;
        // Nobody sees planned track that is to move where it lies now, so what only that track is in the way of goes ahead.
        [&mut issues, &mut edit_issues].into_iter().for_each(|v| v.retain(|i| !self.net.only_moving_blueprint(i)));
        if issues.is_empty() && (!checked || edit_issues.is_empty()) {
            return Ok((inv, t, der, rows));
        }
        #[cfg(feature = "track-api")]
        let look: Vec<(Issue, Option<[f64; 2]>)> = issues.iter().map(|i| (i.clone(), match *i {
            Issue::Geom { edge, issue } => Some(self.net.fault_place(edge, issue)),
            _ => None,
        })).collect();
        let after_built: Vec<(u32, u8)> = der.edges.iter().map(|&e| (e, self.net.built_tracks(e))).collect();
        let _ = self.apply_raw(inv);
        let t2 = self.net.take_touch();
        let watch = !trial || mend;
        let mut der2 = if watch { self.net.derive(&t2) } else { self.net.derive_trial(&t2) };
        if !trial { self.note_lines(&t2, &mut der2, watch); }
        if edit_issues.contains(&Issue::MoveKeepsTrack) {
            return Err(vec![Issue::MoveKeepsTrack]);
        }
        // (a problem let off until now is no excuse for one that is real)
        let mut before = self.check(&t, &der, op_lines.as_deref(), &der2.checked);
        before.retain(|b| !self.net.only_moving_blueprint(b));
        let built_up: Vec<u32> = after_built.into_iter().filter(|&(e, n)| n > self.net.built_tracks(e)).map(|(e, _)| e).collect();
        issues.retain(|i| matches!(i, Issue::Geom { edge, .. } if built_up.contains(edge)) || !before.iter().any(|b| same_issue(i, b)));
        for issue in edit_issues {
            // R42: a platform stopped at a joint cannot use the span the spread tried to clear.
            if let Issue::NoRoomToSpread { node, .. } = issue {
                use crate::track::net::Meets;
                if issues.iter().any(|i| matches!(i, Issue::PlatformRoom {
                    node: n, meets: Meets::Family | Meets::Joint, ..
                } if *n == node)) {
                    continue;
                }
            }
            issues.push(issue);
        }
        if !issues.is_empty() {
            #[cfg(feature = "track-api")]
            if !trial { self.look_at_refused(&issues, &look, &[&t.op_cuts[..], &t.cuts].concat()); }
            return Err(issues);
        }
        self.apply_rerouted_inner(again, checked, trial, &drawn_xos, mend, info).map(|(inv, t, der, _, rows)| (inv, t, der, rows))
    }

    /// The services an applied edit touched (`t`, `der`) worked out again: rebuilt, settled, placed and timed.
    fn services_after(&mut self, t: &super::net::Touch, der: super::net::Derived, snap: &RunSnap, edit: &EditAhead) -> Dirty {
        match self.services_begin(t, &der, snap, edit, None) {
            Ok(b) if b.idle(self, t, snap, edit) => self.services_idle(b, der),
            Ok(b) => {
                self.services_weekend(&b, &der);
                self.services_end(b, t, der, snap, edit)
            }
            Err(d) => d,
        }
    }

    /// The end of the services where `services_begin` left nothing to do (`Begun::idle`).
    fn services_idle(&mut self, b: Begun, der: super::net::Derived) -> Dirty {
        Dirty { edges: der.edges, nodes: der.nodes, crossings: der.crossings, lines: vec![], service: b.svc }
    }

    /// `services_after` up to the weekdays' services rebuilt, which sets no rate; Err with what it touched where every line
    /// was worked out again (the slots or the game's hours moved). T-4442: `prev`, what it worked out before clicks owed
    /// together since (`settle_owed_step`), whose services it rebuilt, what they shared and whether a settle was due.
    fn services_begin(&mut self, t: &super::net::Touch, der: &super::net::Derived, snap: &RunSnap, edit: &EditAhead, prev: Option<Begun>) -> Result<Begun, Dirty> {
        #[cfg(test)]
        let _sb = crate::track::scans::scope("tw.services_begin");
        // T-3542: rows that split or join the slots work every line out again, as a load does
        let old_slots = self.net.period_slot();
        let reslotted = self.net.refresh_slots();
        // T-3542: a line whose hours fall into the slots otherwise (its hours, its rows) settles
        // afresh: what kept it no longer says where its rates go
        let mut moved = std::mem::take(&mut self.net.mix_moved);
        if let Some(p) = &prev {
            moved.extend_from_slice(&p.mixed);
            moved.sort_unstable();
            moved.dedup();
        }
        if !moved.is_empty() {
            self.net.settle_kept.retain(|k| !moved.contains(&k.0));
            self.net.settle_kept_rest.retain(|k| !moved.contains(&k.0));
        }
        // T-4239, T-4283: a line given another headway, or switched between counts and headways,
        // runs other trains over the same round trip (`running_trains`): what a settle kept it by
        // there no longer holds, each day by its own headways
        {
            let net = &self.net;
            let (was, now) = (snap.tables.schedule(), net.schedule());
            let week = |n: LineSchedule, l: usize| auto_keys(n, l, n.auto_of(l));
            let rest = |n: LineSchedule, l: usize| auto_keys(n, l, n.weekend_auto(l));
            let gone: Vec<(u32, usize)> = net.settle_kept.iter()
                .filter(|e| net.line_ok(e.0) && snap.line_ok(e.0) && week(was, e.0 as usize)[e.1] != week(now, e.0 as usize)[e.1])
                .map(|e| (e.0, e.1))
                .collect();
            let gone_rest: Vec<(u32, usize)> = net.settle_kept_rest.iter()
                .filter(|e| net.line_ok(e.0) && snap.line_ok(e.0) && rest(was, e.0 as usize)[e.1] != rest(now, e.0 as usize)[e.1])
                .map(|e| (e.0, e.1))
                .collect();
            if !gone.is_empty() {
                self.net.settle_kept.retain(|e| !gone.contains(&(e.0, e.1)));
            }
            if !gone_rest.is_empty() {
                self.net.settle_kept_rest.retain(|e| !gone_rest.contains(&(e.0, e.1)));
            }
        }
        // the game's hours move every line: worked out again as a periods switch is (London 0.9 s
        // natively against 1.8-6.8 s as an edit of every line's schedule)
        let hours_all = edit.hours_game && !moved.is_empty();
        if reslotted || hours_all {
            self.reslot(old_slots);
            let all: Vec<u32> = (0..self.net.line_count() as u32).filter(|&l| self.net.line_ok(l)).collect();
            let service = super::service::ServiceDirty { rebuilt: all.clone(), recomputed: all.clone(), shared: vec![], demand: all.clone() };
            return Err(Dirty { edges: der.edges.clone(), nodes: der.nodes.clone(), crossings: der.crossings.clone(), lines: all, service });
        }
        let mut lines = der.lines.clone();
        #[cfg(test)]
        {
            let now = self.lines_touched(t, der, true);
            assert!(now.iter().all(|l| lines.binary_search(l).is_ok()), "a line the edit touched was not kept as it applied: {now:?} against {lines:?}");
        }
        if let Some(p) = &prev {
            lines.extend_from_slice(&p.lines);
            lines.sort_unstable();
            lines.dedup();
        }
        let junction_touched = der.nodes.iter().any(|&n| self.net.node_ok(n) && self.net.port_count(n) >= 3);
        // A station touched with no line stopping there still changes passing lines' platforms.
        let cap_dirty = !der.crossings.is_empty() || junction_touched || !t.stations.is_empty();
        // The capacity pass rebuilds only around what was touched (T-050).
        let mut cap_nodes = der.nodes.clone();
        cap_nodes.extend_from_slice(&t.stations);
        // T-3646: an undo or redo that finds the state its step left puts back the rates and
        // trains the step moved, so the settle below starts from a settled state and keeps it
        let set = self.restore_to.take();
        let mut schedules = t.schedules.clone();
        if let Some((set, _)) = &set {
            schedules.extend(set.iter().map(|e| e.0).filter(|&l| (l as usize) < self.net.line_count()));
            schedules.sort_unstable();
            schedules.dedup();
        }
        // T-4442: and those a run begun again put back, whose services the settle had moved
        if let Some(p) = prev.as_ref().filter(|p| !p.put.is_empty()) {
            schedules.extend_from_slice(&p.put);
            schedules.sort_unstable();
            schedules.dedup();
        }
        // A line rebuilt for a click owed before this one still owes its settle.
        let named: [&[u32]; 6] = [prev.as_ref().map_or(&[], |p| &p.lines), &schedules, &t.weekend, &t.route_lines, &t.backs, &edit.nudged];
        let same = self.lines_as_they_were(&lines, &named, der, &cap_nodes, snap);
        lines.retain(|l| same.binary_search(l).is_err());
        // T-3646: the lines sharing track with what the edit changed, as they did before it: a line
        // removed, or moved off their track, shares none with them after it, yet they may run more
        let mut changed: Vec<u32> = lines.iter().chain(&t.schedules).copied().collect();
        changed.sort_unstable();
        changed.dedup();
        // (T-4442: for lines changed before the clicks owed since, as `prev` read it before rebuilding them)
        let mut was_sharing = prev.as_ref().map_or(vec![], |p| p.was_sharing.clone());
        let mut was_end_k = prev.as_ref().map_or(vec![], |p| p.was_end_k.clone());
        let fresh: Vec<u32> = changed.iter().copied().filter(|l| prev.as_ref().map_or(true, |p| p.changed.binary_search(l).is_err())).collect();
        for r in self.svc.cap.resources_of_lines(fresh.iter().copied(), false).into_iter().map(|r| r as usize) {
            let us = self.svc.cap.users_of(r);
            was_sharing.extend(us.iter().map(|u| u.line));
            if self.svc.cap.wait_point(r).is_some() || self.svc.cap.wire_kind(r) == 12 {
                was_end_k.extend(us.iter().map(|u| u.line));
            }
        }
        let settles = cap_dirty || !lines.is_empty() || !schedules.is_empty();
        let (seen, done, put) = prev.map_or((false, None, vec![]), |p| (p.has_settle, Some(p.svc), p.put));
        let has_settle = seen || settles;
        let restored = set.map(|(set, solved)| {
            let own = |w: &TrackWorld| (0..w.net.line_count()).filter(|&l| w.net.runs_own_weekend(l)).map(|l| l as u32).collect::<Vec<_>>();
            let was = if solved != self.net.rest_solved { own(self) } else { vec![] };
            let l = self.put_rates(&set);
            // weekends settled on their own or not, as before the step: where that changes, the
            // weekend service is worked out again at the next weekend settle, as after a load
            if solved != self.net.rest_solved {
                self.net.rest_solved = solved;
                self.svc_rest = None;
                // T-8059: a line whose weekend departures are its weekday ones is not in `set`, yet its weekend trains are drawn
                // from its own weekend rates on one side of the step only
                self.svc.note_changed(&was);
                self.svc.note_changed(&own(self));
            }
            (set, l)
        });
        self.svc.recut_only = der.recut_only.clone();
        let mut svc = self.svc.update_scoped(&self.net, &lines, &schedules, cap_dirty, Some((&der.edges, &cap_nodes, &der.rails)));
        #[cfg(test)]
        self.test_left_alone(&same);
        debug_assert!(
            !self.svc.lines.iter().enumerate().any(|(l, s)| s.ok && self.net.line_ok(l as u32) && s.stale(&self.net)),
            "a line's service holds track the edit took away (lines_touched missed it)"
        );
        if let Some(d) = done {
            for (v, w) in [(&mut svc.rebuilt, d.rebuilt), (&mut svc.recomputed, d.recomputed), (&mut svc.shared, d.shared), (&mut svc.demand, d.demand)] {
                v.extend(w);
                v.sort_unstable();
                v.dedup();
            }
        }
        // the rescheduled lines themselves too: a bus or ferry line uses no capacity resource, so
        // `svc.shared` never names it, and its new count would never be settled into a rate (T-3704)
        let seeds: Vec<u32> = [&lines, &svc.rebuilt, &svc.recomputed, &svc.shared, &t.weekend, &schedules, &was_sharing].into_iter().flatten().copied().collect();
        let scope = self.sharing_closure(&seeds);
        #[cfg(test)]
        crate::track::scans::count("tw.closure", scope.lines.len());
        Ok(Begun { lines, changed, was_end_k, schedules, cap_dirty, cap_nodes, settles, has_settle, restored, svc, scope, was_sharing, put, mixed: moved })
    }

    /// `services_after`'s weekend copy of what `services_begin` rebuilt (`mirror_weekend`), which sets no rate either.
    fn services_weekend(&mut self, b: &Begun, der: &super::net::Derived) {
        #[cfg(test)]
        let _sw = crate::track::scans::scope("tw.services_weekend");
        if b.settles {
            self.mirror_weekend(&b.scope, &b.lines, &b.schedules, b.cap_dirty, &der.edges, &b.cap_nodes, &der.rails);
        }
    }

    /// The rest of `services_after`: the settle and the placing (`services_settle`), then the timing (`services_time`).
    fn services_end(&mut self, mut b: Begun, t: &super::net::Touch, der: super::net::Derived, snap: &RunSnap, edit: &EditAhead) -> Dirty {
        self.services_settle(&mut b, t, snap, edit);
        self.services_time(b, t, der, edit, None).0
    }

    /// The rest of `services_end`: the timing, and what the edit touched. `snap`: an owed run's (`retime_with`).
    fn services_time(&mut self, b: Begun, t: &super::net::Touch, der: super::net::Derived, edit: &EditAhead, snap: Option<&RunSnap>) -> (Dirty, Vec<u32>) {
        #[cfg(test)]
        let mut t_step = crate::track::scans::start();
        let mut direct = b.lines;
        direct.extend_from_slice(&t.schedules);
        direct.sort_unstable();
        direct.dedup();
        if self.svc.timing_held.is_none() && b.restored.is_none() {
            self.owe_end_k(&b.changed, &t.weekend, &edit.nudged, b.was_end_k);
        }
        let searched = self.end_k_owed.clone();
        let svc = b.svc;
        self.retime_with(false, snap);
        self.first = None;
        #[cfg(test)]
        crate::track::scans::lap(&mut t_step, "tw.retime");
        // T-3742: a nudge's lines run other times, with nothing to settle or place
        let mut lines = direct;
        if !edit.nudged.is_empty() {
            self.svc.note_changed(&edit.nudged);
            lines.extend(edit.nudged.iter().filter(|&&l| self.net.line_ok(l)));
            lines.sort_unstable();
            lines.dedup();
        }
        (Dirty { edges: der.edges, nodes: der.nodes, crossings: der.crossings, lines, service: svc }, searched)
    }

    /// Lines to rebuild after an edit: set directly, on track whose change they read (`Derived::moved`), stopping at a
    /// touched station, the bus lines it reached, and the ways back of their own (`Network::line_back`) over touched
    /// track (`back_watch`) or re-routed (`Touch::backs`). T-4249: a bus line's stops follow the stations near its route
    /// and the routes it crosses (T-1464), the kept stops near it (T-4080), its speed the constructed busways (T-3378):
    /// `bus::lines_touched`. `rebuild_all` (the twin tests compare with) takes every bus line and way back.
    fn lines_touched(&self, t: &super::net::Touch, der: &super::net::Derived, check_back_watch: bool) -> Vec<u32> {
        let mut lines: Vec<u32> = t.lines.clone();
        for &e in &der.moved {
            lines.extend_from_slice(self.net.lines_on_edge(e));
        }
        lines.extend(if check_back_watch { self.net.back_watch(&der.edges) } else { self.net.back_over(&der.edges) });
        lines.extend_from_slice(&t.backs);
        // T-5540: a return run routed by its own stops with no way back kept (an exact line's) is in neither
        // `lines_on_edge` (run 0) nor `back_watch` (kept returns): its built run says where it went
        if !der.moved.is_empty() {
            let net = &self.net;
            lines.extend(self.svc.lines.iter().enumerate().filter(|(l, s)| {
                s.ok && !s.is_bus() && s.live_runs() > 1 && net.line_ok(*l as u32)
                    && s.runs[1].segs.iter().any(|p| !net.d_live(p.edge()) || der.moved.binary_search(&net.d_piece(p.edge())).is_ok())
            }).map(|(l, _)| l as u32));
            lines.extend(self.lines_ending_over(net.anchors_covering(&der.moved)));
        }
        if !t.stations.is_empty() {
            for l in 0..self.net.line_count() as u32 {
                if self.net.line_ok(l)
                    && (self.net.line_stops(l).iter().any(|s| t.stations.binary_search(s).is_ok())
                        || self.net.line_runs(l).iter().any(|r| r.iter().any(|rs| t.stations.binary_search(&rs.node).is_ok())))
                {
                    lines.push(l);
                }
            }
        }
        if self.rebuild_all && (!t.stations.is_empty() || !t.lines.is_empty()) {
            lines.extend(self.net.bus_lines());
        }
        if self.rebuild_all {
            lines.extend((0..self.net.line_count() as u32).filter(|&l| self.net.line_ok(l) && self.net.line_back[l as usize].is_some()));
        }
        lines.extend(super::bus::lines_touched(&self.net, t));
        lines.sort_unstable();
        lines.dedup();
        lines
    }

    /// Whether line `l` moved for demand since `snap`: its trains, a rate by
    /// `DEMAND_TPH_EPS` or a stop-to-stop time by `DEMAND_TIME_EPS_S`.
    pub(super) fn demand_moved(&self, l: u32, snap: &RunSnap) -> bool {
        let i = l as usize;
        if i >= snap.line_ok.len() {
            return true;
        }
        if self.net.trains_of(i) != snap.tables.schedule().trains_of(i)
            || self.net.line_tph[i].iter().zip(&snap.tables.line_tph[i]).any(|(a, b)| (a - b).abs() >= DEMAND_TPH_EPS)
        {
            return true;
        }
        let Some(ls) = self.svc.lines.get_arc(i) else { return true };
        let old = snap.lines.get_arc(i);
        if old.is_some_and(|o| std::sync::Arc::ptr_eq(o, ls)) {
            return false;
        }
        (0..2).any(|r| self.net.slots().any(|lev| {
            let now = ls.stop_to_stop_safe(r, lev);
            let was = old.map_or(vec![], |s| s.stop_to_stop_safe(r, lev));
            now.len() != was.len() || now.iter().zip(&was).any(|(a, b)| (a - b).abs() >= DEMAND_TIME_EPS_S)
        }))
    }

    /// The lines a step of an edit touched, noted as changed and kept in `der` for its services (`services_begin`).
    pub(super) fn note_lines(&mut self, t: &super::net::Touch, der: &mut super::net::Derived, check_back_watch: bool) {
        der.lines = self.lines_touched(t, der, check_back_watch);
        self.svc.note_edited(&der.lines);
        // T-4231: a line whose weekend setting changed (percent or manual flag) must be re-read even
        // when its weekend rates and phases stay the same (e.g. small fleets whose rounded-up counts match).
        self.svc.note_edited(&t.weekend);
    }
}

fn collect_spread_nodes(op: &Op, out: &mut std::collections::BTreeSet<u32>) {
    match op {
        Op::Spread { node, .. } => { out.insert(*node); }
        Op::Batch(v) => v.iter().for_each(|o| collect_spread_nodes(o, out)),
        _ => {}
    }
}

/// Whether `op` gives station `node` a longer platform and changes nothing else of it but where its platforms lie.
fn only_longer(net: &Network, node: u32, d: &StationData) -> bool {
    net.station_data(node).is_some_and(|old| d.platform > old.platform && *d == StationData { platform: d.platform, at: d.at.clone(), ..old })
}

fn longer_stations(net: &Network, op: &Op, out: &mut Vec<u32>) {
    match op {
        Op::Station { node, data: Some(d) } if only_longer(net, *node, d) => out.push(*node),
        Op::Batch(v) => v.iter().for_each(|o| longer_stations(net, o, out)),
        _ => {}
    }
}

/// Whether `op` can change costs outside `Network::partial_cost` (passages, buses, buildings, stations but for a longer
/// platform, or deletions).
fn has_other_cost_op(net: &Network, op: &Op) -> bool {
    match op {
        Op::Station { node, data: Some(d) } => !only_longer(net, *node, d),
        Op::Node { data: Some(_), .. } | Op::Edge { data: Some(_), .. } | Op::Split { .. } | Op::Conns { .. } | Op::Laid(_) | Op::Outer { .. } | Op::CarryLine { .. } => false,
        Op::Batch(v) => v.iter().any(|o| has_other_cost_op(net, o)),
        _ => true,
    }
}

/// Whether `op` moves an existing station node that has a passage link (which could change `passages_cost`).
fn op_moves_linked_station(net: &Network, op: &Op) -> bool {
    if net.links.is_empty() {
        return false;
    }
    let linked = |n: u32| net.links_live().any(|[a, b]| a == n || b == n);
    match op {
        Op::Node { id, data: Some(_) } => net.node_ok(*id) && net.platform_len(*id) > 0 && linked(*id),
        Op::Station { node, data: Some(d) } => net.station_data(*node).is_some_and(|old| old.at != d.at) && linked(*node),
        Op::Batch(v) => v.iter().any(|o| op_moves_linked_station(net, o)),
        _ => false,
    }
}

/// What the flat crossings between two built pieces cost, by piece pair (`move_plan_adjust`).
fn flat_crossings_built(net: &Network, splits: &[(u32, u32)], cuts: &[super::remap::TrackRemap]) -> std::collections::BTreeMap<(u32, u32), f64> {
    let root = super::remap::TrackRemap::cut_roots(splits, cuts);
    let mut out: std::collections::BTreeMap<(u32, u32), f64> = Default::default();
    for x in &net.crossings {
        if let super::net::CrossKind::Flat(lv) = x.kind {
            if net.edge_built[x.e1 as usize] && net.edge_built[x.e2 as usize] {
                let (a, b) = (root.get(&x.e1).copied().unwrap_or(x.e1), root.get(&x.e2).copied().unwrap_or(x.e2));
                *out.entry((a.min(b), a.max(b))).or_default() += super::cost::crossing_cost(lv, net.water_mask.is_water(x.x, x.y));
            }
        }
    }
    out
}

/// `flat_crossings_built` for each of `before`'s pairs (0 where none), none without.
fn flat_crossings_of(net: &Network, before: Option<&MovePlanBefore>, cuts: &[super::remap::TrackRemap]) -> Vec<f64> {
    let Some(before) = before else { return vec![] };
    let now = flat_crossings_built(net, &before.splits, cuts);
    before.old_crossings_built.keys().map(|p| now.get(p).copied().unwrap_or(0.0)).collect()
}
