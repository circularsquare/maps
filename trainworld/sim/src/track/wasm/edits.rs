//! New ids, the low-level edits, undo and dragging a blueprint node.

use super::*;

/// Numbers per PI in `edge_pis`.
pub const EDGE_PI_N: usize = 9;

use super::super::hover::Pointed;
use super::super::net::StraightJoint;
use super::super::world::{HistoryMode, LineClick};

/// How `TrackApi::commit` records an edit in undo/redo history.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum EditHistory {
    /// Undoable edit (attaches to the preceding edit when `self.join` is on).
    Recorded,
    /// Final edit: clears undo/redo and ignores `self.join`.
    Final,
    /// Off-history follow-up: ignores `self.join` and restores `self.fleet` when no trains were bought.
    Off { with_edit: bool },
    /// The newest edit's own inverse, undoable as an edit of its own (`TrackApi::row_back`).
    PutBack,
}

/// How `TrackApi::commit` prices construction and trains.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum EditPrice {
    Paid,
    Fixed(f64),
    Replacement(f64),
}

/// Mode for `TrackApi::commit`: history, pricing, and whether a pending crossover offer is cleared.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct EditMode {
    pub(crate) history: EditHistory,
    pub(crate) price: EditPrice,
    pub(crate) clear_offer: bool,
}

impl EditMode {
    pub(crate) fn recorded() -> Self {
        Self { history: EditHistory::Recorded, price: EditPrice::Paid, clear_offer: true }
    }
    pub(crate) fn free(final_: bool) -> Self {
        Self::priced(0.0, final_)
    }
    pub(crate) fn priced(charge: f64, final_: bool) -> Self {
        let history = if final_ { EditHistory::Final } else { EditHistory::Recorded };
        Self { history, price: EditPrice::Fixed(charge), clear_offer: true }
    }
    pub(crate) fn charged() -> Self {
        Self::charged_with(0.0)
    }
    pub(crate) fn charged_with(moved: f64) -> Self {
        Self { history: EditHistory::Final, price: EditPrice::Replacement(moved), clear_offer: false }
    }
    pub(crate) fn off_history(with_edit: bool) -> Self {
        Self { history: EditHistory::Off { with_edit }, price: EditPrice::Paid, clear_offer: false }
    }
}

#[wasm_bindgen]
impl TrackApi {
    // ---- ids for new objects (claimed when the edit using them applies)
    pub fn new_line_id(&mut self) -> u32 {
        self.w.net.alloc_line()
    }

    /// T-4185: while on, every edit made takes back and makes again with the player's edit before it, so one
    /// player action that is sent as several edits is one undo. Off at the start of each action.
    pub fn join_edit(&mut self, on: bool) {
        self.join = on;
    }

    pub(super) fn done(&mut self, r: Result<EditResult, Vec<Issue>>) -> u32 {
        self.done_with(r, None, false)
    }

    /// `owed`: what services worked out before the edit touched, which counts as its own.
    fn done_with(&mut self, r: Result<EditResult, Vec<Issue>>, owed: Option<crate::track::world::Dirty>, kept_fresh: bool) -> u32 {
        self.money_short = None;
        match r {
            Ok(mut r) => {
                // (owed services move no track)
                let moved = self.w.net.refresh_held(&r.dirty.edges, &r.dirty.nodes);
                if let Some(d) = owed {
                    crate::track::world::merge_dirty(&mut r.dirty, d);
                }
                self.note_model_change(kept::ModelChange::Edit(&r.dirty, kept_fresh));
                self.note_held(&moved);
                // the app reads the rails of `dirty_edges` again
                r.dirty.edges.extend(moved.pieces);
                self.last = Some(r);
                self.issues.clear();
                self.impact = self.w.take_impact();
                0
            }
            Err(e) => {
                self.note_model_change(kept::ModelChange::Refused);
                let n = e.len() as u32;
                let _ = self.w.take_impact();
                self.impact.clear();
                self.issues = e;
                n.max(1)
            }
        }
    }

    /// Commit an edit with the given `EditMode`: one prologue (offer clear, dry guard, owed settle,
    /// fleet/time snapshot, spendable cash), one `TrackWorld::commit_edit`, and one epilogue.
    pub(crate) fn commit(&mut self, op: Op, mode: EditMode) -> u32 {
        if mode.clear_offer {
            self.crossover_offer = None;
        } else {
            self.resolved_offer();
        }
        if self.dry.is_some() {
            return self.dry_commit(op, None);
        }
        self.pay_owed();
        let fleet = self.fleet;
        let at = self.edit_start();
        let before = self.w.svc.before_edit(&self.w.net, at, None);
        let cash = self.spendable();
        let history = match mode.history {
            EditHistory::Recorded if self.join => HistoryMode::Off { with_edit: true },
            EditHistory::Recorded => HistoryMode::Recorded,
            EditHistory::Final => HistoryMode::Final,
            EditHistory::Off { with_edit } => HistoryMode::Off { with_edit },
            EditHistory::PutBack => HistoryMode::PutBack,
        };
        let mut reader = kept::PriceReader::new(&mut self.kept, &mut self.touched);
        let r = match mode.price {
            EditPrice::Paid => self.w.commit_edit(op, history, cash, &|w| trains_to_buy(w, fleet), None, Some(&mut reader)),
            EditPrice::Fixed(charge) => self.w.commit_edit(op, history, cash, &|w| trains_to_buy(w, fleet), Some(&|_, _| charge), Some(&mut reader)),
            EditPrice::Replacement(moved) => self.w.commit_edit(op, history, cash, &|w| trains_to_buy(w, fleet), Some(&|_, r| r.replacement_charge(moved)), Some(&mut reader)),
        };
        // Off-history edits buying nothing must not fill a pre-existing fleet shortfall for free (f1fc40b25).
        let restore_fleet = matches!(mode.history, EditHistory::Off { .. }) && matches!(r, Ok((_, t)) if t <= 0.0);
        // one player action sent as several edits: the app reads what all of them touched
        let first = if history == (HistoryMode::Off { with_edit: true }) { self.last.take() } else { None };
        let out = self.settle_with(r, Some(&before), true);
        if let Some(first) = first {
            match &mut self.last {
                Some(last) => crate::track::world::merge_dirty(&mut last.dirty, first.dirty),
                None => self.last = Some(first),
            }
        }
        if restore_fleet {
            self.fleet = fleet;
        }
        out
    }

    /// T-3889: a stop edit may make a line a tram line or a train line.
    fn fit_kind_op(&self, op: Op) -> Op {
        match op {
            Op::Line { id, data: Some(mut d) } => {
                self.w.net.fit_kind(id, &mut d);
                Op::Line { id, data: Some(d) }
            }
            op => op,
        }
    }

    /// An undoable edit. It pays for any trains it makes the running lines need (T-028), and is
    /// refused if the cash is short.
    pub(crate) fn run(&mut self, op: Op) -> u32 {
        let op = self.fit_kind_op(op);
        self.commit(op, EditMode::recorded())
    }

    /// T-4272: a station placed, track deleted, or line deleted on the map, answered from what it touches (`commit_local`): its services
    /// are owed, worked out after its answer (`settle_owed`), and the trains they need bought then, the cash going below
    /// zero if short (her 11-25: "thats fine to make money go negative"). `Owed::snap` keeps the pre-run line pointers,
    /// moves, and flat rate tables (T-7316); only one that sets schedules or weekend rows goes the whole way, as
    /// does one sent among several edits of one player action (`join`); neither is refused
    /// for money either, so the ghost and every click keep one rule. It constructs nothing, so it charges no construction
    /// either way: a station on constructed track was charged the re-pricing of the pieces its split left ($0.001 to
    /// $220 on her Asia save), which made it a paid edit, answered only with its rows.
    pub(super) fn run_answered(&mut self, op: Op) -> u32 {
        let op = self.fit_kind_op(op);
        self.crossover_offer = None;
        if self.dry.is_some() { return self.dry_commit(op, None); }
        if self.join {
            return self.unrefused(|a| a.run(op));
        }
        if !self.answer_first {
            return self.commit(op, EditMode::free(false));
        }
        // T-4442: train work that cannot begin again with this click owed too is finished first
        if !self.w.owed_rejoins() {
            self.pay_owed();
        }
        self.edit_start();
        match self.w.commit_local(op.clone()) {
            Ok(Local::Answered(r)) => self.settle(Ok((r, 0.0)), None),
            Ok(Local::Whole) => self.unrefused(|a| a.commit(op, EditMode::free(false))),
            Err(e) => self.settle(Err(ChargeError::Issues(e)), None),
        }
    }

    /// T-4272/T-7316: what answered edits owe worked out as the whole path's edit would have: at the end of the run,
    /// `TrackWorld` reads old trains from its pre-run snapshot only for changed lines (`before_edit`, `note_changes`,
    /// at the game time the work began), and the trains the services need are bought whatever the cash, which may go
    /// below zero as loan payments can. What they touched waits in `owed_pending` for the next edit's result or
    /// `settle_owed`. Run first in every edit, undo, redo, trial with services and reload, so each reads, pays and
    /// undoes as on the whole path.
    pub(super) fn pay_owed(&mut self) {
        debug_assert!(self.dry.is_none(), "a commit point without the dry guard");
        while self.pay_owed_step() {}
    }

    /// T-4442/T-7316: one piece of `pay_owed` (`TrackWorld::settle_owed_step_at`); whether more is left. The game time
    /// is noted when the work begins and kept through clicks owed together after it; at the end, `TrackWorld` reads old
    /// trains only for changed lines from its kept pre-run snapshot.
    fn pay_owed_step(&mut self) -> bool {
        self.settled_running |= self.w.owes_trains();
        // (another run's, worked out by a path that did not come here: `settle_owed_here`)
        let run = self.w.owed_run();
        if self.owed_from.as_ref().is_some_and(|f| f.1 != run) {
            self.owed_from = None;
        }
        let mut rises: Option<Vec<(u32, u32, u32)>> = None;
        if self.w.owes() {
            let at = match self.owed_from {
                Some((at, _)) => at,
                None => {
                    let at = self.now;
                    self.owed_from = Some((at, run));
                    at
                }
            };
            let Some(r) = self.w.settle_owed_step_at(at) else {
                return true;
            };
            self.owed_from = None;
            rises = Some(r);
        }
        // (or what a path that did not come here first worked out: no trains noted then, `settle_owed_here`)
        let Some(d) = self.w.take_owed_done() else { return false };
        self.fill_fleet(rises.as_deref(), true);
        self.note_dirty(&d);
        self.settled_demand.extend_from_slice(&d.service.demand);
        match &mut self.owed_pending {
            Some(p) => crate::track::world::merge_dirty(p, d),
            None => self.owed_pending = Some(d),
        }
        false
    }

    /// Buys what the running lines lack at the usual price, the cash going below zero if short, noted for
    /// `take_trains_bought` against the lines in `rises`. Not `paid`, the fleet is only filled.
    fn fill_fleet(&mut self, rises: Option<&[(u32, u32, u32)]>, paid: bool) {
        let fleet = self.fleet;
        let need = cars_needed(&self.w);
        let trains: f64 = (0..FLEETS).map(|k| need[k].saturating_sub(fleet[k]) as f64 * FLEET_ROWS[k].price).sum();
        if paid && trains > 0.0 {
            self.cash -= trains;
            self.trains_bought.extend(by_rise(&self.w, rises, trains));
            for k in (0..FLEETS).filter(|&k| need[k] > fleet[k]) {
                self.bought_fleets |= 1 << k;
            }
        }
        self.fleet = std::array::from_fn(|k| fleet[k].max(need[k]));
    }

    /// T-8016: a game just opened has every car its lines run (an update can make trains need longer for a round
    /// trip), so no later edit is refused for them.
    pub fn buy_missing(&mut self, paid: bool) {
        self.fill_fleet(None, paid);
    }

    /// T-4442: one piece of what answered edits owe (`pay_owed_step`), the clock worker's pieces before `settle_owed` takes
    /// in what they worked out, so a click can come between them; whether more is left.
    pub fn settle_owed_step(&mut self) -> bool {
        self.pay_owed_step()
    }

    /// T-4442/T-7316: the piece `settle_owed_step` runs next, for the clock worker's laps (`SETTLE_PIECES[0..=3]`:
    /// services, weekend copy, rates and departures, timing).
    pub fn owed_piece(&self) -> u32 {
        self.w.owed_piece()
    }

    /// T-4272: the services answered edits owe, worked out (`pay_owed`): the clock worker's first step after their
    /// answers. Whether any were worked out since the last call, here or by an edit refused for its problems or its
    /// money, an undo with nothing to take or a trial with services: noted as an edit's are, so the rows, the drawn lines
    /// and the trips follow them all the same (an edit that went ahead takes them into its own result).
    pub fn settle_owed(&mut self) -> bool {
        self.pay_owed();
        let Some(d) = self.owed_pending.take() else { return false };
        // (the answered edit's result, read as `dirty_lines` and the like, is then the whole edit's; after a preview,
        // which leaves none, it is what the services touched)
        match &mut self.last {
            Some(last) => crate::track::world::merge_dirty(&mut last.dirty, d),
            None => self.last = Some(EditResult { dirty: d, cost_before: 0.0, cost_after: 0.0, built_before: 0.0, built_after: 0.0, rise: 0.0, charge: 0.0 }),
        }
        true
    }

    /// T-4272: whether answered edits still owe their services.
    pub fn owes(&self) -> bool {
        self.w.owes()
    }

    /// T-6460: whether owed services can move a running line's trains.
    pub fn owes_trains(&self) -> bool {
        self.w.owes_trains()
    }

    /// T-4272: `owes`, or owed services already worked out whose trains bought or records touched are still for
    /// `settle_owed` and `take_trains_bought` (a reload or the Build tab's quote works them out between edits): a save
    /// waits for neither, so its ledger holds every car its fleet and cash do.
    pub fn owed_left(&self) -> bool {
        self.w.owes() || self.owed_pending.is_some() || !self.trains_bought.is_empty()
    }

    /// T-4272: the lines owed services moved for demand since the last call (`dirty_demand_lines` for an answered
    /// edit, whose own result has none).
    pub fn take_settled_demand(&mut self) -> Vec<u32> {
        let mut v = std::mem::take(&mut self.settled_demand);
        v.sort_unstable();
        v.dedup();
        v
    }

    /// T-4272: whether owed services that could move running lines' trains were worked out since the last call (their
    /// trains' trips and boarding follow then, as an edit's do).
    pub fn take_settled_running(&mut self) -> bool {
        !self.w.owes() && std::mem::take(&mut self.settled_running)
    }

    /// T-4272: the trains bought for owed services since the last call, for the ledger: line and US$M each, the line
    /// -1 where no line's own trains rose (a weekend's need).
    pub fn take_trains_bought(&mut self) -> Vec<f64> {
        std::mem::take(&mut self.trains_bought).into_iter().flat_map(|(l, v)| [if l == u32::MAX { -1.0 } else { l as f64 }, v]).collect()
    }

    /// T-4272: what the cars bought for owed services since the last call were, for the notice's noun: 1 trains (ordinary
    /// or high-speed cars), 2 trams, 3 buses, 4 boats, 5 cabins; 1 when of more than one of those, 0 when none were bought.
    pub fn take_bought_vehicle(&mut self) -> u32 {
        let f = std::mem::take(&mut self.bought_fleets);
        let mut v = (0..FLEETS).filter(|&k| f & 1 << k != 0).map(|k| FLEET_ROWS[k].vehicle);
        match v.next() {
            None => 0,
            Some(x) => if v.all(|y| y == x) { x } else { 1 },
        }
    }

    /// T-4272: off, stations and deletes go the whole way before their answer, as before (tests compare the two).
    pub fn set_answer_first(&mut self, on: bool) {
        self.answer_first = on;
    }

    // Owed services also change the rows and trips, without changing the model used for stop picks.
    pub(super) fn note_dirty(&mut self, d: &crate::track::world::Dirty) {
        self.note_dirty_with(d, false);
    }

    pub(super) fn note_dirty_with(&mut self, d: &crate::track::world::Dirty, kept_fresh: bool) {
        self.touched.note(d);
        if !kept_fresh {
            self.kept.note(d);
        }
        let s = &d.service;
        self.service_moved |= !(d.lines.is_empty() && s.rebuilt.is_empty() && s.recomputed.is_empty() && s.shared.is_empty() && s.demand.is_empty());
    }

    /// What is drawn from Construct's layout moved: its pieces, their stations and the waiting lines over them.
    pub(super) fn note_held(&mut self, moved: &HeldMoved) {
        self.touched.note_edges(&moved.pieces);
        self.touched.note_nodes(&moved.nodes);
        self.kept.note_records(&moved.pieces, &moved.nodes);
        let net = &self.w.net;
        let mut waiting = net.lines_over(&moved.pieces);
        waiting.sort_unstable();
        waiting.dedup();
        waiting.retain(|&l| net.line_ok(l) && !net.line_constructed(l));
        self.w.svc.note_edited(&waiting);
    }

    /// The game time now, from the clock worker (T-206): an edit that changes a line's departures
    /// takes effect from here, trains already running keep their places, and patterns from before
    /// are forgotten once their trains are no longer drawn.
    pub fn set_now(&mut self, t: f64) {
        self.now = t;
        self.w.svc.prune_eras(&self.w.net, t);
    }

    /// T-1071: the next edit takes effect this many game seconds after `now`, so its new trips
    /// reach the screen before anything they change is drawn (the clock worker's estimate of its
    /// own delay, at the clock's rate; 0 when paused). Used once, then back to 0.
    pub fn set_edit_lead(&mut self, s: f64) {
        self.lead = if s.is_finite() { s.max(0.0) } else { 0.0 };
    }

    /// The game time the last edit took effect (T-1071): the renderer swaps in its trips then.
    pub fn edit_time(&self) -> f64 {
        self.edit_at
    }

    pub(super) fn edit_start(&mut self) -> f64 {
        let lead = std::mem::take(&mut self.lead);
        // never before an edit still to take effect, so they reach the screen in order
        let at = if lead > 0.0 && self.edit_at > self.now + lead { self.edit_at } else { self.now + lead };
        self.edit_at = at;
        at
    }

    /// `before`: the services before the edit, for the trains running on (`note_changes`); None for an answered edit,
    /// whose services and trains are owed (`run_answered`).
    pub(super) fn settle(&mut self, r: Result<(EditResult, f64), ChargeError>, before: Option<&crate::track::service::Before>) -> u32 {
        self.settle_with(r, before, false)
    }

    pub(super) fn settle_with(&mut self, r: Result<(EditResult, f64), ChargeError>, before: Option<&crate::track::service::Before>, kept_fresh: bool) -> u32 {
        debug_assert!(self.dry.is_none(), "a commit point without the dry guard");
        self.last_trains = 0.0;
        if let (Ok(_), Some(before)) = (&r, before) {
            self.w.svc.note_changes(&self.w.net, before, self.edit_at);
        }
        match r {
            Ok((r, trains)) => {
                // T-4272: owed services worked out before the edit count as its own (a refused edit, an undo with nothing
                // to take or a trial leaves them to `settle_owed`); what a path that did not pay them first worked out
                // is paid within the edit's trains
                let mut owed = self.owed_pending.take();
                if owed.is_some() {
                    self.settled_demand.clear();
                }
                if let Some(d) = self.w.take_owed_done() {
                    if kept_fresh { self.kept.note(&d); }
                    match &mut owed {
                        Some(o) => crate::track::world::merge_dirty(o, d),
                        None => owed = Some(d),
                    }
                }
                self.cash -= r.charge + trains;
                // an answered edit's services are owed, and so are its cars: `pay_owed` buys what the running lines lack
                // once they are worked out, a shortfall from before the click included, against the need after them as
                // on the whole path (which a delete breaking a line can lower)
                if before.is_some() {
                    let need = cars_needed(&self.w);
                    self.fleet = std::array::from_fn(|k| self.fleet[k].max(need[k]));
                }
                let out = self.done_with(Ok(r), owed, kept_fresh);
                self.last_trains = trains;
                out
            }
            Err(ChargeError::Issues(e)) => self.done(Err(e)),
            Err(ChargeError::Money { need, have }) => {
                self.issues.clear();
                self.impact.clear();
                let _ = self.w.take_impact();
                self.money_short = Some((need, have));
                1
            }
        }
    }

    pub(super) fn refuse(&mut self, i: Issue) -> u32 {
        self.money_short = None;
        self.impact.clear();
        self.issues = vec![i];
        1
    }

    // ---- low-level edits (tests and tools; the drawing tool uses `add_route`)
    /// Succeed with no edit when the requested geometry already matches the current state.
    pub(super) fn noop(&mut self) -> u32 {
        self.crossover_offer = None;
        self.issues.clear();
        self.money_short = None;
        self.last = None;
        self.last_trains = 0.0;
        self.impact.clear();
        0
    }

    /// Whether the last edit was a no-op (nothing changed, no op ran).
    pub fn last_noop(&self) -> bool {
        self.last.is_none()
    }

    /// Reshape a blueprint edge (T-064) or stage a built edge's reshape into `MovePlan` (T-4864):
    /// new PIs (x, y, radius 0 = auto each), same ends and tracks. Its ramps stay where
    /// they are (`heights::keep_on_ground`). One undoable edit.
    pub fn set_edge_pis(&mut self, id: u32, pis: &[f64]) -> u32 {
        if self.edge_uses_move_plan(id) {
            return self.set_edge_pis_plan(id, pis);
        }
        match self.reshaped(id, pis) {
            Ok(Reshape { op: Op::Batch(v), .. }) if v.is_empty() => self.noop(),
            Ok(r) => match self.stations_stay(r.op, &[]) {
                Some(op) => self.run(op),
                None => self.set_edge_pis_plan(id, pis),
            },
            Err(i) => self.refuse(i),
        }
    }

    /// Add a point to a track edge (T-2951, T-4864): a plain node where (x, y) projects onto it,
    /// the shape unchanged, as a station's split leaves it; the node then drags like any other
    /// (on unmoved constructed track, splits cleanly at zero cost without disrupting running lines).
    /// On an edge already in `MovePlan`, inserts a PI into the planned alignment instead.
    /// One undoable edit.
    pub fn add_point(&mut self, id: u32, x: f64, y: f64) -> u32 {
        if !self.w.net.edge_ok(id) {
            return self.refuse(Issue::NoSuchEdge { edge: id });
        }
        if self.w.net.is_crossover_single(id) {
            return self.refuse(Issue::PointOnCrossover { edge: id });
        }
        if !x.is_finite() || !y.is_finite() {
            return self.refuse(Issue::SplitPoint { edge: id, what: Placing::Point });
        }
        if self.w.net.move_plan.touches_edge(&self.w.net, id) {
            return self.add_point_move_plan(id, x, y);
        }
        let s = self.w.net.project(id, x, y).0;
        if let Err(i) = self.w.net.split_joint(id, s) {
            return self.refuse(i.placing(Placing::Point));
        }
        let node = self.w.net.alloc_node();
        let new_edge = self.w.net.alloc_edge();
        let r = self.run(Op::Split { edge: id, s, node, new_edge });
        if r != 0 {
            self.release(&[node], &[new_edge]);
        }
        r
    }

    /// What `set_edge_pis` would do, without doing it: the layout of `preview_route`. Its
    /// polyline includes the next pieces of the stroke where a joint moves with it (T-244).
    pub fn preview_edge(&mut self, id: u32, pis: &[f64]) -> Vec<f64> {
        if self.edge_uses_move_plan(id) {
            return self.preview_edge_plan(id, pis);
        }
        self.preview_speeds.clear();
        self.preview_lanes.clear();
        self.preview_member = false;
        self.preview_marks.clear();
        self.preview_ramps.clear();
        self.preview_corners.clear();
        // T-3027: the piece's ramps as its own are laid
        let _ramps = self.w.net.edge_ok(id).then(|| geom::ramps_scope(self.w.net.edge_ramps(id)));
        let r = match self.reshaped(id, pis) {
            Ok(r) => r,
            Err(i) => {
                self.refuse(i);
                return vec![0.0; 5];
            }
        };
        let Some(op) = self.stations_stay(r.op, &[]) else {
            drop(_ramps);
            return self.preview_edge_plan(id, pis);
        };
        let pieces: Vec<u32> = r.before.into_iter().chain([id]).chain(r.after).collect();
        let (t, drawn) = self.trial_drawn(op, |_| (), |net| draw::preview_reshaped(net, &pieces, id, &r.line));
        let (drawn, corners) = drawn.unzip();
        self.preview_corners = corners.unwrap_or_default();
        let mut out = self.preview_out(t.map(|v| v.0), &r.line.v, self.w.net.fit_line(&r.line), r.tracks, r.kind);
        self.put_drawn(&mut out, 5 + 4 * r.line.v.len(), drawn);
        out
    }

    /// A blueprint edge with new PIs, its ends and tracks kept. A set radius the edit did not
    /// change stays a most (`narrow_set_radii`); one the edit set is stored as the widest that
    /// fits. A corner the edit placed or moved is laid out for the design speed (`design_corners`).
    ///
    /// A joint between two pieces of one stroke (T-244: a plain node where this edge and one
    /// other blueprint edge meet, lying on the straight between the corners either side of it)
    /// moves with a corner next to it, to the same fraction of the way between the corners, so
    /// the corner drags as it did before the stroke was cut into pieces. The other piece keeps its
    /// corners; its leg to the joint turns with it.
    pub(super) fn reshaped(&self, id: u32, pis: &[f64]) -> Result<Reshape, Issue> {
        self.reshaped_inner(id, pis, false)
    }

    pub(super) fn reshaped_inner(&self, id: u32, pis: &[f64], built_ok: bool) -> Result<Reshape, Issue> {
        let Some(mut d) = self.w.net.edge_data(id) else { return Err(Issue::NoSuchEdge { edge: id }) };
        if !built_ok && d.built {
            return Err(Issue::NodeInUse { node: d.a });
        }
        let next_pis = corners_from(pis);
        let net = &self.w.net;
        if d.pis.iter().map(|p| p.at(Lv::GROUND).quantised().corner()).eq(next_pis.iter().copied()) {
            return Ok(Reshape { op: Op::Batch(vec![]), line: line_of(net, &d, &[]), tracks: d.tracks.n(), kind: d.kind, before: None, after: None });
        }
        let old_fit = net.fit_shape(&vertices_of(net, &d, &[]));
        let old_radii = &old_fit.radius;
        let old = std::mem::replace(&mut d.pis, next_pis);
        // T-2927: street tram track shaped by hand no longer follows the street
        if d.kind == TrackKind::StreetTram {
            d.kind = TrackKind::Tram;
        }
        let same_count = old.len() == d.pis.len();
        let mut moved: Vec<(u32, f64, f64)> = vec![];
        let mut others: Vec<(u32, u32, EdgeData)> = vec![];
        // A kind that turns at its joints keeps them where the player placed them, but one whose own corner is dragged.
        let off = d.kind.spec().corner_radius.map(|_| joint_corners(net, id, &old_fit));
        if !old.is_empty() && !d.pis.is_empty() {
            let last = [old.len() - 1, d.pis.len() - 1];
            // (any corner of a wide turn at the end is dragged for the end)
            let grabbed = |w: usize| {
                let n = off.filter(|_| same_count).map_or(1, |off| off[w].max(1));
                (0..n).map(|k| if w == 0 { [k; 2] } else { last.map(|l| l - k) }).find(|&[o, p]| (old[o].x, old[o].y) != (d.pis[p].x, d.pis[p].y)).unwrap_or(if w == 0 { [0; 2] } else { last })
            };
            let ends = [(0, d.a), (1, d.b)].map(|(w, n)| (n, old[grabbed(w)[0]], d.pis[grabbed(w)[1]]));
            for (w, (node, near_old, near_new)) in ends.into_iter().enumerate() {
                if (near_old.x, near_old.y) == (near_new.x, near_new.y) || moved.iter().any(|m| m.0 == node) {
                    continue;
                }
                // (whichever corner of the turn is dragged, the straight through the joint starts at the first)
                let next_to = if off.is_some() { old[if w == 0 { 0 } else { last[0] }] } else { near_old };
                let Some((o, which, od, far, joint)) = self.free_joint(node, id, next_to, built_ok) else { continue };
                let at = match off {
                    Some(off) => (same_count && off[w] > 0).then(|| (net.node_x[node as usize] + near_new.x - near_old.x, net.node_y[node as usize] + near_new.y - near_old.y)),
                    None => joint.node_at((near_new.x, near_new.y), (far.x, far.y)),
                };
                let Some((x, y)) = at else { continue };
                moved.push((node, quant(x), quant(y)));
                others.push((o, which, od));
            }
        }
        narrow_set_radii(net, &mut d, &moved, &|k, p| !(same_count && old[k].radius == p.radius));
        let made: Vec<(usize, f64)> = (0..d.pis.len())
            .filter(|&k| !old.iter().any(|o| (o.x, o.y) == (d.pis[k].x, d.pis[k].y)))
            .map(|k| {
                let floor = if same_count {
                    let r = old_radii.get(k + 1).copied().unwrap_or(0.0);
                    if r > 0.0 { r } else { f64::INFINITY }
                } else {
                    0.0
                };
                (k, floor)
            })
            .collect();
        let cap = edit_cap(self.route_cap, self.route_kind_of(d.tracks.n()), d.kind);
        design_corners(net, &mut d, &moved, &made, cap);
        if let Some(off) = off {
            self.turn_at_ends(&mut d, id, &old, off, &moved, cap);
        }
        let line = relaid(net, id, &mut d, &moved);
        let (tracks, kind) = (d.tracks.n(), d.kind);
        if moved.is_empty() {
            return Ok(Reshape { op: Op::Batch(Op::lay(id, d).to_vec()), line, tracks, kind, before: None, after: None });
        }
        let mut ops = vec![Op::Laid(LaidEnds::of(&[id]))];
        for &(n, x, y) in &moved {
            let mut nd = net.node_data(n).ok_or(Issue::NoSuchNode { node: n })?;
            nd.x = x;
            nd.y = y;
            ops.push(Op::Node { id: n, data: Some(nd) });
        }
        let (a, b) = (d.a, d.b);
        ops.push(Op::Edge { id, data: Some(d) });
        let (mut before, mut after) = (None, None);
        for (o, which, mut od) in others {
            let joint = net.end_node(o, which);
            if joint == a {
                before = Some(o);
            } else if joint == b {
                after = Some(o);
            }
            if off.is_some() {
                let (was, off) = (od.pis.clone(), joint_corners(net, o, &net.fit_shape(&vertices_of(net, &od, &[]))));
                self.turn_at_ends(&mut od, o, &was, off, &moved, cap);
            }
            relaid(net, o, &mut od, &moved);
            ops.push(Op::Edge { id: o, data: Some(od) });
        }
        Ok(Reshape { op: Op::Batch(ops), line, tracks, kind, before, after })
    }

    /// The corners off the ends of reshaped piece `id` laid again for its new way on: `off` of `old` turned there
    /// (`joint_corners`). One the edit placed without moving the node (`moved`) stays, as a corner of the wire's own.
    fn turn_at_ends(&self, d: &mut EdgeData, id: u32, old: &[Corner], off: [usize; 2], moved: &[(u32, f64, f64)], cap: f64) {
        let net = &self.w.net;
        let goes = [d.a, d.b].map(|n| moved.iter().any(|m| m.0 == n));
        let (first, last) = (off[0], old.len() - off[1]);
        let n = d.pis.len();
        let turned = |k: usize, p: &Corner| {
            goes[0] && k < first || goes[1] && k + off[1] >= n || old[..first].iter().chain(&old[last..]).any(|o| (p.x, p.y) == (o.x, o.y))
        };
        d.pis = d.pis.iter().enumerate().filter(|&(k, p)| !turned(k, p)).map(|(_, &p)| p).collect();
        let ends = [d.a, d.b].map(|n| {
            let at = moved.iter().find(|m| m.0 == n).map_or((net.node_x[n as usize], net.node_y[n as usize]), |m| (m.1, m.2));
            (n, at)
        });
        let gets = ends.map(|(n, _)| net.port_count(n) >= 2);
        let ends = [0, 1].map(|w: usize| {
            let (n, at) = ends[w];
            let ports = &net.node_ports[n as usize];
            let ahead = ports.find(id, w as u32).is_none_or(|q| ports.side[q] == 1);
            (at, net.node_level[n as usize], net.node_heading[n as usize] + if ahead { 0.0 } else { PI }, w as u32)
        });
        let [a, b] = fresh_leads(d, ends, &d.pis, gets, net.frame().scaled(), cap);
        let made: Vec<(usize, f64)> = [a.map(|_| 0), b.map(|_| d.pis.len() + usize::from(a.is_some()))].into_iter().flatten().map(|k| (k, 0.0)).collect();
        d.pis.extend(b);
        d.pis.splice(0..0, a);
        design_corners(net, d, moved, &made, cap);
    }

    /// The other piece at a joint of a stroke (T-244) that may follow a corner of `e` next to it
    /// (`near`, before the edit): a node with no station where only `e` and one other edge meet
    /// (neither constructed unless `built_ok`), on the straight between `near` and the other
    /// piece's corner next to it. Returns
    /// that edge, which of its ends is at the joint, its data, that corner (or its far node, if it
    /// has none) and how the joint lies on the straight from `near` to it.
    pub(super) fn free_joint(&self, node: u32, e: u32, near: Corner, built_ok: bool) -> Option<(u32, u32, EdgeData, Corner, StraightJoint)> {
        let net = &self.w.net;
        let i = node as usize;
        let p = &net.node_ports[i];
        if net.port_count(node) != 2 || net.platform_len(i as u32) > 0 || (!built_ok && net.built_ports(node) > 0) {
            return None;
        }
        let (o, which) = p.ends().iter().map(|&c| (c >> 1, c & 1)).find(|&(o, _)| o != e)?;
        if net.end_node(o, 1 - which) == node {
            return None;
        }
        let od = net.edge_data(o)?;
        let far = match od.pis.len() {
            0 => {
                let (x, y) = net.line_end(o, 1 - which as usize);
                Corner::new(x, y, 0.0)
            }
            n => od.pis[if which == 0 { 0 } else { n - 1 }],
        };
        let c = p.ends().iter().copied().find(|&c| c >> 1 == e)?;
        let joint = net.straight_joint(node, c, o << 1 | which, (near.x, near.y), (far.x, far.y))?;
        Some((o, which, od, far, joint))
    }

    /// An edge's PIs for editing (T-064): per PI (`EDGE_PI_N` numbers) x, y, set radius (0 = auto),
    /// the radius the fit uses (0 = no curve), the curve's speed limit km/h (`vertex_kmh`),
    /// x, y of the middle of its curve, x, y of its reshape square (`corner_spots`).
    pub fn edge_pis(&self, id: u32) -> Vec<f64> {
        let net = &self.w.net;
        if !net.edge_ok(id) {
            return vec![];
        }
        let line = net.planned_line(&net.move_plan, id);
        let kind = net.planned_kind(&net.move_plan, id);
        let f = net.fit_line(&line);
        let ramps: Vec<(f64, f64, f64)> = geom::ramp_limits(&f.vert, net.edge_ramps(id).old).collect();
        let pis = line.corners();
        let mut out = Vec::with_capacity(pis.len() * EDGE_PI_N);
        // T-1898: high-speed track's curves are labelled up to its own cap, not 160
        let top = kind.v_cap_on(&f.vert);
        let spots = net.as_drawn(Shown::Piece(id), |net| net.corner_spots(id, &line.v, &f));
        for (i, p) in pis.iter().enumerate() {
            let rad = f.radius.get(i + 1).copied().unwrap_or(0.0);
            let (mx, my) = if rad > 0.0 && !f.pieces.is_empty() { let (x, y, _) = geom::pos_at(&f.pieces, f.vert_s[i + 1]); (x, y) } else { (p.x, p.y) };
            out.extend([p.x, p.y, p.radius, rad, vertex_kmh(&f, i + 1, top, &ramps), mx, my, spots[2 * i], spots[2 * i + 1]]);
        }
        out
    }


    /// Keeps every station and waypoint on a relaid piece where it is on the ground, at the nearest point of the new track, its stored
    /// distance along updated (`anchor_moved_op`). A built one stays within 0.5 m and on its level at its middle and
    /// both ends across all relaid pieces: `None` if one would not, so the caller stages a `MovePlan` instead. A planned
    /// one keeps its platform clear of the ends that stop it (`clamp_anchor_on_piece`), and rides on a piece that moves
    /// whole (`rigid`). Waypoints then go beside the stations (`waypoints_stay`).
    fn stations_stay(&self, op: Op, rigid: &[u32]) -> Option<Op> {
        let Op::Batch(mut ops) = op else { return Some(op) };
        let net = &self.w.net;
        let moved: Vec<(u32, f64, f64)> = ops
            .iter()
            .filter_map(|o| match o {
                Op::Node { id, data: Some(nd) } => Some((*id, nd.x, nd.y)),
                _ => None,
            })
            .collect();
        let mut slid: Vec<u32> = vec![];
        fn collect_stations(op: &Op, out: &mut Vec<u32>) {
            match op {
                Op::Station { node, .. } => out.push(*node),
                Op::Batch(v) => v.iter().for_each(|o| collect_stations(o, out)),
                _ => {}
            }
        }
        for o in &ops {
            collect_stations(o, &mut slid);
        }
        let mut relaid = vec![];
        let mut any_built = false;
        for o in &ops {
            let Op::Edge { id, data: Some(d) } = o else { continue };
            let id = *id;
            if !net.edge_ok(id) {
                continue;
            }
            let plats = net.platforms_on(id, 0.0);
            any_built |= plats.iter().any(|p| net.station_built(p.node));
            relaid.push((id, d, plats));
        }
        let stays = |id: u32, n: u32| !rigid.contains(&id) && !slid.contains(&n) && net.anchor_of(n).is_some_and(|(e, _)| e == id);
        if !any_built {
            // (a built platform may come to stand on any of them)
            let held = net.waypoint_pieces();
            relaid.retain(|(id, _, plats)| held.contains(id) && !rigid.contains(id) || plats.iter().any(|p| stays(*id, p.node)));
            if relaid.is_empty() {
                return Some(Op::Batch(ops));
            }
        }
        let fits: Vec<(u32, geom::Fit, f64)> = relaid
            .iter()
            .map(|&(id, d, _)| {
                let fit = net.fit_line(&line_of(net, d, &moved));
                let ax = fit.pieces.first().map_or(0.0, |p| p.x0);
                (id, fit, ax)
            })
            .collect();
        let nearest = |ox: f64, oy: f64| -> (f64, f64) {
            let mut best = (f64::INFINITY, 0.0);
            for (_, fit, ax) in &fits {
                let (s, dist) = geom::project(&fit.pieces, crate::track::frame::near_x(ox, *ax), oy);
                if dist < best.0 {
                    best = (dist, geom::height_at(&fit.vert, s));
                }
            }
            best
        };
        let mut extra = vec![];
        for ((id, _, plats), (_, fit, ax)) in relaid.iter().zip(&fits) {
            let id = *id;
            let old_len = net.edge_len[id as usize];
            let old_pieces = net.edge_pieces(id);
            let old_vert = net.edge_vert(id);
            for p in plats {
                let home = net.anchor_of(p.node).is_some_and(|(pe, _)| pe == id);
                let half = net.platform_len(p.node) as f64 / 2.0;
                let lo = (p.mid - half).clamp(0.0, old_len);
                let hi = (p.mid + half).clamp(0.0, old_len);
                let mid = if home { p.mid.clamp(0.0, old_len) } else { 0.5 * (lo + hi) };
                if !net.station_built(p.node) {
                    if stays(id, p.node) {
                        let (ox, oy, _) = geom::pos_at(old_pieces, mid);
                        let (s_new, dist) = geom::project(&fit.pieces, crate::track::frame::near_x(ox, *ax), oy);
                        let s_new = clamp_anchor_on_piece(net, p.node, id, s_new, fit.len);
                        let s = (s_new * 1000.0).round() / 1000.0;
                        if (s - p.mid).abs() >= 1e-6 || dist > 0.05 {
                            if let (Some(nd), Some(sd)) = (net.node_data(p.node), net.station_data(p.node)) {
                                extra.push(Self::anchor_moved_op(p.node, nd, sd, s, &fit.pieces, &fit.vert));
                            }
                        }
                    }
                    continue;
                }
                let mut s_mid = mid;
                let mut dist_mid = 0.0;
                for (k, s_old) in [lo, mid, hi].into_iter().enumerate() {
                    let (ox, oy, _) = geom::pos_at(old_pieces, s_old);
                    let old_z = geom::height_at(old_vert, s_old);
                    let (dist, new_z) = if home && k == 1 {
                        let (s_new, dist) = geom::project(&fit.pieces, crate::track::frame::near_x(ox, *ax), oy);
                        s_mid = s_new;
                        dist_mid = dist;
                        (dist, geom::height_at(&fit.vert, s_new))
                    } else {
                        nearest(ox, oy)
                    };
                    if dist > 0.5 || (new_z - old_z).abs() > 1e-6 || crate::track::cost::level_of(new_z) != crate::track::cost::level_of(old_z) {
                        return None;
                    }
                }
                if home {
                    let s = (s_mid * 1000.0).round() / 1000.0;
                    if (s - p.mid).abs() >= 1e-6 || dist_mid > 0.05 {
                        if let (Some(nd), Some(sd)) = (net.node_data(p.node), net.station_data(p.node)) {
                            extra.push(Self::anchor_moved_op(p.node, nd, sd, s, &fit.pieces, &fit.vert));
                        }
                    }
                }
            }
        }
        ops.extend(extra);
        let shapes: Vec<(u32, &geom::Fit)> = fits.iter().filter(|f| !rigid.contains(&f.0)).map(|(id, fit, _)| (*id, fit)).collect();
        ops.extend(net.waypoints_stay(&ops, &shapes));
        Some(Op::Batch(ops))
    }

    // ---- dragging a blueprint node (T-093)

    /// Move a node (a track end, a junction, a station) to (x, y), with the blueprint track that
    /// meets there. Only where every edge there is blueprint and its station, if any, is not
    /// constructed. One undoable edit; lines keep their stops and paths.
    ///
    /// The edges' PIs stay where they are, except at a node with two or more edge ends, which
    /// keeps its heading (SPEC 6.2: every end leaves along it): there each edge's first PI, the
    /// one that holds the heading, moves with the node; an edge with no PI of its own to move
    /// (none at all, or only one that also holds the far node's heading) gets a lead-in PI on the
    /// heading, as drawing does. A track end's heading follows its edge. A set radius stays a
    /// most (`narrow_set_radii`); a corner moved or added is laid out for the design speed
    /// (`design_corners`, T-1898).
    pub fn move_node(&mut self, node: u32, x: f64, y: f64) -> u32 {
        if self.nodes_use_move_plan(&[node]) {
            return self.move_nodes_plan(&[node], 0.0, 0.0, Some((node, x, y)));
        }
        match self.moved(node, x, y) {
            Ok((Op::Batch(v), ..)) if v.is_empty() => self.noop(),
            Ok((op, _, rigid)) => match self.stations_stay(op, &rigid) {
                Some(op) => self.run_move_nodes(&[node], op),
                None => self.move_nodes_plan(&[node], 0.0, 0.0, Some((node, x, y))),
            },
            Err(i) => self.refuse(i),
        }
    }

    pub(super) fn run_move_nodes(&mut self, nodes: &[u32], op: Op) -> u32 {
        if !self.turnbacks_enabled() {
            return self.run(op);
        }
        let mut touched = vec![];
        for &n in nodes {
            if self.w.net.station(n).is_some_and(|s| !s.built) {
                if let Some((e, _)) = self.w.net.anchor_of(n) {
                    if self.w.net.edge_built[e as usize] {
                        touched.push(e);
                    }
                }
                for &c in self.w.net.ports_at(n).ends() {
                    let e = c >> 1;
                    if self.w.net.edge_built[e as usize] {
                        touched.push(e);
                    }
                }
            }
        }
        fn op_station_pieces(op: &Op, nodes: &[u32], net: &Network, out: &mut Vec<u32>) {
            match op {
                Op::Station { node, data: Some(d) }
                    if nodes.contains(node) && net.station(*node).is_some_and(|s| !s.built) =>
                {
                    for crate::track::net::PlatformAt::On { piece, .. } in d.at.all() {
                        if net.edge_ok(*piece) && net.edge_built[*piece as usize] {
                            out.push(*piece);
                        }
                    }
                }
                Op::Batch(v) => v.iter().for_each(|o| op_station_pieces(o, nodes, net, out)),
                _ => {}
            }
        }
        op_station_pieces(&op, nodes, &self.w.net, &mut touched);
        if touched.is_empty() {
            return self.run(op);
        }
        touched.sort_unstable();
        touched.dedup();
        let mut lines = self.w.net.lines_over(&touched);
        lines.sort_unstable();
        lines.dedup();
        let mut waited = vec![];
        for l in lines {
            waited.extend(self.waits_for(l));
        }
        waited.sort_unstable();
        waited.dedup();
        self.commit_station_relay(vec![op], &touched, &waited, &[], |a, o| a.run(o))
    }

    /// What `move_node` would do, without doing it: `[ok (1/0), cost change US$M, edges, then
    /// per edge: vertex count, per vertex x, y (the middle of its curve), radius used, km/h, then
    /// sample count and the polyline as x, y, height triples]`. `issue_kinds()` holds the
    /// problems when not ok.
    pub fn preview_move_node(&mut self, node: u32, x: f64, y: f64) -> Vec<f64> {
        if self.nodes_use_move_plan(&[node]) {
            return self.preview_move_nodes_plan(&[node], 0.0, 0.0, Some((node, x, y)));
        }
        self.preview_speeds.clear();
        self.preview_lanes.clear();
        self.preview_member = false;
        self.preview_marks.clear();
        let (op, shapes, rigid) = match self.moved(node, x, y) {
            Ok(v) => v,
            Err(i) => {
                self.refuse(i);
                return vec![0.0; 3];
            }
        };
        let Some(op) = self.stations_stay(op, &rigid) else {
            return self.preview_move_nodes_plan(&[node], 0.0, 0.0, Some((node, x, y)));
        };
        self.preview_moved(op, shapes)
    }

    /// `shapes`: each changed edge's id, line and its kind of track (T-1898: its
    /// curves' speeds go up to 320, not 160).
    pub(super) fn preview_moved(&mut self, op: Op, shapes: Vec<Moved>) -> Vec<f64> {
        let ids: Vec<u32> = shapes.iter().map(|s| s.0).collect();
        let (r, drawn) = self.trial_drawn(op, |_| (), |net| ids.iter().map(|&e| draw::preview_route_pieces(net, &[e])).collect::<Vec<_>>());
        let r = r.map(|v| v.0);
        self.preview_marks = trial_crossings(&r);
        let (ok, cost) = match &r {
            Ok(r) => (1.0, r.cost_after - r.cost_before),
            Err(_) => (0.0, 0.0),
        };
        self.done(r.map(|mut r| {
            r.dirty = Default::default();
            r
        }));
        self.last = None;
        let mut out = vec![ok, cost, shapes.len() as f64];
        let mut speeds: Vec<f32> = vec![];
        let mut lanes: Vec<u8> = vec![];
        let mut member = false;
        let mut had_pts = false;
        let mut drawn = drawn.unwrap_or_default().into_iter();
        for (_, line, kind, tracks, rs) in &shapes {
            let f = self.w.net.fit_line(line);
            out.push(line.v.len() as f64);
            vertex_rows(&f, &line.v, &mut out, kind.v_cap_on(&f.vert), rs.old);
            let d = drawn.next().filter(|d| !d.0.is_empty());
            let (pts, sp, ln, mem) = match d {
                Some(d) => d,
                None => {
                    let mut pts = vec![];
                    render_samples(&f.pieces, &f.vert, &mut pts);
                    let sp = render_speeds(&f.pieces, &f.vert, kind.v_cap_on(&f.vert), rs.old);
                    let ln = vec![lane_of(*tracks); sp.len()];
                    (pts, sp, ln, false)
                }
            };
            if !pts.is_empty() {
                if had_pts {
                    speeds.push(-1.0);
                    lanes.push(0);
                }
                had_pts = true;
                speeds.extend(sp);
                lanes.extend(ln);
                member |= mem;
            }
            out.push((pts.len() / 3) as f64);
            out.extend(pts);
        }
        self.preview_speeds = speeds;
        self.preview_lanes = lanes;
        self.preview_member = member;
        out
    }

    /// The edit moving `node` to (x, y) (`move_node`), each changed edge's line, and the edges that move whole.
    pub(super) fn moved(&self, node: u32, x: f64, y: f64) -> Result<(Op, Vec<Moved>, Vec<u32>), Issue> {
        let Some(nd) = self.w.net.node_data(node) else { return Err(Issue::NoSuchNode { node }) };
        self.moved_by(&[node], quant(x) - nd.x, quant(y) - nd.y)
    }

    /// Move several blueprint nodes together by (dx, dy) (T-475), as one undoable edit: track
    /// between two of them keeps its shape, shifted whole; track from one of them to a node that
    /// stays reshapes as `move_node` does. Every node must be movable (`move_node`'s rule).
    pub fn move_nodes(&mut self, nodes: &[u32], dx: f64, dy: f64) -> u32 {
        if self.nodes_use_move_plan(nodes) {
            return self.move_nodes_plan(nodes, dx, dy, None);
        }
        match self.moved_by(nodes, dx, dy) {
            Ok((Op::Batch(v), ..)) if v.is_empty() => self.noop(),
            Ok((op, _, rigid)) => match self.stations_stay(op, &rigid) {
                Some(op) => self.run_move_nodes(nodes, op),
                None => self.move_nodes_plan(nodes, dx, dy, None),
            },
            Err(i) => self.refuse(i),
        }
    }

    /// What `move_nodes` would do, laid out as `preview_move_node`'s answer.
    pub fn preview_move_nodes(&mut self, nodes: &[u32], dx: f64, dy: f64) -> Vec<f64> {
        if self.nodes_use_move_plan(nodes) {
            return self.preview_move_nodes_plan(nodes, dx, dy, None);
        }
        self.preview_speeds.clear();
        self.preview_lanes.clear();
        self.preview_member = false;
        self.preview_marks.clear();
        let (op, shapes, rigid) = match self.moved_by(nodes, dx, dy) {
            Ok(v) => v,
            Err(i) => {
                self.refuse(i);
                return vec![0.0; 3];
            }
        };
        let Some(op) = self.stations_stay(op, &rigid) else {
            return self.preview_move_nodes_plan(nodes, dx, dy, None);
        };
        self.preview_moved(op, shapes)
    }

    /// T-4037: anchor `node` (on piece `e`, its platforms' middle at `mid`) slid toward its place moved by (dx, dy): to
    /// the nearest point of its piece, kept between its neighbours (the stations either side of it on the piece, or as
    /// near the piece's ends as a platform may come, `check_anchor`'s room), so it never passes another station and
    /// no path changes. T-5067: filters neighbours to anchors sharing at least one track `key`. T-5446: on the piece's
    /// way `way` as this edit leaves it; `moved`, the middles of anchors this edit has slid already, which count where
    /// they go.
    fn slid_inner(&self, node: u32, e: u32, mid: f64, dx: f64, dy: f64, way: &Way, moved: &[(u32, f64)]) -> Result<(Op, f64), Issue> {
        let net = &self.w.net;
        let (Some(nd), Some(sd)) = (net.node_data(node), net.station_data(node)) else { return Err(Issue::NoSuchNode { node }) };
        let s = way.project(nd.x + dx, nd.y + dy);
        let half = net.platform_len(node) as f64 / 2.0;
        let reach = |which: u32| {
            let o = net.end_node(e, which);
            if net.platform_len(o) > 0 { net.platform_reach(o) } else { 0.0 }
        };
        // (2 mm inside the checks' bounds, as a middle is kept to the mm)
        let (mut lo, mut hi) = (half + reach(0) + 1.002, way.len - half - reach(1) - 1.002);
        let keys = net.anchor_keys(node, e);
        for p in net.platforms_on(e, 0.0) {
            if p.node == node || !p.keys.iter().any(|k| keys.contains(k)) {
                continue;
            }
            let at = if net.anchor_of(p.node).is_some_and(|(pe, _)| pe == e) {
                moved.iter().find(|x| x.0 == p.node).map_or(p.mid, |x| x.1)
            } else {
                p.mid
            };
            let gap = half + net.platform_len(p.node) as f64 / 2.0 + 0.002;
            if at < mid {
                lo = lo.max(at + gap);
            } else {
                hi = hi.min(at - gap);
            }
        }
        let s = if lo > hi { mid } else { (s.clamp(lo, hi) * 1000.0).round() / 1000.0 };
        Ok((Self::anchor_moved_op(node, nd, sd, s, way.pieces, way.vert), s))
    }

    pub(super) fn anchor_moved_op(node: u32, nd: NodeData, mut sd: StationData, s: f64, pieces: &[geom::Piece], vert: &[[f64; 2]]) -> Op {
        let (x, y, _) = geom::pos_at(pieces, s);
        let level = crate::track::cost::level_of(geom::height_at(vert, s));
        for a in sd.at.all_mut() {
            if let crate::track::net::PlatformAt::On { along: crate::track::net::Where::Mid(m), .. } = a {
                *m = s;
            }
        }
        Op::Batch(vec![Op::Node { id: node, data: Some(NodeData { x: quant(x), y: quant(y), level, ..nd }) }, Op::Station { node, data: Some(sd) }])
    }

    /// T-4037, T-5446: the stations inside pieces (anchors) of `nodes`, moved by (dx, dy) alone or with others alike: each
    /// slides along its piece (`slid_inner`), except one whose piece moves whole (both its ends in `kept`, the nodes
    /// that move freely), which rides with it (`TrackWorld::anchor_follow_ops`). As for a station at a node, a built one
    /// moves only into the move plan (`built_ok`). On one piece the one in front slides first, so the one behind
    /// keeps clear of where it goes, not where it was. `reshaped`: the pieces this edit lays again and their new
    /// lines; an anchor on one slides on its new way, its middle kept from the piece's a end as on any piece.
    fn anchors_slid(&self, nodes: &[u32], kept: &[u32], dx: f64, dy: f64, built_ok: bool, reshaped: &[(u32, &Line)]) -> Result<Vec<Op>, Issue> {
        let net = &self.w.net;
        // (piece, how far along it the anchor heads, its middle, node)
        let mut todo: Vec<(u32, f64, f64, u32)> = vec![];
        let mut fits: Vec<(u32, geom::Fit)> = vec![];
        for &node in nodes {
            let Some((e, mid)) = net.anchor_of(node) else { continue };
            if !built_ok && net.station_built(node) {
                return Err(Issue::NodeInUse { node });
            }
            if kept.contains(&net.end_node(e, 0)) && kept.contains(&net.end_node(e, 1)) {
                continue;
            }
            if !fits.iter().any(|f| f.0 == e) {
                if let Some(&(_, line)) = reshaped.iter().find(|r| r.0 == e) {
                    fits.push((e, net.fit_line(line)));
                }
            }
            let Some(nd) = net.node_data(node) else { return Err(Issue::NoSuchNode { node }) };
            let ahead = Way::of(net, e, &fits).project(nd.x + dx, nd.y + dy) - mid;
            todo.push((e, ahead, mid, node));
        }
        // the one in front first: furthest along its heading
        todo.sort_by(|p, q| p.0.cmp(&q.0).then((q.2 * q.1.signum()).total_cmp(&(p.2 * p.1.signum()))));
        let (mut ops, mut moved) = (vec![], vec![]);
        for (e, _, mid, node) in todo {
            let (op, s) = self.slid_inner(node, e, mid, dx, dy, &Way::of(net, e, &fits), &moved)?;
            moved.push((node, s));
            ops.push(op);
        }
        Ok(ops)
    }

    /// The edit moving `nodes` by (dx, dy), each changed edge's line, and the edges that move whole.
    pub(super) fn moved_by(&self, nodes: &[u32], dx: f64, dy: f64) -> Result<(Op, Vec<Moved>, Vec<u32>), Issue> {
        self.moved_by_inner(nodes, dx, dy, None, false)
    }

    /// `moved_by` parameterized by `built_ok`, also returning the edges shifted rigidly (both ends moved). `ways`: the way,
    /// rad, of the track the nodes stand on before the move and after it, where it turns: the corners holding their
    /// heading turn with it. A planned branch's joint moves with its piece where both the piece's ends do.
    pub(super) fn moved_by_inner(&self, nodes: &[u32], dx: f64, dy: f64, ways: Option<(f64, f64)>, built_ok: bool) -> Result<(Op, Vec<Moved>, Vec<u32>), Issue> {
        let net = &self.w.net;
        let turn = ways.map_or(0.0, |(was, now)| geom::wrap(now - was));
        let all = nodes;
        let mut kept: Vec<u32> = nodes.iter().copied().filter(|&n| net.anchor_of(n).is_none()).collect();
        let ridden: Vec<u32> = kept
            .iter()
            .filter(|&&n| net.node_ok(n))
            .flat_map(|&n| net.node_ports[n as usize].ends())
            .filter(|&&c| kept.contains(&net.end_node(c >> 1, 1 - (c & 1))))
            .flat_map(|&c| net.joints_on(c >> 1))
            .collect();
        kept.extend(ridden);
        let nodes = &kept[..];
        let mut ops = vec![];
        // (the pieces reshaped, not moved whole: their index in `shapes`)
        let mut reshaped: Vec<(u32, usize)> = vec![];
        let mut moves: Vec<(u32, f64, f64)> = vec![];
        for &node in nodes {
            let Some(mut nd) = net.node_data(node) else { return Err(Issue::NoSuchNode { node }) };
            let i = node as usize;
            if !built_ok && (net.built_ports(node) > 0 || (net.platform_len(i as u32) > 0 && net.station_built(i as u32))) {
                return Err(Issue::NodeInUse { node });
            }
            if moves.iter().any(|m| m.0 == node) {
                continue;
            }
            nd.x = quant(nd.x + dx);
            nd.y = quant(nd.y + dy);
            moves.push((node, nd.x, nd.y));
            ops.push(Op::Node { id: node, data: Some(nd) });
        }
        if quant(dx) == 0.0 && quant(dy) == 0.0 && turn == 0.0 {
            for &node in all {
                if net.anchor_of(node).is_none() {
                    continue;
                }
                if !built_ok && net.station_built(node) {
                    return Err(Issue::NodeInUse { node });
                }
                if net.node_data(node).is_none() {
                    return Err(Issue::NoSuchNode { node });
                }
            }
            let mut shapes = vec![];
            let mut done: Vec<u32> = vec![];
            for &(node, _, _) in &moves {
                for &c in net.node_ports[node as usize].ends() {
                    let e = c >> 1;
                    if done.contains(&e) {
                        continue;
                    }
                    done.push(e);
                    let Some(d) = net.edge_data(e) else { continue };
                    shapes.push((e, line_of(net, &d, &[]), d.kind, d.tracks.n(), Ramps::of(d.ramp, d.kind)));
                }
            }
            return Ok((Op::Batch(vec![]), shapes, vec![]));
        }
        let moving = |n: u32| moves.iter().any(|m| m.0 == n);
        // A joint's stored heading is averaged with its branch's way, which is still the old one where the piece turned.
        let heading = |n: u32| {
            let h = net.node_heading[n as usize];
            let along = net.blueprint_host(n).map(|(e, _, b)| geom::pos_at(net.edge_pieces(e), b.chainage()).2);
            let now = ways.filter(|_| moving(n)).map(|w| w.1).or(along);
            now.map_or(h, |way| if (way - h).cos() < 0.0 { way + PI } else { way })
        };
        let mut shapes = vec![];
        let mut rigid = vec![];
        let mut done: Vec<u32> = vec![];
        for &(node, x, y) in &moves {
            let i = node as usize;
            let ports = &net.node_ports[i];
            let h = heading(node);
            // A node where two or more edge ends meet keeps its heading; a track end's follows.
            let keep = net.port_count(node) >= 2;
            for (k, &c) in ports.ends().iter().enumerate() {
                let (e, which) = (c >> 1, c & 1);
                if done.contains(&e) {
                    continue;
                }
                done.push(e);
                let Some(mut d) = net.edge_data(e) else { continue };
                if moving(net.end_node(e, 1 - which)) {
                    // both ends move: the whole stretch shifts
                    for p in &mut d.pis {
                        p.x = quant(p.x + dx);
                        p.y = quant(p.y + dy);
                    }
                    rigid.push(e);
                    if !d.ramps.is_empty() {
                        let now = net.fit_shape(&vertices_of(net, &d, &moves)).len;
                        heights::rescale(&mut d.ramps, net.edge_len[e as usize], now);
                    }
                    shapes.push((e, line_of(net, &d, &moves), d.kind, d.tracks.n(), Ramps::of(d.ramp, d.kind)));
                    ops.push(Op::Edge { id: e, data: Some(d) });
                    continue;
                }
                let far = net.end_node(e, 1 - which);
                let fi = far as usize;
                let (fx, fy) = (net.node_x[fi], net.node_y[fi]);
                let far_keep = net.port_count(far) >= 2;
                let old_fit = net.fit_shape(&vertices_of(net, &d, &[]));
                let old_radii = &old_fit.radius;
                // PIs from the moved node outwards
                let mut v = std::mem::take(&mut d.pis);
                let mut old_r: Vec<f64> = (0..v.len())
                    .map(|j| {
                        let r = old_radii.get(j + 1).copied().unwrap_or(0.0);
                        if r > 0.0 { r } else { f64::INFINITY }
                    })
                    .collect();
                if which == 1 {
                    v.reverse();
                    old_r.reverse();
                }
                let leave = if ports.side[k] == 1 { h } else { h + PI };
                // which of `v` this edit placed or moved, with its pre-edit radius (0 for new lead-ins)
                let mut made: Vec<Option<f64>> = vec![None; v.len()];
                let scaled = net.frame().scaled();
                let cap = edit_cap(self.route_cap, self.route_kind_of(d.tracks.n()), d.kind).max(min_centre_radius(d.kind.spec().min_radius, d.tracks.outer_off_m()));
                let turns_at_ends = d.kind.spec().corner_radius.is_some();
                if turns_at_ends {
                    let mut off = joint_corners(net, e, &old_fit);
                    if which == 1 {
                        off.reverse();
                    }
                    let stay = off[0]..v.len() - off[1];
                    v = v[stay.clone()].to_vec();
                    old_r = old_r[stay].to_vec();
                    made = vec![None; v.len()];
                }
                if keep && !turns_at_ends && (v.len() >= 2 || (v.len() == 1 && !far_keep)) {
                    // its first PI holds the heading: it moves with the node
                    let (ox, oy) = (v[0].x - net.node_x[i], v[0].y - net.node_y[i]);
                    v[0].x = quant(v[0].x + dx + (ox * turn.cos() - oy * turn.sin() - ox));
                    v[0].y = quant(v[0].y + dy + (ox * turn.sin() + oy * turn.cos() - oy));
                    made[0] = Some(old_r[0]);
                } else {
                    // a far end keeping its heading gets a lead-in only where the edge has no PI
                    let fp = &net.node_ports[fi];
                    let side = fp.find(e, 1 - which).map_or(1, |q| fp.side[q]);
                    let fdir = if side == 1 { heading(far) } else { heading(far) + PI };
                    let ends = [((x, y), net.node_level[i], leave, which), ((fx, fy), net.node_level[fi], fdir, 1 - which)];
                    let gets = [keep, (turns_at_ends || v.is_empty()) && far_keep];
                    let [near, far] = fresh_leads(&d, ends, &v, gets, scaled, cap);
                    if let Some(p) = far {
                        v.push(p);
                        made.push(Some(0.0));
                    }
                    if let Some(p) = near {
                        v.insert(0, p);
                        made.insert(0, Some(0.0));
                    }
                }
                if which == 1 {
                    v.reverse();
                    made.reverse();
                }
                d.pis = v;
                let made: Vec<(usize, f64)> = made.into_iter().enumerate().filter_map(|(k, r)| r.map(|r| (k, r))).collect();
                design_corners(net, &mut d, &moves, &made, cap);
                let line = relaid(net, e, &mut d, &moves);
                reshaped.push((e, shapes.len()));
                shapes.push((e, line, d.kind, d.tracks.n(), Ramps::of(d.ramp, d.kind)));
                ops.push(Op::Edge { id: e, data: Some(d) });
            }
        }
        let laid: Vec<u32> = rigid.iter().copied().chain(reshaped.iter().map(|r| r.0)).collect();
        ops.push(Op::Laid(LaidEnds::of(&laid)));
        let ways: Vec<(u32, &Line)> = reshaped.iter().map(|&(e, k)| (e, &shapes[k].1)).collect();
        ops.extend(self.anchors_slid(all, &kept, dx, dy, built_ok, &ways)?);
        Ok((Op::Batch(ops), shapes, rigid))
    }

    /// What making a junction flying would cost, US$M (T-080): the flyover's price, paid at once
    /// on a constructed junction, added to the blueprint otherwise. 0 if it is flying already.
    pub fn flyover_cost(&mut self, node: u32) -> f64 {
        let Some(mut d) = self.w.net.node_data(node) else { return 0.0 };
        if d.flying {
            return 0.0;
        }
        d.flying = true;
        self.trial(Op::Node { id: node, data: Some(d) }).map_or(0.0, |r| r.cost_after - r.cost_before)
    }

    /// The preview layout shared by `preview_route` and `preview_edge`:
    /// [ok, cost, length, vertex count, cost multiplier (the track's price over its length at
    /// the base price: level and water averaged, T-085), per vertex x, y (the middle of its
    /// curve, or the vertex where it has none), radius used, km/h, then the polyline].
    ///
    /// `fit` is the alignment built.
    pub(super) fn preview_out<V: Vertex>(&mut self, r: Result<EditResult, Vec<Issue>>, verts: &[V], fit: geom::Fit, tracks: u8, kind: TrackKind) -> Vec<f64> {
        let (f, track) = self.w.preview_fit(fit, tracks, kind);
        self.preview_marks = trial_crossings(&r);
        let (roads, road_cost) = self.w.road_charge_of(&f, kind);
        let (ok, cost) = match &r {
            Ok(r) => (1.0, r.cost_after - r.cost_before),
            Err(_) => (0.0, track + road_cost),
        };
        let base = BASE_COST_PER_KM * f.len / 1000.0 * crate::track::cost::price_scale(tracks, kind);
        let mult = if base > 0.0 { track / base } else { 0.0 };
        let g = self.w.ground_metres(&f);
        self.preview_ground = [g[0], g[1], g[2], g[3], g[4], roads, road_cost];
        self.done(r.map(|mut r| {
            r.dirty = Default::default();
            r
        }));
        self.last = None;
        let mut out = vec![ok, cost, f.len, verts.len() as f64, mult];
        let old = geom::ramps().old;
        let cap = kind.v_cap_on(&f.vert);
        vertex_rows(&f, verts, &mut out, cap, old);
        render_samples(&f.pieces, &f.vert, &mut out);
        self.preview_speeds = render_speeds(&f.pieces, &f.vert, cap, old);
        self.preview_lanes = vec![lane_of(tracks); self.preview_speeds.len()];
        self.preview_ramps.clear();
        if !f.pieces.is_empty() {
            for (a, b, v) in geom::ramp_stretches(&geom::limits(&f.pieces, &f.vert, old, cap)) {
                let (x, y, _) = geom::pos_at(&f.pieces, (a + b) / 2.0);
                self.preview_ramps.extend([x, y, (v * 3.6).round()]);
            }
        }
        out
    }

    /// Curve-limited km/h per consecutive segment in the last route/edge preview polyline.
    /// Separate from its stable vertex/point layout; empty after an unrenderable refusal.
    pub fn preview_render_speeds(&self) -> Vec<f32> {
        self.preview_speeds.clone()
    }

    /// T-3027: the last route or edge preview's stretches where a ramp holds trains under the track's
    /// top speed and under its curves there (T-4349): x, y (the stretch's middle) and km/h each, for a
    /// label like a curve's.
    pub fn preview_ramp_labels(&self) -> Vec<f64> {
        self.preview_ramps.clone()
    }

    /// I-6028: the last edge preview's reshape squares, x, y per PI as `edge_pis` sends them (`corner_spots` on the
    /// trial network); empty after a refusal with nothing to draw and after a route preview.
    pub fn preview_corners(&self) -> Vec<f64> {
        self.preview_corners.clone()
    }

    // ---- undo
    pub fn can_undo(&self) -> bool {
        self.w.can_undo()
    }
    pub fn can_redo(&self) -> bool {
        self.w.can_redo()
    }
    /// T-1073: the next undo (or redo) only changes train counts or headways, so it takes effect a
    /// moment ahead like the edit it undoes.
    pub fn step_is_service(&self, redo: bool) -> bool {
        self.w.step_is_service(redo)
    }
    pub fn undo(&mut self) -> u32 {
        self.step(false)
    }
    pub fn redo(&mut self) -> u32 {
        self.step(true)
    }
    /// Take back the edit just made without leaving it on the redo stack (tries `take_back_local` first
    /// so an owed click is taken back without paying its train work; in dry mode, undoes the trial commit).
    pub fn take_back(&mut self) {
        if self.dry.is_none() && self.take_back_owed(false) {
            return;
        }
        let _ = self.step(false);
        if self.dry.is_none() { self.w.clear_redo(); }
    }
    /// The newest click taken out of the owed run, where it can be (`take_back_local`); whether it was.
    fn take_back_owed(&mut self, to_redo: bool) -> bool {
        let Some(r) = self.w.take_back_local(to_redo) else { return false };
        self.crossover_offer = None;
        if !self.w.owes() {
            self.owed_from = None;
        }
        self.done(Ok(r)) == 0
    }
    pub(super) fn step(&mut self, redo: bool) -> u32 {
        self.crossover_offer = None;
        if let Some(d) = self.dry.as_mut() {
            debug_assert!(!redo);
            if let Some(inv) = d.undo.pop() {
                d.ops.pop();
                let _ = self.w.apply_and_derive_trial(inv);
            }
            return 0;
        }
        if !redo && self.take_back_owed(true) {
            return 0;
        }
        if redo && self.answer_first {
            if let Some(r) = self.w.redo_click() {
                self.edit_start();
                return self.settle(r.map(|r| (r, 0.0)).map_err(ChargeError::Issues), None);
            }
        }
        self.pay_owed();
        let at = self.edit_start();
        if self.answer_first {
            match self.w.step_local(redo) {
                Some(Ok(Local::Answered(r))) => return self.settle(Ok((r, 0.0)), None),
                Some(Ok(Local::Whole)) => {}
                Some(Err(e)) => return self.settle(Err(ChargeError::Issues(e)), None),
                None => {
                    self.money_short = None;
                    self.issues.clear();
                    return 1;
                }
            }
        }
        let fleet = self.fleet;
        let before = self.w.svc.before_edit(&self.w.net, at, None);
        let cash = self.spendable();
        match self.w.step_paid(redo, cash, &|w| trains_to_buy(w, fleet)) {
            Some(r) => self.settle(r, Some(&before)),
            None => {
                self.money_short = None;
                self.issues.clear();
                1
            }
        }
    }

    /// The last refusal's problems as kinds the UI turns into plain words, one per line:
    /// the `Issue` variant (`GroundOverWater`, `Crossing`, `CrossingOverlap`, ...), or
    /// `Geom:<GeomIssue variant>`, or `Money:<need>:<have>` (US$M).
    pub fn issue_kinds(&self) -> String {
        if let Some((need, have)) = self.money_short {
            return format!("Money:{need:.1}:{have:.1}");
        }
        let mut v: Vec<String> = self.issues.iter().map(|i| issue_kind(&self.w.net, i)).collect();
        v.dedup();
        v.join("\n")
    }

    /// The first fault with a place still on the map after the refused edit rolled back.
    pub fn issue_nodes(&self) -> Vec<u32> {
        use Issue::*;
        let net = &self.w.net;
        let mut nodes = Vec::new();
        if self.money_short.is_some() {
            return nodes;
        }
        for issue in &self.issues {
            let target = issue.named();
            match *issue {
                StopTwice { node, .. } | StopNotStation { node, .. } | NoTrackStop { node, .. }
                | OneTrackStop { node, .. } => nodes.push(node),
                NoRoomForCrossovers { from, to, .. } => nodes.extend([from, to]),
                _ if !target.nodes().is_empty() => nodes.extend_from_slice(target.nodes()),
                _ => {
                    for &e in target.pieces() {
                        if net.edge_ok(e) {
                            nodes.extend([net.end_node(e, 0), net.end_node(e, 1)]);
                        }
                    }
                }
            }
            nodes.retain(|&n| net.node_ok(n));
            if !nodes.is_empty() {
                break;
            }
        }
        nodes
    }

    /// A question that changes nothing begins, or the settle piece of `settle_owed_step`: until `end_question` the page may
    /// call it off (`Hover::called_off`).
    pub fn begin_question(&self) {
        self.w.net.hover.begin_question();
    }

    /// Whether it was called off, so a question's answer is no answer and the train work begins again.
    pub fn end_question(&self) -> bool {
        self.w.net.hover.end_question()
    }
}

/// A preview segment's `Strokes.lane` for a track count: 0 single, 255 for anything more (a refused preview with no
/// rails to draw is one stroke).
pub(super) fn lane_of(tracks: u8) -> u8 {
    if tracks <= 1 { 0 } else { 255 }
}

/// Active state for a dry run (`TrackApi::dry`): each trial commit pushes its inverse, op, replayable mark, and placed turnbacks here.
pub(super) struct DryRun {
    mend: bool,
    pub(super) tried: bool,
    undo: Vec<Op>,
    ops: Vec<(Op, bool, Vec<(u32, u32)>)>,
}

/// What a dry run (`TrackApi::dry`) returned and observed before rolling back.
pub(crate) struct DryOut<T> {
    pub(crate) value: T,
    pub(crate) issues: Vec<Issue>,
    pub(crate) rows: Vec<crate::track::world::LineImpact>,
    pub(crate) offer: bool,
}

impl TrackApi {
    /// T-5475: run `f` in dry mode so every commit point applies a checked trial instead of a real edit,
    /// then unsketch every trial commit in reverse order and restore every field mutated outside commits.
    pub(crate) fn dry<T>(&mut self, mend: bool, f: impl FnOnce(&mut Self) -> T) -> DryOut<T> {
        debug_assert!(self.dry.is_none(), "nested dry run");
        let saved = (
            std::mem::take(&mut self.issues),
            std::mem::take(&mut self.impact),
            self.money_short.take(),
            self.crossover_offer.take(),
            std::mem::take(&mut self.removal_done),
            self.placed_turnbacks.clone(),
            self.w.net.line_broken.clone(),
            self.last_click_tier,
        );
        self.dry = Some(DryRun { mend, tried: false, undo: vec![], ops: vec![] });
        let value = f(self);
        let (out_issues, rows, offer) = (std::mem::take(&mut self.issues), std::mem::take(&mut self.impact), self.crossover_offer.is_some());
        self.w.roll_back(self.dry.take().unwrap().undo.into_iter().rev(), &saved.6);
        (self.issues, self.impact, self.money_short, self.crossover_offer, self.removal_done, self.placed_turnbacks, self.last_click_tier) =
            (saved.0, saved.1, saved.2, saved.3, saved.4, saved.5, saved.7);
        DryOut { value, issues: out_issues, rows, offer }
    }

    /// `ask`, a read of what a click on `at` would do, in stretches (`Hover`): where it pauses (`pointer_paused`) the answer
    /// is none, and the same question asked again goes on from there.
    pub(super) fn pointed<T>(&mut self, at: Pointed, ask: impl Fn(&mut Self) -> T) -> T {
        let question = (at, self.turnbacks_enabled());
        let stretch = |a: &mut Self| {
            a.w.net.hover.point(question);
            let out = ask(a);
            (out, a.w.net.hover.leave())
        };
        let out = stretch(self);
        #[cfg(test)]
        let out = {
            use crate::track::hover::{pauses, Pauses};
            let mut out = out;
            while out.1 && pauses() == Pauses::Often {
                out = stretch(self);
            }
            out
        };
        out.0
    }

    /// The click on `at` itself, which takes over what a hover there has worked out.
    pub(super) fn clicked(&mut self, at: Pointed, edit: impl FnOnce(&mut Self) -> u32) -> u32 {
        if self.dry.is_some() {
            return edit(self);
        }
        self.w.net.hover.click((at, self.turnbacks_enabled()));
        let r = edit(self);
        self.w.net.hover.close();
        r
    }

    #[cfg(test)]
    pub(crate) fn kept_gen(&mut self) -> u64 { self.kept_now(); self.kept.gen }

    // Even after take_back empties the stack, line_broken is only restored on leaving dry.
    pub(super) fn untried(&self) -> bool {
        self.dry.as_ref().is_none_or(|d| !d.tried)
    }

    pub(super) fn note_dry_replayable(&mut self) {
        if let Some(last) = self.dry.as_mut().and_then(|d| d.ops.last_mut()) {
            last.1 = true;
        }
    }

    pub(super) fn note_dry_placed(&mut self, placed: &[(u32, u32)]) {
        if let Some(last) = self.dry.as_mut().and_then(|d| d.ops.last_mut()) {
            last.2.extend_from_slice(placed);
        }
    }

    pub(super) fn dry_single_op(&self) -> Option<(Op, Vec<(u32, u32)>)> {
        let d = self.dry.as_ref()?;
        (d.ops.len() == 1 && d.ops[0].1).then(|| (d.ops[0].0.clone(), d.ops[0].2.clone()))
    }

    /// T-7859: `click` on line `id`, where it only turns back the edit just made: that edit's inverse, so the line's
    /// route and every line's trains are as they were before it. Where it isn't that, or is refused, false, and the
    /// click goes on as any other; one that is no match leaves the services owed, for the click to join.
    pub(super) fn row_back(&mut self, id: u32, click: LineClick) -> bool {
        if self.join || !self.untried() {
            return false;
        }
        let Some(op) = self.w.click_undone(id, &click) else { return false };
        self.crossover_offer = None;
        let r = if self.dry.is_some() {
            self.dry_commit(op, Some(false))
        } else {
            self.pay_owed();
            self.unrefused(|a| a.commit(op, EditMode { history: EditHistory::PutBack, ..EditMode::free(false) }))
        };
        if r != 0 {
            self.issues.clear();
            if let Some(d) = self.dry.as_mut() { d.tried = false; }
        }
        r == 0
    }

    /// `mend`: the dry run's own unless given.
    fn dry_commit(&mut self, op: Op, mend: Option<bool>) -> u32 {
        let dry = self.dry.as_mut().unwrap();
        dry.tried = true;
        match self.w.dry_apply(op.clone(), mend.unwrap_or(dry.mend)) {
            Ok((inv, rows)) => {
                dry.undo.push(inv);
                dry.ops.push((op, false, vec![]));
                self.issues.clear();
                self.impact = rows;
                self.money_short = None;
                0
            }
            Err(e) => {
                let n = e.len() as u32;
                self.impact.clear();
                self.issues = e;
                n.max(1)
            }
        }
    }

    /// T-4272: `f` with no limit on what it may spend: a station or a track delete is never refused for money.
    pub(super) fn unrefused(&mut self, f: impl FnOnce(&mut Self) -> u32) -> u32 {
        let was = std::mem::replace(&mut self.unlimited, true);
        let r = f(self);
        self.unlimited = was;
        r
    }
}

/// T-4272/T-7316: `trains` US$M bought for owed services, shared between the changed lines whose cars rose
/// (`rises`: `(line, old_cars, new_cars)`); all to no line (`u32::MAX`) where none rose or `rises` is not known.
fn by_rise(w: &TrackWorld, rises: Option<&[(u32, u32, u32)]>, trains: f64) -> Vec<(u32, f64)> {
    let rise: Vec<(u32, f64)> = rises.map_or(vec![], |rises| {
        rises.iter().filter_map(|&(l, old, new)| {
            let d = new.saturating_sub(old) as f64 * FLEET_ROWS[fleet_kind(&w.net, l as usize)].price;
            (d > 0.0).then_some((l, d))
        }).collect()
    });
    let all: f64 = rise.iter().map(|e| e.1).sum();
    if all <= 0.0 {
        return vec![(u32::MAX, trains)];
    }
    rise.into_iter().map(|(l, d)| (l, trains * d / all)).collect()
}

/// T-5446: a piece's way as an edit leaves it: as laid, or the fit of the new vertices of a piece the edit lays again.
struct Way<'a> {
    pieces: &'a [geom::Piece],
    vert: &'a [[f64; 2]],
    len: f64,
    /// the x of its a end, for the copy of a point nearest it (T-4248)
    ax: f64,
}

impl<'a> Way<'a> {
    fn of(net: &'a crate::track::net::Network, e: u32, fits: &'a [(u32, geom::Fit)]) -> Self {
        match fits.iter().find(|f| f.0 == e) {
            Some((_, f)) => Way { pieces: &f.pieces, vert: &f.vert, len: f.len, ax: f.pieces.first().map_or(0.0, |p| p.x0) },
            None => Way { pieces: net.edge_pieces(e), vert: net.edge_vert(e), len: net.edge_len[e as usize], ax: net.node_x[net.end_node(e, 0) as usize] },
        }
    }

    /// How far along it the point nearest (x, y) is, m.
    fn project(&self, x: f64, y: f64) -> f64 {
        geom::project(self.pieces, crate::track::frame::near_x(x, self.ax), y).0
    }
}

/// Chainage `s` clamped to keep anchor `m`'s platform clear of what stops it at piece `e`'s ends (2 mm inside
/// `check_anchor`'s bounds). Track that runs on over a joint gives the room it has beyond.
pub(super) fn clamp_anchor_on_piece(net: &Network, m: u32, e: u32, s: f64, len: f64) -> f64 {
    let clear = Network::platform_clear(net.platform_len(m));
    let keys = net.anchor_keys(m, e);
    let short = [0.0, net.edge_len[e as usize]].map(|end| net.platform_walk_from(e, end, &keys, clear, net.over_crossovers(m)));
    let room = |which: usize| {
        let stops = short[which].iter().flat_map(|w| &w[which].stops);
        stops.map(|p| {
            let o = net.end_node(p.piece, p.end);
            let reach = if net.platform_len(o) > 0 { net.platform_reach(o) } else { 0.0 };
            clear + 0.002 + reach - p.covered
        }).fold(0.0, f64::max)
    };
    let (lo, hi) = (room(0), len - room(1));
    if lo > hi { s.clamp(0.0, len) } else { s.clamp(lo, hi) }
}

/// An edge a move changes: its id, line, kind, track count and ramps.
pub(super) type Moved = (u32, Line, TrackKind, u8, Ramps);

/// `d`, piece `e` with new corners or its nodes `moved`: its ramps kept over the same ground and its track eases in
/// proportion. Returns its line.
fn relaid(net: &Network, e: u32, d: &mut EdgeData, moved: &[(u32, f64, f64)]) -> Line {
    let v = vertices_of(net, d, moved);
    let now = net.fit_shape(&v);
    d.tracks.rescale_eases(net.edge_len[e as usize], now.len);
    d.ramps = heights::keep_on_ground(&d.ramps, net.edge_pieces(e), &now);
    Line { v, from: net.node_level[d.a as usize], ramps: d.ramps.clone() }
}
