//! New ids, the low-level edits, undo and dragging a blueprint node.

use crate::track::net::PathEntry;
use super::*;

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
        self.money_short = None;
        match r {
            Ok(r) => {
                self.touched.note(&r.dirty);
                self.kept.note(&r.dirty);
                let s = &r.dirty.service;
                self.service_moved |= !(r.dirty.lines.is_empty() && s.rebuilt.is_empty() && s.recomputed.is_empty() && s.shared.is_empty() && s.demand.is_empty());
                self.last = Some(r);
                self.issues.clear();
                self.impact = self.w.take_impact();
                0
            }
            Err(e) => {
                let n = e.len() as u32;
                let _ = self.w.take_impact();
                self.impact.clear();
                self.issues = e;
                n.max(1)
            }
        }
    }

    /// An undoable edit. It pays for any trains it makes the running lines need (T-028), and is
    /// refused if the cash is short.
    pub(crate) fn run(&mut self, op: Op) -> u32 {
        self.crossover_offer = None;
        self.pay_owed();
        // T-3889: a stop edit may make a line a tram line or a train line
        let op = match op {
            Op::Line { id, data: Some(mut d) } => {
                self.w.net.fit_kind(id, &mut d);
                Op::Line { id, data: Some(d) }
            }
            op => op,
        };
        let fleet = self.fleet;
        let at = self.edit_start();
        let before = self.w.svc.before_edit(&self.w.net, at);
        let cash = self.spendable();
        // T-4185: the second and later edits of one player action take back with the first
        let r = if self.join {
            self.w.apply_off_history(op, cash, &|w| trains_to_buy(w, fleet), true)
        } else {
            self.w.apply_paid(op, cash, false, &|w| trains_to_buy(w, fleet))
        };
        self.settle(r, Some(&before))
    }

    /// T-4272: a station placed or track deleted on the map, answered from what it touches (`commit_local`): its services
    /// are owed, worked out after its answer (`settle_owed`), and the trains they need bought then, the cash going below
    /// zero if short (her 11-25: "thats fine to make money go negative"). One that sets a line's trains, rates, rows or
    /// twin goes the whole way, as does one sent among several edits of one player action (`join`); neither is refused
    /// for money either, so the ghost and every click keep one rule. It constructs nothing, so it charges no construction
    /// either way: a station on constructed track was charged the re-pricing of the pieces its split left ($0.001 to
    /// $220 on her Asia save), which made it a paid edit, answered only with its rows.
    pub(super) fn run_answered(&mut self, op: Op) -> u32 {
        self.crossover_offer = None;
        if self.join {
            return self.unrefused(|a| a.run(op));
        }
        if !self.answer_first {
            return self.run_free(op, false);
        }
        // T-4442: train work that cannot begin again with this click owed too is finished first
        if !self.w.owed_rejoins() {
            self.pay_owed();
        }
        self.edit_start();
        match self.w.commit_local(op.clone()) {
            Ok(Local::Answered(r)) => self.settle(Ok((r, 0.0)), None),
            Ok(Local::Whole) => self.unrefused(|a| a.run_free(op, false)),
            Err(e) => self.settle(Err(ChargeError::Issues(e)), None),
        }
    }

    /// T-4272: what answered edits owe worked out as the whole path's edit would have: the trains running now noted
    /// (`before_edit`, `note_changes`, from the game time now, as an edit with no lead takes effect), and the trains
    /// the services need bought whatever the cash, which may go below zero as loan payments can. What they touched
    /// waits in `owed_pending` for the next edit's result or `settle_owed`. Run first in every edit, undo, redo, trial
    /// with services and reload, so each reads, pays and undoes as on the whole path.
    pub(super) fn pay_owed(&mut self) {
        while self.pay_owed_step() {}
    }

    /// T-4442: one piece of `pay_owed` (`TrackWorld::settle_owed_step`); whether more is left. The trains running are
    /// noted in a piece of their own before the first, and kept through clicks owed together after it (which begin the
    /// work again), so a run's trains are noted when its train work runs, as one click's are.
    fn pay_owed_step(&mut self) -> bool {
        self.settled_running |= self.w.owes_trains();
        // (another run's, worked out by a path that did not come here: `settle_owed_here`)
        let run = self.w.owed_run();
        if self.owed_from.as_ref().is_some_and(|f| f.3 != run) {
            self.owed_from = None;
        }
        let mut had = None;
        if self.w.owes() {
            if self.owed_from.is_none() {
                let at = self.now;
                self.owed_from = Some((self.w.svc.before_edit(&self.w.net, at), line_car_value(&self.w), at, run));
                return true;
            }
            if self.w.settle_owed_step() {
                return true;
            }
            let (before, cars, at, _) = self.owed_from.take().expect("noted as the work began");
            self.w.svc.note_changes(&self.w.net, &before, at);
            had = Some(cars);
        }
        // (or what a path that did not come here first worked out: no trains noted then, `settle_owed_here`)
        let Some(d) = self.w.take_owed_done() else { return false };
        let fleet = self.fleet;
        let need = cars_needed(&self.w);
        let trains: f64 = (0..FLEETS).map(|k| need[k].saturating_sub(fleet[k]) as f64 * CAR_PRICES[k]).sum();
        if trains > 0.0 {
            self.cash -= trains;
            self.trains_bought.extend(by_rise(&self.w, had.as_deref(), trains));
            for k in (0..FLEETS).filter(|&k| need[k] > fleet[k]) {
                self.bought_fleets |= 1 << k;
            }
        }
        self.fleet = std::array::from_fn(|k| fleet[k].max(need[k]));
        self.note_dirty(&d);
        self.settled_demand.extend_from_slice(&d.service.demand);
        match &mut self.owed_pending {
            Some(p) => crate::track::world::merge_dirty(p, d),
            None => self.owed_pending = Some(d),
        }
        false
    }

    /// T-4442: one piece of what answered edits owe (`pay_owed_step`), the clock worker's pieces before `settle_owed` takes
    /// in what they worked out, so a click can come between them; whether more is left.
    pub fn settle_owed_step(&mut self) -> bool {
        self.pay_owed_step()
    }

    /// T-4442: the piece `settle_owed_step` runs next, for the clock worker's laps: 0 the trains running noted, then
    /// 1 + `TrackWorld::owed_piece`.
    pub fn owed_piece(&self) -> u32 {
        let run = self.w.owed_run();
        if self.owed_from.as_ref().map_or(true, |f| f.3 != run) { 0 } else { 1 + self.w.owed_piece() }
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
            None => self.last = Some(EditResult { dirty: d, cost_before: 0.0, cost_after: 0.0, built_before: 0.0, built_after: 0.0, charge: 0.0 }),
        }
        true
    }

    /// T-4272: whether answered edits still owe their services.
    pub fn owes(&self) -> bool {
        self.w.owes()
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
    /// or high-speed cars), 2 trams, 3 buses, 4 boats; 1 when of more than one of those, 0 when none were bought.
    pub fn take_bought_vehicle(&mut self) -> u32 {
        // by fleet: ordinary cars, high-speed cars, buses, boats, trams, small boats, large boats, articulated buses
        const VEHICLE: [u32; FLEETS] = [1, 1, 3, 4, 2, 4, 4, 3];
        let f = std::mem::take(&mut self.bought_fleets);
        let mut v = (0..FLEETS).filter(|&k| f & 1 << k != 0).map(|k| VEHICLE[k]);
        match v.next() {
            None => 0,
            Some(x) => if v.all(|y| y == x) { x } else { 1 },
        }
    }

    /// T-4272: off, stations and deletes go the whole way before their answer, as before (tests compare the two).
    pub fn set_answer_first(&mut self, on: bool) {
        self.answer_first = on;
    }

    /// What owed services worked out touched, noted as an edit's is (`done`): for the rows and patch to come, the trips.
    fn note_dirty(&mut self, d: &crate::track::world::Dirty) {
        self.touched.note(d);
        self.kept.note(d);
        let s = &d.service;
        self.service_moved |= !(d.lines.is_empty() && s.rebuilt.is_empty() && s.recomputed.is_empty() && s.shared.is_empty() && s.demand.is_empty());
    }

    /// T-3528: an edit on neither undo nor redo (`apply_unrecorded`).
    pub(super) fn run_unrecorded(&mut self, op: Op) -> u32 {
        self.run_off_history(op, false)
    }

    /// `run_unrecorded`; `with_edit`: taken back with the player's edit before it (`apply_off_history`).
    pub(super) fn run_off_history(&mut self, op: Op, with_edit: bool) -> u32 {
        self.pay_owed();
        let fleet = self.fleet;
        let at = self.edit_start();
        let before = self.w.svc.before_edit(&self.w.net, at);
        let cash = self.spendable();
        let r = self.w.apply_off_history(op, cash, &|w| trains_to_buy(w, fleet), with_edit);
        // T-3655: one that buys nothing leaves the fleet too: a save running more trains than its fleet
        // would be given the shortfall's cars by the first cap lowering on load, before the rest bring
        // what runs under the fleet
        let free = matches!(r, Ok((_, t)) if t <= 0.0);
        let out = self.settle(r, Some(&before));
        if free { self.fleet = fleet; }
        out
    }

    /// T-3378: an edit that charges nothing for construction (trains it needs still paid), final or undoable:
    /// taking a bus line off BRT, or deleting a bus line, where the lanes another BRT line shared are counted
    /// on that line again and could move the built value up by a step; a way set on built track (T-4520), which
    /// can move the built value too (`cost::tracks_share`). Undoable, it takes back with the edit before it as
    /// `run` does (T-4185).
    pub(crate) fn run_free(&mut self, op: Op, final_: bool) -> u32 {
        self.run_priced(op, 0.0, final_)
    }

    /// Run `op` with an explicit construction charge `charge` (trains still priced as usual), final or undoable.
    pub(super) fn run_priced(&mut self, op: Op, charge: f64, final_: bool) -> u32 {
        self.crossover_offer = None;
        self.pay_owed();
        let fleet = self.fleet;
        let at = self.edit_start();
        let before = self.w.svc.before_edit(&self.w.net, at);
        let cash = self.spendable();
        let fixed: &dyn Fn(&TrackWorld) -> f64 = &|_| charge;
        let r = if self.join && !final_ {
            self.w.apply_off_history_priced(op, cash, &|w| trains_to_buy(w, fleet), true, Some(fixed))
        } else {
            self.w.apply_priced(op, cash, final_, &|w| trains_to_buy(w, fleet), Some(fixed))
        };
        self.settle(r, Some(&before))
    }

    /// A final, charged edit (see the module comment), trains included.
    pub(super) fn run_charged(&mut self, op: Op) -> u32 {
        self.pay_owed();
        let fleet = self.fleet;
        let at = self.edit_start();
        let before = self.w.svc.before_edit(&self.w.net, at);
        let cash = self.spendable();
        let r = self.w.apply_paid(op, cash, true, &|w| trains_to_buy(w, fleet));
        self.settle(r, Some(&before))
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
        self.last_trains = 0.0;
        if let (Ok(_), Some(before)) = (&r, before) {
            self.w.svc.note_changes(&self.w.net, before, self.edit_at);
        }
        match r {
            Ok((mut r, trains)) => {
                // T-4272: owed services worked out before the edit count as its own (a refused edit, an undo with nothing
                // to take or a trial leaves them to `settle_owed`); what a path that did not pay them first worked out
                // is paid within the edit's trains
                if let Some(d) = self.owed_pending.take() {
                    crate::track::world::merge_dirty(&mut r.dirty, d);
                    self.settled_demand.clear();
                }
                if let Some(d) = self.w.take_owed_done() { crate::track::world::merge_dirty(&mut r.dirty, d); }
                self.cash -= r.charge + trains;
                // an answered edit's services are owed, and so are its cars: `pay_owed` buys what the running lines lack
                // once they are worked out, a shortfall from before the click included, against the need after them as
                // on the whole path (which a delete breaking a line can lower)
                if before.is_some() {
                    let need = cars_needed(&self.w);
                    self.fleet = std::array::from_fn(|k| self.fleet[k].max(need[k]));
                }
                let out = self.done(Ok(r));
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
    pub fn set_node(&mut self, id: u32, x: f64, y: f64, level: f64, flying: bool) -> u32 {
        if self.w.net.node_ok(id) && self.w.net.built_ports(id) > 0 {
            return self.refuse(Issue::NodeInUse { node: id });
        }
        self.run(Op::Node { id, data: Some(NodeData { x: quant(x), y: quant(y), level: Lv::of_levels(level), flying }) })
    }
    /// Reshape a blueprint edge (T-064) or stage a built edge's reshape into `MovePlan` (T-4864):
    /// new PIs (x, y, radius 0 = auto, level each), same ends and tracks. One undoable edit.
    pub fn set_edge_pis(&mut self, id: u32, pis: &[f64]) -> u32 {
        if self.edge_uses_move_plan(id) {
            return self.set_edge_pis_plan(id, pis);
        }
        match self.reshaped(id, pis) {
            Ok(r) => self.run(r.op),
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
        if self.w.net.move_plan.touches_edge(&self.w.net, id) {
            return self.add_point_move_plan(id, Some((x, y)));
        }
        let s = self.w.net.project(id, x, y).0;
        self.add_point_at(id, s)
    }

    /// `add_point` halfway along the edge: the track inspector's button, for a finger.
    pub fn add_point_middle(&mut self, id: u32) -> u32 {
        if !self.w.net.edge_ok(id) {
            return self.refuse(Issue::NoSuchEdge { edge: id });
        }
        if self.w.net.move_plan.touches_edge(&self.w.net, id) {
            return self.add_point_move_plan(id, None);
        }
        self.add_point_at(id, self.w.net.edge_len[id as usize] / 2.0)
    }

    fn add_point_at(&mut self, id: u32, s: f64) -> u32 {
        let net = &self.w.net;
        if let Err(i) = net.split_plan(id, s) {
            return self.refuse(i);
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
        // T-3027: the piece's ramps as its own are laid
        let _ramps = self.w.net.edge_ok(id).then(|| geom::ramps_scope(self.w.net.edge_ramps(id)));
        let r = match self.reshaped(id, pis) {
            Ok(r) => r,
            Err(i) => {
                self.refuse(i);
                return vec![0.0; 5];
            }
        };
        let t = self.w.trial(r.op);
        let mut out = self.preview_out(t, &r.verts, &[], r.tracks, r.kind);
        if r.before.is_empty() && r.after.is_empty() {
            return out;
        }
        let main = out.split_off(5 + 4 * r.verts.len());
        let main_speeds = std::mem::take(&mut self.preview_speeds);
        let joint_speed = main_speeds.first().copied().unwrap_or((V_TOP * 3.6) as f32);
        let mut speeds = vec![];
        if !r.before.is_empty() {
            let f = self.w.net.fit(&r.before);
            render_samples(&f.pieces, &f.vert, &mut out);
            speeds.extend(render_speeds(&f.pieces, &f.vert, r.kind.v_cap_on(&f.vert), geom::ramps().old));
            speeds.push(joint_speed);
        }
        out.extend(main);
        speeds.extend(main_speeds);
        if !r.after.is_empty() {
            let f = self.w.net.fit(&r.after);
            speeds.push(joint_speed);
            render_samples(&f.pieces, &f.vert, &mut out);
            speeds.extend(render_speeds(&f.pieces, &f.vert, r.kind.v_cap_on(&f.vert), geom::ramps().old));
        }
        self.preview_lanes = vec![lane_of(r.tracks); speeds.len()];
        self.preview_speeds = speeds;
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
        let Some(mut d) = self.editable(id) else { return Err(Issue::NoSuchEdge { edge: id }) };
        if !built_ok && d.built {
            return Err(Issue::NodeInUse { node: d.a });
        }
        let old = std::mem::replace(&mut d.pis, pis_from(pis));
        d.thru.clear();
        // T-2927: street tram track shaped by hand no longer follows the street
        if d.kind == TrackKind::StreetTram {
            d.kind = TrackKind::Tram;
        }
        let same_count = old.len() == d.pis.len();
        let net = &self.w.net;
        let mut moved: Vec<(u32, f64, f64)> = vec![];
        let mut others: Vec<(u32, u32, EdgeData)> = vec![];
        if !old.is_empty() && !d.pis.is_empty() {
            let ends = [(d.a, old[0], d.pis[0]), (d.b, old[old.len() - 1], d.pis[d.pis.len() - 1])];
            for (node, near_old, near_new) in ends {
                if (near_old.x, near_old.y) == (near_new.x, near_new.y) || moved.iter().any(|m| m.0 == node) {
                    continue;
                }
                let Some((o, which, od, far, t)) = self.free_joint(node, id, near_old, built_ok) else { continue };
                moved.push((node, quant(near_new.x + t * (far.x - near_new.x)), quant(near_new.y + t * (far.y - near_new.y))));
                others.push((o, which, od));
            }
        }
        narrow_set_radii(net, &mut d, &moved, &|k, p| !(same_count && old[k].radius == p.radius));
        let made: Vec<usize> = (0..d.pis.len()).filter(|&k| !old.iter().any(|o| (o.x, o.y) == (d.pis[k].x, d.pis[k].y))).collect();
        let cap = edit_cap(self.route_cap, self.route_hsr, d.kind);
        design_corners(net, &mut d, &moved, &made, cap);
        let verts = vertices_of(net, &d, &moved);
        let (tracks, kind) = (d.tracks.n(), d.kind);
        if moved.is_empty() {
            return Ok(Reshape { op: Op::Edge { id, data: Some(d) }, verts, tracks, kind, before: vec![], after: vec![] });
        }
        let mut ops = vec![];
        for &(n, x, y) in &moved {
            let mut nd = net.node_data(n).ok_or(Issue::NoSuchNode { node: n })?;
            nd.x = x;
            nd.y = y;
            ops.push(Op::Node { id: n, data: Some(nd) });
        }
        let (a, b) = (d.a, d.b);
        ops.push(Op::Edge { id, data: Some(d) });
        let (mut before, mut after) = (vec![], vec![]);
        for (o, which, od) in others {
            let mut v = vertices_of(net, &od, &moved);
            let joint = net.end_node(o, which);
            // drawn in the stroke's order: up to the joint at a, on from the joint at b
            if (joint == a) == (which == 0) {
                v.reverse();
            }
            if joint == a {
                before = v;
            } else if joint == b {
                after = v;
            }
            ops.push(Op::Edge { id: o, data: Some(od) });
        }
        Ok(Reshape { op: Op::Batch(ops), verts, tracks, kind, before, after })
    }

    /// The other piece at a joint of a stroke (T-244) that may follow a corner of `e` next to it
    /// (`near`, before the edit): a node with no station where only `e` and one other edge meet
    /// (neither constructed unless `built_ok`), on the straight between `near` and the other
    /// piece's corner next to it. Returns
    /// that edge, which of its ends is at the joint, its data, that corner (or its far node, if it
    /// has none) and how far along from `near` to it the joint lies (0..1).
    pub(super) fn free_joint(&self, node: u32, e: u32, near: Pi, built_ok: bool) -> Option<(u32, u32, EdgeData, Pi, f64)> {
        let net = &self.w.net;
        let i = node as usize;
        let p = &net.node_ports[i];
        if p.n != 2 || net.platform_len(i as u32) > 0 || (!built_ok && net.built_ports(node) > 0) {
            return None;
        }
        let (o, which) = p.ends().iter().map(|&c| (c >> 1, c & 1)).find(|&(o, _)| o != e)?;
        if !net.edge_thru[o as usize].is_empty() || net.end_node(o, 1 - which) == node {
            return None;
        }
        let od = net.edge_data(o)?;
        let far = match od.pis.len() {
            0 => {
                let f = net.end_node(o, 1 - which) as usize;
                Pi::new(net.node_x[f], net.node_y[f], 0.0, net.node_level[f])
            }
            n => od.pis[if which == 0 { 0 } else { n - 1 }],
        };
        let (dx, dy) = (far.x - near.x, far.y - near.y);
        let l = dx.hypot(dy);
        if l < 1.0 {
            return None;
        }
        let (jx, jy) = (net.node_x[i] - near.x, net.node_y[i] - near.y);
        let t = (jx * dx + jy * dy) / (l * l);
        let off = (jx * dy - jy * dx).abs() / l;
        (t > 0.0 && t < 1.0 && off < 0.05).then_some((o, which, od, far, t))
    }

    /// The other piece at a plain joint of `e` (T-1964): a node with no station where only `e` and
    /// one other edge meet, one on each side, the other not a loop. Returns that edge, which of its
    /// ends is at the joint, and its data.
    pub(super) fn plain_joint(&self, node: u32, e: u32) -> Option<(u32, u32, EdgeData)> {
        let net = &self.w.net;
        let (o, which) = net.plain_joint_other(node, e)?;
        Some((o, which, net.edge_data(o)?))
    }

    /// Join the vertex lists (each paired with its fitted radii) of consecutive pieces into one vertex list,
    /// dropping collinear level-matching joints and freezing any corner radius that re-fitting would shift.
    pub(super) fn concat_part_pis(net: &Network, parts: Vec<(Vec<Pi>, Vec<f64>)>) -> Vec<Pi> {
        let mut verts: Vec<(Pi, f64)> = vec![];
        let last = parts.len() - 1;
        let mut before: Option<Pi> = None;
        for (p, (v, r)) in parts.into_iter().enumerate() {
            if let Some(prev) = before {
                if !(prev.level == v[0].level && v[0].level == v[1].level) || !geom::near_straight(prev, v[0], v[1]) {
                    verts.push((v[0], 0.0));
                }
            }
            let keep = if p == last { v.len() } else { v.len() - 1 };
            before = v.len().checked_sub(2).map(|k| v[k]);
            verts.extend(v.into_iter().zip(r).take(keep).skip(1.min(p)));
        }
        let mut pis: Vec<Pi> = verts.iter().map(|v| v.0).collect();
        let f = net.fit(&pis);
        for j in 1..pis.len() - 1 {
            let want = verts[j].1;
            if want > 0.0 && (f.radius[j] - want).abs() > 0.01 {
                pis[j].radius = quant(want);
            }
        }
        pis
    }

    /// The PIs of edge `own` joined with the pieces in `sides` (`unjoin_near`): the shape unchanged,
    /// each corner keeping its radius, a joint dropped as a vertex where it can be.
    fn joined_pis(&self, own: &[Pi], sides: &[Vec<(u32, u32, EdgeData)>; 2]) -> Vec<Pi> {
        let net = &self.w.net;
        // the vertices of each part in the joined edge's direction, with each corner's radius
        let radii = |v: &[Pi]| net.fit(v).radius;
        let oriented = |od: &EdgeData, flip: bool| {
            let mut v = vertices_of(net, od, &[]);
            let mut r = radii(&v);
            if flip {
                v.reverse();
                r.reverse();
            }
            (v, r)
        };
        let mut parts: Vec<(Vec<Pi>, Vec<f64>)> = sides[0].iter().rev().map(|(_, which, od)| oriented(od, *which == 0)).collect();
        parts.push((own.to_vec(), radii(own)));
        parts.extend(sides[1].iter().map(|(_, which, od)| oriented(od, *which == 1)));
        // A joint is dropped as a vertex unless its level differs from a neighbour's (a ramp is
        // centred between two vertices of different levels, so dropping it would move the ramp) or
        // it is more than `JOINT_KINK_M` off the straight between its neighbours. Two pieces may meet
        // at up to twice the heading tolerance (T-1964); dropping such a joint moves the track by at
        // most `JOINT_KINK_M`, where a corner kept there would slow trains and squeeze the curves
        // beside it.
        Self::concat_part_pis(net, parts)
    }

    /// T-5418b: the stored records of edge `e` (`d`) joined with the pieces in `sides` (`Network::joined_eases`).
    fn joined_eases(&self, e: u32, d: &EdgeData, sides: &[Vec<(u32, u32, EdgeData)>; 2]) -> Option<Vec<crate::track::tracks::TrackEase>> {
        let order: Vec<_> = sides[0].iter().rev().map(|(o, which, od)| (*o, *which == 0, &od.tracks)).chain([(e, false, &d.tracks)]).chain(sides[1].iter().map(|(o, which, od)| (*o, *which == 1, &od.tracks))).collect();
        self.w.net.joined_eases(&d.tracks, &order)
    }

    /// Whether the joined shape `pis` of edge `e` and the pieces in `sides` has the heights those
    /// pieces have, each ramp where it was (`RAMP_KEPT_M`).
    fn heights_kept(&self, e: u32, sides: &[Vec<(u32, u32, EdgeData)>; 2], pis: &[Pi]) -> bool {
        let net = &self.w.net;
        let mut was: Vec<[f64; 2]> = vec![];
        let mut at = 0.0;
        let mut add = |o: u32, flip: bool| {
            let len = net.edge_len[o as usize];
            let v = net.edge_vert(o);
            if flip {
                was.extend(v.iter().rev().map(|p| [at + len - p[0], p[1]]));
            } else {
                was.extend(v.iter().map(|p| [at + p[0], p[1]]));
            }
            at += len;
        };
        for &(o, which, _) in sides[0].iter().rev() {
            add(o, which == 0);
        }
        add(e, false);
        for &(o, which, _) in &sides[1] {
            add(o, which == 1);
        }
        geom::same_profile(&was, &net.fit_edge(e, pis).vert, RAMP_KEPT_M)
    }

    /// Ops joining edge `e` with the pieces at its joints (T-244, `plain_joint`) within `reach` of
    /// chainage `s`, so something placed at `s` has room; and where `s` is on the joined edge,
    /// which keeps `e`'s id and direction. The shape is unchanged (a radius the joined fit would
    /// change is set to the one it had; a joint up to `JOINT_KINK_M` off the straight is
    /// straightened), lines through it follow. Pieces join when both are
    /// constructed or both blueprint (switched alike), with the same track count (T-624) and type
    /// (high speed or not, T-817) and speed limit (T-3405, so a limit is never lost or spread); a built piece's cost is derived from its shape, so the joined
    /// edge costs what the two did. A piece whose joining would move a ramp is left as it is (T-1917). None if no joint is that near.
    pub(super) fn unjoin_near(&self, e: u32, s: f64, reach: f64) -> Option<(Vec<Op>, f64)> {
        self.unjoin_near_after(e, s, reach, &[])
    }

    /// T-5418: `unjoin_near` after `prior`, ops of the same edit not yet applied (the joins for the other pieces a
    /// station stands on). The network does not hold what `prior` does yet, so a piece `prior` writes or deletes is
    /// neither joined nor joined onto, and every line `prior` sets is rewritten from what `prior` leaves it: joins
    /// computed one after another compose in one batch.
    pub(super) fn unjoin_near_after(&self, e: u32, s: f64, reach: f64, prior: &[Op]) -> Option<(Vec<Op>, f64)> {
        let net = &self.w.net;
        let taken = |p: u32| crate::track::world::edge_set_in(prior, p);
        let d = net.edge_data(e).filter(|_| !taken(e))?;
        if !d.thru.is_empty() {
            return None;
        }
        let len = net.edge_len[e as usize];
        let own = vertices_of(net, &d, &[]);
        // T-418: joint after joint on each side, nearest first, until the reach is clear (a
        // platform over several short segments): (edge, its end at the joint nearer `e`, data)
        let mut sides: [Vec<(u32, u32, EdgeData)>; 2] = [vec![], vec![]];
        let mut seen = vec![e];
        for (k, side) in sides.iter_mut().enumerate() {
            let mut gap = if k == 0 { s } else { len - s };
            // (`cur`'s end `end` is the joint; each piece is compared with the one before it, which is alike to `e`)
            let (mut cur, mut end) = (e, k);
            while gap < reach {
                let Some((o, which)) = net.joint_joinable(cur, end).filter(|j| !seen.contains(&j.0) && !taken(j.0)) else { break };
                let Some(od) = net.edge_data(o) else { break };
                seen.push(o);
                gap += net.edge_len[o as usize];
                (cur, end) = (o, 1 - which as usize);
                side.push((o, which, od));
            }
        }
        if sides.iter().all(|m| m.is_empty()) {
            return None;
        }
        // T-1917: a ramp is laid within the room of the legs at its two levels, so joined pieces can
        // give it more room and it moves. Pieces join only where heights stay as they are: the
        // outermost piece goes (the side reaching farther first) until they do.
        let (pis, eases) = loop {
            let pis = self.joined_pis(&own, &sides);
            if let Some(eases) = self.joined_eases(e, &d, &sides).filter(|_| self.heights_kept(e, &sides, &pis)) {
                break (pis, eases);
            }
            let far = |k: usize| sides[k].iter().map(|m| net.edge_len[m.0 as usize]).sum::<f64>() + if k == 0 { s } else { len - s };
            let k = if sides[1].is_empty() || (!sides[0].is_empty() && far(0) >= far(1)) { 0 } else { 1 };
            sides[k].pop();
            if sides.iter().all(|m| m.is_empty()) {
                return None;
            }
        };
        let s = s + sides[0].iter().map(|m| net.edge_len[m.0 as usize]).sum::<f64>();
        let a = sides[0].last().map_or(d.a, |m| net.end_node(m.0, 1 - m.1));
        let b = sides[1].last().map_or(d.b, |m| net.end_node(m.0, 1 - m.1));
        // T-3137: the joined edge's ends are its outer pieces' far ends, each track's by its slot along the joined edge
        let mut tracks = d.tracks.clone();
        tracks.set_eases(eases);
        for (k, side) in sides.iter().enumerate() {
            if let Some(m) = side.last() {
                let outer = if m.1 as usize == k { m.2.tracks.reversed() } else { m.2.tracks.clone() };
                for (t, o) in tracks.recs_mut().iter_mut().zip(outer.recs()) {
                    t.join[k] = o.join[k];
                    t.end[k] = o.end[k];
                }
            }
        }
        let joined = EdgeData { a, b, tracks, pis: pis[1..pis.len() - 1].to_vec(), built: d.built, off: d.off, thru: vec![], kind: d.kind, sep: d.sep, limit: d.limit, ramp: d.ramp, day: sides.iter().flatten().fold(d.day, |day, m| crate::track::net::earliest_day(day, m.2.day)), bundle: d.bundle };
        // each part's direction that runs the joined edge's way, and its tracks
        let mut forward: Vec<(u32, u32, &crate::track::net::Tracks)> = vec![(e, 0, &d.tracks)];
        forward.extend(sides[0].iter().map(|(o, which, od)| (*o, if *which == 1 { 0 } else { 1 }, &od.tracks)));
        forward.extend(sides[1].iter().map(|(o, which, od)| (*o, if *which == 0 { 0 } else { 1 }, &od.tracks)));
        // T-4037: the pieces in the joined edge's order, each whether it runs against it, its tracks, where it starts
        // along the joined edge and the joined edge's part its first part becomes (the cuts before it)
        let mut order: Vec<(u32, bool, &crate::track::net::Tracks, f64, u32)> = vec![];
        let (mut off, mut base) = (0.0, 0);
        let pieces = sides[0].iter().rev().map(|(o, which, od)| (*o, *which == 0, &od.tracks)).chain([(e, false, &d.tracks)]).chain(sides[1].iter().map(|(o, which, od)| (*o, *which == 1, &od.tracks)));
        for (q, flip, recs) in pieces {
            order.push((q, flip, recs, off, base));
            off += net.edge_len[q as usize];
            base += net.anchors_on(q).count() as u32;
        }
        // slot i carries on as slot i along the joined edge (T-4033: the track keeps its place)
        let joined_key = |recs: &crate::track::net::Tracks, key: u8, flip: bool| d.tracks.joined_key(recs, key, flip);
        let mut ops = vec![Op::Edge { id: e, data: Some(joined) }];
        // anchors on the pieces go along with them, at the same place, their tracks renamed
        let mut renamed: Vec<(u32, bool, &crate::track::net::Tracks)> = vec![];
        for &(q, flip, recs, off, _) in &order {
            let len = net.edge_len[q as usize];
            for m in net.anchors_on(q) {
                let Some(was) = net.station_data(m) else { continue };
                let mut sd = was.clone();
                sd.at.slots_moved(|k| joined_key(recs, k, flip));
                for a in sd.at.all_mut() {
                    if let crate::track::net::PlatformAt::On { piece, mid, .. } = a {
                        (*piece, *mid) = (e, off + if flip { len - *mid } else { *mid });
                    }
                }
                renamed.push((m, flip, recs));
                if sd != was {
                    ops.push(Op::Station { node: m, data: Some(sd) });
                }
            }
        }
        // T-5170: carry stored spread pushes across the joined pieces onto `e` at apply time (so multiple joins in one
        // batch compose sequentially without overwriting each other).
        let parts: Vec<(u32, bool, f64, f64, Vec<(u8, u8)>)> = order
            .iter()
            .map(|&(p, flip, recs, off, _)| {
                let map = recs.recs().iter().map(|r| (r.key, joined_key(recs, r.key, flip))).collect();
                (p, flip, net.edge_len[p as usize], off, map)
            })
            .collect();
        ops.push(Op::JoinSpread { target: e, parts });
        for &(o, which, _) in sides.iter().flatten() {
            ops.push(Op::Edge { id: o, data: None });
            ops.push(Op::Node { id: net.end_node(o, which), data: None });
        }
        let on_forward = |piece: u32| forward.iter().any(|f| f.0 == piece);
        let over = |path: &[PathEntry], vias: &[crate::track::vias::Via]| path.iter().any(|&p| on_forward(crate::track::net::path_edge(p))) || vias.iter().any(|v| on_forward(v.piece));
        let joined_path = |from: &[PathEntry]| {
            let mut path: Vec<PathEntry> = vec![];
            for &p in from {
                let pe = crate::track::net::path_edge(p);
                match forward.iter().find(|f| f.0 == pe) {
                    Some(&(_, fwd, recs)) => {
                        let key = joined_key(recs, crate::track::net::path_key(p), fwd == 1);
                        // T-4037: its part counted along the joined edge
                        let &(_, flip, _, _, base) = order.iter().find(|x| x.0 == pe).unwrap();
                        let (j, c) = (crate::track::net::path_part(p), net.anchors_on(pe).count() as u32);
                        let part = base + if flip { c.saturating_sub(j) } else { j };
                        let step = crate::track::net::entry_part(e, key, part, if crate::track::net::path_dir(p) == fwd { 0 } else { 1 });
                        if path.last() != Some(&step) {
                            path.push(step);
                        }
                    }
                    None => path.push(p),
                }
            }
            path
        };
        for l in 0..net.line_count() as u32 {
            if !net.line_ok(l) {
                continue;
            }
            let back_over = |b: &Option<crate::track::net::RoutedBack>| b.as_ref().is_some_and(|b| over(&b.path, &[]));
            let (mut ld, back) = match crate::track::world::last_line(prior, l) {
                Some(Some(ld)) => {
                    let back = crate::track::world::last_back(prior, l).cloned().flatten();
                    if !over(&ld.path, &ld.vias) && !back_over(&back) {
                        continue;
                    }
                    (ld.clone(), back)
                }
                None if over(net.line_path(l), net.line_vias(l)) || back_over(&net.line_back[l as usize]) => (net.line_data(l)?, net.line_back[l as usize].clone()),
                _ => continue,
            };
            // T-4929: its waypoints on those pieces go along with them, at the same place on their track
            for v in ld.vias.iter_mut() {
                if let Some(&(_, flip, recs, off, _)) = order.iter().find(|x| x.0 == v.piece) {
                    let len = net.edge_len[v.piece as usize];
                    (v.key, v.s, v.piece) = (joined_key(recs, v.key, flip), (off + if flip { len - v.s as f64 } else { v.s as f64 }) as f32, e);
                }
            }
            ld.path = joined_path(&ld.path);
            ops.push(Op::Line { id: l, data: Some(ld) });
            // (setting the line drops its kept return: it goes along with the path, T-5417)
            if let Some(b) = back {
                ops.push(Op::Back { id: l, back: Some(crate::track::net::RoutedBack { path: joined_path(&b.path), ..b }) });
            }
        }
        // T-4771: a line's platform pick at one of those anchors names its track as the platforms now do, its side along
        // the joined edge
        crate::track::world::plats_renamed_after(net, &mut ops, prior, |m, side, k| match renamed.iter().find(|x| x.0 == m) {
            Some(&(_, flip, recs)) => (side ^ flip as u8, joined_key(recs, k, flip)),
            None => (side, k),
        });
        crate::track::world::ones_flipped_after(net, &mut ops, prior, |m| renamed.iter().any(|x| x.0 == m && x.1));
        debug_assert!(!ops.iter().any(|o| matches!(o, Op::Edge { id, .. } if taken(*id))), "a join writes or deletes a piece the batch already set");
        Some((ops, s))
    }

    /// An edge as an edit starts from it. One drawn while the track ran through the clicked
    /// points (T-079) has those points as its PIs, auto radius, instead of the PIs that were
    /// fitted through them: its first reshape cuts the corners at its clicks, like any track.
    pub(super) fn editable(&self, id: u32) -> Option<EdgeData> {
        let mut d = self.w.net.edge_data(id)?;
        if !d.thru.is_empty() {
            d.pis = std::mem::take(&mut d.thru);
        }
        Some(d)
    }

    /// An edge's PIs for editing (T-064): `[drawn through its points (T-079: 1, else 0), then per
    /// PI x, y, set radius (0 = auto), level, the radius the fit uses (0 = no curve), the curve's
    /// speed limit km/h (`vertex_kmh`), x, y of the middle of its curve]`. A T-079 edge lists the
    /// points it was drawn through, with the curves they will make once it is reshaped (`editable`).
    pub fn edge_pis(&self, id: u32) -> Vec<f64> {
        let Some(mut d) = self.editable(id) else { return vec![] };
        let net = &self.w.net;
        let has_plan = if let Some((pis, kind)) = net.move_plan.edges.get(&id) {
            d.pis = pis.clone();
            d.kind = *kind;
            d.thru.clear();
            true
        } else {
            false
        };
        let mut verts = vertices_of(net, &d, &[]);
        if let Some(&(x, y, lv)) = net.move_plan.nodes.get(&d.a) {
            if let Some(v) = verts.first_mut() {
                (v.x, v.y, v.level) = (x, y, lv);
            }
        }
        if let Some(&(x, y, lv)) = net.move_plan.nodes.get(&d.b) {
            if let Some(v) = verts.last_mut() {
                (v.x, v.y, v.level) = (x, y, lv);
            }
        }
        let f = net.fit_edge(id, &verts);
        let ramps: Vec<(f64, f64, f64)> = geom::ramp_limits(&f.vert, net.edge_ramps(id).old).collect();
        let mut out = vec![(!has_plan && !net.edge_thru[id as usize].is_empty()) as u8 as f64];
        // T-1898: high-speed track's curves are labelled up to its own cap, not 160
        let top = d.kind.v_cap_on(&f.vert);
        for (i, p) in d.pis.iter().enumerate() {
            let rad = f.radius.get(i + 1).copied().unwrap_or(0.0);
            let (mx, my) = if rad > 0.0 && !f.pieces.is_empty() { let (x, y, _) = geom::pos_at(&f.pieces, f.vert_s[i + 1]); (x, y) } else { (p.x, p.y) };
            out.extend([p.x, p.y, p.radius, p.level.levels(), rad, vertex_kmh(&f, i + 1, top, &ramps), mx, my]);
        }
        out
    }


    /// Put a whole blueprint edge on one level (its ends keep theirs, with ramps), shape
    /// unchanged. One undoable edit.
    pub fn set_edge_level(&mut self, id: u32, level: f64) -> u32 {
        let Some(mut d) = self.w.net.edge_data(id) else { return self.refuse(Issue::NoSuchEdge { edge: id }) };
        if d.built {
            return self.refuse(Issue::NodeInUse { node: d.a });
        }
        for p in d.pis.iter_mut().chain(d.thru.iter_mut()) {
            p.level = Lv::of_levels(level);
        }
        self.run(Op::Edge { id, data: Some(d) })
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
            Ok((op, _)) => self.run(op),
            Err(i) => self.refuse(i),
        }
    }

    /// What `move_node` would do, without doing it: `[ok (1/0), cost change US$M, edges, then
    /// per edge: vertex count, per vertex x, y (the middle of its curve), radius used, km/h, then
    /// sample count and the polyline as x, y, height triples]`. `issue_kinds()` holds the
    /// problems when not ok.
    pub fn preview_move_node(&mut self, node: u32, x: f64, y: f64) -> Vec<f64> {
        if self.nodes_use_move_plan(&[node]) {
            return self.preview_move_nodes_plan(&[node], 0.0, 0.0, Some((node, x, y)));
        }
        let (op, shapes) = match self.moved(node, x, y) {
            Ok(v) => v,
            Err(i) => {
                self.refuse(i);
                return vec![0.0; 3];
            }
        };
        self.preview_moved(op, shapes)
    }

    /// `shapes`: each changed edge's vertices and its kind of track (T-1898: its
    /// curves' speeds go up to 320, not 160).
    pub(super) fn preview_moved(&mut self, op: Op, shapes: Vec<(Vec<Pi>, TrackKind, u8, Ramps)>) -> Vec<f64> {
        self.preview_part_lanes = shapes.iter().map(|s| lane_of(s.2)).collect();
        let r = self.w.trial(op);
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
        for (verts, kind, _, rs) in &shapes {
            let f = geom::with_ramps(*rs, || self.w.net.fit(verts));
            out.push(verts.len() as f64);
            vertex_rows(&f, verts, &mut out, kind.v_cap_on(&f.vert), rs.old);
            let mut pts = vec![];
            render_samples(&f.pieces, &f.vert, &mut pts);
            out.push((pts.len() / 3) as f64);
            out.extend(pts);
        }
        out
    }

    /// The edit moving `node` to (x, y) (`move_node`), and each changed edge's vertices.
    pub(super) fn moved(&self, node: u32, x: f64, y: f64) -> Result<(Op, Vec<(Vec<Pi>, TrackKind, u8, Ramps)>), Issue> {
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
            Ok((op, _)) => self.run(op),
            Err(i) => self.refuse(i),
        }
    }

    /// What `move_nodes` would do, laid out as `preview_move_node`'s answer.
    pub fn preview_move_nodes(&mut self, nodes: &[u32], dx: f64, dy: f64) -> Vec<f64> {
        if self.nodes_use_move_plan(nodes) {
            return self.preview_move_nodes_plan(nodes, dx, dy, None);
        }
        let (op, shapes) = match self.moved_by(nodes, dx, dy) {
            Ok(v) => v,
            Err(i) => {
                self.refuse(i);
                return vec![0.0; 3];
            }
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
        let (Some(nd), Some(mut sd)) = (net.node_data(node), net.station_data(node)) else { return Err(Issue::NoSuchNode { node }) };
        let s = way.project(nd.x + dx, nd.y + dy);
        let half = net.platform_len(node) as f64 / 2.0;
        let reach = |which: u32| {
            let o = net.end_node(e, which);
            if net.platform_len(o) > 0 { net.platform_reach(o) } else { 0.0 }
        };
        // (2 mm inside the checks' bounds, as a middle is kept to the mm)
        let (mut lo, mut hi) = (half + reach(0) + 1.002, way.len - half - reach(1) - 1.002);
        let keys: Vec<u8> = net
            .node_platforms(node)
            .filter_map(|(_, p)| match p.at() {
                Some(crate::track::net::PlatformAt::On { piece, key, .. }) if piece == e => Some(key),
                _ => None,
            })
            .collect();
        for m in net.anchors_on(e).filter(|&m| m != node) {
            let Some((_, old)) = net.anchor_of(m) else { continue };
            let at = moved.iter().find(|x| x.0 == m).map_or(old, |x| x.1);
            let shares = net.node_platforms(m).any(|(_, p)| {
                matches!(p.at(), Some(crate::track::net::PlatformAt::On { piece, key, .. }) if piece == e && keys.contains(&key))
            });
            if !shares {
                continue;
            }
            let gap = half + net.platform_len(m) as f64 / 2.0 + 0.002;
            if at < mid {
                lo = lo.max(at + gap);
            } else {
                hi = hi.min(at - gap);
            }
        }
        let s = if lo > hi { mid } else { (s.clamp(lo, hi) * 1000.0).round() / 1000.0 };
        let (x, y, _) = geom::pos_at(way.pieces, s);
        let level = crate::track::cost::level_of(geom::height_at(way.vert, s));
        for a in sd.at.all_mut() {
            if let crate::track::net::PlatformAt::On { mid: m, .. } = a {
                *m = s;
            }
        }
        Ok((Op::Batch(vec![Op::Node { id: node, data: Some(NodeData { x: quant(x), y: quant(y), level, ..nd }) }, Op::Station { node, data: Some(sd) }]), s))
    }

    /// T-4037, T-5446: the stations inside pieces (anchors) of `nodes`, moved by (dx, dy) alone or with others alike: each
    /// slides along its piece (`slid_inner`), except one whose piece moves whole (both its ends in `kept`, the nodes
    /// that move freely), which rides with it (`TrackWorld::anchor_follow_ops`). As for a station at a node, a built one
    /// moves only into the move plan (`built_ok`). On one piece the one in front slides first, so the one behind
    /// keeps clear of where it goes, not where it was. `reshaped`: the pieces this edit lays again and their new
    /// vertices; an anchor on one slides on its new way, its middle kept from the piece's a end as on any piece.
    fn anchors_slid(&self, nodes: &[u32], kept: &[u32], dx: f64, dy: f64, built_ok: bool, reshaped: &[(u32, &[Pi])]) -> Result<Vec<Op>, Issue> {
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
                if let Some(&(_, v)) = reshaped.iter().find(|r| r.0 == e) {
                    fits.push((e, net.fit_edge(e, v)));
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

    /// The edit moving `nodes` by (dx, dy), and each changed edge's vertices.
    pub(super) fn moved_by(&self, nodes: &[u32], dx: f64, dy: f64) -> Result<(Op, Vec<(Vec<Pi>, TrackKind, u8, Ramps)>), Issue> {
        self.moved_by_inner(nodes, dx, dy, false).map(|(op, shapes, _)| (op, shapes))
    }

    /// `moved_by` parameterized by `built_ok`, also returning the edges shifted rigidly (both ends moved).
    pub(super) fn moved_by_inner(&self, nodes: &[u32], dx: f64, dy: f64, built_ok: bool) -> Result<(Op, Vec<(Vec<Pi>, TrackKind, u8, Ramps)>, Vec<u32>), Issue> {
        let net = &self.w.net;
        let all = nodes;
        let kept: Vec<u32> = nodes.iter().copied().filter(|&n| net.anchor_of(n).is_none()).collect();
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
        let moving = |n: u32| moves.iter().any(|m| m.0 == n);
        let mut shapes = vec![];
        let mut rigid = vec![];
        let mut done: Vec<u32> = vec![];
        for &(node, x, y) in &moves {
            let i = node as usize;
            let ports = net.node_ports[i];
            let h = net.node_heading[i];
            // A node where two or more edge ends meet keeps its heading; a track end's follows.
            let keep = ports.n >= 2;
            for (k, &c) in ports.ends().iter().enumerate() {
                let (e, which) = (c >> 1, c & 1);
                if done.contains(&e) {
                    continue;
                }
                done.push(e);
                let Some(mut d) = self.editable(e) else { continue };
                if moving(net.end_node(e, 1 - which)) {
                    // both ends move: the whole stretch shifts
                    for p in &mut d.pis {
                        p.x = quant(p.x + dx);
                        p.y = quant(p.y + dy);
                    }
                    d.thru.clear();
                    rigid.push(e);
                    shapes.push((vertices_of(net, &d, &moves), d.kind, d.tracks.n(), Ramps::of(d.ramp, d.kind)));
                    ops.push(Op::Edge { id: e, data: Some(d) });
                    continue;
                }
                let far = net.end_node(e, 1 - which);
                let fi = far as usize;
                let (fx, fy) = (net.node_x[fi], net.node_y[fi]);
                let far_keep = net.node_ports[fi].n >= 2;
                // PIs from the moved node outwards
                let mut v = std::mem::take(&mut d.pis);
                if which == 1 {
                    v.reverse();
                }
                let leave = if ports.side[k] == 1 { h } else { h + PI };
                // which of `v` this edit placed or moved (T-1898)
                let mut made = vec![false; v.len()];
                let (scaled, cap) = (net.frame().scaled(), edit_cap(self.route_cap, self.route_hsr, d.kind));
                if keep && (v.len() >= 2 || (v.len() == 1 && !far_keep)) {
                    // its first PI holds the heading: it moves with the node
                    v[0].x = quant(v[0].x + dx);
                    v[0].y = quant(v[0].y + dy);
                    made[0] = true;
                } else {
                    // a far end keeping its heading gets a lead-in only where the edge has no PI
                    let fp = &net.node_ports[fi];
                    let side = fp.find(e, 1 - which).map_or(1, |q| fp.side[q]);
                    let fdir = if side == 1 { net.node_heading[fi] } else { net.node_heading[fi] + PI };
                    let far_lead = |t| if v.is_empty() && far_keep { lead_in_capped(fx, fy, net.node_level[fi], fdir, t, scaled, cap) } else { None };
                    let near_lead = |t| if keep { lead_in_capped(x, y, net.node_level[i], leave, t, scaled, cap) } else { None };
                    let (near, far) = end_leads(near_lead, far_lead, (x, y), (fx, fy), &v);
                    if let Some(p) = far {
                        v.push(p);
                        made.push(true);
                    }
                    if let Some(p) = near {
                        v.insert(0, p);
                        made.insert(0, true);
                    }
                }
                if which == 1 {
                    v.reverse();
                    made.reverse();
                }
                d.pis = v;
                d.thru.clear();
                let made: Vec<usize> = (0..made.len()).filter(|&k| made[k]).collect();
                design_corners(net, &mut d, &moves, &made, cap);
                reshaped.push((e, shapes.len()));
                shapes.push((vertices_of(net, &d, &moves), d.kind, d.tracks.n(), Ramps::of(d.ramp, d.kind)));
                ops.push(Op::Edge { id: e, data: Some(d) });
            }
        }
        let ways: Vec<(u32, &[Pi])> = reshaped.iter().map(|&(e, k)| (e, &shapes[k].0[..])).collect();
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
        self.w.trial(Op::Node { id: node, data: Some(d) }).map_or(0.0, |r| r.cost_after - r.cost_before)
    }

    /// The preview layout shared by `preview_route` and `preview_edge`:
    /// [ok, cost, length, vertex count, cost multiplier (the track's price over its length at
    /// the base price: level and water averaged, T-085), per vertex x, y (the middle of its
    /// curve, or the vertex where it has none), radius used, km/h, then the polyline].
    ///
    /// `shape` (T-656) is the alignment actually built where it differs from `verts`, the one the
    /// player drew (a bridge over water): it gives the polyline, length and price; `verts` gives
    /// the rows.
    pub(super) fn preview_out(&mut self, r: Result<EditResult, Vec<Issue>>, verts: &[Pi], shape: &[Pi], tracks: u8, kind: TrackKind) -> Vec<f64> {
        let (f, track, _) = self.w.preview(if shape.is_empty() { verts } else { shape }, tracks, kind);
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
        if shape.is_empty() {
            vertex_rows(&f, verts, &mut out, kind.v_cap_on(&f.vert), old);
        } else {
            let g = self.w.net.fit(verts);
            vertex_rows(&g, verts, &mut out, kind.v_cap_on(&g.vert), old);
        }
        render_samples(&f.pieces, &f.vert, &mut out);
        let cap = kind.v_cap_on(&f.vert);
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
    pub(super) fn step(&mut self, redo: bool) -> u32 {
        self.crossover_offer = None;
        self.pay_owed();
        let fleet = self.fleet;
        let at = self.edit_start();
        let before = self.w.svc.before_edit(&self.w.net, at);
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

}

/// A preview segment's `Strokes.lane` for a track count: 0 single, 255 double, or `tracks` (`3..=16`) for 3+ tracks (T-3134, T-5219).
pub(super) fn lane_of(tracks: u8) -> u8 {
    match tracks {
        1 => 0,
        2 => 255,
        n => n,
    }
}

/// How far a ramp may sit from where it was after pieces join, m (`heights_kept`).
const RAMP_KEPT_M: f64 = 0.5;

impl TrackApi {
    /// T-4272: `f` with no limit on what it may spend: a station or a track delete is never refused for money.
    pub(super) fn unrefused(&mut self, f: impl FnOnce(&mut Self) -> u32) -> u32 {
        let was = std::mem::replace(&mut self.unlimited, true);
        let r = f(self);
        self.unlimited = was;
        r
    }
}

/// T-4272: each line's weekday trains at their busiest level times its cars, priced (US$M; 0 for a line not running): what
/// `by_rise` shares trains bought by.
fn line_car_value(w: &TrackWorld) -> Vec<f64> {
    w.svc.lines.iter().enumerate().map(|(l, s)| if s.running && l < w.net.line_count() { (s.trains.iter().copied().max().unwrap_or(0) * s.cars) as f64 * CAR_PRICES[fleet_kind(&w.net, l)] } else { 0.0 }).collect()
}

/// T-4272: `trains` US$M bought for owed services, shared between the lines by how much their trains rose since `had`
/// (`line_car_value`); all to no line (`u32::MAX`) where none rose or `had` is not known.
fn by_rise(w: &TrackWorld, had: Option<&[f64]>, trains: f64) -> Vec<(u32, f64)> {
    let rise: Vec<(u32, f64)> = had.map_or(vec![], |had| {
        line_car_value(w).into_iter().enumerate().filter_map(|(l, v)| { let d = v - had.get(l).copied().unwrap_or(0.0); (d > 0.0).then_some((l as u32, d)) }).collect()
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
