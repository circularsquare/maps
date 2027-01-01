//! T-3974 / T-4798 / T-3975: crossover geometry and turnback crossover placement.
//!
//! A crossover is single track between two nodes split out of a piece of two or more tracks (`plan_crossover`), linked
//! at each end to one track across. Its speed is the highest its S allows up to the track's own (`Network::s_cap`).
//! Where one fits is asked of the network (`net/xo_room.rs`), by the route search and the placer alike.
//! Which crossovers a line needs is one rule, its cheapest cycle (`turns.rs`, T-5415).

use super::edits::EditHistory;
use super::*;
use crate::track::lateral::LineOff;
use crate::track::net::{path_dir, path_edge, path_key, path_part, EditFrom, PathEntry, View, DAY_UNKNOWN};
use crate::track::shunt::XoStretch;
pub(super) use manual_crossover::{invert_map, xo_room, ChainSeg, ManualCrossoverReq, NodeEnd, XoCut, XoEnd};
use manual_crossover::{XoCuts, XoSingle};
pub(super) use turns::CycleInput;
#[cfg(test)]
pub(super) use turns::LINES_ASKED;
pub(super) use turns::{CycleSeed, EndWays, Laid, LayErr, MidRun, Relay};

#[derive(Default)]
pub(super) struct MovedCrossovers {
    pub(super) value: f64,
    pub(super) edges: Vec<u32>,
    pub(super) junctions: Vec<u32>,
    pub(super) by_station: Vec<(u32, f64)>,
}

impl MovedCrossovers {
    pub(super) fn extend(&mut self, other: Self) {
        self.value += other.value;
        self.edges.extend(other.edges);
        self.junctions.extend(other.junctions);
        self.by_station.extend(other.by_station);
    }
}

#[path = "detour.rs"]
pub(super) mod detour;
#[path = "manual_crossover.rs"]
mod manual_crossover;
#[path = "turns.rs"]
pub(super) mod turns;

/// Result of planning a crossover (`plan_crossover` on one piece, or `plan_crossover_across` between two singles).
pub(crate) struct PlannedCrossover {
    pub ops: Vec<Op>,
    pub verts: Vec<Pi>,
    pub nodes: Vec<u32>,
    pub edges: Vec<u32>,
    pub single: u32,
    pub single_end0: u32,
    pub ends: [(u32, [f64; 2]); 2],
}

#[cfg(test)]
impl PlannedCrossover {
    /// The ops laying a crossover split out of double-track piece `e`, with the stub between it and one end of the piece
    /// (the `b` end where `high`) two-way.
    pub(crate) fn ops_with_two_way_stub(self, e: u32, high: bool, right_hand: bool) -> Vec<Op> {
        let last_new = self.ops.iter().rev().find_map(|op| if let Op::Split { new_edge, .. } = op { Some(*new_edge) } else { None });
        let stub = if high { last_new.expect("a crossover splits its piece") } else { e };
        let mut ops = self.ops;
        let d = ops.iter_mut().find_map(|op| match op {
            Op::Edge { id, data: Some(d) } if *id == stub => Some(d),
            _ => None,
        });
        let tracks = &mut d.expect("the crossover links its stub").tracks;
        tracks.set_slot_way(0, 3, right_hand);
        tracks.set_slot_way(1, 3, right_hand);
        ops
    }
}

/// Build the crossover single-track `EdgeData`, centred at the midpoint of `off_a` and `off_b` (m, left looking a->b)
/// so its linked ends, stored when it is laid (`ends.rs`), make one monotonic full-length smooth S.
pub(super) fn crossover_single_data(
    a: u32,
    b: u32,
    line: Line,
    single_id: u32,
    off_a: f64,
    off_b: f64,
    way: u8,
    built: bool,
    kind: TrackKind,
    ramp: u16,
    shift: [EndShift; 2],
) -> EdgeData {
    let mut tracks = Tracks::single(way, [Join::Link; 2]);
    tracks.mark_crossover();
    tracks.recs_mut()[0].end = [single_id, single_id + 1];
    let mid_cm = ((off_a + off_b) * 50.0).round() as i16;
    tracks.recs_mut()[0].off = (mid_cm != 0).then(|| LineOff::from_cm(mid_cm));
    let day = if built { DAY_UNKNOWN } else { 0 };
    EdgeData { a, b, tracks, pis: line.corners(), ramps: line.ramps, built, off: false, kind, sep: false, day, limit: 0, ramp, bundle: Default::default(), shift }
}

impl Network {
    pub(crate) fn crossover_room_issue(&self, crossovers: &BTreeSet<u32>) -> Option<Issue> {
        for &x in crossovers {
            for &line in self.lines_on_edge(x) {
                let mut path = self.line_path(line).to_vec();
                path.extend(self.back_path(line).unwrap_or_default());
                if let Some(i) = path.iter().position(|&p| path_edge(p) == x) {
                    let stops = [0, 1].map(|r| crate::track::runs::run_nodes(self.line_runs(line), self.line_stops(line), r));
                    let (from, to) = turns::no_room_stops(self, [&stops[0], &stops[1]], &path, i);
                    return Some(Issue::NoRoomForCrossovers { line, from, to });
                }
            }
        }
        None
    }

    pub(crate) fn across_leads(&self, [a, b]: [Pi; 2], [dir_a, dir_b]: [f64; 2]) -> Vec<Pi> {
        let scaled = self.frame().scaled();
        let how = LeadHow { scaled, cap: R_CAP, full: false, street: None, between: R_CAP };
        let [la, lb] = end_leads([&|_| Some(dir_a), &|_| Some(dir_b)], [a, b], &[], &how).map(|l| l.map(|l| l.p));
        let mut v = vec![a];
        v.extend(la);
        v.extend(lb);
        v.push(b);
        tighten_leads(&mut v, la.is_some(), lb.is_some(), R_CAP, scaled);
        v
    }
}

impl TrackApi {
    /// T-3974 / T-5121: the S of a crossover along its centreline pieces `pcs` (length `l`), from offset `offs[0]` at
    /// `s = 0` to `offs[1]` at `s = l` (ground m, left looking a->b), two equal curves (`geom::s_radius`) whose tangent
    /// points lie on those two tracks' lines. Works for single-piece, non-adjacent, multi-piece, and scissors crossovers.
    pub(super) fn crossover_s_along(&self, pcs: &[geom::Piece], l: f64, levels: [Lv; 2], offs: [f64; 2]) -> Vec<Pi> {
        let net = &self.w.net;
        let at = |s: f64, off: f64, level: Lv| {
            let (x, y, th) = geom::pos_at(pcs, s.clamp(0.0, l));
            let o = off * net.k_at(y);
            Pi::new(x - th.sin() * o, y + th.cos() * o, 0.0, level)
        };
        let d = (offs[1] - offs[0]).abs();
        if d <= 1e-3 {
            return vec![
                at(0.0, offs[0], levels[0]),
                at(l / 3.0, offs[0], levels[0]),
                at(2.0 * l / 3.0, offs[1], levels[1]),
                at(l, offs[1], levels[1]),
            ];
        }
        let r = geom::s_radius(l, d);
        let sin_a = (l / (2.0 * r)).clamp(-1.0, 1.0);
        let t = l / (2.0 * (1.0 + sin_a.asin().cos()));
        let mut p1 = at(t, offs[0], levels[0]);
        let mut p2 = at(l - t, offs[1], levels[1]);
        (p1.radius, p2.radius) = (r, r);
        vec![at(0.0, offs[0], levels[0]), p1, p2, at(l, offs[1], levels[1])]
    }

    /// T-3974 / T-4798 / T-5121: plan the ops laying a crossover on piece `e` from chainage `clicks[0]` on `slots[0]` to
    /// `clicks[1]` on `slots[1]`. `way` sets the single's `TrackRec::way` (0 automatic, 1 a->b, 2 b->a, 3 two-way);
    /// `built` sets whether the single is built (false for blueprint). Centred at the two tracks' midpoint (`TrackRec::off`).
    pub(crate) fn plan_crossover(&mut self, e: u32, clicks: [f64; 2], slots: [usize; 2], way: u8, built: bool, fit: Fit) -> Result<PlannedCrossover, Issue> {
        let s = self.w.net.crossover_span(e, clicks, slots, fit)?;
        let net = &self.w.net;
        let fwd = s[0] <= s[1];
        let ((nd0, at0), (nd1, at1)) = (net.split_joint(e, s[0])?, net.split_joint(e, s[1])?);
        let off = |slot: usize, at: f64| {
            let o = net.track_off_at(e, net.edge_recs[e as usize].recs()[slot].key, at);
            o.on_copy(fwd).own_line_m()
        };
        let offs = [off(slots[0], at0), off(slots[1], at1)];
        let end = |k: usize| XoEnd::Split { edge: e, s: s[k], slot: slots[k] };
        let seg = ChainSeg { edge: e, fwd, s0: s[0].min(s[1]), s1: s[0].max(s[1]), slots };
        let req = ManualCrossoverReq { segs: vec![seg], ends: [end(0), end(1)], way, fit };
        self.lay_along(&req, [Some((at0, nd0)), Some((at1, nd1))], &[(at0.min(at1), at0.max(at1))], offs, built, XoCut::Real)
    }

    /// T-6889: plan a crossover between two 1-track singles `a = (edge, s, outward_fwd)` and `b = (edge, s, outward_fwd)`,
    /// linking `a`'s outer half (away from the split) and `b`'s inner half (toward the split) with a two-arc S on `a`.
    pub(super) fn plan_crossover_across(&mut self, a: (u32, f64, bool), b: (u32, f64, bool), way: u8, built: bool) -> Result<PlannedCrossover, Issue> {
        let ((a_edge, a_s, a_fwd), (b_edge, b_s, b_fwd)) = (a, b);
        let net = &self.w.net;
        if a_edge == b_edge || !net.edge_ok(a_edge) || !net.edge_ok(b_edge)
            || net.edge_tracks[a_edge as usize] != 1 || net.edge_tracks[b_edge as usize] != 1
        {
            return Err(Issue::NoRoomForCrossover { edge: a_edge });
        }
        net.split_point_ok(a_edge, a_s, Some([0, 0]))?;
        net.split_point_ok(b_edge, b_s, Some([0, 0]))?;
        let ((ma, at_a), (mb, at_b)) = (net.split_joint(a_edge, a_s)?, net.split_joint(b_edge, b_s)?);
        let [(o_a, ax, ay, th_a), (o_b, bx, by, th_b)] = [(a_edge, at_a), (b_edge, at_b)].map(|(e, s)| {
            let key = net.edge_recs[e as usize].recs()[0].key;
            let (x, y, _) = net.track_pos_at(e, key, s);
            (net.track_off_at(e, key, s), x, y, geom::pos_at(net.edge_pieces(e), s).2)
        });
        let gap = (ax - bx).hypot(ay - by) / net.k_at(ay);
        let cverts = net.across_leads(
            [Pi::new(ma.x, ma.y, 0.0, ma.level), Pi::new(mb.x, mb.y, 0.0, mb.level)],
            [if a_fwd { th_a + PI } else { th_a }, if b_fwd { th_b } else { th_b + PI }],
        );
        let fit = net.fit(&cverts);
        if fit.len <= 1e-6 || gap <= 0.5 || ma.level != mb.level {
            return Err(Issue::NoRoomForCrossover { edge: a_edge });
        }
        let offs = [o_a.on_copy(!a_fwd).own_line_m(), o_b.on_copy(!b_fwd).own_line_m()];
        let [ka, kb] = [a_edge, b_edge].map(|e| net.edge_kind[e as usize]);
        let s = XoSingle {
            verts: self.crossover_s_along(&fit.pieces, fit.len, [ma.level, mb.level], offs),
            line: Line { v: geom::corners(&cverts), from: ma.level, ramps: vec![] },
            offs,
            way,
            built,
            kind: ka.slower(kb),
            ramp: 0,
            shift: Default::default(),
        };
        let mut cuts = XoCuts::new(XoCut::Real);
        let meets = self.cut_end(&mut cuts, a_edge, a_s, (at_a, ma), 0, a_fwd)
            .and_then(|m| Ok([m, self.cut_end(&mut cuts, b_edge, b_s, (at_b, mb), 0, !b_fwd)?]));
        match meets {
            Ok(meets) => self.join_crossover(cuts, meets, s, a_edge),
            Err(err) => {
                self.release(&cuts.nodes, &cuts.edges);
                Err(err)
            }
        }
    }

    /// Whether edge `xo` is still an auto-placed blueprint crossover candidate for cleanup or finalization.
    pub(super) fn is_blueprint_turnback(&self, xo: u32) -> bool {
        self.is_auto_turnback(xo) && !self.w.net.edge_built[xo as usize]
    }

    pub(super) fn is_auto_turnback(&self, xo: u32) -> bool {
        let net = &self.w.net;
        if !net.edge_ok(xo) || net.edge_tracks[xo as usize] != 1 {
            return false;
        }
        let end0 = net.edge_recs[xo as usize].recs()[0].end[0];
        end0 != 0 && self.placed_turnbacks.contains(&(xo, end0))
    }

    /// The live rail and tram lines.
    pub(super) fn rail_lines(&self) -> impl Iterator<Item = u32> + '_ {
        let net = &self.w.net;
        (0..net.line_count() as u32).filter(|&l| net.line_ok(l) && !net.is_bus(l) && !net.is_ferry(l))
    }

    pub(super) fn with_detour_offer(&mut self, id: u32, f: impl FnOnce(&mut Self) -> u32) -> u32 {
        let before_hops = if self.dry.is_none() { self.snapshot_line_hops(id) } else { HashSet::new() };
        let r = f(self);
        if r == 0 && self.dry.is_none() {
            self.crossover_offer = Some(OfferState::Detour { id, before_hops });
        }
        r
    }

    /// T-4798 / T-5049 / T-5415: run a rail stop/platform/via edit (`Op::Line`),
    /// laying as blueprints the crossovers each line of it needs for its cheapest cycle and Terminal scissors
    /// (`turns.rs`), writing its runs as that cycle where they did not join, and removing blueprint turnbacks no line
    /// uses any more, in one undoable edit without charging construction. Refuses with `NoRoomForCrossovers` where a
    /// crossover the line needs finds no room and it closed a cycle before.
    pub(super) fn run_line_turnbacks_kind(&mut self, id: u32, d: LineData, pre_ops: Vec<Op>, allow_dup: bool, kind: EditKind, seed: Option<CycleSeed>) -> u32 {
       match self.run_line_turnbacks_core(id, d, pre_ops, allow_dup, kind, seed) {
            Ok(r) => r,
            Err(issue) => self.refuse(issue),
        }
    }

    /// With turnbacks off nothing is laid, but a line whose edit as sent has no way back still runs the cheapest
    /// cycle the track there is closes (a loop, a stub, a crossover laid before): `Op::Line` with its kept return.
    fn cycle_on_track(&mut self, id: u32, base_op: Op) -> Op {
        let Op::Line { data: Some(d), .. } = &base_op else { return base_op };
        let no_way_back = |v: &[Issue]| v.iter().any(|i| matches!(i, Issue::NoWayBack { .. } | Issue::NoLapBack { .. }));
        if !matches!(self.w.trial_check(base_op.clone(), |_| ()), Err(v) if no_way_back(&v)) {
            return base_op;
        }
        let mut d = d.clone();
        let from = self.w.net.edit_from(id);
        let view = from.see(&self.w.net, &d);
        if d.circuit.runs()[0].is_empty() {
            d.circuit.set_runs(&self.w.net, crate::track::runs::autofill(&self.w.net, d.circuit.runs(), &d.stops, d.one_way, crate::track::runs::PathHint::Search(view)));
        }
        if CycleInput::on_track(&self.w.net, id, &mut d, view) {
            Op::Line { id, data: Some(d) }
        } else {
            base_op
        }
    }

    /// `cycle_on_track`, with the line's new ends on free platforms (`pick_free_platforms`) there is a way to.
    fn free_ends_on_track(&mut self, id: u32, base_op: Op, from: &EditFrom) -> Op {
        let base_op = self.cycle_on_track(id, base_op);
        let new_end = |d: &LineData| {
            let paths = [&d.path[..], d.back.as_ref().map_or(&[], |b| &b.path[..])];
            (0..2).any(|r| super::platforms::new_end(&self.w.net, from, d.loop_kind, d.circuit.runs(), paths, r))
        };
        if matches!(&base_op, Op::Line { data: Some(d), .. } if !new_end(d)) {
            return base_op;
        }
        let Ok(inv) = self.w.sketch(base_op.clone(), false) else { return base_op };
        let mut laid = Laid { sketched: vec![inv], from: from.clone(), ..Laid::default() };
        self.pick_free_platforms(id, None, &mut laid);
        self.unsketch_laid(&mut laid);
        if laid.ops.is_empty() { base_op } else { Op::Batch(std::iter::once(base_op).chain(laid.ops).collect()) }
    }

    pub(super) fn note_placed_turnbacks(&mut self, placed: Vec<(u32, u32)>) {
        if placed.is_empty() { return; }
        self.note_dry_placed(&placed);
        self.placed_turnbacks.extend(placed);
    }

    pub(super) fn commit_turnback_op(&mut self, id: u32, op: Op, kind: EditKind) -> Result<u32, Issue> {
        let r = if kind == EditKind::Priced { self.commit(op, EditMode::free(false)) } else { self.run_answered(op) };
        if r == 0 {
            if kind != EditKind::Removal && self.w.net.line_ok(id) && self.w.net.line_broken[id as usize] {
                self.take_back();
                return Err(Issue::LinePath { line: id });
            }
            self.note_dry_replayable();
        }
        Ok(r)
    }

    /// With turnbacks off, `commit_line_in` never sends an unrouted Add here; an unrouted removal goes through
    /// `cycle_on_track` and commits not running.
    fn run_line_turnbacks_core(&mut self, id: u32, mut d: LineData, pre_ops: Vec<Op>, allow_dup: bool, kind: EditKind, seed: Option<CycleSeed>) -> Result<u32, Issue> {
        let pre_inv = (!pre_ops.is_empty())
            .then(|| self.w.sketch(Op::Batch(pre_ops.clone()), false).map_err(|mut v| v.swap_remove(0)))
            .transpose()?;
        let is_rail = d.bus.is_none() && d.ferry.is_none();
        let dup = kind != EditKind::Removal && self.w.net.new_dup_refused(id, &d, allow_dup);
        if !dup {
            d.clear_circle_lists();
        }
        if let Some(inv) = pre_inv {
            self.w.unsketch(inv);
        }
        if dup {
            return Err(Issue::PlatformTwice { line: id });
        }
        let (enabled, removal) = (self.turnbacks_enabled() && is_rail, kind == EditKind::Removal);
        let mut base_ops = pre_ops;
        base_ops.push(Op::Line { id, data: Some(d) });
        let base_op = if base_ops.len() == 1 { base_ops[0].clone() } else { Op::Batch(base_ops.clone()) };
        // Removals never refuse for NoRoomForCrossovers (notes/T-5416.md §2.3).
        let refuse_room = !removal && enabled && (!self.w.net.line_ok(id) || self.line_cycle_closes(id));
        let old_xos = if is_rail && self.w.net.line_ok(id) { self.line_crossovers(id) } else { vec![] };
        let from = self.w.net.edit_from(id);
        let before = self.end_ways(id);
        let earlier = match &base_ops.last() {
            Some(Op::Line { data: Some(d), .. }) if enabled => self.earlier_xos(id, d, &old_xos),
            _ => Default::default(),
        };
        let base_inv = if enabled { self.w.sketch(base_op.clone(), false).ok() } else { None };
        let Some(base_inv) = base_inv else {
            let sent = base_ops.last().cloned();
            let base_op = if is_rail && !enabled { self.free_ends_on_track(id, base_op, &from) } else { base_op };
            if let (true, true, Some(Op::Line { data: Some(data), .. })) = (is_rail && !enabled, !removal, sent) {
                if let Some(why) = self.offer_way_to_platform(id, &base_op, PendingLineEdit::Line { id, data, allow_dup }, from, &before) {
                    return Err(why);
                }
            }
            let op = self.with_cleanup(&base_op, &old_xos);
            return match op.map(|op| self.commit_turnback_op(id, op, kind)) {
                Some(Ok(0)) => Ok(0),
                _ => self.commit_turnback_op(id, base_op, kind),
            };
        };
        let sent_unrouted = self.w.net.line_path(id).is_empty() && CycleInput::line(&self.w.net, id, crate::track::net::View::Planned).is_some();
        let mut laid = Laid { sketched: vec![base_inv], from, ..Laid::default() };
        let no_room = self.lay_edit(id, refuse_room, &mut laid, seed, &earlier).err();
        let still_empty = self.w.net.line_path(id).is_empty();
        let no_way = if removal { None } else { self.lit_without_way(id, &before) };
        self.sketch_cleanup_turnbacks(&old_xos, &mut laid.sketched, &mut laid.ops);
        self.unsketch_laid(&mut laid);
        if let Some(station) = no_way {
            self.release(&laid.nodes, &laid.edges);
            return Err(Issue::NoRoomForCrossovers { line: id, from: station, to: station });
        }
        let short_room = match no_room {
            Some(LayErr::Refused(from, to)) => {
                self.release(&laid.nodes, &laid.edges);
                return Err(Issue::NoRoomForCrossovers { line: id, from, to });
            }
            Some(LayErr::Short(from, to)) => Some((from, to)),
            None => None,
        };
        let finish = |res: Result<u32, Issue>| match (res, short_room) {
            (Err(Issue::LinePath { .. }), Some((from, to))) => Err(Issue::NoRoomForCrossovers { line: id, from, to }),
            (r, _) => r,
        };
        if sent_unrouted && still_empty {
            self.release(&laid.nodes, &laid.edges);
            return if removal {
                finish(self.commit_turnback_op(id, base_op, kind))
            } else if let Some((from, to)) = short_room {
                Err(Issue::NoRoomForCrossovers { line: id, from, to })
            } else {
                Err(Issue::NoWayBack { line: id })
            };
        }
        if laid.ops.is_empty() {
            return finish(self.commit_turnback_op(id, base_op, kind));
        }
        let mut all = base_ops;
        all.extend(laid.ops);
        match self.commit_turnback_op(id, Op::Batch(all), kind) {
            Ok(0) => {
                self.note_placed_turnbacks(laid.placed);
                Ok(0)
            }
            res => {
                self.release(&laid.nodes, &laid.edges);
                if res.is_err() { return finish(res); }
                // refused both ways, the refusal with the crossovers is the cause
                let cause = (std::mem::take(&mut self.issues), self.money_short.take());
                let bare = finish(self.commit_turnback_op(id, base_op, kind));
                if matches!(bare, Ok(0)) {
                    return bare;
                }
                (self.issues, self.money_short) = cause;
                res
            }
        }
    }

    /// With turnbacks off, a platform added at a line's end gets an offer of the crossovers it needs, `NeedCrossovers`: for a
    /// way in and out, or `NoRoomForCrossovers` where they don't fit, and for the line to run on it alone, so that the others
    /// can come off in any order. None where it needs none.
    fn offer_way_to_platform(&mut self, id: u32, base_op: &Op, edit: PendingLineEdit, from: EditFrom, before: &[Option<EndWays>; 2]) -> Option<Issue> {
        let inv = self.w.sketch(base_op.clone(), false).ok()?;
        let mut laid = Laid { sketched: vec![inv], from: from.clone(), ..Laid::default() };
        if let Some(station) = self.lit_without_way(id, before) {
            self.lay_lit_turns(id, |n| n == station, false, View::Planned, &mut laid);
            if self.lit_without_way(id, before).is_some() || laid.specs.len() != laid.singles.len() {
                self.price_laid(&mut laid, false);
                return Some(Issue::NoRoomForCrossovers { line: id, from: station, to: station });
            }
        }
        if let Some(alone) = self.added_alone(id, before, &from) {
            if self.dry.is_some() {
                // (a hover only asks whether the click makes an offer, and the plan is a search of its own)
                self.price_laid(&mut laid, false);
                self.set_offer(CrossoverOffer { line: id, price: 0.0, previews: vec![], specs: vec![], edit, pre_ops: vec![], saved_s: None });
                return Some(Issue::NeedCrossovers { line: id });
            }
            let (_, offer) = self.plan_crossovers_for_edit_inner(PendingLineEdit::Line { id, data: alone, allow_dup: true }, None, from);
            let mark = laid.mark();
            if !offer.is_some_and(|offer| self.lay_specs(&offer.specs, false, &mut laid)) {
                self.unlay_to(&mut laid, mark);
            }
        }
        let needs = !laid.specs.is_empty();
        let price = self.price_laid(&mut laid, needs);
        if !needs {
            return None;
        }
        self.set_offer(CrossoverOffer { line: id, price, previews: laid.previews, specs: laid.specs, edit, pre_ops: vec![], saved_s: None });
        Some(Issue::NeedCrossovers { line: id })
    }

    /// Line `l` with only the platform its sketched edit added at a Terminal end, where it has no route so.
    fn added_alone(&self, l: u32, before: &[Option<EndWays>; 2], from: &EditFrom) -> Option<LineData> {
        let (r, new) = self.end_ways(l).into_iter().zip(before).enumerate().find_map(|(r, (now, was))| {
            let (now, was) = (now?, was.filter(|was| Some(was.station) == now.map(|now| now.station))?);
            let new = now.keys & !was.keys;
            (new.count_ones() == 1).then_some((r, new))
        })?;
        let (d, runs) = self.on_platform_alone(l, r, new, from)?;
        runs.is_none().then_some(d)
    }

    /// Line `l` with only the platform `key` (a bit) at the end of its run `r`, and its route so.
    pub(super) fn on_platform_alone(&self, l: u32, r: usize, key: u16, from: &EditFrom) -> Option<(LineData, Option<[Vec<PathEntry>; 2]>)> {
        let net = &self.w.net;
        let mut d = net.line_data(l)?;
        let last = d.circuit.runs()[r].len().checked_sub(1)?;
        d.circuit.change_stop(r, last, |s| s.pick(key));
        let runs = CycleInput::route(net, l, &d, from.see(net, &d));
        Some((d, runs))
    }

    /// Sketch `base_op`, clean up any blueprint auto crossovers in `old_xos` left unneeded, and commit both as one
    /// batch (falling back to `base_op` alone if the combined batch fails).
    pub(super) fn run_and_clean(&mut self, base_op: Op, old_xos: &[u32]) -> u32 {
        match self.with_cleanup(&base_op, old_xos).map(|op| self.run_answered(op)) {
            Some(0) => 0,
            _ => self.run_answered(base_op),
        }
    }

    /// `base_op` and the removal of the blueprint auto crossovers in `old_xos` it leaves unneeded; None where it leaves none.
    fn with_cleanup(&mut self, base_op: &Op, old_xos: &[u32]) -> Option<Op> {
        if !old_xos.iter().any(|&xo| self.is_blueprint_turnback(xo)) {
            return None;
        }
        let mut sketched = vec![self.w.sketch(base_op.clone(), false).ok()?];
        let mut all = vec![base_op.clone()];
        self.sketch_cleanup_turnbacks(old_xos, &mut sketched, &mut all);
        for inv in sketched.into_iter().rev() {
            self.w.unsketch(inv);
        }
        (all.len() > 1).then_some(Op::Batch(all))
    }

    /// T-4798: run `remove_line` for a rail/tram line, removing any blueprint turnback crossovers left unused by it.
    pub(super) fn run_remove_line_turnbacks(&mut self, id: u32, base_op: Op) -> u32 {
        let old_xos = if self.turnbacks_enabled() && self.w.net.line_ok(id) {
            let mut xos = self.line_crossovers(id);
            xos.extend(self.waits_for(id));
            xos
        } else {
            vec![]
        };
        self.run_and_clean(base_op, &old_xos)
    }
}

/// One more platform a line's end uses (`EndTurn::alts`), and the rows of its ways that no run of the line covers.
pub(super) struct TerminalAlt {
    pub run: u8,
    pub station: u32,
    pub alt_track: crate::track::compile::TrackId,
    pub rows: Vec<[f64; super::runrows::ROW]>,
}

pub(super) fn alt_ends_in(net: &Network, id: u32, ls: &crate::track::service::LineSvc) -> Vec<TerminalAlt> {
    let rail = net.line_bus.get(id as usize).map_or(true, |b| b.is_none())
        && net.line_ferry.get(id as usize).map_or(true, |f| f.is_none());
    if !rail || !ls.ok || ls.is_bus() || ls.kind == crate::track::net::LoopKind::Circle {
        return vec![];
    }
    let count = ls.live_runs();
    if count == 0 || count > ls.runs.len() || ls.runs.iter().take(count).any(|r| r.segs.is_empty()) {
        return vec![];
    }
    if ls.ends.iter().take(count).all(|e| e.alts.is_empty()) {
        return vec![];
    }
    let paths: Vec<_> = ls.runs.iter().take(count).map(|r| r.piece_path(net)).collect();
    if paths.iter().any(Vec::is_empty) { return vec![]; }
    let mut used = Vec::new();
    for path in &paths {
        for st in net.stretches(path) {
            let key = (path_edge(st.entry), path_key(st.entry), crate::track::net::part_field(st.entry));
            if !used.contains(&key) {
                used.push(key);
            }
        }
    }
    let mut out = vec![];
    // (per run: the ways of an end's platforms share track)
    let mut emitted = vec![];
    for (r, alt) in (0..count).flat_map(|r| ls.ends[r].alts.iter().map(move |alt| (r, alt))) {
        let Some(station) = ls.ends[r].station else { continue };
        let run = r as u8;
        let stretch = if r == 0 || ls.is_loop() { ls.runs[r].stop_idx.len().saturating_sub(2) as u32 } else { 0 };
        let (e_stub, alt_track) = (net.track(alt.track).piece, alt.track);
        let Some(slot_alt) = net.edge_recs.get(e_stub as usize).and_then(|x| x.slot_of(alt.key)) else { continue };
        let mut rows: Vec<[f64; super::runrows::ROW]> = vec![];
        let push_key_row = |rows: &mut Vec<[f64; super::runrows::ROW]>, pe: u32, key: u8, w0: f64, w1: f64, dir: u32| {
            let Some(slot) = net.edge_recs[pe as usize].slot_of(key) else { return };
            let (w0, w1) = (w0.clamp(0.0, 1.0), w1.clamp(0.0, 1.0));
            if let Some(r) = rows.last_mut().filter(|r| {
                r[0] == pe as f64 && r[1] == slot as f64 && r[4] == dir as f64 && r[5] == stretch as f64
                    && ((r[2] - w1).abs() < 1e-6 || (r[3] - w0).abs() < 1e-6)
            }) {
                (r[2], r[3]) = (r[2].min(w0), r[3].max(w1));
            } else {
                rows.push([pe as f64, slot as f64, w0, w1, dir as f64, stretch as f64, -1.0]);
            }
        };
        // The ways' entries not already on either run (cut with `stretches` too so `used` and ways compare like with like).
        let stub_fwd = alt.way_out.entries.first().is_some_and(|&p| path_dir(p) == 0);
        for st in net.stretches(&alt.way_out.entries).into_iter().chain(net.stretches(&alt.way_in.entries)) {
            let p = st.entry;
            let (pe, key, pf) = (path_edge(p), path_key(p), crate::track::net::part_field(p));
            if !net.edge_ok(pe) || used.contains(&(pe, key, pf)) || emitted.contains(&(r, pe, key, pf)) {
                continue;
            }
            emitted.push((r, pe, key, pf));
            let len = net.edge_len[pe as usize].max(1e-9);
            let (a, b) = net.path_window(p).unwrap_or((0.0, len));
            let (n0, n1) = net.path_nodes(p);
            let (w0, w1) = if pe == e_stub && (n0 == station || n1 == station) {
                if let Some((from, to)) = net.platform_extent(station, e_stub) {
                    if stub_fwd { (from / len, b / len) } else { (a / len, to / len) }
                } else {
                    (a / len, b / len)
                }
            } else {
                (a / len, b / len)
            };
            push_key_row(&mut rows, pe, key, w0, w1, path_dir(p));
        }
        // Step B: continuing half-platform stub at a through node station (non-anchor).
        if net.anchor_of(station).is_none() && net.port_count(station) >= 2 {
            let st_w = if net.edge_a[e_stub as usize] == station { 0 } else { 1 };
            if let Some((e2, w2, s2)) = net.track_on_past_crossover(e_stub, st_w, slot_alt as usize) {
                if net.edge_ok(e2) {
                    if let Some(key) = net.edge_recs.get(e2 as usize).and_then(|r| r.recs().get(s2)).map(|r| r.key) {
                        let half = net.platform_len(station) as f64 * 0.5;
                        let f = (half / net.edge_len[e2 as usize].max(1e-9)).clamp(0.0, 1.0);
                        let (w0, w1) = if w2 == 0 { (0.0, f) } else { (1.0 - f, 1.0) };
                        push_key_row(&mut rows, e2, key, w0, w1, if w2 == 0 { 0 } else { 1 });
                    }
                }
            }
        }
        out.push(TerminalAlt { run, station, alt_track, rows });
    }
    out
}

impl TrackApi {
    /// T-5350, T-6200, T-7000: the other platforms its ends use, from `LineSvc::ends`, for `line_polylines`
    /// (map drawing), `station_picture` (platform badges) and Edit stops.
    pub(super) fn terminal_alt_ends(&self, id: u32) -> Vec<TerminalAlt> {
        self.svc_geom(id).map_or_else(Vec::new, |ls| alt_ends_in(&self.w.net, id, ls))
    }

    /// T-5049, T-5350: when `upgrades::TERMINAL` is turned on at `stations`, lay the crossovers every open rail/tram line
    /// terminating there lacks for the platforms it turns back on (built on built station and track, blueprint on blueprint,
    /// and those that fit where not all do); when turned off, clean up the blueprint ones no line uses.
    pub(super) fn plan_terminal_turns_ops(&mut self, base_ops: &[Op], stations: &[u32], on: bool) -> (Vec<Op>, Vec<u32>, Vec<u32>, Vec<(u32, u32)>) {
        let lines: Vec<u32> = self.rail_lines().filter(|&l| self.line_ends(l).iter().any(|(_, n)| stations.contains(&n.station))).collect();
        if !self.turnbacks_enabled() || base_ops.is_empty() || lines.is_empty() {
            return (vec![], vec![], vec![], vec![]);
        }
        let mut old_xos: Vec<u32> = lines
            .iter()
            .flat_map(|&l| self.line_crossovers(l).into_iter().chain(self.waits_for(l)))
            .filter(|&x| self.is_blueprint_turnback(x))
            .collect();
        old_xos.sort_unstable();
        old_xos.dedup();
        let base_op = if base_ops.len() == 1 { base_ops[0].clone() } else { Op::Batch(base_ops.to_vec()) };
        let Ok(base_inv) = self.w.sketch(base_op, false) else { return (vec![], vec![], vec![], vec![]) };
        let mut laid = Laid { sketched: vec![base_inv], ..Laid::default() };
        if on {
            for l in lines {
                let built = self.line_ends(l).iter().filter(|(_, n)| stations.contains(&n.station)).all(|(_, n)| self.w.net.station_built(n.station));
                if self.runs_join(l) {
                    let view = View::of_built(self.w.was_built(l));
                    self.lay_used(l, built, &mut laid, |api, laid, again| {
                        if again {
                            api.write_cycle_runs(l, true, view, laid, &mut None);
                        } else {
                            api.lay_end_turns(l, built, view, laid, &mut None);
                        }
                        true
                    });
                } else {
                    self.relay_broken([(l, turns::Relay { built, running: self.w.net.edit_from(l).running })], &mut laid);
                }
            }
        } else {
            self.sketch_cleanup_turnbacks(&old_xos, &mut laid.sketched, &mut laid.ops);
        }
        self.unsketch_laid(&mut laid);
        (laid.ops, laid.nodes, laid.edges, laid.placed)
    }
}

// -----------------------------------------------------------------------------
// T-3975: Crossover placer for unreachable tracks / platforms / waypoints
// -----------------------------------------------------------------------------

/// T-3975: one planned crossover in a pending offer, stored by endpoint world coordinates and track keys
/// so `accept_crossover_offer` can lay it even after earlier crossovers split the same piece.
#[derive(Clone, Debug)]
pub(super) struct CrossoverSpec {
    pub ends: [[f64; 2]; 2],
    pub keys: [u8; 2],
    /// Single track way: 1 (a->b, the run's direction) or 3 (two-way when both runs share the same crossover).
    pub way: u8,
    /// A turnback: a train reverses through it at a stop.
    pub turn: bool,
    /// The node its first end meets, where that was there already (`lay_join`).
    pub node: Option<u32>,
    /// It goes on the two nodes of a crossover there already (`lay_alongside`).
    pub alongside: bool,
}

/// T-3975: the line edit paired with a pending crossover offer.
#[derive(Clone, Debug)]
pub(super) enum PendingLineEdit {
    Line {
        id: u32,
        data: LineData,
        allow_dup: bool,
    },
    Via {
        id: u32,
        data: LineData,
        via: crate::track::vias::TrackSpot,
        /// World coordinates of `via` before crossovers split its piece, so `build_pending_line` relocates it.
        xy: (f64, f64),
    },
    /// T-5055: re-route an already-committed line onto newly built detour crossovers, relocating any split vias.
    Detour {
        id: u32,
        data: LineData,
        via_xys: Vec<Option<(f64, f64)>>,
    },
}

pub(super) enum OfferState {
    Detour { id: u32, before_hops: HashSet<detour::RunHop> },
    Ready(Box<CrossoverOffer>),
}

/// T-3975 / T-5055: a pending crossover offer ready for preview (`crossover_offer_info` / `crossover_offer_verts`)
/// and single-undo apply (`accept_crossover_offer`).
#[derive(Clone, Debug)]
pub(super) struct CrossoverOffer {
    pub line: u32,
    pub price: f64,
    pub previews: Vec<Vec<Pi>>,
    pub specs: Vec<CrossoverSpec>,
    pub edit: PendingLineEdit,
    /// T-5140: prerequisite flexible track-way ops committed before laying crossovers and applying `edit`.
    pub pre_ops: Vec<Op>,
    /// T-5055: running time saved (s) when this is a detour offer (`None` for unreachable-track offers).
    pub saved_s: Option<f64>,
}

/// Result of `TrackApi::plan_crossovers_for_line`.
pub(super) enum PlacerOutcome {
    Offer,
    NoRoom { from: u32, to: u32 },
    Unreachable,
}

/// Project a `CrossoverSpec` endpoint onto piece `e` within offer-matching tolerance and split bounds.
fn spec_end_on(net: &Network, e: u32, end: [f64; 2]) -> Option<(f64, f64)> {
    let (s, d) = net.project(e, end[0], end[1]);
    let len = net.edge_len[e as usize];
    (d < 2.0 && s >= SPLIT_ROOM - 1.0 && s <= len - SPLIT_ROOM + 1.0).then_some((s, d))
}

/// Find the live 2+ track piece containing `spec.ends` with `spec.keys`, returning `(edge, [s0, s1], [slot0, slot1])`.
fn find_piece_for_spec(net: &Network, spec: &CrossoverSpec) -> Option<(u32, [f64; 2], [usize; 2])> {
    let mut best: Option<(f64, u32, [f64; 2], [usize; 2])> = None;
    for e in 0..net.edge_count() as u32 {
        if !net.edge_ok(e) || net.edge_tracks[e as usize] < 2 || net.is_crossover_host(e) {
            continue;
        }
        let recs = &net.edge_recs[e as usize];
        let (Some(s0), Some(s1)) = (recs.slot_of(spec.keys[0]), recs.slot_of(spec.keys[1])) else { continue };
        let (s0, s1) = (s0 as usize, s1 as usize);
        if s0 == s1 {
            continue;
        }
        let (Some((mut c0, d0)), Some((mut c1, d1))) = (spec_end_on(net, e, spec.ends[0]), spec_end_on(net, e, spec.ends[1])) else { continue };
        let d = d0.max(d1);
        let len = net.edge_len[e as usize];
        // Keep re-projected endpoints clear of `busy_spans` boundaries after 1 mm node quantization.
        for (ba, bb) in net.busy_spans(e, Some([s0, s1]), Fit::Normal, false) {
            for c in [&mut c0, &mut c1] {
                if *c > ba - 0.05 && *c < bb + 0.05 {
                    if (*c - ba).abs() <= (*c - bb).abs() {
                        *c = (ba - 0.01).max(SPLIT_ROOM);
                    } else {
                        *c = (bb + 0.01).min(len - SPLIT_ROOM);
                    }
                }
            }
        }
        if best.as_ref().map_or(true, |b| d < b.0) {
            best = Some((d, e, [c0, c1], [s0, s1]));
        }
    }
    best.map(|b| (b.1, b.2, b.3))
}

/// The crossover whose two nodes `spec` goes on, with `lay_alongside`'s slots and which node comes first.
fn find_host_for_spec(net: &Network, spec: &CrossoverSpec) -> Option<(XoStretch, [usize; 2], bool)> {
    (0..net.edge_count() as u32).filter(|&x| net.edge_ok(x)).find_map(|x| {
        let st = net.crossover_stretch(x)?;
        let recs = &net.edge_recs[st.edge as usize];
        let [Some(a), Some(b)] = spec.keys.map(|k| recs.slot_of(k)) else { return None };
        let at = |k: usize, w: usize| {
            let n = st.nodes[w] as usize;
            (net.node_x[n] - spec.ends[k][0]).hypot(net.node_y[n] - spec.ends[k][1]) < 0.5
        };
        let far = [false, true].into_iter().find(|&far| at(0, usize::from(far)) && at(1, usize::from(!far)))?;
        Some((st, [usize::from(a), usize::from(b)], far))
    })
}

/// Find the live 2+ track piece `spec` runs along from node `n`, returning `lay_join`'s end, slots and length.
fn find_join_for_spec(net: &Network, n: u32, spec: &CrossoverSpec) -> Option<(u32, [usize; 2], f64)> {
    if !net.node_ok(n) {
        return None;
    }
    net.ports_at(n).ends().iter().find_map(|&c| {
        let recs = &net.edge_recs[(c >> 1) as usize];
        let [Some(s0), Some(s1)] = spec.keys.map(|k| recs.slot_of(k)) else { return None };
        let (s, d) = net.project(c >> 1, spec.ends[1][0], spec.ends[1][1]);
        let length = if c & 1 == 0 { s - net.port_s(n, c) } else { net.port_s(n, c) - s };
        // (a centimetre over, for the stored point's rounding)
        (s0 != s1 && d < 2.0 && length > 0.0).then_some((c, [s0 as usize, s1 as usize], length + 0.01))
    })
}

/// Find the two live 1-track singles containing `spec.ends` with `spec.keys`, returning
/// `((a_edge, a_s, a_fwd), (b_edge, b_s, b_fwd))` for `plan_crossover_across`.
fn find_singles_for_spec(net: &Network, spec: &CrossoverSpec) -> Option<((u32, f64, bool), (u32, f64, bool))> {
    let find_end = |k: usize| -> Option<(u32, f64)> {
        let mut best: Option<(f64, u32, f64)> = None;
        for e in 0..net.edge_count() as u32 {
            if !net.edge_ok(e) || net.edge_tracks[e as usize] != 1 || net.edge_recs[e as usize].slot_of(spec.keys[k]).is_none() {
                continue;
            }
            let Some((s, d)) = spec_end_on(net, e, spec.ends[k]) else { continue };
            let len = net.edge_len[e as usize];
            if best.as_ref().map_or(true, |b| d < b.0) {
                best = Some((d, e, s.clamp(SPLIT_ROOM, len - SPLIT_ROOM)));
            }
        }
        best.map(|b| (b.1, b.2))
    };
    let ((ea, sa), (eb, sb)) = (find_end(0)?, find_end(1)?);
    if ea == eb {
        return None;
    }
    let (dx, dy) = (spec.ends[1][0] - spec.ends[0][0], spec.ends[1][1] - spec.ends[0][1]);
    let (_, _, tha) = geom::pos_at(net.edge_pieces(ea), sa);
    let (_, _, thb) = geom::pos_at(net.edge_pieces(eb), sb);
    let a_fwd = dx * tha.cos() + dy * tha.sin() < 0.0;
    let b_fwd = dx * thb.cos() + dy * thb.sin() < 0.0;
    Some(((ea, sa, a_fwd), (eb, sb, b_fwd)))
}

/// T-5416 / T-6460: whether a line edit is adding stops, moving one to another platform, removing stops (always succeeds), or a
/// priced service-setting edit (`set_line_with_trains` on a new line, `set_line_one_way`) that keeps the money check.
/// `Light` changes the platforms a running line's trains turn back on: refused where they can't use the new ones, as the
/// line runs on the ones it has.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::track) enum EditKind {
    Add,
    Move,
    Removal,
    Priced,
    Light,
}

/// Build and route `LineData` for `edit` on the current (sketched or live) network using `route_cycle` + `settle_auto`,
/// with `laid` sketched for it.
fn build_pending_line(net: &Network, edit: &PendingLineEdit, laid: &Laid) -> Option<(u32, LineData)> {
    match edit {
        PendingLineEdit::Line { id, data, allow_dup } => {
            let mut d = data.clone();
            if super::platforms::routes_simply(&d) {
                if let Some(ld) = super::platforms::simple_split(net, *id, &d, laid.see(net, &d)) {
                    d = ld;
                }
            }
            let runs = CycleInput::route(net, *id, &d, laid.see(net, &d))?;
            d.back = CycleInput::apply_runs(net, &mut d, runs);
            if !super::platforms::on_track_ok(net, *id, &d, *allow_dup) {
                return None;
            }
            Some((*id, d))
        }
        PendingLineEdit::Via { id, data, via, xy } => {
            let mut d = data.clone();
            // Relocate `via` onto whichever live half contains `xy` after crossovers split its original piece.
            let mut relocated = *via;
            let mut best: Option<(f64, u32, f32)> = None;
            let halves = laid.ops.iter().filter_map(|op| match op {
                Op::Split { new_edge, .. } => Some(*new_edge),
                _ => None,
            });
            for e in std::iter::once(via.piece).chain(halves) {
                if !net.edge_ok(e) || net.edge_recs[e as usize].slot_of(via.key).is_none() {
                    continue;
                }
                let (s, dist) = net.project(e, xy.0, xy.1);
                if dist < 2.0 && best.as_ref().map_or(true, |b| dist < b.0) {
                    best = Some((dist, e, s as f32));
                }
            }
            if let Some((_, e, s)) = best {
                relocated.piece = e;
                relocated.s = s;
                d.circuit.each_spot(|v| if *v == *via { *v = relocated });
            }
            // (a search leaves out a waypoint whose piece is gone)
            if !net.via_live(&relocated) {
                return None;
            }
            let run = d.circuit.all_vias().find(|x| x.2 == relocated)?.0;
            let runs = super::vias::route_via_cand(net, *id, &d, true, f64::INFINITY, laid.see(net, &d))?.runs;
            if runs[run].is_empty() {
                return None;
            }
            d.back = CycleInput::apply_runs(net, &mut d, runs);
            Some((*id, d))
        }
        PendingLineEdit::Detour { id, data, via_xys } => {
            let mut d = data.clone();
            let mut xys = via_xys.iter();
            d.circuit.each_spot(|v| {
                let Some(&Some((x, y))) = xys.next() else { return };
                if net.via_live(v) {
                    let (s, dist) = net.project(v.piece, x, y);
                    if dist < 2.0 {
                        v.s = s as f32;
                        return;
                    }
                }
                let mut best: Option<(f64, u32, f32)> = None;
                for e in 0..net.edge_count() as u32 {
                    if !net.edge_ok(e) || net.edge_recs[e as usize].slot_of(v.key).is_none() {
                        continue;
                    }
                    let (s, dist) = net.project(e, x, y);
                    if dist < 2.0 && best.as_ref().map_or(true, |b| dist < b.0) {
                        best = Some((dist, e, s as f32));
                    }
                }
                if let Some((_, e, s)) = best {
                    v.piece = e;
                    v.s = s;
                }
            });
            let runs = CycleInput::route(net, *id, &d, laid.see(net, &d))?;
            d.back = CycleInput::apply_runs(net, &mut d, runs);
            Some((*id, d))
        }
    }
}

impl CrossoverOffer {
    /// Whether every crossover it lays is a turnback.
    pub(super) fn turns_only(&self) -> bool {
        !self.specs.is_empty() && self.specs.iter().all(|s| s.turn)
    }
}

impl TrackApi {
    /// T-3975 / T-5415: plan the crossovers a line edit the strict route refused (`edit`) needs: its cheapest cycle with
    /// candidates (`turns.rs`) over the same runs `build_pending_line` verifies, laid on a sketch, and the edit checked
    /// on it. Stores `self.crossover_offer` on success.
    pub(super) fn plan_crossovers_for_edit(&mut self, edit: PendingLineEdit, from: EditFrom) -> PlacerOutcome {
        let (outcome, offer) = self.plan_crossovers_for_edit_inner(edit, None, from);
        if let Some(o) = offer {
            self.set_offer(o);
        }
        outcome
    }

    /// Read-only crossover planner: returns `(PlacerOutcome, Option<CrossoverOffer>)` without touching `self.crossover_offer`.
    /// `from` is the line before anything of the edit was sketched.
    pub(super) fn plan_crossovers_for_edit_inner(&mut self, edit: PendingLineEdit, seed: Option<CycleSeed>, from: EditFrom) -> (PlacerOutcome, Option<CrossoverOffer>) {
        let (id, d, via) = match &edit {
            PendingLineEdit::Line { id, data, .. } | PendingLineEdit::Detour { id, data, .. } => (*id, data, false),
            PendingLineEdit::Via { id, data, .. } => (*id, data, true),
        };
        let Some(inp) = CycleInput::of(&self.w.net, id, d, from.see(&self.w.net, d)) else { return (PlacerOutcome::Unreachable, None) };
        let inp = if via { inp.without_plats() } else { inp };
        let mut laid = Laid { from, ..Laid::default() };
        let (mut seed, mut res) = (seed, Ok(()));
        let verified = self.lay_used(id, false, &mut laid, |api, laid, again| {
            if !again {
                let mut known = turns::seed_known(laid, seed.take());
                res = api.lay_input(&inp, false, MidRun::Lay, true, laid, &mut known);
            }
            api.sketch_pending(&edit, laid)
        });
        let price = self.price_laid(&mut laid, verified);
        match (verified, res) {
            (true, _) if laid.specs.len() == laid.singles.len() => (
                PlacerOutcome::Offer,
                Some(CrossoverOffer { line: id, price, previews: laid.previews, specs: laid.specs, edit, pre_ops: vec![], saved_s: None }),
            ),
            (_, r) if laid.ops.is_empty() => (r.err().map(LayErr::stops).map_or(PlacerOutcome::Unreachable, |(from, to)| PlacerOutcome::NoRoom { from, to }), None),
            _ => (PlacerOutcome::Unreachable, None),
        }
    }

    /// T-3975 / T-5049: handle a `PlacerOutcome`: when `auto_crossovers` is ON (or `turnbacks_enabled()` for
    /// turnback-only offers) and an offer is ready, auto-apply it as temporary blueprint crossovers; otherwise emit
    /// `NeedCrossovers` or `NoRoomForCrossovers`, or `None` when `Unreachable`.
    pub(super) fn finish_placer(&mut self, line: u32, outcome: PlacerOutcome) -> Option<u32> {
        match outcome {
            PlacerOutcome::Offer => {
                let tb_only = self.resolved_offer().is_some_and(|o| o.turns_only());
                if self.auto_crossovers || (tb_only && self.turnbacks_enabled()) {
                    Some(self.apply_crossover_offer())
                } else {
                    Some(self.refuse(Issue::NeedCrossovers { line }))
                }
            }
            PlacerOutcome::NoRoom { from, to } => Some(self.refuse(Issue::NoRoomForCrossovers { line, from, to })),
            PlacerOutcome::Unreachable => None,
        }
    }

    /// T-3975 / T-5049: apply the pending crossover offer together with its line edit (and any turnback crossovers) in one
    /// undoable edit, without charging construction for blueprint crossovers on constructed track.
    pub(super) fn apply_crossover_offer(&mut self) -> u32 {
        self.resolved_offer();
        let Some(OfferState::Ready(offer)) = self.crossover_offer.take() else { return 1 };
        match self.apply_offer_inner(*offer) {
            Ok(r) => r,
            Err(issue) => self.refuse(issue),
        }
    }

    pub(super) fn set_offer(&mut self, offer: CrossoverOffer) {
        self.crossover_offer = Some(OfferState::Ready(Box::new(offer)));
    }

    // The worker can post the line before this search. Take the question first so a miss is final too.
    pub(super) fn resolved_offer(&mut self) -> Option<&CrossoverOffer> {
        if let Some(OfferState::Detour { id, before_hops }) = self.crossover_offer.take_if(|s| matches!(s, OfferState::Detour { .. })) {
            self.check_detour_offer(id, &before_hops);
        }
        match &self.crossover_offer {
            Some(OfferState::Ready(offer)) => Some(offer),
            _ => None,
        }
    }

    /// Lays each of `specs` as a crossover, blueprint unless `built` and the track under it is; false at the first that does not fit.
    pub(super) fn lay_specs(&mut self, specs: &[CrossoverSpec], built: bool, laid: &mut Laid) -> bool {
        specs.iter().all(|spec| {
            if let Some(n) = spec.node {
                find_join_for_spec(&self.w.net, n, spec).is_some_and(|(c, slots, length)| self.lay_join(n, c, slots, length, built, laid))
            } else {
                let host = if spec.alongside { find_host_for_spec(&self.w.net, spec) } else { None };
                if host.is_some_and(|(st, slots, from_hi)| self.lay_alongside(st, slots, from_hi, built, Fit::Tight, laid)) {
                    return true;
                }
                let plan = if let Some((e, clicks, slots)) = find_piece_for_spec(&self.w.net, spec) {
                    let built = built && self.w.net.edge_built[e as usize];
                    Fit::ORDER.into_iter().find_map(|fit| self.plan_crossover(e, clicks, slots, spec.way, built, fit).ok())
                } else {
                    find_singles_for_spec(&self.w.net, spec).and_then(|(a, b)| {
                        let built = built && [a.0, b.0].iter().all(|&e| self.w.net.edge_built[e as usize]);
                        self.plan_crossover_across(a, b, spec.way, built).ok()
                    })
                };
                plan.is_some_and(|plan| self.lay_plan(plan, spec.keys, spec.turn, laid))
            }
        })
    }

    /// Sketches the line of `edit` over the crossovers in `laid`; false where there are none or it can't run on them.
    pub(super) fn sketch_pending(&mut self, edit: &PendingLineEdit, laid: &mut Laid) -> bool {
        if laid.singles.is_empty() {
            return false;
        }
        let Some((id, mut d)) = build_pending_line(&self.w.net, edit, laid) else { return false };
        d.clear_circle_lists();
        self.w.sketch(Op::Line { id, data: Some(d) }, true).map(|inv| laid.sketched.push(inv)).is_ok()
    }

    /// Takes `laid` off and answers what the player pays for the blueprint its ops lay, junctions included
    /// (`trial_cost`); 0 where no player sees the figure or the ops are refused. `offered`: whether the plan is kept as
    /// an offer.
    pub(super) fn price_laid(&mut self, laid: &mut Laid, offered: bool) -> f64 {
        self.unsketch_laid(laid);
        // automatic crossovers lay the offer without asking, and a hover only asks whether there is one
        // (nor inside an edit still sketched, which the kept prices know nothing of: that offer's price is never read)
        let shown = offered && !self.auto_crossovers && self.dry.is_none() && !self.w.has_sketch();
        let price = if shown {
            let mut reader = super::kept::PriceReader::new(&mut self.kept, &mut self.touched);
            self.w.trial_cost(Op::Batch(laid.ops.clone()), &mut reader).unwrap_or(0.0)
        } else {
            0.0
        };
        self.release(&laid.nodes, &laid.edges);
        price
    }

    fn apply_offer_inner(&mut self, offer: CrossoverOffer) -> Result<u32, Issue> {
        let line = offer.line;
        let abort = |this: &mut Self, mut laid: Laid| -> Result<u32, Issue> {
            this.unsketch_laid(&mut laid);
            this.release(&laid.nodes, &laid.edges);
            Err(Issue::LinePath { line })
        };
        let mut laid = Laid { from: self.w.net.edit_from(line), ..Laid::default() };
        if !offer.pre_ops.is_empty() {
            let Ok(inv) = self.w.sketch(Op::Batch(offer.pre_ops.clone()), false) else { return abort(self, laid) };
            laid.sketched.push(inv);
            laid.ops.extend(offer.pre_ops.iter().cloned());
        }
        if !self.lay_specs(&offer.specs, false, &mut laid) {
            return abort(self, laid);
        }
        if !self.auto_crossovers {
            let mut specs = offer.specs.iter();
            laid.placed.retain(|_| specs.next().is_some_and(|s| s.turn));
        }
        let Some((id, mut d)) = build_pending_line(&self.w.net, &offer.edit, &laid) else { return abort(self, laid) };
        d.clear_circle_lists();
        let line_op = Op::Line { id, data: Some(d) };
        let old_xos = if self.w.net.line_ok(id) { self.line_crossovers(id) } else { vec![] };
        let Ok(inv) = self.w.sketch(line_op.clone(), false) else { return abort(self, laid) };
        laid.sketched.push(inv);
        laid.ops.push(line_op);
        if self.turnbacks_enabled() {
            let _ = self.lay_edit(id, false, &mut laid, None, &Default::default());
        } else {
            self.pick_free_platforms(id, None, &mut laid);
        }
        self.sketch_cleanup_turnbacks(&old_xos, &mut laid.sketched, &mut laid.ops);
        self.unsketch_laid(&mut laid);
        let broken = |w: &crate::track::world::TrackWorld| w.net.line_ok(line) && w.net.line_broken[line as usize];
        let r = self.commit(Op::Batch(std::mem::take(&mut laid.ops)), EditMode::free(false));
        if r != 0 {
            self.release(&laid.nodes, &laid.edges);
            return Ok(r);
        }
        if broken(&self.w) {
            self.take_back();
            self.release(&laid.nodes, &laid.edges);
            return Err(Issue::LinePath { line });
        }
        self.note_placed_turnbacks(laid.placed);
        Ok(0)
    }
}

#[wasm_bindgen]
impl TrackApi {
    /// T-5049 / T-5120: set whether stop/platform/via edits auto-build crossovers as temporary blueprints
    /// (charged on built host track when `finalize_line_crossovers` is called on exiting Edit stops).
    pub fn set_auto_crossovers(&mut self, on: bool) {
        if std::mem::replace(&mut self.auto_crossovers, on) != on {
            self.w.line_edits_changed();
        }
    }

    /// T-5049 / T-5120: whether auto-build crossovers is enabled.
    pub fn auto_crossovers(&self) -> bool {
        self.auto_crossovers
    }

    /// T-5049 / T-5120: finalize auto-placed blueprint crossovers for `line` (and its shares/twins) on exiting Edit stops.
    /// Cleans up stale unused temporary auto-blueprints; promotes crossovers on built host track to `built = true` and
    /// charges immediately (leaving them in blueprint if cash is short); keeps crossovers on blueprint host track in blueprint.
    /// Returns `[built_count, built_cost, unpaid_count, unpaid_cost, blueprint_count, cleaned_count]`, or empty if `line` is invalid.
    /// `built_cost` is the construction alone; `unpaid_cost` is all the edit needs, trains included.
    pub fn finalize_line_crossovers(&mut self, line: u32) -> Vec<f64> {
        self.issues.clear();
        self.money_short = None;
        if !self.w.net.line_ok(line) || self.w.net.is_bus(line) || self.w.net.is_ferry(line) {
            return vec![];
        }
        // 1. Clean up any stale unused temporary auto-blueprints across the network.
        let mut cleaned = 0usize;
        let candidates: Vec<u32> = self.placed_turnbacks.iter().map(|&(xo, _)| xo).collect();
        let stale = self.unneeded_turnbacks(&candidates);
        if !stale.is_empty() {
            let mut sketched = vec![];
            let mut clean_ops = vec![];
            for &xo in &stale {
                self.drop_turnback_ops(xo, &mut sketched, &mut clean_ops);
            }
            for inv in sketched.into_iter().rev() {
                self.w.unsketch(inv);
            }
            if !clean_ops.is_empty() && self.commit(Op::Batch(clean_ops), EditMode { history: EditHistory::Off { with_edit: true }, ..EditMode::free(false) }) == 0 {
                cleaned = stale.len();
            }
        }
        // 2. Collect auto-placed blueprint crossovers used by `line` and partition by host piece `built`.
        let mut xos = self.line_crossovers(line);
        let others: Vec<u32> = candidates.into_iter().filter(|&xo| self.is_blueprint_turnback(xo) && !xos.contains(&xo)).collect();
        if !others.is_empty() {
            let alone = self.alone_crossovers(line);
            xos.extend(others.into_iter().filter(|xo| alone.contains(xo)));
        }
        let mut to_build: Vec<u32> = vec![];
        let mut stay_bp: usize = 0;
        for xo in xos.into_iter().filter(|&xo| self.is_blueprint_turnback(xo)) {
            let host_built = (0..2).all(|w| {
                let links = self.w.net.linked_ends(xo << 1 | w, 0);
                !links.is_empty() && links.iter().all(|&(c, _)| self.w.net.edge_built[(c >> 1) as usize])
            });
            if host_built {
                to_build.push(xo);
            } else {
                stay_bp += 1;
            }
        }
        if to_build.is_empty() {
            return vec![0.0, 0.0, 0.0, 0.0, stay_bp as f64, cleaned as f64];
        }
        let ops: Vec<Op> = to_build
            .iter()
            .filter_map(|&xo| {
                Some(Op::Edge { id: xo, data: Some(self.w.net.edge_data(xo)?.all_built()) })
            })
            .collect();
        if ops.is_empty() {
            return vec![0.0, 0.0, 0.0, 0.0, stay_bp as f64, cleaned as f64];
        }
        let op = if ops.len() == 1 { ops[0].clone() } else { Op::Batch(ops) };
        if self.commit(op, EditMode { history: EditHistory::Built, ..EditMode::charged() }) != 0 {
            // a refused commit changes nothing, so the crossovers stay blueprint: unpaid only where money was the reason
            return match self.money_short {
                Some((need, _)) => vec![0.0, 0.0, to_build.len() as f64, need, stay_bp as f64, cleaned as f64],
                None => vec![0.0, 0.0, 0.0, 0.0, (stay_bp + to_build.len()) as f64, cleaned as f64],
            };
        }
        let charged = self.last.as_ref().map_or(0.0, |r| r.charge);
        // Keep `placed_turnbacks` entry intact (`is_blueprint_turnback` checks `!edge_built`), so built
        // automatic crossovers stay recognized (e.g. when a lengthened platform moves them out of the way).
        vec![to_build.len() as f64, charged, 0.0, 0.0, stay_bp as f64, cleaned as f64]
    }
    /// T-3975: info for the pending crossover offer: `[line, count, price_usdm]`, or empty when none is pending.
    pub fn crossover_offer_info(&mut self) -> Vec<f64> {
        let Some(o) = self.resolved_offer() else { return vec![] };
        vec![o.line as f64, o.specs.len() as f64, o.price]
    }

    /// T-5055: running time saved (s) by the pending detour crossover offer, or 0 when none is pending or it is an
    /// unreachable-track offer (`T-5054`).
    pub fn crossover_offer_saved_s(&mut self) -> f64 {
        self.resolved_offer().and_then(|o| o.saved_s).unwrap_or(0.0)
    }

    /// T-3975: preview S-curve vertices of the pending crossover offer: 4 vertices `[x, y, radius, level]` per
    /// planned crossover (16 floats each), or empty when none is pending.
    pub fn crossover_offer_verts(&mut self) -> Vec<f64> {
        let Some(o) = self.resolved_offer() else { return vec![] };
        let mut out = Vec::with_capacity(o.previews.len() * 16);
        for verts in &o.previews {
            for p in verts {
                out.extend_from_slice(&[p.x, p.y, p.radius, p.level.levels()]);
            }
        }
        out
    }

    /// T-3975: build the pending crossover offer and apply its line edit in one undoable edit (0 on success).
    pub fn accept_crossover_offer(&mut self) -> u32 {
        self.apply_crossover_offer()
    }

    /// T-3975: discard any pending crossover offer.
    pub fn clear_crossover_offer(&mut self) {
        self.crossover_offer = None;
    }

    /// T-5049 test helper: lay a real built turnback crossover on double-track `edge` near end `a` (if `near_a`) or
    /// end `b`, setting only the short stub between the crossover and that end to two-way (`way = [3, 3]`) so the rest
    /// of `edge` keeps full double-track capacity.
    #[cfg(test)]
    pub(crate) fn lay_test_turnback(w: &mut crate::track::world::TrackWorld, edge: u32, near_a: bool) {
        let mut api = TrackApi::new(-73.985, 40.758, w.net.right_hand);
        api.set_cash(1e9);
        std::mem::swap(&mut api.w, w);
        let len = api.w.net.edge_len[edge as usize];
        let (lo, hi) = if near_a { (250.0, 420.0_f64.min(len - 50.0)) } else { ((len - 420.0).max(50.0), len - 250.0) };
        let slots = if api.w.net.right_hand { [0, 1] } else { [1, 0] };
        let plan = api.plan_crossover(edge, [lo, hi], slots, 3, true, Fit::Normal).expect("test turnback crossover");
        let ops = plan.ops_with_two_way_stub(edge, !near_a, api.w.net.right_hand);
        assert_eq!(api.commit(Op::Batch(ops), EditMode::free(false)), 0, "{}", api.issues());
        std::mem::swap(&mut api.w, w);
    }
}
