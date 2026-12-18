//! T-5415b (notes/T-5415.md sections 1, 3 and 4.4): where a rail line's crossovers come from.
//!
//! **The rule.** A line runs its cheapest full cycle (`Network::route_cycle`), and the crossovers laid for it are
//! proposed by `Network::propose_cycle` first, each where the placer finds room nearest the spot the
//! search priced. A refused candidate is disabled and the cycle searched again. For remaining distant end turns,
//! the line's own route supplies the candidates beyond the throat. A spot the player removed
//! from the line's proposals (`LineData::xo_drops`, T-5834) is never laid on for that line again. No track's way
//! changes: a train turns on one-way double track through a stub turn (`stubturn.rs`). The one obligation outside that
//! ranking is Rule 1: at a Terminal terminus both legs of the arrival-side scissors, whether or not the cycle crosses
//! them (save a spot the player removed). A line keeps its own routed runs where they already join into one cycle, and
//! otherwise (or when sent with no path) takes the cycle found once its crossovers are laid, so no run jumps tracks.

use super::*;
pub(in crate::track::wasm) use crate::track::net::CycleInput;
use crate::track::net::{Candidate, Candidates, Cycle, CycleRuns, Proposal};

/// Whether path piece `e` counts as a crossover for a line's cleanup (R1).
fn path_crossover(net: &Network, e: u32) -> bool {
    net.edge_ok(e) && net.edge_tracks[e as usize] == 1 && net.stub_crossover(e, 0)
}

/// Crossovers sketched for one edit and not yet committed: the ops, their inverses, what they allocated, each one's
/// record, single, preview and spec.
#[derive(Default)]
pub(in crate::track::wasm) struct Laid {
    pub ops: Vec<Op>,
    pub sketched: Vec<Op>,
    pub nodes: Vec<u32>,
    pub edges: Vec<u32>,
    pub placed: Vec<((u32, u32), TurnbackRecord)>,
    pub singles: Vec<u32>,
    pub previews: Vec<Vec<Pi>>,
    pub specs: Vec<CrossoverSpec>,
}

impl Laid {
    pub(in crate::track::wasm) fn mark(&self) -> [usize; 8] {
        [self.ops.len(), self.sketched.len(), self.nodes.len(), self.edges.len(), self.placed.len(), self.singles.len(), self.previews.len(), self.specs.len()]
    }
}

/// The most times one line's cycle is searched again while laying its crossovers or after a refusal (T-5462: short
/// auto-crossovers split a throat into more pieces, each a candidate the search may try and refuse, t5228 Way B).
const LAY_ROUNDS: usize = 32;

/// Why `lay_input` / `lay_line` could not close a cycle: a candidate the placer refused, or a short crossover named
/// by `name_short` when strict `propose_cycle` found no cycle.
#[derive(Clone, Copy, Debug)]
pub(in crate::track::wasm) enum LayErr {
    Refused(u32, u32),
    Short(u32, u32),
}

impl LayErr {
    pub(in crate::track::wasm) fn stops(self) -> (u32, u32) {
        match self {
            Self::Refused(a, b) | Self::Short(a, b) => (a, b),
        }
    }
}

/// Which mid-run lane-change crossovers `lay_input` may lay.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::track::wasm) enum MidRun {
    Lay,
    /// Only until a cycle closes without them (the rest are a detour offer's).
    UntilClosed,
    /// Load repairs may change lanes only on the saved route, until a cycle closes.
    OwnTrack,
    /// Turnbacks only.
    Never,
}

/// Once a cycle closes, further lane changes belong to the detour offer.
pub(in crate::track::wasm) fn propose_cands(mid: MidRun, closed_on_track: bool) -> Candidates {
    match mid {
        MidRun::Never => Candidates::turnbacks(),
        MidRun::UntilClosed | MidRun::OwnTrack if closed_on_track => Candidates::turnbacks(),
        MidRun::OwnTrack => Candidates::own_track(),
        _ => Candidates::default(),
    }
}

// Each round refreshes this slot before trying one candidate. An unlay restores the earlier
// sketch, but a split can change the vias or lap bounds when the input is rebuilt.
type Known = Option<([usize; 8], CycleInput, Option<Cycle>)>;

#[cfg(test)]
thread_local! {
    static CHECK_REUSE: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
}

/// Index in cycle entries `all` where the train crosses candidate `c`.
pub(super) fn crossing_at(net: &Network, all: &[PathEntry], c: Candidate) -> Option<usize> {
    (0..all.len()).find(|&i| {
        let (p, q) = (all[i], all[(i + 1) % all.len()]);
        if let Some(n) = c.far {
            return path_edge(p) == path_edge(q) && path_dir(p) != path_dir(q) && net.path_nodes(p).1 == n;
        }
        path_edge(p) == c.piece && path_edge(q) == c.piece && path_part(p) == c.part && path_part(q) == c.part && {
            let k = [path_key(p), path_key(q)];
            k == [c.a_key, c.b_key] || k == [c.b_key, c.a_key]
        }
    })
}

/// Nearest stations with a platform either side of `all[i]` along cycle `all`: behind its start and at or ahead of its
/// end (`u32::MAX` where no distinct second station exists, e.g. a one-station loop).
pub(super) fn stops_beside(net: &Network, all: &[PathEntry], i: usize) -> (u32, u32) {
    let n = all.len();
    if n == 0 {
        return (u32::MAX, u32::MAX);
    }
    let from = (0..n)
        .map(|s| net.path_nodes(all[(i + n - s) % n]).0)
        .find(|&id| net.platform_len(id) > 0)
        .unwrap_or(u32::MAX);
    let to = (0..n)
        .map(|s| net.path_nodes(all[(i + s) % n]).1)
        .find(|&id| net.platform_len(id) > 0 && id != from)
        .unwrap_or(u32::MAX);
    (from, to)
}

/// Whether `st` is the first or last stop of a non-empty run.
pub(in crate::track::wasm) fn ends_line(stops: [&[u32]; 2], st: u32) -> bool {
    stops.iter().any(|r| r.first() == Some(&st) || r.last() == Some(&st))
}

/// Station pair for `Issue::NoRoomForCrossovers` at crossing `i` of `all`: `(st, st)` only for a reversal whose
/// nearest stop of the line both ways is the same end stop, otherwise `stops_beside`.
pub(super) fn no_room_stops(net: &Network, stops: [&[u32]; 2], all: &[PathEntry], i: usize) -> (u32, u32) {
    let n = all.len();
    if n == 0 {
        return (u32::MAX, u32::MAX);
    }
    let (p, q) = (all[i], all[(i + 1) % n]);
    if path_dir(p) != path_dir(q) {
        let in_stops = |id: u32| stops.iter().any(|r| r.contains(&id));
        let back = (0..n).map(|s| net.path_nodes(all[(i + n - s) % n]).1).find(|&id| in_stops(id));
        let fwd = (0..n).map(|s| net.path_nodes(all[(i + s) % n]).1).find(|&id| in_stops(id));
        if let Some(st) = back.filter(|&st| fwd == Some(st) && ends_line(stops, st)) {
            return (st, st);
        }
    }
    stops_beside(net, all, i)
}

impl TrackApi {
    #[cfg(test)]
    pub(in crate::track::wasm) fn disable_reuse_check_for_timing() {
        CHECK_REUSE.set(false);
    }

    fn existing_cycle(&self, inp: &CycleInput, out: &Laid, known: &mut Known) -> Option<Cycle> {
        let mark = out.mark();
        if let Some((_, _, answer)) = known.as_ref().filter(|(m, input, _)| *m == mark && input == inp) {
            #[cfg(test)]
            if CHECK_REUSE.get() {
                assert_eq!(*answer, self.w.net.route_cycle(&inp.runs()), "line {} at {mark:?}", inp.line_id());
            }
            return answer.clone();
        }
        let answer = self.w.net.route_cycle(&inp.runs());
        *known = Some((mark, inp.clone(), answer.clone()));
        answer
    }

    #[cfg(test)]
    pub(in crate::track::wasm) fn crossover_spot(&self, xo: u32) -> [f64; 2] {
        self.spot_along(xo, 0.5)
    }

    fn drop_spot(&self, xo: u32) -> [f64; 2] {
        // A tenth along an X leg puts the other leg 0.8 pitch away, beyond the half-pitch match.
        const DROP_FRACTION: f64 = 0.1;
        self.spot_along(xo, DROP_FRACTION)
    }

    fn spot_along(&self, xo: u32, t: f64) -> [f64; 2] {
        let net = &self.w.net;
        let key = net.edge_recs[xo as usize].recs()[0].key;
        let (x0, y0, _) = net.track_pos_at(xo, key, 0.0);
        let (x1, y1, _) = net.track_pos_at(xo, key, net.edge_len[xo as usize]);
        [quant(x0 + (x1 - x0) * t), quant(y0 + (y1 - y0) * t)]
    }

    /// T-6127 / T-5834 (I-drop): whether single `e` passes through plane point `p`
    /// (`p` projects inside `e`'s end-to-end segment and lies within `TRACK_PITCH_M / 2` of it).
    pub(super) fn passes_through(&self, e: u32, [px, py]: [f64; 2]) -> bool {
        let net = &self.w.net;
        if !net.edge_ok(e) || net.edge_recs[e as usize].n() == 0 {
            return false;
        }
        let key = net.edge_recs[e as usize].recs()[0].key;
        let (x0, y0, _) = net.track_pos_at(e, key, 0.0);
        let (x1, y1, _) = net.track_pos_at(e, key, net.edge_len[e as usize]);
        let (dx, dy) = (x1 - x0, y1 - y0);
        let len2 = dx * dx + dy * dy;
        if len2 <= 1e-12 {
            return false;
        }
        let (rx, ry) = (px - x0, py - y0);
        let t = (rx * dx + ry * dy) / len2;
        if !(0.0..=1.0).contains(&t) {
            return false;
        }
        let (qx, qy) = (x0 + t * dx, y0 + t * dy);
        (px - qx).hypot(py - qy) <= TRACK_PITCH_M * 0.5
    }

    /// T-5834 (I-drop): whether any single in `singles` passes through a spot in line `l`'s `xo_drops`.
    fn on_dropped(&self, l: u32, singles: &[u32]) -> bool {
        let drops = self.w.net.line_xo_drops(l);
        !drops.is_empty() && singles.iter().any(|&e| drops.iter().any(|&p| self.passes_through(e, p)))
    }

    /// T-5049: whether auto-turnback / auto-crossover placement is enabled on stop edits.
    pub(in crate::track::wasm) fn turnbacks_enabled(&self) -> bool {
        if self.auto_crossovers {
            return true;
        }
        #[cfg(test)]
        {
            self.auto_turnbacks
        }
        #[cfg(not(test))]
        {
            false
        }
    }

    // lines_on_edge omits the return run. Read both runs once, before any drop alters them.
    pub(in crate::track::wasm) fn crossover_users(&self) -> HashMap<u32, Vec<u32>> {
        let net = &self.w.net;
        let mut users = HashMap::<u32, Vec<u32>>::new();
        for l in self.rail_lines() {
            let mut record = |xo| {
                let lines = users.entry(xo).or_default();
                if lines.last() != Some(&l) {
                    lines.push(l);
                }
            };
            let back = net.line_back[l as usize].as_ref();
            for &p in net.line_path(l).iter().chain(back.into_iter().flat_map(|b| &b.path)) {
                let xo = path_edge(p);
                if path_crossover(net, xo) {
                    record(xo);
                }
            }
            let stops = net.line_stops(l);
            let ends = [stops.first(), stops.last(), back.and_then(|b| b.stops.last())];
            if ends.into_iter().flatten().any(|&n| net.station_upgrades(n) & crate::track::upgrades::TERMINAL != 0) {
                self.line_scissors(l, record);
            }
        }
        users
    }

    /// T-6127: whether line `l` is live, unbroken, valid, and has a running service (or a non-empty valid path while
    /// its service is still owed).
    #[cfg(test)]
    pub(in crate::track::wasm) fn line_running(&self, l: u32) -> bool {
        let net = &self.w.net;
        net.line_ok(l)
            && !net.line_broken[l as usize]
            && net.check_line(l).is_ok()
            && if self.w.owed_line(l) { !net.line_path(l).is_empty() } else { self.w.svc.lines[l as usize].ok }
    }

    /// T-5834: proposed blueprint auto crossovers of rail line `line` that no other rail line uses.
    pub(super) fn droppable(&self, line: u32) -> Vec<u32> {
        let net = &self.w.net;
        if !net.line_ok(line) || net.is_bus(line) || net.is_ferry(line) {
            return vec![];
        }
        let mut mine: Vec<u32> = self.line_crossovers(line).into_iter().filter(|&xo| self.is_blueprint_turnback(xo)).collect();
        if mine.is_empty() {
            return mine;
        }
        for other in 0..net.line_count() as u32 {
            if other == line || !net.line_ok(other) || net.is_bus(other) || net.is_ferry(other) {
                continue;
            }
            let ox = self.line_crossovers(other);
            mine.retain(|xo| !ox.contains(xo));
            if mine.is_empty() {
                break;
            }
        }
        mine
    }

    /// Unsketch and release everything `laid` gained since `mark`.
    pub(in crate::track::wasm) fn unlay_to(&mut self, laid: &mut Laid, mark: [usize; 8]) {
        for inv in laid.sketched.drain(mark[1]..).rev().collect::<Vec<_>>() {
            self.w.unsketch(inv);
        }
        let (nodes, edges) = (laid.nodes.split_off(mark[2]), laid.edges.split_off(mark[3]));
        self.release(&nodes, &edges);
        laid.ops.truncate(mark[0]);
        laid.placed.truncate(mark[4]);
        laid.singles.truncate(mark[5]);
        laid.previews.truncate(mark[6]);
        laid.specs.truncate(mark[7]);
    }

    /// Unsketch all of `laid`, keeping its ops and allocations for the commit.
    pub(in crate::track::wasm) fn unsketch_laid(&mut self, laid: &mut Laid) {
        for inv in std::mem::take(&mut laid.sketched).into_iter().rev() {
            self.w.unsketch(inv);
        }
    }

    /// Sketch crossover `plan` (joining track `keys`, a turnback where `turn`) into `out`; false where it does not fit.
    pub(super) fn lay_plan(&mut self, plan: PlannedCrossover, keys: [u8; 2], turn: bool, out: &mut Laid) -> bool {
        match self.w.sketch_partial(Op::Batch(plan.ops.clone())) {
            Ok(inv) => {
                out.sketched.push(inv);
                out.ops.extend(plan.ops);
                out.nodes.extend(plan.nodes);
                out.edges.extend(plan.edges);
                out.placed.push(((plan.single, plan.single_end0), TurnbackRecord::default()));
                out.singles.push(plan.single);
                out.previews.push(plan.verts);
                out.specs.push(CrossoverSpec { ends: [plan.ends[0].1, plan.ends[1].1], keys, way: 3, turn });
                true
            }
            Err(_) => {
                self.release(&plan.nodes, &plan.edges);
                false
            }
        }
    }

    /// Lay candidate `c` of proposal `cy`: a turnback behind where the train arrives at its stop, or a crossover from the
    /// start of the part it is crossed in; Err with the stops either side where the placer finds no room, Ok laying
    /// nothing where `cy`'s path does not cross `c`.
    pub(super) fn lay_candidate(&mut self, c: Candidate, cy: &Proposal, runs: &CycleRuns, built: bool, out: &mut Laid) -> Result<(), (u32, u32)> {
        let all: Vec<PathEntry> = cy.cycle.runs.iter().flatten().copied().collect();
        let Some(i) = crossing_at(&self.w.net, &all, c) else { return Ok(()) };
        let (p, q) = (all[i], all[(i + 1) % all.len()]);
        let net = &self.w.net;
        let station = net.path_nodes(p).1;
        let recs = &net.edge_recs[path_edge(p) as usize];
        let laid = match (recs.slot_of(path_key(p)), recs.slot_of(path_key(q))) {
            (Some(sp), Some(sq)) => {
                let (sp, sq) = (sp as usize, sq as usize);
                if path_dir(p) != path_dir(q) {
                    let need = TurnNeed::at(net, station, path_edge(p), path_dir(p), sp, sq);
                    let walks = [Walk::Throat, Walk::PastMerge, Walk::PastJunction(c.far.is_none().then_some(&all))];
                    let mirror;
                    let (start, facing, cap, turn) = if c.far.is_some() {
                        let first = &cy.cycle.runs[0];
                        mirror = if i >= first.len() && crate::track::runs::stops_closed(runs.runs[0]) { net.mirror_of(first) } else { vec![] };
                        let turn = FarTurn { shunt_m: cy.shunt_m, tram: runs.tram, mirror: &mirror };
                        (self.far_start(&need), false, None, Some(turn))
                    } else {
                        // Another crossover in the same part shares its room.
                        let shared = cy.laid.iter().any(|o| *o != c && o.piece == c.piece && o.part == c.part);
                        let half = shared.then(|| net.entry_d(p).map(|d| net.d_window(d))).flatten().map(|(w0, w1, _)| (w1 - w0 - BRANCH_CLEAR - 2.0) * 0.5);
                        let k = [path_key(p), path_key(q)];
                        let facing = [c.a_key, c.b_key] != if path_dir(p) == 1 { k } else { [k[1], k[0]] };
                        (self.arrival_start(&need), facing, half, None)
                    };
                    #[cfg(test)]
                    let pre_fits = (c.far.is_none() && crate::track::net::bound_mode() == crate::track::net::Bound::Check)
                        .then(|| self.w.net.turn_room(need.station, need.edge, need.dir_in, [need.slot_in, need.slot_out]).fits(facing, need.is_terminal));
                    let ok = self.lay_turn(&need, start, facing, built, cap, turn, &walks, out);
                    #[cfg(test)]
                    if ok {
                        if let Some(fits) = pre_fits {
                            assert!(
                                fits,
                                "lay_turn laid a crossover failing turn_room.fits(facing={facing}, terminal={}) at station {} edge {} dir {} slots [{}, {}]",
                                need.is_terminal, need.station, need.edge, need.dir_in, need.slot_in, need.slot_out
                            );
                        }
                    }
                    ok
                } else {
                    self.lay_on_part(p, q, [sp, sq], None, built, out)
                }
            }
            _ => false,
        };
        laid.then_some(()).ok_or_else(|| no_room_stops(&self.w.net, runs.runs, &all, i))
    }

    /// T-6932: relax the proposer's room gate (`any_room`) over `cands` and return the station pair (`no_room_stops`)
    /// at the first crossover that was short of room.
    fn name_short(&self, runs: &CycleRuns, cands: &Candidates) -> Option<(u32, u32)> {
        let mut off = Candidates { any_room: true, ..cands.clone() };
        let prop = self.w.net.propose_cycle(runs, &mut off)?;
        let c = prop.laid.iter().copied().find(|c| c.short)?;
        let all: Vec<PathEntry> = prop.cycle.runs.iter().flatten().copied().collect();
        let i = crossing_at(&self.w.net, &all, c)?;
        Some(no_room_stops(&self.w.net, runs.runs, &all, i))
    }

    /// T-6932: if `inp` closes no strict cycle but closes once the proposer's room gate is relaxed (`any_room`),
    /// return the station pair (`no_room_stops`) at the first crossover that was short of room.
    pub(in crate::track::wasm) fn short_room(&self, inp: &CycleInput) -> Option<(u32, u32)> {
        let runs = inp.runs();
        if self.w.net.propose_cycle(&runs, &mut Candidates::default()).is_some() {
            return None;
        }
        self.name_short(&runs, &Candidates::default())
    }

    fn lay_on_part(&mut self, p: PathEntry, q: PathEntry, slots: [usize; 2], shunt: Option<FarTurn<'_>>, built: bool, out: &mut Laid) -> bool {
        let net = &self.w.net;
        let e = path_edge(p);
        let Some((w0, w1, _)) = net.entry_d(p).map(|d| net.d_window(d)) else { return false };
        let turn = path_dir(p) != path_dir(q);
        // On the approach the platform is at the exit of p. Past it the platform is at the entrance.
        let near_hi = (path_dir(p) == 1) ^ (turn && shunt.is_none());
        let spot = [false, true].into_iter().find_map(|agg| {
            self.spot_on_piece_ex(e, (w0, w1), slots, near_hi, None, None, shunt, agg).map(|s| (s, agg))
        });
        let Some(([lo, hi], agg)) = spot else { return false };
        #[cfg(test)]
        if crate::track::net::bound_mode() == crate::track::net::Bound::Check {
            let xr = self.w.net.xo_room(e, (w0, w1), slots);
            let xl = self.w.net.xo_least(e, slots);
            assert!(xr >= xl, "lay_on_part laid a spot failing xo_room ({xr}) >= xo_least ({xl}) on edge {e} slots {slots:?}");
        }
        let clicks = if path_dir(p) == 0 { [lo, hi] } else { [hi, lo] };
        let Ok(plan) = self.plan_crossover_ex(e, clicks, slots, 3, built && net.edge_built[e as usize], agg) else { return false };
        self.lay_plan(plan, [path_key(p), path_key(q)], turn, out)
    }

    fn lay_far_end(&mut self, inp: &CycleInput, cycle: &Cycle, built: bool, out: &mut Laid) -> Option<Cycle> {
        use crate::track::params::XO_TIE_S;
        let runs = inp.runs();
        let paths = cycle.runs.each_ref().map(Vec::as_slice);
        for end in self.w.net.far_end_turns(&runs, paths) {
            let net = &self.w.net;
            let mut back = std::collections::HashMap::new();
            for &q in end.returning {
                back.entry((path_edge(q), path_part(q), 1 - path_dir(q))).or_insert_with(Vec::new).push(q);
            }
            let mut pieces = Vec::new();
            let far = FarTurn { shunt_m: net.shunt_m(runs.runs[0]), tram: runs.tram, mirror: &[] };
            for (side, shunt) in [(end.past, Some(far)), (end.approach, None)] {
                let mut distance = -end.reach;
                for i in 0..side.len() {
                    let p = side[if shunt.is_some() { i } else { side.len() - 1 - i }];
                    if let Some(matches) = back.get(&(path_edge(p), path_part(p), path_dir(p))) {
                        for &q in matches {
                            if path_key(p) != path_key(q) {
                                pieces.push((distance, p, q, shunt));
                            }
                        }
                    }
                    distance += net.entry_len(p);
                }
            }
            pieces.sort_by(|a, b| a.0.total_cmp(&b.0));
            for (_, p, q, shunt) in pieces {
                let recs = &self.w.net.edge_recs[path_edge(p) as usize];
                let [Some(a), Some(b)] = [p, q].map(|x| recs.slot_of(path_key(x))) else { continue };
                let mark = out.mark();
                if !self.lay_on_part(p, q, [a as usize, b as usize], shunt, built, out) { continue; }
                if !self.on_dropped(inp.line_id(), &out.singles[mark[5]..]) {
                    if let Some(after) = self.w.net.route_cycle(&runs).filter(|c| c.cost_s < cycle.cost_s - XO_TIE_S) {
                        return Some(after);
                    }
                }
                self.unlay_to(out, mark);
            }
        }
        None
    }

    /// Where a far-flavour turn for `need` starts past the platform: `(edge, start_s, fwd, slots)` as `arrival_start`.
    fn far_start(&self, need: &TurnNeed) -> Option<(u32, f64, bool, [usize; 2])> {
        let (e, toward, s, slots) = self.w.net.past_platform_start(need.station, need.edge, need.dir_in, [need.slot_in, need.slot_out])?;
        Some((e, s, toward == 1, slots))
    }

    /// Lay a turnback for `need` walking out from `start` (`arrival_start`, or `far_start` past the platform; the facing
    /// leg of a scissors where `facing`), nearest the platform within the terminal throat; false where none fits. T-5462:
    /// where the other leg is there already, on its two nodes as an X scissors when it takes one.
    pub(super) fn lay_turn(
        &mut self, need: &TurnNeed, start: Option<(u32, f64, bool, [usize; 2])>, facing: bool,
        built: bool, cap: Option<f64>, turn: Option<FarTurn<'_>>, walks: &[Walk<'_>], out: &mut Laid,
    ) -> bool {
        let Some((e, s, fwd, slots)) = start else { return false };
        let net = &self.w.net;
        let mate = net.crossover_on_side_info(need.station, e, s, fwd, slots, Some(!facing));
        let x_host = mate.filter(|&(x, mid_e, w, pair)| {
            net.crossover(x).and_then(|r| r.only_host()) == Some(mid_e) && net.host_room(mid_e, w, pair, turn)
        });
        if let Some((_, mid_e, mid_far_w, mid_slots)) = x_host {
            // (as tight as its mate, which may have been fitted down to `min_radius`)
            if self.lay_alongside(mid_e, mid_slots, facing == (mid_far_w == 1), built, true, out) {
                return true;
            }
        }
        // Even a tight fit beside the platform takes precedence over a normal fit beyond a merge.
        let Some(spot) = walks.iter().find_map(|&walk| {
            [false, true].into_iter().find_map(|agg| self.spot_on_side_ex(need.station, e, s, fwd, slots, cap, turn, agg, walk))
        }) else {
            return !facing && turn.is_none() && !need.is_terminal && self.lay_past_split(need.station, e, s, fwd, slots, built, out);
        };
        if spot.parallel_host {
            return self.lay_alongside(spot.edge, spot.slots, facing != spot.toward_hi, built, spot.aggressive, out);
        }
        let keys = spot.slots.map(|x| self.w.net.edge_recs[spot.edge as usize].recs()[x].key);
        let xo_built = built && self.w.net.edge_built[spot.edge as usize];
        let [lo, hi] = spot.span;
        let clicks = if facing == spot.toward_hi { [lo, hi] } else { [hi, lo] };
        let Ok(plan) = self.plan_crossover_ex(spot.edge, clicks, spot.slots, 3, xo_built, spot.aggressive) else { return false };
        self.lay_plan(plan, keys, true, out)
    }

    fn lay_past_split(&mut self, station: u32, e: u32, s: f64, fwd: bool, slots: [usize; 2], built: bool, out: &mut Laid) -> bool {
        let Some(spot) = [false, true].into_iter().find_map(|agg| self.spot_past_split(station, e, s, fwd, slots, agg)) else {
            return false;
        };
        let net = &self.w.net;
        let keys = [net.edge_recs[spot.a.0 as usize].recs()[0].key, net.edge_recs[spot.b.0 as usize].recs()[0].key];
        let xo_built = built && net.edge_built[spot.a.0 as usize] && net.edge_built[spot.b.0 as usize];
        let Ok(plan) = self.plan_crossover_across(spot.a, spot.b, 3, xo_built) else { return false };
        self.lay_plan(plan, keys, true, out)
    }

    /// Lay a two-way crossover single between `slots` of existing crossover host `mid_e` on its two nodes
    /// (`plan_parallel_crossover`); false where it does not fit.
    fn lay_alongside(&mut self, mid_e: u32, slots: [usize; 2], from_hi: bool, built: bool, aggressive: bool, out: &mut Laid) -> bool {
        let xo_built = built && self.w.net.edge_built[mid_e as usize];
        let Some((ops, edges, key)) = self.plan_parallel_crossover(mid_e, slots, from_hi, 3, xo_built, aggressive) else { return false };
        match self.w.sketch(Op::Batch(ops.clone()), false) {
            Ok(inv) => {
                out.sketched.push(inv);
                out.ops.extend(ops);
                out.edges.extend(edges);
                out.placed.push((key, TurnbackRecord::default()));
                out.singles.push(key.0);
                true
            }
            Err(_) => {
                self.release(&[], &edges);
                false
            }
        }
    }

    /// Lay the crossovers cycle `inp` needs, one per round so each subsequent candidate sees fresh piece ids after
    /// earlier splits; on a refusal disable that candidate and search again. Mid-run lane-change candidates as `mid`
    /// allows. Err with the stops either side of a candidate no room was found for when no cycle closes without it.
    pub(super) fn lay_input(&mut self, inp: &CycleInput, built: bool, mid: MidRun, refuse: bool, out: &mut Laid, known: &mut Known) -> Result<(), LayErr> {
        let mut cands = propose_cands(mid, false);
        let mut refused = None;
        let mut best_closed = f64::INFINITY;
        let mut mark_closed = out.mark();
        // (each candidate laid, with the index in `out.singles` and the id of the first single laid for it)
        let mut laid_for: Vec<(Candidate, usize, u32)> = vec![];
        for _ in 0..LAY_ROUNDS {
            let runs = inp.runs();
            let mut existing = self.existing_cycle(inp, out, known);
            if let Some(ex) = &existing {
                if ex.cost_s < best_closed - 1e-3 {
                    best_closed = ex.cost_s;
                    mark_closed = out.mark();
                }
                cands.mid = propose_cands(mid, true).mid;
            }
            // Each sketch can split a piece and rewrite the saved entries on both runs.
            cands.mid.refresh(|| self.stored_paths(inp.line_id()).into_iter().flatten().copied().map(path_edge).collect());
            let Some(p) = self.w.net.propose_cycle(&runs, &mut cands) else {
                if best_closed.is_finite() && out.singles.len() > mark_closed[5] {
                    self.unlay_to(out, mark_closed);
                }
                if refused.is_none() && !best_closed.is_finite() && refuse {
                    return self.name_short(&runs, &cands).map_or(Ok(()), |(a, b)| Err(LayErr::Short(a, b)));
                }
                return refused.map_or(Ok(()), |(a, b)| Err(LayErr::Refused(a, b)));
            };
            let Some(&c) = p.laid.first() else {
                if best_closed.is_finite() && out.singles.len() > mark_closed[5] {
                    self.unlay_to(out, mark_closed);
                    existing = self.existing_cycle(inp, out, known);
                }
                if let Some(after) = existing.and_then(|ex| self.lay_far_end(inp, &ex, built, out)) {
                    best_closed = after.cost_s;
                    mark_closed = out.mark();
                    *known = Some((mark_closed, inp.clone(), Some(after)));
                    continue;
                }
                return Ok(());
            };
            // (offered again while what was laid for it stands: the cycle does not run that, so another copy along the
            // throat would not serve it either)
            if laid_for.iter().any(|&(x, i, s)| x == c && out.singles.get(i) == Some(&s)) {
                cands.disabled.push(c);
                continue;
            }
            let mark = out.mark();
            match self.lay_candidate(c, &p, &runs, built, out) {
                // (not found on the cycle's path: searching again would offer it again every round)
                Ok(_) if out.mark() == mark => cands.disabled.push(c),
                // T-5834 (I-drop): never lay a crossover through a spot the player removed for this line;
                // kept apart from `refused` so a dropped spot never turns into "No room for crossovers".
                Ok(_) if self.on_dropped(inp.line_id(), &out.singles[mark[5]..]) => {
                    self.unlay_to(out, mark);
                    cands.disabled.push(c);
                }
                Ok(()) => {
                    laid_for.extend(out.singles.get(mark[5]).map(|&s| (c, mark[5], s)));
                }
                Err(stops) => {
                    // Unlay speculative crossovers laid since the last closed cycle when `c` was on a piece predating
                    // them, so a crossover laid for a later-refused candidate is not left behind as an orphan.
                    if !out.edges[mark_closed[3]..mark[3]].contains(&c.piece) {
                        self.unlay_to(out, mark_closed);
                    } else {
                        self.unlay_to(out, mark);
                    }
                    cands.disabled.push(c);
                    refused = Some(stops);
                }
            }
        }
        if best_closed.is_finite() && out.singles.len() > mark_closed[5] {
            self.unlay_to(out, mark_closed);
        }
        refused.map_or(Ok(()), |(a, b)| Err(LayErr::Refused(a, b)))
    }

    /// Write line `l`'s cheapest existing cycle onto the sketched world (and into `out` when recording a plan),
    /// skipping lines with no path or whose runs already join unless `force` (a line sent with no path takes the cycle
    /// found once its crossovers are laid). Returns whether `l` was rewritten.
    pub(in crate::track::wasm) fn write_cycle_runs(&mut self, l: u32, force: bool, mut out: Option<(&mut Laid, &mut Known)>) -> bool {
        let Some(mut d) = self.w.net.line_data(l) else { return false };
        if !force && (d.path.is_empty() || self.runs_join(l)) {
            return false;
        }
        let first = out.as_mut().and_then(|(laid, known)| {
            CycleInput::of(&self.w.net, l, &d, true).map(|inp| self.existing_cycle(&inp, laid, known))
        });
        if !CycleInput::on_track_with(&self.w.net, l, &mut d, first) {
            return false;
        }
        let op = Op::Line { id: l, data: Some(d) };
        let Ok(inv) = self.w.sketch(op.clone(), false) else { return false };
        if let Some((out, _)) = out {
            out.sketched.push(inv);
            out.ops.push(op);
        }
        true
    }

    /// Turn need at arrival entry `a`, pairing its track with `other_platform_slot` on the station's 2+-track piece.
    fn turn_need_at(&self, a: PathEntry) -> Option<TurnNeed> {
        let net = &self.w.net;
        let station = net.path_nodes(a).1;
        let e = net.anchor_of(station).map_or(path_edge(a), |x| x.0);
        if !net.edge_ok(e) || net.edge_tracks[e as usize] < 2 || path_edge(a) != e {
            return None;
        }
        let s_in = net.edge_recs[e as usize].slot_of(path_key(a))? as usize;
        let s_out = other_platform_slot(net, station, e, s_in)?;
        Some(TurnNeed::at(net, station, e, path_dir(a), s_in, s_out))
    }

    /// Whether existing cycle `cy` already has both arrival-side scissors legs at every Terminal terminus on the
    /// arrival track and its partner (so Rule 1 needs nothing new, and a 4-track line reusing an existing pair's
    /// scissors does not lay orphan scissors on another pair first).
    fn cycle_has_terminal_scissors(&self, cy: &Cycle) -> bool {
        let net = &self.w.net;
        [cy.runs[0].last().copied(), cy.runs[1].last().copied()].into_iter().flatten().all(|a| {
            let station = net.path_nodes(a).1;
            if net.station_upgrades(station) & crate::track::upgrades::TERMINAL == 0 {
                return true;
            }
            let Some(need) = self.turn_need_at(a) else { return true };
            [false, true].into_iter().all(|f| self.throat_crossover(&need, Some(f)).is_some())
        })
    }

    fn terminal_scissors(&mut self, l: u32, built: bool, out: &mut Laid, known: &mut Known) {
        let existing = CycleInput::line(&self.w.net, l).and_then(|inp| self.existing_cycle(&inp, out, known));
        if !existing.as_ref().is_some_and(|cy| self.cycle_has_terminal_scissors(cy)) {
            self.ensure_terminal_scissors(l, built, out);
        }
    }

    pub(in crate::track::wasm) fn try_turns(
        &mut self, l: u32, lay: Option<(bool, MidRun)>, out: &mut Laid,
        mut accept: impl FnMut(&Self, &Laid) -> bool,
    ) -> bool {
        let mark = out.mark();
        if let Some((built, mid)) = lay {
            let _ = self.lay_line(l, built, mid, false, true, out);
        } else {
            self.write_cycle_runs(l, true, Some((out, &mut None)));
        }
        if self.runs_join(l) && accept(self, out) {
            return true;
        }
        self.unlay_to(out, mark);
        false
    }

    /// Lay Rule 1's Terminal scissors (before the cost search when `l` already has a path; once routed when sent with
    /// no path), then line `l`'s cycle crossovers (mid-run ones as `mid` allows, the rest left to `check_detour_offer`),
    /// then write its runs as one cycle (forced when sent with no path or after laying crossovers, else where they do
    /// not already join). Err as `lay_input`, only where `refuse`.
    pub(in crate::track::wasm) fn lay_line(&mut self, l: u32, built: bool, mid: MidRun, refuse: bool, force: bool, out: &mut Laid) -> Result<(), LayErr> {
        let mut known = None;
        let had_path = !self.w.net.line_path(l).is_empty();
        if had_path {
            self.terminal_scissors(l, built, out, &mut known);
        }
        let Some(inp) = CycleInput::line(&self.w.net, l) else { return Ok(()) };
        let before = out.singles.len();
        let res = self.lay_input(&inp, built, mid, refuse, out, &mut known);
        self.write_cycle_runs(l, force || !had_path || out.singles.len() > before, Some((out, &mut known)));
        if !had_path && !self.w.net.line_path(l).is_empty() {
            let before_sc = out.singles.len();
            self.terminal_scissors(l, built, out, &mut known);
            if out.singles.len() > before_sc {
                self.write_cycle_runs(l, true, Some((out, &mut known)));
            }
        }
        if refuse { res } else { Ok(()) }
    }

    /// Re-lay crossovers for `lines` (`(line, built, refuse)`) on an edit already sketched into `laid`, cleaning up
    /// crossovers they no longer use. With `refuse`, returns `NoRoomForCrossovers` (falling back to `fallback_node` if
    /// `lay_line` named no stop pair); without it, unlays a line that still does not join so nothing is left half-laid.
    pub(in crate::track::wasm) fn relay_broken(
        &mut self,
        lines: impl IntoIterator<Item = (u32, bool, bool)>,
        fallback_node: Option<u32>,
        laid: &mut Laid,
    ) -> Result<(), Issue> {
        let lines: Vec<_> = lines.into_iter().collect();
        let old_xos: Vec<_> = lines.iter().flat_map(|&(l, _, _)| self.line_crossovers(l)).collect();
        for (line, built, refuse) in lines {
            let mark = laid.mark();
            let relay = self.lay_line(line, built, MidRun::UntilClosed, refuse, false, laid);
            if relay.is_err() || !self.runs_join(line) {
                if refuse {
                    let (from, to) = relay.err().map(LayErr::stops).unwrap_or_else(|| {
                        let node = fallback_node.unwrap_or(u32::MAX);
                        let stops = self.w.net.line_data(line).map(|d| crate::track::net::run_stop_nodes(&d)).unwrap_or_default();
                        (node, if ends_line([&stops[0], &stops[1]], node) { node } else { u32::MAX })
                    });
                    return Err(Issue::NoRoomForCrossovers { line, from, to });
                }
                self.unlay_to(laid, mark);
            }
        }
        self.sketch_cleanup_turnbacks(&old_xos, &mut laid.sketched, &mut laid.ops);
        Ok(())
    }

    /// Sketch station edit `ops` and re-lay blueprint crossovers for any joining rail/tram line over `touched` pieces
    /// that stops joining and has no cycle left. Unsketches before returning so the caller can commit or fall back.
    pub(in crate::track::wasm) fn relay_station_ops(&mut self, ops: &[Op], touched: &[u32]) -> Laid {
        let mut laid = Laid::default();
        let mut cands = self.w.net.lines_over(touched);
        cands.sort_unstable();
        cands.dedup();
        cands.retain(|&l| {
            self.w.net.line_ok(l)
                && !self.w.net.is_bus(l)
                && !self.w.net.is_ferry(l)
                && !self.w.net.line_broken[l as usize]
                && self.runs_join(l)
        });
        if cands.is_empty() {
            return laid;
        }
        if let Ok(inv) = self.w.sketch(Op::Batch(ops.to_vec()), false) {
            laid.sketched.push(inv);
            let broken: Vec<_> = cands
                .into_iter()
                .filter(|&l| !self.runs_join(l) && !self.line_cycle_closes(l))
                .map(|l| (l, false, false))
                .collect();
            if !broken.is_empty() {
                let _ = self.relay_broken(broken, None, &mut laid);
            }
            self.unsketch_laid(&mut laid);
        }
        laid
    }

    pub(in crate::track::wasm) fn stored_paths(&self, l: u32) -> [&[PathEntry]; 2] {
        let net = &self.w.net;
        [net.line_path(l), net.line_back[l as usize].as_ref().map_or(&[], |b| &b.path)]
    }

    pub(in crate::track::wasm) fn stored_paths_run(&self, l: u32) -> bool {
        self.stored_paths(l).into_iter().all(|path| self.w.net.path_runs(path))
    }

    /// A closed join cannot make an invalid step inside either run traversable.
    pub(in crate::track::wasm) fn runs_join(&self, l: u32) -> bool {
        let net = &self.w.net;
        let [path, back] = self.stored_paths(l);
        !path.is_empty() && (net.line_runs_once(l) || !back.is_empty()) && self.stored_paths_run(l)
            && net.line_gap(net.line_runs(l), path, back).is_none()
    }

    /// Whether live line `l` closes a cycle on existing track now.
    pub(in crate::track::wasm) fn line_cycle_closes(&self, l: u32) -> bool {
        CycleInput::line(&self.w.net, l).is_some_and(|inp| self.w.net.route_cycle(&inp.runs()).is_some())
    }

    /// The turns at each run end of rail line `l` on a piece of 2+ tracks: the track it arrives on and the arrival
    /// track's partner (`other_platform_slot`). Only an open line can infer its missing arrival from its departure.
    pub(in crate::track::wasm) fn line_turns(&self, l: u32) -> Vec<TurnNeed> {
        let net = &self.w.net;
        let path = net.line_path(l);
        if path.is_empty() || net.is_bus(l) || net.is_ferry(l) {
            return vec![];
        }
        let kind = net.line_loop(l);
        if kind == crate::track::net::LoopKind::Circle {
            return vec![];
        }
        let back = net.line_back[l as usize].as_ref().and_then(|b| b.path.last().copied())
            .or_else(|| (kind == crate::track::net::LoopKind::None).then(|| net.partner_entry(path[0])).flatten());
        let arrivals = path.last().copied().into_iter().chain(back);
        let mut out: Vec<TurnNeed> = vec![];
        for a in arrivals {
            if let Some(need) = self.turn_need_at(a) {
                if !out.iter().any(|n| n.station == need.station) {
                    out.push(need);
                }
            }
        }
        out
    }

    /// Rule 1: at each Terminal terminus of line `l`, both legs of the arrival-side scissors, the trailing one first
    /// (T-5462: the facing one across its two nodes as an X where it fits there, `lay_turn`).
    pub(super) fn ensure_terminal_scissors(&mut self, l: u32, built: bool, out: &mut Laid) {
        for need in self.line_turns(l).into_iter().filter(|n| n.is_terminal) {
            for facing in [false, true] {
                let need = self.line_turns(l).into_iter().find(|n| n.station == need.station).unwrap_or(need);
                if self.throat_crossover(&need, Some(facing)).is_none() {
                    let mark = out.mark();
                    let start = self.arrival_start(&need);
                    if self.lay_turn(&need, start, facing, built, None, None, &[Walk::Throat], out)
                        && self.on_dropped(l, &out.singles[mark[5]..])
                    {
                        self.unlay_to(out, mark);
                    }
                }
            }
        }
    }

    /// The crossover of `need`'s two tracks nearest its platform on the arrival side, within the terminal throat
    /// (trailing or facing as `facing` asks, either where None).
    pub(in crate::track::wasm) fn throat_crossover(&self, need: &TurnNeed, facing: Option<bool>) -> Option<u32> {
        let (e, s, fwd, slots) = self.arrival_start(need)?;
        self.w.net.crossover_on_side_info(need.station, e, s, fwd, slots, facing).map(|x| x.0)
    }

    /// T-5415 section 4.4: the crossovers line `l` uses: those its runs cross, and both legs of each Terminal terminus's
    /// arrival-side scissors.
    pub(in crate::track::wasm) fn line_crossovers(&self, l: u32) -> Vec<u32> {
        let net = &self.w.net;
        let mut out: Vec<u32> = vec![];
        let back = net.back_path(l).unwrap_or_default();
        for e in net.line_path(l).iter().chain(back.iter()).map(|&p| path_edge(p)) {
            if path_crossover(net, e) && !out.contains(&e) {
                out.push(e);
            }
        }
        self.line_scissors(l, |x| {
            if !out.contains(&x) {
                out.push(x);
            }
        });
        out
    }

    pub(in crate::track::wasm) fn line_scissors(&self, l: u32, mut scissors: impl FnMut(u32)) {
        for need in self.line_turns(l).into_iter().filter(|n| n.is_terminal) {
            for facing in [false, true] {
                if let Some(x) = self.throat_crossover(&need, Some(facing)) {
                    scissors(x);
                }
            }
        }
    }

    /// Sketch removal of one crossover `xo` (clearing its links, restoring any turnback track ways /
    /// station pin, and rejoining the three split halves into one piece where compatible), appending ops and inverses.
    pub(in crate::track::wasm) fn drop_turnback_ops(&mut self, xo: u32, sketched: &mut Vec<Op>, ops_out: &mut Vec<Op>) {
        let (n1, n2, mid, linked, rec) = {
            let net = &self.w.net;
            let (n1, n2) = (net.edge_a[xo as usize], net.edge_b[xo as usize]);
            let host = net.crossover(xo);
            let orphan = net.orphan_host(xo);
            let mid = host.as_ref().and_then(|r| r.only_host()).or(orphan);
            let linked = (host.is_none() && orphan.is_none()).then(|| {
                std::array::from_fn::<_, 2, _>(|w| {
                    net.linked_ends(xo << 1 | w as u32, 0).first().map(|&(c, _)| (c >> 1, c & 1))
                })
            });
            let end0 = net.edge_recs[xo as usize].recs()[0].end[0];
            let rec = self.placed_turnbacks.get(&(xo, end0)).cloned();
            (n1, n2, mid, linked, rec)
        };
        let mut del_ops = vec![Op::DeleteEdge { id: xo }];
        for n in [n1, n2] {
            if self.w.net.port_count(n) == 1 && self.w.net.platform_len(n) == 0 {
                del_ops.push(Op::Node { id: n, data: None });
            }
        }
        del_ops.extend(self.unlink_ops(&[xo]));
        let Ok(inv1) = self.w.sketch(Op::Batch(del_ops.clone()), false) else { return };
        sketched.push(inv1);
        ops_out.extend(del_ops);
        if let Some(rec) = rec {
            let rh = self.w.net.right_hand;
            let mid_ways = mid
                .filter(|&m| self.w.net.edge_ok(m) && self.w.net.edge_tracks[m as usize] >= 3)
                .map(|m| (m, self.w.net.edge_recs[m as usize].ways(rh)));
            let mut restore_ops = vec![];
            let mut done_edges = vec![];
            for &(te, _, _, _) in &rec.buffer_ways {
                if done_edges.contains(&te) || !self.w.net.edge_ok(te) {
                    continue;
                }
                done_edges.push(te);
                let Some(mut td) = self.w.net.edge_data(te) else { continue };
                let n = td.tracks.n() as usize;
                // Only restore if at least one recorded slot is still `way == 3` (never overwrite ways changed by hand).
                let has_two_way = rec
                    .buffer_ways
                    .iter()
                    .any(|&(e, tslot, _, _)| e == te && tslot < n && td.tracks.ways(rh).get(tslot).copied() == Some(3));
                if !has_two_way {
                    continue;
                }
                // T-5148: only count a way-3 slot as another crossover's stub if the middle piece's matching slot is
                // not two-way (a track set two-way by hand runs through `mid` too).
                let other_two_way = n >= 3
                    && (0..n).any(|s| {
                        td.tracks.ways(rh).get(s).copied() == Some(3)
                            && !rec.buffer_ways.iter().any(|&(e, ts, _, _)| e == te && ts == s)
                            && !mid_ways.as_ref().is_some_and(|&(m, ref mw)| {
                                mid_slot_for(&self.w.net, te, s, m).and_then(|ms| mw.get(ms).copied()) == Some(3)
                            })
                    });
                let mut changed = false;
                for &(e, tslot, old_way, old_set) in &rec.buffer_ways {
                    if e != te || tslot >= n {
                        continue;
                    }
                    let is_two_way = td.tracks.ways(rh).get(tslot).copied() == Some(3);
                    let is_frozen = n >= 3 && !other_two_way && !old_set && td.tracks.recs().get(tslot).is_some_and(|r| r.set);
                    if is_two_way || is_frozen {
                        if old_way == 0 {
                            td.tracks.set_slot_way(tslot, 0, rh);
                        } else if let Some(r) = td.tracks.recs_mut().get_mut(tslot) {
                            r.way = old_way;
                            r.set = old_set;
                        }
                        changed = true;
                    }
                }
                if changed {
                    restore_ops.push(Op::Edge { id: te, data: Some(td) });
                }
            }
            if !restore_ops.is_empty() {
                if let Ok(inv_r) = self.w.sketch(Op::Batch(restore_ops.clone()), false) {
                    sketched.push(inv_r);
                    ops_out.extend(restore_ops);
                }
            }
            for &(st, ref old_at, buf_edge) in &rec.pinned_stations {
                if self.w.net.node_ok(st)
                    && self.w.net.is_station(st)
                    && self.w.net.edge_ok(buf_edge)
                    && !self.w.net.edge_recs[buf_edge as usize].own_ways()
                {
                    if let Some(mut sd) = self.w.net.station_data(st) {
                        sd.at = old_at.clone();
                        let st_op = Op::Station { node: st, data: Some(sd) };
                        if let Ok(inv_s) = self.w.sketch(st_op.clone(), false) {
                            sketched.push(inv_s);
                            ops_out.push(st_op);
                        }
                    }
                }
            }
        }
        if let Some(mid_e) = mid {
            if self.w.net.edge_ok(mid_e) {
                let mid_len = self.w.net.edge_len[mid_e as usize];
                if let Some((join_ops, _)) = self.w.unjoin_near(mid_e, mid_len * 0.5, mid_len * 0.5 + 0.01) {
                    if let Ok(inv2) = self.w.sketch(Op::Batch(join_ops.clone()), false) {
                        sketched.push(inv2);
                        ops_out.extend(join_ops);
                    }
                }
            }
        } else if let Some(linked) = linked {
            let mut join_ops = vec![];
            for (e, w) in linked.into_iter().flatten() {
                if !self.w.net.edge_ok(e) {
                    continue;
                }
                let s = if w == 0 { 0.0 } else { self.w.net.edge_len[e as usize] };
                if let Some((ops, _)) = self.w.unjoin_near_after(e, s, 1e-6, &join_ops) {
                    join_ops.extend(ops);
                }
            }
            if !join_ops.is_empty() {
                if let Ok(inv2) = self.w.sketch(Op::Batch(join_ops.clone()), false) {
                    sketched.push(inv2);
                    ops_out.extend(join_ops);
                }
            }
        }
    }

    /// Sketch removal of any unused blueprint crossovers in `old_xos`, appending ops and inverses.
    pub(in crate::track::wasm) fn sketch_cleanup_turnbacks(&mut self, old_xos: &[u32], sketched: &mut Vec<Op>, ops_out: &mut Vec<Op>) {
        for &xo in old_xos {
            if !self.is_blueprint_turnback(xo) || self.is_crossover_used(xo) {
                continue;
            }
            self.drop_turnback_ops(xo, sketched, ops_out);
        }
    }
}

#[wasm_bindgen]
impl TrackApi {
    /// T-6127 / T-5834: proposed blueprint auto crossovers of rail line `line` that no other rail line uses,
    /// flat `[edge, x, y]` per crossover (its id and a spot unique to that leg), so the app picks by id and drops by spot.
    pub fn droppable_crossovers(&self, line: u32) -> Vec<f64> {
        let mut out = vec![];
        for xo in self.droppable(line) {
            let [x, y] = self.drop_spot(xo);
            out.extend([xo as f64, x, y]);
        }
        out
    }

    /// T-6127 / T-5834: remove whichever proposed blueprint auto crossover of rail line `line` passes through `(x, y)`,
    /// record its spot in `line_xo_drops` so the game never lays a crossover through that spot for `line` again,
    /// and re-lay `line` as a single undoable removal edit. Refused when nothing matches (`NoSuchEdge`) or the line
    /// can't be re-laid (`LinePath`).
    pub fn drop_auto_crossover(&mut self, line: u32, x: f64, y: f64) -> u32 {
        self.issues.clear();
        self.money_short = None;
        let Some(xo) = self.droppable(line).into_iter().find(|&e| self.passes_through(e, [x, y])) else {
            return self.refuse(Issue::NoSuchEdge { edge: u32::MAX });
        };
        let spot = self.drop_spot(xo);
        let mut sketched = vec![];
        let mut pre_ops = vec![];
        self.drop_turnback_ops(xo, &mut sketched, &mut pre_ops);
        // Read `d` while `pre_ops` are sketched so any waypoint on the rejoined host piece comes remapped.
        let line_data = self.w.net.line_data(line);
        for inv in sketched.into_iter().rev() {
            self.w.unsketch(inv);
        }
        let Some(mut d) = line_data else {
            return self.refuse(Issue::LinePath { line });
        };
        if pre_ops.is_empty() {
            return self.refuse(Issue::LinePath { line });
        }
        d.xo_drops.push(spot);
        match self.commit_line(line, d, pre_ops, EditKind::Removal, true) {
            Ok(r) => r,
            Err(_) => self.refuse(Issue::LinePath { line }),
        }
    }
}

#[cfg(test)]
#[path = "turns_tests.rs"]
mod turns_tests;
