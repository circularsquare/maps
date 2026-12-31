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
use crate::track::compile::TrackId;
use crate::track::net::{AltWay, slide_spot, xo_clicks, Candidate, Candidates, Cycle, CycleRuns, EditFrom, HopBounds, LineView, PastStep, Place, Proposal, RouteCost, StopTurn, EndStand, TurnNeed, TurnTry, View};
use crate::track::pair_walk::placement::Walk;
use crate::track::shunt::{FarTurn, WalkAction, XoStretch};
use crate::track::stubturn::Passed;
use crate::track::throat::{BRANCH_CLEAR, THROAT_MAX_M};
use crate::track::world::TrackRemap;

/// Crossovers sketched for one edit and not yet committed: the ops, their inverses, what they allocated, each one's
/// `(edge, end0)`, single, preview and spec.
#[derive(Default)]
pub(in crate::track::wasm) struct Laid {
    pub ops: Vec<Op>,
    pub sketched: Vec<Sketch>,
    pub nodes: Vec<u32>,
    pub edges: Vec<u32>,
    pub placed: Vec<(u32, u32)>,
    pub singles: Vec<u32>,
    pub previews: Vec<Vec<Pi>>,
    pub specs: Vec<CrossoverSpec>,
    /// The cuts of the candidate `lay_input` is laying, in order.
    pub cuts: Vec<TrackRemap>,
    /// A load repair keeps its sketch as the edit, and a sketch never makes a planned junction real.
    pub load_repair: bool,
    /// The line whose stops are being edited, as the edit found it (not running for any other laying).
    pub from: EditFrom,
    /// The trip before the first pick plus the free-platform allowance. A trip more than that
    /// allowance above the floor waits for the line's own crossovers before setting the limit.
    pub trip_limit: Option<f64>,
    /// Each crossover is checked as it is sketched, and one that makes a fault is taken off as one with no room is.
    pub checked: bool,
    /// The first fault that took one off.
    pub fault: Option<Issue>,
    /// `lay_used` is laying, and drops what is left unused once all is laid.
    pub in_used: bool,
}

impl Laid {
    /// `inp` with the crossovers laid so far counting as built. Asked again at each search: one laid since would look
    /// like a last choice and be taken back.
    fn runs<'a>(&'a self, inp: &'a CycleInput) -> CycleRuns<'a> {
        let runs = inp.runs();
        CycleRuns { own: [runs.own[0], self.lent(runs.view)], ..runs }
    }

    /// The crossovers laid so far that count as built in `view`. A running line waits for a new one only while its own stops
    /// are edited: an edit to a station or another line never moves it onto something unbuilt. (A built one needs no lending.)
    fn lent(&self, view: View) -> &[u32] {
        if view.built_only && !self.from.running { &[] } else { &self.singles }
    }

    /// The track the edited line `d` is routed on once the crossovers laid so far are there.
    pub(in crate::track::wasm) fn see(&self, net: &Network, d: &LineData) -> LineView<'_> {
        let seen = self.from.see(net, d);
        LineView { own: [&self.from.own, self.lent(seen.view)], ..seen }
    }

    fn with_laid(&self, view: View) -> LineView<'_> {
        LineView { own: [&self.from.own, self.lent(view)], ..self.line_view(view) }
    }

    /// (`CycleInput` takes the type from the line)
    fn line_view(&self, view: View) -> LineView<'_> {
        LineView { own: [&self.from.own, &[]], ..view.with_pick(TrainType::Train) }
    }

    pub(in crate::track::wasm) fn mark(&self) -> [usize; 8] {
        [self.ops.len(), self.sketched.len(), self.nodes.len(), self.edges.len(), self.placed.len(), self.singles.len(), self.previews.len(), self.specs.len()]
    }
}

/// The most times one line's cycle is searched again while laying its crossovers or after a refusal (T-5462: short
/// auto-crossovers split a throat into more pieces, each a candidate the search may try and refuse, t5228 Way B).
const LAY_ROUNDS: usize = 32;
/// What each crossover must save for a load's last try to lay it once a round trip closes: this share of the trip's
/// time, or this many seconds where that is less.
const LAST_TRY_SAVES: (f64, f64) = (0.05, 60.0);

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

/// A line `relay_broken` lays crossovers for: whether they are built at once, and whether it was running before the edit.
#[derive(Clone, Copy, Default)]
pub(in crate::track::wasm) struct Relay {
    pub built: bool,
    pub running: bool,
}

impl Relay {
    fn view(self) -> View {
        match (self.running, self.built) {
            (false, _) => View::Planned,
            (true, true) => View::AsBuilt,
            (true, false) => View::Waiting,
        }
    }
}

/// Which mid-run lane-change crossovers `lay_input` may lay.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::track::wasm) enum MidRun {
    /// Wherever they pay: every edit of a line.
    Lay,
    /// Only until a cycle closes without them: a repair, which keeps the way a line runs.
    UntilClosed,
    /// A load's last try at a line: as `UntilClosed`, and past a closed cycle where they save `LAST_TRY_SAVES`.
    LastTry,
    /// A load's first repair of a line may change lanes only on the saved route, until a cycle closes.
    OwnTrack,
    /// Turnbacks only.
    Never,
}

fn propose_cands(mid: MidRun, closed_on_track: bool) -> Candidates {
    match mid {
        MidRun::Never => Candidates::turnbacks(),
        MidRun::UntilClosed | MidRun::LastTry | MidRun::OwnTrack if closed_on_track => Candidates::turnbacks(),
        MidRun::OwnTrack => Candidates::own_track(),
        _ => Candidates::default(),
    }
}

// Each round refreshes this slot before trying one candidate. An unlay restores the earlier
// sketch, but a split can change the vias or lap bounds when the input is rebuilt.
pub(in crate::track) type CycleSeed = (CycleInput, Option<Cycle>);
pub(super) type Known = Option<([usize; 8], CycleInput, Option<Cycle>)>;

fn crosses(trip: &Cycle, singles: &[u32]) -> bool {
    trip.runs.iter().flatten().any(|&p| singles.contains(&path_edge(p)))
}

pub(super) fn seed_known(out: &Laid, seed: Option<CycleSeed>) -> Known {
    seed.map(|(inp, cy)| (out.mark(), inp, cy))
}

#[cfg(test)]
thread_local! {
    static CHECK_REUSE: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    /// The side of its stop (1 past it) of each crossover `lay_far_end` laid and judged.
    pub(super) static FAR_ENDS_JUDGED: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(vec![]) };
}

/// How near a crossover the track of a line that uses it or waits for it lies, m: well past the farthest a train goes on
/// beyond a stop to turn.
const USED_NEAR_M: f64 = 2000.0;

#[cfg(test)]
thread_local! {
    /// The lines `kept_uncrossed` was asked about.
    pub(in crate::track::wasm) static LINES_ASKED: std::cell::RefCell<Vec<u32>> = const { std::cell::RefCell::new(vec![]) };
}

/// One end of a line at a Terminal: its platforms, a bit per key, and those trains have a way in to and out of.
#[derive(Clone, Copy, Debug)]
pub(in crate::track::wasm) struct EndWays {
    pub station: u32,
    pub keys: u16,
    pub work: u16,
}

impl EndWays {
    /// Whether a platform that worked in `was` is still listed here without a way.
    fn loses(&self, was: &EndWays) -> bool {
        self.station == was.station && was.work & self.keys & !self.work != 0
    }
}

/// Whether a train going from `p` to `q` reverses. Pieces on either side of a node may count opposite ways.
fn reverses(p: PathEntry, q: PathEntry) -> bool {
    path_edge(p) == path_edge(q) && path_dir(p) != path_dir(q)
}

/// Index in cycle entries `all` where the train crosses candidate `c`.
pub(super) fn crossing_at(net: &Network, all: &[PathEntry], c: Candidate) -> Option<usize> {
    let join = c.at_node(net);
    (0..all.len()).find(|&i| {
        let (p, q) = (all[i], all[(i + 1) % all.len()]);
        match c.place {
            Place::PastStop(n) => reverses(p, q) && net.path_nodes(p).1 == n,
            Place::AtNode(n) => {
                let on = [p, q].map(|x| path_edge(x) == c.piece);
                // (without the last test, a train running straight on along the piece's track would match)
                net.path_nodes(p).1 == n && on[0] != on[1]
                    && join.is_some_and(|(_, _, keys)| path_key(if on[0] { p } else { q }) == keys[1])
                    && !net.move_ok(p, q)
            }
            Place::OnPart => path_edge(p) == c.piece && path_edge(q) == c.piece && path_part(p) == c.part && path_part(q) == c.part && {
                let k = [path_key(p), path_key(q)];
                k == [c.a_key, c.b_key] || k == [c.b_key, c.a_key]
            },
        }
    })
}

/// What a proposal asks for, so that it is known again once laying another crossover has split its piece.
#[derive(Clone, Copy, PartialEq)]
enum Asked {
    Turn(StopTurn),
    Other(Candidate),
}

impl Asked {
    fn of(net: &Network, cy: &Proposal, c: Candidate) -> Self {
        let all: Vec<PathEntry> = cy.cycle.runs.iter().flatten().copied().collect();
        crossing_at(net, &all, c)
            .map(|i| (all[i], all[(i + 1) % all.len()]))
            .filter(|&(p, q)| reverses(p, q))
            .and_then(|(p, _)| c.turn_at(net, p))
            .map_or(Self::Other(c), Self::Turn)
    }

    fn turn(self) -> Option<StopTurn> {
        if let Self::Turn(t) = self { Some(t) } else { None }
    }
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
    if reverses(p, q) {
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
                let fresh = self.w.net.route_cycle(&out.runs(inp));
                // (a search called off can't be compared)
                assert!(self.w.net.hover.paused() || *answer == fresh, "line {} at {mark:?}: {answer:?}, afresh {fresh:?}", inp.line_id());
            }
            return answer.clone();
        }
        let answer = self.w.net.route_cycle(&out.runs(inp));
        *known = Some((mark, inp.clone(), answer.clone()));
        answer
    }

    /// `existing_cycle` for an edit, which looks for new crossovers before a very long way round: None says only that
    /// no trip is near (`near_limit`), which is no answer to keep where the limit cut the search short. Where a near one
    /// waits on something unbuilt, it is `existing_cycle` after all.
    fn existing_near(&self, inp: &CycleInput, out: &Laid, known: &mut Known) -> Option<Cycle> {
        let mark = out.mark();
        if known.as_ref().is_some_and(|(m, input, _)| *m == mark && input == inp) {
            return self.existing_cycle(inp, out, known);
        }
        let (net, runs) = (&self.w.net, out.runs(inp));
        let (found, cut, limit) = HopBounds::scoped(net, || {
            let limit = net.near_limit(&runs);
            let (found, cut) = net.route_cycle_bounded(&runs, limit);
            (found, cut, limit)
        });
        let ended = found.is_none() && !cut;
        let near = found.filter(|cy| cy.cost_s < limit);
        if near.as_ref().is_some_and(|cy| RouteCost::may_hide(cy.past, limit)) {
            return self.existing_cycle(inp, out, known);
        }
        if ended || near.is_some() {
            *known = Some((mark, inp.clone(), near.clone()));
        }
        near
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

    /// The crossovers line `l`'s two runs go over.
    fn crossed(&self, l: u32) -> impl Iterator<Item = u32> + '_ {
        let back = self.w.net.line_back[l as usize].iter().flat_map(|b| &b.path);
        self.w.net.line_path(l).iter().chain(back).map(|&p| path_edge(p)).filter(|&e| self.edge_crossover(e))
    }

    // lines_on_edge omits the return run. Read both runs once, before any drop alters them.
    pub(in crate::track::wasm) fn crossover_users(&self) -> HashMap<u32, Vec<u32>> {
        let mut users = HashMap::<u32, Vec<u32>>::new();
        for l in self.rail_lines() {
            let mut record = |xo| {
                let lines = users.entry(xo).or_default();
                if lines.last() != Some(&l) {
                    lines.push(l);
                }
            };
            self.crossed(l).for_each(&mut record);
            self.kept_uncrossed(l, None, record);
        }
        users
    }

    /// The crossovers line `l` keeps though its runs may not go over them: those of its ways at Terminal ends and those it
    /// waits for. With `among`, any that is not one of them can be left out.
    fn kept_uncrossed(&self, l: u32, among: Option<&[u32]>, mut record: impl FnMut(u32)) {
        #[cfg(test)]
        LINES_ASKED.with_borrow_mut(|lines| lines.push(l));
        let near = |n: &EndStand| among.is_none_or(|xos| {
            let [arrive, depart] = self.end_runs(l, n.station);
            self.w.net.turn_ways_reach([&arrive, &depart], xos)
        });
        if self.line_ends(l).iter().any(|(_, n)| n.terminal && near(n)) {
            self.way_crossovers(l, &mut record);
        }
        self.waits_for(l).into_iter().for_each(record);
    }

    /// The rail lines with track within `USED_NEAR_M` of one of the crossovers `xos`: all that can use one or wait for it.
    fn lines_near(&self, xos: &[u32]) -> Vec<u32> {
        let net = &self.w.net;
        let mut pieces = xos.to_vec();
        for &xo in xos {
            let [a, b] = [net.edge_a[xo as usize] as usize, net.edge_b[xo as usize] as usize];
            let (x, y) = ([net.node_x[a], net.node_x[b]], [net.node_y[a], net.node_y[b]]);
            let m = USED_NEAR_M * if net.frame().scaled() { crate::track::frame::merc_k(y[0]) } else { 1.0 };
            let around = [x[0].min(x[1]) - m, y[0].min(y[1]) - m, x[0].max(x[1]) + m, y[0].max(y[1]) + m];
            match net.grid.in_box(around) {
                Some(near) => pieces.extend(near),
                None => return self.rail_lines().collect(),
            }
        }
        pieces.sort_unstable();
        pieces.dedup();
        let mut lines = net.lines_over(&pieces);
        lines.retain(|&l| net.line_ok(l) && !net.is_bus(l) && !net.is_ferry(l));
        lines.sort_unstable();
        lines.dedup();
        lines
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

    /// T-5834: proposed blueprint auto crossovers of rail line `line` that no other rail line uses or is waiting for.
    pub(super) fn droppable(&self, line: u32) -> Vec<u32> {
        let net = &self.w.net;
        if !net.line_ok(line) || net.is_bus(line) || net.is_ferry(line) {
            return vec![];
        }
        let mine = self.line_crossovers(line);
        self.turnbacks_unwanted(&mine, Some(line))
    }

    /// Unsketch and release everything `laid` gained since `mark`, and hand it back.
    pub(in crate::track::wasm) fn unlay_to(&mut self, laid: &mut Laid, mark: [usize; 8]) -> Laid {
        for inv in laid.sketched.drain(mark[1]..).rev().collect::<Vec<_>>() {
            self.w.unsketch(inv);
        }
        let (nodes, edges) = (laid.nodes.split_off(mark[2]), laid.edges.split_off(mark[3]));
        self.release(&nodes, &edges);
        Laid {
            ops: laid.ops.split_off(mark[0]),
            nodes,
            edges,
            placed: laid.placed.split_off(mark[4]),
            singles: laid.singles.split_off(mark[5]),
            previews: laid.previews.split_off(mark[6]),
            specs: laid.specs.split_off(mark[7]),
            ..Laid::default()
        }
    }

    /// Put back what `unlay_to` took off, without searching for it again. Its ops claim their ids again, and `line`,
    /// the data line `l` had on it, goes back too where none of them writes it. False, with nothing put back, where
    /// either is refused.
    fn lay_back(&mut self, laid: &mut Laid, gone: Laid, l: u32, line: LineData) -> bool {
        let writes_line = gone.ops.iter().any(|op| matches!(op, Op::Line { id, .. } if *id == l));
        let Ok(ops) = self.w.sketch(Op::Batch(gone.ops.clone()), false) else {
            debug_assert!(false, "ops sketched before");
            return false;
        };
        if writes_line {
            laid.sketched.push(ops);
        } else if let Ok(inv) = self.w.sketch(Op::Line { id: l, data: Some(line) }, false) {
            laid.sketched.extend([ops, inv]);
        } else {
            self.w.unsketch(ops);
            debug_assert!(false, "line sketched before");
            return false;
        }
        laid.ops.extend(gone.ops);
        laid.nodes.extend(gone.nodes);
        laid.edges.extend(gone.edges);
        laid.placed.extend(gone.placed);
        laid.singles.extend(gone.singles);
        laid.previews.extend(gone.previews);
        laid.specs.extend(gone.specs);
        true
    }

    /// Unsketch all of `laid`, keeping its ops and allocations for the commit.
    pub(in crate::track::wasm) fn unsketch_laid(&mut self, laid: &mut Laid) {
        for inv in std::mem::take(&mut laid.sketched).into_iter().rev() {
            self.w.unsketch(inv);
        }
    }

    /// Sketch `ops` into `out`; false where they are refused.
    fn lay_ops(&mut self, ops: Vec<Op>, out: &mut Laid) -> bool {
        let (inv, cuts) = match self.w.sketch_cuts(Op::Batch(ops.clone()), out.checked) {
            Ok(x) => x,
            Err(faults) => {
                out.fault = out.fault.take().or_else(|| faults.into_iter().next());
                return false;
            }
        };
        out.sketched.push(inv);
        out.cuts.extend(cuts);
        out.ops.extend(ops);
        true
    }

    /// Sketch crossover `plan` (joining track `keys`, a turnback where `turn`) into `out`; false where it does not fit.
    pub(super) fn lay_plan(&mut self, plan: PlannedCrossover, keys: [u8; 2], turn: bool, out: &mut Laid) -> bool {
        if !self.lay_ops(plan.ops, out) {
            self.release(&plan.nodes, &plan.edges);
            return false;
        }
        out.nodes.extend(plan.nodes);
        out.edges.extend(plan.edges);
        out.placed.push((plan.single, plan.single_end0));
        out.singles.push(plan.single);
        out.previews.push(plan.verts);
        out.specs.push(CrossoverSpec { ends: [plan.ends[0].1, plan.ends[1].1], keys, way: 3, turn, node: None, alongside: false });
        true
    }

    /// Lay candidate `c` of proposal `cy`: a turnback behind where the train arrives at its stop, a crossover from the
    /// start of the part it is crossed in, or one ending at the node it leads through; Err with the stops either side where the placer finds no room, Ok laying
    /// nothing where `cy`'s path does not cross `c`.
    pub(super) fn lay_candidate(&mut self, c: Candidate, cy: &Proposal, runs: &CycleRuns, built: bool, out: &mut Laid) -> Result<(), (u32, u32)> {
        let all: Vec<PathEntry> = cy.cycle.runs.iter().flatten().copied().collect();
        let Some(i) = crossing_at(&self.w.net, &all, c) else { return Ok(()) };
        let (p, q) = (all[i], all[(i + 1) % all.len()]);
        // Another crossover in the same part shares its room.
        let shared = cy.laid.iter().any(|o| *o != c && o.piece == c.piece && o.part == c.part);
        let net = &self.w.net;
        if let Some((n, end, keys)) = c.at_node(net) {
            let laid = if let [Some(s0), Some(s1)] = keys.map(|k| net.edge_recs[c.piece as usize].slot_of(k)) {
                let slots = [s0 as usize, s1 as usize];
                let longest = net.join_room(n, end, slots) * if shared { 0.5 } else { 1.0 };
                self.lay_join(n, end, slots, longest, built, out)
            } else {
                false
            };
            return laid.then_some(()).ok_or_else(|| no_room_stops(&self.w.net, runs.runs, &all, i));
        }
        let station = net.path_nodes(p).1;
        let recs = &net.edge_recs[path_edge(p) as usize];
        let laid = match (recs.slot_of(path_key(p)), recs.slot_of(path_key(q))) {
            (Some(sp), Some(sq)) => {
                let (sp, sq) = (sp as usize, sq as usize);
                if reverses(p, q) {
                    let need = TurnNeed::at(net, station, path_edge(p), path_dir(p), sp, sq);
                    let walks = [Walk::Throat, Walk::PastMerge, Walk::PastJunction((!c.past_stop()).then_some(&all))];
                    let mirror;
                    let (start, facing, cap, turn) = if c.past_stop() {
                        let first = &cy.cycle.runs[0];
                        mirror = if i >= first.len() && crate::track::runs::stops_closed(runs.runs[0]) { net.mirror_of(first) } else { vec![] };
                        let turn = FarTurn { shunt_m: net.shunt_m(&runs.runs), tram: runs.tram, mirror: &mirror };
                        (self.far_start(&need), false, None, Some(turn))
                    } else {
                        let half = shared.then(|| net.entry_d(p).map(|d| net.d_window(d))).flatten().map(|(w0, w1, _)| (w1 - w0 - BRANCH_CLEAR - 2.0) * 0.5);
                        let k = [path_key(p), path_key(q)];
                        let facing = [c.a_key, c.b_key] != if path_dir(p) == 1 { k } else { [k[1], k[0]] };
                        (net.arrival_start(&need), facing, half, None)
                    };
                    #[cfg(test)]
                    let pre_fits = (!c.past_stop() &&crate::track::net::bound_mode() == crate::track::net::Bound::Check)
                        .then(|| self.w.net.turn_has_spot(&need, facing));
                    let line = (!c.past_stop()).then_some([all.as_slice(), &[][..]]);
                    let ok = self.lay_turn(&need, start, facing, built, cap, turn, &walks, line, out);
                    #[cfg(test)]
                    if ok {
                        if let Some(fits) = pre_fits {
                            assert!(
                                fits,
                                "lay_turn laid a crossover failing turn_has_spot(facing={facing}, terminal={}) at station {} edge {} dir {} slots [{}, {}]",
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

    fn lay_on_part(&mut self, p: PathEntry, q: PathEntry, slots: [usize; 2], shunt: Option<FarTurn<'_>>, built: bool, out: &mut Laid) -> bool {
        let net = &self.w.net;
        let e = path_edge(p);
        let Some((w0, w1, _)) = net.entry_d(p).map(|d| net.d_window(d)) else { return false };
        let turn = path_dir(p) != path_dir(q);
        // On the approach the platform is at the exit of p. Past it the platform is at the entrance.
        let near_hi = (path_dir(p) == 1) ^ (turn && shunt.is_none());
        let up = path_dir(p) == 0;
        let spot = Fit::ORDER.into_iter().find_map(|fit| {
            self.w.net.spot_on_piece(e, (w0, w1), slots, up, near_hi, None, None, shunt, fit).map(|s| (s, fit))
        });
        let Some((span, fit)) = spot else { return false };
        #[cfg(test)]
        if crate::track::net::bound_mode() == crate::track::net::Bound::Check {
            let xr = self.w.net.xo_room(e, (w0, w1), slots);
            let xl = self.w.net.xo_least(e, slots);
            assert!(xr >= xl, "lay_on_part laid a spot failing xo_room ({xr}) >= xo_least ({xl}) on edge {e} slots {slots:?}");
        }
        let Ok(plan) = self.plan_crossover(e, xo_clicks(span, up), slots, 3, built && net.edge_built[e as usize], fit) else { return false };
        self.lay_plan(plan, [path_key(p), path_key(q)], turn, out)
    }

    /// Lay a crossover at most `longest` m long from node `n` along the piece whose end `c` is there, meeting its slot
    /// `slots[0]` at the node and reaching `slots[1]`; false where none fits.
    pub(super) fn lay_join(&mut self, n: u32, c: u32, slots: [usize; 2], longest: f64, built: bool, out: &mut Laid) -> bool {
        let net = &self.w.net;
        let (e, low) = (c >> 1, c & 1 == 0);
        let (room, least) = (net.join_room(n, c, slots).min(longest), net.xo_least(e, slots));
        let Some(end) = NodeEnd::of(net, n, e, c & 1).map(|x| x.end(slots[0])) else { return false };
        let want = geom::s_len(slots[0].abs_diff(slots[1]) as f64 * TRACK_PITCH_M, AUTO_XO_V.min(net.v_cap(e)));
        let recs = net.edge_recs[e as usize].recs();
        let (keys, at, built) = (slots.map(|x| recs[x].key), net.port_s(n, c), built && net.edge_built[e as usize]);
        let window = if low { (at, at + room) } else { (at - room, at) };
        let plan = slide_spot(window, !low, Some(at), least, &[], |_| Some((least, want)), |s0, s1, _| {
            let req = ManualCrossoverReq {
                segs: vec![ChainSeg { edge: e, fwd: low, s0, s1, slots }],
                ends: [end.clone(), XoEnd::Split { edge: e, s: if low { s1 } else { s0 }, slot: slots[1] }],
                way: 3,
                fit: Fit::Normal,
            };
            self.plan_manual_crossover(&req, built).ok()
        });
        let Some(plan) = plan else { return false };
        #[cfg(test)]
        if crate::track::net::bound_mode() == crate::track::net::Bound::Check {
            let room = self.w.net.join_room(n, c, slots);
            assert!(room >= least, "lay_join laid a crossover failing join_room ({room}) >= xo_least ({least}) at node {n} on edge {e} slots {slots:?}");
        }
        let nodes = plan.ends.map(|x| x.0);
        let mark = out.mark();
        if !self.lay_plan(plan, keys, false, out) {
            return false;
        }
        if let Some(spec) = out.specs.last_mut() {
            spec.node = Some(n);
        }
        let net = &self.w.net;
        out.cuts.extend(out.nodes[mark[2]..].iter().filter_map(|&x| net.blueprint_host(x)).map(|(edge, i, _)| TrackRemap::Plan { edge, i }));
        // Cleanup and Construct know the game's own crossovers by the real splits at their ends.
        let ok = self.split_planned(nodes, out).is_some();
        if !ok {
            self.unlay_to(out, mark);
        }
        ok
    }

    /// One crossover nearer an end where the train turns further off, where it saves `least` seconds.
    fn lay_far_end(&mut self, inp: &CycleInput, cycle: &Cycle, built: bool, least: f64, out: &mut Laid) -> Option<Cycle> {
        let runs = inp.runs();
        let read_at = out.ops.len();
        let paths = cycle.runs.each_ref().map(Vec::as_slice);
        let before = self.w.net.laid_rank(&runs, cycle);
        for end in self.w.net.far_end_turns(&runs, paths) {
            let net = &self.w.net;
            let mut back = std::collections::HashMap::new();
            for &q in end.returning {
                back.entry((path_edge(q), path_part(q), 1 - path_dir(q))).or_insert_with(Vec::new).push(q);
            }
            let mut pieces = Vec::new();
            let far = FarTurn { shunt_m: net.shunt_m(&runs.runs), tram: runs.tram, mirror: &[] };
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
            // From a farther spot on the same side a train runs all of the nearer one's way and more, so where the nearest
            // that fits saves too little, no other can do better.
            let mut judged = [false; 2];
            for (_, p, q, shunt) in pieces {
                let side = usize::from(shunt.is_some());
                if judged[side] { continue; }
                let recs = &self.w.net.edge_recs[path_edge(p) as usize];
                let [Some(a), Some(b)] = [p, q].map(|x| recs.slot_of(path_key(x))) else { continue };
                let mark = out.mark();
                if !self.lay_on_part(p, q, [a as usize, b as usize], shunt, built, out) { continue; }
                if !self.on_dropped(inp.line_id(), &out.singles[mark[5]..]) {
                    judged[side] = true;
                    #[cfg(test)]
                    FAR_ENDS_JUDGED.with_borrow_mut(|n| n.push(side));
                    let net = &self.w.net;
                    let cut = inp.past_splits(&out.ops[read_at..]);
                    if let Some(after) = net.route_cycle(&out.runs(&cut)).filter(|c| net.laid_rank(&cut.runs(), c).better_than(before, least)) {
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
    /// where the other leg is there already, on its two nodes as an X scissors when it takes one. At a bare track end a leg
    /// further in than the nearest free spot is no mate: trains would turn short of the end. A load repair still takes it,
    /// so that lines come out of a save as they always did.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn lay_turn(
        &mut self, need: &TurnNeed, start: Option<(u32, f64, bool, [usize; 2])>, facing: bool,
        built: bool, cap: Option<f64>, turn: Option<FarTurn<'_>>, walks: &[Walk<'_>],
        line: Option<[&[PathEntry]; 2]>, out: &mut Laid,
    ) -> bool {
        let Some((e, s, fwd, slots)) = start else { return false };
        let net = &self.w.net;
        let from_m = walks.first().map_or(0.0, |w| w.from_m());
        let mate = net.crossover_on_side_info(need.station, e, s, fwd, slots, Some(!facing), from_m, line, View::Planned);
        // Even a tight fit beside the platform takes precedence over a normal fit beyond a merge.
        let nearest = |api: &Self| walks.iter().find_map(|&walk| {
            Fit::ORDER.into_iter().find_map(|fit| api.w.net.spot_on_side(need.station, e, s, fwd, slots, facing, cap, turn, fit, walk))
        });
        let out_to = |edge: u32, span: [f64; 2]| net.walk_turnback_side(e, s, fwd, slots, Walk::ThroatFrom(from_m), |x| {
            if x.edge == edge { WalkAction::Take(x.dist + (span[usize::from(!x.fwd)] - x.start_s).abs()) } else { WalkAction::Continue }
        });
        let x_host = mate.and_then(|(x, mid_e, w, pair)| {
            net.crossover_stretch(x).filter(|st| st.edge == mid_e && net.host_room(st, w, pair, turn)).map(|st| (st, w, pair))
        }).filter(|(st, ..)| {
            out.load_repair || !net.bare_end(need.station) || !nearest(self).is_some_and(|free| {
                free.alongside.is_none() && out_to(free.edge, free.span).zip(out_to(st.edge, st.span)).is_some_and(|(a, b)| a < b)
            })
        });
        if let Some((st, far_w, pair)) = x_host {
            // (as tight as its mate, which may have been fitted down to `min_radius`)
            if self.lay_alongside(st, pair, facing == (far_w == 1), built, Fit::Tight, out) {
                return true;
            }
        }
        let Some(spot) = nearest(self) else {
            // (only `lay_candidate` gets here with a line, and its first run is the whole round trip)
            let trip = line.map(|[trip, _]| trip);
            return !facing && turn.is_none() && !need.is_terminal && self.lay_past_split(need.station, e, s, fwd, slots, trip, built, out);
        };
        if let Some(st) = spot.alongside {
            return self.lay_alongside(st, spot.slots, !spot.up, built, spot.fit, out);
        }
        let keys = spot.slots.map(|x| self.w.net.edge_recs[spot.edge as usize].recs()[x].key);
        let xo_built = built && self.w.net.edge_built[spot.edge as usize];
        let Ok(plan) = self.plan_crossover(spot.edge, xo_clicks(spot.span, spot.up), spot.slots, 3, xo_built, spot.fit) else { return false };
        self.lay_plan(plan, keys, true, out)
    }

    #[allow(clippy::too_many_arguments)]
    fn lay_past_split(
        &mut self, station: u32, e: u32, s: f64, fwd: bool, slots: [usize; 2], trip: Option<&[PathEntry]>, built: bool, out: &mut Laid,
    ) -> bool {
        let Some(spot) = Fit::ORDER.into_iter().find_map(|fit| self.w.net.spot_past_split(station, e, s, fwd, slots, trip, fit)) else {
            return false;
        };
        let net = &self.w.net;
        let keys = [net.edge_recs[spot.a.0 as usize].recs()[0].key, net.edge_recs[spot.b.0 as usize].recs()[0].key];
        let xo_built = built && net.edge_built[spot.a.0 as usize] && net.edge_built[spot.b.0 as usize];
        let Ok(plan) = self.plan_crossover_across(spot.a, spot.b, 3, xo_built) else { return false };
        self.lay_plan(plan, keys, true, out)
    }

    /// Lay a two-way crossover single between `slots` of crossover stretch `st` on its two nodes, `slots[0]` at the far
    /// one where `from_hi`: parallel on a disjoint track pair, or the opposing leg of an X scissors. False where it does
    /// not fit, or where a load repair would end it at a planned junction. It cuts nothing, so it leaves planned
    /// junctions planned.
    pub(in crate::track::wasm) fn lay_alongside(&mut self, st: XoStretch, slots: [usize; 2], from_hi: bool, built: bool, fit: Fit, out: &mut Laid) -> bool {
        let net = &self.w.net;
        let (e, [s0, s1]) = (st.edge, st.span);
        if (out.load_repair && st.nodes.iter().any(|&n| net.blueprint_host(n).is_some())) || !net.parallel_host_slot_free(&st, slots, fit, Some(from_hi)) {
            return false;
        }
        let [Some(lo), Some(hi)] = [0, 1].map(|w| NodeEnd::of(net, st.nodes[w], e, w as u32)) else { return false };
        let ends = if from_hi { [hi.end(slots[0]), lo.end(slots[1])] } else { [lo.end(slots[0]), hi.end(slots[1])] };
        let req = ManualCrossoverReq { segs: vec![ChainSeg { edge: e, fwd: !from_hi, s0, s1, slots }], ends, way: 3, fit };
        let xo_built = built && net.edge_built[e as usize];
        let keys = slots.map(|x| net.edge_recs[e as usize].recs()[x].key);
        let Ok(plan) = self.plan_manual_crossover(&req, xo_built) else { return false };
        let laid = self.lay_plan(plan, keys, true, out);
        if let Some(spec) = out.specs.last_mut().filter(|_| laid) {
            spec.alongside = true;
        }
        laid
    }

    /// Sketch real splits at whichever of `nodes` are blueprint nodes; whether there were any, None where they don't fit.
    fn split_planned(&mut self, nodes: impl IntoIterator<Item = u32>, out: &mut Laid) -> Option<bool> {
        let splits = self.w.net.planned_splits(nodes);
        if splits.is_empty() {
            return Some(false);
        }
        self.lay_ops(splits, out).then_some(true)
    }

    /// Lay the crossovers cycle `inp` needs, one per round so each subsequent candidate sees fresh piece ids after
    /// earlier splits, and the waypoints on the halves those left them on; on a refusal disable that candidate and search
    /// again. An edit (`MidRun::Lay`) lays all a found trip needs before it searches again, where each earns its place
    /// (`lay_rest`). The other modes search after each, since what they may lay changes once a cycle closes. Mid-run
    /// lane-change candidates as `mid` allows. Err with the stops either side of a candidate no room was found for when no
    /// cycle closes without it. Until an edit's line has a trip, only a near one stops it from laying (`existing_near`),
    /// and it is refused only once the whole search has found none either.
    pub(super) fn lay_input(&mut self, inp: &CycleInput, built: bool, mid: MidRun, refuse: bool, out: &mut Laid, known: &mut Known) -> Result<(), LayErr> {
        // A crossover laid at a track end for one line of an old save moves the lines mended after it, so a load lays one
        // there only for a line nothing else could mend.
        let not_partway = out.load_repair && mid != MidRun::LastTry;
        let mut cands = Candidates { not_partway, ..propose_cands(mid, false) };
        let (read, read_at) = (inp, out.ops.len());
        let mut refused = None;
        let mut best_closed: Option<RouteCost> = None;
        let mut mark_closed = out.mark();
        // (each request laid for, with the index in `out.singles` of the first single laid for it; dropped once that is unlaid)
        let mut laid_for: Vec<(Asked, usize)> = vec![];
        // The seconds `n` more crossovers must save on closed cycle `b` to stay.
        let must_save = |b: RouteCost, n: usize| if mid == MidRun::LastTry { ((LAST_TRY_SAVES.0 * b.secs).min(LAST_TRY_SAVES.1) * n as f64).max(1e-3) } else { 1e-3 };
        for _ in 0..LAY_ROUNDS {
            cands.laid_for = laid_for.iter().filter_map(|x| x.0.turn()).collect();
            let mut now = read.past_splits(&out.ops[read_at..]);
            let existing = if mid == MidRun::Lay && best_closed.is_none() {
                self.existing_near(&now, out, known)
            } else {
                self.existing_cycle(&now, out, known)
            };
            let since = out.singles.len() - mark_closed[5];
            if let Some(ex) = &existing {
                let rank = self.w.net.laid_rank(&now.runs(), ex);
                // (cutting a piece to lay one changes a trip's seconds by rounding alone)
                if best_closed.is_none_or(|b| rank.better_than(b, must_save(b, since)) && crosses(ex, &out.singles[mark_closed[5]..])) {
                    best_closed = Some(rank);
                    mark_closed = out.mark();
                }
                if !ex.past {
                    cands.mid = propose_cands(mid, true).mid;
                }
            }
            // Each sketch can split a piece and rewrite the saved entries on both runs.
            cands.mid.refresh(|| self.stored_paths(inp.line_id()).into_iter().flatten().copied().map(path_edge).collect());
            // A last try has no detour offer after it, so it takes a lane change that saves enough itself.
            let more = best_closed.filter(|b| mid == MidRun::LastTry && !b.past).and_then(|b| {
                let turnbacks = std::mem::replace(&mut cands.mid, propose_cands(mid, false).mid);
                let p = self.w.net.propose_cycle(&out.runs(&now), &mut cands);
                cands.mid = turnbacks;
                let since = out.singles.len() - mark_closed[5];
                p.filter(|p| !p.laid.is_empty() && p.cycle.rank().better_than(b, must_save(b, since + p.laid.len())))
            });
            let Some(p) = more.or_else(|| self.w.net.propose_cycle(&out.runs(&now), &mut cands)) else {
                if self.end_trip(&now, best_closed.is_some(), mark_closed, out, known) {
                    return Ok(());
                }
                if refused.is_none() && refuse {
                    return self.name_short(&out.runs(&now), &cands).map_or(Ok(()), |(a, b)| Err(LayErr::Short(a, b)));
                }
                return refused.map_or(Ok(()), |(a, b)| Err(LayErr::Refused(a, b)));
            };
            let Some(&c) = p.laid.first() else {
                // (not by `p`, which looks on built track first: the line runs its quickest trip on all it may use)
                self.end_trip(&now, best_closed.is_some(), mark_closed, out, known);
                laid_for.retain(|x| x.1 < out.singles.len());
                now = read.past_splits(&out.ops[read_at..]);
                let existing = self.existing_cycle(&now, out, known);
                let least = best_closed.map_or(0.0, |b| must_save(b, 1)).max(crate::track::params::XO_TIE_S);
                if let Some(after) = existing.and_then(|ex| self.lay_far_end(&now, &ex, built, least, out)) {
                    now = read.past_splits(&out.ops[read_at..]);
                    best_closed = Some(self.w.net.laid_rank(&now.runs(), &after));
                    mark_closed = out.mark();
                    *known = Some((mark_closed, now.into_owned(), Some(after)));
                    continue;
                }
                return Ok(());
            };
            // (offered again while what was laid for it stands: the cycle does not run that, so another copy along the
            // throat would not serve it either)
            let asked = Asked::of(&self.w.net, &p, c);
            if laid_for.iter().any(|x| x.0 == asked) {
                cands.disabled.push(c);
                continue;
            }
            let mark = out.mark();
            out.cuts.clear();
            match self.lay_candidate(c, &p, &now.runs(), built, out) {
                // (not found on the cycle's path: searching again would offer it again every round)
                Ok(_) if out.mark() == mark => cands.disabled.push(c),
                // T-5834 (I-drop): never lay a crossover through a spot the player removed for this line;
                // kept apart from `refused` so a dropped spot never turns into "No room for crossovers".
                Ok(_) if self.on_dropped(inp.line_id(), &out.singles[mark[5]..]) => {
                    self.unlay_to(out, mark);
                    cands.disabled.push(c);
                }
                Ok(()) => {
                    if out.singles.len() > mark[5] {
                        laid_for.push((asked, mark[5]));
                    }
                    if mid == MidRun::Lay {
                        let (first, asked) = (out.mark(), laid_for.len());
                        if !self.lay_rest(p, read, read_at, built, &mut laid_for, out, known) {
                            self.unlay_to(out, first);
                            laid_for.truncate(asked);
                        }
                    }
                }
                Err(stops) => {
                    // Unlay speculative crossovers laid since the last closed cycle when `c` was on a piece predating
                    // them, so a crossover laid for a later-refused candidate is not left behind as an orphan.
                    let since = out.edges[mark_closed[3]..mark[3]].contains(&c.piece);
                    self.unlay_to(out, if since { mark } else { mark_closed });
                    laid_for.retain(|x| x.1 < out.singles.len());
                    cands.disabled.push(c);
                    refused = Some(stops);
                }
            }
        }
        if self.end_trip(&read.past_splits(&out.ops[read_at..]), best_closed.is_some(), mark_closed, out, known) {
            return Ok(());
        }
        refused.map_or(Ok(()), |(a, b)| Err(LayErr::Refused(a, b)))
    }

    /// Whether the line has a trip as `lay_input` ends: one had `closed` at `mark`, or one runs now. The crossovers laid
    /// since come off unless that one crosses any: laid when no trip was near, they can leave the long way the quicker.
    fn end_trip(&mut self, now: &CycleInput, closed: bool, mark: [usize; 8], out: &mut Laid, known: &mut Known) -> bool {
        let trip = if closed { None } else { self.existing_cycle(now, out, known) };
        let runs = closed || trip.is_some();
        if runs && out.singles.len() > mark[5] && !trip.is_some_and(|cy| crosses(&cy, &out.singles[mark[5]..])) {
            self.unlay_to(out, mark);
        }
        runs
    }

    /// Lay what is left of trip `p` once its first crossover is there. False where the trip can't be followed to its end
    /// or a crossover after the first doesn't earn its place with the others there: a search has one crossover for each
    /// turn, and can't know that one it hasn't laid will serve two (the caller takes off what this laid).
    #[allow(clippy::too_many_arguments)]
    fn lay_rest(&mut self, p: Proposal, read: &CycleInput, read_at: usize, built: bool, laid_for: &mut Vec<(Asked, usize)>, out: &mut Laid, known: &mut Known) -> bool {
        let first = laid_for.len();
        // (None once it can't be followed; at its end, a trip with nothing to lay)
        let mut trip = p.after_first(&out.cuts);
        while let Some(p) = trip.take_if(|p| !p.laid.is_empty()) {
            let now = read.past_splits(&out.ops[read_at..]);
            if !self.lay_next(&p, &now.runs(), built, laid_for, out) {
                return false;
            }
            trip = p.after_first(&out.cuts);
        }
        let n = laid_for.len() - first;
        if trip.is_none() || n == 0 {
            return trip.is_some();
        }
        let now = read.past_splits(&out.ops[read_at..]);
        let Some(all) = self.existing_near(&now, out, known).map(|cy| self.w.net.laid_rank(&now.runs(), &cy)) else { return false };
        let at: Vec<usize> = laid_for[first..].iter().map(|x| x.1).chain([out.singles.len()]).collect();
        (0..n).all(|i| self.earns(&now, out, &out.singles[at[i]..at[i + 1]], 1, all))
            && (n == 1 || self.earns(&now, out, &out.singles[at[0]..], n, all))
    }

    /// Whether the line's trip `all` is quicker by `XO_TIE_S` for each of the `n` crossovers of `singles` than its trip
    /// without them.
    fn earns(&mut self, now: &CycleInput, out: &Laid, singles: &[u32], n: usize, all: RouteCost) -> bool {
        let least = n as f64 * crate::track::params::XO_TIE_S;
        let mut gone: Vec<Op> = singles.iter().map(|&id| Op::DeleteEdge { id }).collect();
        // (left linked as the crossover needed them, the halves of a cut may let no train through)
        gone.extend(self.unlink_ops(singles));
        let Ok(inv) = self.w.sketch(Op::Batch(gone), false) else { return false };
        let (net, runs) = (&self.w.net, out.runs(now));
        // (only a trip no slower than this can say no)
        let ub = if all.past { f64::INFINITY } else { runs.search_ub(all.secs + least).next_up() };
        let without = net.route_cycle_under(&runs, ub).map(|cy| net.laid_rank(&now.runs(), &cy));
        self.w.unsketch(inv);
        without.is_none_or(|w| all.better_than(w, least))
    }

    /// Lay the first crossover of trip `p`, found before the ones laid since; false where it was laid for already, has no
    /// room or falls on a spot the player removed (the caller takes off what it left).
    fn lay_next(&mut self, p: &Proposal, runs: &CycleRuns, built: bool, laid_for: &mut Vec<(Asked, usize)>, out: &mut Laid) -> bool {
        let (c, first) = (p.laid[0], out.singles.len());
        let asked = Asked::of(&self.w.net, p, c);
        out.cuts.clear();
        if laid_for.iter().any(|x| x.0 == asked)
            || self.lay_candidate(c, p, runs, built, out).is_err()
            || out.singles.len() == first
            || runs.line.is_some_and(|l| self.on_dropped(l, &out.singles[first..]))
        {
            return false;
        }
        laid_for.push((asked, first));
        true
    }

    /// Write line `l`'s cheapest existing cycle in `view` onto the sketched world and into `out`,
    /// skipping lines with no path or whose runs already join unless `force` (a line sent with no path takes the cycle
    /// found once its crossovers are laid). Returns whether `l` was rewritten.
    pub(in crate::track::wasm) fn write_cycle_runs(&mut self, l: u32, force: bool, view: View, out: &mut Laid, known: &mut Known) -> bool {
        let Some(mut d) = self.w.net.line_data(l) else { return false };
        if !force && (d.path.is_empty() || self.runs_join(l)) {
            return false;
        }
        let first = CycleInput::of(&self.w.net, l, &d, out.line_view(view)).map(|inp| self.existing_cycle(&inp, out, known));
        if !CycleInput::on_track_with(&self.w.net, l, &mut d, out.with_laid(view), first) {
            return false;
        }
        self.sketch_line(l, d, out)
    }

    /// Whether existing cycle `cy` of line `l` has a way in and out of every platform its Terminal ends turn trains on, so
    /// there is nothing to lay. `ways` is the view that finds one.
    fn cycle_reaches_platforms(&self, l: u32, cy: &Cycle, ways: View) -> bool {
        let net = &self.w.net;
        let is_loop = net.line_loop(l) != crate::track::net::LoopKind::None;
        [0, 1].into_iter().filter_map(|r| Some((r, net.end_stand(*cy.runs[r].last()?)?))).all(|(r, at)| {
            let line = [&cy.runs[r][..], &cy.runs[crate::track::runs::run_after(is_loop, r)]];
            let tracks: Vec<_> = self.lit_tracks(l, r, &at).into_iter().map(|x| x.1).collect();
            tracks.is_empty() || net.turn_ways(at.station, &tracks, line, ways).iter().flatten().all(Option::is_some)
        })
    }

    /// The crossovers line `l`'s trains lack for the platforms they turn back on. `near`: before an edit lays the line's
    /// crossovers, which a whole search would hold up. Until an old save's joins are stored it lays none: the ways to a
    /// platform are read from them, and `relay_old_ends` lays these lines again.
    fn lit_turns(&mut self, l: u32, built: bool, near: bool, view: View, out: &mut Laid, known: &mut Known) {
        if self.w.net.conns_old {
            return;
        }
        let existing = CycleInput::line(&self.w.net, l, out.line_view(view))
            .and_then(|inp| if near { self.existing_near(&inp, out, known) } else { self.existing_cycle(&inp, out, known) });
        // (a drawn crossover can't stand in for the built one a running line lost, where that is built again now)
        let ways = View::of_built(view.built_only && built);
        if !existing.as_ref().is_some_and(|cy| self.cycle_reaches_platforms(l, cy, ways)) {
            self.lay_lit_turns(l, |_| true, built, ways, out);
        }
    }

    pub(in crate::track::wasm) fn try_turns(
        &mut self, l: u32, lay: Option<(bool, MidRun)>, out: &mut Laid,
        mut accept: impl FnMut(&Self, &Laid) -> bool,
    ) -> bool {
        let mark = out.mark();
        out.load_repair = true;
        let view = View::of_built(self.w.was_built(l));
        if let Some((built, mid)) = lay {
            // (all of it: a crossover can only be told unused once the line runs)
            self.lay_used(l, built, out, |api, out, _| {
                let _ = api.lay_line(l, built, mid, false, true, view, out, None);
                api.runs_join(l)
            });
        } else {
            self.write_cycle_runs(l, true, view, out, &mut None);
        }
        if self.runs_join(l) && accept(self, out) {
            return true;
        }
        self.unlay_to(out, mark);
        false
    }

    /// Those of `singles` line `l`'s runs turn over at a Terminal end where another of them, elsewhere, takes trains to a
    /// platform besides its own: that one may do for both.
    fn beside_shared(&self, l: u32, singles: &[u32]) -> Vec<u32> {
        if singles.len() < 2 {
            return vec![];
        }
        let net = &self.w.net;
        let mut out = vec![];
        for (r, at) in self.line_ends(l).into_iter().filter(|x| x.1.terminal) {
            let laid = |p: &PathEntry| Some(path_edge(*p)).filter(|x| singles.contains(x));
            let line = self.end_runs(l, at.station);
            let near = |run: &mut dyn Iterator<Item = &PathEntry>| -> Vec<u32> {
                let mut m = 0.0;
                run.take_while(|&&p| (m <= THROAT_MAX_M, m += net.entry_len(p)).0).filter_map(laid).collect()
            };
            let own = [near(&mut line[0].iter().rev()), near(&mut line[1].iter())].concat();
            if own.is_empty() {
                continue;
            }
            let lit = self.lit_ways(l, r, &at, View::Planned);
            let shared: Vec<u32> = lit.iter().flat_map(|x| x.2.iter().flatten()).flat_map(|w| &w.entries).filter_map(laid).filter(|x| !own.contains(x)).collect();
            let nodes = |x: u32| net.crossover_stretch(x).map(|st| st.nodes);
            out.extend(own.into_iter().filter(|&o| shared.iter().any(|&x| nodes(x) != nodes(o))));
        }
        out
    }

    /// Lay what the platforms the line turns back on lack (before the cost search when `l` already has a path; once routed when sent with
    /// no path), then line `l`'s cycle crossovers (mid-run ones as `mid` allows),
    /// then write its runs as one cycle (forced when sent with no path or after laying crossovers, else where they do
    /// not already join), all as `view` sees the track. Err as `lay_input`, only where `refuse`.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::track::wasm) fn lay_line(&mut self, l: u32, built: bool, mid: MidRun, refuse: bool, force: bool, view: View, out: &mut Laid, seed: Option<CycleSeed>) -> Result<(), LayErr> {
        let mut known = seed_known(out, seed);
        let (had_path, laid_before) = (!self.w.net.line_path(l).is_empty(), out.singles.len());
        if had_path {
            self.lit_turns(l, built, mid == MidRun::Lay, view, out, &mut known);
        }
        let Some(inp) = CycleInput::line(&self.w.net, l, out.line_view(view)) else { return Ok(()) };
        let before = out.mark();
        let res = self.lay_input(&inp, built, mid, refuse, out, &mut known);
        // (the lit platforms' crossovers count: they can make a quicker trip than the way a running line keeps)
        let laid = out.singles.len() > laid_before;
        let moved = self.write_cycle_runs(l, force || !had_path || laid, view, out, &mut known);
        if out.singles.len() > before[5] && !self.runs_join(l) {
            // A broken line leaves no part of a set of crossovers behind.
            self.unlay_to(out, before);
        }
        // (a crossover laid above can also take a new end off the platforms it was given)
        let routed = !self.w.net.line_path(l).is_empty();
        let picked = routed && (force || laid || !had_path || out.trip_limit.is_none())
            && self.pick_free_platforms(l, self.turnbacks_enabled().then_some(built), out);
        if routed && (picked || moved) {
            let before_sc = out.singles.len();
            self.lit_turns(l, built, false, view, out, &mut known);
            if out.singles.len() > before_sc && self.move_to_quickest(l, view, out, &mut known) {
                self.lay_end_turns(l, built, view, out, &mut known);
            }
        }
        if refuse { res } else { Ok(()) }
    }

    /// Write line `l`'s quickest existing cycle. Whether its trains take another way than before.
    fn move_to_quickest(&mut self, l: u32, view: View, out: &mut Laid, known: &mut Known) -> bool {
        let was = self.stored_paths(l).map(<[PathEntry]>::to_vec);
        self.write_cycle_runs(l, true, view, out, known) && self.stored_paths(l) != was
    }

    /// Lay the crossovers line `l`'s trains lack for the platforms they turn back on, on the route they end up taking: one laid
    /// for a platform can make a quicker way, on which the platforms may lack others.
    pub(in crate::track::wasm) fn lay_end_turns(&mut self, l: u32, built: bool, view: View, out: &mut Laid, known: &mut Known) {
        // (as in `lit_turns`. With `view` itself, a running line's edit wouldn't see the drawn crossover it just laid, and would take
        // it up again; no test shows that)
        let ways = View::of_built(view.built_only && built);
        for _ in 0..LAY_ROUNDS {
            let before = out.singles.len();
            self.lay_lit_turns(l, |_| true, built, ways, out);
            if out.singles.len() == before || !self.move_to_quickest(l, view, out, known) {
                return;
            }
        }
    }

    /// The crossovers of `singles` that line `l` neither uses nor waits for.
    fn spares(&self, l: u32, singles: &[u32]) -> Vec<u32> {
        if singles.is_empty() {
            return vec![];
        }
        let used = self.line_crossovers(l);
        let mut spare: Vec<u32> = singles.iter().copied().filter(|x| !used.contains(x)).collect();
        if !spare.is_empty() {
            let waits = self.waits_for(l);
            spare.retain(|x| !waits.contains(x));
        }
        spare
    }

    /// The seconds of line `l`'s stored round trip, where it runs.
    pub(in crate::track::wasm) fn round_trip_s(&self, l: u32, laid: &Laid) -> Option<f64> {
        let net = &self.w.net;
        let d = net.line_data(l).filter(|_| self.runs_join(l))?;
        self.trip_s(l, &d, &self.stored_paths(l).map(<[PathEntry]>::to_vec), laid)
    }

    /// The seconds of a round trip of line `l`, `d`, over the runs `paths`.
    pub(in crate::track::wasm) fn trip_s(&self, l: u32, d: &LineData, paths: &[Vec<PathEntry>; 2], laid: &Laid) -> Option<f64> {
        let net = &self.w.net;
        net.cycle_cost(&CycleInput::of(net, l, d, laid.see(net, d))?.runs(), paths)
    }

    /// Lays crossovers for line `l` with `lay`, which sketches the line over them and says whether it could. A crossover
    /// found late can leave an earlier one unused, or do its work too (`beside_shared`): then only the others are laid, on the
    /// map as it was, and `lay` runs `again` on them. The spare stays where the line can't run without it, or only more than
    /// `XO_TIE_S` slower, or a platform would lose its way in or out: the first laying then goes back as it was.
    pub(in crate::track::wasm) fn lay_used(&mut self, l: u32, built: bool, laid: &mut Laid, mut lay: impl FnMut(&mut Self, &mut Laid, bool) -> bool) -> bool {
        let mark = laid.mark();
        let mut lay = |api: &mut Self, laid: &mut Laid, again: bool| {
            let outer = std::mem::replace(&mut laid.in_used, true);
            let done = lay(api, laid, again);
            laid.in_used = outer;
            done
        };
        if !lay(self, laid, false) {
            return false;
        }
        let (singles, specs) = (&laid.singles[mark[5]..], &laid.specs[mark[7]..]);
        let (spare, beside) = (self.spares(l, singles), self.beside_shared(l, singles));
        if spare.is_empty() && beside.is_empty() || specs.len() != singles.len() {
            return true;
        }
        let (Some(first_s), Some(line)) = (self.round_trip_s(l, laid), self.w.net.line_data(l)) else { return true };
        let without = |gone: &[u32]| -> Vec<CrossoverSpec> { singles.iter().zip(specs).filter(|(x, _)| !gone.contains(x)).map(|(_, s)| s.clone()).collect() };
        let worked = self.end_ways(l);
        let mut tries = vec![without(&[&spare[..], &beside].concat())];
        if !spare.is_empty() && !beside.is_empty() {
            tries.push(without(&spare));
        }
        let first = self.unlay_to(laid, mark);
        for used in tries {
            if self.lay_specs(&used, built, laid)
                && lay(self, laid, true)
                && laid.singles.len() - mark[5] < first.singles.len()
                && self.spares(l, &laid.singles[mark[5]..]).is_empty()
                && self.round_trip_s(l, laid).is_some_and(|s| s <= first_s + crate::track::params::XO_TIE_S)
                && self.end_ways(l).iter().zip(&worked).all(|(now, was)| now.zip(*was).is_none_or(|(now, was)| {
                    !now.loses(&was) && now.work.count_ones() >= was.work.count_ones()
                }))
            {
                return true;
            }
            self.unlay_to(laid, mark);
        }
        self.lay_back(laid, first, l, line)
    }

    /// `lay_line` for line `l` with its edit sketched. A new end whose turn passes an unbuilt station keeps that
    /// turn while it runs, and gets the crossover it will need once the station is constructed. `earlier`: `earlier_xos`.
    pub(in crate::track::wasm) fn lay_edit(&mut self, l: u32, refuse: bool, laid: &mut Laid, seed: Option<CycleSeed>, earlier: &[Vec<u32>; 2]) -> Result<(), LayErr> {
        self.pick_before_laying(l, self.turnbacks_enabled().then_some(false), laid);
        let Some(d) = self.w.net.line_data(l) else { return Ok(()) };
        let view = laid.from.see(&self.w.net, &d).view;
        let mark = laid.mark();
        let mut res = self.lay_edit_used(l, refuse, view, laid, seed);
        if earlier.iter().any(|x| !x.is_empty()) {
            if let Some(fresh) = self.lay_afresh(l, refuse, view, mark, earlier, laid) {
                res = fresh;
            }
        }
        if view.built_only && self.rests_on_unbuilt(l) && !self.planned_cycle_ok(l) {
            self.relay_broken([(l, Relay { built: false, running: true })], laid);
        }
        res
    }

    fn lay_edit_used(&mut self, l: u32, refuse: bool, view: View, laid: &mut Laid, mut seed: Option<CycleSeed>) -> Result<(), LayErr> {
        let mut res = Ok(());
        self.lay_used(l, false, laid, |api, laid, again| {
            // (forced again: with its crossovers there already, a running line would keep its old way)
            let answer = api.lay_line(l, false, MidRun::Lay, refuse, again, view, laid, seed.take());
            if !again {
                res = answer;
            }
            true
        });
        res
    }

    /// The unbuilt automatic crossovers line `l` uses at each Terminal end where edit `d` changes which platforms are picked, other
    /// lines' among them. `own` is the line's crossovers. Asked before the edit is sketched: a line sent without a way has none.
    pub(super) fn earlier_xos(&self, l: u32, d: &LineData, own: &[u32]) -> [Vec<u32>; 2] {
        let net = &self.w.net;
        let (now, was) = (d.circuit.runs(), net.line_runs(l));
        [0, 1].map(|r| {
            let (Some(now), Some(was)) = (now.get(r).and_then(|x| x.last()), was.get(r).and_then(|x| x.last())) else { return vec![] };
            if now.node != was.node || now.keys() == was.keys() || net.station_upgrades(was.node) & crate::track::upgrades::TERMINAL == 0
                || !own.iter().any(|&x| self.is_blueprint_turnback(x))
            {
                return vec![];
            }
            self.end_xos(l, r).into_iter().filter(|&x| self.is_blueprint_turnback(x)).collect()
        })
    }

    /// The crossovers line `l` uses at its Terminal end `r`: those its runs cross there, and those on the ways to its platforms.
    fn end_xos(&self, l: u32, r: usize) -> Vec<u32> {
        let net = &self.w.net;
        let Some((_, at)) = self.line_ends(l).into_iter().find(|x| x.0 == r && x.1.terminal) else { return vec![] };
        let line = self.end_runs(l, at.station);
        let near = |run: &mut dyn Iterator<Item = &PathEntry>| -> Vec<PathEntry> {
            let mut m = 0.0;
            run.take_while(|&&p| (m <= THROAT_MAX_M, m += net.entry_len(p)).0).copied().collect()
        };
        let lit = self.lit_ways(l, r, &at, View::Planned);
        let ways = lit.iter().flat_map(|x| x.2.iter().flatten()).flat_map(|w| w.entries.iter().copied());
        let runs = [near(&mut line[0].iter().rev()), near(&mut line[1].iter())].concat();
        let mut out: Vec<u32> = runs.into_iter().chain(ways).map(path_edge).filter(|&e| self.edge_crossover(e)).collect();
        out.sort_unstable();
        out.dedup();
        out
    }

    /// Line `l`'s ends, its round trip, how many unbuilt crossovers it has at the ends `ends`, and where its others are.
    fn end_result(&self, l: u32, ends: &[usize], laid: &Laid) -> ([Option<EndWays>; 2], Option<f64>, usize, Vec<[u64; 2]>) {
        let unbuilt = |x: &u32| laid.singles.contains(x) || self.is_blueprint_turnback(*x);
        let mut here: Vec<u32> = ends.iter().flat_map(|&r| self.end_xos(l, r)).filter(unbuilt).collect();
        here.sort_unstable();
        here.dedup();
        let mut others: Vec<_> = self.line_crossovers(l).into_iter().filter(|x| unbuilt(x) && !here.contains(x)).map(|x| self.drop_spot(x).map(f64::to_bits)).collect();
        others.sort_unstable();
        (self.end_ways(l), self.round_trip_s(l, laid), here.len(), others)
    }

    /// After `lay_edit` laid (since `mark`) on top of the crossovers `earlier` edits left at the line's ends, where a platform
    /// picked there still lacks a way: lays all of it once more without those. Kept where more of the picked platforms get
    /// their ways, or as many with fewer unbuilt crossovers, none loses its own, the trip is at most `XO_TIE_S` longer and no
    /// crossover elsewhere differs. None where the first laying stays.
    fn lay_afresh(&mut self, l: u32, refuse: bool, view: View, mark: [usize; 8], earlier: &[Vec<u32>; 2], laid: &mut Laid) -> Option<Result<(), LayErr>> {
        let ends: Vec<usize> = (0..2).filter(|&r| !earlier[r].is_empty()).collect();
        let ways = self.end_ways(l);
        if self.w.net.hover.paused() || !ends.iter().any(|&r| ways[r].is_some_and(|x| x.work != x.keys)) {
            return None;
        }
        let was = self.end_result(l, &ends, laid);
        let line = self.w.net.line_data(l)?;
        let first = self.unlay_to(laid, mark);
        // (asked only now: at a Terminal many lines share it looks for ways for each of them)
        let gone = self.turnbacks_unwanted(&earlier.concat(), Some(l));
        if gone.is_empty() {
            self.lay_back(laid, first, l, line);
            return None;
        }
        let own = laid.from.own.clone();
        for &xo in &gone {
            self.drop_turnback_ops(xo, &mut laid.sketched, &mut laid.ops);
        }
        // (the next piece laid takes a freed id, and is none of the line's own)
        laid.from.own.retain(|x| !gone.contains(x));
        // (read now: a waypoint on a piece one of them had cut is on the joined piece)
        let sent = self.w.net.line_data(l).map(|d| super::super::platforms::unrouted(&self.w.net, &d));
        if sent.is_some_and(|d| self.sketch_line(l, d, laid)) {
            let res = self.lay_edit_used(l, refuse, view, laid, None);
            let now = self.end_result(l, &ends, laid);
            let work = |x: &[Option<EndWays>; 2]| x.iter().flatten().map(|e| e.work.count_ones()).sum::<u32>();
            let keeps = now.0.iter().zip(&was.0).all(|(now, was)| match (now, was) {
                (Some(now), Some(was)) => now.keys == was.keys && !now.loses(was),
                _ => now.is_none() == was.is_none(),
            });
            let trip = now.1.is_some_and(|s| was.1.is_none_or(|was| s <= was + crate::track::params::XO_TIE_S));
            let (more, same) = (work(&now.0) > work(&was.0), work(&now.0) == work(&was.0));
            if keeps && trip && (more || same && now.2 < was.2) && now.3 == was.3 {
                return Some(res);
            }
        }
        self.unlay_to(laid, mark);
        laid.from.own = own;
        self.lay_back(laid, first, l, line);
        None
    }

    pub(in crate::track::wasm) fn relay_broken(&mut self, lines: impl IntoIterator<Item = (u32, Relay)>, laid: &mut Laid) {
        let lines: Vec<_> = lines.into_iter().collect();
        let old_xos: Vec<_> = lines.iter().flat_map(|&(l, _)| self.line_crossovers(l)).collect();
        for (line, relay) in lines {
            let (mark, built, view) = (laid.mark(), relay.built, relay.view());
            if relay.running && self.runs_join(line) {
                let closes = self.lay_used(line, built, laid, |api, laid, _| {
                    let mut known = seed_known(laid, None);
                    if !api.w.net.line_path(line).is_empty() {
                        api.lit_turns(line, built, false, view, laid, &mut known);
                    }
                    if let Some(inp) = CycleInput::line(&api.w.net, line, laid.line_view(view)) {
                        let _ = api.lay_input(&inp, built, MidRun::UntilClosed, false, laid, &mut known);
                    }
                    api.planned_cycle_ok(line)
                });
                if !closes {
                    self.unlay_to(laid, mark);
                }
            } else {
                let force = self.rests_on_unbuilt(line);
                let closes = self.lay_used(line, built, laid, |api, laid, again| {
                    let _ = api.lay_line(line, built, MidRun::UntilClosed, false, force || again, view, laid, None);
                    api.runs_join(line)
                });
                // A broken line must not leave a partial set of crossovers behind.
                if !closes {
                    self.unlay_to(laid, mark);
                }
            }
        }
        self.sketch_cleanup_turnbacks(&old_xos, &mut laid.sketched, &mut laid.ops);
    }

    /// Sketch station edit `ops` and re-lay blueprint crossovers for any joining rail/tram line over `touched` pieces
    /// that stops joining or rests on an unbuilt station with no other round trip better than last choice, also
    /// dropping any `old_xos` made pointless by the edit. A broken line of `waiting` (`waiting_lines`) that the edit gives a
    /// way has new ends.
    /// Planned lines move onto the new crossover; constructed lines keep their current route until Construct.
    /// Unsketches before returning so the caller can commit or fall back.
    pub(in crate::track::wasm) fn relay_station_ops(&mut self, ops: &[Op], touched: &[u32], old_xos: &[u32], waiting: &[(u32, bool)]) -> Laid {
        let mut laid = Laid::default();
        let mut cands = self.w.net.lines_over(touched);
        cands.sort_unstable();
        cands.dedup();
        let cands: Vec<(u32, bool)> = cands
            .into_iter()
            .filter(|&l| {
                self.w.net.line_ok(l)
                    && !self.w.net.is_bus(l)
                    && !self.w.net.is_ferry(l)
                    && !self.w.net.line_broken[l as usize]
                    && self.runs_join(l)
            })
            .map(|l| (l, self.w.net.line_constructed(l)))
            .collect();
        if cands.is_empty() && old_xos.is_empty() && waiting.is_empty() {
            return laid;
        }
        let waiting: Vec<_> = waiting.iter().map(|&(l, lays)| (l, lays, self.w.net.edit_from(l))).collect();
        if let Ok(inv) = self.w.sketch(Op::Batch(ops.to_vec()), false) {
            laid.sketched.push(inv);
            let broken: Vec<(u32, Relay)> = cands
                .into_iter()
                .filter(|&(l, running)| !self.runs_join(l) || (self.rests_on_unbuilt(l) && (!running || !self.planned_cycle_ok(l))))
                .map(|(l, running)| (l, Relay { built: false, running }))
                .collect();
            if !broken.is_empty() {
                self.relay_broken(broken, &mut laid);
            }
            for (l, lays, from) in waiting {
                let mark = laid.mark();
                (laid.from, laid.trip_limit) = (from, None);
                if lays {
                    self.relay_broken([(l, Relay::default())], &mut laid);
                } else if self.write_cycle_runs(l, true, View::Planned, &mut laid, &mut None) {
                    self.pick_free_platforms(l, None, &mut laid);
                }
                // `relay_broken` ends by clearing crossovers its lines no longer use, and a line still broken keeps its own.
                if !self.runs_join(l) {
                    self.unlay_to(&mut laid, mark);
                }
            }
            if !old_xos.is_empty() {
                self.sketch_cleanup_turnbacks(old_xos, &mut laid.sketched, &mut laid.ops);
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
        let net = &self.w.net;
        let own = crate::track::net::stop_nodes_of(net.line_runs(l), net.line_one_way[l as usize]);
        self.stored_paths(l).into_iter().all(|path| net.path_runs(path, &own))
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
        CycleInput::line(&self.w.net, l, View::Planned).is_some_and(|inp| self.w.net.route_cycle(&inp.runs()).is_some())
    }

    /// Whether running line `l` still has a way round once the stations and crossovers drawn near it are built.
    fn planned_cycle_ok(&self, l: u32) -> bool {
        CycleInput::line(&self.w.net, l, View::Waiting)
            .and_then(|inp| self.w.net.route_cycle(&inp.runs()))
            .is_some_and(|cy| !cy.past)
    }

    /// Whether live line `l`'s stored path takes a `past` stub move past an unbuilt station or shunts across one's cut.
    fn rests_on_unbuilt(&self, l: u32) -> bool {
        self.waited_ends(l, None).is_some()
    }

    /// The stop of `stops` that the stub walk running on from `path[k]` arrives at.
    fn stub_arrival(net: &Network, stops: &[u32], path: &[PathEntry], mut k: usize) -> Option<u32> {
        loop {
            let n = net.path_nodes(path[k]).1;
            if stops.contains(&n) {
                return Some(n);
            }
            if k + 1 == path.len() || !net.stub_from(path[k]).any(|x| x == path[k + 1]) {
                return None;
            }
            k += 1;
        }
    }

    /// Turning station nodes of live line `l` where `l`'s stored turn passes one of `only`, else an unbuilt station or
    /// single track, or none where no turn does. A crossover laid by the game isn't waited for: it would look needed
    /// because of itself.
    pub(in crate::track::wasm) fn waited_ends(&self, l: u32, only: Option<&[Passed]>) -> Option<Vec<u32>> {
        self.waited_by(l, |p| match (only, p) {
            (Some(only), _) => only.contains(&p),
            (None, Passed::Station(_)) => true,
            (None, Passed::Single(x)) => !self.is_auto_turnback(x),
        })
    }

    /// `waited_ends` for what `counts` holds.
    fn waited_by(&self, l: u32, counts: impl Fn(Passed) -> bool) -> Option<Vec<u32>> {
        let net = &self.w.net;
        if !net.line_ok(l) || net.is_bus(l) || net.is_ferry(l) || net.line_broken[l as usize] {
            return None;
        }
        let stops = net.line_stops(l);
        let paths = self.stored_paths(l);
        let [r0, r1] = net.line_run_stops(l);
        let left = |(r, i): (usize, usize)| paths[r][..=i].iter().rev().map(|&p| net.path_nodes(p).0).find(|n| stops.contains(n));
        let mut ends: Option<Vec<u32>> = None;
        net.for_each_past_step([&r0, &r1], paths, |passed, step| {
            if !passed.is_some_and(&counts) {
                return false;
            }
            let ends = ends.get_or_insert_default();
            let end = match step {
                PastStep::Stub { from, to } => [to, from].into_iter().find_map(|(r, i)| Self::stub_arrival(net, stops, paths[r], i)).or_else(|| left(from)),
                PastStep::Shunt { at } => left(at),
            };
            if let Some(n) = end.filter(|n| !ends.contains(n)) {
                ends.push(n);
            }
            false
        });
        ends
    }

    pub(in crate::track::wasm) fn waited_crossovers(&self, mut lines: Vec<u32>) -> Vec<u32> {
        lines.sort_unstable();
        lines.dedup();
        let mut waited: Vec<_> = lines.into_iter().flat_map(|l| self.waits_for(l)).collect();
        waited.sort_unstable();
        waited.dedup();
        waited
    }

    /// The blueprint crossovers running line `l` needs once the unbuilt platforms and single track its turns pass are
    /// constructed.
    pub(in crate::track::wasm) fn waits_for(&self, l: u32) -> Vec<u32> {
        if !self.w.net.edit_from(l).running {
            return vec![];
        }
        let Some(ends) = self.waited_ends(l, None) else { return vec![] };
        let crossovers_in_way = self.waited_by(l, |p| matches!(p, Passed::Single(x) if !self.is_auto_turnback(x))).is_some();
        self.needed_crossovers(l, &ends, View { crossovers_in_way, ..View::Waiting })
    }

    /// The blueprint crossovers line `l` can't do without: none for its route where it has a way round without them, else
    /// those on its quickest way with crossovers as the only unbuilt track, but for any it still gets round without. And those
    /// on the ways to the platforms it turns back on at its stations `ends`. `view` says whether unbuilt stations and single track count as there.
    pub(in crate::track::wasm) fn needed_crossovers(&self, l: u32, ends: &[u32], view: View) -> Vec<u32> {
        let net = &self.w.net;
        let own = net.edit_from(l).own;
        let way = |planned_crossovers: bool, as_built: &[u32]| {
            let view = LineView { own: [&own, as_built], ..View { planned_crossovers, ..view }.with_pick(net.line_pick[l as usize]) };
            CycleInput::line(net, l, view).and_then(|inp| net.route_cycle(&inp.runs())).filter(|cy| !cy.past)
        };
        let mut out: Vec<u32> = vec![];
        if way(false, &[]).is_none() {
            let Some(cy) = way(true, &[]) else { return vec![] };
            for xo in cy.runs.iter().flatten().map(|&p| path_edge(p)) {
                if !net.edge_built[xo as usize] && net.is_crossover_single(xo) && !own.contains(&xo) && !out.contains(&xo) {
                    out.push(xo);
                }
            }
            if out.len() > 1 {
                for xo in out.clone() {
                    let rest: Vec<u32> = out.iter().copied().filter(|&x| x != xo).collect();
                    if way(false, &rest).is_some() {
                        out = rest;
                    }
                }
            }
        }
        let push = |xo: u32| {
            if !net.edge_built[xo as usize] && !out.contains(&xo) {
                out.push(xo);
            }
        };
        // (a built crossover past a blueprint station that counts as there is no use once it is built)
        self.ways_by_view(l, |n| ends.contains(&n), &[View { planned_stations: view.planned_stations, ..View::AsBuilt }, View::Planned], push);
        out
    }

    /// The tracks besides its own that line `l` turns trains back on where its run `r` ends at `at`, nearest first.
    fn lit_tracks(&self, l: u32, r: usize, at: &EndStand) -> Vec<(usize, TrackId)> {
        let net = &self.w.net;
        net.end_tracks(at, crate::track::runs::end_stop(net.line_runs(l), r, at.station), false)
    }

    /// Each platform of `lit_tracks` with the ways in and out of it that `view` finds.
    fn lit_ways(&self, l: u32, r: usize, at: &EndStand, view: View) -> Vec<(usize, TrackId, [Option<AltWay>; 2])> {
        let lit = self.lit_tracks(l, r, at);
        if lit.is_empty() {
            return vec![];
        }
        let line = self.end_runs(l, at.station);
        let tracks: Vec<_> = lit.iter().map(|x| x.1).collect();
        let ways = self.w.net.turn_ways(at.station, &tracks, [&line[0], &line[1]], view);
        lit.into_iter().zip(ways).map(|((slot, t), w)| (slot, t, w)).collect()
    }

    /// The runs of line `l` that arrive at and leave its end at `station`.
    pub(in crate::track::wasm) fn end_runs(&self, l: u32, station: u32) -> [Vec<PathEntry>; 2] {
        let net = &self.w.net;
        let runs = [net.line_path(l).to_vec(), net.back_path(l).unwrap_or_default()];
        let r = usize::from(!runs[0].last().is_some_and(|&p| net.path_nodes(p).1 == station));
        [runs[r].clone(), runs[crate::track::runs::run_after(net.line_loop(l) != crate::track::net::LoopKind::None, r)].clone()]
    }

    /// The platforms each end of line `l` has at a Terminal, and which of them trains have a way in to and out of.
    pub(in crate::track::wasm) fn end_ways(&self, l: u32) -> [Option<EndWays>; 2] {
        let net = &self.w.net;
        if !net.line_ok(l) || net.is_bus(l) || net.is_ferry(l) {
            return [None; 2];
        }
        [0, 1].map(|r| {
            let stop = net.line_runs(l)[r].last().filter(|s| net.station_upgrades(s.node) & crate::track::upgrades::TERMINAL != 0)?;
            let (station, keys) = (stop.node, stop.keys());
            let line = self.end_runs(l, station);
            let Some(at) = line[0].last().filter(|&&p| net.path_nodes(p).1 == station).and_then(|&p| net.end_stand(p)) else {
                return Some(EndWays { station, keys, work: 0 });
            };
            let lit = if stop.lit != 0 { self.lit_ways(l, r, &at, View::Planned) } else { vec![] };
            let lacks = lit.iter().filter(|x| x.2.iter().any(Option::is_none)).filter_map(|x| net.arrive_place(station, at.side, x.1));
            Some(EndWays { station, keys, work: lacks.fold(keys, |work, p| work & !(1 << p)) })
        })
    }

    /// The station of the first Terminal end that an edit of line `l` gave a platform without a way in and out, or where the
    /// new one leaves a platform that worked in `before` without: trains can come in on the new one instead.
    pub(super) fn lit_without_way(&self, l: u32, before: &[Option<EndWays>; 2]) -> Option<u32> {
        if self.w.net.line_path(l).is_empty() {
            return None;
        }
        self.end_ways(l).into_iter().zip(before).find_map(|(now, was)| {
            let (now, was) = (now?, was.filter(|was| Some(was.station) == now.map(|now| now.station))?);
            let new = now.keys & !was.keys;
            (new != 0 && (new | was.work) & now.keys & !now.work != 0).then_some(now.station)
        })
    }

    /// Where each run of rail line `l` ends on a piece of 2+ tracks, with the run, each station once. Only an open line can
    /// infer its missing arrival from its departure.
    pub(in crate::track::wasm) fn line_ends(&self, l: u32) -> Vec<(usize, EndStand)> {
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
        let mut out: Vec<(usize, EndStand)> = vec![];
        for (r, a) in [path.last().copied(), back].into_iter().enumerate().filter_map(|(r, a)| Some((r, a?))) {
            if let Some(at) = net.end_stand(a).filter(|at| !out.iter().any(|(_, o)| o.station == at.station)) {
                out.push((r, at));
            }
        }
        out
    }

    /// Lay the crossover of `t` for line `l`, whose runs at that end are `line`; false where it has no room or goes where the
    /// player took one off.
    fn lay_try(&mut self, l: u32, t: &TurnTry, built: bool, line: &[Vec<PathEntry>; 2], out: &mut Laid) -> bool {
        let mark = out.mark();
        if self.lay_turn(&t.need, Some(t.start), t.facing, built, None, None, &[Walk::ThroatFrom(t.from_m())], Some([&line[0], &line[1]]), out)
            && !self.on_dropped(l, &out.singles[mark[5]..])
        {
            return true;
        }
        self.unlay_to(out, mark);
        false
    }

    /// Lay the crossovers line `l`'s trains lack to get in and out of each platform they turn back on, at the Terminal ends
    /// `at` takes. `ways` is the view that finds a way there already. One that no way uses in the end goes again (`lay_used`):
    /// here, or by the laying this is part of, where a later one can still go across it as an X.
    pub(in crate::track::wasm) fn lay_lit_turns(&mut self, l: u32, at: impl Fn(u32) -> bool, built: bool, ways: View, out: &mut Laid) {
        if out.in_used {
            return self.lay_lacking(l, at, built, ways, out);
        }
        self.lay_used(l, built, out, |api, out, again| {
            if !again {
                api.lay_lacking(l, &at, built, ways, out);
            }
            true
        });
    }

    /// `lay_lit_turns`, one at a time: each can serve several platforms, so what is lacking is asked again after it. One that
    /// opens no way is taken off again.
    fn lay_lacking(&mut self, l: u32, at: impl Fn(u32) -> bool, built: bool, ways: View, out: &mut Laid) {
        for station in self.line_ends(l).into_iter().map(|x| x.1).filter(|n| n.terminal && at(n.station)).map(|n| n.station).collect::<Vec<_>>() {
            // (each crossover laid can cut the pieces and move the runs)
            let end = |api: &Self| api.line_ends(l).into_iter().find(|x| x.1.station == station);
            let ask = |api: &Self| {
                let (r, at) = end(api)?;
                Some((at, api.lit_ways(l, r, &at, ways)))
            };
            let missing = |lit: &[(usize, TrackId, [Option<AltWay>; 2])]| lit.iter().flat_map(|x| &x.2).filter(|w| w.is_none()).count();
            while let Some((at, lit)) = ask(self) {
                let was = missing(&lit);
                if was == 0 {
                    break;
                }
                let line = self.end_runs(l, station);
                let (lacking, open): (Vec<_>, Vec<_>) = lit.iter().map(|x| (x.0, &x.2)).partition(|x| x.1.iter().any(Option::is_none));
                let works: Vec<usize> = std::iter::once(at.slot).chain(open.iter().map(|x| x.0)).collect();
                let tries = self.w.net.turn_tries(&at, &lacking, &works, [&line[0], &line[1]]);
                let opened = tries.into_iter().any(|t| {
                    let mark = out.mark();
                    let mut laid = self.lay_try(l, &t, built, &line, out);
                    if let Some((place, _)) = t.past {
                        // (looked up again: the first can have cut the piece)
                        let line = self.end_runs(l, station);
                        let again = end(self).and_then(|(_, at)| self.w.net.past_joints(&at, [&line[0], &line[1]]).get(place).copied());
                        laid |= again.is_some_and(|(m, start)| {
                            self.lay_try(l, &TurnTry { past: Some((place, m)), ..TurnTry::from_start(station, start, !t.facing) }, built, &line, out)
                        });
                    }
                    if laid && ask(self).is_some_and(|(_, now)| missing(&now) < was) {
                        return true;
                    }
                    self.unlay_to(out, mark);
                    false
                });
                if !opened {
                    break;
                }
            }
        }
    }

    /// T-5415 section 4.4: the crossovers line `l` uses: those its runs cross, and those on the ways to the other platforms
    /// it turns back on.
    pub(in crate::track::wasm) fn line_crossovers(&self, l: u32) -> Vec<u32> {
        let net = &self.w.net;
        let mut out: Vec<u32> = vec![];
        let back = net.back_path(l).unwrap_or_default();
        for e in net.line_path(l).iter().chain(back.iter()).map(|&p| path_edge(p)) {
            // (the mark alone: beside a track narrowed past one end it looks like a merge, and the line still needs it)
            if self.edge_crossover(e) && !out.contains(&e) {
                out.push(e);
            }
        }
        self.way_crossovers(l, |x| {
            if !out.contains(&x) {
                out.push(x);
            }
        });
        out
    }

    /// The crossovers on the ways to the platforms line `l` turns back on besides its own.
    fn way_crossovers(&self, l: u32, record: impl FnMut(u32)) {
        // (a broken line on constructed track is not running and keeps its built ones)
        let planned = !self.w.net.line_constructed(l) && !self.w.net.edit_from(l).running;
        self.ways_by_view(l, |_| true, if planned { &[View::Planned] } else { &[View::AsBuilt, View::Planned] }, record);
    }

    /// `way_crossovers` at the ends `at` takes, each way as the first of `views` that has one sees it.
    fn ways_by_view(&self, l: u32, at: impl Fn(u32) -> bool, views: &[View], mut record: impl FnMut(u32)) {
        for (r, end) in self.line_ends(l).into_iter().filter(|x| x.1.terminal && at(x.1.station)) {
            let seen: Vec<_> = views.iter().map(|&v| self.lit_ways(l, r, &end, v)).collect();
            for (k, way) in (0..seen[0].len()).flat_map(|k| [(k, 0), (k, 1)]) {
                let Some(way) = seen.iter().find_map(|lit| lit[k].2[way].as_ref()) else { continue };
                way.entries.iter().map(|&p| path_edge(p)).filter(|&e| self.edge_crossover(e)).for_each(&mut record);
            }
        }
    }

    /// Sketch removal of one crossover `xo` (clearing its links and rejoining the halves of any piece
    /// really split for it where compatible), appending ops and inverses.
    pub(in crate::track::wasm) fn drop_turnback_ops(&mut self, xo: u32, sketched: &mut Vec<Sketch>, ops_out: &mut Vec<Op>) {
        let (n1, n2, mid, linked) = {
            let net = &self.w.net;
            let (n1, n2) = (net.edge_a[xo as usize], net.edge_b[xo as usize]);
            let host = net.crossover(xo);
            let orphan = net.orphan_host(xo);
            let mid = host.as_ref().and_then(|r| r.only_host()).or(orphan);
            // (at a planned junction the linked end is the host itself, which was never cut)
            let linked = (host.is_none() && orphan.is_none()).then(|| {
                [n1, n2].map(|n| {
                    let xw = u32::from(n == n2);
                    let real = net.blueprint_host(n).is_none();
                    real.then(|| net.linked_ends(xo << 1 | xw, 0).first().map(|&(c, _)| (c >> 1, c & 1))).flatten()
                })
            });
            (n1, n2, mid, linked)
        };
        let mut del_ops = vec![Op::DeleteEdge { id: xo }];
        for n in [n1, n2] {
            if self.w.net.node_ports[n as usize].n == 1 && self.w.net.platform_len(n) == 0 {
                del_ops.push(Op::Node { id: n, data: None });
            }
        }
        del_ops.extend(self.unlink_ops(&[xo]));
        let Ok(inv1) = self.w.sketch(Op::Batch(del_ops.clone()), false) else { return };
        sketched.push(inv1);
        ops_out.extend(del_ops);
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

    /// Single owner of which blueprint auto crossovers in `xos` no rail line (other than `except`) runs over or is
    /// waiting for: shared by `droppable`, `unneeded_turnbacks`, `remove_line`, `apply_removal`, and `finalize`.
    pub(in crate::track::wasm) fn turnbacks_unwanted(&self, xos: &[u32], except: Option<u32>) -> Vec<u32> {
        let mut free: Vec<u32> = xos.iter().copied().filter(|&xo| self.is_blueprint_turnback(xo)).collect();
        free.sort_unstable();
        free.dedup();
        if free.is_empty() {
            return free;
        }
        let mut lines = self.lines_near(&free);
        lines.retain(|&l| Some(l) != except);
        for &l in &lines {
            self.crossed(l).for_each(|xo| free.retain(|&x| x != xo));
        }
        for &l in &lines {
            if free.is_empty() {
                break;
            }
            let asked = free.clone();
            self.kept_uncrossed(l, Some(&asked), |xo| free.retain(|&x| x != xo));
        }
        // (last, as it searches a route for each platform)
        for &l in &lines {
            if free.is_empty() {
                break;
            }
            let alone = self.alone_crossovers(l);
            free.retain(|x| !alone.contains(x));
        }
        free
    }

    /// With turnbacks off, the crossovers line `l` runs over on each of an end's several platforms alone, which the player
    /// bought so that the others can come off (`offer_way_to_platform`): near the end, farther out or at the line's other end.
    pub(super) fn alone_crossovers(&self, l: u32) -> Vec<u32> {
        let mut out = vec![];
        if self.turnbacks_enabled() {
            return out;
        }
        let net = &self.w.net;
        for (r, at) in self.line_ends(l).into_iter().filter(|x| x.1.terminal) {
            let Some(end) = net.line_runs(l)[r].last().filter(|s| s.node == at.station && s.keys().count_ones() > 1) else { continue };
            for key in (0..u16::BITS).map(|p| 1u16 << p).filter(|key| end.keys() & key != 0) {
                let Some((_, Some(runs))) = self.on_platform_alone(l, r, key, &net.edit_from(l)) else { continue };
                out.extend(runs.iter().flatten().map(|&p| path_edge(p)).filter(|&e| self.edge_crossover(e)));
            }
        }
        out
    }

    /// Blueprint auto crossovers among `xos` that no line runs over and no running line is waiting for.
    pub(in crate::track::wasm) fn unneeded_turnbacks(&self, xos: &[u32]) -> Vec<u32> {
        self.turnbacks_unwanted(xos, None)
    }

    /// Sketch removal of any unused blueprint crossovers in `old_xos`, appending ops and inverses.
    pub(in crate::track::wasm) fn sketch_cleanup_turnbacks(&mut self, old_xos: &[u32], sketched: &mut Vec<Sketch>, ops_out: &mut Vec<Op>) {
        for xo in self.unneeded_turnbacks(old_xos) {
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
pub(in crate::track::wasm) mod turns_tests;
