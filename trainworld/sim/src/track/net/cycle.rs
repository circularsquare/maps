//! T-5415 (notes/T-5415.md section 1): one full-cycle route search in effective seconds, over existing track
//! (`route_cycle`) and, through the proposer (`propose.rs`, `propose_cycle`), the crossovers that could be laid on it.
//!
//! **The rule.** A line's route is the cheapest whole cycle `run 0 -> turn -> run 1 -> turn`, its cost the running
//! time plus what each reversal really costs a train: the line's turnaround at each run's end, which it stands there
//! whether it reverses at the platform or at a track end it runs on to without stopping or reversing first (so nothing
//! more there, at either run end alike: notes/T-5424-T-5426.md Part B); and the same turnaround at every other change
//! of ends (`TurnCosts::change_ends`), replacing the dwell at a stop. Wherever a train stands between two of its stops,
//! to reverse or again at the first stop it turned past (`own_platform_again`), it also pays that dwell, if any, and
//! what braking to there and starting again loses (`Leg::stand`). A run end that cannot turn a train (`turnless`) lends its turnaround, at no
//! cost on top, to one turn point on a stretch next to it (T-5426, Part C); a train reverses nowhere else off its
//! stops, save a stub turn back at a station. Plus `laying_s` once for each unbuilt crossover it needs. No fixed penalty
//! stands in for any of them, so an existing turnback wins every near-tie inside 20 s and a distant one is just a
//! costlier cycle, never refused.
//!
//! **Loop lines** (rules L1-L4, L6; D3, E9, E26 of docs/track-rules.md): each run is a lap
//! of its own, searched alone and closing back onto the entry it left on; run 0 never steps into run 1. How many laps
//! a loop runs comes from its setting alone: one-way runs lap 0 only, and a both-ways loop runs two laps or
//! none. A circle lap
//! carries straight on through its first stop, stands no turnaround, and reverses on the stretches touching its first
//! stop only at a stop. A balloon lap turns back there as an open line's run end (`TurnState`, the turnaround once, a
//! closing step that may turn). Which a lap is, is stored on the line (`LineData::balloon`). Lap 1 goes the other way around: it
//! runs no piece the way lap 0 runs it, pieces lap 0 runs both ways excepted.
//!
//! One layered A* over (start, entry, layer, run-end state): the layers are the cycle's stops and
//! waypoints in order, so the track and side a train takes at each terminus belong to the whole cycle, not to one hop.
//! Each pass shares one queue across starts, so any close bounds them all. Proposal passes include existing track,
//! which wins ties before start order. A state carries no set of candidates: a pass charges `laying_s` at each
//! use of one not prepaid, and a reuse pass with the cycle's candidates prepaid counts each one's tie once (section
//! 1.4), so the costs compared between cycles are their true costs. The Terminal arrival-side scissors are a Rule 1
//! obligation laid before this search runs (T-5415b), so they are existing track here.

use super::*;
use super::validate::{Turn, TurnState};
use crate::track::compile::TrackId;
use crate::track::shunt::{FarTurn, LapBan};
use crate::track::runs::{hop_targets, run_stands, run_visits, serve_walk, stand_at, Stand, Visits};
use crate::track::platgoal::{Aim, PlatUses};
use crate::track::stubturn::Passed;
use crate::track::vias::HopVia;
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

#[path = "propose.rs"]
mod propose;
#[path = "aims.rs"]
mod aims;
#[path = "opposed.rs"]
mod opposed;
#[path = "cut_off.rs"]
mod cut_off;
pub use aims::{HopBounds, NewStop};
use aims::{distance_to, end_turns, HopAim, Trip, AIM_SLACK};
pub use opposed::OpposedJoint;
pub use propose::{Candidate, Candidates, Place, Proposal, StopTurn};
use propose::{CandStep, CandTurn, MidPieces};

/// Whether line `d` runs once (a closed loop that is one-way, with no run 1).
pub fn line_runs_once(d: &LineData) -> bool {
    exact_closed(&d.circuit.runs()[0]) && d.one_way
}

/// The stops line `d` makes (the one answer to "which stops does this line make"):
/// run 0, and run 1 unless `line_runs_once(d)`.
pub fn made(d: &LineData) -> [&[RunStop]; 2] {
    [&d.circuit.runs()[0], if line_runs_once(d) { &[] } else { &d.circuit.runs()[1] }]
}

/// The nodes each run itself stops at, in its order, which its reversals are found with (R27), by the router and every
/// reader of its path. The line's rows (`run_nodes`, `return_rows`) also list stops only the other run makes.
/// Run 1 is empty when a loop runs once (`line_runs_once`) and run 0 reversed on a loop with no run 1.
pub fn run_stop_nodes(d: &LineData) -> [Vec<u32>; 2] {
    stop_nodes_of(d.circuit.runs(), d.one_way)
}

pub(in crate::track) fn stop_nodes_of(runs: &Runs, one_way: bool) -> [Vec<u32>; 2] {
    let is_loop = exact_closed(&runs[0]);
    let r0: Vec<u32> = runs[0].iter().map(|s| s.node).collect();
    let r1 = if is_loop && one_way {
        vec![]
    } else if is_loop && runs[1].is_empty() {
        r0.iter().rev().copied().collect()
    } else {
        runs[1].iter().map(|s| s.node).collect()
    };
    [r0, r1]
}

/// One step of a round trip that relies on unbuilt track (`Network::for_each_past_step`); places are `(run, index)`.
#[derive(Clone, Copy, Debug)]
pub enum PastStep {
    /// The stub move from one entry into the next, across the runs' join where the two runs or indices say so.
    Stub { from: (usize, usize), to: (usize, usize) },
    /// The shunt whose first in-leg is this entry.
    Shunt { at: (usize, usize) },
}

/// The track a line's search sees: its `View`, and the unbuilt crossovers that count as built for this line alone.
/// They come in two lists so an edit can lend the ones it is laying beside the line's own.
#[derive(Clone, Copy)]
pub struct LineView<'a> {
    pub view: View,
    pub own: [&'a [u32]; 2],
}

impl From<View> for LineView<'_> {
    fn from(view: View) -> Self {
        LineView { view, own: [&[], &[]] }
    }
}

/// What an edit to a line's stops must know of the line as it was (`Network::edit_from`). Read before anything is
/// sketched: the edited line often has no path yet, so it no longer says whether it was running.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EditFrom {
    pub running: bool,
    /// The unbuilt crossovers it runs over. The game builds them when the player leaves Edit stops, so they keep it
    /// neither from running nor from being routed on built track.
    pub own: Vec<u32>,
    /// The stations its trains turned back at, which keep the platforms they have there. None where no edit asks.
    pub turned: Option<Vec<u32>>,
}

impl EditFrom {
    /// Whether the edit made the line turn back at `end`, a run's last stop, whose platform the game may choose.
    pub(in crate::track) fn gave_end(&self, end: &RunStop) -> bool {
        !end.is_pinned() && end.lit == 0 && self.turned.as_ref().is_some_and(|was| !was.contains(&end.serves))
    }

    /// The track the line edited into `d` is routed on: built track first while it was running, unless the player set
    /// something not built yet or no one joined part of the built track holds all its stops and waypoints, which leaves
    /// no built way to look for.
    pub fn see(&self, net: &Network, d: &LineData) -> LineView<'_> {
        self.see_stops(net, d.circuit.runs(), &d.stops, &d.circuit)
    }

    /// `see` for the parts of a line the player sets, the waypoints from `vias`; `stops` counts where `runs` names none yet.
    pub fn see_stops(&self, net: &Network, runs: &Runs, stops: &[u32], vias: &Circuit) -> LineView<'_> {
        LineView { view: View::of_built(self.running && net.picks_built(runs, stops, vias, &self.own)), own: [&self.own, &[]] }
    }
}

/// A line's cycle to search, owned (`CycleRuns` borrows it).
#[derive(Clone, PartialEq)]
pub struct CycleInput {
    pub runs: [Vec<u32>; 2],
    vias: [Vec<(usize, HopVia)>; 2],
    exact: [Vec<RunStop>; 2],
    one_way: bool,
    lap: LapMode,
    no_partway: bool,
    is_exact: bool,
    tram: bool,
    motion: Motion,
    line: u32,
    turn_s: TurnCosts,
    view: View,
    own: Vec<u32>,
}

impl CycleInput {
    /// The line id this cycle search belongs to.
    pub fn line_id(&self) -> u32 {
        self.line
    }

    /// Line `id` running `d`: each run's stops as its runs name them. Bus and ferry lines have no cycle.
    pub fn of<'v>(net: &Network, id: u32, d: &LineData, view: impl Into<LineView<'v>>) -> Option<CycleInput> {
        let LineView { view, own } = view.into();
        if d.bus.is_some() || d.ferry.is_some() || d.circuit.runs()[0].len() < 2 {
            return None;
        }
        let is_loop = exact_closed(&d.circuit.runs()[0]);
        let mode = match if is_loop { d.loop_kind } else { LoopKind::None } {
            LoopKind::Balloon => LapMode::Balloon,
            LoopKind::Circle => LapMode::Circle,
            LoopKind::None => LapMode::Either,
        };
        let one_way = line_runs_once(d);
        let [r0, r1] = run_stop_nodes(d);
        let no_partway = if d.exact && is_loop && !d.path.is_empty() && net.gone_entry([&d.path, &[]]).is_none() {
            let hand_kind = if d.loop_kind != LoopKind::None {
                d.loop_kind
            } else if net.line_ok(id) && net.line_kind[id as usize] != LoopKind::None {
                net.line_kind[id as usize]
            } else {
                LoopKind::None
            };
            hand_kind != LoopKind::None && net.partway(&[&d.path], usize::from(hand_kind == LoopKind::Balloon)) == 0
        } else {
            false
        };
        let ex1 = if one_way || (is_loop && d.circuit.runs()[1].is_empty()) {
            vec![]
        } else if r1.len() < 2 {
            return None;
        } else {
            if !is_loop && (r0.last() != r1.first() || r0.first() != r1.last()) {
                return None;
            }
            d.circuit.runs()[1].clone()
        };
        let runs = [r0, r1];
        let vias = [0, 1].map(|r| net.cycle_vias(&runs[r], &d.circuit, r));
        let tram = net.stops_tram(&runs[0]) || net.stops_tram(&runs[1]) || net.path_tram(&d.path);
        let exact = [d.circuit.runs()[0].clone(), ex1];
        // (an edit not laid yet can still list in `d.stops` those it had before)
        let stops = d.stations(&exact);
        Some(CycleInput {
            vias,
            exact,
            one_way,
            lap: mode,
            no_partway,
            is_exact: d.exact,
            tram,
            motion: net.run_type([&stops, &[]], d.pick).spec().motion(),
            line: id,
            turn_s: net.stands(id, d, &stops).into(),
            runs,
            view,
            own: own.concat(),
        })
    }

    /// `of`, with runs filled from `d.stops` where `d` names none yet (an edit sent as stops alone).
    pub fn filled<'v>(net: &Network, id: u32, d: &LineData, view: impl Into<LineView<'v>>) -> Option<CycleInput> {
        if !d.circuit.runs()[0].is_empty() || d.stops.len() < 2 {
            return Self::of(net, id, d, view);
        }
        let view = view.into();
        let mut d = d.clone();
        d.circuit.set_runs(net, crate::track::runs::autofill(net, d.circuit.runs(), &d.stops, d.one_way, crate::track::runs::PathHint::Search(view)));
        Self::of(net, id, &d, view)
    }

    /// Live line `l` as it stands.
    pub fn line<'v>(net: &Network, l: u32, view: impl Into<LineView<'v>>) -> Option<CycleInput> {
        Self::of(net, l, &net.line_data(l)?, view)
    }

    /// Where live line `l`'s cycle search reaches on existing track.
    pub fn reach(net: &Network, l: u32, view: View) -> Option<Reach> {
        let inp = Self::line(net, l, view)?;
        net.route_reach(&inp.runs())
    }

    pub fn runs(&self) -> CycleRuns<'_> {
        CycleRuns {
            runs: [&self.runs[0], &self.runs[1]],
            vias: [&self.vias[0], &self.vias[1]],
            one_way: self.one_way,
            tram: self.tram,
            motion: self.motion,
            line: Some(self.line),
            turn_s: self.turn_s,
            exact: [&self.exact[0], &self.exact[1]],
            lap: self.lap,
            no_partway: self.no_partway,
            is_exact: self.is_exact,
            view: self.view,
            own: [&self.own, &[]],
        }
    }

    /// Settle routed runs `[r0, r1]` onto `d` (loop kind for an unset closing lap, any cleared first exact stop,
    /// Auto stops, `d.path` and views) and build the stored return when run 1 is non-empty and the runs join
    /// (`runs_gap` None). The ends stay as searched: a trial's price is the search's, with its wait at each end.
    pub(crate) fn settle_runs(net: &Network, d: &mut LineData, mut runs: [Vec<PathEntry>; 2]) -> Option<RoutedBack> {
        let is_loop = exact_closed(&d.circuit.runs()[0]);
        if is_loop && d.loop_kind == LoopKind::None && !runs[0].is_empty() && net.cycle_gap(&[&runs[0]]).is_none() {
            d.path = runs[0].clone();
            d.back = Some(RoutedBack { path: runs[1].clone() });
            d.sync_stops(net);
            if let Some((stops, path)) = net.branch_end(d) {
                if d.circuit.runs()[0].len() == stops.len() && d.circuit.runs()[0].len() >= 3 {
                    if let Some(i) = d.circuit.runs()[0][..d.circuit.runs()[0].len() - 1].iter().position(|s| s.serves == stops[0]) {
                        let n = d.circuit.runs()[0].len();
                        let mut rot: Vec<RunStop> = d.circuit.runs()[0][i..n - 1].iter().chain(&d.circuit.runs()[0][..i]).copied().collect();
                        rot.push(d.circuit.runs()[0][i]);
                        d.circuit.update_runs(net, |runs| runs[0] = rot);
                    }
                }
                runs[0] = path;
                d.loop_kind = LoopKind::Balloon;
            } else {
                let nodes: Vec<u32> = d.circuit.runs()[0].iter().map(|s| s.node).collect();
                d.loop_kind = net.lap_kind(&nodes, &runs[0]);
            }
        }
        let balloon = is_loop && d.balloon();
        d.circuit.settle_auto(net, &runs, balloon, d.exact);
        let [r0, r1] = runs;
        // Both runs' paths are on the line before its order is worked out, so the waypoints of both move with it.
        d.path = r0;
        d.back = Some(RoutedBack { path: r1 });
        d.sync_stops(net);
        d.back.take().filter(|b| !b.path.is_empty() && net.runs_gap(is_loop, [&d.path, &b.path]).is_none())
    }

    /// Line `l`'s runs as `d` names them, routed as its cheapest cycle on existing track (`route_cycle`); writes nothing.
    /// For an exact loop with a no-partway handed lap (E10), searches bounded first and falls back to the kind alone.
    pub fn route<'v>(net: &Network, l: u32, d: &LineData, view: impl Into<LineView<'v>>) -> Option<[Vec<PathEntry>; 2]> {
        Self::route_under(net, l, d, view, f64::INFINITY).0.map(|cy| cy.runs)
    }

    pub(crate) fn route_under<'v>(net: &Network, l: u32, d: &LineData, view: impl Into<LineView<'v>>, limit: f64) -> (Option<Cycle>, bool, Option<(CycleInput, Option<Cycle>)>) {
        let mut cut = false;
        let (cycle, searched) = Self::route_with(net, l, d, view.into(), None, limit, &mut cut);
        (cycle, cut, searched)
    }

    // Some(None) means the first search already failed. Only the relaxed lap still needs searching.
    fn route_with(
        net: &Network,
        l: u32,
        d: &LineData,
        view: LineView,
        first: Option<Option<Cycle>>,
        limit: f64,
        cut: &mut bool,
    ) -> (Option<Cycle>, Option<(CycleInput, Option<Cycle>)>) {
        let Some(mut inp) = Self::of(net, l, d, view) else {
            return (None, None);
        };
        // Only a proven failure permits relaxing the handed lap.
        if inp.no_partway {
            let cy = first.unwrap_or_else(|| net.route_cycle(&inp.runs()));
            if let Some(cy) = cy {
                return (Some(cy.clone()), Some((inp, Some(cy))));
            }
            let strict = inp.clone();
            inp.no_partway = false;
            let cr = inp.runs();
            let cy;
            (cy, *cut) = net.route_cycle_bounded(&cr, cr.search_ub(limit).next_up());
            return (cy, Some((strict, None)));
        } else if let Some(cy) = first {
            return (cy.clone(), Some((inp, cy)));
        }
        let cr = inp.runs();
        let cy;
        (cy, *cut) = net.route_cycle_bounded(&cr, cr.search_ub(limit).next_up());
        let searched = (!*cut).then(|| (inp, cy.clone()));
        (cy, searched)
    }

    /// Line `l` running `d` as its cheapest cycle on existing track: `d` written by `apply_runs` (with `d.back` set;
    /// empty lap 1 is stored as None for a loop, L7). Returns false (leaving `d` as it was) where no such cycle closes.
    pub fn on_track<'v>(net: &Network, l: u32, d: &mut LineData, view: impl Into<LineView<'v>>) -> bool {
        Self::on_track_with(net, l, d, view.into(), None)
    }

    pub(crate) fn on_track_with(net: &Network, l: u32, d: &mut LineData, view: LineView, first: Option<Option<Cycle>>) -> bool {
        Self::route_with(net, l, d, view, first, f64::INFINITY, &mut false).0.is_some_and(|cy| Self::put_on(net, d, cy.runs))
    }

    /// `on_track` with its cycle found (`route`).
    pub(crate) fn put_on(net: &Network, d: &mut LineData, runs: [Vec<PathEntry>; 2]) -> bool {
        let is_loop = exact_closed(&d.circuit.runs()[0]);
        if runs[0].is_empty() || !is_loop && (runs[1].is_empty() || net.runs_gap(false, [&runs[0], &runs[1]]).is_some()) {
            return false;
        }
        d.back = Self::apply_runs(net, d, runs);
        true
    }

    /// This input with each waypoint on the half its piece's cut left it on, for the splits in `ops` made since it was read.
    pub fn past_splits(&self, ops: &[crate::track::world::Op]) -> std::borrow::Cow<'_, CycleInput> {
        let mut out = std::borrow::Cow::Borrowed(self);
        for op in ops {
            let crate::track::world::Op::Split { edge, s, new_edge, .. } = *op else { continue };
            for (r, k) in (0..2).flat_map(|r| (0..self.vias[r].len()).map(move |k| (r, k))) {
                let (piece, key, dm) = out.vias[r][k].1;
                let past = dm as f64 - s * 10.0;
                if piece == edge && past >= 0.0 {
                    out.to_mut().vias[r][k].1 = (new_edge, key, past.round() as u32);
                }
            }
        }
        out
    }

    /// Without the line's Auto platform preferences (a waypoint edit, whose own picks may be what it moves off).
    pub fn without_plats(mut self) -> CycleInput {
        for run in &mut self.exact {
            for s in run {
                if !s.is_pinned() {
                    s.put(s.node, crate::track::runs::EXACT_ONLY, None);
                }
            }
        }
        self
    }
}

/// What reversing costs a cycle, s: every change of ends costs what the train stands for it in the sim — the line's
/// turnaround (`terminus_s`), which at a stop replaces the dwell the train would stand anyway.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TurnCosts {
    /// At the end of a run or any bare end: the line's turnaround (`Network::stands`).
    pub terminus_s: f64,
    /// The line's dwell at a stop: reversing partway at a stop replaces it (`change_ends(true)`).
    pub dwell_s: f64,
}

impl From<(f32, f32)> for TurnCosts {
    /// `Network::stands`: the dwell, then the turnaround.
    fn from((dwell, turn): (f32, f32)) -> TurnCosts {
        TurnCosts { terminus_s: turn as f64, dwell_s: dwell as f64 }
    }
}

impl TurnCosts {
    pub fn line(net: &Network, l: u32) -> TurnCosts {
        net.line_stand_s(l).into()
    }

    /// Marginal cost of a change of ends: `terminus_s` at a bare end, or `(terminus_s - dwell_s).max(0.0)` at a stop
    /// where the train would stand its dwell anyway (clamped non-negative so A* stays admissible).
    pub fn change_ends(&self, at_stop: bool) -> f64 {
        if at_stop { (self.terminus_s - self.dwell_s).max(0.0) } else { self.terminus_s }
    }

    fn of(&self, turn: Turn) -> f64 {
        match turn {
            Turn::RunEnd | Turn::Lent => 0.0,
            Turn::AtStop => self.change_ends(true),
            Turn::Bare => self.change_ends(false),
        }
    }
}

/// A line's cycle to search: each run's stops in its own order, and the waypoints of each run with the index of the
/// stop before each. A circle's runs each end at their first stop; a one-way circle has no run 1 (`one_way`).
/// A train stops where a platform serves its track from the side it arrives on; each run's stop (`exact`, by stop
/// index) names the side and platform it must stop at (Pinned) or stops at now (Auto).
pub struct CycleRuns<'a> {
    pub runs: [&'a [u32]; 2],
    pub vias: [&'a [(usize, HopVia)]; 2],
    pub one_way: bool,
    pub tram: bool,
    pub motion: Motion,
    pub line: Option<u32>,
    pub turn_s: TurnCosts,
    pub exact: [&'a [RunStop]; 2],
    /// How a loop line's laps may run (open lines ignore it).
    pub lap: LapMode,
    /// Exact loop line (E10): keep no partway reversals when its handed lap had none.
    pub no_partway: bool,
    /// The player picks every platform (`LineData::exact`): its trains don't stand again at a run's first stop.
    pub is_exact: bool,
    pub view: View,
    /// `LineView::own`.
    pub own: [&'a [u32]; 2],
}

fn append_layers(net: &Network, c: &CycleRuns, r: usize, prefs: bool, layers: &mut Vec<Layer>) {
    for (i, stand) in run_stands(c, r).into_iter().enumerate().skip(1) {
        layers.extend(hop_targets(net, c.vias[r], i - 1).map(Layer::Via));
        let at = c.exact[r].get(i).filter(|rs| rs.node == stand.node);
        let stand = at.map_or(stand, RunStop::lit_stand);
        let pref = at.filter(|rs| prefs && !rs.picked() && rs.side < 2).map(|rs| (rs.side, rs.place));
        layers.push(Layer::Stop { stand, pref });
    }
}

impl CycleRuns<'_> {
    /// Real round-trip seconds for a cycle of `kind` priced by `cycle_cost`/`Cycle::cost_s` (`cost_s`):
    /// adds `turn_s.dwell_s` for every non-end stop visit, which `cycle_cost` omits (and `change_ends(true)`
    /// subtracts on a partway reversal at a stop). Used when comparing cycles of different `LoopKind` or stop counts.
    pub fn real_cost_s(&self, cost_s: f64, kind: LoopKind) -> f64 {
        let end_stops = if kind == LoopKind::Circle { 1 } else { 2 };
        let dwells: usize = self.runs.iter().map(|r| r.len().saturating_sub(end_stops)).sum();
        cost_s + dwells as f64 * self.turn_s.dwell_s
    }

    fn line_view(&self) -> LineView<'_> {
        LineView { view: self.view, own: self.own }
    }

    fn is_loop(&self) -> bool {
        self.one_way || stops_closed(self.runs[0])
    }
}

/// The trips searched one at a time for `c`, and the ways to make them, as circles or not: an open line's whole round
/// trip, or each lap of a loop line, all its laps one way.
fn trips<'a>(c: &CycleRuns<'a>) -> (Vec<CycleRuns<'a>>, &'static [bool]) {
    if !c.is_loop() {
        return (vec![CycleRuns { ..*c }], &[false]);
    }
    let kinds: &[bool] = match c.lap {
        LapMode::Circle => &[true],
        LapMode::Balloon => &[false],
        LapMode::Either => &[true, false],
    };
    let lap = |r: usize| CycleRuns { runs: [c.runs[r], &[]], vias: [c.vias[r], &[]], exact: [c.exact[r], &[]], one_way: true, ..*c };
    ((0..if c.one_way { 1 } else { 2 }).map(lap).collect(), kinds)
}

/// Which kind of lap a loop line's search may return (`Network::lap_kind` says which a lap is).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LapMode {
    #[default]
    Circle,
    Balloon,
    /// Of a circle lap and a balloon lap, the cheaper in real seconds: circle `cost_s + dwell_s` (it stands its dwell
    /// at stop 0) against balloon `cost_s` (its turnaround included), tie to the circle (T-6026).
    Either,
}

/// Outcome of probing how far a line's cycle search reaches on existing track.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reach {
    Closes,
    /// `stop` and `next` both index into `CycleRuns::runs[run]`; `next == stop` when `turn`.
    Fails {
        run: usize,
        stop: usize,
        next: usize,
        turn: bool,
    },
}

/// Route ranking key: a route without a `past` step (through an unbuilt station/crossover) always beats one with one;
/// ties break by cost in seconds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RouteCost {
    pub past: bool,
    pub secs: f64,
}

impl RouteCost {
    pub const INF: Self = Self { past: true, secs: f64::INFINITY };

    pub const fn new(past: bool, secs: f64) -> Self {
        Self { past, secs }
    }

    /// Whether `self` beats `other` (non-past always beats past; same `past` compares seconds with margin `eps`).
    pub fn better_than(self, other: Self, eps: f64) -> bool {
        (!self.past && other.past) || (self.past == other.past && self.secs < other.secs - eps)
    }

    /// Strict `(past, secs)` order.
    pub fn lt(self, other: Self) -> bool {
        (self.past, self.secs) < (other.past, other.secs)
    }

    // (inline, as `add`: the stop-order search calls both in its innermost loop, and the compiler stopped folding them in)
    #[inline]
    pub fn min(self, other: Self) -> Self {
        if other.lt(self) { other } else { self }
    }

    /// Upper bound in seconds for a search: a `past` bound cannot prune a search because any non-past route beats it.
    pub fn search_limit(self) -> f64 {
        if self.past { f64::INFINITY } else { self.secs }
    }

    /// Whether a trip found under a limit of `limit` s may hide a slower one that goes before it: it waits on something
    /// unbuilt (`past`), and the search saw nothing over the limit. One under `near_limit` is then searched for without it.
    pub fn may_hide(past: bool, limit: f64) -> bool {
        past && limit.is_finite()
    }

    pub fn is_finite(self) -> bool {
        self.secs.is_finite()
    }

    pub fn key(self) -> (bool, u64) {
        (self.past, self.secs.to_bits())
    }
}

impl std::ops::Add for RouteCost {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self { past: self.past || rhs.past, secs: self.secs + rhs.secs }
    }
}

/// The cheapest cycle on existing track: each run's path and its true cost.
#[derive(Clone, Debug, PartialEq)]
pub struct Cycle {
    pub runs: [Vec<PathEntry>; 2],
    pub cost_s: f64,
    pub past: bool,
    #[cfg(test)]
    pub(crate) entries: [Vec<u32>; 2],
}

impl Cycle {
    pub const fn rank(&self) -> RouteCost {
        RouteCost::new(self.past, self.cost_s)
    }
}

/// Tie window (s) when comparing two round-trip costs in `quicker`.
const QUICKER_TIE_S: f64 = 0.001;

/// Whether candidate `a` beats `b` when comparing automatic round-trip choices: quicker by more than
/// 0.001 s wins, and fewer reversals only break a tie (reversal turnaround time is already in `cost_s`).
pub fn quicker(a: (f64, usize), b: (f64, usize)) -> bool {
    let d = b.0 - a.0;
    d > QUICKER_TIE_S || (d.abs() <= QUICKER_TIE_S && a.1 < b.1)
}

/// Tiny non-negative tie-break penalty (s) when an `Auto` stop moves off its current `(side, place)`:
/// smaller than any real path-cost difference, and non-negative so A*'s heuristic stays admissible.
const AUTO_MOVE_TIE_S: f64 = 0.05;
const UNAIMED_S: f64 = 1.5;
/// `UNAIMED_S` for a platform others run through, where crossovers may be laid (T-7404): only between equal plans, so
/// all of a line's stops together stay well under a second. A stop with no platform yet still leans in full, which
/// keeps a first line on the running side's tracks.
const RUN_THROUGH_LAYING_S: f64 = 0.002;
const STAND_IN_TIE_S: f64 = 0.01;
/// A turnout's branch side is slower, though a piece has one running time.
const BEND_TIE_S: f64 = 1e-8;

impl CycleRuns<'_> {
    fn slot_ties(&self) -> f64 {
        let stops = self.runs[0].len() + self.runs[1].len();
        stops as f64 * (UNAIMED_S + AUTO_MOVE_TIE_S + STAND_IN_TIE_S)
    }

    /// The search bound that keeps every trip able to tie one of `limit` real seconds.
    pub(crate) fn search_ub(&self, limit: f64) -> f64 {
        limit + self.slot_ties() + 2.0 * QUICKER_TIE_S
    }

    #[cfg(test)]
    pub(crate) fn assert_visits(&self, net: &Network, paths: [&[PathEntry]; 2], entries: &[Vec<u32>; 2], slot: Option<usize>) {
        for r in 0..2 {
            let visits = run_visits(net, self, r, paths[r]);
            assert_eq!(entries[r], visits.entries().collect::<Vec<_>>(),
                "line {:?}, run {r}, slot {slot:?}, router vs walk {visits:?}", self.line);
        }
    }

    #[cfg(test)]
    pub(crate) fn assert_price(&self, router: f64, stored: f64, slot: Option<usize>) {
        let ties = self.slot_ties();
        // The search adds entry and turn times in a different order from the finished path.
        assert!((-1e-9..=ties).contains(&(router - stored)),
            "line {:?}, slot {slot:?}, router {router}, stored {stored}, ties {ties}, stops {:?}", self.line, self.runs);
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Layer {
    /// A stop: target `node`, optional stand-in `serves` (for Auto stand-ins), the side and platforms it is held to if
    /// Pinned or with a list, and soft preferred `(side, place)` where that leaves a choice.
    Stop {
        stand: Stand,
        pref: Option<(u8, Option<u8>)>,
    },
    Via(HopVia),
}

/// Different starts at the same entry still need different closing moves. `bare` is the way back out of the last turn on
/// the same track after a waypoint of its hop, which may be stored as a shunt that turns short of the waypoint: only the
/// finished route tells (`passes_vias`), so until then it never pushes out a dearer way that does pass it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct State {
    start: usize,
    p: PathEntry,
    k: u16,
    lend: TurnState,
    bare: Option<PathEntry>,
}

/// What a train has run since it last stood, m and s at line speed; `turned` where it stood there to reverse away from
/// a stop.
#[derive(Clone, Copy, Default)]
struct Leg {
    m: f64,
    s: f64,
    turned: bool,
}

impl Leg {
    fn run(&mut self, (m, s): (f64, f64)) {
        self.m += m;
        self.s += s;
    }

    /// The train stands here between two of its stops, to reverse (`turns`) or at its first stop's platform again: what
    /// starting and braking cost it since it last stood, and its dwell, which a reversal's own price holds. Its middle
    /// stands half a shunt short of where it reverses, at most half the leg (`build_run`).
    fn stand(&mut self, turns: bool, shunt_m: f64, c: &CycleRuns) -> f64 {
        let short = f64::from(u8::from(self.turned) + u8::from(turns)) * shunt_m.min(self.m) / 2.0;
        let lost = crate::track::profile::stand_loss(self.m, self.s, short, c.motion);
        *self = Leg { turned: turns, ..Leg::default() };
        lost + if turns { 0.0 } else { c.turn_s.dwell_s }
    }
}

/// A state reached at `cost` from label `prev`, over candidate `cand` (and its `laying_s`) where the step crossed one; `shunt` where the
/// step reversed in a shunt (`shunt.rs`), its entry the way back out of it. `home` is its run's first stop
/// (`home_side`) while its train would stand there again. `charged` is what of `cost` new crossovers are charged.
struct Label {
    cost: f64,
    charged: f64,
    past: bool,
    st: State,
    prev: Option<usize>,
    cand: Option<(Candidate, f64)>,
    lays: bool,
    shunt: bool,
    leg: Leg,
    home: Option<(u32, u8)>,
}

/// How a step leaves the node its state arrives at.
#[derive(Clone, Copy, PartialEq)]
enum Leaves {
    /// It changes tracks before the node.
    Short,
    Through,
    /// It reverses at the node.
    Back,
    /// It runs through the node, reverses, and comes back to it: m and s each way.
    Beyond(f64, f64),
}

/// A step onto entry `q`: `run_s` seconds running onto and over it, and `extra_s` standing, turning and tie-breaks.
struct Onward {
    q: PathEntry,
    leaves: Leaves,
    run_s: f64,
    extra_s: f64,
    cand: Option<Candidate>,
    past: bool,
}

/// One search's best closed cycle: its true cost, the path with each entry's state (a shunt's in leg put back before
/// its way back), and the candidates it lays.
struct Found {
    cost: f64,
    past: bool,
    path: Vec<State>,
    laid: Vec<Candidate>,
}

/// A queued label: whether it took a `past` step, its cost plus the lower bound for the rest of the cycle, tie-breaks, and its index.
struct Heap(bool, f64, u64, u16, usize);
impl PartialEq for Heap {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o) == Ordering::Equal
    }
}
impl Eq for Heap {}
impl PartialOrd for Heap {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Heap {
    fn cmp(&self, o: &Self) -> Ordering {
        o.0.cmp(&self.0).then_with(|| o.1.total_cmp(&self.1)).then(o.2.cmp(&self.2)).then(o.3.cmp(&self.3)).then(o.4.cmp(&self.4))
    }
}

type Part<T> = Option<Box<[T]>>;

#[derive(Default)]
struct Successors {
    steps: StepCache,
    candidates: [Part<CandStep>; 2],
    joins: Part<(PathEntry, f64, Candidate)>,
}

/// How many states a search looks at before it asks whether there is a way at all (`broken_hop`). It decides when that is
/// asked, never the answer.
const NO_WAY_AT: usize = 20_000;

/// An entry, whether a shunt was just run to it, and whether the train stands at the stop there.
type At = (PathEntry, bool, bool);

/// One route_cycle call's fixed inputs.
struct Pass<'a> {
    net: &'a Network,
    c: &'a CycleRuns<'a>,
    layers: Vec<Layer>,
    /// For each layer, the first layer of its hop (`hop_start[k] < k` iff `k` is after a `Layer::Via` in its hop).
    hop_start: Vec<usize>,
    /// The layer of run 0's last stop.
    k0: usize,
    /// The first stop's layer: below it the train has not stopped since leaving stop 0.
    first_stop: usize,
    /// The first layer past the last stop but one: from it on the train runs to stop 0 (the stretch closing the cycle).
    last_stretch: usize,
    /// A circle lap: it has no run end, and reverses on the stretches touching stop 0 only at a stop.
    circle: bool,
    /// The track directions a loop's lap 1 may not run (`mirror_of`, L6).
    mirror: Vec<LapBan>,
    /// Lap 0's crossovers, when this is lap 1: laid already, so crossing them costs nothing more.
    fixed: Vec<Candidate>,
    /// Each waypoint shares its stretch's eligible lenders.
    lends: Vec<u8>,
    aims: Vec<HopAim>,
    plats: HashMap<u32, Rc<PlatUses>>,
    /// What an Auto stop at a platform more lines run through than another costs this search, s.
    run_through_s: f64,
    /// How far in a shunt reverses (`Network::shunt_m`).
    shunt_m: f64,
    /// Each piece's corridor length, m (`corridor_run`), asked once.
    room: RefCell<HashMap<u32, f64>>,
    /// Each `(piece, w0_bits, w1_bits, lo_slot, hi_slot)`'s tight crossover room, m (`xo_room`), asked once.
    xo_room: RefCell<HashMap<(u32, u64, u64, usize, usize), f64>>,
    /// Whether each turn `(station, piece, dir, slot_in, slot_out, facing)` has a spot (`turn_has_spot`), asked once.
    turn_spot: RefCell<HashMap<(u32, u32, u32, usize, usize, bool), bool>>,
    /// The turns the last `search` rests on (`turns_on`), for `with_cands` to ask about.
    turns: Vec<CandTurn>,
    /// Each `(node, piece end there, slots)`'s room for a crossover ending at the node, m (`join_room`), asked once.
    join_room: RefCell<HashMap<(u32, u32, [usize; 2]), f64>>,
    successors: RefCell<HashMap<PathEntry, Successors>>,
    /// The most labels one `search` may hold (`CYCLE_SETTLE_MAX`), and how many the last one held.
    cap: usize,
    labelled: usize,
    settled: usize,
    /// How many layers can be served before the way breaks off, as far as the last `search` got to know.
    reached: usize,
    cut: bool,
    /// Whether a search of this pass could go otherwise without `View::built_only`: it came to blueprint, or a stop's
    /// own platforms are priced by it.
    met_blueprint: bool,
    /// Mirrors `Candidates::any_room` so `cands` caching (`build_cands` with defaults) sees it.
    any_room: bool,
}

impl<'a> Pass<'a> {
    fn run(&self, layer: usize) -> usize {
        usize::from(layer > self.k0)
    }

    /// `prefs`: an Auto stop leans to the platform it has; off where crossovers may be laid, so none is laid just to
    /// keep it, or to keep off a platform others run through (`RUN_THROUGH_LAYING_S`). `c` is an open line's two runs,
    /// or one lap of a loop line (`one_way`), searched as a circle lap (`circle`) or as a balloon lap. Its shunts
    /// reverse `shunt_m` in.
    #[allow(clippy::too_many_arguments)]
    fn new(net: &'a Network, c: &'a CycleRuns<'a>, cap: usize, shunt_m: f64, prefs: bool, any_room: bool, circle: bool, mirror: &[LapBan], fixed: &[Candidate], bounds: &mut HopBounds) -> Option<Pass<'a>> {
        let Trip { layers, k0, lends, aims, .. } = Trip::new(net, c, prefs, circle, bounds)?;
        let plats = bounds.plats_of(net, &layers);
        let first_stop = layers.iter().position(|l| matches!(l, Layer::Stop { .. }))?;
        let last_stretch = layers.iter().enumerate().rev().filter(|(_, l)| matches!(l, Layer::Stop { .. })).nth(1).map_or(0, |(k, _)| k + 1);
        let mut from = 0;
        let hop_start = (0..layers.len()).map(|k| {
            let hop0 = from;
            if matches!(layers[k], Layer::Stop { .. }) {
                from = k + 1;
            }
            hop0
        }).collect();
        // (the last layer is the first stop)
        let met_blueprint = layers.iter().any(|l| {
            matches!(l, Layer::Stop { stand, .. } if [stand.node, stand.serves].into_iter().any(|n| !net.station_built(n) || net.has_blueprint_platforms(n)))
        });
        Some(Pass {
            met_blueprint,
            layers,
            hop_start,
            k0,
            first_stop,
            last_stretch,
            circle,
            mirror: mirror.to_vec(),
            fixed: fixed.to_vec(),
            lends,
            aims,
            plats,
            run_through_s: if prefs { UNAIMED_S } else { RUN_THROUGH_LAYING_S },
            cap,
            any_room,
            ..Pass::bare(net, c, shunt_m)
        })
    }

    /// The layer a train is in once it has run `path` on from entry `from`, in layer `k` before.
    fn past_vias(&self, path: &[PathEntry], from: usize, mut k: usize) -> usize {
        for i in from..path.len() {
            while let Some(&Layer::Via(via)) = self.layers.get(k) {
                if !self.net.via_hits(via, self.shunt_m, self.c.runs[self.run(k)], path, i) {
                    break;
                }
                k += 1;
            }
        }
        k
    }

    /// The legs of the shunt of run `run` whose way back out of its switch is `back`, through any joints and switches on
    /// the way: `[h_0, .., h_{m-1}, back_{m-1}, .., back_0]`.
    fn shunt_path(&self, back: PathEntry, run: usize) -> Option<Vec<PathEntry>> {
        let h0 = self.net.shunt_back(back)?;
        let (mut legs, _) = self.net.shunt_walk(h0, self.shunt_m, self.c.runs[run], |p| self.barred(p))?;
        for i in (0..legs.len()).rev() {
            legs.push(self.net.shunt_back(legs[i])?);
        }
        Some(legs)
    }

    /// The states of the route ending at label `i`, a shunt's legs put in.
    fn route_to(&self, labels: &[Label], i: usize) -> Option<Vec<State>> {
        let mut path = vec![];
        for Label { st, shunt, .. } in std::iter::successors(Some(i), |&j| labels[j].prev).map(|j| &labels[j]) {
            if *shunt {
                let legs = self.shunt_path(st.p, self.run(st.k as usize))?;
                path.extend(legs.into_iter().rev().map(|p| State { p, ..*st }));
            } else {
                path.push(*st);
            }
        }
        path.reverse();
        Some(path)
    }

    /// Whether the route ending at label `i` passes its waypoints as its trains run it, now and once its drawn crossovers
    /// are built (`turns_cut`). Running on to a track end and turning short of it in a shunt are stored alike, so a search
    /// can reach a waypoint its trains turn short of.
    fn passes_vias(&self, labels: &[Label], i: usize) -> bool {
        self.c.vias.iter().all(|v| v.is_empty()) || self.route_to(labels, i).is_some_and(|route| {
            (0..if self.c.one_way { 1 } else { 2 }).all(|r| {
                let path: Vec<_> = route.iter().filter(|st| self.run(st.k as usize) == r).map(|st| st.p).collect();
                !serve_walk(self.net, &run_stands(self.c, r), self.c.vias[r], self.shunt_m, &self.net.turns_cut(&path)).served.contains(&false)
            })
        })
    }

    fn far_turn(&self) -> FarTurn<'_> {
        FarTurn { shunt_m: self.shunt_m, tram: self.c.tram, mirror: &self.mirror }
    }

    fn barred(&self, p: PathEntry) -> bool {
        self.far_turn().barred(self.net, p)
    }

    /// Never more than the rest of the round trip costs from `st`.
    fn rest(&self, st: &State) -> f64 {
        let (table, base) = &self.aims[st.k as usize];
        (table.borrow_mut().arriving(self.net, st.p) + base) * AIM_SLACK
    }

    /// Whether the last `search` ran out of memory, and so may have missed a way.
    fn stopped(&self) -> bool {
        self.labelled >= self.cap
    }

    /// Where a train arriving on `st` goes on through its node: every move, and where it may reverse (`turn_s` its
    /// cost) every turn, stub turn and, with candidates on (`with`: whether the turnaround is already stood, and the
    /// candidates), candidate turn. Where it may reverse partway (`shunt` its cost), each shunt past its switch
    /// (`shunt.rs`), as one step to its way back, which its legs beyond the node already run. On the way back,
    /// wrong-way exits and the host track's through move at a planned junction (`shunt_out`) cost 0 extra.
    fn next(&self, parts: &mut Successors, st: PathEntry, turn_s: Option<f64>, with: Option<(bool, &Candidates)>, shunt: Option<(usize, f64)>, from_shunt: bool) -> Vec<Onward> {
        let rules = StepRules {
            may_turn: turn_s.is_some(),
            shunt: shunt.map(|(slot, _)| ShuntRule { slot, shunt_m: self.shunt_m, stops: self.c.runs[slot] }),
            from_shunt,
            far: self.far_turn(),
            view: self.c.line_view(),
        };
        let mut out = Vec::new();
        let mut shunts = Vec::new();
        let stop_node = self.net.path_nodes(st).1;
        let at_own_stop = self.c.runs[0].contains(&stop_node) || self.c.runs[1].contains(&stop_node);
        self.net.train_steps(&mut parts.steps, st, rules, |s| {
            let on = |leaves, run_s, extra_s| Onward { q: s.q, leaves, run_s, extra_s, cand: None, past: s.past };
            match s.kind {
                StepKind::Move { bent } => out.push(on(Leaves::Through, s.time_s, if bent { BEND_TIE_S } else { 0.0 })),
                StepKind::Turn | StepKind::Stub { rev: true, .. } => out.push(on(Leaves::Back, s.time_s, turn_s.unwrap())),
                StepKind::ShuntOut => out.push(on(Leaves::Through, s.time_s, 0.0)),
                StepKind::Stub { slow_s, .. } => {
                    if !(at_own_stop && self.net.stub_past(st, s.q).counts(self.c.view)) {
                        out.push(on(Leaves::Through, s.time_s + slow_s, 0.0));
                    }
                }
                StepKind::Shunt { secs, metres } => shunts.push(on(Leaves::Beyond(metres / 2.0, secs / 2.0), 0.0, shunt.unwrap().1)),
            }
        });
        if let (Some((free, off)), Some(tc)) = (with, turn_s) {
            // The far turn reverses beyond the crossover, clear of the platform.
            out.extend(self.cands(parts, st, true, off).filter_map(|CandStep { q, s, mut cand, time, out_m }| {
                let time = time.filter(|_| !off.has_laid(self.net, st, &cand))?;
                if !cand.past_stop() && !self.turn_fits(st, cand, false, self.asks_ahead(&cand)) {
                    if !self.any_room {
                        return None;
                    }
                    cand.short = true;
                }
                let (leaves, run_s, extra_s) = if cand.past_stop() {
                    (Leaves::Beyond(out_m, s / 2.0), time, self.c.turn_s.of(if free { Turn::RunEnd } else { Turn::Bare }))
                } else {
                    (Leaves::Back, s + time, tc)
                };
                Some(Onward { q, leaves, run_s, extra_s, cand: Some(cand), past: self.net.waits_on(self.c.line_view(), q) })
            }));
        }
        out.extend(shunts);
        out
    }

    /// Whether a train arriving on `st` stops at `layer`, returning its tie-break penalty (s) if so:
    /// Pinned stops require exact `(node, side, place)`; Auto stops accept any serving platform of `node` (or `serves`
    /// for a stand-in) with a tiny penalty for moving off their current `(side, place)`, and lean off a platform more
    /// lines run through than another. Which one fewest stop at counts only where the stop has no platform yet, or
    /// lines would swap as others come and go.
    fn stops(&self, st: PathEntry, layer: Layer) -> Option<f64> {
        let Layer::Stop { stand, pref } = layer else { return None };
        let (arr, side, place) = stand_at(self.net, &stand, st)?;
        let Stand { node, serves, .. } = stand;
        if stand.fixed() {
            return Some(0.0);
        }
        let matches_pref = pref.is_none_or(|(pr_s, pr_pl)| side == pr_s && pr_pl.is_none_or(|pl| place.is_none_or(|x| x == pl)));
        let own_station = serves != node && arr == serves;
        let moves = !matches_pref && !own_station;
        let lean = match self.net.aimed_platform(&self.plats[&arr], arr, side, st, self.c.line) {
            Aim::RunThrough => self.run_through_s,
            Aim::Other if !moves && pref.is_none_or(|p| p.1.is_none()) => UNAIMED_S,
            _ => 0.0,
        };
        let tie = if moves { AUTO_MOVE_TIE_S } else if serves != node && !own_station { STAND_IN_TIE_S } else { 0.0 };
        Some(tie + lean)
    }

    /// Maps a served-layer count (`0..=layers.len()`) to `(run, stop, next, turn)` in `c.runs`.
    /// Every returned index lies inside `c.runs[run]`.
    fn last_stop(&self, served: usize) -> (usize, usize, usize, bool) {
        let mut run = 0;
        let mut stop = 0;
        for (k, layer) in self.layers[..served.min(self.layers.len())].iter().enumerate() {
            if matches!(layer, Layer::Stop { .. }) {
                let r = self.run(k);
                if r != run {
                    run = r;
                    stop = 0;
                }
                stop += 1;
            }
        }
        if run == 0 && stop + 1 == self.c.runs[0].len() {
            if self.c.one_way {
                return (0, 0, 1, false);
            }
            return (1, 0, 0, true);
        }
        let turn = !self.c.one_way && run == 1 && stop + 1 == self.c.runs[1].len();
        let next = if turn { stop } else { stop + 1 };
        (run, stop, next, turn)
    }

    /// Every entry arriving at node `n`.
    fn into_node(&self, n: u32) -> Vec<PathEntry> {
        let net = self.net;
        let mut out = vec![];
        net.undirected_steps(n, |p, _| {
            for t in net.piece_tracks(path_edge(p)) {
                let q = with_field(net.track_entry(t, 1 - path_dir(p)), part_field(p));
                if net.path_nodes(q).1 == n && net.entry_d(q).is_some() {
                    out.push(q);
                }
            }
        });
        out.sort_unstable();
        out.dedup();
        out
    }

    fn stop_layers(&self) -> Vec<usize> {
        (0..self.layers.len()).filter(|&k| matches!(self.layers[k], Layer::Stop { .. })).collect()
    }

    /// The steps of a train on its way to the stop of layer `k`, with every turn a run's end could lend.
    fn hop_steps(&self, parts: &mut Successors, (p, from_shunt, stands): At, k: usize, with: Option<(bool, &Candidates)>) -> Vec<At> {
        let locked = self.circle && (k <= self.first_stop || k >= self.last_stretch);
        let turns = stands || (!locked && (self.net.turn_end(self.net.path_nodes(p).1) || (self.lends[k] != 0 && self.net.turn_point(p))));
        let shunt = (!stands && !locked).then_some((self.run(k), 0.0));
        self.next(parts, p, turns.then_some(0.0), with, shunt, from_shunt)
            .into_iter()
            .map(|x| (x.q, matches!(x.leaves, Leaves::Beyond(..)) && x.cand.is_none(), false))
            .collect()
    }

    /// Proof that no round trip closes: the first layer trains can't be brought to in a way they can go on from, or None
    /// where there may be a way. Works back from the end of the trip, asking which arrivals at each stop can reach an
    /// arrival at the next that can itself go on. Costs, waypoints and the track the trip began on are left out, and every
    /// turn a run's end could lend is allowed, so it can only err towards "may be".
    fn broken_hop(&self, with: Option<&Candidates>) -> Option<usize> {
        let net = self.net;
        let stops = self.stop_layers();
        let last = stops.len() - 1;
        let mut good: Option<HashSet<PathEntry>> = None;
        // (the trip closes on its first stop, so the hop into its last layer is looked at again knowing what leads on)
        for i in (0..=last).rev().chain([last]) {
            let (k, j) = (stops[i], stops[(i + last) % (last + 1)]);
            let (layer, from_layer) = (self.layers[k], self.layers[j]);
            let (Layer::Stop { stand: to, .. }, Layer::Stop { stand, .. }) = (layer, from_layer) else { unreachable!() };
            let ends = end_turns((i > 0).then_some(j), self.k0, self.circle, self.lends[k]);
            let far = |p: PathEntry| distance_to(net, net.path_nodes(p).1, [to.node, to.serves]).to_bits();
            let mut nodes = vec![stand.node, stand.serves];
            nodes.dedup();
            let (stopping, passing): (Vec<_>, Vec<_>) =
                nodes.into_iter().flat_map(|n| self.into_node(n)).partition(|&a| self.stops(a, from_layer).is_some());
            // What was found to lead on, and what not, holds for every arrival at this stop.
            let (mut leads, mut dead): (HashSet<At>, HashSet<At>) = Default::default();
            let mut on = HashSet::new();
            for &a in &stopping {
                let start: At = (a, false, true);
                let mut from: HashMap<At, Option<At>> = HashMap::from([(start, None)]);
                let mut open = BinaryHeap::from([std::cmp::Reverse((far(a), start))]);
                let mut hit = None;
                while let Some(std::cmp::Reverse((_, at))) = open.pop() {
                    let (p, _, stands) = at;
                    if leads.contains(&at) {
                        hit = Some(at);
                        break;
                    }
                    if dead.contains(&at) {
                        continue;
                    }
                    if !stands && self.stops(p, layer).is_some() && good.as_ref().is_none_or(|g| g.contains(&p)) {
                        hit = Some(at);
                        break;
                    }
                    let turn_with = with.filter(|o| stands || ends || !o.not_partway).map(|o| (true, o));
                    let mut successors = self.successors.borrow_mut();
                    let parts = successors.entry(p).or_default();
                    let mut next = self.hop_steps(parts, at, k, turn_with);
                    if let Some(off) = with {
                        next.extend(self.over_cands(parts, p, off).into_iter().map(|q| (q, false, false)));
                        if !stands && !self.circle && !self.into_cands(parts, p, k, off).is_empty() {
                            hit = Some(at);
                            break;
                        }
                    }
                    drop(successors);
                    for to in next {
                        if let std::collections::hash_map::Entry::Vacant(e) = from.entry(to) {
                            e.insert(Some(at));
                            open.push(std::cmp::Reverse((far(to.0), to)));
                        }
                    }
                }
                if hit.is_some() {
                    on.insert(a);
                    leads.extend(std::iter::successors(hit, |at| from[at]));
                } else {
                    dead.extend(from.into_keys());
                }
            }
            if on.is_empty() {
                // (a train that crossed in behind the platform leaves without having arrived on a track that stops)
                let crosses_in = with.filter(|_| !self.circle).is_some_and(|off| passing.iter().any(|&a| {
                    let mut successors = self.successors.borrow_mut();
                    !self.into_cands(successors.entry(a).or_default(), a, j, off).is_empty()
                }));
                if !crosses_in {
                    return Some(if stopping.is_empty() { j } else { k });
                }
            }
            good = (!on.is_empty()).then_some(on);
        }
        None
    }

    /// The cheapest cycle under `ub` s closing onto its own start, with the candidates of `with`, those
    /// `prepaid` free to cross. A first pass, with none prepaid, charges each use of a crossover and `recount` takes the
    /// repeats off, so there `ub` cuts by the time without charges, which no recounted trip goes under.
    fn search(&mut self, starts: &[PathEntry], with: Option<&Candidates>, prepaid: &[Candidate], ub: f64) -> Option<Found> {
        self.settled = 0;
        self.reached = 0;
        let net = self.net;
        let mut labels: Vec<Label> = vec![];
        let mut best_at: HashMap<State, usize> = HashMap::new();
        let mut heap = BinaryHeap::new();
        let cut = std::cell::Cell::new(false);
        let mut met_blueprint = false;
        let too_long = |f: f64, charged: f64| f - if prepaid.is_empty() { charged } else { 0.0 } >= ub;
        let push = |labels: &mut Vec<Label>, heap: &mut BinaryHeap<Heap>, best_at: &mut HashMap<State, usize>, l: Label, f: f64| {
            if too_long(f, l.charged) {
                cut.set(true);
                return;
            }
            if best_at.get(&l.st).is_some_and(|&i| (labels[i].past, labels[i].cost, labels[i].lays) <= (l.past, l.cost, l.lays)) {
                return;
            }
            best_at.insert(l.st, labels.len());
            heap.push(Heap(l.past, f, l.st.p.app_order(), l.st.k, labels.len()));
            labels.push(l);
        };
        // Where a run turns past its first stop, its trains stand there again on the way back (`own_platform_again`).
        let stands_again = !self.circle && !self.c.is_exact;
        for (start, &p) in starts.iter().enumerate().filter(|(_, p)| !self.barred(**p)) {
            let lend = TurnState::open(net, self.c.runs[0][0], !self.circle && net.track_of(p).is_some());
            let st = State { start, p, k: self.past_vias(&[p], 0, 0) as u16, lend, bare: None };
            let cost = net.entry_time(p);
            let past = net.waits_on(self.c.line_view(), p);
            met_blueprint |= past;
            let leg = Leg { m: net.entry_len(p), s: cost, turned: false };
            let home = if stands_again { net.home_side(p) } else { None };
            push(&mut labels, &mut heap, &mut best_at, Label { cost, charged: 0.0, past, st, prev: None, cand: None, lays: false, shunt: false, leg, home }, cost + self.rest(&st));
        }
        let mut best: Option<((bool, f64, bool, usize), usize, Option<(Candidate, f64)>)> = None;
        // The labels a way on from was dropped for how it got there, which `State` doesn't hold.
        let mut dropped: Vec<usize> = vec![];
        while let Some(Heap(hpast, f, _, _, i)) = heap.pop() {
            if self.settled & crate::track::hover::LOOK_MASK == 0 && net.hover.called_off() {
                // (no answer, and not one for want of memory)
                (best, labels, dropped) = (None, vec![], vec![]);
                break;
            }
            let (cost, st, from_shunt) = (labels[i].cost, labels[i].st, labels[i].shunt);
            if best_at[&st] != i {
                continue;
            }
            if best.as_ref().is_some_and(|&((bpast, price, ..), ..)| (hpast, f) > (bpast, price)) {
                break;
            }
            if labels.len() >= self.cap {
                break;
            }
            self.settled += 1;
            #[cfg(test)]
            let ask_at = ASK_AT.get();
            #[cfg(not(test))]
            let ask_at = NO_WAY_AT;
            if self.settled == ask_at && best.is_none() {
                if let Some(k) = self.broken_hop(with) {
                    self.reached = k;
                    break;
                }
            }
            let ku = st.k as usize;
            #[cfg(test)]
            let rest_here = (bound_mode() != Bound::On).then(|| self.rest(&st));
            let stop_tie = self.stops(st.p, self.layers[ku]);
            let at_stop = stop_tie.is_some();
            let stop_past = at_stop && net.waits_on_stop(self.c.view, st.p);
            met_blueprint |= stop_past;
            self.reached = self.reached.max(ku + usize::from(at_stop));
            // (a run's end: the train stands its turnaround there whether it reverses there or further on)
            let end = at_stop && !self.circle && (ku == self.k0 || ku == self.layers.len() - 1);
            let stand = stop_tie.unwrap_or(0.0) + if end { self.c.turn_s.terminus_s } else { 0.0 };
            let run = self.run(ku);
            let n = net.path_nodes(st.p).1;
            let ends = self.lends[ku];
            let first = ku <= self.first_stop;
            let own = st.lend.needs_stop(ends) && self.c.runs[run].contains(&n);
            let passed = st.lend.passed(own);
            let (turn, reversed) = st.lend.reverse(net, st.p, own, false, ends, first);
            // A shunt passes this junction before it reverses off the run's stops.
            let (shunt_turn, shunted) = passed.reverse(net, st.p, false, true, ends, first);
            let close = ku + 1 == self.layers.len();
            let locked = self.circle && (first || ku >= self.last_stretch);
            let end_turn = !self.circle && (ku == self.k0 || close) && st.lend.close(true) == Turn::RunEnd;
            let may_turn = end_turn || !self.c.no_partway;
            let allowed = |turn: Turn| !locked && (!self.c.no_partway || turn.covered());
            let turn_at = if at_stop {
                may_turn.then_some(Turn::at_stop(end))
            } else {
                let point = net.turn_end(n) || (st.lend.can_lend(ends) && net.turn_point(st.p));
                (point && allowed(turn)).then_some(turn)
            };
            let turn_s = turn_at.map(|t| self.c.turn_s.of(t));
            let free = turn_at.is_some_and(Turn::covered);
            let shunt = (!at_stop && allowed(shunt_turn))
                .then_some((run, self.c.turn_s.of(shunt_turn)));
            let mut successors = self.successors.borrow_mut();
            let parts = successors.entry(st.p).or_default();
            let mut steps: Vec<(usize, Onward)> = self
                .next(parts, st.p, turn_s, with.filter(|o| at_stop || free || !o.not_partway).map(|o| (free, o)), shunt, from_shunt)
                .into_iter()
                .map(|x| (ku + usize::from(at_stop), Onward { extra_s: stand + x.extra_s, ..x }))
                .collect();
            let over = |q, leaves, run_s, extra_s, c| Onward { q, leaves, run_s, extra_s, cand: Some(c), past: net.waits_on(self.c.line_view(), q) };
            // (a candidate crossover on `st`'s piece, crossed before it arrives: still in its layer, its entry run already)
            if let Some(off) = with {
                // (not off a stub turn's wrong-way leg: a crossover there is a turnback laid away from any stop)
                if off.mid.allows(path_edge(st.p)) && net.track_of(st.p).is_some() {
                    steps.extend(self.cands(parts, st.p, false, off).map(|x| (ku, over(x.q, Leaves::Short, x.s, 0.0, x.cand))));
                    // (one ending at the node ahead leads on through it; never a stop's node, `join_room`)
                    if matches!(off.mid, MidPieces::Anywhere) {
                        steps.extend(self.join_cands(parts, st.p, off).map(|(q, s, c)| (ku, over(q, Leaves::Through, s, 0.0, c))));
                    }
                }
                // (an entry crossing behind a stop's platform to turn into it reverses there)
                if !at_stop && !self.circle && may_turn {
                    steps.extend(self.into_cands(parts, st.p, ku, off).into_iter().map(|(q, s, c)| (ku + 1, over(q, Leaves::Back, net.entry_time(q), s, c))));
                }
            }
            drop(successors);
            let hop0 = self.hop_start[ku];
            for (k2, Onward { q, leaves, run_s, extra_s, cand, past: step_past }) in steps {
                met_blueprint |= step_past;
                let rev = matches!(leaves, Leaves::Back | Leaves::Beyond(..));
                let shunt = matches!(leaves, Leaves::Beyond(..)) && cand.is_none();
                // Within a hop that has passed a waypoint, never repeat a directed `(piece, window, dir)` segment
                // (so a wrong-way one-way waypoint cannot be reached by a giant loop).
                if k2 == ku && hop0 < ku {
                    let seg = (path_edge(q), part_field(q), path_dir(q));
                    let same_piece_cand = cand.is_some() && seg == (path_edge(st.p), part_field(st.p), path_dir(st.p));
                    if !same_piece_cand {
                        let mut hop = std::iter::successors(Some(i), |&j| labels[j].prev).map(|j| labels[j].st).take_while(|s| s.k as usize >= hop0);
                        if hop.any(|s| (path_edge(s.p), part_field(s.p), path_dir(s.p)) == seg) {
                            dropped.push(i);
                            continue;
                        }
                    }
                }
                let mid = matches!(leaves, Leaves::Short | Leaves::Through);
                let cand = cand.filter(|c| !self.fixed.contains(c)).map(|c| (c, propose::laying_s(mid)));
                let lays = labels[i].lays || cand.is_some();
                let past = labels[i].past || step_past || (k2 > ku && stop_past);
                let (mut leg, mut home) = (labels[i].leg, labels[i].home);
                let charge = cand.filter(|c| !prepaid.contains(&c.0)).map_or(0.0, |c| c.1);
                let charged = labels[i].charged + charge;
                let mut c2 = cost + run_s + extra_s + charge;
                let stands = |leg: &mut Leg, turns| leg.stand(turns, self.shunt_m, self.c);
                if k2 > ku {
                    leg = Leg::default();
                    // (over a candidate past the platform the run leaves by the other side, and is back already)
                    let starts_on_q = stands_again && ku == self.k0 && !matches!(leaves, Leaves::Beyond(..));
                    home = if starts_on_q { net.home_side(q) } else { None };
                } else if matches!(leaves, Leaves::Through | Leaves::Beyond(..)) && home.is_some_and(|h| net.back_home(h, st.p, self.c.view.built_only)) {
                    c2 += stands(&mut leg, false);
                    home = None;
                }
                if let Leaves::Beyond(m, s) = leaves {
                    leg.run((m, s));
                    c2 += stands(&mut leg, true) + 2.0 * s;
                    leg.run((m, s));
                    // A candidate past a run's end brings the train back through the platform it leaves by.
                    if k2 > ku && end && stands_again && !net.no_platform_on(n, net.leave_side(q).map(|s| 1 - s), q, self.c.view.built_only) {
                        c2 += stands(&mut leg, false);
                    }
                } else if leaves == Leaves::Back && k2 == ku {
                    c2 += stands(&mut leg, true);
                }
                leg.run((if shunt || leaves == Leaves::Short { 0.0 } else { net.entry_len(q) }, run_s));
                if close && k2 > ku {
                    // (closing onto the entry it left on, already run; a circle carries straight on)
                    let c2 = c2 - net.entry_time(q) + self.c.turn_s.of(st.lend.close(rev));
                    if q != starts[st.start] || (self.circle && !net.moves_from(st.p).any(|(m, _)| m == q)) {
                        continue;
                    }
                    #[cfg(test)]
                    if let Some(rest) = rest_here {
                        assert!(rest <= c2 - cost + 1e-5, "estimate {rest} over the last step {} on line {:?}", c2 - cost, self.c.line);
                    }
                    let rank = (past, c2, lays, st.start);
                    if too_long(c2, charged) {
                        cut.set(true);
                    } else if best.as_ref().is_none_or(|b| rank < b.0) {
                        let reversed = std::iter::successors(Some(i), |&j| labels[j].prev).map(|j| labels[j].st.p);
                        // (a route that lays crossovers is checked once they are laid)
                        #[cfg(test)]
                        let holds = !crate::track::stubturn::COUNT_NEW.load(std::sync::atomic::Ordering::Relaxed) || {
                            let mut path: Vec<PathEntry> = reversed.clone().collect();
                            path.reverse();
                            net.ways_hold(path.into_iter())
                        };
                        #[cfg(not(test))]
                        let holds = true;
                        if holds && net.stubs_use_single(reversed) && (lays || !self.fixed.is_empty() || self.passes_vias(&labels, i)) {
                            best = Some((rank, i, cand));
                        } else {
                            dropped.push(i);
                        }
                    }
                    continue;
                }
                let lend = if k2 > ku {
                    st.lend.stopped(!self.circle && ku == self.k0, rev)
                } else if shunt {
                    shunted
                } else if rev {
                    reversed
                } else {
                    passed
                };
                let k = if shunt && matches!(self.layers[k2], Layer::Via(_)) {
                    let Some(legs) = self.shunt_path(q, run) else { continue };
                    self.past_vias(&[&[st.p], &legs[..]].concat(), 1, k2)
                } else {
                    self.past_vias(&[q], 0, k2)
                };
                let turned_bare = leaves == Leaves::Back && k2 == ku && !at_stop && cand.is_none() && hop0 < k;
                let st2 = State { start: st.start, p: q, k: k as u16, lend, bare: if turned_bare { Some(q) } else { st.bare } };
                let rest = self.rest(&st2);
                #[cfg(test)]
                if let Some(here) = rest_here {
                    assert!(here <= c2 - cost + rest + 1e-5, "estimate {here} over a step of {} and {rest} on line {:?}, layer {ku} to {k2}", c2 - cost, self.c.line);
                }
                push(&mut labels, &mut heap, &mut best_at, Label { cost: c2, charged, past, st: st2, prev: Some(i), cand, lays, shunt, leg, home }, c2 + rest);
            }
        }
        #[cfg(test)]
        if best.is_some() && bound_mode() != Bound::On {
            assert_eq!(self.broken_hop(with), None, "no way proved for the trip found on line {:?}", self.c.line);
        }
        self.labelled = labels.len();
        self.cut |= cut.get();
        self.met_blueprint |= met_blueprint;
        #[cfg(test)]
        SEARCH_COUNTS.with(|counts| {
            let (settled, stopped, proposals, most) = counts.get();
            counts.set((settled + self.settled, stopped + usize::from(self.stopped()), proposals, most.max(self.labelled)));
        });
        self.turns = propose::turns_on(&labels, &dropped, best.as_ref().map(|&(_, i, last)| (i, last.map(|c| (c.0, starts[labels[i].st.start])))));
        let ((past, cost, ..), i, last) = best?;
        let path = self.route_to(&labels, i)?;
        let steps = std::iter::successors(Some(i), |&j| labels[j].prev);
        let mut uses: Vec<(Candidate, f64)> = last.into_iter().chain(steps.filter_map(|j| labels[j].cand)).collect();
        uses.reverse();
        let (laid, more) = propose::recount(&uses, prepaid);
        Some(Found { cost: cost + more, past, path, laid })
    }
}

/// Test-only switch for `route_cycle_under` and `via_slot`'s standing equivalence check.
#[cfg(test)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Bound {
    On,
    Off,
    Check,
}

#[cfg(test)]
thread_local! {
    static BOUND: std::cell::Cell<Bound> = const { std::cell::Cell::new(Bound::Check) };
    /// `NO_WAY_AT`, which small test networks never come to.
    static ASK_AT: std::cell::Cell<usize> = const { std::cell::Cell::new(NO_WAY_AT) };
    /// States settled, searches stopped at the memory limit, proposals, and the most labels of one search.
    static SEARCH_COUNTS: std::cell::Cell<(usize, usize, usize, usize)> = const { std::cell::Cell::new((0, 0, 0, 0)) };
}

#[cfg(test)]
pub fn bound_mode() -> Bound {
    BOUND.with(|b| b.get())
}

#[cfg(test)]
pub fn with_bound<R>(mode: Bound, f: impl FnOnce() -> R) -> R {
    let prev = BOUND.with(|b| b.replace(mode));
    struct Guard(Bound);
    impl Drop for Guard {
        fn drop(&mut self) {
            BOUND.with(|b| b.set(self.0));
        }
    }
    let _g = Guard(prev);
    f()
}

impl Network {
    /// T-5415: the cheapest full cycle of `c` over existing track; None where no cycle closes. Optimal (section 1.6 of
    /// the note), except through waypoints (no repeated segment after one). An Auto stop leans
    /// 0.05 s (`AUTO_MOVE_TIE_S`) to the platform it has.
    pub fn route_cycle(&self, c: &CycleRuns) -> Option<Cycle> {
        self.route_cycle_in(c, None, CYCLE_SETTLE_MAX, f64::INFINITY).map(|p| p.cycle)
    }

    /// How far `c`'s cycle search reaches on existing track (T-7199). Loops search lap 0 only in each mode
    /// `c.lap` allows, keeping the deeper failure; either closing gives `Reach::Closes`.
    pub fn route_reach(&self, c: &CycleRuns) -> Option<Reach> {
        let free = c.unlisted();
        let c = &CycleRuns { exact: free.as_ref().map_or(c.exact, |[a, b]| [a, b]), ..*c };
        let e = self.shunt_m(&c.runs);
        let starts = self.cycle_starts(*c.runs[0].first()?);
        let (trips, kinds) = trips(c);
        HopBounds::with(self, |bounds| {
            let mut deepest: Option<(usize, Reach)> = None;
            for &circle in kinds {
                let mut pass = Pass::new(self, &trips[0], CYCLE_SETTLE_MAX, e, true, false, circle, &[], &[], bounds)?;
                if pass.search(&starts, None, &[], f64::INFINITY).is_some() {
                    return Some(Reach::Closes);
                }
                if deepest.is_none_or(|(reached, _)| pass.reached > reached) {
                    let (run, stop, next, turn) = pass.last_stop(pass.reached);
                    deepest = Some((pass.reached, Reach::Fails { run, stop, next, turn }));
                }
            }
            deepest.map(|(_, fail)| fail)
        })
    }

    /// `route_cycle` bounded to cycles with `cost_s < ub` (router seconds, tie-breaks included): returns the same cycle
    /// as `route_cycle` when it beats `ub`, and otherwise `None` or one it `may_hide`.
    pub fn route_cycle_under(&self, c: &CycleRuns, ub: f64) -> Option<Cycle> {
        self.route_cycle_bounded(c, ub).0
    }

    #[cfg(test)]
    pub(crate) fn take_search_counts() -> (usize, usize, usize, usize) {
        SEARCH_COUNTS.with(|counts| counts.take())
    }

    /// The seconds a trip past a waypoint must stay under to be taken before any over new crossovers: its least, twice.
    pub fn near_limit(&self, c: &CycleRuns) -> f64 {
        let least = (!c.no_partway && c.vias.iter().any(|v| !v.is_empty())).then(|| self.cycle_floor(c)).flatten();
        least.map_or(f64::INFINITY, |s| 2.0 * s)
    }

    pub(in crate::track) fn route_cycle_bounded(&self, c: &CycleRuns, ub: f64) -> (Option<Cycle>, bool) {
        #[cfg(test)]
        let ub = if bound_mode() == Bound::Off { f64::INFINITY } else { ub };
        let mut cut = false;
        let cycle = self.route_cycle_listed(c, None, CYCLE_SETTLE_MAX, ub, &mut cut).map(|p| p.cycle);
        // Either can admit a balloon up to one dwell above the limit.
        cut |= cycle.as_ref().is_some_and(|cy| cy.cost_s >= ub);
        (cycle.filter(|cy| cy.cost_s < ub), cut)
    }

    /// Cheapest full cycle of `route_cycle` (falling back to `propose_cycle` when no existing-track cycle closes)
    /// over bare stop lists `runs` (no platform preferences; passes `vias`, already settled for `runs`): open orders
    /// pass `[r0, r1]`, closed orders pass `[stops, &[]]` (`LapMode::Circle` first when closing/keeping a circle, else
    /// `Either`).
    pub fn plain_cycle<'v>(&self, runs: [&[u32]; 2], line: Option<u32>, vias: Option<&Circuit>, view: impl Into<LineView<'v>>) -> Option<Cycle> {
        let LineView { view, own } = view.into();
        if runs[0].len() < 2 { return None; }
        let closed = stops_closed(runs[0]);
        let one_way = closed && runs[1].is_empty();
        if !one_way && runs[1].len() < 2 { return None; }
        let line = line.filter(|&l| self.line_ok(l));
        let (v0, v1) = (self.cycle_vias(runs[0], vias, 0), if one_way { vec![] } else { self.cycle_vias(runs[1], vias, 1) });
        let tram = self.stops_tram(runs[0]) || self.stops_tram(runs[1]);
        let turn_s = line.map_or_else(|| self.train_stands(runs, TrainType::Train), |l| self.stands_on(l, runs)).into();
        let motion = self.run_type(runs, line.map_or(TrainType::Train, |l| self.line_pick[l as usize])).spec().motion();
        let prefer_circle = closed && line.is_some_and(|l| !stops_closed(self.line_stops(l)) || self.line_kind[l as usize] == LoopKind::Circle);
        let try_lap = |lap: LapMode| {
            let cr = CycleRuns {
                runs, vias: [&v0, &v1], one_way, tram, motion, line, turn_s,
                exact: [&[], &[]], lap, no_partway: false, is_exact: line.is_some_and(|l| self.line_exact[l as usize]), view, own,
            };
            // An old save's repairs lay nothing at a track end partway while its joins are converted (`lay_input`).
            let mut cands = Candidates { not_partway: self.conns_old, ..Candidates::default() };
            self.route_cycle(&cr).or_else(|| self.propose_cycle(&cr, &mut cands).map(|p| p.cycle)).filter(|cy| !cy.runs[0].is_empty())
        };
        if prefer_circle { try_lap(LapMode::Circle).or_else(|| try_lap(LapMode::Either)) } else { try_lap(LapMode::Either) }
    }

    /// Test-only fixture path on existing track (`route_cycle`, never the proposer): routes `stops` out and back
    /// (or a closed list as one lap) and returns run 0.
    #[cfg(test)]
    pub fn fixture_path(&self, stops: &[u32]) -> Option<Vec<PathEntry>> {
        if stops.len() < 2 {
            return None;
        }
        let one_way = stops_closed(stops);
        let rev: Vec<u32> = if one_way { vec![] } else { stops.iter().rev().copied().collect() };
        let runs = if one_way { [stops, &[][..]] } else { [stops, &rev[..]] };
        let tram = self.stops_tram(stops);
        let turn_s = self.train_stands(runs, TrainType::Train).into();
        let cr = CycleRuns {
            runs, vias: [&[], &[]], one_way, tram, motion: self.run_type(runs, TrainType::Train).spec().motion(), line: None, turn_s,
            exact: [&[], &[]], lap: LapMode::Either, no_partway: false, is_exact: false, view: View::Planned, own: [&[], &[]],
        };
        self.route_cycle(&cr).map(|cy| { let [p, _] = cy.runs; p }).filter(|p| !p.is_empty())
    }

    /// `route_cycle` / `propose_cycle` holding at most `cap` labels in each search. A loop line is routed one lap at a
    /// time (L1, L4): lap 0 in the mode `c.lap` asks, then, when lap 1 is asked for (`!c.one_way && stops_closed(c.runs[1])`),
    /// lap 1 in lap 0's kind and the other way around (L6), with lap 0's crossovers laid already; if lap 1 fails, no
    /// cycle is returned (E26). Each search starts from the candidates `cands` disables; those the kept searches disable
    /// go back to it.
    fn route_cycle_in(&self, c: &CycleRuns, cands: Option<&mut Candidates>, cap: usize, ub: f64) -> Option<Proposal> {
        self.route_cycle_listed(c, cands, cap, ub, &mut false)
    }

    fn route_cycle_search(&self, c: &CycleRuns, cands: Option<&mut Candidates>, cap: usize, ub: f64, cut: &mut bool) -> Option<Proposal> {
        #[cfg(test)]
        if cands.is_some() {
            SEARCH_COUNTS.with(|counts| {
                let (settled, stopped, proposals, most) = counts.get();
                counts.set((settled, stopped, proposals + 1, most));
            });
        }
        #[cfg(test)]
        crate::track::scans::note(crate::track::scans::Scan::RouteCycle);
        let base = cands.as_deref().cloned();
        // (worked out before `trips` splits the runs: each lap alone would give its own)
        let e = self.shunt_m(&c.runs);
        let (prop, disabled) = HopBounds::with(self, |bounds| {
            let found = if !c.is_loop() {
                self.search_one(c, false, &[], &[], base, cap, e, ub, cut, bounds)
            } else {
                let (laps, _) = trips(c);
                let (l0, d0, l0_balloon) = self.route_lap(&laps[0], c.lap, &[], &[], base.as_ref(), cap, e, ub, cut, bounds)?;
                if let Some(lap1) = laps.get(1) {
                    if !stops_closed(c.runs[1]) {
                        return None;
                    }
                    let rem = ub - l0.cycle.cost_s;
                    if rem <= 0.0 {
                        *cut = true;
                        return None;
                    }
                    let mode = if l0_balloon { LapMode::Balloon } else { LapMode::Circle };
                    let (l1, d1, _) = self.route_lap(lap1, mode, &self.mirror_of(&l0.cycle.runs[0]), &l0.laid, base.as_ref(), cap, e, rem, cut, bounds)
                        .filter(|(l1, _, _)| l1.cycle.runs[0] != l0.cycle.runs[0])?;
                    let [r0, _] = l0.cycle.runs;
                    let [r1, _] = l1.cycle.runs;
                    let p = Proposal {
                        cycle: Cycle { runs: [r0, r1],
                            #[cfg(test)]
                            entries: [l0.cycle.entries[0].clone(), l1.cycle.entries[0].clone()],
                            cost_s: l0.cycle.cost_s + l1.cycle.cost_s, past: l0.cycle.past || l1.cycle.past },
                        laid: l0.laid.into_iter().chain(l1.laid).collect(),
                    };
                    Some((p, d0.into_iter().chain(d1).collect()))
                } else {
                    Some((l0, d0))
                }
            };
            #[cfg(test)]
            if let Some((p, _)) = found.as_ref().filter(|_| bound_mode() != Bound::On) {
                let (floor, cost) = (self.cycle_floor_in(c, bounds), p.cycle.cost_s);
                assert!(floor.is_some_and(|f| f <= cost + 1e-5), "floor {floor:?} over a trip of {cost} on line {:?}", c.line);
            }
            found
        })?;
        #[cfg(test)]
        if cands.is_none() {
            c.assert_visits(self, [&prop.cycle.runs[0], &prop.cycle.runs[1]], &prop.cycle.entries, None);
            c.assert_price(prop.cycle.cost_s, self.cycle_cost(c, &prop.cycle.runs).unwrap(), None);
            assert_eq!(prop.cycle.past, self.cycle_past(c, &prop.cycle.runs), "cycle_past mismatch for view {:?}", c.view);
        }
        if let Some(off) = cands {
            for x in disabled {
                if !off.disabled.contains(&x) {
                    off.disabled.push(x);
                }
            }
        }
        Some(prop)
    }

    /// L6: forbid following lap 0 around the loop, even on a parallel track. A stem used both
    /// ways and its turnback crossovers are shared. Two distinct arcs between the same nodes
    /// can form the entire loop, so only the piece used in that direction is barred there.
    pub(in crate::track) fn mirror_of(&self, lap: &[PathEntry]) -> Vec<LapBan> {
        let pairs: Vec<_> = self
            .stretches(lap)
            .into_iter()
            .map(|st| {
                let p = st.entry;
                let e = path_edge(p);
                let win = self.path_window(p).unwrap_or((0.0, self.edge_len[e as usize]));
                (self.path_nodes(p), e, win)
            })
            .collect();
        let mut shared: Vec<(u32, f64, f64)> = vec![];
        for e in lap.iter().map(|&p| path_edge(p)) {
            if let Some(run) = self.crossover(e) {
                shared.push((e, 0.0, self.edge_len[e as usize]));
                shared.extend(run.chain.into_iter().map(|h| (h.piece, h.lo, h.hi)));
            }
        }
        let mut out = vec![];
        'piece: for &((u, v), piece, (a, b)) in &pairs {
            if shared.iter().any(|&(se, slo, shi)| se == piece && slo < b - 1e-6 && a < shi - 1e-6) {
                continue;
            }
            let mut ban = LapBan { nodes: (u, v), piece: None };
            let reverse = pairs.iter().filter(|&&(nodes, _, _)| nodes == (v, u));
            for &(_, other, _) in reverse {
                if piece == other { continue 'piece; }
                ban.piece = Some(piece);
            }
            out.push(ban);
        }
        out.sort_unstable();
        out.dedup();
        out
    }

    /// One lap of a loop line (`c` holding it as its one run) in `mode`: the circle lap, the balloon lap, or of the two
    /// the cheaper in real seconds (circle `cost_s + dwell_s` against balloon `cost_s`), tie to the circle. A lap found
    /// in balloon mode that `lap_kind` calls a circle is dropped: circle mode finds it for less.
    #[allow(clippy::too_many_arguments)]
    fn route_lap(&self, c: &CycleRuns, mode: LapMode, mirror: &[LapBan], fixed: &[Candidate], cands: Option<&Candidates>, cap: usize, e: f64, ub: f64, cut: &mut bool, bounds: &mut HopBounds) -> Option<(Proposal, Vec<Candidate>, bool)> {
        let circle = (mode != LapMode::Balloon).then(|| self.search_one(c, true, mirror, fixed, cands.cloned(), cap, e, ub, cut, bounds)).flatten();
        // `Either` compares circle `cost_s + dwell_s` against balloon `cost_s`, so a balloon up to `ub + dwell_s`
        // can beat a circle under `ub` and change the lap pick (cut later by `route_cycle_under`).
        let balloon_ub = if mode == LapMode::Either { ub + c.turn_s.dwell_s } else { ub };
        let balloon = matches!(mode, LapMode::Either | LapMode::Balloon)
            .then(|| self.search_one(c, false, mirror, fixed, cands.cloned(), cap, e, balloon_ub, cut, bounds))
            .flatten()
            .filter(|(p, _)| self.lap_kind(c.runs[0], &p.cycle.runs[0]) == LoopKind::Balloon);
        match (circle, balloon) {
            (Some(o), Some(b)) => {
                let (ko, kb) = (
                    (o.0.cycle.past, c.real_cost_s(o.0.cycle.cost_s, LoopKind::Circle)),
                    (b.0.cycle.past, c.real_cost_s(b.0.cycle.cost_s, LoopKind::Balloon)),
                );
                Some(if kb < ko { (b.0, b.1, true) } else { (o.0, o.1, false) })
            }
            (Some(o), None) => Some((o.0, o.1, false)),
            (None, Some(b)) => Some((b.0, b.1, true)),
            (None, None) => None,
        }
    }

    /// One search of `c`: an open line's two runs, or one lap of a loop line as a circle lap (`circle`) or a balloon
    /// lap, running no track direction in `mirror`, `fixed` crossovers laid already. With the proposal, the candidates
    /// it ended with disabled: its own copy of `cands`', so a search not kept disables none for another. Its shunts
    /// reverse `e` m in (`shunt_m`).
    #[allow(clippy::too_many_arguments)]
    fn search_one(&self, c: &CycleRuns, circle: bool, mirror: &[LapBan], fixed: &[Candidate], mut cands: Option<Candidates>, cap: usize, e: f64, ub: f64, cut: &mut bool, bounds: &mut HopBounds) -> Option<(Proposal, Vec<Candidate>)> {
        let any_room = cands.as_ref().is_some_and(|o| o.any_room);
        let mut pass = Pass::new(self, c, cap, e, cands.is_none(), any_room, circle, mirror, fixed, bounds)?;
        let starts = self.cycle_starts(c.runs[0][0]);
        let f = match cands.as_mut() {
            Some(off) => pass.propose_on(&starts, off, ub),
            None => pass.search(&starts, None, &[], ub),
        };
        *cut |= pass.cut;
        if f.is_none() && pass.stopped() && pass.met_blueprint && c.view.built_only && cands.is_none() {
            // Built-first search explores all built states before any blueprint one; if that runs out of memory
            // with nothing found, search once more as Quickest so a line whose only way left is blueprint waits.
            // Without blueprint met, that would be the same search again.
            let q = CycleRuns { view: View { built_only: false, ..c.view }, ..*c };
            if let Some((mut prop, dis)) = self.search_one(&q, circle, mirror, fixed, None, cap, e, ub, cut, bounds) {
                prop.cycle.past = self.cycle_past(c, &prop.cycle.runs);
                return Some((prop, dis));
            }
            return None;
        }
        let f = f?;
        let mut runs = [vec![], vec![]];
        #[cfg(test)]
        let mut entries = [vec![], vec![]];
        for (_i, st) in f.path.iter().enumerate() {
            let r = pass.run(st.k as usize);
            runs[r].push(st.p);
            #[cfg(test)]
            {
                if entries[r].is_empty() { entries[r].push(0); }
                if matches!(pass.layers[st.k as usize], Layer::Stop { .. })
                    && f.path.get(_i + 1).is_none_or(|next| next.k > st.k) {
                    entries[r].push(runs[r].len() as u32);
                }
            }
        }
        Some((Proposal { cycle: Cycle { runs, #[cfg(test)] entries, cost_s: f.cost, past: f.past }, laid: f.laid }, cands.map(|o| o.disabled).unwrap_or_default()))
    }

    /// Live line `l`'s own stop nodes run by run (`run_stop_nodes`).
    pub fn line_run_stops(&self, l: u32) -> [Vec<u32>; 2] {
        stop_nodes_of(self.line_runs(l), self.line_one_way.get(l as usize).copied().unwrap_or(false))
    }

    /// Visits each `past` step of the round trip `paths` (`[run0, run1]`, calling at `run_stops`) until `visit` returns
    /// true: a stub move past an unbuilt station or crossover, or a shunt across an unbuilt station's cut. A shunt's own
    /// moves are the shunt's, whichever stub walk offers them too, as `train_steps` runs them. A step is visited once for
    /// each thing it passes, none standing for a station on another branch.
    pub(in crate::track) fn for_each_past_step(
        &self, run_stops: [&[u32]; 2], paths: [&[PathEntry]; 2], mut visit: impl FnMut(Option<Passed>, PastStep) -> bool,
    ) {
        let is_loop = stops_closed(run_stops[0]);
        let through = |u: &Passed| match *u {
            Passed::Station(n) => paths.iter().any(|path| path.iter().any(|&p| self.path_nodes(p).1 == n)),
            Passed::Single(_) => true,
        };
        let cut = |p: PathEntry| Some(self.path_nodes(p).1).filter(|&n| self.at_cut(p) && self.station(n).is_some_and(|s| !s.built));
        for (r, path) in paths.into_iter().enumerate() {
            // Each lap of a loop closes onto itself; an open line's runs close onto each other.
            let onto = if is_loop { r } else { 1 - r };
            let step = |i: usize| {
                if i + 1 < path.len() { Some(((r, i + 1), path[i + 1])) } else { paths[onto].first().map(|&q| ((onto, 0), q)) }
            };
            let stubs: Vec<_> = (0..path.len())
                .filter_map(|i| step(i).filter(|&(_, q)| self.stub_move_past(path[i], q)).map(|(to, q)| (i, to, q)))
                .collect();
            if stubs.is_empty() && !path.iter().any(|&p| cut(p).is_some()) {
                continue;
            }
            let spans = if path.windows(2).any(|w| self.turns_back(w[0], w[1])) {
                self.shunt_spans(self.shunt_m(&run_stops), run_stops[r], path)
            } else {
                vec![]
            };
            for &(k, m) in &spans {
                for u in path[k - m..k - 1].iter().filter_map(|&h| cut(h)) {
                    if visit(Some(Passed::Station(u)), PastStep::Shunt { at: (r, k - m) }) {
                        return;
                    }
                }
            }
            for (i, to, q) in stubs {
                let shunts = |&(k, m): &(usize, usize)| (k - m - 1..k + m - 1).contains(&i) || (i == k + m - 1 && self.shunt_out_ok(path[i], q));
                if !spans.iter().any(shunts)
                    && self.stub_move_passed(path[i], q).any(|u| visit(Some(u).filter(through), PastStep::Stub { from: (r, i), to }))
                {
                    return;
                }
            }
        }
    }

    /// Whether the round trip `paths` takes any step (`for_each_past_step`) past something in its way in `view`, where
    /// unbuilt stations count as there.
    pub fn paths_past(&self, run_stops: [&[u32]; 2], paths: [&[PathEntry]; 2], view: View) -> bool {
        let mut past = false;
        self.for_each_past_step(run_stops, paths, |_, step| {
            past = match step {
                PastStep::Stub { from: (r, i), to: (s, j) } => self.stub_past(paths[r][i], paths[s][j]).in_way(view),
                PastStep::Shunt { .. } => true,
            };
            past
        });
        past
    }

    /// Whether `entry` waits on unbuilt track under `view` (last choice in the cycle search).
    pub(in crate::track) fn waits_on(&self, LineView { view, own }: LineView, entry: PathEntry) -> bool {
        view.built_only && !self.entry_built(entry)
            && !own.iter().any(|x| x.contains(&path_edge(entry)))
            && !(view.planned_crossovers && self.is_crossover_single(path_edge(entry)))
    }

    /// Whether stopping at the end of `entry` waits on an unbuilt station or blueprint platform under `view`.
    pub(in crate::track) fn waits_on_stop(&self, view: View, entry: PathEntry) -> bool {
        if !view.built_only {
            return false;
        }
        let n = self.path_nodes(entry).1;
        if !self.station_built(n) {
            return true;
        }
        if !self.has_blueprint_platforms(n) {
            return false;
        }
        let (Some(side), Some(t)) = (self.arrive_side(entry), self.entry_track(entry)) else {
            return false;
        };
        self.stop_point_as(n, side, t, true).is_none()
    }

    /// Whether stored cycle `runs` takes any `past` step in `c.view`.
    pub fn cycle_past(&self, c: &CycleRuns, runs: &[Vec<PathEntry>; 2]) -> bool {
        if c.view.planned_stations && self.paths_past(c.runs, [&runs[0], &runs[1]], c.view) {
            return true;
        }
        if !c.view.built_only {
            return false;
        }
        if runs.iter().flatten().any(|&p| self.waits_on(c.line_view(), p)) {
            return true;
        }
        (0..2).any(|r| {
            if runs[r].is_empty() || c.runs[r].is_empty() {
                return false;
            }
            let visits = run_visits(self, c, r, &runs[r]);
            let hit = visits.entries().filter(|&k| k > 0).any(|k| self.waits_on_stop(c.view, runs[r][k as usize - 1]));
            hit
        })
    }

    /// What `cy`, a route of `c` on existing track, is judged by when crossovers are laid for it: without its leans.
    pub fn laid_rank(&self, c: &CycleRuns, cy: &Cycle) -> RouteCost {
        self.cycle_cost(c, &cy.runs).map_or(cy.rank(), |secs| RouteCost::new(cy.past, secs))
    }

    /// `cycle_cost` paired with `cycle_past` as a `RouteCost`.
    pub fn cycle_rank(&self, c: &CycleRuns, runs: &[Vec<PathEntry>; 2]) -> Option<RouteCost> {
        Some(RouteCost::new(self.cycle_past(c, runs), self.cycle_cost(c, runs)?))
    }

    /// T-5417: effective-seconds cost of a stored cycle `[run0, run1]` under the same cost function as `route_cycle`
    /// (`run_price`, and the turnarounds). Used to decide if a manual crossover is faster. A loop line's is the sum of
    /// its laps' (`lap_price`).
    pub fn cycle_cost(&self, c: &CycleRuns, runs: &[Vec<PathEntry>; 2]) -> Option<f64> {
        if runs[0].is_empty() {
            return None;
        }
        let e = self.shunt_m(&c.runs);
        if c.one_way || stops_closed(c.runs[0]) {
            return Some(
                (0..2)
                    .filter(|&r| !runs[r].is_empty() && stops_closed(c.runs[r]))
                    .map(|r| {
                        let balloon = self.priced_lap_kind(c, r, &runs[r]) == LoopKind::Balloon;
                        self.lap_price(c, r, &runs[r], balloon, e)
                    })
                    .sum(),
            );
        }
        let visits = [0, 1].map(|r| run_visits(self, c, r, &runs[r]));
        let turns = self.open_end_turns(c, [&runs[0], &runs[1]], [&visits[0], &visits[1]]);
        let ends = if runs[1].is_empty() { 1.0 } else { 2.0 };
        Some(ends * c.turn_s.terminus_s + (0..2).map(|r| self.run_price(c, &runs[r], &visits[r], &turns[r], LoopKind::None, e)).sum::<f64>())
    }

    /// What run `path` costs between its ends: running it, its `turns` (`run_turns`), and each other place its trains
    /// stand between two stops (`extra_stands`).
    fn run_price(&self, c: &CycleRuns, path: &[PathEntry], visits: &Visits, turns: &[(usize, Turn)], kind: LoopKind, e: f64) -> f64 {
        let nodes = visits.nodes(self, path);
        let mut legs = self.entry_runs(e, &nodes, path);
        for (i, slow_s) in self.wrong_cost(e, &nodes, path) {
            legs[i].1 += slow_s;
        }
        let mut cost = legs.iter().map(|x| x.1).sum::<f64>() + turns.iter().map(|&(_, turn)| c.turn_s.of(turn)).sum::<f64>();
        let stands = self.extra_stands(c, path, visits, turns, kind);
        if stands.is_empty() {
            return cost;
        }
        let stops: Vec<usize> = visits.entries().map(|k| k as usize).collect();
        let mut leg = Leg::default();
        for (k, &ran) in (1..).zip(&legs) {
            leg.run(ran);
            if let Ok(i) = stands.binary_search_by_key(&k, |x| x.0) {
                let turned = stands[i].1;
                cost += leg.stand(turned, e, c);
            } else if stops.binary_search(&k).is_ok() {
                leg = Leg::default();
            }
        }
        cost
    }

    /// Where a train on `path` stands between two of its run's stops, in order: the entry it leaves on, and whether it
    /// reverses there or stands again at its first stop (`own_platform_again`).
    fn extra_stands(&self, c: &CycleRuns, path: &[PathEntry], visits: &Visits, turns: &[(usize, Turn)], kind: LoopKind) -> Vec<(usize, bool)> {
        let again = self.own_platform_again(path, visits, c.is_exact, kind, c.view.built_only);
        let mut out: Vec<_> = turns.iter().filter(|x| x.1 != Turn::AtStop).map(|x| (x.0, true)).chain(again.map(|k| (k, false))).collect();
        out.sort_unstable();
        out
    }

    /// What the price of run `r` rests on: its stops, the turns it charges nothing for, and its `extra_stands`.
    #[cfg(test)]
    pub(crate) fn price_visits(&self, c: &CycleRuns, paths: [&[PathEntry]; 2], r: usize) -> (Visits, Vec<usize>, Vec<(usize, bool)>) {
        let visits = run_visits(self, c, r, paths[r]);
        let (turns, kind) = if c.one_way || stops_closed(c.runs[0]) {
            let kind = self.priced_lap_kind(c, r, paths[r]);
            (self.run_turns(c.runs[r], paths[r], &visits, kind, paths[r].last().copied(), &mut [false; 2]), kind)
        } else {
            let other = run_visits(self, c, 1 - r, paths[1 - r]);
            let mut pair = [&visits, &other];
            pair.swap(0, r);
            (self.open_end_turns(c, paths, pair).into_iter().nth(r).unwrap(), LoopKind::None)
        };
        let stands = self.extra_stands(c, paths[r], &visits, &turns, kind);
        (visits, turns.into_iter().filter_map(|(k, t)| t.covered().then_some(k)).collect(), stands)
    }

    fn priced_lap_kind(&self, c: &CycleRuns, r: usize, lap: &[PathEntry]) -> LoopKind {
        match c.lap {
            LapMode::Balloon => LoopKind::Balloon,
            LapMode::Circle => LoopKind::Circle,
            LapMode::Either => self.lap_kind(c.runs[r], lap),
        }
    }

    fn lap_price(&self, c: &CycleRuns, r: usize, lap: &[PathEntry], balloon: bool, e: f64) -> f64 {
        let kind = if balloon { LoopKind::Balloon } else { LoopKind::Circle };
        let visits = run_visits(self, c, r, lap);
        let turns = self.run_turns(c.runs[r], lap, &visits, kind, lap.last().copied(), &mut [false; 2]);
        let mut cost = self.run_price(c, lap, &visits, &turns, kind, e);
        if balloon {
            cost += c.turn_s.terminus_s;
        } else if self.turns_back(lap[lap.len() - 1], lap[0]) {
            cost += c.turn_s.of(Turn::Bare);
        }
        cost
    }

    /// The entries a cycle may leave its first stop `n` on: every track leaving it by a port or, at an anchor, both ways
    /// along its piece, and every stub turn's first leg turning there.
    fn cycle_starts(&self, n: u32) -> Vec<PathEntry> {
        let mut out: Vec<PathEntry> = match self.cut_at(n) {
            Some((e, k)) => self.piece_tracks(e).flat_map(|t| (0..2).map(move |dir| (t, dir))).map(|(t, dir)| with_part(self.track_entry(t, dir), if dir == 0 { k + 1 } else { k })).filter(|&p| self.track_of(p).is_some()).flat_map(|p| self.windows_ahead(p)).collect(),
            None => self.node_ports[n as usize].ends().iter().flat_map(|&c| self.port_entries(c)).flat_map(|p| self.windows_ahead(p)).collect(),
        };
        out.extend(self.stubs_turning_at(n));
        out.sort_unstable();
        out.dedup();
        out
    }

    /// The first legs of the stub turns that turn at node `n`.
    fn stubs_turning_at(&self, n: u32) -> Vec<PathEntry> {
        self.stub_moves().iter().filter(|&&(p, q)| self.path_nodes(p).1 == n && self.turns_back(p, q)).map(|x| x.1).collect()
    }
}

#[cfg(all(test, feature = "track-api"))]
#[path = "cycle_tests.rs"]
mod tests;
