//! T-5415 (notes/T-5415.md section 1): one full-cycle route search in effective seconds, over existing track
//! (`route_cycle`) and, through the proposer (`propose.rs`, `propose_cycle`), the crossovers that could be laid on it.
//!
//! **The rule.** A line's route is the cheapest whole cycle `run 0 -> turn -> run 1 -> turn`, its cost the running
//! time plus what each reversal really costs a train: the line's turnaround at each run's end, which it stands there
//! whether it reverses at the platform or at a track end it runs on to without stopping or reversing first (so nothing
//! more there, at either run end alike: notes/T-5424-T-5426.md Part B); and the same turnaround at every other change
//! of ends (`TurnCosts::change_ends`), replacing the dwell at a stop. A run end that cannot turn a train (`turnless`) lends its turnaround, at no
//! cost on top, to one turn point on a stretch next to it (T-5426, Part C); a train reverses nowhere else off its
//! stops, save a stub turn back at a station. Plus `XO_TIE_S` once for each unbuilt crossover it needs. No fixed penalty
//! stands in for any of them, so an existing turnback wins every near-tie inside 20 s and a distant one is just a
//! costlier cycle, never refused.
//!
//! **Loop lines** (rules L1-L4, L6; D3, E9, E26 of docs/track-rules.md): each run is a lap
//! of its own, searched alone and closing back onto the entry it left on; run 0 never steps into run 1. How many laps
//! a loop runs comes from its setting alone: one-way or balloon runs lap 0 only, and a both-ways ring runs two laps or
//! none. A circle lap
//! carries straight on through its first stop, stands no turnaround, and reverses on the stretches touching its first
//! stop only at a stop. A balloon lap turns back there as an open line's run end (`FRESH`, the turnaround once, a
//! closing step that may turn). Which a lap is, is stored on the line (`LineData::balloon`). Lap 1 goes the other way around: it
//! runs no piece the way lap 0 runs it, pieces lap 0 runs both ways excepted.
//!
//! One layered A* over (start, entry, layer, run-end state): the layers are the cycle's stops and
//! waypoints in order, so the track and side a train takes at each terminus belong to the whole cycle, not to one hop.
//! Each pass shares one queue across starts, so any close bounds them all. Proposal passes include existing track,
//! which wins ties before start order. A state carries no set of candidates: a pass charges `XO_TIE_S` at each
//! use of one not prepaid, and a reuse pass with the cycle's candidates prepaid counts each one's tie once (section
//! 1.4), so the costs compared between cycles are their true costs. The Terminal arrival-side scissors are a Rule 1
//! obligation laid before this search runs (T-5415b), so they are existing track here.

use super::*;
use crate::track::compile::TrackId;
use crate::track::runs::{stand_at, Stand};
use crate::track::vias::HopVia;
use std::cell::RefCell;
use std::collections::HashMap;

#[path = "propose.rs"]
mod propose;
pub use propose::{Candidate, Candidates, Proposal};

/// Whether line `d` runs once (a closed loop that is one-way or a balloon, with no run 1).
pub fn line_runs_once(d: &LineData) -> bool {
    exact_closed(&d.runs[0]) && (d.one_way || d.balloon())
}

/// The stops line `d` makes (the one answer to "which stops does this line make"):
/// run 0, and run 1 unless `line_runs_once(d)`.
pub fn made(d: &LineData) -> [&[RunStop]; 2] {
    [&d.runs[0], if line_runs_once(d) { &[] } else { &d.runs[1] }]
}

/// Each run's stop nodes as `CycleInput::of` and `Network::set_via_runs` read them:
/// run 0's nodes; run 1 empty when a loop runs once (`line_runs_once`), run 0 reversed on a loop with no run 1,
/// else run 1's nodes.
pub fn run_stop_nodes(d: &LineData) -> [Vec<u32>; 2] {
    let is_loop = exact_closed(&d.runs[0]);
    let r0: Vec<u32> = d.runs[0].iter().map(|s| s.node).collect();
    let r1 = if line_runs_once(d) {
        vec![]
    } else if is_loop && d.runs[1].is_empty() {
        r0.iter().rev().copied().collect()
    } else {
        d.runs[1].iter().map(|s| s.node).collect()
    };
    [r0, r1]
}

/// A line's cycle to search, owned (`CycleRuns` borrows it).
#[derive(Clone, PartialEq)]
pub struct CycleInput {
    legacy: Vec<u32>,
    pub runs: [Vec<u32>; 2],
    vias: [Vec<(usize, HopVia)>; 2],
    exact: [Vec<RunStop>; 2],
    one_way: bool,
    lap: LapMode,
    no_partway: bool,
    tram: bool,
    line: u32,
    turn_s: TurnCosts,
}

impl CycleInput {
    /// The line id this cycle search belongs to.
    pub fn line_id(&self) -> u32 {
        self.line
    }

    /// Line `id` running `d`: each run's stops as its runs name them. Bus and ferry lines have no cycle.
    pub fn of(net: &Network, id: u32, d: &LineData, _routed: bool) -> Option<CycleInput> {
        if d.bus.is_some() || d.ferry.is_some() || d.runs[0].len() < 2 {
            return None;
        }
        let is_loop = exact_closed(&d.runs[0]);
        let mode = match if is_loop { d.loop_kind } else { LoopKind::None } {
            LoopKind::Balloon => LapMode::Balloon,
            LoopKind::Circle => LapMode::Circle,
            LoopKind::None => LapMode::Either,
        };
        let one_way = line_runs_once(d);
        let [r0, r1] = run_stop_nodes(d);
        let no_partway = if d.exact && is_loop && !d.path.is_empty() && d.path.iter().all(|&p| net.edge_ok(path_edge(p))) {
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
        let ex1 = if one_way || (is_loop && d.runs[1].is_empty()) {
            vec![]
        } else if r1.len() < 2 {
            return None;
        } else {
            if !is_loop && (r0.last() != r1.first() || r0.first() != r1.last()) {
                return None;
            }
            d.runs[1].clone()
        };
        let runs = [r0, r1];
        let vias = [0, 1].map(|r| net.hop_vias(&runs[r], &d.vias, r as u8).iter().map(|v| (v.hop_idx as usize, v.hop_via())).collect());
        let tram = net.stops_tram(&runs[0]) || net.stops_tram(&runs[1]) || net.path_tram(&d.path);
        let mut exact = [d.runs[0].clone(), ex1];
        crate::track::runs::share_ends(&mut exact, if is_loop { d.loop_kind } else { LoopKind::None });
        Some(CycleInput {
            legacy: d.legacy_ends.clone(),
            vias,
            exact,
            one_way,
            lap: mode,
            no_partway,
            tram,
            line: id,
            turn_s: TurnCosts { terminus_s: d.turnaround_s as f64, dwell_s: d.dwell_s as f64 },
            runs,
        })
    }

    /// `of`, with runs filled from `d.stops` where `d` names none yet (an edit sent as stops alone).
    pub fn filled(net: &Network, id: u32, d: &LineData) -> Option<CycleInput> {
        if !d.runs[0].is_empty() || d.stops.len() < 2 {
            return Self::of(net, id, d, true);
        }
        let mut d = d.clone();
        d.runs = crate::track::runs::autofill(net, &d.runs, &d.stops, d.one_way, None);
        Self::of(net, id, &d, true)
    }

    /// Live line `l` as it stands.
    pub fn line(net: &Network, l: u32) -> Option<CycleInput> {
        Self::of(net, l, &net.line_data(l)?, true)
    }

    pub fn with_legacy(mut self, ends: &[u32]) -> Self {
        self.legacy = ends.to_vec();
        self
    }

    pub fn runs(&self) -> CycleRuns<'_> {
        CycleRuns {
            legacy: &self.legacy,
            runs: [&self.runs[0], &self.runs[1]],
            vias: [&self.vias[0], &self.vias[1]],
            one_way: self.one_way,
            tram: self.tram,
            line: Some(self.line),
            turn_s: self.turn_s,
            exact: [&self.exact[0], &self.exact[1]],
            lap: self.lap,
            no_partway: self.no_partway,
        }
    }

    /// Settle routed runs `[r0, r1]` onto `d` (loop kind for an unset closing lap, any cleared first exact stop,
    /// Auto stops, `d.path` and views) and build the stored return when run 1 is non-empty and the runs join
    /// (`runs_gap` None).
    pub fn apply_runs(net: &Network, l: u32, d: &mut LineData, mut runs: [Vec<PathEntry>; 2]) -> Option<RoutedBack> {
        let is_loop = exact_closed(&d.runs[0]);
        if is_loop && d.loop_kind == LoopKind::None && !runs[0].is_empty() && net.cycle_gap(&[&runs[0]]).is_none() {
            d.path = runs[0].clone();
            d.sync_stops(net);
            if let Some((stops, path)) = net.branch_end(d) {
                if d.runs[0].len() == stops.len() && d.runs[0].len() >= 3 {
                    if let Some(i) = d.runs[0][..d.runs[0].len() - 1].iter().position(|s| s.serves == stops[0]) {
                        let n = d.runs[0].len();
                        let mut rot: Vec<RunStop> = d.runs[0][i..n - 1].iter().chain(&d.runs[0][..i]).copied().collect();
                        rot.push(d.runs[0][i]);
                        d.runs[0] = rot;
                    }
                }
                runs[0] = path;
                d.loop_kind = LoopKind::Balloon;
            } else {
                let nodes: Vec<u32> = d.runs[0].iter().map(|s| s.node).collect();
                d.loop_kind = net.lap_kind(&nodes, &runs[0]);
            }
        }
        let balloon = is_loop && d.balloon();
        if is_loop {
            let [in0, in1] = crate::track::runs::run_ins(&d.runs, [&runs[0], &runs[1]], balloon).map(|x| x.map(|(_, p)| p));
            if !balloon {
                // A ring lap's first copy is derived from where its path leaves (`start_stand`), not a player pick.
                if let Some(f) = d.runs[0].first_mut() {
                    (f.side, f.place) = (crate::track::net::EXACT_ONLY, None);
                }
                if !runs[1].is_empty() {
                    if let Some(f) = d.runs[1].first_mut() {
                        (f.side, f.place) = (crate::track::net::EXACT_ONLY, None);
                    }
                }
            }
            net.fill_first_exact_stop(&mut d.runs[0], in0, &runs[0]);
            if !runs[1].is_empty() && !balloon {
                net.fill_first_exact_stop(&mut d.runs[1], in1, &runs[1]);
            }
        }
        crate::track::runs::settle_auto(net, &mut d.runs, &runs, balloon, d.exact);
        let [r0, r1] = runs;
        d.path = r0;
        d.sync_stops(net);
        (!balloon && !r1.is_empty() && net.runs_gap(is_loop, [&d.path, &r1], &d.legacy_ends).is_none())
            .then(|| RoutedBack { stops: d.routed_back_stops(net, l), path: r1 })
    }

    /// Line `l`'s runs as `d` names them, routed as its cheapest cycle on existing track (`route_cycle`); writes nothing.
    /// For an exact loop with a no-partway handed lap (E10), searches bounded first and falls back to the kind alone.
    pub fn route(net: &Network, l: u32, d: &LineData) -> Option<[Vec<PathEntry>; 2]> {
        Self::route_under(net, l, d, f64::INFINITY).0
    }

    pub(crate) fn route_under(net: &Network, l: u32, d: &LineData, limit: f64) -> (Option<[Vec<PathEntry>; 2]>, bool) {
        let mut cut = false;
        let runs = Self::route_with(net, l, d, None, limit, &mut cut);
        (runs, cut)
    }

    // Some(None) means the first search already failed. Only the relaxed lap still needs searching.
    fn route_with(net: &Network, l: u32, d: &LineData, first: Option<Option<Cycle>>, limit: f64, cut: &mut bool) -> Option<[Vec<PathEntry>; 2]> {
        let inp = Self::of(net, l, d, true)?;
        let mut cr = inp.runs();
        // Only a proven failure permits relaxing the handed lap.
        if cr.no_partway {
            if let Some(cy) = first.unwrap_or_else(|| net.route_cycle(&cr)) {
                return Some(cy.runs);
            }
            cr.no_partway = false;
        } else if let Some(cy) = first {
            return cy.map(|cy| cy.runs);
        }
        if !limit.is_finite() {
            return net.route_cycle(&cr).map(|cy| cy.runs);
        }
        // Test the margin on a complete cycle. Partial paths can reach the cutoff
        // long before a losing slot closes, causing needless full searches.
        let ub = inp.slot_bound(limit);
        let margin = inp.slot_ties() + crate::track::params::DEFAULT_TURNAROUND_S as f64;
        let (cy, pruned) = net.route_cycle_bounded(&cr, (ub + margin).next_up());
        if cy.as_ref().is_some_and(|cy| cy.cost_s >= ub) {
            return net.route_cycle(&cr).map(|cy| cy.runs);
        }
        *cut = pruned;
        cy.map(|cy| cy.runs)
    }

    /// Line `l` running `d` as its cheapest cycle on existing track: `d` written by `apply_runs` (with `d.back` set;
    /// empty lap 1 is stored as None for a loop, L7). Returns false (leaving `d` as it was) where no such cycle closes.
    pub fn on_track(net: &Network, l: u32, d: &mut LineData) -> bool {
        Self::on_track_with(net, l, d, None)
    }

    pub(crate) fn on_track_with(net: &Network, l: u32, d: &mut LineData, first: Option<Option<Cycle>>) -> bool {
        let is_loop = exact_closed(&d.runs[0]);
        let Some(runs) = Self::route_with(net, l, d, first, f64::INFINITY, &mut false).filter(|rs| !rs[0].is_empty() && (is_loop || !rs[1].is_empty())) else {
            return false;
        };
        if !is_loop && net.runs_gap(false, [&runs[0], &runs[1]], &d.legacy_ends).is_some() {
            return false;
        }
        d.back = Self::apply_runs(net, l, d, runs);
        true
    }

    /// Without the line's Auto platform preferences (a waypoint edit, whose own picks may be what it moves off).
    pub fn without_plats(mut self) -> CycleInput {
        for run in &mut self.exact {
            for s in run {
                if !s.is_pinned() {
                    s.side = crate::track::runs::EXACT_ONLY;
                    s.place = None;
                }
            }
        }
        self
    }
}

/// What reversing costs a cycle, s: every change of ends costs what the train stands for it in the sim — the line's
/// turnaround (`terminus_s`), which at a stop replaces the dwell the train would stand anyway.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TurnCosts {
    /// At the end of a run or any bare end: the line's turnaround (`LineData::turnaround_s`).
    pub terminus_s: f64,
    /// The line's dwell at a stop: reversing partway at a stop replaces it (`change_ends(true)`).
    pub dwell_s: f64,
}

impl TurnCosts {
    pub fn line(net: &Network, l: u32) -> TurnCosts {
        TurnCosts { terminus_s: net.line_turn[l as usize] as f64, dwell_s: net.line_dwell[l as usize] as f64 }
    }

    /// Marginal cost of a change of ends: `terminus_s` at a bare end, or `(terminus_s - dwell_s).max(0.0)` at a stop
    /// where the train would stand its dwell anyway (clamped non-negative so A* stays admissible).
    pub fn change_ends(&self, at_stop: bool) -> f64 {
        if at_stop { (self.terminus_s - self.dwell_s).max(0.0) } else { self.terminus_s }
    }
}

/// A line's cycle to search: each run's stops in its own order, and the waypoints of each run with the index of the
/// stop before each. A circle's runs each end at their first stop; a one-way circle has no run 1 (`one_way`).
/// A train stops where a platform serves its track from the side it arrives on; each run's stop (`exact`, by stop
/// index) names the side and platform it must stop at (Pinned) or stops at now (Auto).
pub struct CycleRuns<'a> {
    pub legacy: &'a [u32],
    pub runs: [&'a [u32]; 2],
    pub vias: [&'a [(usize, HopVia)]; 2],
    pub one_way: bool,
    pub tram: bool,
    pub line: Option<u32>,
    pub turn_s: TurnCosts,
    pub exact: [&'a [RunStop]; 2],
    /// How a loop line's laps may run (open lines ignore it).
    pub lap: LapMode,
    /// Exact loop line (E10): keep no partway reversals when its handed lap had none.
    pub no_partway: bool,
}

impl CycleRuns<'_> {
    /// Whether `node` matches any mid stop (excluding ends) of run `r` by its `node` or, for an Auto stop in `exact`,
    /// its `serves` station.
    fn is_mid_stop(&self, r: usize, node: u32) -> bool {
        let stops = self.runs[r];
        if stops.len() <= 2 {
            return false;
        }
        stops[1..stops.len() - 1].iter().enumerate().any(|(j, &s)| {
            s == node || self.exact[r].get(j + 1).is_some_and(|rs| rs.node == s && rs.stand().serves == node)
        })
    }

    /// Every stop node of run `r`, including `serves` for Auto stand-in stops in `exact` (matching `Pass::stop_nodes`).
    fn stop_nodes(&self, r: usize) -> Vec<u32> {
        let mut out = self.runs[r].to_vec();
        for rs in self.exact[r].iter().skip(1) {
            let s = rs.stand().serves;
            if !out.contains(&s) {
                out.push(s);
            }
        }
        out
    }

    /// Real round-trip seconds for a cycle of `kind` priced by `cycle_cost`/`Cycle::cost_s` (`cost_s`):
    /// adds `turn_s.dwell_s` for every non-end stop visit, which `cycle_cost` omits (and `change_ends(true)`
    /// subtracts on a partway reversal at a stop). Used when comparing cycles of different `LoopKind` or stop counts.
    pub fn real_cost_s(&self, cost_s: f64, kind: LoopKind) -> f64 {
        let end_stops = if kind == LoopKind::Circle { 1 } else { 2 };
        let dwells: usize = self.runs.iter().map(|r| r.len().saturating_sub(end_stops)).sum();
        cost_s + dwells as f64 * self.turn_s.dwell_s
    }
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

/// The cheapest cycle on existing track: each run's path, its true cost, and whether the settle cap cut the search short.
#[derive(Clone, Debug, PartialEq)]
pub struct Cycle {
    pub runs: [Vec<PathEntry>; 2],
    pub cost_s: f64,
    pub capped: bool,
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
const STAND_IN_TIE_S: f64 = 0.01;

impl CycleInput {
    fn slot_ties(&self) -> f64 {
        let stops = self.runs[0].len() + self.runs[1].len();
        stops as f64 * (UNAIMED_S + AUTO_MOVE_TIE_S + STAND_IN_TIE_S)
    }

    /// Stored costs omit platform preferences and can include a reversal in each
    /// open end's turnaround that the router charges separately.
    pub(crate) fn slot_bound(&self, best: f64) -> f64 {
        let reversals = if stops_closed(&self.runs[0]) { 0.0 } else { 2.0 * self.turn_s.change_ends(false) };
        best + reversals + 2.0 * QUICKER_TIE_S + self.slot_ties()
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Layer {
    /// A stop: target `node`, optional stand-in `serves` (for Auto stand-ins), hard `(side, place)` if Pinned,
    /// and soft preferred `(side, place)` if Auto.
    Stop {
        node: u32,
        serves: u32,
        pinned: Option<(u8, Option<u8>)>,
        pref: Option<(u8, Option<u8>)>,
    },
    Via((u32, u8, u32)),
}

/// Different starts at the same entry still need different closing moves.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct State {
    start: usize,
    p: PathEntry,
    k: u16,
    lend: u8,
}

/// Left a run end with no stop or reversal since: reversing at a track end now is in the turnaround stood there.
const FRESH: u8 = 1;
/// The start took that free reversal, so reversing again at stop 0 to close the cycle is a second change of ends.
const FRESH_USED0: u8 = 2;
/// T-5426 (notes/T-5424-T-5426.md section 3.3): stop 0, which cannot turn a train (`turnless`), lent its turnaround to
/// a reversal at a turn point on a stretch next to it.
const LENT0: u8 = 4;
/// Run 0's last stop lent its turnaround so.
const LENT_K0: u8 = 8;
/// A turnaround was lent on this stretch already (cleared at each stop).
const SEG: u8 = 16;

/// A state reached at `cost` from label `prev`, over candidate `cand` where the step crossed one; `shunt` where the
/// step reversed in a shunt (`shunt.rs`), its entry the way back out of it.
struct Label {
    cost: f64,
    st: State,
    prev: Option<usize>,
    cand: Option<Candidate>,
    lays: bool,
    shunt: bool,
}

/// One search's best closed cycle: its true cost, the path with each entry's state (a shunt's in leg put back before
/// its way back), and the candidates it lays.
struct Found {
    cost: f64,
    path: Vec<State>,
    laid: Vec<Candidate>,
}

/// A queued label: its cost plus the lower bound for the rest of the cycle, tie-breaks, and its index.
struct Heap(f64, u64, u16, usize);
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
        o.0.total_cmp(&self.0).then(o.1.cmp(&self.1)).then(o.2.cmp(&self.2)).then(o.3.cmp(&self.3))
    }
}

type Part<T> = Option<Box<[T]>>;
type Exit = (PathEntry, f64);

#[derive(Default)]
struct Successors {
    moves: Part<Exit>,
    turns: Part<Exit>,
    legacy: Part<Exit>,
    ways_out: Part<Exit>,
    stubs: Part<(Exit, f64, bool, bool)>,
    shunts: Part<(Exit, f64)>,
    candidates: [Part<(PathEntry, f64, Candidate, Option<f64>)>; 2],
}

type StopNodes = [u32; 2];

fn distance_to(net: &Network, n: u32, [a, b]: StopNodes) -> f64 {
    let d = net.passage_m(n, a);
    if a == b { d } else { d.min(net.passage_m(n, b)) }
}

struct HopBounds {
    v_top: f64,
    times: HashMap<(StopNodes, StopNodes), Option<f64>>,
}

impl HopBounds {
    fn new(net: &Network) -> Self {
        let v_top = net.edge_kind.iter().map(|k| k.spec().v_cap_kmh).fold(TrackKind::Regular.spec().v_cap_kmh, f64::max) / 3.6;
        Self { v_top, times: HashMap::new() }
    }

    fn between(&mut self, net: &Network, a: StopNodes, b: StopNodes) -> Option<f64> {
        // A reverse lap can reuse even a disconnected hop. Leave room for the cycle to sum in another order.
        *self.times.entry((a.min(b), a.max(b))).or_insert_with(|| net.hop_time(a, b, self.v_top).map(|t| t * (1.0 - 1e-9)))
    }
}

impl Network {
    // Even a wrong-way stub leg must be possible here. All tracks share the piece's cuts and running times.
    fn hop_time(&self, from: StopNodes, to: StopNodes, v_top: f64) -> Option<f64> {
        use std::cmp::Reverse;
        let mut best = HashMap::new();
        let mut open = BinaryHeap::new();
        let push = |open: &mut BinaryHeap<_>, best: &mut HashMap<u32, f64>, n, time: f64| {
            let old = best.entry(n).or_insert(f64::INFINITY);
            if time < *old {
                *old = time;
                let f = time + distance_to(self, n, to) / v_top;
                // Nonnegative seconds sort in bit order.
                open.push(Reverse((f.to_bits(), n, time.to_bits())));
            }
        };
        for n in from {
            push(&mut open, &mut best, n, 0.0);
        }
        while let Some(Reverse((_, n, bits))) = open.pop() {
            let time = f64::from_bits(bits);
            if time > best[&n] {
                continue;
            }
            if to.contains(&n) {
                return Some(time);
            }
            let mut step = |e, k| {
                let (a, b) = self.part_nodes(e, k);
                let Some(d) = self.piece_tracks(e).next().and_then(|t| self.d_of(t, k)) else { return };
                push(&mut open, &mut best, if n == a { b } else { a }, time + self.d_time(d));
            };
            for &port in self.node_ports[n as usize].ends() {
                let e = port >> 1;
                step(e, self.enter_part(e, port & 1));
            }
            if let Some((e, k)) = self.cut_at(n) {
                step(e, k);
                step(e, k + 1);
            }
        }
        None
    }
}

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
    mirror: Vec<(u32, u32)>,
    /// Lap 0's crossovers, when this is lap 1: laid already, so crossing them costs nothing more.
    fixed: Vec<Candidate>,
    /// Per layer, which run ends (`LENT0`, `LENT_K0`) may lend their turnaround on the stretch holding it.
    lends: Vec<u8>,
    /// The cycle's stops.
    stop_nodes: Vec<u32>,
    /// Each layer targets the next stop at either possible node, followed by the remaining hops and stands.
    aim: Vec<(StopNodes, f64)>,
    /// The fastest any track runs, m/s: straight-line distance at it never overstates running time.
    v_top: f64,
    /// How far in a shunt reverses (`Network::shunt_m`).
    shunt_m: f64,
    /// Each piece's corridor length, m (`corridor_run`), asked once.
    room: RefCell<HashMap<u32, f64>>,
    successors: RefCell<HashMap<PathEntry, Successors>>,
    /// Each pass gets the full budget. A capped pass marks the whole search.
    cap: usize,
    settled: usize,
    capped: bool,
    cut: bool,
}

impl<'a> Pass<'a> {
    /// `prefs`: an Auto stop leans to the platform it has; off where crossovers may be laid, so none is laid just to
    /// keep it. `c` is an open line's two runs, or one lap of a loop line (`one_way`), searched as a circle lap
    /// (`circle`) or as a balloon lap. Its shunts reverse `shunt_m` in.
    fn new(net: &'a Network, c: &'a CycleRuns<'a>, cap: usize, shunt_m: f64, prefs: bool, circle: bool, mirror: &[(u32, u32)], fixed: &[Candidate], bounds: &mut HopBounds) -> Option<Pass<'a>> {
        let (mut layers, mut laps) = (vec![], vec![]);
        for r in 0..if c.one_way { 1 } else { 2 } {
            for (i, &s) in c.runs[r].iter().enumerate().skip(1) {
                layers.extend(c.vias[r].iter().filter(|v| v.0 + 1 == i && net.hop_via_live(v.1)).map(|v| Layer::Via(net.via_target(v.1))));
                let at = c.exact[r].get(i).filter(|x| x.node == s);
                let (serves, pinned, pref) = match at {
                    Some(rs) => {
                        let st = rs.stand();
                        let pref = (!rs.is_pinned() && prefs && rs.side < 2).then_some((rs.side, rs.place));
                        (st.serves, st.pinned, pref)
                    }
                    None => (s, None, None),
                };
                layers.push(Layer::Stop { node: s, serves, pinned, pref });
            }
            laps.push(layers.len().checked_sub(1)?);
        }
        let first = *c.runs[0].first()?;
        if !matches!(layers.last(), Some(&Layer::Stop { node, serves, .. }) if node == first || serves == first) || !net.node_ok(first) {
            return None;
        }
        // (run 0's last stop: the open line's far end, or the lap's own close)
        let k0 = laps[0];
        let v_top = bounds.v_top;
        // Ignoring waypoints can only shorten a hop.
        let mut aim = vec![([first; 2], 0.0); layers.len()];
        let mut next: Option<(StopNodes, f64)> = None;
        for k in (0..layers.len()).rev() {
            if let Layer::Stop { node: s, serves, .. } = layers[k] {
                let nodes = [s, serves];
                let on = match next {
                    Some((target, rest)) => bounds.between(net, nodes, target)? + rest,
                    None => 0.0,
                };
                let stand = if !circle && (k == k0 || k == layers.len() - 1) { c.turn_s.terminus_s } else { 0.0 };
                next = Some((nodes, on + stand));
            }
            aim[k] = next?;
        }
        let first_stop = layers.iter().position(|l| matches!(l, Layer::Stop { .. }))?;
        // (the stretch holding layer k ends at stop `ends[k]`, counted among the stop layers: stop 0 touches the first
        // stretch and the last, run 0's last stop the stretches either side of it)
        let stop_at: Vec<usize> = (0..layers.len()).filter(|&k| matches!(layers[k], Layer::Stop { .. })).collect();
        let i0 = stop_at.iter().position(|&k| k == k0)?;
        let last_stretch = stop_at.len().checked_sub(2).map_or(0, |i| stop_at[i] + 1);
        // (a balloon lap has one run end, its first stop, lending on both stretches touching it)
        let (lend0, lend_k0) = (!circle && net.turnless(first), !circle && !c.one_way && c.runs[0].last().is_some_and(|&s| net.turnless(s)));
        let lends = (0..layers.len())
            .map(|k| {
                let i = stop_at.iter().position(|&s| s >= k).unwrap_or(0);
                (if lend0 && (i == 0 || i + 1 == stop_at.len()) { LENT0 } else { 0 }) | if lend_k0 && (i == i0 || i == i0 + 1) { LENT_K0 } else { 0 }
            })
            .collect();
        let stop_nodes = stop_at.iter().flat_map(|&k| if let Layer::Stop { node, serves, .. } = layers[k] { vec![node, serves] } else { vec![] }).collect();
        let mut hop_start = Vec::with_capacity(layers.len());
        let mut hs = 0;
        for (k, l) in layers.iter().enumerate() {
            hop_start.push(hs);
            if matches!(l, Layer::Stop { .. }) {
                hs = k + 1;
            }
        }
        Some(Pass {
            net,
            c,
            layers,
            hop_start,
            k0,
            first_stop,
            last_stretch,
            circle,
            mirror: mirror.to_vec(),
            fixed: fixed.to_vec(),
            lends,
            stop_nodes,
            aim,
            v_top,
            shunt_m,
            room: RefCell::default(),
            successors: RefCell::default(),
            cap,
            settled: 0,
            cut: false,
            capped: false,
        })
    }

    fn barred(&self, p: PathEntry) -> bool {
        self.net.edge_barred(path_edge(p), self.c.tram) || self.mirror.contains(&self.net.path_nodes(p))
    }

    /// `k` moved on past the waypoints entry `p` runs over.
    fn past_vias(&self, p: PathEntry, mut k: usize) -> usize {
        while let Some(Layer::Via(t)) = self.layers.get(k) {
            if !self.net.via_hits(*t, p) {
                break;
            }
            k += 1;
        }
        k
    }

    /// Only the unfinished hop uses straight-line distance. Later hops can follow the undirected track
    /// without paying for turns or observing track directions.
    fn rest(&self, st: &State) -> f64 {
        let (n, rest) = self.aim[st.k as usize];
        distance_to(self.net, self.net.path_nodes(st.p).1, n) / self.v_top + rest
    }

    /// Where a train arriving on `st` goes on through its node and what each costs on top of running it, as (entry,
    /// cost, candidate, whether it reverses, whether it shunts): every move, and where it may reverse (`turn_s` its
    /// cost) every turn, stub turn and, with candidates on (`with`: whether the turnaround is already stood, and the
    /// candidates), candidate turn. Where it may reverse partway (`shunt` its cost), each shunt past its switch
    /// (`shunt.rs`), as one step to its way back costing that and its legs over running it whole, flagged (the last
    /// field) so the path puts its in leg back. When `from_shunt` is true (`st` is a shunt's way back), first-leg
    /// wrong-way exits (`stub_shunt_out`) cost 0.
    #[allow(clippy::type_complexity)]
    fn next(&self, parts: &mut Successors, st: PathEntry, turn_s: Option<f64>, with: Option<(bool, &Candidates)>, shunt: Option<f64>, from_shunt: bool, legacy: bool) -> Vec<(Exit, f64, Option<Candidate>, bool, bool)> {
        let net = self.net;
        let exit = |q| (!self.barred(q) && net.entry_d(q).is_some()).then(|| (q, net.entry_time(q)));
        let moves = parts.moves.get_or_insert_with(|| net.moves_from(st).filter_map(|(q, _)| exit(q)).collect());
        let mut out: Vec<_> = moves.iter().map(|&q| (q, 0.0, None, false, false)).collect();
        if let Some(tc) = turn_s {
            let turns = parts.turns.get_or_insert_with(|| net.turns_from(st).filter_map(|(q, _)| exit(q)).collect());
            out.extend(turns.iter().map(|&q| (q, tc, None, true, false)));
            if legacy {
                let exits = parts.legacy.get_or_insert_with(|| net.piece_tracks(path_edge(st)).filter_map(|t| {
                    let q = with_part(net.track_entry(t, 1 - path_dir(st)), path_part(st));
                    net.track_of(q)?;
                    exit(q)
                }).collect());
                out.extend(exits.iter().map(|&q| (q, tc, None, true, false)));
            }
        }
        if from_shunt {
            let ways = parts.ways_out.get_or_insert_with(|| net.stub_shunt_out(st).filter_map(exit).collect());
            out.extend(ways.iter().map(|&q| (q, 0.0, None, false, false)));
        }
        // Include reversals even if the first state here cannot turn. Their price belongs to the state.
        let stubs = parts.stubs.get_or_insert_with(|| {
            net.stub_steps(st, Some(0.0)).filter_map(|(q, _, slow)| {
                Some((exit(q)?, slow, net.turns_back(st, q), net.stub_shunt_out_ok(st, q)))
            }).collect()
        });
        out.extend(stubs.iter().filter(|x| !(from_shunt && x.3)).filter_map(|&(q, slow, rev, _)| {
            Some((q, if rev { turn_s? } else { slow }, None, rev, false))
        }));
        if let (Some((free, off)), Some(tc)) = (with, turn_s) {
            // (a far-flavour candidate reverses at its bare end R rather than at the platform, so it pays the bare price)
            out.extend(self.cands(parts, st, true, off).filter_map(|(q, s, cand, time)| {
                let rev_s = if cand.far.is_some() { if free { 0.0 } else { self.c.turn_s.change_ends(false) } } else { tc };
                Some(((q, time?), rev_s + s, Some(cand), true, false))
            }));
        }
        if let Some(tc) = shunt {
            let e = self.shunt_m;
            let shunts = parts.shunts.get_or_insert_with(|| net.shunts_from(st).filter_map(|h0| {
                let (legs, rem) = net.shunt_walk(h0, e, &self.stop_nodes, |p| self.barred(p))?;
                let back0 = net.shunt_back(h0)?;
                let last = *legs.last()?;
                let back_last = net.shunt_back(last)?;
                let mut total = net.shunt_time(last, rem) + net.shunt_time(back_last, rem);
                for &h in &legs[..legs.len() - 1] {
                    total += net.entry_time(h) + net.entry_time(net.shunt_back(h)?);
                }
                Some((exit(back0)?, total))
            }).collect());
            out.extend(shunts.iter().map(|&(q, total)| (q, tc + total - q.1, None, true, true)));
        }
        out
    }

    /// Whether a train arriving on `st` stops at `layer`, returning its tie-break penalty (s) if so:
    /// Pinned stops require exact `(node, side, place)`; Auto stops accept any serving platform of `node` (or `serves`
    /// for a stand-in) with a tiny penalty for moving off their current `(side, place)`.
    fn stops(&self, st: PathEntry, layer: Layer) -> Option<f64> {
        let Layer::Stop { node, serves, pinned, pref } = layer else { return None };
        let (arr, side, place) = stand_at(self.net, &Stand { node, serves, pinned }, st)?;
        if pinned.is_some() {
            return Some(0.0);
        }
        let matches_pref = pref.is_none_or(|(pr_s, pr_pl)| side == pr_s && pr_pl.is_none_or(|pl| place.is_none_or(|x| x == pl)));
        // (no platform of its own here: gentle tie-break toward the aimed platform, smaller than crossover differences)
        let unaimed = if pref.is_none_or(|p| p.1.is_none()) && !self.net.aimed_platform(arr, side, st, self.c.line) { UNAIMED_S } else { 0.0 };
        if serves != node {
            Some(if arr == serves { unaimed } else if matches_pref { STAND_IN_TIE_S + unaimed } else { AUTO_MOVE_TIE_S })
        } else {
            Some(if matches_pref { unaimed } else { AUTO_MOVE_TIE_S })
        }
    }

    /// The cheapest cycle under `ub` s closing onto its own start, with the candidates of `with`, those
    /// `prepaid` free to cross.
    fn search(&mut self, starts: &[PathEntry], with: Option<&Candidates>, prepaid: &[Candidate], ub: f64) -> Option<Found> {
        self.settled = 0;
        let net = self.net;
        let mut labels: Vec<Label> = vec![];
        let mut best_at: HashMap<State, usize> = HashMap::new();
        let mut heap = BinaryHeap::new();
        let cut = std::cell::Cell::new(false);
        let push = |labels: &mut Vec<Label>, heap: &mut BinaryHeap<Heap>, best_at: &mut HashMap<State, usize>, l: Label, f: f64| {
            if f >= ub {
                cut.set(true);
                return;
            }
            if best_at.get(&l.st).is_some_and(|&i| (labels[i].cost, labels[i].lays) <= (l.cost, l.lays)) {
                return;
            }
            best_at.insert(l.st, labels.len());
            heap.push(Heap(f, l.st.p.app_order(), l.st.k, labels.len()));
            labels.push(l);
        };
        for (start, &p) in starts.iter().enumerate().filter(|(_, p)| !self.barred(**p)) {
            let lend = if self.circle || net.track_of(p).is_none() { 0 } else { FRESH };
            let st = State { start, p, k: self.past_vias(p, 0) as u16, lend };
            let cost = net.entry_time(p);
            push(&mut labels, &mut heap, &mut best_at, Label { cost, st, prev: None, cand: None, lays: false, shunt: false }, cost + self.rest(&st));
        }
        let mut best: Option<((f64, bool, usize), usize, Option<Candidate>)> = None;
        while let Some(Heap(f, _, _, i)) = heap.pop() {
            let (cost, st, from_shunt) = (labels[i].cost, labels[i].st, labels[i].shunt);
            if best_at[&st] != i {
                continue;
            }
            if best.as_ref().is_some_and(|&((price, ..), ..)| f > price) {
                break;
            }
            if self.settled == self.cap {
                self.capped = true;
                break;
            }
            self.settled += 1;
            let ku = st.k as usize;
            let stop_tie = self.stops(st.p, self.layers[ku]);
            let at_stop = stop_tie.is_some();
            // (a run's end: the train stands its turnaround there whether it reverses there or further on)
            let end = at_stop && !self.circle && (ku == self.k0 || ku == self.layers.len() - 1);
            let stand = stop_tie.unwrap_or(0.0) + if end { self.c.turn_s.terminus_s } else { 0.0 };
            let fresh = st.lend & FRESH != 0;
            let n = net.path_nodes(st.p).1;
            // (a stop of the cycle reached out of its order is no track end the run runs on to)
            let bare = if fresh && !self.stop_nodes.contains(&n) { 0.0 } else { self.c.turn_s.change_ends(false) };
            // (a reversal off the stops: at a track end, or where a run end that cannot turn lends its turnaround)
            let free_lent = self.lends[ku] & !st.lend;
            let lend_ok = !at_stop && free_lent != 0 && st.lend & SEG == 0;
            let lent = lend_ok && !(net.turn_end(n) && bare == 0.0) && net.turn_point(st.p);
            // (off the stops: a circle lap never reverses on a stretch touching stop 0, and with `no_partway` an exact
            // loop lap reverses only as its run end's turn)
            let locked = self.circle && (ku <= self.first_stop || ku >= self.last_stretch);
            let off_stop = !locked && (bare == 0.0 || !self.c.no_partway);
            let used0 = st.lend & FRESH_USED0;
            // (a run end's turn, unless the way out of stop 0 took it already)
            let end_turn = !self.circle && (ku == self.k0 || ku + 1 == self.layers.len()) && used0 == 0;
            let may_turn = end_turn || !self.c.no_partway;
            let turn_s = if at_stop {
                may_turn.then_some(if end { 0.0 } else { self.c.turn_s.change_ends(true) })
            } else if lent {
                Some(0.0)
            } else if net.turn_end(n) && off_stop {
                Some(bare)
            } else {
                None
            };
            // (a crossover is laid to turn at a stop or where the turnaround is already stood, never for a bare
            // reversal partway)
            let free = if at_stop { end } else { turn_s == Some(0.0) };
            let with_turn = with.filter(|_| at_stop || free);
            // (only a step that stops leaves its layer)
            let close = ku + 1 == self.layers.len();
            // (a shunt is a reversal off the stops, free as a fresh run-end turn or lent turnaround)
            let shunt = (!at_stop && !locked && (lend_ok || off_stop)).then_some(if lend_ok { 0.0 } else { bare });
            let mut successors = self.successors.borrow_mut();
            let parts = successors.entry(st.p).or_default();
            let legacy = !self.c.one_way && end && matches!(self.layers[ku], Layer::Stop { node, serves, .. }
                if self.c.legacy.contains(&node) || self.c.legacy.contains(&serves));
            #[allow(clippy::type_complexity)]
            let mut steps: Vec<(PathEntry, f64, Option<Candidate>, usize, bool, bool)> = self
                .next(parts, st.p, turn_s, with_turn.map(|o| (free, o)), shunt, from_shunt, legacy)
                .into_iter()
                .map(|((q, time), x, c, rev, sh)| (q, stand + x + time, c, if at_stop { ku + 1 } else { ku }, rev, sh))
                .collect();
            // (a candidate crossover on `st`'s piece, crossed before it arrives: still in its layer, its entry run already)
            if let Some(off) = with {
                // (not off a stub turn's wrong-way leg: a crossover there is a turnback laid away from any stop)
                if !off.turns_only && net.track_of(st.p).is_some() {
                    steps.extend(self.cands(parts, st.p, false, off).map(|(q, s, c, _)| (q, s, Some(c), ku, false, false)));
                }
                // (an entry crossing behind a stop's platform to turn into it reverses there)
                if !at_stop && !self.circle && may_turn {
                    steps.extend(self.into_cands(parts, st.p, ku, off).into_iter().map(|(q, s, c)| (q, s + net.entry_time(q), Some(c), ku + 1, true, false)));
                }
            }
            drop(successors);
            let lent_bits = st.lend & (LENT0 | LENT_K0);
            let hop0 = self.hop_start[ku];
            for (q, run_s, cand, k2, rev, shunt) in steps {
                // Within a hop that has passed a waypoint, never repeat a directed `(piece, part, dir)` segment
                // (so a wrong-way one-way waypoint cannot be reached by a giant loop).
                if k2 == ku && hop0 < ku {
                    let seg = (path_edge(q), path_part(q), path_dir(q));
                    let same_piece_cand = cand.is_some() && seg == (path_edge(st.p), path_part(st.p), path_dir(st.p));
                    if !same_piece_cand {
                        let mut j = Some(i);
                        let mut repeat = false;
                        while let Some(idx) = j {
                            let l = &labels[idx];
                            if (l.st.k as usize) < hop0 {
                                break;
                            }
                            if (path_edge(l.st.p), path_part(l.st.p), path_dir(l.st.p)) == seg {
                                repeat = true;
                                break;
                            }
                            j = l.prev;
                        }
                        if repeat {
                            continue;
                        }
                    }
                }
                let cand = cand.filter(|c| !self.fixed.contains(c));
                let lays = labels[i].lays || cand.is_some();
                let c2 = cost + run_s + cand.filter(|c| !prepaid.contains(c)).map_or(0.0, |_| XO_TIE_S);
                if close && k2 > ku {
                    // (closing onto the entry it left on, already run; a circle carries straight on)
                    let c2 = c2 - net.entry_time(q) + if used0 != 0 && rev { self.c.turn_s.change_ends(false) } else { 0.0 };
                    if q != starts[st.start] || (self.circle && !net.moves_from(st.p).any(|(m, _)| m == q)) {
                        continue;
                    }
                    let rank = (c2, lays, st.start);
                    if c2 >= ub {
                        cut.set(true);
                    } else if best.as_ref().is_none_or(|b| rank < b.0) {
                        best = Some((rank, i, cand));
                    }
                    continue;
                }
                // (FRESH lasts from a run end's stop to the first reversal or stop; a free reversal on the way out of
                // stop 0 is remembered for the close; a lent turnaround takes the lowest end still free to lend and
                // closes its stretch to another)
                let lend = if at_stop {
                    lent_bits | used0 | if end && !rev { FRESH } else { 0 }
                } else if !rev && k2 == ku {
                    // (passing one of the cycle's stops, not stopping there, ends the run on from a run end too)
                    if self.stop_nodes.contains(&n) { st.lend & !FRESH } else { st.lend }
                } else if (lent || shunt) && lend_ok && bare != 0.0 && rev && k2 == ku {
                    lent_bits | used0 | SEG | (free_lent & free_lent.wrapping_neg())
                } else {
                    let seg = if k2 == ku { st.lend & SEG } else { 0 };
                    // (a free fresh reversal, `bare == 0.0`, takes its run end's turnaround and any lend on that end,
                    // matching `end_turns_on`; a paid one leaves stop 0's close free)
                    let free_fresh = fresh && rev && k2 == ku && bare == 0.0;
                    let end_lent = if free_fresh { self.lends[ku] & if ku <= self.first_stop { LENT0 } else { LENT_K0 } } else { 0 };
                    lent_bits | end_lent | used0 | seg | if free_fresh && ku <= self.first_stop { FRESH_USED0 } else { 0 }
                };
                let st2 = State { start: st.start, p: q, k: self.past_vias(q, k2) as u16, lend };
                push(&mut labels, &mut heap, &mut best_at, Label { cost: c2, st: st2, prev: Some(i), cand, lays, shunt }, c2 + self.rest(&st2));
            }
        }
        self.cut |= cut.get();
        #[cfg(test)]
        SEARCH_COUNTS.with(|counts| {
            let (settled, capped, proposals) = counts.get();
            counts.set((settled + self.settled, capped + usize::from(self.settled == self.cap), proposals));
        });
        let ((cost, ..), i, last) = best?;
        let (mut path, mut uses): (Vec<State>, Vec<Candidate>) = (vec![], last.into_iter().collect());
        let mut at = Some(i);
        while let Some(j) = at {
            path.push(labels[j].st);
            if labels[j].shunt {
                // (reconstruct the shunt's in-legs and out-legs through any plain joints; reversed below into
                // [h_0, .., h_{m-1}, back_{m-1}, .., back_0])
                let h0 = net.shunt_back(labels[j].st.p)?;
                let (legs, _) = net.shunt_walk(h0, self.shunt_m, &self.stop_nodes, |p| self.barred(p))?;
                for &h in &legs[1..] {
                    path.push(State { p: net.shunt_back(h)?, ..labels[j].st });
                }
                for &h in legs.iter().rev() {
                    path.push(State { p: h, ..labels[j].st });
                }
            }
            uses.extend(labels[j].cand);
            at = labels[j].prev;
        }
        path.reverse();
        uses.reverse();
        let (laid, more) = propose::recount(&uses, prepaid);
        Some(Found { cost: cost + more, path, laid })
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
    static SEARCH_COUNTS: std::cell::Cell<(usize, usize, usize)> = const { std::cell::Cell::new((0, 0, 0)) };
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
    /// the note) unless `Cycle::capped`, except through waypoints (no repeated segment after one). An Auto stop leans
    /// 0.05 s (`AUTO_MOVE_TIE_S`) to the platform it has.
    pub fn route_cycle(&self, c: &CycleRuns) -> Option<Cycle> {
        self.route_cycle_in(c, None, CYCLE_SETTLE_MAX, f64::INFINITY).map(|p| p.cycle)
    }

    /// `route_cycle` bounded to cycles with `cost_s < ub` (router seconds, tie-breaks included): returns the same cycle
    /// as `route_cycle` when it beats `ub`, and `None` otherwise (unless the unbounded search hits `CYCLE_SETTLE_MAX`).
    pub fn route_cycle_under(&self, c: &CycleRuns, ub: f64) -> Option<Cycle> {
        self.route_cycle_bounded(c, ub).0
    }

    #[cfg(test)]
    pub(crate) fn take_search_counts() -> (usize, usize, usize) {
        SEARCH_COUNTS.with(|counts| counts.take())
    }

    fn route_cycle_bounded(&self, c: &CycleRuns, ub: f64) -> (Option<Cycle>, bool) {
        #[cfg(test)]
        let ub = if bound_mode() == Bound::Off { f64::INFINITY } else { ub };
        let mut cut = false;
        let cycle = self.route_cycle_search(c, None, CYCLE_SETTLE_MAX, ub, &mut cut).map(|p| p.cycle);
        // Either can admit a balloon up to one dwell above the limit.
        cut |= cycle.as_ref().is_some_and(|cy| cy.cost_s >= ub);
        (cycle.filter(|cy| cy.cost_s < ub), cut)
    }

    /// Cheapest full cycle of `route_cycle` (falling back to `propose_cycle` when no existing-track cycle closes)
    /// over bare stop lists `runs` (no platform preferences; passes `vias`, already settled for `runs`): open orders
    /// pass `[r0, r1]`, closed orders pass `[stops, &[]]` (`LapMode::Circle` first when closing/keeping a circle, else
    /// `Either`).
    pub fn plain_cycle(&self, runs: [&[u32]; 2], line: Option<u32>, vias: &[crate::track::vias::Via]) -> Option<Cycle> {
        if runs[0].len() < 2 { return None; }
        let closed = stops_closed(runs[0]);
        let one_way = closed && runs[1].is_empty();
        if !one_way && runs[1].len() < 2 { return None; }
        let line = line.filter(|&l| self.line_ok(l));
        let vias_of = |s: &[u32], r: u8| -> Vec<(usize, HopVia)> {
            self.hop_vias(s, vias, r).iter().map(|v| (v.hop_idx as usize, v.hop_via())).collect()
        };
        let (v0, v1) = (vias_of(runs[0], 0), if one_way { vec![] } else { vias_of(runs[1], 1) });
        let tram = self.stops_tram(runs[0]) || self.stops_tram(runs[1]);
        let turn_s = line.map_or(
            TurnCosts { terminus_s: crate::track::params::DEFAULT_TURNAROUND_S as f64, dwell_s: crate::track::params::DEFAULT_DWELL_S as f64 },
            |l| TurnCosts::line(self, l),
        );
        let prefer_circle = closed && line.is_some_and(|l| !stops_closed(self.line_stops(l)) || self.line_kind[l as usize] == LoopKind::Circle);
        let try_lap = |lap: LapMode| {
            let cr = CycleRuns {
                legacy: line.map_or(&[][..], |l| self.line_legacy_ends(l)),
                runs, vias: [&v0, &v1], one_way, tram, line, turn_s,
                exact: [&[], &[]], lap, no_partway: false,
            };
            self.route_cycle(&cr).or_else(|| self.propose_cycle(&cr, &mut Candidates::default()).map(|p| p.cycle)).filter(|cy| !cy.runs[0].is_empty())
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
        let turn_s = TurnCosts {
            terminus_s: crate::track::params::DEFAULT_TURNAROUND_S as f64,
            dwell_s: crate::track::params::DEFAULT_DWELL_S as f64,
        };
        let cr = CycleRuns {
            legacy: &[],
            runs, vias: [&[], &[]], one_way, tram, line: None, turn_s,
            exact: [&[], &[]], lap: LapMode::Either, no_partway: false,
        };
        self.route_cycle(&cr).map(|cy| { let [p, _] = cy.runs; p }).filter(|p| !p.is_empty())
    }

    /// `route_cycle` / `propose_cycle` settling at most `cap` states in each search. A loop line is routed one lap at a
    /// time (L1, L4): lap 0 in the mode `c.lap` asks, then, when lap 1 is asked for (`!c.one_way && stops_closed(c.runs[1])`),
    /// lap 1 in lap 0's kind and the other way around (L6), with lap 0's crossovers laid already; if lap 1 fails, no
    /// cycle is returned (E26). Each search starts from the candidates `cands` disables; those the kept searches disable
    /// go back to it.
    fn route_cycle_in(&self, c: &CycleRuns, cands: Option<&mut Candidates>, cap: usize, ub: f64) -> Option<Proposal> {
        self.route_cycle_search(c, cands, cap, ub, &mut false)
    }

    fn route_cycle_search(&self, c: &CycleRuns, cands: Option<&mut Candidates>, cap: usize, ub: f64, cut: &mut bool) -> Option<Proposal> {
        #[cfg(test)]
        if cands.is_some() {
            SEARCH_COUNTS.with(|counts| {
                let (settled, capped, proposals) = counts.get();
                counts.set((settled, capped, proposals + 1));
            });
        }
        #[cfg(test)]
        crate::track::scans::note(crate::track::scans::Scan::RouteCycle);
        let base = cands.as_deref().cloned();
        let mut bounds = HopBounds::new(self);
        // (every lap shunts as far in as the line does: from its forward stops, as the line check and timing)
        let e = self.shunt_m(c.runs[0]);
        let (prop, disabled) = if !(c.one_way || stops_closed(c.runs[0])) {
            self.search_one(c, false, &[], &[], base, cap, e, ub, cut, &mut bounds)?
        } else {
            let lap = |r: usize| CycleRuns { legacy: &[], runs: [c.runs[r], &[]], vias: [c.vias[r], &[]], exact: [c.exact[r], &[]], one_way: true, ..*c };
            let (lap0, lap1) = (lap(0), lap(1));
            let (l0, d0, l0_balloon) = self.route_lap(&lap0, c.lap, &[], &[], base.as_ref(), cap, e, ub, cut, &mut bounds)?;
            if !c.one_way && !(l0_balloon && c.lap == LapMode::Either) {
                if !stops_closed(c.runs[1]) {
                    return None;
                }
                let rem = ub - l0.cycle.cost_s;
                if rem <= 0.0 {
                    *cut = true;
                    return None;
                }
                let mode = if l0_balloon { LapMode::Balloon } else { LapMode::Circle };
                let (l1, d1, _) = self.route_lap(&lap1, mode, &self.mirror_of(&l0.cycle.runs[0]), &l0.laid, base.as_ref(), cap, e, rem, cut, &mut bounds)
                    .filter(|(l1, _, _)| l1.cycle.runs[0] != l0.cycle.runs[0])?;
                let [r0, _] = l0.cycle.runs;
                let [r1, _] = l1.cycle.runs;
                let p = Proposal {
                    cycle: Cycle { runs: [r0, r1], cost_s: l0.cycle.cost_s + l1.cycle.cost_s, capped: l0.cycle.capped || l1.cycle.capped },
                    laid: l0.laid.into_iter().chain(l1.laid).collect(),
                };
                (p, d0.into_iter().chain(d1).collect())
            } else {
                (l0, d0)
            }
        };
        if let Some(off) = cands {
            for x in disabled {
                if !off.disabled.contains(&x) {
                    off.disabled.push(x);
                }
            }
        }
        Some(prop)
    }

    /// L6: the directed node pairs lap 1 may not run, lap 0 being `lap`: each pair lap 0 runs, the way it runs it, but
    /// pairs it runs both ways (its stem, a tail it turns on, a spur) and a crossover it crosses with its host track
    /// beside it (both laps of a balloon turning at a plain double-track end cross it the same way). By nodes, not
    /// tracks, so lap 1 cannot go the same way around on the track beside lap 0's.
    fn mirror_of(&self, lap: &[PathEntry]) -> Vec<(u32, u32)> {
        let pairs: Vec<(u32, u32)> = lap.iter().map(|&p| self.path_nodes(p)).collect();
        let mut shared: Vec<u32> = vec![];
        for e in lap.iter().map(|&p| path_edge(p)).filter(|&e| self.is_crossover_single(e)) {
            shared.push(e);
            shared.extend(self.crossover_host_chain(e).unwrap_or_default());
        }
        let mut out: Vec<(u32, u32)> =
            lap.iter().zip(&pairs).filter(|(&p, &(u, v))| !shared.contains(&path_edge(p)) && !pairs.contains(&(v, u))).map(|(_, &x)| x).collect();
        out.sort_unstable();
        out.dedup();
        out
    }

    /// One lap of a loop line (`c` holding it as its one run) in `mode`: the circle lap, the balloon lap, or of the two
    /// the cheaper in real seconds (circle `cost_s + dwell_s` against balloon `cost_s`), tie to the circle. A lap found
    /// in balloon mode that `lap_kind` calls a circle is dropped: circle mode finds it for less.
    #[allow(clippy::too_many_arguments)]
    fn route_lap(&self, c: &CycleRuns, mode: LapMode, mirror: &[(u32, u32)], fixed: &[Candidate], cands: Option<&Candidates>, cap: usize, e: f64, ub: f64, cut: &mut bool, bounds: &mut HopBounds) -> Option<(Proposal, Vec<Candidate>, bool)> {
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
                let (ko, kb) = (c.real_cost_s(o.0.cycle.cost_s, LoopKind::Circle), c.real_cost_s(b.0.cycle.cost_s, LoopKind::Balloon));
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
    fn search_one(&self, c: &CycleRuns, circle: bool, mirror: &[(u32, u32)], fixed: &[Candidate], mut cands: Option<Candidates>, cap: usize, e: f64, ub: f64, cut: &mut bool, bounds: &mut HopBounds) -> Option<(Proposal, Vec<Candidate>)> {
        let mut pass = Pass::new(self, c, cap, e, cands.is_none(), circle, mirror, fixed, bounds)?;
        let starts = self.cycle_starts(c.runs[0][0]);
        let f = match cands.as_mut() {
            Some(off) => pass.propose_on(&starts, off, ub),
            None => pass.search(&starts, None, &[], ub),
        };
        *cut |= pass.cut;
        let f = f?;
        let mut runs = [vec![], vec![]];
        for st in &f.path {
            runs[(st.k as usize > pass.k0) as usize].push(st.p);
        }
        Some((Proposal { cycle: Cycle { runs, cost_s: f.cost, capped: pass.capped }, laid: f.laid }, cands.map(|o| o.disabled).unwrap_or_default()))
    }

    /// T-5417: effective-seconds cost of a stored cycle `[run0, run1]` under the same cost function as `route_cycle`
    /// (running time + turnarounds + reversals + wrong-way stub cost). Used to decide if a manual crossover is faster.
    /// A loop line's is the sum of its laps' (`lap_price`).
    pub fn cycle_cost(&self, c: &CycleRuns, runs: &[Vec<PathEntry>; 2]) -> Option<f64> {
        if runs[0].is_empty() {
            return None;
        }
        let e = self.shunt_m(c.runs[0]);
        if c.one_way || stops_closed(c.runs[0]) {
            return Some(
                (0..2)
                    .filter(|&r| !runs[r].is_empty() && stops_closed(c.runs[r]))
                    .map(|r| {
                        let balloon = match c.lap {
                            LapMode::Balloon => true,
                            LapMode::Circle => false,
                            LapMode::Either => self.lap_kind(c.runs[r], &runs[r]) == LoopKind::Balloon,
                        };
                        self.lap_price(c, r, &runs[r], balloon, e)
                    })
                    .sum(),
            );
        }
        let all: Vec<PathEntry> = runs[0].iter().chain(&runs[1]).copied().collect();
        let (sn0, sn1) = (c.stop_nodes(0), c.stop_nodes(1));
        let mut cost: f64 = self.path_time(e, &sn0, &runs[0])
            + self.path_time(e, &sn1, &runs[1])
            + self.wrong_cost(e, &sn0, &runs[0])
            + self.wrong_cost(e, &sn1, &runs[1]);
        cost += c.turn_s.terminus_s;
        if !runs[1].is_empty() {
            cost += c.turn_s.terminus_s;
        }
        let et = self.open_end_turns(c.runs, [&runs[0], &runs[1]]);
        let n0 = runs[0].len();
        let total = all.len();
        for i in 0..total {
            let (p, q) = (all[i], all[(i + 1) % total]);
            let at_run_end = i + 1 == n0 || i + 1 == total;
            if !at_run_end && self.turns_back(p, q) {
                let node = self.path_nodes(p).1;
                let r = usize::from(i >= n0);
                let k = if r == 0 { i + 1 } else { i + 1 - n0 };
                if et[r].contains(&k) {
                    // (run end's own turn, already paid in terminus_s)
                } else if c.is_mid_stop(r, node) {
                    cost += c.turn_s.change_ends(true);
                } else {
                    cost += c.turn_s.change_ends(false);
                }
            }
        }
        Some(cost)
    }

    /// L3: one lap of a loop line over `stops`, as the router prices it. A balloon lap's first stop is a run end: the
    /// turnaround once, covering its close and one reversal at a track end run on to from it (with both, the second
    /// costs the turnaround), or, where it cannot turn a train (`turnless`), lent once to a turn point on a stretch
    /// touching it. A circle lap stands none. A reversal at another stop costs `change_ends(true)`, any other
    /// `change_ends(false)`. Its shunts reverse `e` m in (the line's, `shunt_m` of its forward stops).
    fn lap_price(&self, c: &CycleRuns, r: usize, lap: &[PathEntry], balloon: bool, e: f64) -> f64 {
        let stops = c.runs[r];
        let kind = if balloon { LoopKind::Balloon } else { LoopKind::Circle };
        let end_turns = self.end_turns(stops, lap, kind, lap.last().copied());
        let sn = c.stop_nodes(r);
        let mut cost: f64 = self.path_time(e, &sn, lap) + self.wrong_cost(e, &sn, lap) + if balloon { c.turn_s.terminus_s } else { 0.0 };
        for i in 0..lap.len() {
            let (p, q) = (lap[i], lap[(i + 1) % lap.len()]);
            if !self.turns_back(p, q) {
                continue;
            }
            let node = self.path_nodes(p).1;
            cost += if (i + 1 == lap.len() && balloon) || end_turns.contains(&(i + 1)) {
                0.0
            } else if c.is_mid_stop(r, node) {
                c.turn_s.change_ends(true)
            } else {
                c.turn_s.change_ends(false)
            };
        }
        cost
    }

    /// The entries a cycle may leave its first stop `n` on: every track leaving it by a port or, at an anchor, both ways
    /// along its piece, and every stub turn's first leg turning there.
    fn cycle_starts(&self, n: u32) -> Vec<PathEntry> {
        let mut out: Vec<PathEntry> = match self.cut_at(n) {
            Some((e, k)) => self.piece_tracks(e).flat_map(|t| (0..2).map(move |dir| (t, dir))).map(|(t, dir)| with_part(self.track_entry(t, dir), if dir == 0 { k + 1 } else { k })).filter(|&p| self.track_of(p).is_some()).collect(),
            None => self.node_ports[n as usize].ends().iter().flat_map(|&c| self.port_entries(c)).collect(),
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
