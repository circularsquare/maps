//! T-5415 (notes/T-5415.md section 1): one full-cycle route search in effective seconds, over existing track and the
//! crossovers that could be laid on it.
//!
//! **The rule.** A line's route is the cheapest whole cycle `run 0 -> turn -> run 1 -> turn`, its cost the running
//! time plus what each reversal really costs a train: the line's turnaround at each run's end, which it stands there
//! whether it reverses at the platform or at a track end it runs on to without stopping or reversing first (so nothing
//! more there, at either run end alike: notes/T-5424-T-5426.md Part B); its dwell and `TURN_MIN_S` partway;
//! `TURN_MIN_S` at any other bare end. A run end that cannot turn a train (`turnless`) lends its turnaround, at no
//! cost on top, to one turn point on a stretch next to it (T-5426, Part C); a train reverses nowhere else off its
//! stops, save a stub turn back at a station. Plus `XO_TIE_S` once for each unbuilt crossover it needs. No fixed penalty
//! stands in for any of them, so an existing turnback wins every near-tie inside 20 s and a distant one is just a
//! costlier cycle, never refused.
//!
//! **Loop lines** (rules L1-L4, L6; row E9 of docs/track-rules.md): each run is a lap
//! of its own, searched alone and closing back onto the entry it left on; run 0 never steps into run 1. A circle lap
//! carries straight on through its first stop, stands no turnaround, and reverses on the stretches touching its first
//! stop only at a stop. A balloon lap turns back there as an open line's run end (`FRESH`, the turnaround once, a
//! closing step that may turn). Which a lap is, is stored on the line (`LineData::balloon`). Lap 1 goes the other way around: it
//! runs no piece the way lap 0 runs it, pieces lap 0 runs both ways excepted.
//!
//! One layered A* over (entry, layer, run-end state) states, each settled once: the layers are the cycle's stops and
//! waypoints in order, so the track and side a train takes at each terminus belong to the whole cycle, not to one hop.
//! It runs once per entry leaving the first stop, existing track only first: that cost bounds
//! the passes with candidates. A state carries no set of candidates: a pass charges `XO_TIE_S` at each use of one not
//! prepaid, and a reuse pass with the cycle's candidates prepaid counts each one's tie once (section 1.4), so the costs
//! compared between cycles are their true costs. The Terminal arrival-side scissors are a Rule 1 obligation laid before
//! this search runs (T-5415b), so they are existing track here.

use super::*;
use crate::track::compile::TrackId;
use crate::track::runs::{stand_at, Stand};
use crate::track::vias::HopVia;
use std::cell::RefCell;
use std::collections::HashMap;

/// A line's cycle to search, owned (`CycleRuns` borrows it).
pub struct CycleInput {
    pub runs: [Vec<u32>; 2],
    vias: [Vec<(usize, HopVia)>; 2],
    exact: [Vec<RunStop>; 2],
    one_way: bool,
    lap: LapRules,
    tram: bool,
    line: u32,
    turn_s: TurnCosts,
}

impl CycleInput {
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
        let one_way = is_loop && (d.one_way || mode == LapMode::Balloon);
        let nodes = |r: &[RunStop]| r.iter().map(|s| s.node).collect::<Vec<u32>>();
        let rev = |s: &[u32]| s.iter().rev().copied().collect::<Vec<u32>>();
        let r0 = nodes(&d.runs[0]);
        let (hand_stops, hand_kind): (&[u32], LoopKind) = if d.loop_kind != LoopKind::None {
            (&r0, d.loop_kind)
        } else if net.line_ok(id) && net.line_kind[id as usize] != LoopKind::None {
            (net.line_stops(id), net.line_kind[id as usize])
        } else {
            (&[], LoopKind::None)
        };
        let no_partway = is_loop
            && hand_kind != LoopKind::None
            && !d.path.is_empty()
            && d.path.iter().all(|&p| net.edge_ok(path_edge(p)))
            && net.partway_reversals(hand_stops, &d.path, hand_kind, d.path.last().copied()) == 0;
        let (r1, ex1) = if one_way {
            (vec![], vec![])
        } else if is_loop && d.runs[1].is_empty() {
            (rev(&r0), vec![])
        } else if d.runs[1].len() < 2 {
            return None;
        } else {
            let r1_nodes = nodes(&d.runs[1]);
            if !is_loop && (r0.last() != r1_nodes.first() || r0.first() != r1_nodes.last()) {
                return None;
            }
            (r1_nodes, d.runs[1].clone())
        };
        let runs = [r0, r1];
        let vias = [0, 1].map(|r| net.hop_vias(&runs[r], &d.vias, r as u8).iter().map(|v| (v.hop_idx as usize, v.hop_via())).collect());
        let tram = net.stops_tram(&runs[0]) || net.stops_tram(&runs[1]) || net.path_tram(&d.path);
        let mut exact = [d.runs[0].clone(), ex1];
        crate::track::runs::share_ends(&mut exact, if is_loop { d.loop_kind } else { LoopKind::None });
        Some(CycleInput {
            vias,
            exact,
            one_way,
            lap: LapRules { mode, no_partway },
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

    pub fn runs(&self) -> CycleRuns<'_> {
        CycleRuns {
            runs: [&self.runs[0], &self.runs[1]],
            vias: [&self.vias[0], &self.vias[1]],
            one_way: self.one_way,
            tram: self.tram,
            line: Some(self.line),
            turn_s: self.turn_s,
            exact: [&self.exact[0], &self.exact[1]],
            fresh: &[],
            lap: self.lap,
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
            net.fill_first_exact_stop(&mut d.runs[0], in0, &runs[0]);
            if !runs[1].is_empty() && !balloon {
                net.fill_first_exact_stop(&mut d.runs[1], in1, &runs[1]);
            }
        }
        crate::track::runs::settle_auto(net, &mut d.runs, &runs, balloon);
        let [r0, r1] = runs;
        d.path = r0;
        d.sync_stops(net);
        (!balloon && !r1.is_empty() && net.runs_gap(is_loop, [&d.path, &r1]).is_none())
            .then(|| RoutedBack { stops: d.routed_back_stops(net, l), path: r1 })
    }

    /// Line `l`'s runs as `d` names them, routed as its cheapest cycle on existing track (`route_cycle`); writes nothing.
    /// For a loop with a no-partway handed lap (L5), searches bounded first and falls back to the kind alone.
    pub fn route(net: &Network, l: u32, d: &LineData) -> Option<[Vec<PathEntry>; 2]> {
        let inp = Self::of(net, l, d, true)?;
        let mut cr = inp.runs();
        net.route_cycle(&cr, None)
            .or_else(|| {
                if !cr.lap.no_partway {
                    return None;
                }
                cr.lap.no_partway = false;
                net.route_cycle(&cr, None)
            })
            .map(|cy| cy.runs)
    }

    /// Line `l` running `d` as its cheapest cycle on existing track: `d` written by `apply_runs` (with `d.back` set;
    /// empty lap 1 is stored as None for a loop, L7). Returns false (leaving `d` as it was) where no such cycle closes.
    pub fn on_track(net: &Network, l: u32, d: &mut LineData) -> bool {
        let is_loop = exact_closed(&d.runs[0]);
        let Some(runs) = Self::route(net, l, d).filter(|rs| !rs[0].is_empty() && (is_loop || !rs[1].is_empty())) else {
            return false;
        };
        if !is_loop && net.runs_gap(false, [&runs[0], &runs[1]]).is_some() {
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

/// What reversing costs a cycle, s (section 1.4 of the note).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TurnCosts {
    /// At the end of a run: the line's turnaround (`LineData::turnaround_s`).
    pub terminus_s: f64,
    /// The line's dwell at a stop: reversing partway costs it and `TURN_MIN_S`.
    pub dwell_s: f64,
}

impl TurnCosts {
    pub fn line(net: &Network, l: u32) -> TurnCosts {
        TurnCosts { terminus_s: net.line_turn[l as usize] as f64, dwell_s: net.line_dwell[l as usize] as f64 }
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
    pub line: Option<u32>,
    pub turn_s: TurnCosts,
    pub exact: [&'a [RunStop]; 2],
    /// The crossover singles laid in this plan, each with the stop it was laid to turn at (`NEW_XO_REUSE_MAX_M`).
    pub fresh: &'a [(u32, Option<u32>)],
    /// How a loop line's laps may run (open lines ignore it).
    pub lap: LapRules,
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
        for rs in self.exact[r] {
            let s = rs.stand().serves;
            if !out.contains(&s) {
                out.push(s);
            }
        }
        out
    }
}

/// Which kind of lap a loop line's search may return (`Network::lap_kind` says which a lap is).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LapMode {
    #[default]
    Circle,
    Balloon,
    /// Of a circle lap and a balloon lap, the one with fewer partway reversals, then less running, the balloon's
    /// turnaround at its first stop left out; a tie to the circle (Anita's calls,
    /// `DECISIONS.md`, as `carry_worth`).
    Either,
}

/// A loop line's lap search: its kind, and whether it may reverse partway (`no_partway`: only at its first stop, or
/// at a track end run on to from it, as the run end's turn).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LapRules {
    pub mode: LapMode,
    pub no_partway: bool,
}

/// The furthest a crossover laid in this plan turns trains wrong-way back to a station other than the stop it was laid
/// for, m (T-5424, Anita's Option 2). Past it that station lays its own: its 20 s tie would otherwise lose to up to
/// ~900 m of wrong-way running (`stubturn::wrong_s`), and a short line would lay one crossover for both termini. Drawn
/// and earlier crossovers have no such limit.
const NEW_XO_REUSE_MAX_M: f64 = 400.0;

/// An unbuilt crossover the cycle may use: its piece and part, the keys of the tracks it joins at its a and b ends
/// (which way the diagonal runs) and the chainage it spans there, dm. `far`: the stop a far-flavour stub turn lays it
/// past (section 2.6 of the note: the train runs on past the platform, crosses, and turns at a track end behind it).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Candidate {
    pub piece: u32,
    pub part: u32,
    pub a_key: u8,
    pub b_key: u8,
    pub s0_dm: i32,
    pub s1_dm: i32,
    pub far: Option<u32>,
}

impl Candidate {
    /// Two candidates cannot both be laid: they overlap on one track, unless together they are a scissors (the same two
    /// tracks, diagonals the other way round, the same span).
    pub fn collides(&self, o: &Candidate) -> bool {
        let overlap = self.piece == o.piece && self.part == o.part && self.s0_dm < o.s1_dm && o.s0_dm < self.s1_dm;
        let share = [self.a_key, self.b_key].iter().any(|k| *k == o.a_key || *k == o.b_key);
        let scissors = (self.a_key, self.b_key) == (o.b_key, o.a_key) && (self.s0_dm, self.s1_dm) == (o.s0_dm, o.s1_dm);
        self != o && overlap && share && !scissors
    }
}

/// The candidates one call may not use (refused by the placer, or the costlier of two that collide),
/// and whether mid-run lane-change candidates are excluded (`turns_only`).
#[derive(Clone, Debug, Default)]
pub struct Candidates {
    pub disabled: Vec<Candidate>,
    pub turns_only: bool,
}

/// The cheapest cycle: each run's path (a candidate crossed shows as two entries of one piece and part on different
/// tracks), its true cost, the candidates it lays, and whether the settle cap cut the search short.
#[derive(Clone, Debug, PartialEq)]
pub struct Cycle {
    pub runs: [Vec<PathEntry>; 2],
    pub cost_s: f64,
    pub laid: Vec<Candidate>,
    pub capped: bool,
}

/// Tiny non-negative tie-break penalty (s) when an `Auto` stop moves off its current `(side, place)`:
/// smaller than any real path-cost difference, and non-negative so A*'s heuristic stays admissible.
const AUTO_MOVE_TIE_S: f64 = 0.05;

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

/// A search state: the entry, its layer, and the run-end flags `lend`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct State {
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
    shunt: bool,
}

/// The candidates a cycle crossing `uses` (in order) lays, and what it costs over what a pass charged it: each laid
/// one's tie once, less the `XO_TIE_S` charged at each use of one not `prepaid`.
fn recount(uses: &[Candidate], prepaid: &[Candidate]) -> (Vec<Candidate>, f64) {
    let mut laid: Vec<Candidate> = vec![];
    for c in uses {
        if !laid.contains(c) {
            laid.push(*c);
        }
    }
    let charged = uses.iter().filter(|c| !prepaid.contains(c)).count();
    let more = (laid.len() as f64 - charged as f64) * XO_TIE_S;
    (laid, more)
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

/// One route_cycle call's fixed inputs.
struct Pass<'a> {
    net: &'a Network,
    c: &'a CycleRuns<'a>,
    layers: Vec<Layer>,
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
    /// For each layer, its stop or the next one's node, and the least the cycle costs from arriving there on.
    aim: Vec<(u32, f64)>,
    /// The fastest any track runs, m/s: straight-line distance at it never overstates running time.
    v_top: f64,
    /// How far in a shunt reverses (`Network::shunt_m`).
    shunt_m: f64,
    /// Each piece's corridor length, m (`corridor_run`), asked once.
    room: RefCell<HashMap<u32, f64>>,
    /// The most states the whole call settles, and how many it has.
    cap: usize,
    settled: usize,
    capped: bool,
}

impl<'a> Pass<'a> {
    /// `hard`: an Auto stop with a platform keeps it as a Pinned one does (an existing route stays put). `prefs`: an
    /// Auto stop leans to the platform it has; off where crossovers may be laid, so none is laid just to keep it.
    /// `c` is an open line's two runs, or one lap of a loop line (`one_way`), searched as a circle lap (`circle`) or
    /// as a balloon lap. Its shunts reverse `shunt_m` in.
    fn new(net: &'a Network, c: &'a CycleRuns<'a>, cap: usize, shunt_m: f64, hard: bool, prefs: bool, circle: bool) -> Option<Pass<'a>> {
        let (mut layers, mut laps) = (vec![], vec![]);
        for r in 0..if c.one_way { 1 } else { 2 } {
            for (i, &s) in c.runs[r].iter().enumerate().skip(1) {
                layers.extend(c.vias[r].iter().filter(|v| v.0 + 1 == i && net.hop_via_live(v.1)).map(|v| Layer::Via(net.via_target(v.1))));
                let at = c.exact[r].get(i).filter(|x| x.node == s);
                let (serves, pinned, pref) = match at {
                    Some(rs) => {
                        let st = rs.stand();
                        if hard && !rs.is_pinned() && rs.side < 2 && rs.place.is_some() {
                            (s, Some((rs.side, rs.place)), None)
                        } else {
                            let pref = (!rs.is_pinned() && prefs && rs.side < 2).then_some((rs.side, rs.place));
                            (st.serves, st.pinned, pref)
                        }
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
        let v_top = net.edge_kind.iter().map(|k| k.spec().v_cap_kmh).fold(TrackKind::Regular.spec().v_cap_kmh, f64::max) / 3.6;
        // (waypoints lie between stops, so the straight line from stop to stop bounds the running past them)
        let mut aim = vec![(first, 0.0); layers.len()];
        let mut next: Option<(u32, f64)> = None;
        for k in (0..layers.len()).rev() {
            if let Layer::Stop { node: s, serves, .. } = layers[k] {
                let on = next.map_or(0.0, |(n, rest)| if serves != s { rest } else { net.passage_m(s, n) / v_top + rest });
                let stand = if !circle && (k == k0 || k == layers.len() - 1) { c.turn_s.terminus_s } else { 0.0 };
                next = Some((s, on + stand));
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
        Some(Pass {
            net,
            c,
            layers,
            k0,
            first_stop,
            last_stretch,
            circle,
            mirror: vec![],
            fixed: vec![],
            lends,
            stop_nodes,
            aim,
            v_top,
            shunt_m,
            room: RefCell::default(),
            cap,
            settled: 0,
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

    /// The least the rest of the cycle costs from state `st`: straight on to its layer's next stop and from stop to
    /// stop at the fastest speed any track allows, and the turnarounds still to stand (admissible, section 1.2).
    fn rest(&self, st: &State) -> f64 {
        let (n, rest) = self.aim[st.k as usize];
        self.net.passage_m(self.net.path_nodes(st.p).1, n) / self.v_top + rest
    }

    /// The candidate crossovers from entry `p` onto each other track of its piece: on running the same way (`turn`
    /// false) at the start of `p`'s part, or turning back where `p` arrives (true; where the turnaround is already
    /// stood, `end`, a far-flavour turn costs no reversal of its own). Each with the entry it leads to, its running time, and the
    /// candidate.
    fn cands(&self, p: PathEntry, turn: bool, end: bool, off: &Candidates) -> Vec<(PathEntry, f64, Candidate)> {
        let net = self.net;
        let (e, part, dir) = (path_edge(p), path_part(p), path_dir(p));
        let (Some(t1), Some(d)) = (net.entry_track(p), net.entry_d(p)) else { return vec![] };
        if net.edge_tracks[e as usize] < 2 {
            return vec![];
        }
        let recs = &net.edge_recs[e as usize];
        let (k1, v) = (net.track(t1).key, net.v_cap(e).min(AUTO_XO_V).max(1.0));
        let (w0, w1, _) = net.d_window(d);
        let (u, v_node) = net.path_nodes(p);
        let bounded = |n: u32| net.platform_len(n) > 0 || net.turn_end(n);
        let room = if bounded(u) && bounded(v_node) {
            (w1 - w0 - net.platform_reach(u) - net.platform_reach(v_node)).max(0.0)
        } else {
            *self.room.borrow_mut().entry(e).or_insert_with(|| net.corridor_run(e).len)
        };
        let m = if turn { 1 - dir } else { dir };
        let mut out = vec![];
        for t2 in net.piece_tracks(e).filter(|&t| t != t1) {
            let q = with_part(net.track_entry(t2, m), part);
            if net.track_of(q) != Some(t2) || self.barred(q) {
                continue;
            }
            let k2 = net.track(t2).key;
            let gap = recs.slot_of(k1).zip(recs.slot_of(k2)).map_or(TRACK_PITCH_M, |(a, b)| a.abs_diff(b) as f64 * TRACK_PITCH_M);
            // (the fastest S the corridor holds, down to the kind's tightest; it spans only the tightest S, all the
            // placer is sure to need, so two turns in one short part do not collide where the placer fits both)
            let r_min = net.edge_kind[e as usize].spec().min_radius;
            let tight = geom::s_len(gap, geom::curve_speed(r_min));
            if tight <= room {
                let fit = v.min(geom::curve_speed(geom::s_radius(room, gap)));
                let len = geom::s_len(gap, fit);
                // (a turn's crossover lies behind where it arrives, a run's at the start of its part: either way at the end
                // of the part `q` leaves from)
                let (s0, s1) = if m == 1 { (w1 - tight, w1) } else { (w0, w0 + tight) };
                let (a_key, b_key) = if m == 0 { (k1, k2) } else { (k2, k1) };
                let cand = Candidate { piece: e, part, a_key, b_key, s0_dm: (s0 * 10.0).round() as i32, s1_dm: (s1 * 10.0).round() as i32, far: None };
                if !off.disabled.contains(&cand) {
                    out.push((q, len / fit, cand));
                }
            }
            if turn {
                let reverse = if end { 0.0 } else { TURN_MIN_S };
                out.extend(self.far_cand(p, t2, off).map(|(c, s)| (q, s + reverse, c)));
            }
        }
        out
    }

    /// The far-flavour turn of a train arriving on `p` at its stop onto track `t2` there (section 2.6 of the note): it
    /// runs on past the platform, crosses onto `t2` against its way and runs it wrong-way to a track end R, turns, and
    /// comes back on it its own way. The candidate where the corridor past the platform first holds the tightest S, and
    /// the running there and back, over the S and wrong-way (`stubturn::wrong_s`; the reversal at R is the caller's).
    fn far_cand(&self, p: PathEntry, t2: TrackId, off: &Candidates) -> Option<(Candidate, f64)> {
        let net = self.net;
        let (n, e, dir) = (net.path_nodes(p).1, path_edge(p), path_dir(p));
        let recs = &net.edge_recs[e as usize];
        let t1 = net.entry_track(p)?;
        let mut slots = [recs.slot_of(net.track(t1).key)? as usize, recs.slot_of(net.track(t2).key)? as usize];
        let reach = net.platform_reach(n);
        // (where the walk starts: piece, the end it runs towards, chainage from the platform's far end)
        let (mut piece, mut toward, mut s) = match net.anchor_of(n) {
            Some((ae, mid)) if ae == e => (e, 1 - dir as usize, if dir == 0 { mid + reach } else { mid - reach }),
            _ => {
                let (o, which, a) = net.track_step(e, 1 - dir as usize, slots[0], Through::Plain)?;
                let (_, _, b) = net.track_step(e, 1 - dir as usize, slots[1], Through::Plain)?;
                slots = [a, b];
                let len = net.edge_len[o as usize];
                (o, 1 - which, if which == 0 { reach.min(len) } else { (len - reach).max(0.0) })
            }
        };
        let gap = slots[0].abs_diff(slots[1]) as f64 * TRACK_PITCH_M;
        let (mut dist, mut wrong, mut at, mut seen) = (0.0, 0.0, None, vec![]);
        loop {
            let len = net.edge_len[piece as usize];
            if net.edge_tracks[piece as usize] < 2 || !(0.0..=len).contains(&s) || seen.contains(&piece) {
                return None;
            }
            seen.push(piece);
            let room = if toward == 1 { len - s } else { s };
            let tight = geom::s_len(gap, geom::curve_speed(net.edge_kind[piece as usize].spec().min_radius));
            if at.is_none() && room >= tight {
                let (s0, s1) = if toward == 1 { (s, s + tight) } else { (s - tight, s) };
                let part = net.anchors_by_record(piece).iter().filter(|a| a.1 < s0.min(s1) + 1e-6).count() as u32;
                let r = &net.edge_recs[piece as usize].recs();
                let (k1, k2) = (r[slots[0]].key, r[slots[1]].key);
                let (a_key, b_key) = if toward == 1 { (k1, k2) } else { (k2, k1) };
                at = Some((Candidate { piece, part, a_key, b_key, s0_dm: (s0 * 10.0).round() as i32, s1_dm: (s1 * 10.0).round() as i32, far: Some(n) }, tight, net.v_cap(piece).max(1.0)));
            }
            dist += room;
            // (`t2` is run here away from the platform; only where it does not run that way is it run wrong-way)
            let mid = if toward == 1 { s + room / 2.0 } else { s - room / 2.0 };
            let part = net.anchors_by_record(piece).iter().filter(|a| a.1 < mid).count() as u32;
            let away = with_part(entry(piece, net.edge_recs[piece as usize].recs()[slots[1]].key, 1 - toward as u32), part);
            if net.track_of(away).is_none() {
                wrong += room;
            }
            let node = net.end_node(piece, toward as u32);
            if net.platform_len(node) > 0 {
                return None;
            }
            if net.turn_end(node) {
                break;
            }
            let (o, which, a) = net.track_step(piece, toward, slots[0], Through::Plain)?;
            let (_, _, b) = net.track_step(piece, toward, slots[1], Through::Plain)?;
            (piece, toward, slots) = (o, 1 - which, [a, b]);
            s = if which == 0 { 0.0 } else { net.edge_len[o as usize] };
        }
        let (cand, len, v) = at?;
        (!off.disabled.contains(&cand)).then_some((cand, 2.0 * dist / v + len / v + crate::track::stubturn::wrong_s(wrong)))
    }

    /// A train on `st` reaching layer `ku`'s stop where only another track has its platform: it crosses onto that track
    /// behind the platform (the facing diagonal of the turn there), runs in against its way, stops, and leaves on it its
    /// own way. Each with the entry it leaves on, what the stop, the turn and the S cost, and the candidate.
    fn into_cands(&self, st: PathEntry, ku: usize, off: &Candidates) -> Vec<(PathEntry, f64, Candidate)> {
        let net = self.net;
        let Layer::Stop { node: n, pinned: aim, .. } = self.layers[ku] else { return vec![] };
        let Some(side) = net.arrive_side(st).filter(|&s| net.path_nodes(st).1 == n && aim.is_none_or(|a| a.0 == s)) else { return vec![] };
        let end = ku == self.k0 || ku == self.layers.len() - 1;
        let stop_s = if end { self.c.turn_s.terminus_s } else { self.c.turn_s.dwell_s + TURN_MIN_S };
        self.cands(st, true, end, &Candidates::default())
            .into_iter()
            .filter(|(q, _, c)| {
                c.far.is_none()
                    && net.track_of(*q).is_some_and(|t| {
                        net.stop_point(n, side, t).is_some() && aim.and_then(|a| a.1).is_none_or(|pl| net.arrive_place(n, side, t).is_none_or(|x| x == pl))
                    })
            })
            .map(|(q, s, c)| (q, stop_s + s, Candidate { a_key: c.b_key, b_key: c.a_key, ..c }))
            .filter(|(_, _, c)| !off.disabled.contains(c))
            .collect()
    }

    /// Where a train arriving on `st` goes on through its node and what each costs on top of running it, as (entry,
    /// cost, candidate, whether it reverses, whether it shunts): every move, and where it may reverse (`turn_s` its
    /// cost) every turn, stub turn and, with candidates on (`with`: whether the turnaround is already stood, and the
    /// candidates), candidate turn. Where it may reverse partway (`shunt` its cost), each shunt past its switch
    /// (`shunt.rs`), as one step to its way back costing that and its legs over running it whole, flagged (the last
    /// field) so the path puts its in leg back. When `from_shunt` is true (`st` is a shunt's way back), first-leg
    /// wrong-way exits (`stub_shunt_from`) cost 0 and skip the reuse cap.
    #[allow(clippy::type_complexity)]
    fn next(&self, st: PathEntry, turn_s: Option<f64>, with: Option<(bool, &Candidates)>, shunt: Option<f64>, from_shunt: bool) -> Vec<(PathEntry, f64, Option<Candidate>, bool, bool)> {
        let net = self.net;
        let mut out: Vec<(PathEntry, f64, Option<Candidate>, bool, bool)> = net.moves_from(st).map(|(q, _)| (q, 0.0, None, false, false)).collect();
        if let Some(tc) = turn_s {
            out.extend(net.turns_from(st).map(|(q, _)| (q, tc, None, true, false)));
        }
        if from_shunt {
            out.extend(net.stub_shunt_out(st).map(|q| (q, 0.0, None, false, false)));
        }
        let reused = |q: PathEntry| {
            net.stub_w(st, q).is_some_and(|w| {
                w.len > NEW_XO_REUSE_MAX_M && net.platform_len(w.r) > 0 && self.c.fresh.iter().any(|&(s, at)| s == w.single && at != Some(w.r))
            })
        };
        out.extend(
            net.stub_steps(st, turn_s)
                .filter(|&(q, ..)| !(from_shunt && net.stub_shunt_out_ok(st, q)) && !reused(q))
                .map(|(q, _, c)| (q, c, None, net.turns_back(st, q), false)),
        );
        if let (Some((free, off)), Some(tc)) = (with, turn_s) {
            out.extend(self.cands(st, true, free, off).into_iter().map(|(q, s, cand)| (q, tc + s, Some(cand), true, false)));
        }
        if let Some(tc) = shunt {
            let e = self.shunt_m;
            out.extend(net.shunts_from(st).filter_map(|h0| {
                let (legs, rem) = net.shunt_walk(h0, e, &self.stop_nodes, |p| self.barred(p))?;
                let back0 = net.shunt_back(h0)?;
                let last = *legs.last()?;
                let back_last = net.shunt_back(last)?;
                let mut total = net.shunt_time(last, rem) + net.shunt_time(back_last, rem);
                for &h in &legs[..legs.len() - 1] {
                    total += net.entry_time(h) + net.entry_time(net.shunt_back(h)?);
                }
                Some((back0, tc + total - net.entry_time(back0), None, true, true))
            }));
        }
        out.retain(|x| !self.barred(x.0) && net.entry_d(x.0).is_some());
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
        let unaimed = if pref.is_none_or(|p| p.1.is_none()) && !self.net.aimed_platform(arr, side, st, self.c.line) { 1.5 } else { 0.0 };
        if serves != node {
            Some(if arr == serves { unaimed } else if matches_pref { 0.01 + unaimed } else { AUTO_MOVE_TIE_S })
        } else {
            Some(if matches_pref { unaimed } else { AUTO_MOVE_TIE_S })
        }
    }

    /// The cheapest cycle under `ub` s leaving on `s0` and closing back onto it, with the candidates of `with`, those
    /// `prepaid` free to cross.
    fn search(&mut self, s0: PathEntry, with: Option<&Candidates>, prepaid: &[Candidate], ub: f64) -> Option<Found> {
        let net = self.net;
        let mut labels: Vec<Label> = vec![];
        let mut best_at: HashMap<State, f64> = HashMap::new();
        let mut heap = BinaryHeap::new();
        let push = |labels: &mut Vec<Label>, heap: &mut BinaryHeap<Heap>, best_at: &mut HashMap<State, f64>, l: Label, f: f64| {
            if f >= ub || best_at.get(&l.st).is_some_and(|&c| c <= l.cost) {
                return;
            }
            best_at.insert(l.st, l.cost);
            heap.push(Heap(f, l.st.p.app_order(), l.st.k, labels.len()));
            labels.push(l);
        };
        if self.barred(s0) {
            return None;
        }
        let lend = if self.circle || net.track_of(s0).is_none() { 0 } else { FRESH };
        let st = State { p: s0, k: self.past_vias(s0, 0) as u16, lend };
        push(&mut labels, &mut heap, &mut best_at, Label { cost: net.entry_time(s0), st, prev: None, cand: None, shunt: false }, net.entry_time(s0) + self.rest(&st));
        let mut best: Option<(f64, usize, Option<Candidate>)> = None;
        while let Some(Heap(f, _, _, i)) = heap.pop() {
            let (cost, st, from_shunt) = (labels[i].cost, labels[i].st, labels[i].shunt);
            if best_at[&st] < cost {
                continue;
            }
            if best.as_ref().is_some_and(|b| f >= b.0) || f >= ub {
                break;
            }
            self.settled += 1;
            if self.settled > self.cap {
                self.capped = true;
                break;
            }
            let ku = st.k as usize;
            let stop_tie = self.stops(st.p, self.layers[ku]);
            let at_stop = stop_tie.is_some();
            // (a run's end: the train stands its turnaround there whether it reverses there or further on)
            let end = at_stop && !self.circle && (ku == self.k0 || ku == self.layers.len() - 1);
            let stand = stop_tie.unwrap_or(0.0) + if end { self.c.turn_s.terminus_s } else { 0.0 };
            let fresh = st.lend & FRESH != 0;
            let n = net.path_nodes(st.p).1;
            // (a stop of the cycle reached out of its order is no track end the run runs on to)
            let bare = if fresh && !self.stop_nodes.contains(&n) { 0.0 } else { TURN_MIN_S };
            // (a reversal off the stops: at a track end, or where a run end that cannot turn lends its turnaround)
            let free_lent = self.lends[ku] & !st.lend;
            let lend_ok = !at_stop && free_lent != 0 && st.lend & SEG == 0;
            let lent = lend_ok && !(net.turn_end(n) && bare == 0.0) && net.turn_point(st.p);
            // (off the stops: a circle lap never reverses on a stretch touching stop 0, and with `no_partway` a lap
            // reverses only as its run end's turn)
            let locked = self.circle && (ku <= self.first_stop || ku >= self.last_stretch);
            let off_stop = !locked && (bare == 0.0 || !self.c.lap.no_partway);
            let used0 = st.lend & FRESH_USED0;
            // (a run end's turn, unless the way out of stop 0 took it already)
            let end_turn = !self.circle && (ku == self.k0 || ku + 1 == self.layers.len()) && used0 == 0;
            let may_turn = end_turn || !self.c.lap.no_partway;
            let turn_s = if at_stop {
                may_turn.then_some(if end { 0.0 } else { self.c.turn_s.dwell_s + TURN_MIN_S })
            } else if lent {
                Some(0.0)
            } else if net.turn_end(n) && off_stop {
                Some(bare)
            } else {
                None
            };
            // (a crossover is laid to turn at a stop or where the turnaround is already stood, never for a bare
            // reversal partway)
            let free = turn_s == Some(0.0);
            let with_turn = with.filter(|_| at_stop || free);
            // (only a step that stops leaves its layer)
            let close = ku + 1 == self.layers.len();
            // (a shunt is a reversal off the stops, free as a fresh run-end turn or lent turnaround)
            let shunt = (!at_stop && !locked && (lend_ok || off_stop)).then_some(if lend_ok { 0.0 } else { bare });
            #[allow(clippy::type_complexity)]
            let mut steps: Vec<(PathEntry, f64, Option<Candidate>, usize, bool, bool)> = self
                .next(st.p, turn_s, with_turn.map(|o| (free, o)), shunt, from_shunt)
                .into_iter()
                .map(|(q, x, c, rev, sh)| (q, stand + x + net.entry_time(q), c, if at_stop { ku + 1 } else { ku }, rev, sh))
                .collect();
            // (a candidate crossover on `st`'s piece, crossed before it arrives: still in its layer, its entry run already)
            if let Some(off) = with {
                // (not off a stub turn's wrong-way leg: a crossover there is a turnback laid away from any stop)
                if !off.turns_only && net.track_of(st.p).is_some() {
                    steps.extend(self.cands(st.p, false, false, off).into_iter().map(|(q, s, c)| (q, s, Some(c), ku, false, false)));
                }
                // (an entry crossing behind a stop's platform to turn into it reverses there)
                if !at_stop && !self.circle && may_turn {
                    steps.extend(self.into_cands(st.p, ku, off).into_iter().map(|(q, s, c)| (q, s + net.entry_time(q), Some(c), ku + 1, true, false)));
                }
            }
            let lent_bits = st.lend & (LENT0 | LENT_K0);
            for (q, run_s, cand, k2, rev, shunt) in steps {
                let c2 = cost + run_s + cand.filter(|c| !prepaid.contains(c) && !self.fixed.contains(c)).map_or(0.0, |_| XO_TIE_S);
                if close && k2 > ku {
                    // (closing onto the entry it left on, already run; a circle carries straight on)
                    let c2 = c2 - net.entry_time(q) + if used0 != 0 && rev { TURN_MIN_S } else { 0.0 };
                    if q != s0 || (self.circle && !net.moves_from(st.p).any(|(m, _)| m == q)) {
                        continue;
                    }
                    if c2 < ub && best.as_ref().is_none_or(|b| c2 < b.0) {
                        best = Some((c2, i, cand));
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
                let st2 = State { p: q, k: self.past_vias(q, k2) as u16, lend };
                push(&mut labels, &mut heap, &mut best_at, Label { cost: c2, st: st2, prev: Some(i), cand, shunt }, c2 + self.rest(&st2));
            }
        }
        let (cost, i, last) = best?;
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
        uses.retain(|c| !self.fixed.contains(c));
        let (laid, more) = recount(&uses, prepaid);
        Some(Found { cost: cost + more, path, laid })
    }

    /// The cheapest cycle with candidates under `ub` s, its starts tried in `starts`' order: a pass charging each use,
    /// then reuse passes with the candidates found so far prepaid while they grow (section 1.4).
    fn with_cands(&mut self, starts: &[PathEntry], off: &Candidates, ub: f64) -> Option<Found> {
        let (mut prepaid, mut best): (Vec<Candidate>, Option<Found>) = (vec![], None);
        loop {
            let mut found: Option<Found> = None;
            for &s in starts {
                let cap = [&best, &found].iter().filter_map(|f| f.as_ref().map(|f| f.cost)).fold(ub, f64::min);
                found = self.search(s, Some(off), &prepaid, cap).filter(|f| f.cost < cap).or(found);
            }
            let Some(f) = found else { return best };
            let new: Vec<Candidate> = f.laid.iter().filter(|c| !prepaid.contains(c)).copied().collect();
            best = Some(f);
            if new.is_empty() {
                return best;
            }
            prepaid.extend(new);
        }
    }
}

impl Network {
    /// T-5415: the cheapest full cycle of `c` over existing track and, unless `cands` is None, the unbuilt crossovers
    /// it may lay (`Candidates::disabled` apart); None where no cycle closes. Optimal (section 1.6 of the note) unless
    /// `Cycle::capped`.
    /// T-5416 (notes/T-5416.md §1.5): on existing track an Auto stop stays on the platform it has where the cycle still
    /// closes so, and moves only where it does not. With candidates it is free to move (no crossover is laid just to
    /// keep it).
    pub fn route_cycle(&self, c: &CycleRuns, cands: Option<&mut Candidates>) -> Option<Cycle> {
        #[cfg(test)]
        crate::track::scans::note(crate::track::scans::Scan::RouteCycle);
        let held = cands.is_none() && c.exact.iter().any(|r| r.iter().any(|s| !s.is_pinned() && s.side < 2 && s.place.is_some()));
        self.route_cycle_in(c, cands, CYCLE_SETTLE_MAX, held)
    }

    /// `route_cycle` settling at most `cap` states in each search, its Auto stops `held` where each search still
    /// closes so. A loop line is routed one lap at a time (L1, L4): lap 0 in the mode `c.lap` asks, then, run both
    /// ways, lap 1 in lap 0's kind and the other way around (L6), with lap 0's crossovers laid already. A loop line
    /// with no lap 1 comes back with run 1 empty. Each search starts from the candidates `cands` disables; those the
    /// kept searches disable go back to it.
    fn route_cycle_in(&self, c: &CycleRuns, cands: Option<&mut Candidates>, cap: usize, held: bool) -> Option<Cycle> {
        let base = cands.as_deref().cloned();
        // (every lap shunts as far in as the line does: from its forward stops, as the line check and timing)
        let e = self.shunt_m(c.runs[0]);
        let (cy, disabled) = if !(c.one_way || stops_closed(c.runs[0])) {
            self.route_one(c, false, &[], &[], base.as_ref(), cap, e, held)?
        } else {
            let lap = |r: usize| CycleRuns { runs: [c.runs[r], &[]], vias: [c.vias[r], &[]], exact: [c.exact[r], &[]], one_way: true, ..*c };
            let (lap0, lap1) = (lap(0), lap(1));
            let (l0, d0, l0_balloon) = self.route_lap(&lap0, c.lap.mode, &[], &[], base.as_ref(), cap, e, held)?;
            let mode = if l0_balloon { LapMode::Balloon } else { LapMode::Circle };
            let l1 = (!c.one_way && stops_closed(c.runs[1]))
                .then(|| self.route_lap(&lap1, mode, &self.mirror_of(&l0.runs[0]), &l0.laid, base.as_ref(), cap, e, held))
                .flatten()
                .filter(|(l1, _, _)| l1.runs[0] != l0.runs[0]);
            match l1 {
                Some((l1, d1, _)) => {
                    let [r0, _] = l0.runs;
                    let [r1, _] = l1.runs;
                    let cy = Cycle { runs: [r0, r1], cost_s: l0.cost_s + l1.cost_s, laid: l0.laid.into_iter().chain(l1.laid).collect(), capped: l0.capped || l1.capped };
                    (cy, d0.into_iter().chain(d1).collect())
                }
                None => (l0, d0),
            }
        };
        if let Some(off) = cands {
            for x in disabled {
                if !off.disabled.contains(&x) {
                    off.disabled.push(x);
                }
            }
        }
        Some(cy)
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
    /// the one with fewer partway reversals, then less running, the balloon's turnaround left out, a tie to the
    /// circle. A lap found in balloon mode that `lap_kind` calls a circle is dropped: circle mode finds it for less.
    #[allow(clippy::too_many_arguments)]
    fn route_lap(&self, c: &CycleRuns, mode: LapMode, mirror: &[(u32, u32)], fixed: &[Candidate], cands: Option<&Candidates>, cap: usize, e: f64, held: bool) -> Option<(Cycle, Vec<Candidate>, bool)> {
        let circle = (mode != LapMode::Balloon).then(|| self.route_one(c, true, mirror, fixed, cands, cap, e, held)).flatten();
        let balloon = matches!(mode, LapMode::Either | LapMode::Balloon)
            .then(|| self.route_one(c, false, mirror, fixed, cands, cap, e, held))
            .flatten()
            .filter(|(cy, _)| self.lap_kind(c.runs[0], &cy.runs[0]) == LoopKind::Balloon);
        match (circle, balloon) {
            (Some(o), Some(b)) => {
                let key = |cy: &Cycle, is_b: bool| (self.lap_price(c, 0, &cy.runs[0], is_b, e).1, cy.cost_s - if is_b { c.turn_s.terminus_s } else { 0.0 });
                let (ko, kb) = (key(&o.0, false), key(&b.0, true));
                Some(if kb.0 < ko.0 || (kb.0 == ko.0 && kb.1 < ko.1) { (b.0, b.1, true) } else { (o.0, o.1, false) })
            }
            (Some(o), None) => Some((o.0, o.1, false)),
            (None, Some(b)) => Some((b.0, b.1, true)),
            (None, None) => None,
        }
    }

    /// One search of `c`: an open line's two runs, or one lap of a loop line as a circle lap (`circle`) or a balloon
    /// lap, running no track direction in `mirror`, `fixed` crossovers laid already; its Auto stops `held` first
    /// and free only where that closes no cycle. With the cycle, the candidates it ended with disabled: its
    /// own copy of `cands`', so a search not kept disables none for another. Its shunts reverse `e` m in (`shunt_m`).
    #[allow(clippy::too_many_arguments)]
    fn route_one(&self, c: &CycleRuns, circle: bool, mirror: &[(u32, u32)], fixed: &[Candidate], cands: Option<&Candidates>, cap: usize, e: f64, held: bool) -> Option<(Cycle, Vec<Candidate>)> {
        let tries: &[bool] = if held { &[true, false] } else { &[false] };
        tries.iter().find_map(|&hard| self.search_one(c, circle, mirror, fixed, cands.cloned(), cap, e, hard))
    }

    /// `route_one`'s search, Auto stops kept as Pinned ones where `hard`.
    #[allow(clippy::too_many_arguments)]
    fn search_one(&self, c: &CycleRuns, circle: bool, mirror: &[(u32, u32)], fixed: &[Candidate], mut cands: Option<Candidates>, cap: usize, e: f64, hard: bool) -> Option<(Cycle, Vec<Candidate>)> {
        let mut pass = Pass::new(self, c, cap, e, hard, cands.is_none(), circle)?;
        pass.mirror = mirror.to_vec();
        pass.fixed = fixed.to_vec();
        // existing track only: its cheapest cycle bounds the passes with candidates, and orders their starts
        let mut best: Option<Found> = None;
        let mut plain: Vec<(f64, PathEntry)> = vec![];
        for s in self.cycle_starts(c.runs[0][0]) {
            let f = pass.search(s, None, &[], best.as_ref().map_or(f64::INFINITY, |b| b.cost));
            plain.push((f.as_ref().map_or(f64::INFINITY, |f| f.cost), s));
            best = f.or(best);
        }
        plain.sort_by(|a, b| a.0.total_cmp(&b.0));
        let starts: Vec<PathEntry> = plain.into_iter().map(|x| x.1).collect();
        if let Some(off) = cands.as_mut() {
            let ub = best.as_ref().map_or(f64::INFINITY, |b| b.cost);
            while let Some(f) = pass.with_cands(&starts, off, ub) {
                let clash = f.laid.iter().enumerate().find_map(|(i, a)| f.laid[i + 1..].iter().chain(&pass.fixed).find(|b| a.collides(b)).map(|b| (*a, *b)));
                let Some((a, b)) = clash else {
                    best = Some(f);
                    break;
                };
                // (one laid already, by lap 0, stays)
                if pass.fixed.contains(&b) {
                    off.disabled.push(a);
                    continue;
                }
                // (of two that collide, the one whose cycle without it is cheaper goes, each judged by one pass)
                let mut without = |x: Candidate| {
                    let o = Candidates { disabled: off.disabled.iter().copied().chain([x]).collect(), turns_only: off.turns_only };
                    pass.with_cands(&starts, &o, ub).map_or(f64::INFINITY, |y| y.cost)
                };
                let (wa, wb) = (without(a), without(b));
                off.disabled.push(if wa <= wb { a } else { b });
            }
        }
        let f = best?;
        let mut runs = [vec![], vec![]];
        for st in &f.path {
            runs[(st.k as usize > pass.k0) as usize].push(st.p);
        }
        Some((Cycle { runs, cost_s: f.cost, laid: f.laid, capped: pass.capped }, cands.map(|o| o.disabled).unwrap_or_default()))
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
                        let balloon = match c.lap.mode {
                            LapMode::Balloon => true,
                            LapMode::Circle => false,
                            LapMode::Either => self.lap_kind(c.runs[r], &runs[r]) == LoopKind::Balloon,
                        };
                        self.lap_price(c, r, &runs[r], balloon, e).0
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
                let is_mid_stop = c.is_mid_stop(r, node);
                if is_mid_stop {
                    cost += c.turn_s.dwell_s + TURN_MIN_S;
                } else if !et[r].contains(&k) {
                    cost += TURN_MIN_S;
                }
            }
        }
        Some(cost)
    }

    /// L3: one lap of a loop line over `stops`, as the router prices it. A balloon lap's first stop is a run end: the
    /// turnaround once, covering its close and one reversal at a track end run on to from it (with both, the second
    /// costs `TURN_MIN_S`), or, where it cannot turn a train (`turnless`), lent once to a turn point on a stretch
    /// touching it. A circle lap stands none. A reversal at another stop costs the dwell and `TURN_MIN_S`, any other
    /// `TURN_MIN_S`. With the cost, how many times the lap reverses partway: every reversal but the run end's turn. Its
    /// shunts reverse `e` m in (the line's, `shunt_m` of its forward stops).
    fn lap_price(&self, c: &CycleRuns, r: usize, lap: &[PathEntry], balloon: bool, e: f64) -> (f64, usize) {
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
            cost += if i + 1 == lap.len() && balloon {
                0.0
            } else if c.is_mid_stop(r, node) {
                c.turn_s.dwell_s + TURN_MIN_S
            } else if end_turns.contains(&(i + 1)) {
                0.0
            } else {
                TURN_MIN_S
            };
        }
        (cost, self.partway_reversals(stops, lap, kind, lap.last().copied()))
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
