//! Lines as run (SPEC 6.3): each line's two directions ("runs") with their path, stops, speed
//! limits and profiles per demand level; stop times, round trip, trains needed; the capacity pass;
//! and the trips the renderer draws.
//!
//! Split into `service/{build,eras,lattice}.rs` (T-5111) plus `bends` and `tripkey`.

use std::borrow::Cow;
use std::collections::VecDeque;
use std::sync::Arc;

use super::capacity::Capacity;
use super::derived::DEntry;
use super::geom;
use super::moves::{self, Move, MoveKind, Moves, Pair, Train};
use super::net::{LoopKind, Network, PlatformId};
use super::params::*;
use super::profile::{self, Hold, Phase, Profile};
use super::timing::GroupKey;

pub mod bends;
pub mod tripkey;

mod build;
#[cfg(test)]
pub(crate) mod edge_use_tests;
mod eras;
#[cfg(test)]
mod handover_tests;
#[cfg(test)]
mod inactive_tests;
mod lattice;

pub use eras::{Before, Era, InFlight};
pub use lattice::{Cal, Hours, Lattice, TimingKey, CAL_DAYS, CAL_WEEK, HANDOVER_MAX_S, NO_PLACE};

pub(crate) use build::{build_line, hold_plan, profile_with_plan};
#[cfg(test)]
pub(crate) use build::{laid_afresh, PROFILES_TAKEN};
pub(crate) use lattice::{
    lattice_deps, lattice_deps_local, lattice_deps_local_moved, lattice_deps_moved, move_dep, Dep, HANDOVER_TOL_S,
};
#[cfg(test)]
pub(crate) use lattice::level_stretches;

use eras::{era_var, ERA_LOOKBACK_S};
use lattice::{DAY_S, MIN_GAP_SHARE};

/// The latest a train is drawn behind its timetable (s): the page's train guard holds none later.
pub(crate) const LATE_MAX_S: f64 = 1200.0;

/// The `trips` window of the hour's list at `epoch`: every train that can still be on the map in the hour, one
/// running late included.
pub(crate) fn hour_window(epoch: f64) -> (f64, f64) {
    (epoch - LATE_MAX_S, epoch + 3600.0)
}

/// Grouping timetable rows must preserve the circuit index of each arrival.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Call {
    pub stop: u32,
    pub seconds: u32,
}

/// A physical stop on the path. Several visits can share a timetable row.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Visit {
    pub call: Call,
    pub row: usize,
    pub idx: u32,
    pub s: f64,
    pub jump: f64,
    pub turn: bool,
}

/// One direction of a line. Offsets are metres along this direction's path, from the first
/// stop's node.
#[derive(Clone, Debug, Default)]
pub struct Run {
    /// Path entries in travel order, on the derived edges (`derived.rs`; the piece's own entries by `piece_path`).
    pub segs: Vec<DEntry>,
    /// Offset where each entry starts.
    pub seg_off: Vec<f64>,
    /// Nodes passed, `segs.len() + 1` (a cut inside a piece among them), and their offsets.
    pub nodes: Vec<u32>,
    pub node_s: Vec<f64>,
    pub len: f64,
    /// Per stop: index into `nodes` and where the train's middle stands.
    pub stop_idx: Vec<u32>,
    pub(crate) calls: Vec<Call>,
    pub(crate) revisits: Vec<Visit>,
    pub stop_s: Vec<f64>,
    /// Per stop: trains reverse there (T-797), standing the line's turnaround; and how far on the
    /// train's middle leaves from (`stop_s + jump`: the same place on the ground, past the turn in
    /// this run's unfolded offsets; 0 where it does not reverse).
    pub turn: Vec<bool>,
    pub jump: Vec<f64>,
    /// Per stop: trains pass it without stopping, on the other track from its one platform (T-3332,
    /// `Network::run_passes`). It keeps its place in every per-stop array, timed as the train passes
    /// (`arr` and `dep` alike), so the runs' stops stay the line's; empty for none.
    pub pass: Vec<bool>,
    /// Stations this run does not serve, as (stop index, station). Each keeps a timetable row
    /// at the nearest available node on the path.
    pub away: Vec<(u32, u32)>,
    /// Track ends where trains reverse between stops (T-797 B3; a station there no stop, T-3595): index into `nodes`, where
    /// the train's middle stands on arrival, how far on it leaves from (`stop_s`/`jump`), and `own` (true when this
    /// reversal is a run end's own turn, `Network::own_turns` and on a loop `end_turns_on`, standing 0 s and holding no extra terminus).
    /// Not stops: the profile leaves them out of `arr`/`dep`.
    pub ends: Vec<(u32, f64, f64, bool)>,
    /// Where the train stands again at its first stop for `dwell` (`Network::own_platform_again`), as
    /// `(node_idx, stop_s)`.
    pub end_back: Option<(u32, f64)>,
    /// T-5543: the shunts it reverses in (`Network::shunts`), each the index into `segs` of its way back: it and the
    /// entry before run only the stretch next to their switch (`window`).
    pub shunts: Vec<u32>,
    /// Speed-limit breakpoints `[s, v]`, widened by half the train length.
    pub limits: Vec<[f64; 2]>,
    /// The hops between stops and ends with no holds (`run_profile`).
    pub hops: profile::Hops,
    pub saving: f64,
    pub motion: Motion,
    /// No capacity delay.
    pub free: Profile,
    /// Per slot (`params::SLOTS`): track holds and extra dwell per stop from the capacity pass.
    pub holds: [Vec<Hold>; SLOTS],
    pub stop_holds: [Vec<f64>; SLOTS],
    pub prof: [Profile; SLOTS],
    /// T-3346 stage 2 (`timing`): per slot, the train-by-train variants of this run's timetable,
    /// at most `timing::MAX_VARS`; a trip's `var` k > 0 runs `vars[slot][k - 1]`. Empty where every
    /// train runs `prof`. Shared (`Arc`, T-7316) so `LineSvcs::make_mut` copies pointers, not variants.
    pub vars: [Arc<Vec<Variant>>; SLOTS],
    /// Per slot, each weekday departure's `var` by its place in the day (`Dep`'s place), sorted by
    /// place; a place not listed runs `prof`.
    pub pattern: [Vec<(u32, u8)>; SLOTS],
}

/// One train-by-train version of a run's timetable (T-3346 stage 2): its own extra dwell per stop
/// and track holds in place of the slot's averaged ones, and the profile they give.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Variant {
    pub stop_holds: Vec<f64>,
    pub holds: Vec<Hold>,
    /// Shared with `Service::timing_memo`.
    pub prof: Arc<Profile>,
}

impl Run {
    pub(crate) fn visits(&self) -> impl Iterator<Item = Visit> + '_ {
        let mut later = self.revisits.as_slice();
        self.stop_idx.iter().enumerate().flat_map(move |(row, &idx)| {
            let first = Visit { call: self.calls[row], row, idx, s: self.stop_s[row], jump: self.jump[row], turn: self.turn[row] };
            let mut n = 0;
            while later.get(n).is_some_and(|v| v.row == row) { n += 1; }
            let (more, rest) = later.split_at(n);
            later = rest;
            std::iter::once(first).chain(more.iter().copied())
        })
    }

    /// Places along the run where trains stand for a stop, as `(stop_row, node_idx)`:
    /// `stop_idx` and `revisits` without passed stops, plus `end_back` as a stand of stop 0
    /// (even when stop 0's own track is passed). Reads no timing arrays (`stop_s`/`jump`),
    /// so it works on `RailDetail::Stops` runs too.
    pub(crate) fn stands(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        let own = self.stop_idx.iter().enumerate()
            .filter(|&(row, _)| !self.passes(row))
            .map(|(row, &idx)| (row, idx as usize));
        let more = self.revisits.iter()
            .filter(|v| !self.passes(v.row))
            .map(|v| (v.row, v.idx as usize));
        own.chain(more).chain(self.end_back.map(|(k, _)| (0, k as usize)))
    }

    pub(crate) fn stand_words(&self) -> impl Iterator<Item = u64> + '_ {
        self.calls.iter().chain(self.revisits.iter().map(|v| &v.call)).map(|c| c.seconds as u64)
    }

    pub(crate) fn stop_at(&self, k: usize) -> Option<(usize, f64)> {
        self.stop_idx.iter().position(|&i| i as usize == k).map(|j| (j, self.stop_s[j]))
            .or_else(|| self.revisits.iter().find(|v| v.idx as usize == k).map(|v| (v.row, v.s)))
    }

    /// The variant a departure at `place` (`Dep`'s) of slot `lev` runs: 0 for the slot's own.
    pub fn var_at(&self, lev: usize, place: u32) -> u8 {
        let p = &self.pattern[lev];
        p.binary_search_by_key(&place, |x| x.0).map_or(0, |i| p[i].1)
    }
}

#[derive(Clone, Debug)]
pub struct LineSvc {
    /// Alive, not broken, profiles built.
    pub ok: bool,
    /// `ok` and the whole plan constructed (track, stations, platforms): the player owns its trains.
    pub built: bool,
    /// `built` and no stop or track in an inactive city (`inactive::line_inactive`): the line carries trains,
    /// loads capacity and has trips (SPEC 6.4). A line that is `ok` but not running shows its
    /// times as a preview.
    pub running: bool,
    /// The stops these profiles were built for (a change wakes demand): the whole plan for rail,
    /// or the planned stops for buses and ferries.
    pub stops: Vec<u32>,
    /// A loop (T-798): each run goes from the first stop round to it again, and its trains take
    /// that run's next departure there.
    pub kind: LoopKind,
    /// Indexed by the arriving run. A reversal past the platform can still use this end's turnaround.
    pub carries_on: [bool; 2],
    /// T-7000: which platforms each run's turning end uses, decided once when service is built (`Network::end_turn`).
    pub ends: [super::net::EndTurn; 2],
    /// Cached at build time so packed snapshots need no scan of either run's stops.
    pub dwell_seconds: f64,
    /// T-2981: a loop run one way: run 1 carries no trains (`Lattice::off` infinite).
    pub one_way: bool,
    /// T-4897: a rail line whose two runs share no common stop order (`Network::exact_asymmetric`),
    /// packed for demand as two one-way lines so trips are counted on both runs.
    pub asymmetric: bool,
    pub runs: [Run; 2],
    /// What its trains stand at a stop and where they turn back, as of this build (`Network::stands`).
    pub stand: super::net::TurnCosts,
    pub cars: u32,
    /// Riders one of its cars, its bus or its boat takes at crush.
    pub car_crush: f64,
    pub train_len: f64,
    /// Per slot: both runs with dwell, holds and their closing stands (`LineSvc::lap`);
    /// for a loop, twice the longer lap.
    pub round_trip: [f64; SLOTS],
    /// Two-way loop only: run offsets `[s0, s1]` (m) at the exit of the first derived track entry
    /// both laps traverse in the same direction, used to space lap 1 half a headway after lap 0
    /// there. `None` for circles (no shared same-direction track) and open/one-way lines.
    pub loop_meet: Option<[f64; 2]>,
    pub trains: [u32; SLOTS],
    /// Per slot: capacity delay over the round trip.
    pub delay: [f64; SLOTS],
    /// Seconds the line's local time runs ahead of the game clock (T-309, `Network::line_shift`):
    /// its periods and its boarding account's hours are its own region's.
    pub shift: f64,
    /// A bus line (T-1464): its runs have no path (empty `segs`, `nodes`, `stop_idx`), `stops`
    /// holds its stops' ids (`bus::BusStop::id`), and `bus` its plan in run 0's order.
    pub bus: Option<super::bus::Plan>,
    /// A ferry line (T-2193): run like a bus line (`bus` holds its ports as stops), every stop a port.
    pub ferry: bool,
    pub brt: bool,
    /// What it runs; None for a bus line.
    pub train: Option<TrainType>,
    /// T-3346 stage 2: the pattern the runs' variants were worked out for (`timing::retime`, as
    /// `Lattice::timing_key`); a trip takes one only while the line still runs it.
    pub timed: Option<TimingKey>,
    /// T-4013, T-4333, T-7180: per run and stop in that run's travel order, what riders may not do
    /// (0 both, `BOARD_ONLY` (1), `ALIGHT_ONLY` (2), or 3 neither), folded from `LineData::only` and the
    /// stopped platform's edges (`face_only`); empty per run when unrestricted. Demand reads it through `span::line_span`.
    pub only: [Vec<u8>; 2],
}

impl Default for LineSvc {
    fn default() -> Self {
        Self {
            ok: false, built: false, running: false, stops: vec![], kind: Default::default(),
            carries_on: [false; 2], ends: Default::default(), dwell_seconds: 0.0, one_way: false,
            asymmetric: false, runs: Default::default(), stand: Default::default(), cars: 0, car_crush: super::boarding::CRUSH_PER_CAR,
            train_len: 0.0, round_trip: [0.0; SLOTS], loop_meet: None, trains: [0; SLOTS],
            delay: [0.0; SLOTS], shift: 0.0, bus: None, ferry: false,
            brt: false, train: None, timed: None, only: Default::default(),
        }
    }
}

impl Run {
    /// Trains pass stop `j` without stopping (T-3332).
    pub fn passes(&self, j: usize) -> bool {
        self.pass.get(j).copied().unwrap_or(false)
    }

    /// Trains stop at stop `j` (not passed, or a run-on `end_back` serves stop 0 on the return).
    pub fn stops_at(&self, j: usize) -> bool {
        !self.passes(j) || (j == 0 && self.end_back.is_some())
    }

    /// Entry `i`'s length along the run, m.
    pub fn seg_len(&self, i: usize) -> f64 {
        self.seg_off.get(i + 1).copied().unwrap_or(self.len) - self.seg_off[i]
    }

    /// Whether entry `i` is a leg of one of its `shunts` (`shunt::shunt_leg`).
    pub fn shunt_leg(&self, i: usize) -> Option<bool> {
        crate::track::shunt::shunt_leg(self.shunts.iter().map(|&k| k as usize), i)
    }

    /// The window of its piece entry `i` runs over (`Network::d_window`), a shunt's two legs cut to their stretch.
    pub fn window(&self, net: &Network, i: usize) -> (f64, f64, bool) {
        crate::track::shunt::shunt_window(net.d_window(self.segs[i].edge()), self.segs[i].dir(), self.shunt_leg(i), self.seg_len(i))
    }

    /// The piece chainage `off` m along entry `i` from where it starts (`Network::d_piece_s` in its `window`).
    pub fn piece_s(&self, net: &Network, i: usize, off: f64) -> f64 {
        crate::track::derived::piece_s_in(self.window(net, i), self.segs[i].dir(), off)
    }

    /// Piece chainage `s` as an offset along entry `i` from where it starts, where its `window` holds it
    /// (`Network::d_along`).
    pub fn along(&self, net: &Network, i: usize, s: f64) -> Option<f64> {
        let x = self.segs[i];
        crate::track::derived::along_in(self.window(net, i), x.dir(), net.edge_len[net.d_piece(x.edge()) as usize], s)
    }
}

/// Offset of lap 1 from lap 0 so lap 1 passes their first shared same-direction track entry
/// (`meet = [t0, t1]`) half a headway after lap 0, within `[0, headway)`.
pub fn loop_meet_offset(meet: [f64; 2], headway: f64) -> f64 {
    (meet[0] + headway / 2.0 - meet[1]).rem_euclid(headway)
}

/// Flat index for period `q`, run `r`, stop `k` in a per-run array of `n0` then `n1` stops per period
/// (`line_span`, `shared_gaps`, `LineRiders`). Equals `(q * 2 + r) * n + k` whenever `n0 == n1 == n`.
#[inline]
pub fn run_slot(n0: usize, n1: usize, q: usize, r: usize, k: usize) -> usize {
    q * (n0 + n1) + if r == 0 { 0 } else { n0 } + k
}

/// Run-1 stop slots in the per-stop boardings array for an asymmetric line, and the total slot count:
/// each stop's index in `stops`, or a fresh slot from `extra_from.max(stops.len())` in run-1 order
/// for a station only the way back stops at.
pub fn back_slots(stops: &[u32], extra_from: usize, r1: impl IntoIterator<Item = Option<u32>>) -> (Vec<Option<usize>>, usize) {
    let mut next = extra_from.max(stops.len());
    let slots = r1
        .into_iter()
        .map(|s| {
            s.map(|s| {
                stops.iter().position(|&x| x == s).unwrap_or_else(|| {
                    let i = next;
                    next += 1;
                    i
                })
            })
        })
        .collect();
    (slots, next)
}

impl LineSvc {
    /// Whether a run names track an edit took away since it was built (an answered edit's owed services, T-4272). The
    /// readers that look up the piece under each entry answer such a line as one not running until it is built again.
    pub fn stale(&self, net: &Network) -> bool {
        !self.is_bus() && self.runs.iter().take(self.live_runs()).any(|r| r.segs.iter().any(|p| !net.d_live(p.edge())))
    }
    /// A line with no track: a bus or a ferry line.
    pub fn is_bus(&self) -> bool {
        self.bus.is_some()
    }
    /// Whether its trains take a place on its track, so they wait for others and others for them.
    pub fn holds_track(&self) -> bool {
        self.train.is_some_and(|t| t.spec().holds_track)
    }
    /// The most trains an hour it runs whatever its track takes (`TrainSpec::min_gap_s`).
    pub fn max_tph(&self) -> f64 {
        self.train.and_then(|t| t.spec().max_tph()).unwrap_or(f64::INFINITY)
    }
    /// T-4897: number of stops on run `r` (equals `stops.len()` for every symmetric line, bus and ferry;
    /// may differ on run 1 of an asymmetric exact line).
    #[inline]
    pub fn run_stop_count(&self, r: usize) -> usize {
        if self.is_bus() {
            self.stops.len()
        } else {
            let m = self.runs.get(r).map_or(0, |run| run.stop_idx.len());
            if m > 0 { m } else { self.stops.len() }
        }
    }
    /// T-4897: flat index into `line_span` / `shared_gaps` for period `q`, run `r`, stop `k`.
    /// Equals `(q * 2 + r) * n + k` whenever both runs have `n` stops.
    #[inline]
    pub fn span_slot(&self, q: usize, r: usize, k: usize) -> usize {
        run_slot(self.run_stop_count(0), self.run_stop_count(1), q, r, k)
    }
    /// T-4897: total entries in `line_span` across all periods (`PERIOD_HOURS.len() * (n0 + n1)`).
    #[inline]
    pub fn span_len(&self) -> usize {
        PERIOD_HOURS.len() * (self.run_stop_count(0) + self.run_stop_count(1))
    }
    /// Index in `stops` for run `r`'s `k`-th stop, or `None` when an asymmetric return stop is not listed.
    #[inline]
    pub fn stop_index(&self, r: usize, k: usize) -> Option<usize> {
        if r == 0 {
            (k < self.stops.len()).then_some(k)
        } else if self.asymmetric {
            self.stop_node(1, k).and_then(|s| self.stops.iter().position(|&x| x == s))
        } else {
            self.stops.len().checked_sub(1 + k)
        }
    }
    /// Run `r`'s stop indices mapped to run 0's `stops` (`stop_index`), built once per line.
    pub fn run0_stops(&self, r: usize, n: usize) -> Vec<Option<usize>> {
        (0..n).map(|k| self.stop_index(r, k)).collect()
    }
    /// Run 1's slots in the per-stop boardings array and the total slot count on an asymmetric line:
    /// each stop's index in `stops`, or a fresh slot from `n0.max(stops.len())` in run-1 order.
    pub fn back_slots(&self, n0: usize, n1: usize) -> (Vec<Option<usize>>, usize) {
        back_slots(&self.stops, n0, (0..n1).map(|k| self.stop_node(1, k)))
    }
    /// Per stretch of run `r` (`0..n.saturating_sub(1)`), the run-0 stretch range it lies over
    /// between the nearest stops both runs share (empty when either side has no shared stop), built
    /// once per line. For a mirrored line (`r == 1`), stretch `j` is `(n - 2 - j)..(n - 1 - j)`.
    pub fn stretch_cover(&self, r: usize, n: usize) -> Vec<std::ops::Range<usize>> {
        let ns = n.saturating_sub(1);
        if r == 0 {
            return (0..ns).map(|j| if j + 1 < self.stops.len() { j..j + 1 } else { 0..0 }).collect();
        }
        if !self.asymmetric {
            return (0..ns)
                .map(|j| match self.stops.len().checked_sub(2 + j) {
                    Some(s) => s..s + 1,
                    None => 0..0,
                })
                .collect();
        }
        let stops = self.run0_stops(1, n);
        let mut prev = vec![None; n];
        let mut cur = None;
        for k in 0..n {
            if stops[k].is_some() {
                cur = stops[k];
            }
            prev[k] = cur;
        }
        let mut next = vec![None; n];
        cur = None;
        for k in (0..n).rev() {
            if stops[k].is_some() {
                cur = stops[k];
            }
            next[k] = cur;
        }
        (0..ns)
            .map(|j| match (prev[j], next[j + 1]) {
                (Some(a), Some(b)) if a != b => a.min(b)..a.max(b),
                _ => 0..0,
            })
            .collect()
    }
    /// Bitmask of runs (`1 << r`) whose trains stop at `s`; 3 when `s` is not in `stops`.
    pub fn runs_at(&self, s: u32) -> u8 {
        if !self.stops.contains(&s) {
            return 3;
        }
        let mut mask = 0u8;
        for r in 0..self.live_runs() {
            for k in 0..self.run_stop_count(r) {
                if self.stop_index(r, k).and_then(|i| self.stops.get(i)) == Some(&s) && self.runs[r].stops_at(k) {
                    mask |= 1 << r;
                }
            }
        }
        mask
    }
    /// T-4013, T-4333, T-7180: what riders may not do at run `r`'s `k`-th stop (in run `r`'s travel order),
    /// combining the line's setting and the platform's edges: 0 both, `BOARD_ONLY` (1) nobody disembarks,
    /// `ALIGHT_ONLY` (2) nobody boards, or 3 neither.
    #[inline]
    pub fn stop_only_at(&self, r: usize, k: usize) -> u8 {
        self.only[r].get(k).copied().unwrap_or(0)
    }
    /// Riders a train, bus or boat takes at crush.
    pub fn crush(&self) -> f64 {
        self.car_crush * self.cars.max(1) as f64
    }
    /// A cabin has a seat for every rider, so its rated load is also its limit.
    pub fn rated(&self) -> f64 {
        if self.train == Some(TrainType::Cabin) {
            self.crush()
        } else {
            self.crush() * super::boarding::RATED_PER_CAR / super::boarding::CRUSH_PER_CAR
        }
    }
    /// The station node of stop `k` of run `run`, where its riders wait: a rail line's or a ferry line's
    /// (a port); None for a bus line, whose stops have no platform.
    pub fn stop_node(&self, run: usize, k: usize) -> Option<u32> {
        if let Some(plan) = self.bus.as_ref() {
            let n = plan.stops.len();
            return if self.ferry && k < n { plan.stops[if run == 0 { k } else { n - 1 - k }].station } else { None };
        }
        let r = self.runs.get(run)?;
        if let Some(&(_, s)) = r.away.iter().find(|x| x.0 as usize == k) {
            return Some(s);
        }
        r.nodes.get(*r.stop_idx.get(k)? as usize).copied()
    }
    /// T-1067, T-4052: the most riders waiting at stop `k` of run `run`: a platform side's `WAITING_CAP` at a
    /// station or a port; at a bus line's stop, which has no platform, `BUS_STOP_WAITING`, or `BRT_STATION_WAITING`
    /// for a BRT line at a BRT station.
    pub fn waiting_cap(&self, net: &Network, run: usize, k: usize) -> f64 {
        use super::boarding::{BRT_STATION_WAITING, BUS_STOP_WAITING, WAITING_CAP};
        let Some(plan) = self.bus.as_ref().filter(|_| !self.ferry) else { return WAITING_CAP };
        let n = plan.stops.len();
        let at = plan.stops.get(if run == 0 { k } else { n.wrapping_sub(1 + k) }).and_then(|s| s.station);
        if self.brt && at.is_some_and(|s| net.is_brt_station(s)) { BRT_STATION_WAITING } else { BUS_STOP_WAITING }
    }
}

impl LineSvc {
    /// Time of each stop from the start of the line (SPEC 6.3's stops list), for one direction
    /// and demand level: the arrival time, 0 at the first stop.
    pub fn cumulative(&self, run: usize, level: usize) -> &[f64] {
        &self.runs[run].prof[level].arr
    }
    /// Running time from the previous stop's departure to each stop (0 at the first).
    pub fn stop_to_stop(&self, run: usize, level: usize) -> Vec<f64> {
        let p = &self.runs[run].prof[level];
        (0..p.arr.len()).map(|i| if i == 0 { 0.0 } else { p.arr[i] - p.dep[i - 1] }).collect()
    }
    /// T-7192: whether slot `lev` of line `l` is an eligible count-line own-end slot (judged only
    /// by `timing::search_end_k`): non-daily, non-mixed, sharing no merge with another
    /// line, with at least 2 trains.
    pub(crate) fn count_own_end_slot(&self, net: &Network, cap: &super::capacity::Capacity, l: usize, lev: usize) -> bool {
        self.running && !self.is_loop() && !self.one_way && l < net.line_count()
            && !net.auto_at(l, lev).is_some_and(|a| a > 0)
            && net.line_trains[l].is_some()
            && net.daily_of(l).is_none()
            && net.mixed(l, lev).is_none()
            && net.trains_at(l, lev) > 1
            && !cap.shares_merge(net, l as u32)
    }
    /// Seconds a trip of this direction is drawn: run, then the closing stand.
    pub fn trip_len(&self, run: usize, level: usize) -> f64 {
        self.runs[run].prof[level].duration + self.close_stand(run)
    }
    /// `Lattice::lead` of this line `l`, s: half its one-way run at Medium (a loop's middle is half a lap from its first
    /// stop, T-798: the same figure), at most `LEAD_MAX_S` and, off an exact daily timetable, half its shortest row.
    pub fn lead(&self, net: &Network, l: usize) -> f64 {
        let lead = self.exact_lead();
        if net.daily_of(l).is_some() { lead } else { net.mix(l).map_or(lead, |m| lead.min(m.lead_max_s)) }
    }
    /// `lead` on an exact daily timetable.
    fn exact_lead(&self) -> f64 {
        (0.25 * (self.runs[0].prof[MEDIUM].duration + self.runs[1].prof[MEDIUM].duration)).clamp(0.0, lattice::LEAD_MAX_S)
    }
    /// The profile a trip with variant `var` runs (T-3346 stage 2): the slot's, or its own.
    pub fn prof_of(&self, run: usize, level: usize, var: u8) -> &Profile {
        let r = &self.runs[run];
        match var {
            0 => &r.prof[level],
            v => r.vars[level].get(v as usize - 1).map_or(&r.prof[level], |x| &x.prof),
        }
    }
    /// The phases of `p`, a profile of run `run`, as the page draws them. Cabins are closer together than their stands
    /// are long, so they creep through each stop, from `h` before it to `h` past it, and round an open line's last stop
    /// to `h` past the run's end, which is the next trip's start on the other cable. Times are the profile's own.
    pub fn drawn_phases<'a>(&self, run: usize, p: &'a Profile) -> Cow<'a, [Phase]> {
        if self.train != Some(TrainType::Cabin) || p.phases.is_empty() {
            return Cow::Borrowed(&p.phases);
        }
        let r = &self.runs[run];
        let (last, open) = (r.stop_s.len() - 1, !self.is_loop());
        let leave = |j: usize| r.stop_s[j] + r.jump[j];
        let hop = |j: usize| r.stop_s[j + 1] - leave(j);
        let h = (0..last).map(|j| hop(j) / 4.0).fold(CABIN_CREEP_M, f64::min);
        // where a cabin is as it arrives at a stop and as it leaves
        let places = |j: usize| match (j == 0, j == last) {
            (true, _) if open => (h, h),
            (_, true) if open => (r.len - h, r.len + CABIN_WAY_M + h),
            (false, false) => (r.stop_s[j] - h, leave(j) + h),
            _ => (r.stop_s[j], leave(j)),
        };
        let creep = |j: usize, secs: f64| {
            let (from, to) = places(j);
            (secs > 0.0).then(|| Phase { t: p.arr[j], s: from, v: (to - from) / secs, a: 0.0 })
        };
        let mut out = vec![];
        for j in 0..last {
            out.extend(creep(j, p.dep[j] - p.arr[j]));
            let from = places(j).1;
            let k = (places(j + 1).0 - from) / hop(j);
            let on_hop = p.phases.iter().filter(|x| x.t >= p.dep[j] && x.t < p.arr[j + 1]);
            out.extend(on_hop.map(|x| Phase { t: x.t, s: from + (x.s - leave(j)) * k, v: x.v * k, a: x.a * k }));
        }
        if open {
            let turn = self.close_stand(run);
            out.extend(creep(last, turn));
            out.push(Phase { t: p.arr[last] + turn, s: places(last).1, v: 0.0, a: 0.0 });
        }
        Cow::Owned(out)
    }
    /// T-7202: stored whole-gap overtake wait at run `r`'s end in slot `lev` (s), at the slot's
    /// weekday rate (`Network::weekday_tph`); exactly 0.0 when none is stored or the rate is 0.
    pub fn gaps_s(&self, net: &Network, l: usize, lev: usize, r: usize) -> f64 {
        let Some([k0, k1]) = net.end_k_of(l)[lev] else { return 0.0 };
        let k = [k0, k1][r];
        if k == 0 {
            return 0.0;
        }
        let tph = net.weekday_tph(l, lev);
        if tph > 0.0 { k as f64 * (3600.0 / tph) } else { 0.0 }
    }
    /// T-7202: turnaround at run `r`'s end plus its stored overtake wait (s).
    pub fn end_stand(&self, net: &Network, l: usize, lev: usize, r: usize) -> f64 {
        self.close_stand(r) + self.gaps_s(net, l, lev, r)
    }
    /// T-7202: round trip `trip` (s) of line `l` in slot `lev` (`round_trip_at`) as its running part (s) and the whole
    /// headways its trains wait at the ends: it lasts the first plus the second times the headway.
    pub fn trip_parts(&self, net: &Network, l: usize, lev: usize, trip: f64) -> (f64, f64) {
        let k = net.end_k_of(l)[lev].map_or(0, |[a, b]| a + b);
        if k == 0 {
            return (trip, 0.0);
        }
        ((trip - k as f64 * self.end_gap(net, l, lev, k, trip)).max(0.0), k as f64)
    }
    /// The gap (s) each of the `k` stored end waits of slot `lev` lasts in round trip `trip` (s): the set headway, or on a
    /// count slot the trip shared among its trains (0 with no train left to move).
    fn end_gap(&self, net: &Network, l: usize, lev: usize, k: u32, trip: f64) -> f64 {
        if let Some(hw) = net.auto_at(l, lev).filter(|&a| a > 0) {
            return hw as f64;
        }
        let n = net.trains_at(l, lev);
        if k < n { trip / n as f64 } else { 0.0 }
    }
    /// The parts of slot `lev`'s round trip (s) trains wait at the end of each run for faster trains (`trip_parts`): at the
    /// line's last stop, then at its first.
    pub fn end_waits(&self, net: &Network, l: usize, lev: usize) -> [f64; 2] {
        let Some([a, b]) = net.end_k_of(l)[lev].filter(|[a, b]| a + b > 0) else { return [0.0; 2] };
        let gap = self.end_gap(net, l, lev, a + b, self.round_trip[lev]);
        [a as f64 * gap, b as f64 * gap]
    }
    /// T-7202: trains of line `l` busy in slot `lev` at rate `tph` (trains/h) and round trip `trip`
    /// (s), counting the trains waiting at the ends whole and scaling the rest by `tph / 3600`.
    pub fn busy_trains(&self, net: &Network, l: usize, lev: usize, trip: f64, tph: f64) -> f64 {
        let (run, k) = self.trip_parts(net, l, lev, trip);
        tph * run / 3600.0 + k
    }
    /// `trip_len` for a trip with variant `var`: a train that ran its own timetable still takes
    /// its next departure as the slot's would, standing less at the end where it waited longer on
    /// the way, down to `params::TURN_MIN_S` (T-3346 stage 2); with the end's stored overtake wait on.
    pub fn trip_len_var(&self, net: &Network, line: u32, run: usize, level: usize, var: u8) -> f64 {
        let mean = self.trip_len(run, level) + self.gaps_s(net, line as usize, level, run);
        if var == 0 {
            return mean;
        }
        let stand = self.min_stand(run);
        mean.max(self.prof_of(run, level, var).duration + stand)
    }
    /// Seconds a trip still stands at its far end before the departure it really takes next, on its own timetable
    /// (`Trip::var`); None when the train leaves service (no stand to keep).
    pub fn stand_left(&self, t: &Trip) -> Option<f64> {
        Some(t.next? - t.draw - self.prof_of(t.run as usize, t.level as usize, t.var).duration)
    }
    /// `round_trip_of` at slot `lev`, with its ends' stored whole-gap stand (`Network::line_end_k`):
    /// on a headway slot, `base + k * kept_headway`; on a count slot with `k < N`,
    /// `base * N / (N - k)`. With no gaps, returns `base` untouched.
    pub fn round_trip_at(&self, net: &Network, l: usize, lev: usize, a: f64, b: f64, stand: [f64; 2]) -> f64 {
        let base = self.round_trip_of(a, b, stand);
        let Some([k0, k1]) = net.end_k_of(l)[lev] else { return base };
        let k = k0 as f64 + k1 as f64;
        if k == 0.0 {
            return base;
        }
        if let Some(hw) = net.auto_at(l, lev).filter(|&a| a > 0) {
            base + k * hw as f64
        } else {
            let n = net.trains_at(l, lev) as f64;
            if k < n {
                base * n / (n - k)
            } else {
                base
            }
        }
    }
    /// Re-solve `round_trip` for every worked slot from current profiles.
    pub fn resolve(&mut self, net: &Network, l: usize) {
        let stand = self.close_stands();
        for lev in net.slots() {
            let (a, b) = (self.runs[0].prof[lev].duration, self.runs[1].prof[lev].duration);
            self.round_trip[lev] = self.round_trip_at(net, l, lev, a, b, stand);
        }
    }
    pub fn after(&self, r: usize) -> usize {
        crate::track::runs::run_after(self.is_loop(), r)
    }
    /// T-7180: the platform a train of run `r` stands at on its node `k`, or `None` where its track has no platform there.
    /// At the run's first stop, where the run before it (`after`) brought the train in (`Network::start_point`).
    pub fn stop_platform(&self, net: &Network, r: usize, k: usize, running: bool) -> Option<PlatformId> {
        let run = &self.runs[r];
        let &n = run.nodes.get(k)?;
        if k == 0 && self.kind != LoopKind::Circle {
            let (&first, last) = (run.segs.first()?, self.runs[self.after(r)].segs.last());
            // an edit can take away the track of one run and not the other's (`d_live`)
            if !net.d_live(first.edge()) || last.is_some_and(|x| !net.d_live(x.edge())) {
                return None;
            }
            let came_in = last.map(|&x| net.d_path_entry(x));
            return net.start_point(came_in, net.d_path_entry(first), running).map(|(_, sp)| sp.platform);
        }
        // a circle never turns at its first stop: it is its lap's last arrival
        let &p = if k == 0 { run.segs.last()? } else { run.segs.get(k - 1)? };
        if !net.d_live(p.edge()) || (net.d_inner_to(p) && net.anchor_of(n).is_none()) {
            return None;
        }
        let side_in = net.d_arrive_side(p).unwrap_or(0);
        net.stop_point_as(n, side_in, net.d_track(p.edge()), running).map(|sp| sp.platform)
    }

    /// T-5801: where the platform at node `k` of run `r` lies along that run (`(from, to)`, m from the run's start),
    /// or `None` where its track has no platform there.
    pub fn platform_span(&self, net: &Network, r: usize, k: usize, running: bool) -> Option<(f64, f64)> {
        self.stop_platform(net, r, k, running)?;
        let run = &self.runs[r];
        let n = run.nodes[k];
        let plen = net.platform_len(n) as f64;
        if plen <= 0.0 {
            return None;
        }
        let s = run.node_s[k];
        let ports = if running { net.built_ports(n) } else { net.port_count(n) as usize };
        let (from, to) = if ports == 1 {
            if k == 0 { (s, s + plen) } else { (s - plen, s) }
        } else {
            let half = plen / 2.0;
            (s - half, s + half)
        };
        Some((from.max(0.0), to.min(run.len)))
    }

    /// T-5801: every platform span along run `r`, sorted ascending by its near end.
    pub fn platform_spans(&self, net: &Network, r: usize, running: bool) -> Vec<(f64, f64)> {
        let mut spans: Vec<(f64, f64)> = (0..self.runs[r].nodes.len()).filter_map(|k| self.platform_span(net, r, k, running)).collect();
        spans.sort_by(|a, b| a.0.total_cmp(&b.0));
        spans
    }

    pub fn runs_on(&self, net: &Network, r: usize) -> bool {
        let (from, to) = (&self.runs[r], &self.runs[self.after(r)]);
        match (from.segs.last(), to.segs.first()) {
            (Some(&x), Some(&y)) => from.nodes.last() == to.nodes.first() && !net.d_turns_back(x, y),
            _ => false,
        }
    }
    pub fn lap_m(&self) -> f64 {
        self.runs[..self.live_runs()].iter().map(|run| run.len).sum()
    }
    pub fn saving(&self) -> f64 {
        let den = self.lap_m();
        if den <= 0.0 { return 0.0; }
        self.runs[..self.live_runs()].iter().map(|run| run.len * run.saving).sum::<f64>() / den
    }
    pub(crate) fn stop_times(&self, r: usize) -> impl Iterator<Item = Visit> + '_ {
        let run = &self.runs[r];
        run.visits().filter(move |v| v.call.stop > 0 && !v.turn && !run.passes(v.row)
            && (v.idx as usize + 1 != run.nodes.len() || self.carries_on[r]))
    }

    pub fn close_stands(&self) -> [f64; 2] {
        [0, 1].map(|r| self.close_stand(r))
    }
    pub fn close_stand(&self, r: usize) -> f64 {
        if !self.carries_on[r] { return self.stand.terminus_s; }
        let run = &self.runs[r];
        let last = run.revisits.last().filter(|v| v.row + 1 == run.calls.len()).map(|v| &v.call).or_else(|| run.calls.last());
        last.map_or(self.stand.dwell_s, |c| c.seconds as f64)
    }
    pub(crate) fn min_stand(&self, r: usize) -> f64 {
        let close = self.close_stand(r);
        if self.carries_on[r] && close > self.stand.dwell_s { close } else { close.min(super::params::TURN_MIN_S) }
    }
    /// T-7586: how long (s) before the end of its turn at the end of each run a train of an exact daily timetable may leave
    /// again: its departures are whole seconds, and its trips can lengthen a little after they are placed.
    fn exact_early_s(&self) -> [f64; 2] {
        [0, 1].map(|r| {
            let close = self.close_stand(r);
            if self.carries_on[r] && close > self.stand.dwell_s { 0.0 } else { lattice::EXACT_EARLY_S.min(0.25 * close) }
        })
    }
    /// How long before it is ready a train may take its next departure at the end of each run (`Service::hand_over`).
    pub(super) fn early_s(&self, net: &Network, line: u32) -> [f64; 2] {
        if net.daily_of(line as usize).is_some() { self.exact_early_s() } else { [HANDOVER_TOL_S; 2] }
    }
    pub fn is_loop(&self) -> bool {
        self.kind != LoopKind::None
    }
    /// Times `[t0, t1]` from each lap's departure to `loop_meet` in slot `lev` (falling back to
    /// `free` when `prof[lev]` is unworked).
    pub fn loop_meet_times(&self, lev: usize) -> Option<[f64; 2]> {
        let [s0, s1] = self.loop_meet?;
        let at = |r: usize, s: f64| {
            let ph = &self.runs[r].prof[lev].phases;
            let ph = if ph.is_empty() { &self.runs[r].free.phases } else { ph };
            profile::time_at(ph, s)
        };
        Some([at(0, s0), at(1, s1)])
    }
    /// Run 1's departure offset from run 0 for a two-way loop whose laps share track in the same direction.
    pub fn loop_offset(&self, lev: usize, headway: f64) -> f64 {
        self.loop_meet_times(lev).map_or(0.0, |t| loop_meet_offset(t, headway))
    }
    /// T-5535, T-7000: the trains that can stand waiting at the end of each run (`LineSvc::ends`); 1 on a circle or
    /// with no track.
    pub(crate) fn end_places(&self, _net: &Network, _l: usize) -> [u8; 2] {
        if self.is_bus() {
            return [1, 1];
        }
        std::array::from_fn(|r| if self.carries_on[r] { 1 } else { self.ends[r].places() })
    }
    /// A loop run both ways: its trains are half each way, so its count is even (T-798).
    pub fn paired(&self) -> bool {
        self.is_loop() && !self.one_way
    }
    /// T-7505: stopped only because it runs through an inactive city. Its trains stay reserved until that city is active again.
    pub fn inactive(&self) -> bool {
        self.built && !self.running
    }
    /// The runs that carry trains, from run 0: both, or run 0 alone on a one-way loop (T-2981).
    pub fn live_runs(&self) -> usize {
        if self.one_way { 1 } else { 2 }
    }
    /// T-4810: a running rail line with trains no timetable places: a run's profile, or a variant of it, in a slot with
    /// trains that has no phases or does not start at the run's first stop, where the train ending the other run stands.
    /// The renderer draws no train for a profile with no phases, so such a train vanishes, and one starting elsewhere
    /// jumps there. Never expected: `with_ends` keeps every run's first and last stops.
    pub fn untimed(&self) -> bool {
        if !self.ok || !self.running || self.is_bus() {
            return false;
        }
        self.runs.iter().take(self.live_runs()).any(|run| {
            let first = run.stop_s.first().copied().unwrap_or(0.0);
            let off = |p: &Profile| p.phases.first().map_or(true, |f| (f.s - first).abs() > 1.0);
            (0..SLOTS).filter(|&lev| self.trains[lev] > 0).any(|lev| off(&run.prof[lev]) || run.vars[lev].iter().any(|v| off(&v.prof)))
        })
    }
    /// The round trip from each run's duration: a one-way loop's lap, twice a two-way loop's
    /// longer lap, or both runs and their turnarounds.
    pub(crate) fn round_trip_of(&self, a: f64, b: f64, stand: [f64; 2]) -> f64 {
        if self.one_way { a + stand[0] } else if self.is_loop() { 2.0 * (a + stand[0]).max(b + stand[1]) } else { a + b + (stand[0] + stand[1]) }
    }
    /// Trains a round trip needs at `tph` each way; a two-way loop's count is even, the same each way.
    pub fn fleet(&self, round_trip: f64, tph: f64) -> u32 {
        if tph <= 0.0 {
            0
        } else if self.paired() {
            2 * (0.5 * round_trip * tph / 3600.0 - 1e-9).ceil() as u32
        } else {
            (round_trip * tph / 3600.0 - 1e-9).ceil() as u32
        }
    }
    pub(crate) fn stop_to_stop_safe(&self, r: usize, lev: usize) -> Vec<f64> {
        if !self.ok {
            return vec![];
        }
        self.stop_to_stop(r, lev)
    }
}

/// A departure the renderer draws: `profile(line, run, level)` from time `dep`, drawn until `end`:
/// the end of its run and turnaround, or later when the train stands at the terminal for its next
/// departure (T-206). `hw` is the headway of the pattern it belongs to.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Trip {
    row: usize,
    /// The local day whose timetable it runs (`Dep`'s): a night's first trains leave before its midnight.
    pub day: i64,
    pub line: u32,
    pub run: u8,
    pub level: u8,
    /// The departure in the line's pattern (the boarding account's key).
    pub dep: f64,
    /// When it is drawn leaving: `dep`, or moved so a train running when its line's profile
    /// changed carries on from where it was (T-206).
    pub draw: f64,
    pub end: f64,
    pub hw: f64,
    /// The departure its train takes next, from the terminal it ends at (that trip's `draw`,
    /// `hand_over`); None when the train leaves service there (T-245: a selected train is
    /// followed onto its next trip).
    pub next: Option<f64>,
    /// That departure's run, slot and variant, read only when `next` is set: both runs of a line can leave in the same
    /// second, so the time alone doesn't name the trip (`takes`).
    pub next_prof: (u8, u8, u8),
    /// T-3346 stage 2: the timetable variant it runs (`LineSvc::prof_of`), 0 for the slot's.
    /// Every reader takes it from here.
    pub var: u8,
    /// T-4545: the seconds its departure is moved off its pattern (`moves`), already in `draw` and `end`; 0 for most.
    pub moved: f32,
    /// T-4545: when its train is ready at the far end with that move undone (`end` before any move). `hand_over` pairs
    /// trains by it and by the unmoved departures, so a move never brings a train into service or sends one away.
    pub ready: f64,
}

impl Trip {
    /// Whether this trip's train runs `t`, a trip of the same line and the same trip list, next (`hand_over`).
    pub fn takes(&self, t: &Trip) -> bool {
        self.next == Some(t.draw) && self.next_prof.0 == t.run
    }
}

/// What `update` recomputed.
#[derive(Clone, Debug, Default)]
pub struct ServiceDirty {
    /// Lines whose path, stops or geometry were rebuilt.
    pub rebuilt: Vec<u32>,
    /// Lines whose profiles were recomputed (rebuilt ones plus those whose holds moved).
    pub recomputed: Vec<u32>,
    /// Lines sharing a resource with a rebuilt or rescheduled line (SPEC 6.5's one step).
    pub shared: Vec<u32>,
    /// Lines whose service changed for demand: stops, frequency, or a stop-to-stop time moving
    /// 5 s or more.
    pub demand: Vec<u32>,
}

/// Shared list of line services (T-7237): read through indexing/iterators, written only through
/// `make_mut` / `set_arc` so any held snapshot stays intact and a missed writer won't compile.
#[derive(Clone, Debug, Default)]
pub struct LineSvcs(Vec<Arc<LineSvc>>);

impl LineSvcs {
    #[inline]
    pub fn len(&self) -> usize {
        self.0.len()
    }
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    #[inline]
    pub fn get(&self, i: usize) -> Option<&LineSvc> {
        self.0.get(i).map(Arc::as_ref)
    }
    #[inline]
    pub fn iter(&self) -> impl ExactSizeIterator<Item = &LineSvc> + DoubleEndedIterator {
        self.0.iter().map(Arc::as_ref)
    }
    #[inline]
    pub fn get_arc(&self, i: usize) -> Option<&Arc<LineSvc>> {
        self.0.get(i)
    }
    #[inline]
    pub fn make_mut(&mut self, i: usize) -> &mut LineSvc {
        Arc::make_mut(&mut self.0[i])
    }
    #[inline]
    pub fn set_arc(&mut self, i: usize, ls: Arc<LineSvc>) {
        self.0[i] = ls;
    }
    pub fn resize_default(&mut self, len: usize) {
        if len > self.0.len() {
            let empty = Arc::new(LineSvc::default());
            self.0.resize(len, empty);
        } else {
            self.0.truncate(len);
        }
    }
}

impl std::ops::Index<usize> for LineSvcs {
    type Output = LineSvc;
    #[inline]
    fn index(&self, i: usize) -> &LineSvc {
        &self.0[i]
    }
}

#[derive(Clone, Debug, Default)]
pub struct Service {
    pub lines: LineSvcs,
    pub cap: Capacity,
    /// Per line, the patterns it ran before recent changes, oldest first (T-206). Never saved:
    /// kept only while trains of an old pattern may still be drawn, then pruned.
    pub eras: Vec<Vec<Era>>,
    /// Per line, trains running when an edit changed their profile: (run, departure, seconds
    /// their drawing is moved by), so each carries on from where it was (T-206). Pruned with eras.
    pub shifts: Vec<Vec<(u8, f64, f64)>>,
    /// T-8373: per line that had trains and stopped only to wait for its own unbuilt crossovers (`note_line_era`): when
    /// its trains last opened (an era before with none set, or none out), `NEG_INFINITY` where its eras hold no opening. Never saved.
    pub waited: Vec<Option<f64>>,
    /// T-4544: per line, its moved departures as they run now: the player's (`Network::line_moves`), each clamped to the room
    /// its train has now (T-4547, `TrackWorld::clamp_moves`), so a train that has lost its room runs less, and runs the
    /// stored seconds again when the room comes back. Empty for most.
    pub moves: Vec<Moves>,
    /// T-4548: the pairs of trains `timing::retime` timed directly with each other, by the line whose train is timed against
    /// the other's; worked out with the variants and dropped with them (`Service::partners`).
    pub pairs: std::collections::HashMap<u32, Vec<Pair>>,
    /// T-1382: the lines whose service was rebuilt, rescheduled or had its profiles recomputed, or
    /// that the net was changed under (`note_changed`), since `take_changed`, and whether to take
    /// them all (a world just made or reloaded).
    changed: Vec<u32>,
    pub changed_all: bool,
    /// Of `changed`, the lines the edits themselves touched (`note_edited`), not those their train work moved.
    edited: Vec<u32>,
    /// T-4299: the same lines for the model's kept money (`wasm/kept.rs`, `take_kept`), its own cursor
    kept_changed: Vec<u32>,
    kept_all: bool,
    /// Per line id, its own calendar (`Cal`): the kind of day of its holidays and its country's
    /// weekend. Not saved; the clock worker sends it (`TrackApi::set_line_rows`).
    pub cal: Vec<Cal>,
    /// T-3346 stage 2: the profiles `timing::retime` built last time, by what they were built
    /// from, so an edit elsewhere builds none of them again.
    pub timing_memo: super::timing::Memo,
    /// T-4132: per cluster of lines `timing::retime` times together, by its first line: what it read
    /// last time and the state it left its lines' variants in; both the same again keep them.
    pub timing_keys: std::collections::HashMap<u32, (GroupKey, GroupKey)>,
    /// T-6454: per cluster of lines `timing::spaced_pairs` timed at the player's spacing (without the
    /// game's gap/auto moves), by its first line: what it read and the pairs whose timed train ran a
    /// timetable of its own, sorted. Derived, never saved.
    pub spaced: std::collections::HashMap<u32, (GroupKey, Vec<Pair>)>,
    /// T-4132: while a trial times no train (`TrackWorld::trial_with`), the variants each line it
    /// rebuilds had before it, to put back after (`timing::put_back`); None otherwise.
    pub timing_held: Option<Vec<(u32, super::timing::Held)>>,
    /// T-4149: the lines whose runs lie anywhere new on the track since `take_moved` (`update_scoped`), for the clock
    /// worker's drawn runs; None for every line (a service just made, never taken from). Put back after a trial
    /// (`TrackWorld::trial_with`), with `spans`.
    pub(crate) moved: Option<Vec<u32>>,
    /// T-4281: per moved line and run, where it moved since `take_moved` (`Span`), None where that is not known; put
    /// back after a trial with `moved`.
    pub(crate) spans: std::collections::HashMap<(u32, u8), Option<Span>>,
    /// T-4281: the spans of the lines the last `take_moved` listed (`take_spans`)
    taken_spans: Vec<(u32, u8, Span)>,
    /// T-4037: of the next scoped update's touched edges, those only cut again (`Derived::recut_only`), whose runs'
    /// entries `span_of` compares part by part; taken by that update.
    pub(crate) recut_only: Vec<u32>,
}

/// T-4281: where a rebuilt line's run lies anywhere new: from offset `lo` to `hi` (offsets of the run now); before
/// `lo` its points are where they were, bit for bit; past `hi` they are the same track's, each moved along it by
/// at most `drift` metres (the run's length changed by about that much before them: a station splitting an edge moves
/// the pieces' lengths by a few mm). Several rebuilds since a take add up.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Span {
    pub lo: f64,
    pub hi: f64,
    pub drift: f64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TripView {
    Ran,
    Plain,
    Floor,
    Stored,
}

impl Service {
    /// What `before_edit` reads the old trains from here, beside `Network::line_tables`: the services and the moves. Every
    /// field is named: a new one is kept (`RunSnap`) if an edit moves what the old trains read of it, else `_`.
    #[deny(unused_variables)]
    pub(crate) fn line_state(&self) -> (LineSvcs, Vec<Moves>) {
        let Service {
            lines, moves,
            // an edit's train work leaves these to `note_changes` and the clock worker, so the reading sees them as they stand
            eras: _, shifts: _, waited: _, cal: _,
            cap: _, pairs: _, changed: _, changed_all: _, edited: _, kept_changed: _, kept_all: _, timing_memo: _, timing_keys: _,
            spaced: _, timing_held: _, moved: _, spans: _, taken_spans: _, recut_only: _,
        } = self;
        (lines.clone(), moves.clone())
    }

    /// T-4132: the next `timing::retime` works every line out again, as from a load.
    pub fn forget_timing(&mut self) {
        self.timing_keys.clear();
        self.timing_memo.clear();
        self.spaced.clear();
    }

    /// T-4149: the lines whose runs lie anywhere new on the track since the last call (`note_moved`), ascending;
    /// `[u32::MAX]` for all of them.
    pub fn take_moved(&mut self) -> Vec<u32> {
        let spans = std::mem::take(&mut self.spans);
        match self.moved.replace(vec![]) {
            None => {
                self.taken_spans.clear();
                vec![u32::MAX]
            }
            Some(mut v) => {
                v.sort_unstable();
                v.dedup();
                self.taken_spans = spans.into_iter().filter_map(|((l, r), s)| s.map(|s| (l, r, s))).collect();
                self.taken_spans.sort_unstable_by(|a, b| (a.0, a.1).cmp(&(b.0, b.1)));
                v
            }
        }
    }

    /// T-4281: the spans of the runs the last `take_moved` listed that are known (`Span`), by line and run; a listed
    /// line with no span here may lie anywhere new
    pub fn take_spans(&mut self) -> Vec<(u32, u8, Span)> {
        std::mem::take(&mut self.taken_spans)
    }

    pub fn note_changed(&mut self, lines: &[u32]) {
        if self.changed.len() > 1 << 20 {
            self.changed.clear();
            self.changed_all = true;
        }
        self.changed.extend_from_slice(lines);
        if self.kept_changed.len() > 1 << 20 {
            self.kept_changed.clear();
            self.kept_all = true;
        }
        self.kept_changed.extend_from_slice(lines);
    }

    /// `note_changed` for the lines an applied edit or undo touched itself.
    pub fn note_edited(&mut self, lines: &[u32]) {
        self.note_changed(lines);
        self.edited.extend_from_slice(lines);
    }

    /// Every line changed (a world just made or reloaded), for both readers.
    pub fn note_all(&mut self) {
        self.changed_all = true;
        self.kept_all = true;
    }

    /// T-4299: the lines noted since the last call (`note_changed`), ascending, or None for every line.
    pub fn take_kept(&mut self) -> Option<Vec<u32>> {
        let mut v = std::mem::take(&mut self.kept_changed);
        if std::mem::take(&mut self.kept_all) {
            return None;
        }
        v.sort_unstable();
        v.dedup();
        Some(v)
    }

    /// The lines whose service changed since the last call, ascending; `[u32::MAX]` for all of them.
    pub fn take_changed(&mut self) -> Vec<u32> {
        let mut v = std::mem::take(&mut self.changed);
        self.edited.clear();
        if std::mem::take(&mut self.changed_all) {
            return vec![u32::MAX];
        }
        v.sort_unstable();
        v.dedup();
        v
    }

    /// `take_changed` for the edited lines and `also` alone, the others staying noted; None (nothing taken) when every
    /// line is noted.
    pub fn take_edited(&mut self, also: &[u32]) -> Option<Vec<u32>> {
        let mut v = self.peek_edited()?;
        self.edited.clear();
        v.extend_from_slice(also);
        v.sort_unstable();
        v.dedup();
        self.changed.retain(|l| v.binary_search(l).is_err());
        Some(v)
    }

    /// The lines noted by `note_edited` since a take, ascending; None when every line is noted.
    pub fn peek_edited(&self) -> Option<Vec<u32>> {
        if self.changed_all {
            return None;
        }
        let mut v = self.edited.clone();
        v.sort_unstable();
        v.dedup();
        Some(v)
    }

    /// `take_changed` without taking.
    pub fn peek_changed(&self) -> Vec<u32> {
        if self.changed_all {
            return vec![u32::MAX];
        }
        let mut v = self.changed.clone();
        v.sort_unstable();
        v.dedup();
        v
    }

    /// Every line's local time again, after the time zone table changed (T-309).
    pub fn reshift(&mut self, net: &Network) {
        for l in 0..self.lines.len() {
            let want = if self.lines[l].ok { net.line_shift(l as u32) } else { 0.0 };
            if self.lines[l].shift != want {
                self.lines.make_mut(l).shift = want;
            }
        }
    }

    /// Each line's own calendar (`Cal`), by line id, from the clock worker (`TrackApi::set_line_rows`).
    /// A line whose rows changed on any day is noted as changed (`note_changed`); a window that only
    /// moved on is not. `noted`: false while no line runs other trains on weekends, so a calendar
    /// moves only the lines with moves (T-3521).
    pub fn set_cal(&mut self, cal: Vec<Cal>, noted: bool) {
        let n = self.cal.len().max(cal.len());
        let at = |c: &[Cal], l: usize| c.get(l).copied().unwrap_or(Cal::NONE);
        let changed: Vec<u32> = (0..n)
            .filter(|&l| noted || self.moves.get(l).is_some_and(|m| !m.is_empty()))
            .filter(|&l| {
                let (a, b) = (at(&self.cal, l), at(&cal, l));
                let lo = a.day0.min(b.day0);
                a != b && (lo..lo.max(a.day0.max(b.day0)) + CAL_DAYS as i64).any(|d| a.row(d) != b.row(d))
            })
            .map(|l| l as u32)
            .collect();
        self.cal = cal;
        if !changed.is_empty() {
            self.note_changed(&changed);
        }
    }

    /// T-4544: a line's moved departures (none for most).
    pub fn moves_of(&self, l: usize) -> Moves {
        self.moves.get(l).cloned().unwrap_or_default()
    }

    /// Largest shift earlier and later (seconds, >= 0) among the moves a reader of line `l` applies:
    /// when `plain`, the player's moves alone (as `run_deps_with` applies them); otherwise `moves_of(l)` and `eras`.
    pub(crate) fn move_reach(&self, l: usize, eras: &[Era], plain: bool) -> (f64, f64) {
        if plain {
            let own = moves::player(&self.moves_of(l));
            return moves::reach(&own);
        }
        let (mut earlier, mut later) = moves::reach(&self.moves_of(l));
        for e in eras {
            let (e0, l0) = moves::reach(&e.moves);
            earlier = earlier.max(e0);
            later = later.max(l0);
        }
        (earlier, later)
    }

    /// T-4547: the moves line `l` runs, whatever the network stores (`TrackWorld::clamp_moves`), noting the line as changed so
    /// what reads its departures does so again.
    pub fn set_eff(&mut self, l: usize, v: Vec<Move>) {
        if self.moves.len() <= l {
            self.moves.resize(l + 1, Moves::default());
        }
        self.moves[l] = moves::sorted(v);
        self.note_changed(&[l as u32]);
    }

    /// T-4547: a weekday on which line `l` runs its current pattern (after its last era), where a move's departure is
    /// looked for.
    pub fn ref_day(&self, l: usize) -> i64 {
        self.ref_day_row(l, WEEKDAYS)
    }

    /// T-4549: `ref_day` for a kind of day.
    pub fn ref_day_row(&self, l: usize, row: usize) -> i64 {
        let after = self.eras_of(l).last().map_or(0, |e| (e.until / DAY_S).ceil() as i64 + 1);
        super::params::first_day_of_row(super::timing::DAY_REF.max(after), row)
    }

    /// T-4545: the slots of line `l` whose weekday departures carry a move the player made (own or with another train): the
    /// spacing holds those rows as an offset holds them (`spacing::place`). A move no departure matches holds nothing.
    pub fn move_holds(&self, net: &Network, l: usize) -> [bool; SLOTS] {
        let mut held = [false; SLOTS];
        let mv = self.moves_of(l);
        if mv.iter().all(|m| !matches!(m.kind, MoveKind::Own | MoveKind::With)) {
            return held;
        }
        let Some(lat) = self.lattice(net, l) else { return held };
        let mut buf: Vec<Dep> = vec![];
        for m in net.stored_moves(l).iter().filter(|m| matches!(m.kind, MoveKind::Own | MoveKind::With)) {
            if let Some((_, lev, ..)) = move_dep(&lat, m, self.ref_day_row(l, m.row as usize), &mut buf) {
                if (lev as usize) < SLOTS {
                    held[lev as usize] = true;
                }
            }
        }
        held
    }

    /// T-4548: the train of line `l` running `run` that a move keyed `key` is on (the departure it takes on a weekday), by its place
    /// in the day.
    pub fn train_at(&self, net: &Network, l: usize, run: u8, key: f64) -> Option<Train> {
        let lat = self.lattice(net, l)?;
        let (_, lev, _, place, _) = move_dep(&lat, &Move::new(run, key, 0.0, MoveKind::Own, 0), self.ref_day(l), &mut vec![])?;
        (place != NO_PLACE).then_some(Train { line: l as u32, run, lev, place })
    }

    /// T-4553: whether train `t` runs a timetable of its own (a variant `retime` fitted), as a pair's timed train does while
    /// the pair holds.
    pub fn runs_variant(&self, t: Train) -> bool {
        self.lines.get(t.line as usize).and_then(|ls| ls.runs.get(t.run as usize)).is_some_and(|r| r.var_at(t.lev as usize, t.place) != 0)
    }

    /// T-4548: the key (`moves::key_of`) of a train's departure on a weekday; None where its line no longer has it.
    pub fn place_key(&self, net: &Network, t: Train) -> Option<f64> {
        let lat = self.lattice(net, t.line as usize)?;
        let wl = Lattice { cal: Cal::all(super::timing::DAY_REF, WEEKDAYS), ..lat };
        let (a, mut buf) = (super::timing::DAY_REF as f64 * DAY_S, vec![]);
        lattice_deps(&wl, t.run as usize, a - DAY_S, a + 2.0 * DAY_S, &mut buf);
        buf.iter().find(|d| d.1 == t.lev && d.3 == t.place).map(|d| moves::key_of(d.0, lat.shift + lat.lead))
    }

    /// T-4548: the trains `retime` timed directly with `t`, each a train whose own timetable is worked out against the other's
    /// as it runs (`moves::Pair`); in order. Direct only, never through a partner's partners.
    pub fn partners(&self, t: Train) -> Vec<Train> {
        let timed = |x: &Train| self.lines.get(x.line as usize).and_then(|ls| ls.runs.get(x.run as usize)).is_some_and(|r| r.var_at(x.lev as usize, x.place) != 0);
        let mut out: Vec<Train> = self
            .pairs
            .values()
            .flatten()
            .filter(|p| (p.timed == t || p.other == t) && timed(&p.timed))
            .map(|p| if p.timed == t { p.other } else { p.timed })
            .collect();
        out.sort();
        out.dedup();
        out.retain(|x| *x != t);
        out
    }

    /// T-4547: how many of line `l`'s own and partner moves match no departure now (they wait, kept and saved, and
    /// come back with their train).
    pub fn moves_waiting(&self, net: &Network, l: usize) -> usize {
        let st = net.stored_moves(l);
        let Some(lat) = self.lattice(net, l) else { return st.iter().filter(|m| matches!(m.kind, MoveKind::Own | MoveKind::With)).count() };
        let mut buf = vec![];
        st.iter().filter(|m| matches!(m.kind, MoveKind::Own | MoveKind::With) && move_dep(&lat, m, self.ref_day_row(l, m.row as usize), &mut buf).is_none()).count()
    }

    /// T-3346 stage 2: the variant run `r`'s departure at `dep` (game time) takes now, as
    /// `run_deps` gives it: an era's train the one it ran, else its place's in the pattern the line's
    /// variants were worked out for; 0 for a line not timed train by train.
    pub fn var_now(&self, net: &Network, l: usize, r: usize, dep: f64) -> u8 {
        let Some(ls) = self.lines.get(l) else { return 0 };
        let Some(cur) = self.lattice(net, l) else { return 0 };
        let mut buf: Vec<Dep> = vec![];
        if let Some(e) = self.eras_of(l).iter().find(|e| dep < e.until) {
            lattice_deps(&e.lat, r, dep - 1.0, dep + 1.0, &mut buf);
            return buf.iter().find(|x| x.0 == dep).map_or(0, |x| era_var(e, &ls.runs[r], r, dep, x.1));
        }
        if ls.timed != Some(cur.timing_key(&self.moves_of(l))) {
            return 0;
        }
        lattice_deps(&cur, r, dep - 1.0, dep + 1.0, &mut buf);
        buf.iter().find(|x| x.0 == dep).map_or(0, |&(_, lev, _, place, _)| ls.runs[r].var_at(lev as usize, place))
    }

    /// The longest trip a line draws (run and turnaround) and the longest it may stand at a
    /// terminal for its next departure.
    pub(crate) fn reach(&self, net: &Network, l: usize) -> (f64, f64) {
        self.reach_over(net, l, self.eras_of(l))
    }

    /// `reach` over `eras`: the line's own, or none for its service as it stands.
    pub(crate) fn reach_over(&self, net: &Network, l: usize, eras: &[Era]) -> (f64, f64) {
        let ls = &self.lines[l];
        if !ls.ok {
            return (0.0, 0.0);
        }
        let mut dur = 0.0f64;
        for r in 0..2 {
            for lev in net.slots() {
                for v in 0..=ls.runs[r].vars[lev].len() {
                    dur = dur.max(ls.trip_len_var(net, l as u32, r, lev, v as u8));
                }
            }
        }
        let mut hw = 0.0f64;
        // T-3521: a weekend's longer headway too
        let cur = [net.line_tph[l], std::array::from_fn(|lev| net.line_tph_on(l, WEEKEND, lev))];
        for tph in cur.iter().chain(eras.iter().map(|e| &e.lat.tph)) {
            for &t in tph {
                if t > 0.0 {
                    hw = hw.max(3600.0 / t as f64);
                }
            }
        }
        let places = ls.end_places(net, l).into_iter().max().unwrap_or(1) as f64;
        (dur, ((places + MIN_GAP_SHARE) * hw).min(HANDOVER_MAX_S))
    }

    /// One direction's departures in `[a, b)` (T-164, T-206), unsorted, appended to `out` with
    /// `end` at the end of its run and turnaround. Before each era's `until` the era's pattern;
    /// after the last, the line's own. The boarding account uses it too, so its departures are the
    /// drawn ones to the bit.
    pub fn run_deps(&self, net: &Network, l: usize, r: usize, a: f64, b: f64, out: &mut Vec<Trip>) {
        self.run_deps_as(net, l, r, a, b, None, out)
    }

    /// `run_deps`, with every day from `a` to `b` of kind `row` (`params::WEEKDAYS`, `WEEKEND`)
    /// when given, whatever the line's calendar says: the boarding account runs each
    /// kind of day's trains on one reference day (`Boarding::kind_row`).
    #[allow(clippy::too_many_arguments)]
    pub fn run_deps_as(&self, net: &Network, l: usize, r: usize, a: f64, b: f64, row: Option<usize>, out: &mut Vec<Trip>) {
        self.run_deps_with(net, l, r, a, b, row, TripView::Ran, self.eras_of(l), out)
    }

    /// `run_deps_as` over `eras`: the line's own, or none for its service as it stands.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_deps_over(&self, net: &Network, l: usize, r: usize, a: f64, b: f64, row: Option<usize>, eras: &[Era], out: &mut Vec<Trip>) {
        self.run_deps_with(net, l, r, a, b, row, TripView::Ran, eras, out)
    }

    /// When `Plain`, uses only the player's moves, the slot's own timetable (variant 0), no shifts, and the plain week
    /// (`Cal::NONE`), so the gap pass never reads timetables that depend on its own moves, the calendar or old edits.
    /// When `Floor`, ignores live shifts and computes `ready` on variant 0 so `hand_over` pairs on the slot's
    /// departure and an over-long variant can't jump a headway to hide from `timing::floor`.
    #[allow(clippy::too_many_arguments)]
    fn run_deps_with(&self, net: &Network, l: usize, r: usize, a: f64, b: f64, row: Option<usize>, view: TripView, eras: &[Era], out: &mut Vec<Trip>) {
        let plain = view == TripView::Plain;
        let Some(mut cur) = self.lattice(net, l) else { return };
        let ls0 = &self.lines[l];
        let as_row = |lat: &Lattice| -> Lattice {
            let mut x = lat.clone();
            if plain {
                x.cal = Cal::NONE;
            } else if let Some(row) = row {
                x.cal = Cal::all(((a + ls0.shift) / 86400.0).floor() as i64, row);
            }
            x
        };
        cur = as_row(&cur);
        let ls = &self.lines[l];
        let shifts = if view != TripView::Ran { &[][..] } else { self.shifts.get(l).map_or(&[][..], |v| &v[..]) };
        let mut seg_start = f64::NEG_INFINITY;
        let mut last: Option<f64> = None;
        let mut buf: Vec<Dep> = vec![];
        // T-3346 stage 2: the variants were worked out for the pattern the line runs now; an era's
        // trains run the one they ran at the change
        let cur_moves = self.moves_of(l);
        let timed = !plain && ls.timed.is_some() && ls.timed == Some(cur.timing_key(&cur_moves));
        let own: Vec<Move> = if plain { moves::player(&cur_moves) } else { vec![] };
        let cur_mv: &[Move] = if plain { &own } else { &cur_moves };
        for i in 0..=eras.len() {
            let era = if i < eras.len() { as_row(&eras[i].lat) } else { cur.clone() };
            let (lat, seg_end) = (&era, if i < eras.len() { eras[i].until } else { f64::INFINITY });
            let mv: &[Move] = if i < eras.len() { &eras[i].moves } else { cur_mv };
            // an era is followed by another pattern, whose first departures need its last one
            let lo = if i < eras.len() { seg_start.max(a.min(seg_end - ERA_LOOKBACK_S)) } else { seg_start.max(a) };
            let hi = if i < eras.len() { seg_end } else { b };
            buf.clear();
            lattice_deps(lat, r, lo, hi, &mut buf);
            let prev = last;
            for &(d, lev, hw, place, day) in &buf {
                if prev.is_some_and(|p| d - p < MIN_GAP_SHARE * hw) {
                    continue;
                }
                last = Some(d);
                if d >= a && d < b {
                    let moved = if lat.daily.is_some() { 0.0 } else { moves::secs(mv, r, d, hw, lat.shift + lat.lead, lat.row_at(d)) };
                    let draw = d + shifts.iter().find(|x| x.0 as usize == r && x.1 == d).map_or(0.0, |x| x.2) + moved;
                    let var = if plain {
                        0
                    } else if i < eras.len() {
                        era_var(&eras[i], &ls.runs[r], r, d, lev)
                    } else if timed {
                        ls.runs[r].var_at(lev as usize, place)
                    } else {
                        0
                    };
                    let len = if plain && !net.autospace(l) { ls.trip_len(r, lev as usize) } else { ls.trip_len_var(net, l as u32, r, lev as usize, var) };
                    let ready_len = if view == TripView::Floor { ls.trip_len_var(net, l as u32, r, lev as usize, 0) } else { len };
                    let (end, ready) = if moved == 0.0 {
                        (draw + len, draw + ready_len)
                    } else {
                        // a train moved later stands less at the far end, down to `TURN_MIN_S`; moved earlier it stands longer and is
                        // ready when it was
                        let ready = draw - moved + ready_len;
                        let stand = ls.min_stand(r);
                        (ready.max(draw + ls.prof_of(r, lev as usize, var).duration + stand), ready)
                    };
                    out.push(Trip { row: lattice::row_of_place(place), day, line: l as u32, run: r as u8, level: lev, dep: d, draw, end, hw, next: None, next_prof: (0, 0, 0), var, moved: moved as f32, ready });
                }
            }
            seg_start = seg_end;
        }
    }

    /// Hand trains over at a line's two terminals (T-206). A train that has finished its run and
    /// turnaround takes the next departure from that terminal if it comes within that
    /// departure's headway (at most HANDOVER_MAX_S), and stands there until it leaves: its trip's
    /// `end` moves to that departure. An empty terminal starts a train only if the fleet allows.
    /// A train that finds another already waiting for the next departure, or no
    /// departure soon enough, leaves service at the end of its turnaround. In steady service with
    /// a whole-line fleet every train is ready exactly at its next departure, so nothing changes.
    /// On a loop (T-798) a train finishing a run takes that run's next departure, which is where
    /// it stands; its stand there is the timing hold.
    /// T-5535: up to `places[r]` trains (`LineSvc::end_places`) wait at the end of run `r`, taking its
    /// next departures in the order they came. A departure no train waits for takes the first to be ready within `early`
    /// (`LineSvc::early_s`) of it.
    fn hand_over(trips: &mut Vec<Trip>, eras: &[Era], is_loop: bool, places: [u8; 2], early: [f64; 2], caps: Option<[[u32; SLOTS]; 2]>, hcap: f64) {
        // T-4545: trains are paired by the departures' unmoved times and the trains' unmoved readiness, so moving a departure
        // brings no train into service and sends none away; the move shows in each trip's own `end` and `next`
        let ready: Vec<f64> = trips.iter().map(|t| t.ready).collect();
        let at = |t: &Trip| if t.moved == 0.0 { t.draw } else { t.draw - t.moved as f64 };
        let exempt_until = eras.last().map(|e| e.until + hcap);
        // T-2429: a train standing at the terminal across a change, which its new, quicker run would
        // have had ready before it, waits from the change, and up to the half headway the new
        // pattern's first departure may be put back (MIN_GAP_SHARE)
        let from: Vec<f64> = trips
            .iter()
            .zip(&ready)
            .map(|(t, &r)| eras.iter().filter(|e| r < e.until && e.drawn.contains(&(t.run, t.dep))).fold(r, |m, e| m.max(e.until)))
            .collect();
        // whether train `w` may stand until `d`: within the departure's headway, and not across a
        // change unless it was drawn then
        let can = |trips: &[Trip], w: usize, d: f64, hw: f64, cap: usize| {
            let span = if from[w] > ready[w] { cap as f64 + MIN_GAP_SHARE } else { 1.0 };
            d >= from[w] - early[trips[w].run as usize]
                && d - from[w] <= HANDOVER_MAX_S.min(span * hw.max(1.0)) + HANDOVER_TOL_S
                && eras.iter().all(|e| !(ready[w] < e.until && d > e.until) || e.drawn.contains(&(trips[w].run, trips[w].dep)))
        };
        for (t, &f) in trips.iter_mut().zip(&from) {
            t.end = f.max(t.end);
        }
        #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
        enum Event { Arrive, Continue, Depart }
        let mut events = Vec::with_capacity(2 * trips.len());
        let mut deps = [vec![], vec![]];
        for (i, t) in trips.iter().enumerate() {
            events.push((from[i] - HANDOVER_TOL_S, Event::Arrive, i));
            // A train drawn on across an edit already belongs to the fleet and cannot take a waiting train.
            let shifted = if t.moved == 0.0 { t.draw != t.dep } else { (at(t) - t.dep).abs() > 1e-6 };
            if shifted && eras.iter().any(|e| t.dep < e.until && e.drawn.contains(&(t.run, t.dep))) {
                events.push((t.draw, Event::Continue, i));
            } else {
                events.push((at(t), Event::Depart, i));
            }
        }
        events.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)).then(ready[a.2].total_cmp(&ready[b.2])));
        let terminal = |run: u8| if is_loop { run as usize } else { 1 - run as usize };
        for &(d, kind, i) in &events {
            if kind == Event::Depart {
                deps[terminal(trips[i].run)].push((d, trips[i].hw));
            }
        }
        // the trains still to be ready at each end, in order
        let mut coming = [VecDeque::new(), VecDeque::new()];
        for &(_, kind, i) in &events {
            if kind == Event::Arrive {
                coming[trips[i].run as usize].push_back(i);
            }
        }
        let mut queues = places.map(|n| VecDeque::<usize>::with_capacity(n as usize));
        let mut active = [0u32; 2];
        let mut dropped = vec![false; trips.len()];
        for (time, kind, i) in events {
            let t = trips[i];
            let count = &mut active[if is_loop { t.run as usize } else { 0 }];
            if kind == Event::Continue {
                *count += 1;
                continue;
            }
            let arriving = kind == Event::Arrive;
            let r = if arriving { t.run as usize } else { terminal(t.run) };
            // (a train that left early is no longer coming)
            if arriving && coming[r].front() != Some(&i) {
                continue;
            }
            if arriving {
                coming[r].pop_front();
            }
            if dropped[i] {
                continue;
            }
            let wait = &mut queues[r];
            let cap = places[r].max(1) as usize;
            let next = if arriving {
                deps[r].get(deps[r].partition_point(|d| d.0 < time)).copied()
            } else {
                Some((time, t.hw))
            };
            let takes = |w| next.is_some_and(|(d, hw)| can(trips, w, d, hw, cap));
            while wait.front().is_some_and(|&w| !takes(w)) {
                wait.pop_front();
                *count -= 1;
            }
            if arriving {
                // Only trains standing across an edit can occupy more than one place.
                if takes(i) && (wait.is_empty() || (wait.len() < cap && from[i] > ready[i])) {
                    wait.push_back(i);
                } else {
                    *count -= 1;
                }
            } else if let Some(w) = wait.pop_front().or_else(|| {
                let k = coming[r].iter().take_while(|&&w| from[w] - early[r] <= time).position(|&w| !dropped[w] && takes(w))?;
                coming[r].remove(k)
            }) {
                trips[w].end = t.draw;
                trips[w].next = Some(t.draw);
                trips[w].next_prof = (t.run, t.level, t.var);
            } else if !exempt_until.is_some_and(|until| time < until)
                && caps.as_ref().is_some_and(|c| *count >= c[t.row][t.level as usize]) {
                dropped[i] = true;
            } else {
                *count += 1;
            }
        }
        // a moved trip whose train takes no next departure ends at its moved end (not floored at its unmoved `ready`),
        // still floored by an era wait (`f > t.ready`) when one holds it across an edit
        for (t, &f) in trips.iter_mut().zip(&from) {
            if t.next.is_none() && t.moved != 0.0 {
                let end = t.ready + t.moved as f64;
                t.end = if f > t.ready { end.max(f) } else { end };
            }
        }
        let mut removed = dropped.into_iter();
        trips.retain(|_| !removed.next().unwrap());
    }

    fn fleet_caps(&self, net: &Network, l: usize) -> Option<[[u32; SLOTS]; 2]> {
        let rows = [net.count_fleet(l, WEEKDAYS)?, net.count_fleet(l, WEEKEND)?];
        Some(if self.lines[l].paired() { rows.map(|row| row.map(|n| n.div_ceil(2))) } else { rows })
    }

    fn fleet_lookback(&self, net: &Network, l: usize) -> f64 {
        net.slots().map(|s| self.lines[l].round_trip[s]).fold(0.0, f64::max)
    }

    /// Trips drawn in `[t0, t1)` (game seconds): each running line's departures, the trains
    /// handed over at the terminals (`hand_over`), those drawn at some time in the window.
    pub fn trips(&self, net: &Network, t0: f64, t1: f64) -> Vec<Trip> {
        let mut out: Vec<Trip> = vec![];
        let mut buf: Vec<Trip> = vec![];
        for l in 0..self.lines.len() {
            self.line_window(net, l, t0, t1, &mut buf, &mut out);
        }
        out.sort_by(|a, b| a.draw.total_cmp(&b.draw).then((a.line, a.run).cmp(&(b.line, b.run))));
        out
    }

    /// One running line's trips drawn in `[t0, t1)`, as `trips` gives them (T-2603, the line's
    /// timetable chart, whose window can be hours long).
    pub fn line_trips(&self, net: &Network, l: usize, t0: f64, t1: f64) -> Vec<Trip> {
        self.trips_in_view(net, l, None, t0, t1, TripView::Ran)
    }

    /// Line `l`'s timetable as it is set now, in past hours too: what the schedule window shows and a move of one train
    /// reads. Every day is of kind `row` when given, whatever the line's calendar says (`run_deps_as`).
    pub(super) fn line_trips_stored(&self, net: &Network, l: usize, row: Option<usize>, t0: f64, t1: f64) -> Vec<Trip> {
        self.trips_in_view(net, l, row, t0, t1, TripView::Stored)
    }

    fn trips_in_view(&self, net: &Network, l: usize, row: Option<usize>, t0: f64, t1: f64, view: TripView) -> Vec<Trip> {
        let mut out: Vec<Trip> = vec![];
        if l < self.lines.len() {
            self.line_window_as(net, l, t0, t1, row, view, &mut vec![], &mut out);
        }
        out.sort_by(|a, b| a.draw.total_cmp(&b.draw).then(a.run.cmp(&b.run)));
        out
    }

    /// Line `l`'s trip of run `r` drawn leaving at `dep` (within 0.5 s).
    pub fn ran_trip(&self, net: &Network, l: usize, r: usize, dep: f64) -> Option<Trip> {
        let off = |t: &Trip| (t.draw - dep).abs();
        let trips = self.line_trips(net, l, dep - 0.5, dep + 0.5);
        trips.into_iter().filter(|t| t.run as usize == r && off(t) <= 0.5).min_by(|a, b| off(a).total_cmp(&off(b)))
    }

    /// `Trip::day` of `ran_trip`; the local day of `dep` where there is none.
    pub fn trip_day(&self, net: &Network, l: usize, r: usize, dep: f64) -> i64 {
        self.ran_trip(net, l, r, dep).map_or_else(|| ((dep + self.lines[l].shift) / DAY_S).floor() as i64, |t| t.day)
    }

    /// The 90 s gap pass pairs trains before applying its own moves. The stored end wait (`LineSvc::gaps_s`) is left out: it
    /// is sized on the trains as the pass moves them, so a pass reading it would no longer fit it. Only a line with auto-space
    /// on may use that wait as room.
    pub fn line_trips_plain(&self, net: &Network, l: usize, t0: f64, t1: f64) -> Vec<Trip> {
        self.trips_in_view(net, l, None, t0, t1, TripView::Plain)
    }

    /// Line `l`'s trips drawn in `[t0, t1)` onto `out`; `buf` is scratch.
    pub(crate) fn line_window(&self, net: &Network, l: usize, t0: f64, t1: f64, buf: &mut Vec<Trip>, out: &mut Vec<Trip>) {
        self.line_window_as(net, l, t0, t1, None, TripView::Ran, buf, out)
    }

    #[allow(clippy::too_many_arguments)]
    fn line_window_as(&self, net: &Network, l: usize, t0: f64, t1: f64, row: Option<usize>, view: TripView, buf: &mut Vec<Trip>, out: &mut Vec<Trip>) {
        let ls = &self.lines[l];
        if !ls.running {
            return;
        }
        let eras: &[Era] = if view == TripView::Ran { self.eras_of(l) } else { &[] };
        // far enough back that every train drawn in the window is handed over as it would be
        // from any other window
        let (dur, hcap) = self.reach_over(net, l, eras);
        let (earlier, later) = self.move_reach(l, eras, view == TripView::Plain);
        let (caps, early) = (self.fleet_caps(net, l), ls.early_s(net, l as u32));
        let extra = caps.as_ref().map_or(0.0, |_| self.fleet_lookback(net, l));
        let (a, b) = (t0 - dur - 2.0 * hcap - 60.0 - extra - later, t1 + dur + hcap + early[0].max(early[1]) + 1.0 + earlier);
        buf.clear();
        for r in 0..2 {
            self.run_deps_with(net, l, r, a, b, row, view, eras, buf);
        }
        Self::hand_over(buf, eras, ls.is_loop(), ls.end_places(net, l), early, caps, hcap);
        // a train that had left service before a change stays gone, whatever the new profile
        // says about how long its trip would have taken
        let gone = |t: &Trip| eras.iter().any(|e| t.draw < e.until && t.end > e.until && !e.drawn.contains(&(t.run, t.dep)));
        out.extend(buf.iter().filter(|t| t.draw < t1 && t.end > t0 && !gone(t)));
    }

    /// Line `l`'s trips over the reference weekday (`timing::DAY_REF`) as its service stands now: no eras, no live
    /// shifts, every day `WEEKDAYS`, then `hand_over` paired on the slot's mean readiness (`var = 0`). Returns the
    /// pre-trimmed handover buffer so a trip near the end of the day still sees whether its next departure is moved.
    pub(crate) fn ref_trips(&self, net: &Network, l: usize) -> Vec<Trip> {
        let Some(ls) = self.lines.get(l).filter(|x| x.running) else { return vec![] };
        let t0 = super::timing::DAY_REF as f64 * DAY_S - 3.0 * 3600.0 - ls.shift;
        let t1 = (super::timing::DAY_REF + 1) as f64 * DAY_S - ls.shift;
        let (dur, hcap) = self.reach_over(net, l, &[]);
        let (earlier, later) = self.move_reach(l, &[], false);
        let (caps, early) = (self.fleet_caps(net, l), ls.early_s(net, l as u32));
        let extra = caps.as_ref().map_or(0.0, |_| self.fleet_lookback(net, l));
        let (a, b) = (t0 - dur - 2.0 * hcap - 60.0 - extra - later, t1 + dur + hcap + early[0].max(early[1]) + 1.0 + earlier);
        let mut buf = vec![];
        for r in 0..2 {
            self.run_deps_with(net, l, r, a, b, Some(WEEKDAYS), TripView::Floor, &[], &mut buf);
        }
        Self::hand_over(&mut buf, &[], ls.is_loop(), ls.end_places(net, l), early, caps, hcap);
        buf
    }

    /// Where a line's boarding account starts its day, in game time (T-164, T-206): 03:00 of a
    /// quiet day in the line's local time (T-309), or, while it has eras, six hours before its
    /// latest change, so the account's day holds the departures actually drawn around it.
    pub fn account_start(&self, l: usize, eras: &[Era], start_hour: f64) -> f64 {
        match eras.last() {
            Some(e) => ((e.until - 6.0 * 3600.0) / 60.0).floor() * 60.0,
            None => DAY_S + start_hour * 3600.0 - self.lines.get(l).map_or(0.0, |ls| ls.shift),
        }
    }

    /// Where a run's offset `s` is on the track: (edge, direction, offset along the edge from a).
    /// The `(segment, offset)` of SPEC 2.1's keyframes.
    pub fn segment_at(&self, net: &Network, line: u32, run: usize, s: f64) -> (u32, u32, f64) {
        let r = &self.lines[line as usize].runs[run];
        let i = r.seg_off.partition_point(|&o| o <= s).saturating_sub(1).min(r.segs.len() - 1);
        let p = r.segs[i];
        let d = (s - r.seg_off[i]).clamp(0.0, r.seg_len(i));
        (net.d_piece(p.edge()), p.dir(), r.piece_s(net, i, d))
    }

    /// World position of a run's offset.
    pub fn position(&self, net: &Network, line: u32, run: usize, s: f64) -> (f64, f64) {
        if let (Some(pts), Some(plan)) = (net.route_points(line), self.lines[line as usize].bus.as_ref()) {
            let road = if run == 0 { s } else { plan.len - s };
            return super::bus::at_road(pts, &plan.cum, road);
        }
        let (e, _, d) = self.segment_at(net, line, run, s);
        let (x, y, _) = geom::pos_at(net.edge_pieces(e), d);
        (x, y)
    }
}
