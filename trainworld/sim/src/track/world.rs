//! Edit operations with inverses, undo and redo, and what each edit dirties (SPEC 6.5,
//! notes/T-008.md 7). `TrackWorld` is what the clock worker owns: the network, the service
//! derived from it, and the undo history.

use crate::track::net::PathEntry;
use super::capacity::ResKind;
use super::net::{path_edge, EdgeData, Extra, Issue, LineData, Network, NodeData, PlatformAt, StationData, Weekend};
#[cfg(test)]
use super::net::RoutedBack;
use super::lv::Lv;
use super::moves::Move;
use super::params::*;
use super::service::{LineSvc, Service, ServiceDirty};

// the track-level modules the methods name as `super::x`, now one level down
use super::{
    bus, cost, frame, geom, legacy, moves, net, nudge, overtake, params,
    roads, service, spacing, timing, upgrades,
};

mod history;
mod impact;
pub(crate) mod join;
mod load;
mod ops;
mod remap;
mod reroute;
mod settle;

pub use history::HistoryMode;
pub(crate) use history::KeptTrial;
pub use impact::{to_triples as impact_triples, Impact, LineImpact};
pub(crate) use ops::{cluster_spread_ops, edge_set_in, merge_dirty};
#[cfg(test)]
pub(crate) use ops::last_line_mut;
pub use remap::JoinPart;
pub(crate) use remap::{carry_lines, home_saved, TrackRemap};
use ops::{collect_set_rates, merge_results, op_lines, pairs_as_set, plan_spread_edits, put_at, rates_moved, sets_rates, SPLIT_NONE};
use reroute::{merge_derived, same_issue};
pub use settle::{auto_trains, fleet_for, SETTLE_UPDATES};
pub(crate) use settle::AUTO_SLACK;
use settle::{PaceIn, SETTLED};
#[cfg(test)]
use settle::{hold_circles, repeat_period, Swing, CYCLE_MAX, SETTLE_ROUNDS, SWING_NEAR, SWING_SHARE};

/// The weekdays' trains, headways and midday and afternoon rows, put back after a weekend settle.
type WeekdayRows = (Vec<Option<[u32; ROWS]>>, Vec<Option<[u32; ROWS]>>, Vec<Extra>);

/// One edit. The primitive setters replace an object whole (`None` removes it); `Split` and
/// `DeleteEdge` expand into primitives when applied. Every applied op yields its inverse, which
/// is again an `Op`.
#[derive(Clone, Debug, PartialEq)]
pub enum Op {
    Node { id: u32, data: Option<NodeData> },
    Edge { id: u32, data: Option<EdgeData> },
    Station { node: u32, data: Option<StationData> },
    Line { id: u32, data: Option<LineData> },
    /// An inverse's line, put back verbatim as stored (R102).
    RestoreLine { id: u32, data: Option<LineData> },
    TrainCounts { id: u32, trains: Option<[u32; ROWS]>, tph: [f32; ROWS] },
    /// T-625: set a line's headways in seconds per level (`None`: counts set by hand) with the
    /// counts it starts from; the settle then keeps the counts to the headways.
    AutoTrains { id: u32, auto: Option<[u32; ROWS]>, trains: Option<[u32; ROWS]> },
    /// T-3521: set a line's weekend trains (`LineData::weekend`).
    Weekend { id: u32, weekend: Weekend },
    /// T-3542: the rows (3, 4 or 5) the game's lines set their trains in (`line` None), or line
    /// `line`'s own (0: the game's). `TrackWorld::rows_ops` adds what a switch does to the counts.
    Rows { line: Option<u32>, rows: u8 },
    /// T-3542: set a line's midday and afternoon rows (`LineData::x`).
    Extra { id: u32, x: Extra },
    /// T-3542: the hours (`params::Cuts`) the game's lines split their day at (`line` None), or
    /// line `line`'s own (all 0: the game's).
    Hours { line: Option<u32>, cuts: Cuts },
    /// T-4080: set a kept bus stop (`None` removes it).
    Keep { id: u32, data: Option<super::bus::keep::KeptStop> },
    /// Split `edge` at chainage `s` with a new node `node`; the far part becomes `new_edge`.
    /// Line paths through it are rewritten. Geometry does not change.
    Split { edge: u32, s: f64, node: u32, new_edge: u32 },
    /// Remove an edge; each line using it is rerouted by the fastest path or left broken.
    DeleteEdge { id: u32 },
    /// T-4048: set whether two stations are linked by a passage (`Network::links`).
    Link { pair: [u32; 2], on: bool },
    /// T-4048: set whether two stations are kept apart from the distance rule (`Network::apart`).
    Apart { pair: [u32; 2], on: bool },
    /// T-4826: set node `node`'s pairs of connected track end ids whole (`Network::set_conns`); its inverse sets back the
    /// pairs it found.
    Conns { node: u32, conns: Vec<(u32, u32)> },
    /// T-3742: hold slots of lines at an offset from where the spacing placed them, their departure phases set with it
    /// (`nudge`): a service edit with nothing to settle or place.
    Nudge(Vec<super::nudge::NudgeSet>),
    /// T-4545: set line `line`'s moved departures (`Service::moves`) to `moves`, the whole list; its inverse sets back the
    /// list it found. A service edit with nothing to settle or place (`move_train`).
    MoveTrain { line: u32, moves: Vec<super::moves::Move> },
    /// T-4558: turn line `id`'s auto-space on or off (`Network::line_autospace`); its inverse sets back the flag it found.
    AutoSpace { id: u32, on: bool },
    /// T-5116: set or clear line `id`'s exact daily schedule (`Network::line_daily`); its inverse restores the previous one.
    DailySchedule { id: u32, daily: Option<std::rc::Rc<super::daily::DailySchedule>> },
    /// T-4864: replace the pending geometry move plan for constructed track and stations (`Network::move_plan`).
    MovePlan(super::net::MovePlan),
    /// T-5170: replace station `node`'s stored spread pushes (`Station::spread`); inverse restores the previous list.
    Spread { node: u32, pushes: Vec<super::net::Push> },
    /// T-5170: carry stored spread pushes from joined pieces onto `target` at apply time (so multiple joins in one
    /// batch compose sequentially instead of overwriting each other); inverse restores each changed station via `Op::Spread`.
    JoinSpread {
        target: u32,
        parts: Vec<JoinPart>,
    },
    /// T-5724: the track ends the edit lays, marked by the code that lays them, as the network holds them once the
    /// batch is applied: a forward edit stores them meeting the rails across their nodes (`TrackWorld::end_ops`).
    /// Applying it changes nothing.
    Laid(super::ends::LaidEnds),
    /// T-5871: the stations whose passing tracks enter service in the edit: a forward edit moves their `Auto` stops onto
    /// the outer platforms once its pass has settled them, by `TrackWorld::outer_plat_ops`'s rule. Applying it changes
    /// nothing.
    Outer { stations: Vec<u32> },
    Batch(Vec<Op>),
}

struct ScheduleBefore {
    line: u32,
    trains: [u32; SLOTS],
}

impl ScheduleBefore {
    fn raised(&self, net: &Network) -> bool {
        // Hours and periods can move service between slots without changing a row's count.
        (0..SLOTS).any(|s| net.trains_at(self.line as usize, s) > self.trains[s])
    }
}

impl Network {
    fn game_schedule_lines(&self) -> impl Iterator<Item = u32> + '_ {
        (0..self.line_count() as u32).filter(|&l| self.line_ok(l) && self.line_rows[l as usize] == 0)
    }
}

impl Op {
    fn schedule_lines(&self, net: &Network) -> Option<Vec<ScheduleBefore>> {
        fn collect(op: &Op, lines: &mut Vec<u32>, game: &mut bool) -> Option<()> {
            match op {
                Op::TrainCounts { id, .. } | Op::AutoTrains { id, .. } | Op::Extra { id, .. }
                | Op::Rows { line: Some(id), .. } | Op::Hours { line: Some(id), .. } => lines.push(*id),
                Op::Rows { line: None, .. } | Op::Hours { line: None, .. } => *game = true,
                // A period change remaps the weekend rows in the same batch.
                Op::Weekend { .. } => {}
                Op::Batch(ops) => ops.iter().try_for_each(|o| collect(o, lines, game))?,
                _ => return None,
            }
            Some(())
        }
        let mut lines = vec![];
        let mut game = false;
        collect(self, &mut lines, &mut game)?;
        if game { lines.extend(net.game_schedule_lines()); }
        lines.sort_unstable();
        lines.dedup();
        Some(lines.into_iter().map(|line| ScheduleBefore {
            line, trains: std::array::from_fn(|s| net.trains_at(line as usize, s)),
        }).collect())
    }

    /// T-5724: piece `id` laid as `data`, its ends marked laid.
    pub fn lay(id: u32, data: EdgeData) -> [Op; 2] {
        [Op::Edge { id, data: Some(data) }, Op::Laid(super::ends::LaidEnds::of(&[id]))]
    }
}

/// T-3646: what a settle and the departures' placing leave on one line, weekdays and weekends, as
/// an undo or redo puts it back: re-settling from the edited state lands elsewhere, since held
/// shares of full track and the pacing's sets depend on the way there. A table not reaching the
/// line reads as its default, as the code that grows it fills it.
#[derive(Clone, Debug, PartialEq)]
struct LineRates {
    tph: [f32; SLOTS],
    tph_rest: [f32; SLOTS],
    pace: [f32; SLOTS],
    pace_rest: [f32; SLOTS],
    pace_in: [PaceIn; SLOTS],
    pace_in_rest: [PaceIn; SLOTS],
    trains: Option<[u32; 5]>,
    /// phase, split, and the weekends' (`TrackWorld::phases`)
    phases: [[f32; SLOTS]; 4],
    /// its `settle_kept` and `settle_kept_rest` entries
    kept: [Vec<(u32, usize, u32, u64, u32)>; 2],
    /// T-7192/T-7202: stored whole-gap end stands (`Network::line_end_k`)
    end_k: [Option<[u32; 2]>; SLOTS],
}

/// T-3646: an edit's effect on the settled state, to undo exactly: per line it moved, its state
/// after the edit (what the undo expects to find) and before it (what the undo puts back), and the
/// weekends' `rest_solved` the same way. An undo that finds anything else (an edit off the history
/// came between) settles instead.
#[derive(Clone, Debug, Default)]
struct Rates {
    lines: Vec<(u32, Option<LineRates>, Option<LineRates>)>,
    rest_solved: (bool, bool),
    /// T-4272: what the edit moved is not known: its services were worked out with edits after it (`settle_owed`),
    /// so its undo settles as an edit does.
    unknown: bool,
    /// T-4442: the clicks owed together this one's train work was worked out with (`Owed::run`; 0 for none)
    run: u64,
    /// T-4442: a run's first click (more than one click owed together): each line's rates after the run (`rates_print`).
    /// Its undo puts back `lines` as they were before the run, whatever they are now, once the network is the one before
    /// it, as long as every other line is as the run left it; the undos of its later clicks add the lines they moved.
    out: Vec<u64>,
    /// T-6560: the edit changed nothing running trains read, so its undo or redo is answered (`step_local`).
    local: bool,
    /// T-7202: lines searched for `line_end_k` in a multi-click run (`owed_worked`), so undoing one
    /// click as an edit owes them too.
    searched: Vec<u32>,
}

#[cfg(test)]
thread_local! {
    /// T-4442: undos of a run's first click that put back the rates from before the run (`found`)
    pub(crate) static RUNS_PUT_BACK: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// T-4442: a line's rates, as `Rates::out` keeps them (the same for the same bits).
fn rates_print(r: &Option<LineRates>) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    format!("{r:?}").hash(&mut h);
    h.finish()
}

/// T-6560: where the owed run's entry sits on the history and what an answered undo or redo puts back.
enum OwedFrom {
    Click { first: usize },
    Undo { at: usize, back: Rates },
    Redo { first: usize, back: Rates },
}

/// T-7316: pre-run pointers (`LineSvcs`), moves, and flat per-line rate tables kept by an owed run
/// (and by `Ahead` on the whole path) so what an edit moved is found by comparison and only changed
/// lines' old trains are read at the end.
struct RunSnap {
    lines: super::service::LineSvcs,
    moves: Vec<super::moves::Moves>,
    line_ok: Vec<bool>,
    line_tph: Vec<[f32; SLOTS]>,
    line_tph_rest: Vec<[f32; SLOTS]>,
    line_pace: Vec<[f32; SLOTS]>,
    line_pace_rest: Vec<[f32; SLOTS]>,
    pace_in: Vec<[PaceIn; SLOTS]>,
    pace_in_rest: Vec<[PaceIn; SLOTS]>,
    line_trains: Vec<Option<[u32; 3]>>,
    line_auto: Vec<Option<[u32; 3]>>,
    line_weekend: Vec<Weekend>,
    line_x: Vec<Extra>,
    line_phase: Vec<[f32; SLOTS]>,
    line_split: Vec<[f32; SLOTS]>,
    line_phase_rest: Vec<[f32; SLOTS]>,
    line_split_rest: Vec<[f32; SLOTS]>,
    line_offset_rest: Vec<[Option<f32>; SLOTS]>,
    line_hold_rest: Vec<[f32; SLOTS]>,
    settle_kept: Vec<(u32, usize, u32, u64, u32)>,
    settle_kept_rest: Vec<(u32, usize, u32, u64, u32)>,
    line_end_k: Vec<[Option<[u32; 2]>; SLOTS]>,
    line_dwell: Vec<f32>,
    line_turn: Vec<f32>,
    line_daily: Vec<Option<std::rc::Rc<super::daily::DailySchedule>>>,
    line_rows: Vec<u8>,
    rows_default: u8,
    slots: super::net::SlotTables,
    rest_solved: bool,
    rest_none: bool,
}

impl RunSnap {
    fn capture(w: &TrackWorld) -> RunSnap {
        let n = &w.net;
        let count = n.line_count();
        RunSnap {
            lines: w.svc.lines.clone(),
            moves: w.svc.moves.clone(),
            line_ok: (0..count as u32).map(|l| n.line_ok(l)).collect(),
            line_tph: n.line_tph.clone(),
            line_tph_rest: n.line_tph_rest.clone(),
            line_pace: n.line_pace.clone(),
            line_pace_rest: n.line_pace_rest.clone(),
            pace_in: w.pace_in.clone(),
            pace_in_rest: w.pace_in_rest.clone(),
            line_trains: n.line_trains.clone(),
            line_auto: n.line_auto.clone(),
            line_weekend: n.line_weekend.clone(),
            line_x: n.line_x.clone(),
            line_phase: n.line_phase.clone(),
            line_split: n.line_split.clone(),
            line_phase_rest: n.line_phase_rest.clone(),
            line_split_rest: n.line_split_rest.clone(),
            line_offset_rest: n.line_offset_rest.clone(),
            line_hold_rest: n.line_hold_rest.clone(),
            settle_kept: n.settle_kept.clone(),
            settle_kept_rest: n.settle_kept_rest.clone(),
            line_end_k: n.line_end_k.clone(),
            line_dwell: n.line_dwell.clone(),
            line_turn: n.line_turn.clone(),
            line_daily: n.line_daily.clone(),
            line_rows: n.line_rows.clone(),
            rows_default: n.rows_default,
            slots: n.slot_tables(),
            rest_solved: n.rest_solved,
            rest_none: w.svc_rest.is_none(),
        }
    }

    fn line_ok(&self, l: u32) -> bool {
        self.line_ok.get(l as usize).copied().unwrap_or(false)
    }

    fn trains_of(&self, l: usize) -> Option<[u32; 5]> {
        let t = self.line_trains.get(l).copied().flatten()?;
        Some(places(t, self.line_x.get(l).map_or([0; 2], |x| x.trains)))
    }

    fn auto_of(&self, l: usize) -> Option<[u32; 5]> {
        let a = self.line_auto.get(l).copied().flatten()?;
        Some(places(a, self.line_x.get(l).map_or([0; 2], |x| x.auto)))
    }

    fn rows(&self, l: usize) -> usize {
        (match self.line_rows.get(l).copied().unwrap_or(0) { 0 => self.rows_default, r => r } as usize).clamp(ROWS_MIN, ROWS_MAX)
    }

    fn mix(&self, l: usize) -> Option<&super::net::Mix> {
        self.slots.mix(l)
    }

    fn place(&self, l: usize, s: usize) -> usize {
        match self.mix(l) {
            Some(m) => m.main[s] as usize,
            None => PERIOD_PLACE[self.rows(l) - ROWS_MIN][s],
        }
    }

    fn mix_key(&self, l: usize, s: usize, p: [u32; 5]) -> u32 {
        match self.mix(l).filter(|m| m.mixed[s]).map(|m| &m.w[s]) {
            Some(w) => (0..5).filter(|&k| w[k] > 0.0).fold(0x811c9dc5u32, |h, k| (h ^ p[k] ^ (k as u32) << 28).wrapping_mul(0x01000193)),
            None => p[self.place(l, s)],
        }
    }

    fn fleet_key(&self, l: usize, s: usize) -> (u32, Option<u32>) {
        match self.auto_of(l) {
            Some(a) => (u32::MAX, Some(self.mix_key(l, s, a))),
            None => (self.trains_of(l).map_or(0, |t| self.mix_key(l, s, t)), None),
        }
    }

    fn weekend_auto(&self, l: usize) -> Option<[u32; 5]> {
        let a = self.auto_of(l)?;
        match self.line_weekend.get(l).copied().unwrap_or_default() {
            Weekend { counts: Some(_), headways, .. } => {
                let h = places(headways, self.line_x[l].weekend_headways);
                let same = ROW_PLACES[self.rows(l) - ROWS_MIN].iter().all(|&k| h[k] == 0);
                (!same).then_some(h)
            }
            Weekend { share: 100, .. } => Some(a),
            Weekend { share: p, .. } => Some(a.map(|h| super::net::weekend_headway(h, p))),
        }
    }

    fn rest_auto(&self, l: usize) -> [Option<u32>; SLOTS] {
        let a = self.weekend_auto(l);
        std::array::from_fn(|s| a.map(|a| self.mix_key(l, s, a)))
    }

    fn line_tph_on(&self, l: usize, row: usize, lev: usize) -> f32 {
        if row == WEEKEND && self.rest_solved {
            self.line_tph_rest.get(l).map_or(0.0, |t| t[lev])
        } else {
            self.line_tph.get(l).map_or(0.0, |t| t[lev])
        }
    }

    fn end_k_of(&self, l: usize) -> [Option<[u32; 2]>; SLOTS] {
        self.line_end_k.get(l).copied().unwrap_or([None; SLOTS])
    }

    fn kept_slice(list: &[(u32, usize, u32, u64, u32)], l: u32) -> &[(u32, usize, u32, u64, u32)] {
        let start = list.partition_point(|e| e.0 < l);
        let end = start + list[start..].partition_point(|e| e.0 == l);
        &list[start..end]
    }

    fn line_rates_of(&self, l: u32) -> Option<LineRates> {
        if !self.line_ok(l) {
            return None;
        }
        let i = l as usize;
        let z = [0.0; SLOTS];
        let p = [PaceIn::default(); SLOTS];
        Some(LineRates {
            tph: self.line_tph[i],
            tph_rest: self.line_tph_rest.get(i).copied().unwrap_or(z),
            pace: self.line_pace.get(i).copied().unwrap_or(z),
            pace_rest: self.line_pace_rest.get(i).copied().unwrap_or(z),
            pace_in: self.pace_in.get(i).copied().unwrap_or(p),
            pace_in_rest: self.pace_in_rest.get(i).copied().unwrap_or(p),
            trains: self.trains_of(i),
            phases: [(&self.line_phase, z), (&self.line_split, SPLIT_NONE), (&self.line_phase_rest, z), (&self.line_split_rest, SPLIT_NONE)]
                .map(|(v, d)| v.get(i).copied().unwrap_or(d)),
            kept: [Self::kept_slice(&self.settle_kept, l).to_vec(), Self::kept_slice(&self.settle_kept_rest, l).to_vec()],
            end_k: self.end_k_of(i),
        })
    }

    fn same_rates(&self, w: &TrackWorld, l: usize) -> bool {
        let id = l as u32;
        let (a, b) = (self.line_ok(id), w.net.line_ok(id));
        if !a && !b {
            return true;
        }
        if a != b {
            return false;
        }
        let n = &w.net;
        let z = [0.0; SLOTS];
        let p = [PaceIn::default(); SLOTS];
        self.line_tph[l] == n.line_tph[l]
            && self.line_tph_rest.get(l).copied().unwrap_or(z) == n.line_tph_rest.get(l).copied().unwrap_or(z)
            && self.line_pace.get(l).copied().unwrap_or(z) == n.line_pace.get(l).copied().unwrap_or(z)
            && self.line_pace_rest.get(l).copied().unwrap_or(z) == n.line_pace_rest.get(l).copied().unwrap_or(z)
            && self.pace_in.get(l).copied().unwrap_or(p) == w.pace_in.get(l).copied().unwrap_or(p)
            && self.pace_in_rest.get(l).copied().unwrap_or(p) == w.pace_in_rest.get(l).copied().unwrap_or(p)
            && self.trains_of(l) == n.trains_of(l)
            && self.line_phase.get(l).copied().unwrap_or(z) == n.line_phase.get(l).copied().unwrap_or(z)
            && self.line_split.get(l).copied().unwrap_or(SPLIT_NONE) == n.line_split.get(l).copied().unwrap_or(SPLIT_NONE)
            && self.line_phase_rest.get(l).copied().unwrap_or(z) == n.line_phase_rest.get(l).copied().unwrap_or(z)
            && self.line_split_rest.get(l).copied().unwrap_or(SPLIT_NONE) == n.line_split_rest.get(l).copied().unwrap_or(SPLIT_NONE)
            && self.end_k_of(l) == n.end_k_of(l)
            && Self::kept_slice(&self.settle_kept, id) == Self::kept_slice(&n.settle_kept, id)
            && Self::kept_slice(&self.settle_kept_rest, id) == Self::kept_slice(&n.settle_kept_rest, id)
    }

    /// The levels each of `lines` ran no trains at (every worked level of a line not there before).
    fn none_at(&self, lines: &[u32], row: usize) -> Vec<(u32, [bool; SLOTS])> {
        let worked = self.slots.worked();
        lines
            .iter()
            .map(|&l| {
                let at = if self.line_ok(l) {
                    std::array::from_fn(|s| worked[s] && self.line_tph_on(l as usize, row, s) == 0.0)
                } else {
                    worked
                };
                (l, at)
            })
            .filter(|e| e.1.contains(&true))
            .collect()
    }

    /// The levels each of `lines` the edit gave other trains or another headway at, where it ran trains before (the
    /// others are `none_at`'s).
    fn reshare_at(&self, net: &Network, lines: &[u32]) -> Vec<(u32, [bool; SLOTS])> {
        let worked = self.slots.worked();
        let zero = self.none_at(lines, 0);
        lines
            .iter()
            .filter(|&&l| net.line_ok(l) && self.line_ok(l))
            .filter_map(|&l| {
                let i = l as usize;
                let z = zero.iter().find(|e| e.0 == l).map_or([false; SLOTS], |e| e.1);
                let at: [bool; SLOTS] = std::array::from_fn(|s| worked[s] && !z[s] && self.fleet_key(i, s) != fleet_key(net, i, s));
                at.contains(&true).then_some((l, at))
            })
            .collect()
    }

    /// T-7316/T-7267: exchange `self`'s pre-run `LineSvcs`, moves, and flat tables with `w`'s in one place.
    fn swap_into(&mut self, w: &mut TrackWorld) {
        std::mem::swap(&mut w.svc.lines, &mut self.lines);
        std::mem::swap(&mut w.svc.moves, &mut self.moves);
        let n = &mut w.net;
        std::mem::swap(&mut n.line_tph, &mut self.line_tph);
        std::mem::swap(&mut n.line_tph_rest, &mut self.line_tph_rest);
        std::mem::swap(&mut n.line_pace, &mut self.line_pace);
        std::mem::swap(&mut n.line_pace_rest, &mut self.line_pace_rest);
        std::mem::swap(&mut w.pace_in, &mut self.pace_in);
        std::mem::swap(&mut w.pace_in_rest, &mut self.pace_in_rest);
        std::mem::swap(&mut n.line_trains, &mut self.line_trains);
        std::mem::swap(&mut n.line_auto, &mut self.line_auto);
        std::mem::swap(&mut n.line_weekend, &mut self.line_weekend);
        std::mem::swap(&mut n.line_x, &mut self.line_x);
        std::mem::swap(&mut n.line_phase, &mut self.line_phase);
        std::mem::swap(&mut n.line_split, &mut self.line_split);
        std::mem::swap(&mut n.line_phase_rest, &mut self.line_phase_rest);
        std::mem::swap(&mut n.line_split_rest, &mut self.line_split_rest);
        std::mem::swap(&mut n.line_offset_rest, &mut self.line_offset_rest);
        std::mem::swap(&mut n.line_hold_rest, &mut self.line_hold_rest);
        std::mem::swap(&mut n.settle_kept, &mut self.settle_kept);
        std::mem::swap(&mut n.settle_kept_rest, &mut self.settle_kept_rest);
        std::mem::swap(&mut n.line_end_k, &mut self.line_end_k);
        std::mem::swap(&mut n.line_dwell, &mut self.line_dwell);
        std::mem::swap(&mut n.line_turn, &mut self.line_turn);
        std::mem::swap(&mut n.line_daily, &mut self.line_daily);
        std::mem::swap(&mut n.line_rows, &mut self.line_rows);
        std::mem::swap(&mut n.rows_default, &mut self.rows_default);
        n.swap_slot_tables(&mut self.slots);
        std::mem::swap(&mut n.rest_solved, &mut self.rest_solved);
    }

    /// T-7316: run `f` with `self`'s pre-run `LineSvcs`, moves, and tables swapped into `w`, then swap back.
    fn with_old<R>(&mut self, w: &mut TrackWorld, f: impl FnOnce(&TrackWorld) -> R) -> R {
        self.swap_into(w);
        let r = f(w);
        self.swap_into(w);
        r
    }

    /// T-7316: lines whose `Arc<LineSvc>`, moves, or flat rate/config tables changed since `self`
    /// (every line if `rest_solved`, `period_slot`, or `rows_default` changed).
    fn changed_lines(&self, w: &TrackWorld) -> Vec<usize> {
        let n = w.svc.lines.len().max(self.lines.len()).max(w.net.line_count()).max(self.line_ok.len());
        if self.rest_solved != w.net.rest_solved || self.slots.period_slot != w.net.period_slot() || self.rows_default != w.net.rows_default {
            return (0..n).collect();
        }
        (0..n).filter(|&l| {
            let ptr_diff = match (self.lines.get_arc(l), w.svc.lines.get_arc(l)) {
                (Some(a), Some(b)) => !std::sync::Arc::ptr_eq(a, b),
                (None, None) => false,
                _ => true,
            };
            ptr_diff
                || self.moves.get(l).map_or(&[][..], |m| &**m) != w.svc.moves.get(l).map_or(&[][..], |m| &**m)
                || !self.same_rates(w, l)
                || self.auto_of(l) != w.net.auto_of(l)
                || self.line_weekend.get(l).copied().unwrap_or_default() != w.net.line_weekend.get(l).copied().unwrap_or_default()
                || self.line_x.get(l) != w.net.line_x.get(l)
                || self.line_offset_rest.get(l).copied().unwrap_or([None; SLOTS]) != w.net.line_offset_rest.get(l).copied().unwrap_or([None; SLOTS])
                || self.line_hold_rest.get(l).copied().unwrap_or([0.0; SLOTS]) != w.net.line_hold_rest.get(l).copied().unwrap_or([0.0; SLOTS])
                || self.line_dwell.get(l).copied() != w.net.line_dwell.get(l).copied()
                || self.line_turn.get(l).copied() != w.net.line_turn.get(l).copied()
                || self.line_rows.get(l).copied().unwrap_or(0) != w.net.line_rows.get(l).copied().unwrap_or(0)
                || self.mix(l) != w.net.mix(l)
        }).collect()
    }
}

/// T-4272: what the edits answered from what they touch (`commit_local`, `step_local`) left for their services: what they
/// touched and derived, put together, and where the entry that takes what the services moved sits (`from`). `trains`: one
/// of them can move a running line's trains. T-4442 (her 11-27 yes): those that can are owed together too, so a quick run
/// of clicks is worked out as one edit; `later` counts the clicks after the first, `run` is on each one's undo entry.
struct Owed {
    t: super::net::Touch,
    stored_stops: Vec<std::sync::OnceLock<Option<Box<LineSvc>>>>,
    der: super::net::Derived,
    from: OwedFrom,
    trains: bool,
    later: u32,
    run: u64,
    /// T-7316: pre-run `LineSvcs`, moves, and flat rate tables taken before the first click applied.
    snap: RunSnap,
    /// T-7318: per alive line whose service an answered edit in this run set, the `(tph, trains)` its last apply left (for `put_back_run`)
    set_rates: Vec<(u32, [f32; SLOTS], Option<[u32; 5]>)>,
    /// T-4442: the train work begun a piece at a time (`settle_owed_step`)
    part: Option<Part>,
    /// T-7316 test check: whole-save `before_edit` taken at the start of a one-click run to assert against the late scoped read.
    #[cfg(test)]
    full_before: Option<super::service::Before>,
}

/// T-4442: owed train work begun: how many pieces are done (`stage`). `stale`:
/// a click was owed together since, so it begins again over all of them, from `Owed::snap`; after the
/// settle (`RATES_SET`), with the rates and departures put back as they were then (`put_back_run`).
struct Part {
    stage: u8,
    stale: bool,
    begun: Begun,
}

/// T-4442: `Part::stage` from which the owed work has set rates: the weekdays' services, their weekend copy, then the
/// settle and placing are done, the timing is next.
const RATES_SET: u8 = 3;

/// T-4442: what `services_after` worked out up to the weekdays' services rebuilt (`services_begin`), for its pieces after.
struct Begun {
    lines: Vec<u32>,
    /// for `TrackWorld::cap_lines`
    cap_lines: Vec<u32>,
    changed: Vec<u32>,
    was_sharing: Vec<u32>,
    /// T-7192: lines sharing a passing station or merge with `changed` before the edit
    was_end_k: Vec<u32>,
    schedules: Vec<u32>,
    cap_dirty: bool,
    cap_nodes: Vec<u32>,
    settles: bool,
    has_settle: bool,
    restored: Option<(Vec<(u32, LineRates)>, Vec<u32>)>,
    svc: super::service::ServiceDirty,
    /// T-4442: the lines a run begun again after its settle put back (`put_back_run`), rescheduled with the rebuild
    put: Vec<u32>,
    /// T-3542: the lines whose hours fall into the slots otherwise (`mix_moved`), taken at the first piece
    mixed: Vec<u32>,
}

/// T-4272: how an edit answered from what it touches went (`commit_local`).
pub enum Local {
    /// applied and checked, its services owed
    Answered(EditResult),
    /// it sets schedules or weekend rows: it goes the whole way (nothing changed here)
    Whole,
}

/// Op-specific flags read before a whole-path edit applies (`commit_with`); default (all empty/false) on owed runs.
#[derive(Default)]
struct EditAhead {
    /// T-752: a line switching between counts and headways, and the levels it had no trains at
    switch: Option<(u32, [bool; SLOTS])>,
    /// T-3542: the game's hours, which move every line (`reslot`)
    hours_game: bool,
    /// T-3742: the lines the edit's nudges move (`nudge::lines_of`)
    nudged: Vec<u32>,
}

/// What a whole-path edit reads of the services before it applies (`commit_with`).
struct Ahead {
    snap: RunSnap,
    edit: EditAhead,
}

/// T-3655: a line's fleet at a level: its headway, or a count line's trains (a headway line's trains follow from its
/// headway, and an edit setting it sends them anew); T-4297: in a slot its hours share between places, every one's
/// (`mix_key`), as `trains_key` reads every one's trains.
fn fleet_key(net: &Network, l: usize, s: usize) -> (u32, Option<u32>) {
    match net.auto_of(l) { Some(a) => (u32::MAX, Some(net.mix_key(l, s, a))), None => (net.trains_key(l, s), None) }
}

/// T-4283: line `l`'s weekend headways per slot, as `swap_in_weekend` puts them in `line_auto` and `fleet_key` reads them.
fn rest_auto(net: &Network, l: usize) -> [Option<u32>; SLOTS] {
    let a = net.weekend_auto(l);
    std::array::from_fn(|s| a.map(|a| net.mix_key(l, s, a)))
}

/// One entry of the undo history: the step back (the inverse and what it puts back) and, for an edit
/// off the history, the edit itself, which the redo of the edit
/// before it makes again (`TrackWorld::step`). Such an entry is never undone by itself.
#[derive(Clone, Debug)]
struct Back {
    step: (Op, Rates),
    again: Option<Op>,
}

/// Pre-Construct built costs captured for Option A pricing of a `MovePlan` (T-4864).
struct MovePlanBefore {
    old_edges_built: f64,
    stations: Vec<MovedStationBefore>,
    old_crossings_built: std::collections::BTreeMap<(u32, u32), f64>,
    splits: Vec<(u32, u32)>,
    old_passages_built: f64,
    junctions: Vec<(u32, f64)>,
}

struct MovedStationBefore {
    node: u32,
    x: f64,
    y: f64,
    level: Lv,
    base_built: f64,
    spread_built: f64,
    upgrades: f64,
}

/// What an edit touched (SPEC 6.5).
#[derive(Clone, Debug, Default)]
pub struct Dirty {
    pub edges: Vec<u32>,
    pub nodes: Vec<u32>,
    /// Positions of crossings removed or added, and their tram tracks (`Network::crossing_trams`).
    pub crossings: Vec<[f64; 3]>,
    /// Lines whose path, stops, geometry or schedule changed.
    pub lines: Vec<u32>,
    pub service: ServiceDirty,
}

#[derive(Clone, Debug)]
pub struct EditResult {
    pub dirty: Dirty,
    /// Build cost of the whole network (blueprint included) before and after, US$M.
    pub cost_before: f64,
    pub cost_after: f64,
    /// Cost of what is constructed before and after (`Network::built_cost`).
    pub built_before: f64,
    pub built_after: f64,
    /// Includes held-side and move-plan adjustments before rounding or a price override.
    pub(crate) rise: f64,
    /// What the edit costs: the increase in constructed cost. Blueprint edits cost nothing and
    /// removing constructed track refunds nothing (SPEC 6.4, Anita 2026-10-09).
    pub charge: f64,
}

#[derive(Default)]
pub(super) struct StopMemo {
    pub(super) pick: Option<((u32, u32, bool, bool), Result<super::wasm::platforms::StopPick, Option<super::runs::Runs>>)>,
    pub(super) outcome: Option<(super::wasm::platforms::CommitKey, super::wasm::platforms::CommitOutcome)>,
}

pub struct TrackWorld {
    /// Returns to retry once the load's mend has laid its crossovers.
    pub(super) load_routed: Vec<u32>,
    /// Stations to report once the load's repairs finish.
    pub(super) load_no_passing: Vec<u32>,
    pub(super) order_table: Option<Box<super::wasm::order_table::HopTable>>,
    pub(super) stop_memo: StopMemo,
    pub net: Network,
    pub svc: Service,
    /// T-4552: the 90 s gap between lines at shared stops (`gap_pass`), and the waits from real gaps (`span::gaps`), run. On
    /// for every world the game and the tools make. Tests start with it off, so those about a move or a train's timetable run
    /// on lines the pass leaves alone; the tests of the gap and the waits turn it on.
    pub gap_on: bool,
    /// T-4553: the pairs the last gap pass left under 90 s (`gap_pass`)
    pub gap_left: usize,
    /// T-4553: what the last gap pass gave each component of lines, kept while what it reads stays the same (`gap_pass`)
    pub gap_cache: super::gap_pass::GapCache,
    undo: Vec<Back>,
    /// each with the undo stack's length right after its undo (the entries above that are edits off
    /// the history made since, which a redo takes back first) and the edits off the history its undo
    /// took back, which its redo makes again (`step`)
    redo: Vec<((Op, Rates), usize, Vec<Op>)>,
    /// T-3646: the lines' states an undo or redo puts back in this commit (`Rates`), when it found
    /// the state the step left.
    restore_to: Option<(Vec<(u32, LineRates)>, bool)>,
    /// T-752: a line switching between counts and headways, whose counts this edit's settle keeps,
    /// and the levels it had no trains at (T-849: they take the headway's count, which the track
    /// trims as any headway line's)
    switching: Option<(u32, [bool; 5])>,
    /// T-1863: the lines an edit's settle may step: those sharing track, directly or through others,
    /// with what the edit changed. None settles every line off its fleet (a load, a bulk edit).
    settle_scope: Option<Vec<bool>>,
    /// T-3482: the lines the edit itself changed (their path, stops, trains or headways), sorted, with
    /// the levels they ran no trains at before it (every level of a line the edit made or brought
    /// back): no fill has given them a share there, so being short on full track does not settle them
    /// in the edit's first settle (`settle_unpaced`, up to its trim). Empty outside an edit.
    settle_edited: Vec<(u32, [bool; SLOTS])>,
    /// T-7203: the lines whose own track, stops or route the edit changed (every line, on an older save's load): only
    /// their counts can be lowered, to what their own track takes. Every other line on full track keeps its count and runs
    /// less often (`Capacity::fill`). Emptied by the settle that reads it.
    cap_lines: Vec<u32>,
    /// Whether the last edit or load lowered a line's train count.
    pub(crate) counts_lowered: bool,
    /// T-3482: `settle_edited` for the weekends' settle (`settle_weekend`), by the weekend rates.
    settle_edited_rest: Vec<(u32, [bool; SLOTS])>,
    /// T-3655: the lines the edit gave other trains or another headway, sorted, with the levels where
    /// it did (besides `settle_edited`'s): on full track there they take their share from their new
    /// fleets in the edit's first settle (`reshare_full`). Empty outside an edit.
    settle_reshare: Vec<(u32, [bool; SLOTS])>,
    /// T-3655: `settle_reshare` for the weekends' settle.
    settle_reshare_rest: Vec<(u32, [bool; SLOTS])>,
    /// T-3655: an edit the game makes off the history is being committed (`apply_off_history`,
    /// `make_again`): it seeds a re-share only where it leaves a line fewer trains than its rate
    /// runs.
    off_history: bool,
    /// T-3521: the weekend service (`settle_weekend`) where weekends were settled on their own; not
    /// saved. None: worked out again from the weekdays' at the next weekend settle.
    svc_rest: Option<Box<Service>>,
    /// Weekend rates use the weekday profiles even while the weekend capacity solve occupies svc.
    svc_week: Option<Box<Service>>,
    /// Keep saved weekend rates until the drawn round trips are ready to check them.
    weekend_as_saved: bool,
    /// T-4249: every edit rebuilds every bus line and way back, as before `lines_touched` took only those it
    /// reached (tests and timings compare with it).
    pub rebuild_all: bool,
    /// T-3388: per line and level, what `pace_merges` last paced it from. Not saved: a load takes
    /// the saved pacing as it is.
    pace_in: Vec<[PaceIn; SLOTS]>,
    /// T-3584: what the weekends' pacing (`Network::line_pace_rest`) was paced from, kept with
    /// `svc_rest` (the weekdays' start them at the first weekend settle). Not saved.
    pace_in_rest: Vec<[PaceIn; SLOTS]>,
    /// T-4272: the services edits answered from what they touch left owed (`commit_local`, `settle_owed`)
    owed: Option<Owed>,
    /// T-4272: what owed services, once worked out, touched (`take_owed_done`)
    owed_done: Option<Dirty>,
    /// T-4442: the last `Owed::run` given out
    runs: u64,
    /// T-5417: lines affected by the last committed edit.
    pub(crate) impact: Vec<LineImpact>,
    /// T-5417: one-shot flag set around `add_route` when the route is a player-drawn crossover.
    pub(crate) manual_xo: bool,
    /// T-7192/T-7202: lines owed a `line_end_k` search in the next `retime` (set by `services_time`, `commit_recorded`, or old-save load).
    pub(crate) end_k_owed: Vec<u32>,
    /// Tests: whether edits and drop assert the rule checks (`invariants_tests.rs`; off for a test that breaks them on purpose).
    #[cfg(test)]
    pub(crate) invariants: bool,
}

impl TrackWorld {
    /// T-5417: take and clear the last committed edit's impact rows.
    pub(crate) fn take_impact(&mut self) -> Vec<LineImpact> {
        std::mem::take(&mut self.impact)
    }
}

/// Why an edit that changes what is constructed was refused.
#[derive(Clone, Debug, PartialEq)]
pub enum ChargeError {
    Issues(Vec<Issue>),
    /// The edit costs `need` US$M and there is only `have`.
    Money { need: f64, have: f64 },
}

#[cfg(test)]
#[path = "world_tests.rs"]
mod tests;
