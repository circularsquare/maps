//! Edit operations with inverses, undo and redo, and what each edit dirties (SPEC 6.5,
//! notes/T-008.md 7). `TrackWorld` is what the clock worker owns: the network, the service
//! derived from it, and the undo history.

use crate::track::net::PathEntry;
use super::capacity::ResKind;
use super::net::{path_edge, EdgeData, Extra, Issue, LineAsk, LineData, LineSchedule, LineTables, Network, NodeData, PlatformAt, StationData, Weekend};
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

mod again;
mod history;
mod impact;
pub(crate) mod join;
mod load;
mod old_marks;
mod ops;
mod moved_cost;
mod planned_xo;
#[cfg(feature = "track-api")]
mod put_back;
mod remap;
mod reroute;
mod settle;

use again::Again;
pub(crate) use history::{CostReader, KeptTrial};
pub(crate) use moved_cost::flat_crossings_built;
#[cfg(feature = "track-api")]
pub(crate) use history::Sketch;
pub use history::HistoryMode;
pub use impact::{to_triples as impact_triples, Impact, LineImpact};
pub(crate) use ops::{edge_set_in, merge_dirty};
#[cfg(test)]
pub(crate) use ops::last_line_mut;
#[cfg(feature = "track-api")]
pub(crate) use put_back::LineClick;
pub use remap::{CarvedFrom, JoinPart};
pub(crate) use remap::{carry_lines, TrackRemap};
use ops::{collect_set_rates, merge_results, op_lines, pairs_as_set, plan_spread_edits, put_at, rates_moved, sets_rates, SPLIT_NONE};
use planned_xo::Applied;
use reroute::{merge_derived, Fault};
pub use settle::{auto_trains, fleet_for, SETTLE_UPDATES};
pub(crate) use settle::{fleet_estimate, shown_headway, AUTO_SLACK};
use settle::FirstCome;
#[cfg(test)]
use settle::{SETTLED,hold_circles, repeat_period, Swing, CYCLE_MAX, SETTLE_ROUNDS, SWING_NEAR, SWING_SHARE};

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
    /// A line running where it did under other piece or cut numbers (`lines_renamed`): written as `Line`, and not a
    /// reroute, so it keeps its place on full track (`FirstCome`).
    CarryLine { id: u32, data: Option<LineData> },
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
    /// Line paths through it are rewritten. Geometry does not change. All ids come from `Network::plan_cut`, so a sketch and
    /// its edit name the same ends; `ends` is empty at a blueprint node, whose host has them (an edit can widen it first), and
    /// while `conns_old`.
    Split { edge: u32, s: f64, node: u32, new_edge: u32, ends: super::tracks::CutEnds },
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
    StopTime { id: u32, run: usize, stop: usize, stop_s: Option<u32> },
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
    /// Stop node `node`'s marked platforms (`LoadTable::marks`), renamed with their track while a save loads; its inverse
    /// sets back the list it found.
    Marks { node: u32, marks: Vec<(super::net::PlatformAt, u8)> },
    /// T-8607: some tracks of a bundle made a piece of their own, first in its edit (`TrackWorld::apply_carved`).
    Carve(Vec<Op>, CarvedFrom),
    Batch(Vec<Op>),
}

impl Network {
    fn game_schedule_lines(&self) -> impl Iterator<Item = u32> + '_ {
        (0..self.line_count() as u32).filter(|&l| self.line_ok(l) && self.line_rows[l as usize] == 0)
    }
}

impl Op {
    /// T-5724: piece `id` laid as `data`, its ends marked laid.
    pub fn lay(id: u32, data: EdgeData) -> [Op; 2] {
        [Op::Edge { id, data: Some(data) }, Op::Laid(super::ends::LaidEnds::of(&[id]))]
    }
}

/// T-3646: what a settle and the departures' placing leave on one line, weekdays and weekends, as
/// an undo or redo puts it back: re-settling from the edited state lands elsewhere, since a line's
/// place on full track depends on the way there. A table not reaching the
/// line reads as its default, a weekend departure value as the weekday one (`LineSchedule::phases_of`).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct LineRates {
    tph: [f32; SLOTS],
    tph_rest: [f32; SLOTS],
    ask: LineAsk,
    /// phase, split, and the weekends' (`LineSchedule::phases_of`)
    phases: [[f32; SLOTS]; 4],
    /// its `settle_kept` and `settle_kept_rest` entries
    kept: [Vec<(u32, usize, u32, u64, u32)>; 2],
    /// T-7192/T-7202: stored whole-gap end stands (`Network::line_end_k`)
    end_k: [Option<[u32; 2]>; SLOTS],
}

/// A line cut from the lines `from`, with the trains it gets (`TrackWorld::settle_cut`).
pub(crate) struct CutLine {
    pub id: u32,
    pub from: Vec<u32>,
    pub trains: [u32; ROWS],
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
    /// The edit was made under another setting of what a line edit lays (`TrackWorld::line_edits_changed`); its undo and redo keep it.
    other_setting: bool,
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

/// T-7316: what the old trains are read from (`Service::line_state`, `Network::line_tables`) as they were
/// before an owed run (and before an edit on the whole path, `Ahead`), so what an edit moved is found by comparison and only
/// changed lines' old trains are read at the end.
struct RunSnap {
    lines: super::service::LineSvcs,
    moves: Vec<super::moves::Moves>,
    line_ok: Vec<bool>,
    rest_none: bool,
    tables: LineTables,
}

impl RunSnap {
    fn capture(w: &TrackWorld) -> RunSnap {
        let (lines, moves) = w.svc.line_state();
        RunSnap {
            lines,
            moves,
            line_ok: (0..w.net.line_count() as u32).map(|l| w.net.line_ok(l)).collect(),
            rest_none: w.svc_rest.is_none(),
            tables: w.net.line_tables(),
        }
    }

    fn line_ok(&self, l: u32) -> bool {
        self.line_ok.get(l as usize).copied().unwrap_or(false)
    }

    fn line_rates_of(&self, l: u32) -> Option<LineRates> {
        if !self.line_ok(l) {
            return None;
        }
        let (t, i) = (&self.tables, l as usize);
        let z = [0.0; SLOTS];
        Some(LineRates {
            tph: t.line_tph[i],
            tph_rest: t.line_tph_rest.get(i).copied().unwrap_or(z),
            ask: t.schedule().ask_of(i),
            phases: t.schedule().phases_of(i),
            kept: [net::kept_slice(&t.settle_kept, l).to_vec(), net::kept_slice(&t.settle_kept_rest, l).to_vec()],
            end_k: t.line_end_k.get(i).copied().unwrap_or([None; SLOTS]),
        })
    }

    /// Whether line `l`'s rates (`LineRates`) moved since `self`, and whether anything else its old trains are read from did.
    #[deny(unused_variables)]
    fn line_moved(&self, w: &TrackWorld, l: usize) -> (bool, bool) {
        let RunSnap { lines, moves, line_ok: _, rest_none: _, tables } = self;
        let (was, now) = (self.line_ok(l as u32), w.net.line_ok(l as u32));
        let (rates, setup) = tables.line_moved(&w.net, l);
        let rates = was != now || was && rates;
        let rebuilt = match (lines.get_arc(l), w.svc.lines.get_arc(l)) {
            (Some(a), Some(b)) => !std::sync::Arc::ptr_eq(a, b),
            (None, None) => false,
            _ => true,
        };
        (rates, setup || rebuilt || moves.get(l).map_or(&[][..], |m| &**m) != w.svc.moves.get(l).map_or(&[][..], |m| &**m))
    }

    fn same_rates(&self, w: &TrackWorld, l: usize) -> bool {
        !self.line_moved(w, l).0
    }

    /// T-7316: lines whose `Arc<LineSvc>`, moves, rates or setup changed since `self` (every line if a figure of the whole
    /// game's did).
    fn changed_lines(&self, w: &TrackWorld) -> Vec<usize> {
        let n = w.svc.lines.len().max(self.lines.len()).max(w.net.line_count()).max(self.line_ok.len());
        (0..n).filter(|&l| {
            let (rates, setup) = self.line_moved(w, l);
            rates || setup
        }).collect()
    }

    /// T-7316/T-7267: exchange `self`'s services, moves and tables with `w`'s in one place.
    #[deny(unused_variables)]
    fn swap_into(&mut self, w: &mut TrackWorld) {
        let RunSnap { lines, moves, line_ok: _, rest_none: _, tables } = self;
        std::mem::swap(&mut w.svc.lines, lines);
        std::mem::swap(&mut w.svc.moves, moves);
        w.net.swap_line_tables(tables);
    }

    /// T-7316: run `f` with `self`'s pre-run `LineSvcs`, moves, and tables swapped into `w`, then swap back.
    fn with_old<R>(&mut self, w: &mut TrackWorld, f: impl FnOnce(&TrackWorld) -> R) -> R {
        self.swap_into(w);
        let r = f(w);
        self.swap_into(w);
        r
    }
}

/// T-4272: what the edits answered from what they touch (`commit_local`, `step_local`) left for their services: what they
/// touched and derived, put together, and where the entry that takes what the services moved sits (`from`). `trains`: one
/// of them can move a running line's trains. T-4442 (her 11-27 yes): those that can are owed together too, so a quick run
/// of clicks is worked out as one edit; `clicks` counts them, none once all are undone with the train work begun (T-7966),
/// `run` is on each one's undo entry.
struct Owed {
    t: super::net::Touch,
    stored_stops: Vec<std::sync::OnceLock<Option<Box<LineSvc>>>>,
    der: super::net::Derived,
    from: OwedFrom,
    trains: bool,
    clicks: u32,
    run: u64,
    /// T-7316: pre-run `LineSvcs`, moves, and flat rate tables taken before the first click applied.
    snap: RunSnap,
    /// T-7318: per alive line whose service an answered edit in this run set, the rates and settings its last apply left (for `put_back_run`)
    set_rates: Vec<(u32, [f32; SLOTS], LineAsk)>,
    /// T-4442: the train work begun a piece at a time (`settle_owed_step`)
    part: Option<Part>,
    /// T-7316 test check: whole-save `before_edit` taken at the start of a one-click run to assert against the late scoped read.
    #[cfg(test)]
    full_before: Option<super::service::Before>,
}

/// T-4442: owed train work begun: how many pieces are done (`stage`). `stale`:
/// a click was owed together since or taken back, or the settle was called off, so it begins again over all of them, from `Owed::snap`; after the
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
    /// The lines the pieces after read and write: those sharing track, directly or through others, with what was touched
    scope: std::rc::Rc<Scope>,
    /// T-4442: the lines a run begun again after its settle put back (`put_back_run`), rescheduled with the rebuild
    put: Vec<u32>,
    /// T-3542: the lines whose hours fall into the slots otherwise (`mix_moved`), taken at the first piece
    mixed: Vec<u32>,
    asked: settle::Asked,
}

impl Begun {
    /// Whether no train runs otherwise after the edit, so the pieces after `services_begin` have nothing to do.
    fn idle(&self, w: &TrackWorld, t: &super::net::Touch, snap: &RunSnap, edit: &EditAhead) -> bool {
        !self.settles && !self.has_settle && t.weekend.is_empty() && edit.nudged.is_empty() && w.end_k_owed.is_empty()
            && self.restored.as_ref().is_none_or(|(set, _)| set.is_empty() && w.net.rest_solved == snap.tables.rest_solved)
    }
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
    /// T-3742: the lines whose trains the edit moves with nothing to rebuild or settle (`nudge::lines_of`)
    nudged: Vec<u32>,
}

/// What a whole-path edit reads of the services before it applies (`commit_with`).
struct Ahead {
    snap: RunSnap,
    edit: EditAhead,
}

/// T-4239, T-4283: line `l`'s headways `auto` (its weekdays' or weekends') per slot, None for a line set by count; T-4297:
/// in a slot its hours share between places, every one's (`mix_key`).
fn auto_keys(n: LineSchedule, l: usize, auto: Option<[u32; 5]>) -> [Option<u32>; SLOTS] {
    std::array::from_fn(|s| auto.map(|a| n.mix_key(l, s, a)))
}

/// One entry of the undo history: the step back (the inverse and what it puts back) and, for an edit
/// off the history, the edit itself, which the redo of the edit
/// before it makes again (`TrackWorld::step`). Such an entry is never undone by itself.
#[derive(Clone, Debug)]
struct Back {
    step: (Op, Rates),
    again: Option<Again>,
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
    /// The cuts it made at planned junctions, so a price can follow a piece to its parts (`TrackRemap::cut_roots`).
    pub(crate) cuts: Vec<TrackRemap>,
}

#[derive(Clone, Default)]
pub(super) struct StopMemo {
    pub(super) pick: Option<((u32, u32, bool), Result<super::wasm::platforms::StopPick, Vec<super::net::LineData>>)>,
    pub(super) via: Option<(super::wasm::vias::ViaAsk, Option<super::wasm::vias::ViaSlot>)>,
    pub(super) outcome: Option<(super::wasm::platforms::CommitKey, super::wasm::platforms::CommitOutcome)>,
}

/// What a load compares of a line, read before its first repair and again once it is done.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct LineNote {
    /// Whether its route was all built.
    pub built: bool,
    /// Its run's and its return's length, m. As loaded with no return, the run's where 0.4 ran back along it
    /// (`Network::retraced`). None where no path is known, as on a bus or ferry.
    pub len: [Option<f64>; 2],
    /// Each schedule row's trains, and its trains an hour. Empty for a bus or ferry.
    pub rows: Vec<(u32, f32)>,
}

pub struct TrackWorld {
    /// Returns to retry once the load's mend has laid its crossovers.
    pub(super) load_routed: Vec<u32>,
    /// Stations to report once the load's repairs finish.
    pub(super) load_no_passing: Vec<u32>,
    /// Every line as saved, from before any load step routes a line until the load ends. Empty until read; None outside
    /// a load.
    pub(super) load_lines: Option<Vec<LineNote>>,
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
    redo: Vec<((Op, Rates), usize, Vec<Again>)>,
    /// T-3646: the lines' states an undo or redo puts back in this commit (`Rates`), when it found
    /// the state the step left.
    restore_to: Option<(Vec<(u32, LineRates)>, bool)>,
    /// T-752: a line switching between counts and headways, whose counts this edit's settle keeps,
    /// and the levels it had no trains at (T-849: they take the headway's count, which the track
    /// trims as any headway line's)
    switching: Option<(u32, [bool; 5])>,
    /// T-1863, T-7313: the only lines an edit's settle reads and writes: those sharing track, directly or through others,
    /// with what the edit changed. None is every line (a load, a bulk edit). Read through `TrackWorld::scope`.
    settle_scope: Option<std::rc::Rc<Scope>>,
    /// T-7517: each line's place on full track, from an edit's settle to its timing (`services_settle`, `services_time`).
    /// None outside an edit: every line starts level, and every line in scope is set to what it runs.
    first: Option<FirstCome>,
    /// Whether the last edit or load set a line's trains or headways to what runs.
    pub(crate) counts_lowered: bool,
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
    /// T-4272: the services edits answered from what they touch left owed (`commit_local`, `settle_owed`)
    owed: Option<Owed>,
    /// T-4272: what owed services, once worked out, touched (`take_owed_done`)
    owed_done: Option<Dirty>,
    /// T-4442: the last `Owed::run` given out
    runs: u64,
    /// T-5417: lines affected by the last committed edit.
    pub(crate) impact: Vec<LineImpact>,
    /// T-5417, T-7337: the crossovers the player drew that the next edit lays or constructs, which lines may move onto.
    pub(crate) drawn_xos: Vec<u32>,
    /// T-7192/T-7202: lines owed a `line_end_k` search in the next `retime` (set by `services_time`, `commit_recorded`, or old-save load).
    pub(crate) end_k_owed: Vec<u32>,
    /// Tests: whether edits and drop assert the rule checks (`invariants_tests.rs`; off for a test that breaks them on purpose).
    #[cfg(test)]
    pub(crate) invariants: bool,
    /// `line_broken` describes the network without these plans.
    plans_on: usize,
    /// `shown_after` is on: a built piece stays whole at its planned branches, under the id the map knows.
    whole_hosts: bool,
    /// The line being drawn, whose type each edit takes from its route (`auto_type_ops`).
    pub(crate) auto_type: Option<u32>,
    /// Sketches and kept trials change the network without notifying price readers.
    sketches: Vec<Op>,
}

impl TrackWorld {
    /// T-5417: take and clear the last committed edit's impact rows.
    pub(crate) fn take_impact(&mut self) -> Vec<LineImpact> {
        std::mem::take(&mut self.impact)
    }
}

/// The lines a settle works on (`TrackWorld::settle_scope`): sorted, and as a flag per line. Closed under sharing a capacity
/// resource (`TrackWorld::sharing_closure`), so a line outside it runs the same whatever the settle does inside.
struct Scope {
    lines: Vec<u32>,
    on: Vec<bool>,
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
