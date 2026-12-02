//! Edit operations with inverses, undo and redo, and what each edit dirties (SPEC 6.5,
//! notes/T-008.md 7). `TrackWorld` is what the clock worker owns: the network, the service
//! derived from it, and the undo history.

use crate::track::net::PathEntry;
use super::capacity::ResKind;
use super::net::{path_dir, path_edge, path_part, with_part, with_piece, EdgeData, Extra, Issue, LineData, Network, NodeData, PlatformAt, RoutedBack, StationData, Weekend};
use super::lv::Lv;
use super::moves::Move;
use super::params::*;
use super::service::{Service, ServiceDirty};
use super::twin::Twin;

/// A line's trains, rates and stop-to-stop times (by run, then level), as demand reads them.
type DemandView = (Option<[u32; 5]>, [f32; SLOTS], [Vec<Vec<f64>>; 2]);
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
    /// T-3954: keep `back` as a line's routed return run (`Network::line_back`), or none.
    Back { id: u32, back: Option<RoutedBack> },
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
    /// T-5003: set line `id`'s stored share count (`Network::line_share_count`); its inverse restores the previous count.
    LineShares { id: u32, shares: u8 },
    /// T-4864: replace the pending geometry move plan for constructed track and stations (`Network::move_plan`).
    MovePlan(super::net::MovePlan),
    /// T-5170: replace station `node`'s stored spread pushes (`Station::spread`); inverse restores the previous list.
    Spread { node: u32, pushes: Vec<super::net::Push> },
    /// T-5170: carry stored spread pushes from joined pieces onto `target` at apply time (so multiple joins in one
    /// batch compose sequentially instead of overwriting each other); inverse restores each changed station via `Op::Spread`.
    JoinSpread {
        target: u32,
        /// `(old_piece, flip, old_len, offset_on_target, key_map: Vec<(old_key, new_key)>)`
        parts: Vec<(u32, bool, f64, f64, Vec<(u8, u8)>)>,
    },
    Batch(Vec<Op>),
}

/// T-3961: most rounds of `TrackWorld::merge_old_stations` (each merges a station of every pair of neighbours).
const MERGE_ROUNDS: usize = 64;
/// Trains off its fleet a settle stops at: a line within it is settled.
const SETTLED: f64 = 0.0001;
/// Most rounds of one settle.
const SETTLE_ROUNDS: usize = 80;
/// T-3482: trains an hour a round may move a line the edit changed by before its share of full
/// track counts as found.
const EDITED_SETTLED_TPH: f32 = 0.01;
/// T-3655: most fills of an edit's share of full track (`reshare_full`).
const RESHARE_PASSES: usize = 8;
/// T-3655: trains under its fleet a line the share of full track leaves is kept at (`reshare_full`),
/// as near as a swinging line is (T-1283).
const RESHARE_NEAR: f64 = SWING_NEAR;
/// T-3655: trains under its fleet a line the share leaves over it is taken to.
const RESHARE_UNDER: f64 = 0.001;
/// T-3655: `RESHARE_NEAR` for a line whose shortfall turned `SWING_TURNS` times in the share's passes, its
/// rate each time within `RESHARE_BRACKET` of the last.
const RESHARE_JUMP: f64 = 0.5;
const RESHARE_BRACKET: f64 = 0.002;
/// T-3655: share of the higher of its last two rates they must be apart for the secant across a
/// turn: a start that far off (a held share a load left) is no bracket halving closes in a few passes.
const RESHARE_STALE: f64 = 0.5;
/// T-3655: most rounds of taking lines the share leaves over their fleets under them.
const RESHARE_LOWER: usize = 3;
/// T-3655: share of its fleet (at most `RESHARE_NEAR` trains) a line may be off by and not join
/// another fill of the share: the end below takes a line over its fleet under it and keeps one under it.
const RESHARE_CLOSE: f64 = 0.001;

thread_local! {
    /// T-3655: the settle rounds run on this thread (each a service update), for tests and probes
    /// to count an edit's cost in rounds.
    pub static SETTLE_UPDATES: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}
/// T-3233, T-4194: the longest repeat a settle looks for, in rounds. Each sharing group of lines
/// circles with a period of its own (2-5 in the Tokyo save), so the longer the look back the sooner
/// a circling network is caught; 80 is the cap, so any repeat that can still end the settle early
/// is seen. Each round compares against this many saved states, which costs far less than a round.
const CYCLE_MAX: usize = SETTLE_ROUNDS;

/// T-4194: the rounds back (1..=seen.len()) the state `now` last occurred, the nearest first.
fn repeat_period<S: PartialEq>(seen: &std::collections::VecDeque<S>, now: &S) -> Option<usize> {
    (1..=seen.len()).find(|&p| &seen[seen.len() - p] == now)
}
/// Within this many trains of its fleet, a line whose shortfall keeps turning is settled (T-1283).
const SWING_NEAR: f64 = 0.05;
/// T-4194: the same for a line on headways, in the settle's rounds.
const SETTLE_SWING_NEAR: f64 = 0.25;
/// Turns that do not shrink the shortfall by half before it counts as circling (T-1283), and turns
/// to one side at `SWING_SAME` of the first of them before a wider circle does (T-4239).
const SWING_TURNS: u8 = 3;
/// T-4239: a wider circle is settled within this share of the line's trains. A passing-track wait
/// or a following loss (`overtake`) steps as the rates pass a threshold, so a round trip jumps by a
/// share of itself (0.4-3% on Tokyo's trunks) and its fleet turns that share of its trains about
/// its fit (0.2 of 14), past `SWING_NEAR`.
const SWING_SHARE: f64 = 0.03;
/// T-4239: a turn to a side counts toward a wider circle when its shortfall is at least this share
/// of the first turn there since the count began; a smaller one begins it again. A circle comes
/// back to each side at the size it left. A swing that converges shrinks, and fails this within a
/// turn or two unless it shrinks by under a tenth a turn there, too slowly to settle before the cap.
/// Halving alone (T-1283) also counts a slow overshoot, which is harmless only within `SWING_NEAR`.
const SWING_SAME: f64 = 0.8;
/// T-4239: a line on headways is held this many trains under its need at most: `trim_auto` drops
/// the whole trains a line has to spare.
const SWING_SPARE_MAX: f64 = 1.0;

/// T-1283, T-4239: what a settle keeps of one line's shortfall at one level from round to round,
/// for its two catches of a line no rate fits.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Swing {
    /// the sign the shortfall last had (0 before it had one)
    sign: i8,
    /// T-1283: the turns within its bound that did not shrink by half, and the size at the last
    near_turns: u8,
    near_size: f64,
    /// T-4239: the size at the last turn, either side
    last: f64,
    /// T-4239, per side (fleet short, trains to spare): the size at the first turn of the count
    /// there, and the turns there since at `SWING_SAME` of it or more, that one included
    first: [f64; 2],
    turns: [u8; 2],
    /// T-4239: held by the wider catch, and freed once a settle by a line sharing its track
    /// (`hold_circles`)
    held: bool,
    freed: bool,
}

impl Swing {
    /// The round's shortfall `short`, with T-1283's bound `near` and T-4239's `wide` (trains).
    /// The side (0 fleet short, 1 trains to spare) a turn came back to for the `SWING_TURNS`th
    /// time at the size it left, where the wider catch may hold the line.
    fn turn(&mut self, short: f64, near: f64, wide: f64) -> Option<usize> {
        let sign = if short >= SETTLED { 1 } else if short <= -SETTLED { -1 } else { 0 };
        let turned = sign != 0 && self.sign != 0 && sign != self.sign;
        let size = short.abs();
        if size >= near {
            (self.near_turns, self.near_size) = (0, 0.0);
        } else if turned {
            // counted only up to the test below, so a repeat is seen (T-3233)
            if size >= 0.5 * self.near_size { self.near_turns = (self.near_turns + 1).min(SWING_TURNS); }
            self.near_size = size;
        }
        if sign != 0 { self.sign = sign; }
        if size >= wide {
            (self.last, self.first, self.turns, self.held) = (0.0, [0.0; 2], [0; 2], false);
            return None;
        }
        if !turned { return None; }
        let side = (sign > 0) as usize;
        let mut back = None;
        // a swing within `near` on both sides is T-1283's
        if size.max(self.last) >= near {
            if self.first[side] > 0.0 && size >= SWING_SAME * self.first[side] {
                self.turns[side] = (self.turns[side] + 1).min(SWING_TURNS);
            } else {
                (self.first[side], self.turns[side]) = (size, 1);
            }
            if self.turns[side] >= SWING_TURNS { back = Some(side); }
        }
        self.last = size;
        back
    }
}

/// T-4239: of the lines whose wider circles came back this round (`back`: index, level, share of
/// its trains), the widest first (then by index), each is held where none of the lines sharing
/// track with it (`mates`, sorted) was held this round: two lines circling each other are held
/// one at a time, as the second's circle may have been the first's doing. For the same reason a
/// hold frees the lines sharing its track held before it, each once a settle, so holds end.
fn hold_circles(swings: &mut [[Swing; SLOTS]], mut back: Vec<(usize, usize, f64)>, mates: impl Fn(usize) -> Vec<usize>) {
    back.sort_by(|a, b| b.2.total_cmp(&a.2).then(a.0.cmp(&b.0)).then(a.1.cmp(&b.1)));
    let mut now: Vec<(usize, usize)> = vec![];
    for (j, lev, _) in back {
        let m = mates(j);
        if now.iter().any(|&(k, l)| l == lev && m.binary_search(&k).is_ok()) {
            continue;
        }
        swings[j][lev].held = true;
        now.push((j, lev));
        for &k in &m {
            let s = &mut swings[k][lev];
            if s.held && !s.freed {
                (s.held, s.freed) = (false, true);
            }
        }
    }
}

/// Most rounds of "count from round trip, settle" a headway line's counts get per edit (T-625).
const AUTO_ROUNDS: usize = 5;
/// T-2973: count lines at a merge run one headway when theirs are within this share of the longest
/// (Anita, 2026-11-10: "3% seems like a reasonable cap"), and the pacing settles in at most this
/// many rounds.
const PACE_SHARE: f64 = 0.03;
/// T-2973: and keep the longest's headway this much over it (as a headway line may run 0.5% over).
const PACE_SLACK: f64 = 0.002;
/// T-2973: a merge this full is shared out evenly.
const PACE_FULL_RHO: f64 = 0.98;
const PACE_ROUNDS: usize = 3;
/// T-3931: most rounds of "round trip from the trains' own timetables, settle, time again" per
/// retime (`TrackWorld::retime`).
const OWN_END_ROUNDS: usize = 2;
/// T-4820: most extra rounds of "gap pass, time again" per retime while the timed pairs it moves as one change.
const GAP_ROUNDS: usize = 3;
/// T-3388: a count line's headway moving by no more than this share keeps its merge's pacing, while
/// the line can still run its pace. A line on the edge of a set moves its own round trip by about
/// 0.2% as it joins or leaves it.
const PACE_HOLD: f64 = 0.005;

/// T-3388: what one line's pacing at one level was last worked out from (`TrackWorld::pace_in`):
/// its headway (0 when it took no part), whether its merge was full, its group (least line, line
/// count), the set it was put in (the set's longest line), and whether it was paced in this
/// settle, so its headway has not yet moved with its own pacing.
#[derive(Clone, Copy, Debug, PartialEq)]
struct PaceIn {
    h: f64,
    full: bool,
    group: (u32, u32),
    set: u32,
    fresh: bool,
}
const NO_SET: u32 = u32::MAX;
impl Default for PaceIn {
    fn default() -> Self {
        PaceIn { h: 0.0, full: false, group: (NO_SET, 0), set: NO_SET, fresh: false }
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
}

/// T-3646: an edit's effect on the settled state, to undo exactly: per line it moved, its state
/// after the edit (what the undo expects to find) and before it (what the undo puts back), and the
/// weekends' `rest_solved` the same way. An undo that finds anything else (an edit off the history
/// came between, the load's cap lowering) settles instead.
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

/// T-4272: what the edits answered from what they touch (`commit_local`) left for their services: what they touched and
/// derived, put together, and the undo entry of the first of them, which takes what the services moved. `trains`: one of
/// them can move a running line's trains. T-4442 (her 11-27 yes): those that can are owed together too, so a quick run
/// of clicks is worked out as one edit; `later` counts the clicks after the first, `run` is on each one's undo entry.
struct Owed {
    t: super::net::Touch,
    der: super::net::Derived,
    first: usize,
    trains: bool,
    later: u32,
    run: u64,
    /// T-4442: the train work begun a piece at a time (`settle_owed_step`)
    part: Option<Part>,
}

/// T-4442: owed train work begun: what it read before its first piece, and how many pieces are done (`stage`). `stale`:
/// a click was owed together since, so it begins again over all of them, from what it read before the run; after the
/// settle (`RATES_SET`), with the rates and departures put back as they were then (`put_back_run`).
struct Part {
    stage: u8,
    stale: bool,
    before: Vec<Option<LineRates>>,
    solved: bool,
    /// no weekend service before the run (its weekend settle makes one)
    rest_none: bool,
    ahead: Ahead,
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
    schedules: Vec<u32>,
    cap_dirty: bool,
    cap_nodes: Vec<u32>,
    settles: bool,
    before: Option<Vec<DemandView>>,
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
    /// it sets a line's trains, rates, rows or twin: it goes the whole way (nothing changed here)
    Whole,
}

/// What an edit reads of the services before it applies (`commit_with`), or before owed services are worked out
/// (`settle_owed`): no track or station edit moves any of it.
struct Ahead {
    /// T-3482: each line's rates, weekdays' and weekends', None for a line not there
    had: Vec<Option<[[f32; SLOTS]; 2]>>,
    worked: [bool; SLOTS],
    /// T-3655: each line's fleet per level: its headway, or a count line's trains
    keys: Vec<Option<[(u32, Option<u32>); SLOTS]>>,
    /// T-4283: each line's weekend headways per level, as the weekend settle reads them
    keys_rest: Vec<Option<[Option<u32>; SLOTS]>>,
    /// T-752: a line switching between counts and headways, and the levels it had no trains at
    switch: Option<(u32, [bool; SLOTS])>,
    /// T-3542: the game's hours, which move every line (`reslot`)
    hours_game: bool,
    /// T-3742: the lines the edit's nudges move (`nudge::lines_of`)
    nudged: Vec<u32>,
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

impl Ahead {
    /// The levels each of `lines` ran no trains at (every worked level of a line not there before).
    fn none_at(&self, lines: &[u32], row: usize) -> Vec<(u32, [bool; SLOTS])> {
        let worked = self.worked;
        lines.iter().map(|&l| (l, self.had.get(l as usize).copied().flatten().map_or(worked, |r| std::array::from_fn(|s| worked[s] && r[row][s] == 0.0)))).filter(|e| e.1.contains(&true)).collect()
    }
    /// The levels each of `lines` the edit gave other trains or another headway at, where it ran trains before (the
    /// others are `none_at`'s).
    fn reshare_at(&self, net: &Network, lines: &[u32]) -> Vec<(u32, [bool; SLOTS])> {
        let zero = self.none_at(lines, 0);
        lines.iter().filter(|&&l| net.line_ok(l)).filter_map(|&l| {
            let k = self.keys.get(l as usize).copied().flatten()?;
            let z = zero.iter().find(|e| e.0 == l).map_or([false; SLOTS], |e| e.1);
            let at: [bool; SLOTS] = std::array::from_fn(|s| self.worked[s] && !z[s] && k[s] != fleet_key(net, l as usize, s));
            at.contains(&true).then_some((l, at))
        }).collect()
    }
}

/// One entry of the undo history: the step back (the inverse and what it puts back) and, for an edit
/// off the history (the load's cap lowering, T-3528), the edit itself, which the redo of the edit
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

/// The lines an op sets, where it sets nothing but lines' trains, headways and rows; None for any
/// other op (track, stations, the game's rows or hours, a line's path).
fn op_lines(op: &Op) -> Option<Vec<u32>> {
    match op {
        Op::TrainCounts { id, .. } | Op::AutoTrains { id, .. } | Op::Weekend { id, .. } | Op::Extra { id, .. } => Some(vec![*id]),
        Op::Nudge(v) => Some(v.iter().map(|x| x.line).collect()),
        Op::MoveTrain { line, .. } => Some(vec![*line]),
        Op::AutoSpace { id, .. } | Op::DailySchedule { id, .. } => Some(vec![*id]),
        Op::Batch(v) => v.iter().map(op_lines).collect::<Option<Vec<_>>>().map(|v| v.concat()),
        _ => None,
    }
}

/// T-4771: the data the last op in `ops` setting line `l` gives it (inside batches too; None inside where it removes the
/// line), to change in place; None where no op sets it.
pub(crate) fn last_line_mut(ops: &mut [Op], l: u32) -> Option<&mut Option<LineData>> {
    for o in ops.iter_mut().rev() {
        match o {
            Op::Line { id, data } if *id == l => return Some(data),
            Op::Batch(v) => {
                if let Some(d) = last_line_mut(v, l) {
                    return Some(d);
                }
            }
            _ => {}
        }
    }
    None
}

/// T-4771: `ops`, an edit renaming platforms (`PlatformsAt::slots_moved`), with every line's platform picks renamed by the
/// same map `to` (`LineData::plats_moved`, `lines_renamed`).
pub(crate) fn plats_renamed(net: &Network, ops: &mut Vec<Op>, to: impl Fn(u32, u8, u8) -> (u8, u8)) {
    lines_renamed(net, ops, |l| !net.line_plats(l).is_empty(), |d| d.plats_moved(&to));
}

/// T-4819: `ops`, an edit joining pieces, with every line's one-way stops at the anchors `flipped` names (on a piece
/// that ran against the joined one) turned with their piece (`LineData::ones_flipped`), as `plats_renamed` does picks.
pub(crate) fn ones_flipped(net: &Network, ops: &mut Vec<Op>, flipped: impl Fn(u32) -> bool) {
    lines_renamed(net, ops, |l| net.line_ones(l).iter().any(|x| x.1 < 2 && flipped(x.0)), |d| d.ones_flipped(&flipped));
}

/// `ops` with `rename` applied to each line `has` names: in the batch's own op for the line where it has one, so its
/// other changes stay, else in an op of its own after the rest where `rename` changed it.
fn lines_renamed(net: &Network, ops: &mut Vec<Op>, has: impl Fn(u32) -> bool, rename: impl Fn(&mut LineData) -> bool) {
    for l in (0..net.line_count() as u32).filter(|&l| net.line_ok(l) && !(net.shares_on && net.is_share(l)) && has(l)) {
        match last_line_mut(ops, l) {
            Some(Some(d)) => {
                rename(d);
            }
            Some(None) => {}
            None => {
                let Some(mut d) = net.line_data(l) else { continue };
                if rename(&mut d) {
                    ops.push(Op::Line { id: l, data: Some(d) });
                }
            }
        }
    }
}

/// T-4048: `op` sets only links and separated pairs, each already as it would set it.
fn pairs_as_set(net: &Network, op: &Op) -> bool {
    match op {
        Op::Link { pair, on } => net.links.contains(&[pair[0].min(pair[1]), pair[0].max(pair[1])]) == *on,
        Op::Apart { pair, on } => net.is_apart(pair[0], pair[1]) == *on,
        Op::Batch(v) => !v.is_empty() && v.iter().all(|o| pairs_as_set(net, o)),
        _ => false,
    }
}

/// `next` folded into `all`: what either touched, costs from the first before and the last after.
fn merge_results(all: &mut Option<EditResult>, next: EditResult) {
    let Some(a) = all.as_mut() else {
        *all = Some(next);
        return;
    };
    merge_dirty(&mut a.dirty, next.dirty);
    a.cost_after = next.cost_after;
    a.built_after = next.built_after;
    a.charge += next.charge;
}

/// What `n` touched put with `d`.
pub(crate) fn merge_dirty(d: &mut Dirty, n: Dirty) {
    fn join(a: &mut Vec<u32>, b: Vec<u32>) {
        a.extend(b);
        a.sort_unstable();
        a.dedup();
    }
    join(&mut d.edges, n.edges);
    join(&mut d.nodes, n.nodes);
    d.crossings.extend(n.crossings);
    join(&mut d.resources, n.resources);
    join(&mut d.lines, n.lines);
    join(&mut d.service.rebuilt, n.service.rebuilt);
    join(&mut d.service.recomputed, n.service.recomputed);
    join(&mut d.service.shared, n.service.shared);
    join(&mut d.service.demand, n.service.demand);
}

/// T-4272: whether an applied edit, by `inv` its inverse (which holds each line it set as it was), made or removed a line
/// or set one's trains, headways, rates, rows or twin: a twin made or let go with its parent's trains halved or doubled
/// (T-3333, `apply_rerouted`). What the services and the undo read ahead of an edit (`Ahead`, `line_rates_all`) is
/// read only after an answered edit applied (`settle_owed`), which is the same only where it set none of that: a line
/// moved through a new station or around a split keeps it all.
fn sets_rates(net: &Network, inv: &Op) -> bool {
    match inv {
        Op::Batch(v) => v.iter().any(|o| sets_rates(net, o)),
        Op::LineShares { .. } => true,
        Op::Line { id, data } => {
            match (data, net.line_data(*id)) {
                (Some(was), Some(now)) => !was.same_service(&now),
                (None, None) => false,
                _ => true,
            }
        }
        _ => false,
    }
}

/// T-3646: per line whose `LineRates` moved from `before` to `after`: the line, its rates after and before.
fn rates_moved(before: &[Option<LineRates>], after: &[Option<LineRates>]) -> Vec<(u32, Option<LineRates>, Option<LineRates>)> {
    (0..before.len().max(after.len())).filter_map(|l| {
        let (b, a) = (before.get(l).cloned().flatten(), after.get(l).cloned().flatten());
        (b != a).then_some((l as u32, a, b))
    }).collect()
}

/// A line's departure split where the table does not reach it (as a load grows it).
const SPLIT_NONE: [f32; SLOTS] = [0.5; SLOTS];

/// `v[l] = x`, growing `v` with `none` only where `x` is not `none` (`LineRates` reads a table
/// that does not reach a line as `none`).
fn put_at<T: Copy + PartialEq>(v: &mut Vec<T>, l: usize, x: T, none: T) {
    if v.len() <= l {
        if x == none { return; }
        v.resize(l + 1, none);
    }
    v[l] = x;
}

/// How far over the chosen headway the real one may run: a line's round trip moves a little with
/// its own train count, and a train more for a few seconds would be noise (T-625).
pub(crate) const AUTO_SLACK: f64 = 1.005;

/// `auto_trains` with a chosen slack over `headway_s` (T-5039: `1.0` where a headway line is timed
/// with another at passing stations, so neither stretches and drifts off the other).
pub fn auto_trains_at(trip_s: f64, headway_s: u32, slack: f64) -> u32 {
    if headway_s == 0 || !(trip_s > 0.0) { return 0; }
    ((trip_s / (headway_s as f64 * slack) - 1e-6).ceil().max(0.0) as u32).min(9999)
}

/// The fewest whole trains that keep a headway of `headway_s` over a round trip of `trip_s`
/// (T-625); a headway of 0 is no service.
pub fn auto_trains(trip_s: f64, headway_s: u32) -> u32 {
    auto_trains_at(trip_s, headway_s, AUTO_SLACK)
}

/// T-679: `want` trains for a headway of `headway_s`, clamped to the whole trains that fit when the
/// line's track takes at most `most_tph` trains an hour and the headway is at that limit or within
/// `AUTO_SLACK` of it: rounding up would cross the limit and hold a train out. At least one train
/// runs. A headway well under the limit keeps its count, so the trains that do not fit wait at the
/// ends and the panel warns.
pub fn clamp_auto(want: u32, trip_s: f64, headway_s: u32, most_tph: f64) -> u32 {
    if want == 0 || !(most_tph > 0.0) || !most_tph.is_finite() || headway_s as f64 * AUTO_SLACK < 3600.0 / most_tph {
        return want;
    }
    want.min(((most_tph * trip_s / 3600.0 + 1e-6).floor() as u32).max(1))
}

/// What an edit touched (SPEC 6.5).
#[derive(Clone, Debug, Default)]
pub struct Dirty {
    pub edges: Vec<u32>,
    pub nodes: Vec<u32>,
    /// Positions of crossings removed or added, and their tram tracks (`Network::crossing_trams`).
    pub crossings: Vec<[f64; 3]>,
    /// Resources (indices into `svc.cap.res`, valid until the next edit) on touched track or used
    /// by a directly changed line.
    pub resources: Vec<u32>,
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
    /// What the edit costs: the increase in constructed cost. Blueprint edits cost nothing and
    /// removing constructed track refunds nothing (SPEC 6.4, Anita 2026-10-09).
    pub charge: f64,
}

pub struct TrackWorld {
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
    /// runs. The load's cap lowering leaves held lines' counts over what they run, so they keep the
    /// rates the player saved.
    off_history: bool,
    /// T-3521: the weekend service (`settle_weekend`) where weekends were settled on their own; not
    /// saved. None: worked out again from the weekdays' at the next weekend settle.
    svc_rest: Option<Box<Service>>,
    /// T-3521: a load keeps the save's weekend rates as they are (`reload`), to the bit, and the
    /// weekend service is worked out at the first edit that settles them.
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
    /// T-5003: saved derived share slots across nested `sketch_with_twins` / `unsketch` calls.
    #[cfg(feature = "track-api")]
    sketch_shares: Vec<Option<Vec<ShareSlotSnap>>>,
}

/// T-5003: snapshot of a derived share slot for rollback of trials, refused edits and sketches (never on the undo stack).
#[derive(Clone)]
struct ShareSlotSnap {
    id: u32,
    share: (u32, u8),
    data: LineData,
    tph: [f32; SLOTS],
    tph_rest: [f32; SLOTS],
    phase: [f32; SLOTS],
    split: [f32; SLOTS],
    pace: [f32; SLOTS],
    phase_rest: [f32; SLOTS],
    split_rest: [f32; SLOTS],
    pace_rest: [f32; SLOTS],
    back: Option<super::net::RoutedBack>,
    moves: Vec<Move>,
}

/// Why an edit that changes what is constructed was refused.
#[derive(Clone, Debug, PartialEq)]
pub enum ChargeError {
    Issues(Vec<Issue>),
    /// The edit costs `need` US$M and there is only `have`.
    Money { need: f64, have: f64 },
}

impl TrackWorld {
    pub fn new(net: Network) -> TrackWorld {
        Self::loaded(net, false)
    }

    /// `new`, and with `merge` the station nodes an old save has joined into anchors on the way (T-3961,
    /// `merge_old_stations`), before the service is worked out from the network.
    pub fn loaded(net: Network, merge: bool) -> TrackWorld {
        // T-4550: a save's moved trains run from the start, as they did before it was saved (clamped at the first `retime`)
        let mut svc = Service::default();
        svc.moves = net.line_moves.clone();
        let mut w = TrackWorld { net, svc, gap_on: !cfg!(test), gap_left: 0, gap_cache: Default::default(), undo: vec![], redo: vec![], restore_to: None, switching: None, settle_scope: None, settle_edited: vec![], settle_edited_rest: vec![], settle_reshare: vec![], settle_reshare_rest: vec![], off_history: false, svc_rest: None, weekend_as_saved: false, rebuild_all: false, pace_in: vec![], pace_in_rest: vec![], owed: None, owed_done: None, runs: 0, #[cfg(feature = "track-api")] sketch_shares: vec![] };
        w.reload_with(merge, true);
        w
    }

    /// Derive everything from the inputs (after a load or a bulk build).
    pub fn reload(&mut self) {
        self.reload_with(false, false);
    }

    pub(crate) fn reload_with(&mut self, merge: bool, load: bool) {
        // (everything is worked out below)
        self.owed = None;
        self.owed_done = None;
        self.svc.note_all();
        self.svc_rest = None;
        self.net.touch_all();
        let t = self.net.take_touch();
        self.net.derive(&t);
        if !self.net.bundles_known {
            super::legacy::find_bundles(&mut self.net);
        }
        // T-3974: a save's old crossover diagonals are plain pieces from here (limited to 50 km/h as loaded)
        self.net.loaded_crossovers.clear();
        // T-3954: a save from before kept returns (or a line that kept none) routes them once here
        self.net.keep_old_picks();
        if load {
            self.net.sync_back_vias();
        }
        self.net.keep_backs();
        if merge {
            self.merge_old_stations();
        }
        // T-3971: a station saved with its passing loop only drawn gets the loop as real track
        if load {
            self.lay_old_loops();
            // T-3972: and one saved with passing tracks gets them as real track
            self.lay_old_passing();
        }
        // T-4772: each line's platform picks as its path and return stop (a save from before them, or one they drifted in)
        self.net.keep_plats();
        // T-5170: older saves without `LSS1` compute and store every faced station's spread once on load
        if !self.net.spreads_known {
            self.net.init_legacy_spreads();
        }
        // T-5003: make/update derived share slots on load/reload when `shares_on` is enabled
        if self.net.shares_on {
            self.adopt_twins_to_shares();
            self.sync_shares_on_load();
        }
        self.svc.update_all(&self.net);
        self.weekend_as_saved = self.net.rates_from_save && self.net.rest_solved;
        self.pace_in.clear();
        if self.net.pace_from_save {
            // T-3233: the save's rates were settled with its pacing; pacing again would move them
            self.sync_daily_rates();
            self.settle_unpaced(false);
            self.pace_merges(true);
            self.settle_weekend(false);
            self.sync_daily_rates();
        } else {
            self.settle_train_counts(!self.net.rates_from_save);
        }
        self.weekend_as_saved = false;
        // T-1925: a network without phases (an older save, a new world) has every line placed once,
        // in id order; a reload for new water keeps them
        if !self.net.phases_placed {
            let all: Vec<u32> = (0..self.net.line_count() as u32).collect();
            self.place_departures(&all);
            self.pin_twin_phases();
            self.net.phases_placed = true;
        }
        // T-3735: the weekends' too, where a save carried none (`LWP1`)
        if !self.net.rest_solved || self.net.line_phase_rest.is_empty() {
            let all: Vec<u32> = (0..self.net.line_count() as u32).collect();
            self.place_weekend(&all);
        }
        self.retime();
    }

    /// T-3961 (07-saves step 6): every old station node whose two pieces join into one of the same length, to
    /// `legacy::MERGE_TOL_M`, becomes an anchor on the joined piece, with no undo and before the service is worked out:
    /// the station keeps its node's id, so everything keyed by it stays, and lines are written in parts. Rounds of
    /// merges that share no piece, each derived once, until no station is left to merge (neighbours share a piece, and
    /// the next round reads the pieces the last one made). A line the merge left broken that ran before undoes it all,
    /// and the network stays as it was. How many stations became anchors, in how many rounds.
    pub fn merge_old_stations(&mut self) -> (usize, usize) {
        let ran: Vec<bool> = (0..self.net.line_count() as u32).map(|l| self.net.line_ok(l) && self.net.check_line(l).is_ok()).collect();
        // a line written again in parts takes its rates from its rows (`set_line`), which loses a save's rates by slot
        // (`LPD1`, custom hours): they go back as they were, merged or undone
        let rates = self.net.line_tph.clone();
        let (mut undo, mut merged, mut rounds) = (vec![], 0, 0);
        // a station refused in one round is refused again unless a merge changed a piece it reads (it then ends the
        // joined piece) or it lost only to a neighbour's merge: later rounds look at those alone, in id order
        let mut look: Vec<u32> = (0..self.net.node_count() as u32).collect();
        for _ in 0..MERGE_ROUNDS {
            let pins = super::legacy::line_pins(&self.net);
            let mut used = std::collections::HashSet::new();
            let mut next = vec![];
            let before = merged;
            for &n in &look {
                let Ok(m) = super::legacy::station_merge_within(&self.net, n, super::legacy::MERGE_TOL_M, &pins) else { continue };
                if used.contains(&m.keep) || used.contains(&m.gone) {
                    next.push(n);
                    continue;
                }
                used.extend([m.keep, m.gone]);
                next.extend([m.joined.a, m.joined.b]);
                if let Ok(inv) = self.apply_raw(Op::Batch(super::legacy::merge_ops(&self.net, &m))) {
                    undo.push(inv);
                    merged += 1;
                }
            }
            let t = self.net.take_touch();
            self.net.derive(&t);
            if merged == before {
                break;
            }
            rounds += 1;
            next.sort_unstable();
            next.dedup();
            look = next;
        }
        let broke = (0..self.net.line_count() as u32).any(|l| ran[l as usize] && self.net.check_line(l).is_err());
        if broke {
            for inv in undo.into_iter().rev() {
                let _ = self.apply_raw(inv);
            }
            let t = self.net.take_touch();
            self.net.derive(&t);
            self.net.line_tph = rates;
            return (0, rounds);
        }
        self.net.line_tph = rates;
        (merged, rounds)
    }

    /// T-3346 stage 2: each train's own timetable worked out again (`timing::retime`), once the
    /// service has settled and the departures are placed.
    pub fn retime(&mut self) {
        self.gap_and_time();
        // T-3931: where the trains' own timetables moved a headway line's round trip
        // (`timing::own_ends`), its counts follow it as the settle sizes them, and the trains are
        // timed again (a whole headway more at an end moves no departure, so this is one round
        // unless a full track keeps the train out). Not the pacing or the weekends: their rates
        // read no headway line's count while it has the trains its headway needs.
        for _ in 0..OWN_END_ROUNDS {
            if self.svc.timing_held.is_some() {
                break;
            }
            let moved = super::timing::own_ends(&self.net, &mut self.svc);
            if moved.is_empty() {
                break;
            }
            self.settle_unpaced(false);
            self.svc.note_changed(&moved);
            self.gap_and_time();
        }
    }

    /// The gap pass, then the trains' own timetables worked out from its moves. Which timed pairs the pass moves as one
    /// (`gap_pass::held_pairs`) is read from that timing, so after a load or the gap switched on, where no pair was read
    /// yet, the pass and the timing run again while the pairs change, and the first edit moves no train that a later one
    /// would not (T-4820). Settled, a pass costs nothing more: the pairs are the same.
    fn gap_and_time(&mut self) {
        for _ in 0..=GAP_ROUNDS {
            self.clamp_moves();
            self.gap_left = self.gap_moves();
            super::timing::retime(&self.net, &mut self.svc);
            if !self.gap_pairs_changed() {
                break;
            }
        }
    }

    /// T-3542: after an edit split or joined the slots (`Network::refresh_slots`, from `old`): the
    /// slots it split off start from what their periods ran (`Network::seed_slots`), those it joined
    /// go back to as made, and everything is worked out again as a load with saved rates does, the
    /// rates and pacing taken as they stand and the departures kept. The weekends keep their rates
    /// until the next edit settles them, as after a load (London's weekends at 70% took 9 s natively).
    fn reslot(&mut self, old: [usize; 5]) {
        self.net.seed_slots(old);
        let settled = self.net.rates_settled;
        (self.net.rates_from_save, self.net.pace_from_save, self.net.phases_placed) = (settled, settled, true);
        // trains already running keep their patterns (each era carries its own slots)
        let (eras, shifts) = (std::mem::take(&mut self.svc.eras), std::mem::take(&mut self.svc.shifts));
        self.reload();
        (self.svc.eras, self.svc.shifts) = (eras, shifts);
    }

    /// T-3542: the edit that sets the game's rows (`line` None) or line `line`'s own (0: the game's)
    /// to `rows`, with what the switch does to each line it moves: a row split in two gives both its
    /// trains (and headway); rows joined into one take the most trains of them (the shortest headway),
    /// so no period quietly loses service. Weekend counts set by hand alike. None if nothing changes.
    pub fn rows_ops(&self, line: Option<u32>, rows: u8) -> Option<Op> {
        let net = &self.net;
        let now = match line { None => net.rows_default, Some(l) => *net.line_rows.get(l as usize)? };
        if now == rows {
            return None;
        }
        let mut ops = vec![Op::Rows { line, rows }];
        // a line back to the game's rows takes the game's hours too; one taking its own rows keeps
        // the game's hours as its own, so the game's next hours leave it as it is
        let own_hours = |l: u32| net.line_x.get(l as usize).is_some_and(|x| x.hours != [0; 5]);
        let hours_after = match (line, rows) {
            (Some(l), 0) if own_hours(l) => Some([0; 5]),
            (Some(l), _) if rows != 0 && !own_hours(l) && net.line_rows.get(l as usize) == Some(&0) => Some(net.hours_default),
            _ => None,
        };
        if let Some(cuts) = hours_after { ops.push(Op::Hours { line, cuts }); }
        // a line's rows after the edit
        let after = |l: usize| -> usize {
            let own = if line.is_some() { rows } else { net.line_rows[l] };
            let game = if line.is_none() { rows } else { net.rows_default };
            (if own == 0 { game } else { own } as usize).clamp(ROWS_MIN, ROWS_MAX)
        };
        let lines: Vec<u32> = (0..net.line_count() as u32).filter(|&l| net.line_ok(l) && !net.is_twin(l) && match line {
            None => net.line_rows[l as usize] == 0,
            Some(id) => l == id,
        }).collect();
        for l in lines {
            let (i, from) = (l as usize, net.rows(l as usize));
            let to = after(i);
            if from == to { continue; }
            // each new row's value from the old places of its periods: the most, or the shortest
            // headway that is some
            let remap = |p: [u32; 5], most: bool| -> [u32; 5] {
                let mut out = p;
                for &k in ROW_PLACES[to - ROWS_MIN] {
                    let olds = (0..5).filter(|&q| PERIOD_PLACE[to - ROWS_MIN][q] == k).map(|q| p[PERIOD_PLACE[from - ROWS_MIN][q]]);
                    out[k] = if most { olds.max().unwrap_or(0) } else { olds.filter(|&h| h > 0).min().unwrap_or(0) };
                }
                out
            };
            let Some(d) = net.line_data(l) else { continue };
            let mut x = d.x;
            if let Some(c) = hours_after { x.hours = c; }
            if let Some(t) = net.trains_of(i) {
                let (m, tx) = unplace(remap(t, true));
                x.trains = tx;
                match net.auto_of(i) {
                    Some(a) => {
                        let (am, ax) = unplace(remap(a, false));
                        x.auto = ax;
                        ops.push(Op::AutoTrains { id: l, auto: Some(am), trains: Some(m) });
                    }
                    None => ops.push(Op::TrainCounts { id: l, trains: Some(m), tph: d.tph }),
                }
            }
            if let Some(c) = d.weekend.counts {
                let (m, cx) = unplace(remap(places(c, x.weekend_counts), true));
                let (h, hx) = unplace(remap(places(d.weekend.headways, x.weekend_headways), false));
                (x.weekend_counts, x.weekend_headways) = (cx, hx);
                ops.push(Op::Weekend { id: l, weekend: Weekend { counts: Some(m), headways: h, ..d.weekend } });
            }
            if x != d.x {
                ops.push(Op::Extra { id: l, x });
            }
        }
        Some(Op::Batch(ops))
    }

    /// T-1925: place `lines`' departures (`spacing::place`) into `Network::line_phase`, and where
    /// their spare time stands into `line_split` (T-2972).
    fn place_departures(&mut self, lines: &[u32]) {
        let mut phase = std::mem::take(&mut self.net.line_phase);
        let mut split = std::mem::take(&mut self.net.line_split);
        super::spacing::place(&self.net, &self.svc, lines, &mut phase, &mut split);
        self.net.line_phase = phase;
        self.net.line_split = split;
    }

    /// T-3735: `place_departures` on weekends, into `line_phase_rest` and `line_split_rest`: those of
    /// `lines` that run other rates then (`Network::runs_own_weekend`) are placed among every line's
    /// weekend trains, on the weekends' rates, headways and pacing swapped in as `settle_weekend`
    /// swaps them. The service placed on is the weekdays': weekend trains run its timetables. Every
    /// other line keeps a copy of its weekday phases and splits, as it runs its weekday departures.
    fn place_weekend(&mut self, lines: &[u32]) {
        if !self.net.rest_solved {
            self.net.line_phase_rest.clear();
            self.net.line_split_rest.clear();
            return;
        }
        let n = self.net.line_count();
        let own: Vec<bool> = (0..n).map(|l| self.net.runs_own_weekend(l)).collect();
        let before = (std::mem::take(&mut self.net.line_phase_rest), std::mem::take(&mut self.net.line_split_rest));
        let copy = |net: &Network, own: &[bool], phase: &mut Vec<[f32; SLOTS]>, split: &mut Vec<[f32; SLOTS]>, from: &(Vec<[f32; SLOTS]>, Vec<[f32; SLOTS]>)| {
            phase.resize(n, [0.0; SLOTS]);
            split.resize(n, [0.5; SLOTS]);
            for l in 0..n {
                let (p, s) = if own[l] { (from.0.get(l), from.1.get(l)) } else { (None, None) };
                phase[l] = p.copied().unwrap_or_else(|| net.line_phase_of(l as u32));
                split[l] = s.copied().unwrap_or_else(|| net.line_split_of(l as u32));
                // T-4510: the slots a player held on weekends stay where they were held
                net.overlay_rest_holds(l as u32, &mut phase[l]);
            }
        };
        let (mut phase, mut split) = (vec![], vec![]);
        copy(&self.net, &own, &mut phase, &mut split, &before);
        let todo: Vec<u32> = lines.iter().copied().filter(|&l| own.get(l as usize) == Some(&true)).collect();
        let twins = (0..n).any(|t| self.net.is_twin(t as u32) && own.get(t) == Some(&true));
        if !todo.is_empty() || twins {
            let counts = self.weekend_own();
            let week = self.swap_in_weekend(&counts);
            std::mem::swap(&mut self.net.line_tph, &mut self.net.line_tph_rest);
            let paced = !self.net.line_pace_rest.is_empty();
            if paced { std::mem::swap(&mut self.net.line_pace, &mut self.net.line_pace_rest); }
            std::mem::swap(&mut self.net.line_phase, &mut phase);
            std::mem::swap(&mut self.net.line_split, &mut split);
            // (the lattices read while placing are the weekends', in the weekdays' fields)
            self.net.rest_solved = false;
            self.net.placing_rest = true;
            self.place_departures(&todo);
            self.net.placing_rest = false;
            self.pin_twin_phases();
            self.net.rest_solved = true;
            std::mem::swap(&mut self.net.line_phase, &mut phase);
            std::mem::swap(&mut self.net.line_split, &mut split);
            if paced { std::mem::swap(&mut self.net.line_pace, &mut self.net.line_pace_rest); }
            std::mem::swap(&mut self.net.line_tph, &mut self.net.line_tph_rest);
            self.put_back_weekdays(week);
            // a line placed alongside (its spare time moved) that runs its weekday pattern keeps it
            let placed = (phase, split);
            let (mut p2, mut s2) = (vec![], vec![]);
            copy(&self.net, &own, &mut p2, &mut s2, &placed);
            (phase, split) = (p2, s2);
        }
        let moved: Vec<u32> = (0..n as u32).filter(|&l| {
            let i = l as usize;
            before.0.get(i) != phase.get(i) || before.1.get(i) != split.get(i)
        }).filter(|&l| own[l as usize]).collect();
        self.net.line_phase_rest = phase;
        self.net.line_split_rest = split;
        // their weekend departures are drawn again
        self.svc.note_changed(&moved);
    }

    /// The bus lines timed again after street speeds were added (T-1577); nothing else is touched. With `area`, the
    /// lon/lat box of the grid just added (the last one, T-4155), only the lines whose route meets it and whose pace it
    /// moves (T-4585), and every BRT line with one of them (their lanes are worked out together): a grid only speaks where
    /// no earlier one does, and a bus samples the streets along its route's points. None when no line's pace moves.
    /// Returns how many lines were timed again.
    pub fn rework_buses(&mut self, area: Option<[f64; 4]>) -> usize {
        let mut buses = self.net.bus_lines();
        if let Some([w, s, e, n]) = area {
            // degrees: a straight stretch of route bows this little off its ends' box in a conic frame
            const SLACK: f64 = 0.02;
            let frame = self.net.frame();
            let meets = |l: u32| {
                self.net.line_bus[l as usize].as_ref().is_some_and(|r| {
                    let mut b = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
                    for p in &r.points {
                        let (lon, lat) = frame.to_lonlat(p[0], p[1]);
                        b = [b[0].min(lon), b[1].min(lat), b[2].max(lon), b[3].max(lat)];
                    }
                    b[0] - SLACK <= e && b[2] + SLACK >= w && b[1] - SLACK <= n && b[3] + SLACK >= s
                })
            };
            let mut hit: Vec<u32> = buses.iter().copied().filter(|&l| meets(l)).collect();
            // T-4585: a load puts in the speeds of every zone near its buses first, so a zone's speeds landing later (a
            // view's) mostly move no bus; timing the lines again then only settles the network again, and a settle is
            // path dependent (T-4239): on a big save it moved lines, so the network changed with no edit
            let paces = |net: &Network, ls: &[u32]| -> Vec<super::bus::Pace> {
                ls.iter().map(|&l| net.line_bus[l as usize].as_ref().map_or_else(Default::default, |r| super::bus::route_pace(net, &r.points, &r.kinds))).collect()
            };
            let now = paces(&self.net, &hit);
            let new = self.net.streets.grids.pop();
            let was = paces(&self.net, &hit);
            self.net.streets.grids.extend(new);
            let mut k = 0;
            hit.retain(|_| {
                k += 1;
                now[k - 1] != was[k - 1]
            });
            let brt = |l: u32| self.net.line_bus[l as usize].as_ref().is_some_and(|r| r.brt_any());
            if hit.iter().any(|&l| brt(l)) {
                hit.extend(buses.iter().copied().filter(|&l| brt(l)));
                hit.sort_unstable();
                hit.dedup();
            }
            buses = hit;
        }
        if buses.is_empty() {
            return 0;
        }
        self.svc.update(&self.net, &buses, &[], false);
        self.svc_rest = None;
        self.settle_train_counts(!self.net.rates_from_save);
        self.retime();
        buses.len()
    }

    /// Solve headways from a fixed whole-line fleet and the capacity-adjusted round trip.
    /// A positive derivative bound damps feedback from shared resources.
    /// Runs on edits only, with a bounded number of global capacity solves.
    /// Levels share no capacity, so each level settles on its own and a level already within
    /// tolerance is left alone to the bit: demand keeps its periods only then (T-124, T-415).
    /// T-1146: a line a loaded save left with no train allocation (a frequency-scheduled line)
    /// takes the whole trains its trains per hour need over the round trip the service has worked
    /// out for it (`LineSvc::fleet`), then the counts settle as for any line. A broken line takes
    /// none. Nothing in the game makes such a line any more; this is the one way out of one.
    /// Returns whether any line was given trains.
    pub fn allocate_unallocated(&mut self) -> bool {
        let mut any = false;
        for l in 0..self.net.line_count() {
            if !self.net.line_ok(l as u32) || self.net.line_trains[l].is_some() { continue; }
            let t = self.svc.lines.get(l).filter(|s| s.ok).map_or([0; 5], |s| self.net.places_most(l, s.trains));
            self.net.set_trains_of(l, Some(t));
            any = true;
        }
        if any { self.settle_train_counts(true); self.retime(); }
        any
    }

    /// T-5116: set each exact daily line's slot rates (`line_tph`) and physical fleet (`ls.trains`)
    /// from its explicit daily departure lists. Returns the lines whose rates moved.
    fn sync_daily_rates(&mut self) -> Vec<u32> {
        let mut moved = vec![];
        let ps = self.net.period_slot();
        for l in 0..self.net.line_count() {
            let Some(daily) = self.net.daily_of(l).cloned() else { continue };
            if !self.net.line_ok(l as u32) || !self.svc.lines.get(l).is_some_and(|s| s.ok) {
                continue;
            }
            let ls = &self.svc.lines[l];
            let lead = (0.25 * (ls.runs[0].prof[MEDIUM].duration + ls.runs[1].prof[MEDIUM].duration)).clamp(0.0, 2.0 * 3600.0);
            let tph = daily.slot_tph(WEEKDAYS, ls.one_way, lead, &ps);
            if self.net.line_tph[l] != tph {
                self.net.line_tph[l] = tph;
                moved.push(l as u32);
            }
            let trip_len = [ls.trip_len(&self.net, l as u32, 0, MEDIUM), ls.trip_len(&self.net, l as u32, 1, MEDIUM)];
            let fleet = daily.fleet_needed(WEEKDAYS, trip_len, ls.one_way, ls.is_loop());
            self.svc.lines[l].trains = std::array::from_fn(|s| if tph[s] > 0.0 { fleet } else { 0 });
        }
        moved
    }

    /// `full`: every line of an unsettled level is stepped, as a load without saved rates needs;
    /// otherwise (an edit) only the lines off their fleet are (T-1787). Then count lines meeting at
    /// a merge are put in step (T-2973) and settled again, until they hold.
    fn settle_train_counts(&mut self, full: bool) -> Vec<u32> {
        let mut affected = self.sync_daily_rates();
        if !affected.is_empty() {
            self.svc.update_scoped(&self.net, &[], &affected, true, Some((&[], &[])));
            // refresh ls.trains after update_scoped recomputed profiles
            self.sync_daily_rates();
        }
        affected.extend(self.settle_unpaced(full));
        for _ in 0..PACE_ROUNDS {
            if !self.pace_merges(false) {
                break;
            }
            affected.extend(self.settle_unpaced(full));
        }
        self.pace_in.iter_mut().flatten().for_each(|p| p.fresh = false);
        affected.extend(self.settle_weekend(full));
        self.sync_daily_rates();
        affected.sort_unstable();
        affected.dedup();
        affected
    }

    /// T-1863: `seeds` and every line that shares a capacity resource with one of them, or with such a
    /// line in turn.
    fn sharing_closure(&self, seeds: &[u32]) -> Vec<bool> {
        let n = self.net.line_count();
        let mut hit = vec![false; n];
        for &l in seeds {
            if (l as usize) < n { hit[l as usize] = true; }
        }
        let cap = &self.svc.cap;
        loop {
            let mut grew = false;
            for r in 0..cap.res.len() {
                let us = cap.users_of(r);
                if us.iter().any(|u| (u.line as usize) < n && hit[u.line as usize]) {
                    for u in us {
                        if (u.line as usize) < n && !hit[u.line as usize] {
                            hit[u.line as usize] = true;
                            grew = true;
                        }
                    }
                }
            }
            if !grew { break; }
        }
        hit
    }

    /// T-2973: count lines (a whole-line fleet) meeting at a merge, with or through each other,
    /// whose headways (round trip over trains) are within `PACE_SHARE` of the longest of them, all
    /// run that one: the faster stand the difference at their ends, as a headway line does, so the
    /// lines take even turns at the merge all day instead of drifting past each other. A headway
    /// line there counts with its set headway and is never moved. Into `Network::line_pace`; true
    /// when it changed.
    ///
    /// T-3388: a merge's lines at one level are paced again only when what they were paced from
    /// has changed: a line's headway by more than `PACE_HOLD` or past its pace, a line joining or
    /// leaving, the merge filling or emptying (`pace_in`). Then the lines that have not moved keep
    /// their sets and a set its pace where it still fits. Otherwise each pacing slows the lines a
    /// little and moves the next one's headways and set edges, and London's 130 lines at one merge
    /// never settle. `adopt`: take the pacing as it stands (a load's) and only note what it was
    /// paced from.
    fn pace_merges(&mut self, adopt: bool) -> bool {
        let n = self.net.line_count();
        let mut root: Vec<usize> = (0..n).collect();
        fn top(root: &mut [usize], mut x: usize) -> usize {
            while root[x] != x {
                root[x] = root[root[x]];
                x = root[x];
            }
            x
        }
        let cap = &self.svc.cap;
        let mut met = vec![false; n];
        for r in 0..cap.res.len() {
            if cap.wire_kind(r) != 12 {
                continue;
            }
            let us = cap.users_of(r);
            let Some(first) = us.first() else { continue };
            for u in us {
                if u.line != first.line && (u.line as usize) < n && (first.line as usize) < n {
                    let (a, b) = (top(&mut root, first.line as usize), top(&mut root, u.line as usize));
                    root[a] = b;
                    met[u.line as usize] = true;
                    met[first.line as usize] = true;
                }
            }
        }
        // the groups with a full merge, by level
        let mut full: Vec<(usize, usize)> = vec![];
        for r in 0..cap.res.len() {
            if cap.wire_kind(r) != 12 {
                continue;
            }
            if let Some(u) = cap.users_of(r).first().filter(|u| (u.line as usize) < n) {
                for lev in self.net.slots().filter(|&lev| cap.rho[r][lev] >= PACE_FULL_RHO) {
                    full.push((top(&mut root, u.line as usize), lev));
                }
            }
        }
        let was: Vec<[f32; SLOTS]> = (0..n).map(|l| self.net.line_pace_of(l as u32)).collect();
        let mut pace = vec![[0.0f32; SLOTS]; n];
        let mut groups: std::collections::BTreeMap<usize, Vec<usize>> = Default::default();
        for l in (0..n).filter(|&l| met[l]) {
            let g = top(&mut root, l);
            groups.entry(g).or_default().push(l);
        }
        self.pace_in.resize(n, [PaceIn::default(); SLOTS]);
        for lines in groups.values() {
            let g = top(&mut root, lines[0]);
            // lines are pushed in id order, so the first is the group's least
            let group = (lines[0] as u32, lines.len() as u32);
            for lev in self.net.slots() {
                let is_full = full.contains(&(g, lev));
                // (headway, line, set by the player, the set it was in when last paced: NO_SET
                // when it has moved since); a count line's headway within `PACE_HOLD` of the one it
                // was last paced from, and no longer than its pace, counts as that one
                let mut hs: Vec<(f64, usize, bool, u32)> = vec![];
                for &l in lines {
                    let ls = &self.svc.lines[l];
                    // T-3542: a slot its hours share between rows runs no one headway to pace
                    if !self.net.line_ok(l as u32) || !ls.ok || !ls.running || ls.is_loop() || ls.is_bus() || self.net.mixed(l, lev).is_some() || self.net.daily_of(l).is_some() {
                        continue;
                    }
                    let last = self.pace_in[l][lev];
                    let c = self.net.trains_at(l, lev);
                    if let Some(a) = self.net.auto_at(l, lev) {
                        if a > 0 {
                            let h = a as f64;
                            hs.push((h, l, true, if last.h == h { last.set } else { NO_SET }));
                        }
                    } else if self.net.line_trains[l].is_some() {
                        if c > 0 && ls.round_trip[lev] > 0.0 {
                            let h = ls.round_trip[lev] / c as f64;
                            let keeps = was[l][lev] == 0.0 || h <= was[l][lev] as f64;
                            if !adopt && last.fresh && last.h > 0.0 && keeps {
                                // just paced: its headway moved with its own pacing, which is what
                                // it is now paced from
                                self.pace_in[l][lev].h = h;
                                self.pace_in[l][lev].fresh = false;
                                hs.push((h, l, false, last.set));
                            } else if !adopt && last.h > 0.0 && keeps && (h - last.h).abs() <= PACE_HOLD * last.h {
                                hs.push((last.h, l, false, last.set));
                            } else {
                                hs.push((h, l, false, NO_SET));
                            }
                        }
                    }
                }
                let h_of = |l: usize| hs.iter().find(|x| x.1 == l).map_or(0.0, |x| x.0);
                let same = lines.iter().all(|&l| {
                    let p = self.pace_in[l][lev];
                    p.h == h_of(l) && p.full == is_full && p.group == group
                });
                if adopt {
                    // the sets the loaded pacing has: count lines at one pace, and a headway line
                    // whose headway is that pace
                    let mut set_of: std::collections::HashMap<u32, u32> = Default::default();
                    for x in hs.iter().filter(|x| !x.2 && was[x.1][lev] > 0.0) {
                        set_of.entry(was[x.1][lev].to_bits()).or_insert(x.1 as u32);
                    }
                    for &l in lines {
                        self.pace_in[l][lev] = PaceIn { h: 0.0, full: is_full, group, set: NO_SET, fresh: false };
                    }
                    for x in &hs {
                        let key = if x.2 { (x.0 as f32).to_bits() } else { was[x.1][lev].to_bits() };
                        let set = set_of.get(&key).copied().unwrap_or(x.1 as u32);
                        self.pace_in[x.1][lev] = PaceIn { h: x.0, full: is_full, group, set, fresh: false };
                    }
                }
                if adopt || same {
                    for &l in lines {
                        pace[l][lev] = was[l][lev];
                    }
                    continue;
                }
                for &l in lines {
                    self.pace_in[l][lev] = PaceIn { h: 0.0, full: is_full, group, set: NO_SET, fresh: false };
                }
                hs.sort_by(|a, b| b.0.total_cmp(&a.0));
                let mut i = 0;
                while i < hs.len() {
                    let top_h = hs[i].0;
                    // a line that has not moved stays out of a set it was not in: the sets' edges
                    // stay where they were, or one line moving shifts every edge below it
                    let mut set = hs[i].3;
                    let mut j = i + 1;
                    while j < hs.len() && hs[j].0 * (1.0 + PACE_SHARE) >= top_h {
                        if hs[j].3 != NO_SET {
                            if set == NO_SET {
                                set = hs[j].3;
                            } else if set != hs[j].3 {
                                break;
                            }
                        }
                        j += 1;
                    }
                    // every count line of the set, the slowest too, a little over the longest, so a
                    // round trip drifting by a second as the others' holds move keeps them in step
                    let mut keep = if hs[i].2 { top_h } else { top_h * (1.0 + PACE_SLACK) };
                    // a set that ran one pace keeps it while every line can run it and it is
                    // within `PACE_HOLD` of the new one
                    let old = was[hs[i].1][lev] as f64;
                    if !hs[i].2 && old >= top_h && old <= keep * (1.0 + PACE_HOLD) && (i..j).all(|k| !hs[k].2 && was[hs[k].1][lev] as f64 == old) {
                        keep = old;
                    }
                    for k in i..j {
                        if !hs[k].2 && j - i > 1 {
                            pace[hs[k].1][lev] = keep as f32;
                        }
                        self.pace_in[hs[k].1][lev] = PaceIn { h: hs[k].0, full: is_full, group, set: hs[i].1 as u32, fresh: true };
                    }
                    i = j;
                }
                // a full merge is shared out evenly between the count lines through it: each that
                // could run more often runs the even share of what they run together, so the full
                // track's queue is not all one line's (T-2960 saw 3:39 and 7:02 for two alike)
                if is_full {
                    let count: Vec<(usize, f64)> = hs.iter().filter(|x| !x.2).map(|x| (x.1, x.0)).collect();
                    let rate: f64 = count.iter().map(|&(l, _)| self.net.line_tph[l][lev] as f64).sum();
                    if count.len() > 1 && rate > 0.0 {
                        // `rate` is read after the pacing already slowed these lines, so the even
                        // headway is the one at which the lines, each no faster than its own, run
                        // that much together: the same one again on the next edit, where 3600 k / rate
                        // grew by what the lines left at their own headway ran under it (T-3252)
                        let (mut lo, mut hi) = (0.0f64, count.iter().map(|x| x.1).fold(3600.0 * count.len() as f64 / rate, f64::max));
                        for _ in 0..60 {
                            let mid = 0.5 * (lo + hi);
                            let together: f64 = count.iter().map(|&(l, h)| {
                                let own = 3600.0 / h.max(mid);
                                // a line not paced yet may run less than its own headway, for the track's sake
                                if self.net.line_pace_of(l as u32)[lev] > 0.0 { own } else { own.min(self.net.line_tph[l][lev] as f64) }
                            }).sum();
                            if together > rate { lo = mid } else { hi = mid }
                        }
                        let even = hi;
                        for &(l, h) in &count {
                            if h < even * (1.0 - PACE_SLACK) {
                                pace[l][lev] = pace[l][lev].max(even as f32);
                            }
                        }
                    }
                }
            }
        }
        if adopt || was == pace {
            return false;
        }
        // T-4239: a line paced otherwise runs other trains over the same round trip
        // (`running_trains`): what a settle kept it by at that level no longer holds
        self.net.settle_kept.retain(|e| was.get(e.0 as usize).zip(pace.get(e.0 as usize)).map_or(true, |(a, b)| a[e.1] == b[e.1]));
        self.net.line_pace = pace;
        true
    }

    /// The settle without `pace_merges`.
    fn settle_unpaced(&mut self, full: bool) -> Vec<u32> {
        if !self.net.line_auto.iter().any(|a| a.is_some()) {
            let affected = self.settle_counts(full);
            self.settle_edited.clear();
            return affected;
        }
        // T-625: the counts of headway lines follow their round trips, which follow the counts
        // through shared track, so settle and ask again until they hold still (a few rounds).
        let mut affected = vec![];
        let first = self.net.line_trains.clone();
        for round in 0..AUTO_ROUNDS {
            let moved = self.auto_counts(round + 1 == AUTO_ROUNDS);
            affected.extend(self.settle_counts(full));
            if !moved && round > 0 { break; }
        }
        // T-3482: the edited lines have their share of full track, with the counts that took it; the
        // trains it leaves waiting are trimmed from them as from any other line
        self.settle_edited.clear();
        // counts the full track would keep waiting at the ends are not bought
        if self.trim_auto() { affected.extend(self.settle_counts(full)); }
        affected.extend((0..self.net.line_count() as u32).filter(|&l| self.net.line_trains[l as usize] != first[l as usize]));
        affected.sort_unstable(); affected.dedup(); affected
    }

    /// T-625: each headway line's counts, the fewest trains that keep its headway over the round
    /// trip as it stands. `last`: no further rounds follow, so only counts that come down are taken
    /// (a count that keeps rising round after round is on shared track that fills up).
    fn auto_counts(&mut self, last: bool) -> bool {
        let mut moved = false;
        let most = self.svc.cap.line_limits(&self.net);
        let timed = super::overtake::passing_timed(&self.net, &self.svc.cap);
        for l in 0..self.net.line_count() {
            let (Some(auto), Some(old)) = (self.net.auto_of(l), self.net.trains_of(l)) else { continue };
            if !self.net.line_ok(l as u32) || !self.svc.lines[l].ok || self.net.daily_of(l).is_some() { continue; }
            // T-752: a switch to headways keeps the trains the line has; T-849: a level with none
            // takes its headway's count, or a new line switched straight to headways never runs,
            // and follows its round trip as any headway line's (T-3482)
            let keep = match self.switching { Some((s, empty)) if s == l as u32 => empty.map(|e| !e), _ => [false; 5] };
            let trip = self.svc.lines[l].round_trip;
            // a loop's two directions each keep the headway with half its trains (T-798)
            let each = if self.svc.lines[l].paired() { 2 } else { 1 };
            let mut counts = old;
            for (k, slots) in self.net.row_slots(l).into_iter().filter(|(k, _)| !keep[*k]) {
                // T-3542: a row over several slots takes the most any of them needs
                let want = slots.iter().map(|&lev| {
                    let t = trip[lev] / each as f64;
                    let slack = if timed[l][lev] { 1.0 } else { AUTO_SLACK };
                    each * clamp_auto(auto_trains_at(t, auto[k], slack), t, auto[k], most[l][lev].0)
                }).max().unwrap_or(0);
                if want < old[k] || !last { counts[k] = want; }
            }
            if counts != old {
                self.net.set_trains_of(l, Some(counts));
                moved = true;
            }
        }
        moved
    }

    /// T-625: drop from each headway line the whole trains that wait at the ends because the track
    /// they use is full (`short` as in `TrackApi::waiting`). Over-full track (other lines' rates
    /// past its capacity) keeps them, held out of service (T-752).
    fn trim_auto(&mut self) -> bool {
        let mut trimmed = false;
        let worst = self.svc.cap.bottlenecks(self.net.line_count());
        for l in 0..self.net.line_count() {
            let (Some(_), Some(mut counts)) = (self.net.line_auto[l], self.net.trains_of(l)) else { continue };
            if !self.net.line_ok(l as u32) || !self.svc.lines[l].ok || self.net.daily_of(l).is_some() { continue; }
            let empty = match self.switching { Some((s, e)) if s == l as u32 => e, Some(_) | None => [true; 5] };
            let trip = self.svc.lines[l].round_trip;
            for (k, slots) in self.net.row_slots(l).into_iter().filter(|(k, _)| empty[*k]) {
                // T-3542: a row over several slots keeps what its busiest needs: the fewest any of
                // them leaves waiting (none where its track is over full)
                let held = slots.iter().map(|&lev| {
                    if worst[l][lev].0 > 2.0 - FULL_RHO { return 0; }
                    let short = self.net.running_trains(l, lev, trip[lev]) - self.net.line_tph[l][lev] as f64 * trip[lev] / 3600.0;
                    let held = if short > 0.01 { short.floor() as u32 } else { 0 };
                    if self.svc.lines[l].paired() { held & !1 } else { held }
                }).min().unwrap_or(0);
                if held > 0 { counts[k] -= held.min(counts[k]); trimmed = true; }
            }
            self.net.set_trains_of(l, Some(counts));
        }
        trimmed
    }

    /// T-3521: a line's whole trains on weekends (`LineData::weekend`) where they differ from its
    /// weekday counts; None where it runs those. A share scales the counts up to whole trains, or a
    /// headway line's headways (`weekend_headway`) over its weekday round trip.
    pub fn weekend_counts(&self, l: usize) -> Option<[u32; ROWS]> {
        self.weekend_places(l).map(|c| unplace(c).0)
    }

    /// T-3542: `weekend_counts` at the line's five places (`params::places`).
    pub fn weekend_places(&self, l: usize) -> Option<[u32; 5]> {
        let mut most = None;
        self.weekend_counts_in(l, &mut most)
    }

    /// T-3456: the service holding capacity and profiles for weekdays or weekends (`svc_rest` when weekends settled on their own).
    pub(crate) fn service_for(&self, weekend: bool) -> &Service {
        if weekend { self.svc_rest.as_deref().unwrap_or(&self.svc) } else { &self.svc }
    }

    /// T-4728: the track limits per line on weekends (`Capacity::line_limits`): the most trains an hour each line can run with every
    /// other line's weekend rate as it stands (`line_tph_rest`), over the weekdays' service's occupancies. The kept weekday limits
    /// where no line runs other trains on weekends (its rates are the weekdays').
    pub(crate) fn weekend_limits(&self, lone: bool) -> Vec<[(f64, u32); SLOTS]> {
        let cap = &self.svc.cap;
        match (self.net.rest_solved && self.net.line_tph_rest.len() == self.net.line_count(), lone) {
            (true, _) => cap.line_limits_at(&self.net, &self.net.line_tph_rest, lone),
            (false, true) => cap.line_limits(&self.net),
            (false, false) => cap.line_limits_lone(&self.net, false),
        }
    }

    /// `weekend_places` with the track's weekend limits per line (`weekend_limits`) worked out once into `most`
    /// for every line after it.
    pub(crate) fn weekend_counts_in(&self, l: usize, most: &mut Option<Vec<[(f64, u32); SLOTS]>>) -> Option<[u32; 5]> {
        if self.net.daily_of(l).is_some() {
            return None;
        }
        let t = self.net.trains_of(l)?;
        // a headway line runs its weekend headway even on its weekday count of trains, which then
        // stand longer at the ends
        let own_headway = match (self.weekend_auto(l), self.net.auto_of(l)) {
            (Some(a), Some(b)) => !self.net.same_places(l, a, b),
            (a, b) => a.is_some() != b.is_some(),
        };
        let ls = self.svc.lines.get(l);
        let c = self.net.weekend_places_by(l, |slots, h| {
            // a loop's two directions each keep the headway with half its trains (T-798), and no
            // more than the track lets run, as the weekdays' (`auto_counts`); a row over several
            // slots the most any of them needs (T-3542)
            let ls = ls?;
            let each = if ls.paired() { 2 } else { 1 };
            let most = most.get_or_insert_with(|| self.weekend_limits(true));
            Some(slots.iter().map(|&lev| {
                let rt = ls.round_trip[lev] / each as f64;
                each * clamp_auto(auto_trains(rt, h), rt, h, most.get(l).map_or(f64::INFINITY, |m| m[lev].0))
            }).max().unwrap_or(0))
        })?;
        (!self.net.same_places(l, c, t) || own_headway).then_some(c)
    }

    /// `Network::weekend_auto`.
    pub(crate) fn weekend_auto(&self, l: usize) -> Option<[u32; 5]> {
        self.net.weekend_auto(l)
    }

    /// T-3521: the weekends' headways in `line_auto` for the lines in `own` (`weekend_own`), so
    /// whatever reads a line's headway (`running_trains`, `Service::spare`, `pattern_tph`) reads the
    /// weekends'; and their trains in `line_trains`. Returns the weekdays' headways, trains and
    /// midday and afternoon rows to put back (`put_back_weekdays`).
    fn swap_in_weekend(&mut self, own: &[(usize, [u32; 5])]) -> WeekdayRows {
        let week = (self.net.line_trains.clone(), self.net.line_auto.clone(), self.net.line_x.clone());
        for &(l, c) in own {
            let auto = week.1[l].is_some().then(|| self.weekend_auto(l)).flatten();
            self.net.set_trains_of(l, Some(c));
            if week.1[l].is_some() { self.net.set_auto_of(l, auto); }
        }
        week
    }

    /// `swap_in_weekend` undone.
    fn put_back_weekdays(&mut self, week: WeekdayRows) {
        (self.net.line_trains, self.net.line_auto, self.net.line_x) = week;
    }

    /// T-3521: each line's weekend counts where they differ from its weekday ones (`weekend_counts`).
    pub fn weekend_own(&self) -> Vec<(usize, [u32; 5])> {
        self.weekend_own_in(&mut None)
    }

    /// `weekend_own` with the track limits shared through `most` (T-4299: once a model state, `wasm/kept.rs`).
    pub(crate) fn weekend_own_in(&self, most: &mut Option<Vec<[(f64, u32); SLOTS]>>) -> Vec<(usize, [u32; 5])> {
        if !self.net.any_weekend() {
            return vec![];
        }
        (0..self.net.line_count())
            .filter(|&l| self.net.line_ok(l as u32) && self.svc.lines.get(l).is_some_and(|s| s.ok))
            .filter_map(|l| self.weekend_counts_in(l, most).map(|c| (l, c)))
            .collect()
    }

    /// T-3521: the weekend service (`svc_rest`) follows an edit's rebuild of the weekdays'
    /// (`Service::update_scoped`, the same lines and track) on the weekends' rates and counts, so the
    /// next weekend settle starts from it rather than working every line out again.
    fn mirror_weekend(&mut self, lines: &[u32], schedules: &[u32], cap_dirty: bool, edges: &[u32], nodes: &[u32]) {
        // T-4431: the plans the weekdays' update just built, for the weekend copy to share where it builds them alike, as it
        // does their rebuilt lines (`Service::update_mirrored`)
        let donor = std::mem::take(&mut self.svc.cap.fresh);
        if !self.net.rest_solved {
            self.svc_rest = None;
        }
        if self.svc_rest.is_none() {
            return;
        }
        let own = self.weekend_own();
        let week = self.swap_in_weekend(&own);
        std::mem::swap(&mut self.net.line_tph, &mut self.net.line_tph_rest);
        if let Some(rest) = self.svc_rest.as_mut() {
            rest.cap.donor = donor;
            rest.update_mirrored(&self.net, lines, schedules, cap_dirty, Some((edges, nodes)), &self.svc);
            rest.cap.donor.clear();
        }
        std::mem::swap(&mut self.net.line_tph, &mut self.net.line_tph_rest);
        self.put_back_weekdays(week);
    }

    /// T-3521: weekends' settle, after the weekdays' (`settle_train_counts`), where some line runs
    /// other trains then: every line runs at once on weekends too, so their rates come from a settle
    /// of their own over the same track (`settle_counts` on the weekend counts and service,
    /// `svc_rest`), kept in `line_tph_rest`. The weekdays' figures and service are left as they were
    /// to the bit: the rest of the game (demand, round trips, holds, capacity) reads those. With no
    /// line other on weekends this costs nothing.
    fn settle_weekend(&mut self, full: bool) -> Vec<u32> {
        let n = self.net.line_count();
        let own = self.weekend_own();
        let daily_rest: Vec<usize> = (0..n)
            .filter(|&l| self.net.line_ok(l as u32) && self.svc.lines.get(l).is_some_and(|s| s.ok) && self.net.daily_of(l).is_some_and(|d| d.has_weekend()))
            .collect();
        if own.is_empty() && daily_rest.is_empty() && !self.net.rest_solved {
            self.svc_rest = None;
            return vec![];
        }
        if self.weekend_as_saved && (!own.is_empty() || !daily_rest.is_empty()) {
            return vec![];
        }
        let before = (self.net.line_tph_rest.clone(), self.net.rest_solved);
        if own.is_empty() && daily_rest.is_empty() {
            self.net.rest_solved = false;
            self.net.settle_kept_rest.clear();
            self.svc_rest = None;
        } else {
            let week_tph = self.net.line_tph.clone();
            let week_kept = std::mem::replace(&mut self.net.settle_kept, std::mem::take(&mut self.net.settle_kept_rest));
            let settled = self.net.rates_settled;
            // the weekend service as the last weekend settle and the edits since left it; at first
            // (or after a load) the weekdays' worked out again on the weekend rates below
            let kept = self.svc_rest.take().filter(|_| before.1);
            let fresh = kept.is_none();
            let rest = kept.map_or_else(|| self.svc.clone(), |b| *b);
            let week_svc = std::mem::replace(&mut self.svc, rest);
            // a settle steps from where the last one left the weekends' rates, at first from the
            // weekdays', as a weekday count change steps from the old rates: a start already at its
            // fleet's rate would be taken as settled and never meet the track's capacity (`cap.fill`)
            if before.1 {
                for l in 0..n { self.net.line_tph[l] = self.net.line_tph_rest[l]; }
            }
            let week = self.swap_in_weekend(&own);
            // T-5116: every exact daily line sets its weekend slot rates directly (`deps_on(WEEKEND)`
            // falls back to weekdays when "Same as weekdays" is selected, overwriting any stale `line_tph_rest`)
            let ps = self.net.period_slot();
            for l in 0..n {
                if !self.net.line_ok(l as u32) || !self.svc.lines.get(l).is_some_and(|s| s.ok) {
                    continue;
                }
                if let Some(daily) = self.net.daily_of(l).cloned() {
                    let ls = &self.svc.lines[l];
                    let lead = (0.25 * (ls.runs[0].prof[MEDIUM].duration + ls.runs[1].prof[MEDIUM].duration)).clamp(0.0, 2.0 * 3600.0);
                    self.net.line_tph[l] = daily.slot_tph(WEEKEND, ls.one_way, lead, &ps);
                }
            }
            // the service (round trips, holds, how full each track is) on the weekends' rates before
            // the settle reads it: on the weekdays' a track full on weekdays held every line on it
            if fresh {
                let moved: Vec<u32> = (0..n as u32).filter(|&l| self.net.line_tph[l as usize] != week_tph[l as usize] && self.svc.lines.get(l as usize).is_some_and(|s| s.ok)).collect();
                if !moved.is_empty() { self.svc.update_scoped(&self.net, &[], &moved, true, Some((&[], &[]))); }
            }
            // T-3584: lines sharing track are paced on the weekends' headways too, from the weekdays'
            // pacing at first
            let (week_pace, week_pace_in) = (std::mem::take(&mut self.net.line_pace), std::mem::take(&mut self.pace_in));
            if fresh {
                self.net.line_pace = week_pace.clone();
                self.pace_in = week_pace_in.clone();
            } else {
                self.net.line_pace = std::mem::take(&mut self.net.line_pace_rest);
                self.pace_in = std::mem::take(&mut self.pace_in_rest);
            }
            self.settle_edited = std::mem::take(&mut self.settle_edited_rest);
            self.settle_reshare = std::mem::take(&mut self.settle_reshare_rest);
            self.settle_counts(full);
            self.settle_edited.clear();
            for _ in 0..PACE_ROUNDS {
                if !self.pace_merges(false) {
                    break;
                }
                self.settle_counts(full);
            }
            self.pace_in.iter_mut().flatten().for_each(|p| p.fresh = false);
            self.net.line_pace_rest = std::mem::replace(&mut self.net.line_pace, week_pace);
            self.pace_in_rest = std::mem::replace(&mut self.pace_in, week_pace_in);
            self.net.line_tph_rest.clone_from(&self.net.line_tph);
            // a loop's counts set by hand were made even (as its weekday counts are), which it keeps
            let even: Vec<(usize, [u32; 5])> = own.iter().filter(|&&(l, _)| self.net.line_weekend[l].counts.is_some()).filter_map(|&(l, _)| self.net.trains_of(l).map(|t| (l, t))).collect();
            self.net.settle_kept_rest = std::mem::replace(&mut self.net.settle_kept, week_kept);
            self.put_back_weekdays(week);
            for (l, t) in even {
                let (m, x) = unplace(t);
                self.net.line_weekend[l].counts = Some(m);
                self.net.line_x[l].weekend_counts = x;
            }
            self.net.line_tph = week_tph;
            self.net.rates_settled = settled;
            self.svc_rest = Some(Box::new(std::mem::replace(&mut self.svc, week_svc)));
            self.net.rest_solved = true;
        }
        let on = |l: usize, t: &[[f32; SLOTS]], s: bool| if s { t.get(l).copied() } else { self.net.line_tph.get(l).copied() };
        let moved: Vec<u32> = (0..n as u32).filter(|&l| on(l as usize, &before.0, before.1) != on(l as usize, &self.net.line_tph_rest, self.net.rest_solved)).collect();
        // their weekend departures are drawn again
        self.svc.note_changed(&moved);
        moved
    }

    /// The settle on the counts in `line_trains` (the weekends' too, `settle_weekend`).
    fn settle_counts(&mut self, full: bool) -> Vec<u32> {
        self.net.rates_settled = true;
        let ids: Vec<u32> = (0..self.net.line_count() as u32)
            .filter(|&l| self.net.line_ok(l) && self.net.line_trains[l as usize].is_some() && self.net.daily_of(l as usize).is_none() && self.svc.lines[l as usize].ok).collect();
        if ids.is_empty() { return vec![]; }
        // a loop's trains split evenly between its two directions: an odd count rounds up (T-798)
        for &id in &ids {
            if self.svc.lines[id as usize].paired() {
                if let Some(c) = self.net.line_trains[id as usize].as_mut() {
                    c.iter_mut().for_each(|x| *x += *x % 2);
                    self.net.line_x[id as usize].trains.iter_mut().for_each(|x| *x += *x % 2);
                }
            }
        }
        let before = self.net.line_tph.clone();
        let mut affected = vec![];
        if !self.settle_reshare.is_empty() {
            let seeds = std::mem::take(&mut self.settle_reshare);
            self.reshare_full(&ids, &seeds, &mut affected);
        }
        // T-1283, T-4239: per line and level, how its shortfall has turned
        let mut swings: Vec<[Swing; SLOTS]> = vec![[Swing::default(); SLOTS]; ids.len()];
        let mut kept_now = vec![[false; SLOTS]; ids.len()];
        // T-3233: a round is a function of the rates, round trips and swings it starts from, so a
        // state seen `p` rounds before comes round every `p` rounds to the cap; the settle then runs
        // only the rounds that end it in the cap's state, to the bit
        let mut seen: std::collections::VecDeque<(Vec<[f32; SLOTS]>, Vec<[f64; SLOTS]>, Vec<[Swing; SLOTS]>)> = Default::default();
        let mut stop_at: Option<(usize, usize)> = None;
        let mut last_rates: Option<Vec<[f32; SLOTS]>> = None;
        for round in 0..SETTLE_ROUNDS {
            let trips: Vec<[f64; SLOTS]> = ids.iter().map(|&id| self.svc.lines[id as usize].round_trip).collect();
            let rates: Vec<[f32; SLOTS]> = ids.iter().map(|&id| self.net.line_tph[id as usize]).collect();
            match stop_at {
                Some((s, _)) if round >= s => break,
                Some(_) => {}
                None => {
                    let now = (rates.clone(), trips.clone(), swings.clone());
                    if let Some(p) = repeat_period(&seen, &now) {
                        stop_at = Some((round + (SETTLE_ROUNDS - round) % p, p));
                        if (SETTLE_ROUNDS - round) % p == 0 { break; }
                    } else {
                        if seen.len() == CYCLE_MAX { seen.pop_front(); }
                        seen.push_back(now);
                    }
                }
            }
            let mut active = [false; SLOTS];
            let mut off = vec![[false; SLOTS]; ids.len()];
            let keep = &mut kept_now;
            keep.iter_mut().for_each(|k| *k = [false; SLOTS]);
            let worst = self.svc.cap.bottlenecks(self.net.line_count());
            let scope = self.settle_scope.as_deref();
            // per line and level: its shortfall, its sign, and whether full track holds it
            let mut at = vec![[(0.0f64, 0i8, false); SLOTS]; ids.len()];
            // T-4239: the lines whose wider circles came back this round: index, level, share of its trains
            let mut back: Vec<(usize, usize, f64)> = vec![];
            for (j, &id) in ids.iter().enumerate() {
                for lev in self.net.slots() {
                    let runs = self.net.running_trains(id as usize, lev, trips[j][lev]);
                    let short = runs - rates[j][lev] as f64 * trips[j][lev] / 3600.0;
                    // T-517: a line short of its fleet's rate is settled when a track it uses is full.
                    // T-3526: not single track it alone runs over past full: only its own rate can
                    // overfill that (a lone train's rate, T-3201, when a second train comes), so it is
                    // stepped and the fill cuts it to the stretch.
                    // T-3482: not a line the edit changed, whose rate no fill has given it yet (a new
                    // line on track others fill would keep the rate it came with), until its share
                    // stops moving
                    let edited = self.settle_edited.binary_search_by_key(&id, |e| e.0).is_ok_and(|k| self.settle_edited[k].1[lev]) && last_rates.as_ref().map_or(true, |p| (rates[j][lev] - p[j][lev]).abs() > EDITED_SETTLED_TPH);
                    let held = short > 0.0 && self.on_full_track(&worst, id, lev) && !edited;
                    // T-1283: a round trip that jumps as the rate passes a threshold (a hold coming
                    // and going) has no rate that fits the fleet exactly, and the steps below circle
                    // it to the cap, each a pass over every line. Near the fit, a shortfall that
                    // keeps turning without shrinking is settled on its side with trains to spare.
                    // T-4239: a wider circle, back at a side three times at the size it left, is
                    // settled there: a line on train counts on the side its fleet falls short, the
                    // longer round trip, as with the shorter waits of the other a circling local's
                    // trains on their own timetables (`timing`) have an express run through them
                    // (T-3931's test); a line on headways on the side with trains to spare, as
                    // T-1283's, where `auto_counts` buys it no train the next settle.
                    let sign = if short >= SETTLED { 1 } else if short <= -SETTLED { -1 } else { 0 };
                    let auto = self.net.line_auto[id as usize].is_some();
                    let near = if auto { SETTLE_SWING_NEAR } else { SWING_NEAR };
                    let (wide, side) = if auto { ((SWING_SHARE * runs).min(SWING_SPARE_MAX), 1) } else { (SWING_SHARE * runs, 0) };
                    let sw = &mut swings[j][lev];
                    let came = sw.turn(short, near, wide);
                    sw.held &= if side == 0 { short < 0.0 } else { short > 0.0 };
                    if came == Some(side) && !sw.held && scope.map_or(true, |s| s[id as usize]) {
                        back.push((j, lev, short.abs() / runs));
                    }
                    at[j][lev] = (short, sign, held);
                }
            }
            if !back.is_empty() {
                let mut who: Vec<usize> = back.iter().map(|b| b.0).collect();
                who.sort_unstable();
                who.dedup();
                let mates = self.sharing_mates(&ids, &who);
                hold_circles(&mut swings, back, |j| who.binary_search(&j).map_or(vec![], |q| mates[q].clone()));
            }
            for (j, &id) in ids.iter().enumerate() {
                for lev in self.net.slots() {
                    let (short, sign, held) = at[j][lev];
                    let sw = &swings[j][lev];
                    let left = (id, lev, rates[j][lev].to_bits(), trips[j][lev].to_bits(), self.net.kept_key(id as usize, lev));
                    keep[j][lev] = (sw.near_turns >= SWING_TURNS && short > 0.0) || sw.held || self.net.settle_kept.contains(&left);
                    // T-1787: on an edit a settled line is left as it is, not probed and stepped
                    // with the rest of its level: on shared track each line moved re-times its
                    // neighbours. A held line is stepped, as the fill shares full track by what each
                    // fleet would run.
                    off[j][lev] = (full || sign != 0) && !keep[j][lev] && scope.map_or(true, |s| s[id as usize]);
                    if sign != 0 && !held && !keep[j][lev] && scope.map_or(true, |s| s[id as usize]) { active[lev] = true; }
                }
            }
            if !active.contains(&true) { break; }
            // A common 1% upward probe measures the sum of positive congestion derivatives.
            // Dividing by this bound damps shared-track feedback even close to saturation.
            for (j, &id) in ids.iter().enumerate() {
                for lev in (0..SLOTS).filter(|&lev| active[lev] && (full || off[j][lev])) { self.net.line_tph[id as usize][lev] *= 1.01; }
            }
            // T-1787: an edit probes from the capacity solve alone (`Service::probe_trips`), the
            // profiles worked out once a round; a full settle probes with them, as before
            let probed = if full {
                let d = self.svc.update_scoped(&self.net, &[], &ids, true, Some((&[], &[])));
                affected.extend(d.recomputed);
                None
            } else {
                Some(self.svc.probe_trips(&self.net, &ids))
            };
            for (j, &id) in ids.iter().enumerate() {
                let i = id as usize;
                for lev in (0..SLOTS).filter(|&lev| active[lev]) {
                    let count = self.net.trains_in(i, lev);
                    if !off[j][lev] {
                        self.net.line_tph[i][lev] = rates[j][lev];
                        continue;
                    }
                    let trip = trips[j][lev];
                    let probe = probed.as_ref().map_or(self.svc.lines[i].round_trip[lev], |p| p[j][lev]);
                    let rise = ((probe - trip) / 0.01).max(0.0);
                    let old = rates[j][lev] as f64;
                    let runs = self.net.running_trains(i, lev, trip);
                    let residual = old * trip - runs * 3600.0;
                    self.net.line_tph[i][lev] = (if count == 0.0 || trip <= 0.0 { 0.0 } else if runs < count {
                        // T-2607: the headway set, whatever the round trip
                        runs * 3600.0 / trip
                    } else {
                        (old - residual / (trip + rise)).max(0.0)
                    }) as f32;
                }
            }
            // T-517: no track carries more trains than its capacity; a fleet's surplus waits at the ends
            for lev in (0..SLOTS).filter(|&lev| active[lev]) {
                let want: Vec<(u32, f64)> = ids.iter().map(|&id| (id, self.net.line_tph[id as usize][lev] as f64)).collect();
                for (&id, got) in ids.iter().zip(self.svc.cap.fill(&self.net, &want, lev)) {
                    self.net.line_tph[id as usize][lev] = got as f32;
                }
            }
            let d = self.svc.update_scoped(&self.net, &[], &ids, true, Some((&[], &[])));
            SETTLE_UPDATES.with(|c| c.set(c.get() + 1));
            affected.extend(d.recomputed);
            // T-747: a round that ends where it began repeats itself to the cap, ~12 ms a round on
            // 143 lines
            let still = ids.iter().enumerate().all(|(j, &id)| self.net.line_tph[id as usize] == rates[j] && self.svc.lines[id as usize].round_trip == trips[j]);
            if still { break; }
            last_rates = Some(rates);
        }
        // T-3972: a line oscillating inside a detected repeating cycle (`stop_at`) is kept the way held lines are, so
        // saving and loading lands on the same phase rather than stepping onto another
        if let Some((_, p)) = stop_at.filter(|&(_, p)| p > 1) {
            let scope = self.settle_scope.as_deref();
            for (j, &id) in ids.iter().enumerate() {
                if !scope.map_or(true, |s| s[id as usize]) { continue; }
                for lev in self.net.slots() {
                    let cur = self.net.line_tph[id as usize][lev];
                    if seen.iter().rev().take(p).any(|s| s.0[j][lev] != cur) {
                        kept_now[j][lev] = true;
                    }
                }
            }
        }
        for &id in &ids { self.svc.lines[id as usize].trains = self.net.slot_trains(id as usize); }
        self.net.settle_kept.clear();
        for (j, &id) in ids.iter().enumerate() {
            for lev in (0..SLOTS).filter(|&lev| kept_now[j][lev]) {
                self.net.settle_kept.push((id, lev, self.net.line_tph[id as usize][lev].to_bits(), self.svc.lines[id as usize].round_trip[lev].to_bits(), self.net.kept_key(id as usize, lev)));
            }
        }
        affected.extend(ids.into_iter().filter(|&id| before[id as usize] != self.net.line_tph[id as usize]));
        affected.sort_unstable(); affected.dedup(); affected
    }

    /// T-517: whether line `id` runs over full track at level `lev` (`worst`: `bottlenecks`), so
    /// that a shortfall there settles it. T-3526: not single track it alone runs over past full:
    /// only its own rate can overfill that (a lone train's rate, T-3201, when a second train
    /// comes), so it is stepped and the fill cuts it to the stretch.
    fn on_full_track(&self, worst: &[[(f64, u32); SLOTS]], id: u32, lev: usize) -> bool {
        let (wr, wres) = worst[id as usize][lev];
        let cap = &self.svc.cap;
        let own_over = wr > 1.0 + 1e-9 && wres != u32::MAX && cap.res[wres as usize].kind == ResKind::SingleTrack && cap.users_of(wres as usize).iter().all(|u| u.line == id);
        wr >= FULL_RHO && !own_over
    }

    /// T-4239: per line of `who` (indices in `ids`), the others sharing a resource with it, sorted.
    fn sharing_mates(&self, ids: &[u32], who: &[usize]) -> Vec<Vec<usize>> {
        let cap = &self.svc.cap;
        let mut mates: Vec<Vec<usize>> = vec![vec![]; who.len()];
        for r in 0..cap.res.len() {
            let us = cap.users_of(r);
            for (q, &j) in who.iter().enumerate() {
                if us.iter().any(|u| u.line == ids[j]) {
                    mates[q].extend(us.iter().filter_map(|u| ids.binary_search(&u.line).ok()).filter(|&k| k != j));
                }
            }
        }
        for m in &mut mates {
            m.sort_unstable();
            m.dedup();
        }
        mates
    }

    /// T-3655: a line the edit gave other trains or another headway (`seeds`) on full track takes
    /// its share there from its new fleet, at once. Held (T-517), it would keep the rate it came
    /// with however its fleet changed, and a damped step from the old shares races its neighbours
    /// to whichever steps first. So it and every line on full track with it, and on full track
    /// with those in turn, run what their fleets would over their round trips as they stand, and
    /// one fill cuts them together, the rest keeping their rates (`Capacity::fill`): the share
    /// follows the fleets on that track, not the rates they came with. A line the share leaves off
    /// its fleet and not held (track it freed, a round trip that moved) joins them, as does track
    /// the share filled, and the fill is made again, up to `RESHARE_PASSES` times. Lines left near
    /// their fleets are settled under them (below); anything else the settle's steps take.
    fn reshare_full(&mut self, ids: &[u32], seeds: &[(u32, [bool; SLOTS])], affected: &mut Vec<u32>) {
        let n = self.net.line_count();
        let mut settled = vec![false; n];
        for &id in ids {
            settled[id as usize] = self.settle_scope.as_deref().map_or(true, |s| s[id as usize]);
        }
        let mut group = vec![[false; SLOTS]; n];
        // per line and level, the rate it started the last fill at and its fleet's rate then, and
        // whether that fill cut it
        let mut last: Vec<[Option<(f64, f64)>; SLOTS]> = vec![[None; SLOTS]; n];
        let mut cut = vec![[false; SLOTS]; n];
        // per line and level, uncut: the most it ran under its fleet's rate, and whether its
        // shortfall turned (a round trip that jumps as a hold comes and goes)
        let mut under: Vec<[Option<f64>; SLOTS]> = vec![[None; SLOTS]; n];
        let mut turned = vec![[0u8; SLOTS]; n];
        for pass in 0..=RESHARE_PASSES {
            let worst = self.svc.cap.bottlenecks(n);
            // as `settle_counts` keeps it (T-1283)
            let kept = |w: &TrackWorld, i: usize, lev: usize, trip: f64| w.net.settle_kept.contains(&(i as u32, lev, w.net.line_tph[i][lev].to_bits(), trip.to_bits(), w.net.kept_key(i, lev)));
            let mut new = vec![[false; SLOTS]; n];
            // what each line could run with the others' rates as they stand (T-679)
            let most = if pass == 0 { self.svc.cap.line_limits(&self.net) } else { vec![] };
            for &id in ids.iter().filter(|&&id| settled[id as usize]) {
                let i = id as usize;
                let trip = self.svc.lines[i].round_trip;
                for lev in self.net.slots() {
                    let short = self.net.running_trains(i, lev, trip[lev]) - self.net.line_tph[i][lev] as f64 * trip[lev] / 3600.0;
                    let full = self.on_full_track(&worst, id, lev);
                    new[i][lev] = if pass == 0 {
                        // on full track, or a fleet that would fill it
                        let fleet = || if trip[lev] > 0.0 { self.net.running_trains(i, lev, trip[lev]) * 3600.0 / trip[lev] } else { 0.0 };
                        seeds.binary_search_by_key(&id, |e| e.0).is_ok_and(|k| seeds[k].1[lev]) && (full || fleet() > most[i][lev].0)
                    } else {
                        // it would be stepped: off its fleet and not held, at a level shared out
                        group.iter().any(|g| g[lev]) && short.abs() >= SETTLED.max((RESHARE_CLOSE * self.net.running_trains(i, lev, trip[lev])).min(RESHARE_NEAR)) && !(short > 0.0 && full) && !kept(self, i, lev, trip[lev])
                    };
                }
            }
            if pass == RESHARE_PASSES || (pass == 0 && !new.iter().flatten().any(|&x| x)) {
                break;
            }
            // the lines on full track with the new ones or the group join them, and those on full
            // track with them in turn
            let cap = &self.svc.cap;
            loop {
                let mut more = vec![];
                for r in (0..cap.res.len()).filter(|&r| cap.limits(r)) {
                    let us = cap.users_of(r);
                    for lev in self.net.slots().filter(|&lev| cap.rho[r][lev] >= FULL_RHO) {
                        if !us.iter().any(|u| cap.caps(r, u) && (u.line as usize) < n && (new[u.line as usize][lev] || group[u.line as usize][lev])) { continue; }
                        for u in us.iter().filter(|u| cap.caps(r, u)) {
                            let i = u.line as usize;
                            if i >= n || !settled[i] || group[i][lev] || new[i][lev] { continue; }
                            if self.on_full_track(&worst, u.line, lev) && !kept(self, i, lev, self.svc.lines[i].round_trip[lev]) {
                                more.push((i, lev));
                            }
                        }
                    }
                }
                if more.is_empty() { break; }
                for (i, lev) in more { new[i][lev] = true; }
            }
            if !new.iter().flatten().any(|&x| x) {
                break;
            }
            let mut levels = [false; SLOTS];
            for i in 0..n {
                for lev in 0..SLOTS {
                    if new[i][lev] { group[i][lev] = true; levels[lev] = true; }
                }
            }
            let was = self.net.line_tph.clone();
            for lev in (0..SLOTS).filter(|&lev| levels[lev]) {
                let want: Vec<(u32, f64)> = (0..n).filter(|&i| group[i][lev]).map(|i| {
                    let trip = self.svc.lines[i].round_trip[lev];
                    let fleet = if self.net.trains_in(i, lev) == 0.0 || trip <= 0.0 { 0.0 } else { self.net.running_trains(i, lev, trip) * 3600.0 / trip };
                    let x = self.net.line_tph[i][lev] as f64;
                    // a line the last fill left at its fleet's rate: the rate its fleet runs at the
                    // round trip that rate gives (a round trip moving with the rate, through its
                    // holds, swings a plain repeat about it), by the secant of the last two; where
                    // its shortfall turned, by that secant where they are far apart (`RESHARE_STALE`:
                    // from a stale start, a held share a load left, halving crawls), else halfway
                    // between them (a hold's jump, where no rate fits, stalls the secant on one side)
                    let mut tph = fleet;
                    if let Some((px, pg)) = last[i][lev].filter(|_| !cut[i][lev]) {
                        if fleet > x { under[i][lev] = Some(under[i][lev].map_or(x, |u| u.max(x))); }
                        if (fleet - x) * (pg - px) < 0.0 {
                            if (x - px).abs() <= RESHARE_BRACKET * x { turned[i][lev] += 1; }
                            tph = if (x - px).abs() > RESHARE_STALE * x.max(px) {
                                x + (fleet - x) * (x - px) / ((x - px) - (fleet - pg))
                            } else {
                                0.5 * (x + px)
                            };
                        } else if (x - px).abs() > 1e-9 {
                            let s = ((fleet - pg) / (x - px)).clamp(-4.0, 0.8);
                            tph = (x + (fleet - x) / (1.0 - s)).max(0.0);
                        }
                    }
                    last[i][lev] = Some((x, fleet));
                    (i as u32, tph)
                }).collect();
                for (&(id, w), got) in want.iter().zip(self.svc.cap.fill(&self.net, &want, lev)) {
                    self.net.line_tph[id as usize][lev] = got as f32;
                    cut[id as usize][lev] = got < w;
                }
            }
            // only the lines whose rates the fill moved: a resource none of them uses solves as it
            // did (the same service to the bit as updating every line, at a fraction of the time)
            let moved: Vec<u32> = ids.iter().copied().filter(|&id| self.net.line_tph[id as usize] != was[id as usize]).collect();
            let d = self.svc.update_scoped(&self.net, &[], &moved, true, Some((&[], &[])));
            SETTLE_UPDATES.with(|c| c.set(c.get() + 1));
            affected.extend(d.recomputed);
        }
        // what the passes leave off its fleet at a level shared out: one over it is taken under it
        // (to the most it ran under it, or a little under it), which only shortens round trips
        // (less on the track), so every line there ends at or under its fleet; one within
        // `RESHARE_NEAR` trains under it stays there, as `settle_counts` keeps a line that swings
        // (T-1283), or within `RESHARE_JUMP` where its shortfall turned: a round trip that jumps as
        // a hold comes and goes has no rate that fits it exactly, and a step would step every line
        // of the level, each on its full track with the rest.
        let levels: [bool; SLOTS] = std::array::from_fn(|lev| (0..n).any(|i| group[i][lev]));
        if !levels.contains(&true) { return; }
        let off = |w: &TrackWorld, worst: &[[(f64, u32); SLOTS]], i: usize, lev: usize| -> Option<(f64, f64)> {
            let t = w.svc.lines[i].round_trip[lev];
            let short = w.net.running_trains(i, lev, t) - w.net.line_tph[i][lev] as f64 * t / 3600.0;
            let kept = w.net.settle_kept.contains(&(i as u32, lev, w.net.line_tph[i][lev].to_bits(), t.to_bits(), w.net.kept_key(i, lev)));
            (settled[i] && levels[lev] && short.abs() >= SETTLED && !(short > 0.0 && w.on_full_track(worst, i as u32, lev)) && !kept).then_some((short, t))
        };
        // (a few times: a round trip can still grow a little as others' rates fall, through the
        // order they meet in)
        for _ in 0..RESHARE_LOWER {
            let worst = self.svc.cap.bottlenecks(n);
            let was = self.net.line_tph.clone();
            let mut lowered = false;
            for &id in ids {
                let i = id as usize;
                for lev in self.net.slots() {
                    if let Some((_, t)) = off(self, &worst, i, lev).filter(|x| x.0 < 0.0 && x.1 > 0.0) {
                        let x = self.net.line_tph[i][lev] as f64;
                        let at = ((self.net.running_trains(i, lev, t) - RESHARE_UNDER) * 3600.0 / t).max(0.0);
                        self.net.line_tph[i][lev] = under[i][lev].filter(|&u| u < x && u > at).unwrap_or(at) as f32;
                        lowered = true;
                    }
                }
            }
            if !lowered { break; }
            let moved: Vec<u32> = ids.iter().copied().filter(|&id| self.net.line_tph[id as usize] != was[id as usize]).collect();
            let d = self.svc.update_scoped(&self.net, &[], &moved, true, Some((&[], &[])));
            SETTLE_UPDATES.with(|c| c.set(c.get() + 1));
            affected.extend(d.recomputed);
        }
        let worst = self.svc.cap.bottlenecks(n);
        for &id in ids {
            let i = id as usize;
            for lev in self.net.slots() {
                if let Some((_, t)) = off(self, &worst, i, lev).filter(|x| x.0 > 0.0 && x.0 < if turned[i][lev] >= SWING_TURNS { RESHARE_JUMP } else { RESHARE_NEAR }) {
                    self.net.settle_kept.push((id, lev, self.net.line_tph[i][lev].to_bits(), t.to_bits(), self.net.kept_key(i, lev)));
                }
            }
        }
    }

    pub fn can_undo(&self) -> bool {
        // T-4260: not counting the steps an undo drops (`drop_done_steps`), which would leave the button on for nothing
        self.undo.iter().any(|b| b.again.is_none() && !pairs_as_set(&self.net, &b.step.0))
    }
    pub fn can_redo(&self) -> bool {
        !self.redo.is_empty()
    }
    /// T-1073: whether the edit an undo (or redo) would apply changes only train counts or headways.
    pub fn step_is_service(&self, redo: bool) -> bool {
        fn only_counts(op: &Op) -> bool {
            match op {
                Op::TrainCounts { .. } | Op::AutoTrains { .. } | Op::Weekend { .. } | Op::Rows { .. } | Op::Extra { .. } | Op::Hours { .. } | Op::Nudge(_) | Op::MoveTrain { .. } | Op::AutoSpace { .. } | Op::DailySchedule { .. } => true,
                Op::Batch(ops) => !ops.is_empty() && ops.iter().all(only_counts),
                _ => false,
            }
        }
        if redo {
            self.redo.last().is_some_and(|s| only_counts(&s.0 .0))
        } else {
            // past the steps an undo drops (`drop_done_steps`)
            self.undo.iter().rev().filter(|b| b.again.is_none()).find(|b| !pairs_as_set(&self.net, &b.step.0)).is_some_and(|b| only_counts(&b.step.0))
        }
    }

    /// Apply, validate, recompute. On problems nothing changes and the problems come back.
    pub fn apply(&mut self, op: Op) -> Result<EditResult, Vec<Issue>> {
        let (r, inv) = self.commit(op)?;
        self.undo.push(Back { step: inv, again: None });
        self.redo.clear();
        Ok(r)
    }

    /// The departures as placed (phases and splits, weekdays and weekends), to put back where an
    /// edit is rolled back (T-1925).
    fn phases(&self) -> [Vec<[f32; SLOTS]>; 4] {
        let n = &self.net;
        [n.line_phase.clone(), n.line_split.clone(), n.line_phase_rest.clone(), n.line_split_rest.clone()]
    }
    fn set_phases(&mut self, p: [Vec<[f32; SLOTS]>; 4]) {
        let n = &mut self.net;
        [n.line_phase, n.line_split, n.line_phase_rest, n.line_split_rest] = p;
    }

    /// Apply an edit and pay for it: its construction charge plus `extra`, evaluated on the
    /// edited network (the trains it makes the lines need, T-028). Refused, with nothing changed,
    /// if that comes to more than `cash`; an edit costing nothing is never refused for money, so
    /// a network in debt can still be edited. `final_` edits clear the undo history (SPEC 6.4);
    /// the others go on the undo stack. Returns the result and what `extra` came to.
    pub fn apply_paid(&mut self, op: Op, cash: f64, final_: bool, extra: &dyn Fn(&TrackWorld) -> f64) -> Result<(EditResult, f64), ChargeError> {
        self.apply_priced(op, cash, final_, extra, None)
    }

    /// `apply_paid` with the track's charge set by `price` on the edited network, not the rise in
    /// built value (T-3059: a rebuild pays the full new price).
    pub fn apply_priced(&mut self, op: Op, cash: f64, final_: bool, extra: &dyn Fn(&TrackWorld) -> f64, price: Option<&dyn Fn(&TrackWorld) -> f64>) -> Result<(EditResult, f64), ChargeError> {
        self.settle_owed_here();
        let phases = self.phases();
        let (mut r, inv) = self.commit(op).map_err(ChargeError::Issues)?;
        if let Some(price) = price {
            r.charge = price(self);
        }
        let x = extra(self);
        let need = r.charge + x;
        if need > 1e-9 && need > cash + 1e-6 {
            let _ = self.restore(inv);
            // T-1925: and the departures as they were
            self.set_phases(phases);
            return Err(ChargeError::Money { need, have: cash });
        }
        if final_ {
            self.undo.clear();
        } else {
            self.undo.push(Back { step: inv, again: None });
        }
        self.redo.clear();
        Ok((r, x))
    }

    /// T-3528: an edit the game makes for the player (the cap lowering on load): applied and paid as
    /// `apply_paid`, but on neither history, so an undo takes back the player's own last edit.
    pub fn apply_unrecorded(&mut self, op: Op, cash: f64, extra: &dyn Fn(&TrackWorld) -> f64) -> Result<(EditResult, f64), ChargeError> {
        self.apply_off_history(op, cash, extra, false)
    }

    /// `apply_unrecorded`, and T-3646, where `with_edit`: belonging to the player's edit before it, so
    /// that edit's undo takes it back and its redo makes it again (the load's cap lowering, which can
    /// come after the first edits). Without, it stays whatever the history does (a removed fare area).
    pub fn apply_off_history(&mut self, op: Op, cash: f64, extra: &dyn Fn(&TrackWorld) -> f64, with_edit: bool) -> Result<(EditResult, f64), ChargeError> {
        self.apply_off_history_priced(op, cash, extra, with_edit, None)
    }

    /// `apply_off_history` with the track's charge set by `price` on the edited network (`apply_priced`'s).
    pub fn apply_off_history_priced(&mut self, op: Op, cash: f64, extra: &dyn Fn(&TrackWorld) -> f64, with_edit: bool, price: Option<&dyn Fn(&TrackWorld) -> f64>) -> Result<(EditResult, f64), ChargeError> {
        self.settle_owed_here();
        let phases = self.phases();
        let again = op.clone();
        // T-3655: the game's own edit pays only for the trains it adds: a save running more than its
        // fleet (London's realnet save) had every cap lowering on load refused for money, and the first
        // let through charged the whole shortfall
        let x0 = extra(self);
        let (mut r, inv) = self.commit_off_history(op).map_err(ChargeError::Issues)?;
        if let Some(price) = price {
            r.charge = price(self);
        }
        let x = (extra(self) - x0).max(0.0);
        let need = r.charge + x;
        if need > 1e-9 && need > cash + 1e-6 {
            let _ = self.restore(inv);
            self.set_phases(phases);
            return Err(ChargeError::Money { need, have: cash });
        }
        if with_edit && (!self.undo.is_empty() || !self.redo.is_empty()) {
            self.undo.push(Back { step: inv, again: Some(again) });
        }
        Ok((r, x))
    }

    /// Undo (or redo) and pay `extra` as `apply_paid` does: undoing a line's removal can need
    /// trains again. Nothing changes if it is refused.
    pub fn step_paid(&mut self, redo: bool, cash: f64, extra: &dyn Fn(&TrackWorld) -> f64) -> Option<Result<(EditResult, f64), ChargeError>> {
        self.settle_owed_here();
        let phases = self.phases();
        Some(match self.step(redo)? {
            Ok(mut r) => {
                // what an undo or redo restores was paid for or removed before: only the trains
                // it needs are charged, never the track (a removed built stretch comes back free)
                let need = extra(self);
                if need > 1e-9 && need > cash + 1e-6 {
                    // the step the other way takes it back as exactly
                    let _ = self.step(!redo);
                    self.set_phases(phases);
                    Err(ChargeError::Money { need, have: cash })
                } else {
                    r.charge = 0.0;
                    Ok((r, need))
                }
            }
            Err(e) => Err(ChargeError::Issues(e)),
        })
    }

    /// One undo (or redo). T-3646: the edits off the history made since the step's edit (above it on
    /// the undo stack) are taken back exactly first, so the step finds the state it left and puts back
    /// exactly what it moved. An undo then makes them again (T-3528: an undo takes back the player's
    /// edit, not the game's), but for those setting a line the undone edit set, or all where that
    /// edit changed more than lines, as they were made for the edit's state; its redo takes back the
    /// ones made since and makes them all again after the edit, on the state they were made on.
    /// The result covers all of it. On problems nothing changes.
    fn step(&mut self, redo: bool) -> Option<Result<EditResult, Vec<Issue>>> {
        self.settle_owed_here();
        if !redo {
            self.drop_done_steps();
        }
        let base = if redo { self.redo.last()?.1 } else { self.undo.iter().rposition(|b| b.again.is_none())? + 1 };
        let mut all: Option<EditResult> = None;
        let mut again = vec![];
        while self.undo.len() > base {
            let Some(b) = self.undo.pop() else { break };
            let Some(op) = b.again.clone() else { self.undo.push(b); break };
            match self.restore(b.step.clone()) {
                Ok((r, _)) => {
                    merge_results(&mut all, r);
                    again.push(op);
                }
                Err(e) => {
                    self.undo.push(b);
                    self.make_again(&mut all, again);
                    return Some(Err(e));
                }
            }
        }
        again.reverse();
        let (step, after) = if redo { self.redo.pop().map(|s| (s.0, s.2))? } else { (self.undo.pop()?.step, vec![]) };
        match self.restore(step.clone()) {
            Ok((r, inv)) => {
                merge_results(&mut all, r);
                if redo {
                    self.undo.push(Back { step: inv, again: None });
                    self.make_again(&mut all, after);
                } else {
                    if step.1.unknown && step.1.run != 0 {
                        self.note_run_undo(step.1.run, &inv.1.lines);
                    }
                    let set = op_lines(&step.0);
                    let keep: Vec<Op> = again.iter().filter(|o| set.as_ref().is_some_and(|s| op_lines(o).is_some_and(|l| l.iter().all(|x| !s.contains(x))))).cloned().collect();
                    self.redo.push((inv, self.undo.len(), again));
                    self.make_again(&mut all, keep);
                }
                Some(Ok(all.expect("a step's result")))
            }
            Err(e) => {
                if redo { self.redo.push((step, base, after)) } else { self.undo.push(Back { step, again: None }) }
                self.make_again(&mut all, again);
                Some(Err(e))
            }
        }
    }

    /// T-4048: undo steps that would change nothing are dropped, so an undo takes the edit before them: a passage
    /// removed and then paid for again (`link_stations`, off the history) leaves its removal's undo nothing to do.
    /// Only links and separated pairs change off the history that way, and only by adding a link, which no redo
    /// step puts back, so the redo stack needs no such care.
    fn drop_done_steps(&mut self) {
        while let Some(i) = self.undo.iter().rposition(|b| b.again.is_none()) {
            if !pairs_as_set(&self.net, &self.undo[i].step.0) {
                return;
            }
            self.undo.remove(i);
            for r in &mut self.redo {
                if r.1 > i {
                    r.1 -= 1;
                }
            }
        }
    }

    /// Edits off the history made again in order, each kept on the undo stack.
    fn make_again(&mut self, all: &mut Option<EditResult>, again: Vec<Op>) {
        for mut op in again {
            // T-3655: a count edit's rates as they stand here, not as on the state it was first made
            // on: kept held (`off_history`), a line would run the other state's rate
            let net = &self.net;
            let fresh = |o: &mut Op| if let Op::TrainCounts { id, tph, .. } = o { if net.line_ok(*id) { *tph = net.rows_of(net.line_tph[*id as usize]); } };
            match &mut op { Op::Batch(v) => v.iter_mut().for_each(fresh), o => fresh(o) }
            if let Ok((r, inv)) = self.commit_off_history(op.clone()) {
                merge_results(all, r);
                self.undo.push(Back { step: inv, again: Some(op) });
            }
        }
    }

    /// What an edit would do to the track, without doing it: applied, measured and rolled back. The
    /// drawing tool's preview, with every check a real edit gets (crossings, ports, platforms). The
    /// services are left as they are (T-1779: rebuilding a long line's took 0.4-0.8 s each way on a
    /// shared real network), so the result's `dirty` has no lines, resources or service.
    pub fn trial(&mut self, op: Op) -> Result<EditResult, Vec<Issue>> {
        let shares_snap = self.snapshot_shares();
        let (r, inv) = self.commit_with(op, true, false)?;
        // T-2700: the rollback as `commit_with(inv, false, false)` did it, without pricing the
        // whole network twice for a result nobody reads
        let _ = self.apply_and_derive(inv);
        self.restore_shares(shares_snap);
        Ok(r)
    }

    /// `trial_with` without the services (as `trial`): for a planner that tries many edits, on
    /// track that lines run on (T-3059).
    pub fn trial_light<T>(&mut self, op: Op, inspect: impl FnOnce(&TrackWorld) -> T) -> Result<(EditResult, T), Vec<Issue>> {
        let shares_snap = self.snapshot_shares();
        let (r, inv) = self.commit_with(op, true, false)?;
        let value = inspect(self);
        let _ = self.apply_and_derive(inv);
        self.restore_shares(shares_snap);
        Ok((r, value))
    }

    /// Validate `op` against all track rules without pricing the whole network before and after,
    /// then roll back (for fast hover previews that ignore cost).
    pub fn trial_check<T>(&mut self, op: Op, inspect: impl FnOnce(&TrackWorld) -> T) -> Result<T, Vec<Issue>> {
        let shares_snap = self.snapshot_shares();
        let (inv, _t, _der) = self.apply_checked(op, true)?;
        let value = inspect(self);
        let _ = self.apply_and_derive(inv);
        self.restore_shares(shares_snap);
        Ok(value)
    }

    /// Inspect the derived constructed state, then restore it without spending or undo edits.
    /// T-4132: no line is timed train by train in between (what `inspect` reads keeps the means):
    /// the variants are put back after, and worked out again only where the rollback left what
    /// they read otherwise.
    pub fn trial_with<T>(&mut self, op: Op, inspect: impl FnOnce(&TrackWorld) -> T) -> Result<(EditResult, T), Vec<Issue>> {
        self.settle_owed_here();
        let phases = self.phases();
        // T-4149: the rollback leaves every line where it ran, so the lines the trial moved are not the next edit's
        let (moved, spans) = (self.svc.moved.clone(), self.svc.spans.clone());
        self.svc.timing_held = Some(vec![]);
        let out = self.commit(op).map(|(r, inv)| {
            let value = inspect(self);
            if self.restore(inv).is_ok() {
                self.svc.moved = moved;
                self.svc.spans = spans;
            }
            self.set_phases(phases);
            (r, value)
        });
        let held = self.svc.timing_held.take().unwrap_or_default();
        super::timing::put_back(&mut self.svc, held);
        self.retime();
        out
    }

    /// Apply an edit with no services, undo or (unless `checked`) checks, to plan a follow-on edit
    /// against the edited track (T-733). Returns the inverse, for `unsketch`; a checked sketch
    /// with problems is rolled back.
    #[cfg(feature = "track-api")]
    pub(crate) fn sketch(&mut self, op: Op, checked: bool) -> Result<Op, Vec<Issue>> {
        let (inv, t, der) = self.apply_and_derive(op)?;
        let issues = if checked { self.check(&t, &der) } else { vec![] };
        self.sketch_shares.push(None);
        if issues.is_empty() {
            return Ok(inv);
        }
        self.unsketch(inv);
        Err(issues)
    }
    /// T-4980: unchecked `sketch`, also returning its `Derived` (for callers reading derived ways before unsketching).
    #[cfg(feature = "track-api")]
    pub(crate) fn sketch_der(&mut self, op: Op) -> Result<(Op, super::net::Derived), Vec<Issue>> {
        let (inv, _, der) = self.apply_and_derive(op)?;
        self.sketch_shares.push(None);
        Ok((inv, der))
    }
    #[cfg(feature = "track-api")]
    /// T-4628: `sketch` (unchecked) with the anchors on the pieces it lays again moved as the edit itself moves them
    /// (`anchor_follow_ops`, `planned` as there), so a plan made on it sees their platforms where they will be.
    pub(crate) fn sketch_followed(&mut self, op: Op, planned: bool) -> Result<Op, Vec<Issue>> {
        let (inv, _, der) = self.apply_and_derive(op)?;
        self.sketch_shares.push(None);
        let ops = self.anchor_follow_ops(&der, planned);
        if ops.is_empty() {
            return Ok(inv);
        }
        Ok(match self.apply_and_derive(Op::Batch(ops)) {
            Ok((inv2, _, _)) => Op::Batch(vec![inv2, inv]),
            Err(_) => inv,
        })
    }
    #[cfg(feature = "track-api")]
    /// T-4798: `sketch` (unchecked) followed by `twin_ops` (or share rescale + sync when `shares_on`), so turnback
    /// planning and cleanup see any created, updated, or removed hidden twin / share line.
    pub(crate) fn sketch_with_twins(&mut self, op: Op) -> Result<Op, Vec<Issue>> {
        let shares_snap = self.snapshot_shares();
        let (mut inv, _, _) = self.apply_and_derive(op)?;
        self.sketch_shares.push(shares_snap);
        if self.net.shares_on {
            let ops = self.share_rescale_ops();
            if !ops.is_empty() {
                if let Ok((inv2, _, _)) = self.apply_and_derive(Op::Batch(ops)) {
                    inv = Op::Batch(vec![inv2, inv]);
                }
            }
            self.sync_shares(None, false);
            return Ok(inv);
        }
        let ops = self.twin_ops();
        if ops.is_empty() {
            return Ok(inv);
        }
        Ok(match self.apply_and_derive(Op::Batch(ops)) {
            Ok((inv2, _, _)) => Op::Batch(vec![inv2, inv]),
            Err(_) => inv,
        })
    }
    #[cfg(feature = "track-api")]
    pub(crate) fn unsketch(&mut self, inv: Op) {
        let _ = self.apply_and_derive(inv);
        if let Some(shares_snap) = self.sketch_shares.pop() {
            self.restore_shares(shares_snap);
        }
    }

    pub fn undo(&mut self) -> Option<Result<EditResult, Vec<Issue>>> {
        self.step(false)
    }

    pub fn redo(&mut self) -> Option<Result<EditResult, Vec<Issue>>> {
        self.step(true)
    }

    fn commit(&mut self, op: Op) -> Result<(EditResult, (Op, Rates)), Vec<Issue>> {
        self.commit_recorded(op, true, None)
    }

    /// `commit` for an edit the game makes off the history (T-3655: no re-share, `off_history`).
    fn commit_off_history(&mut self, op: Op) -> Result<(EditResult, (Op, Rates)), Vec<Issue>> {
        self.off_history = true;
        let r = self.commit(op);
        self.off_history = false;
        r
    }

    /// T-1649: an undo, a redo or a trial's rollback puts back what an edit took, so it is not
    /// checked afresh: track the saved game already had problems on (an old save under a newer
    /// water mask) would otherwise make the restore refuse, leaving a trial's deletions in place.
    /// T-3646: and the rates, pacing and departures the edit moved, as they were, where it finds
    /// them as the edit left them.
    fn restore(&mut self, step: (Op, Rates)) -> Result<(EditResult, (Op, Rates)), Vec<Issue>> {
        let (op, rates) = step;
        self.commit_recorded(op, false, Some(&rates))
    }

    /// `commit_with` with services, and what it moved (`Rates`) for its inverse to put back;
    /// `back`: what this commit itself puts back (an undo, redo or rollback).
    fn commit_recorded(&mut self, op: Op, checked: bool, back: Option<&Rates>) -> Result<(EditResult, (Op, Rates)), Vec<Issue>> {
        self.settle_owed_here();
        let before = self.line_rates_all();
        let solved = self.net.rest_solved;
        self.restore_to = back.and_then(|b| self.found(b, &before));
        let r = self.commit_with(op, checked, true);
        self.restore_to = None;
        let (r, inv) = r?;
        let lines = rates_moved(&before, &self.line_rates_all());
        Ok((r, (inv, Rates { lines, rest_solved: (self.net.rest_solved, solved), ..Default::default() })))
    }

    /// T-4272: an edit answered from what it touches (a station placed or track deleted on the map). Applied and checked
    /// where it lands; it constructs nothing, so it charges for no construction (`run_free`'s price: the pieces a split
    /// or a join re-prices are no purchase), and the trains its services need are bought once they are worked out
    /// (`settle_owed`), whatever the cash, so it is never refused for money. It goes on the undo history at once. One
    /// that sets a line's trains, rates, rows or twin goes the whole way (`Local::Whole`), since what its services and
    /// its undo read must be read before it applies. T-4442: the rest are owed together, those that can move a running
    /// line's trains too, so a click that comes before the train work of the one before has run, or between its pieces
    /// (`settle_owed_step`), never waits for it: they are worked out as one edit.
    pub fn commit_local(&mut self, op: Op) -> Result<Local, Vec<Issue>> {
        debug_assert!(self.owed_rejoins(), "a click owed with train work it cannot begin again (`owed_rejoins`)");
        let (cost_before, built_before) = self.net.total_and_built_cost();
        let shares_snap = self.snapshot_shares();
        let (inv, t, der) = self.apply_checked(op, true)?;
        if !t.schedules.is_empty() || !t.weekend.is_empty() || sets_rates(&self.net, &inv) {
            let _ = self.apply_and_derive(inv);
            self.restore_shares(shares_snap);
            return Ok(Local::Whole);
        }
        let trains = !self.moves_no_train(&t, &der);
        let (cost_after, built_after) = self.net.total_and_built_cost();
        let run = match &self.owed {
            Some(o) => o.run,
            None => {
                self.runs += 1;
                self.runs
            }
        };
        self.undo.push(Back { step: (inv, Rates { unknown: true, run, ..Default::default() }), again: None });
        self.redo.clear();
        let dirty = Dirty { edges: der.edges.clone(), nodes: der.nodes.clone(), crossings: der.crossings.clone(), ..Default::default() };
        match &mut self.owed {
            Some(o) => {
                merge_derived(&mut o.t, &mut o.der, t, der);
                o.trains |= trains;
                o.later += 1;
                if let Some(p) = &mut o.part {
                    p.stale = true;
                }
            }
            None => self.owed = Some(Owed { t, der, first: self.undo.len() - 1, trains, later: 0, run, part: None }),
        }
        Ok(Local::Answered(EditResult { dirty, cost_before, cost_after, built_before, built_after, charge: 0.0 }))
    }

    /// T-4272: whether edits answered from what they touch still owe their services.
    pub fn owes(&self) -> bool {
        self.owed.is_some()
    }

    /// T-4272: whether what is owed can move a running line's trains.
    pub fn owes_trains(&self) -> bool {
        self.owed.as_ref().is_some_and(|o| o.trains)
    }

    /// T-4442: the run owed (`Owed::run`), 0 when nothing is.
    pub fn owed_run(&self) -> u64 {
        self.owed.as_ref().map_or(0, |o| o.run)
    }

    /// T-4442: whether a click can be owed together with the train work owed now: always, but once its settle has dropped
    /// the weekend service it began from (the weekends worked out on their own or not otherwise than before the run),
    /// which `put_back_run` cannot put back; then the work is finished before the click.
    pub fn owed_rejoins(&self) -> bool {
        match self.owed.as_ref().and_then(|o| o.part.as_ref()) {
            Some(p) if p.stage >= RATES_SET => p.rest_none || (self.svc_rest.is_some() && self.net.rest_solved == p.solved),
            _ => true,
        }
    }

    /// T-4442: the piece of the owed train work `settle_owed_step` runs next: 0 the weekdays' services (begun or begun
    /// again), 1 their weekend copy, 2 the settle and placing, 3 the timing.
    pub fn owed_piece(&self) -> u32 {
        match self.owed.as_ref().and_then(|o| o.part.as_ref()) {
            Some(p) if !p.stale => p.stage as u32,
            _ => 0,
        }
    }

    /// T-4442: owed train work begun again after its settle set rates (`Part::stage`): every line's rates, trains, pacing,
    /// what the settle kept and departures as they were before the run (`before`), the weekends settled on their own or
    /// not as then (`solved`), and no weekend service if there was none (`rest_none`), so the work begun again starts
    /// where one piece for every click owed would. The lines put back, which the rebuild reschedules (as an undo's).
    fn put_back_run(&mut self, before: &[Option<LineRates>], solved: bool, rest_none: bool) -> Vec<u32> {
        let now = self.line_rates_all();
        let set: Vec<(u32, LineRates)> = before.iter().enumerate()
            .filter_map(|(l, b)| b.as_ref().filter(|b| now.get(l).and_then(|x| x.as_ref()) != Some(*b)).map(|b| (l as u32, b.clone())))
            .collect();
        let lines = self.put_rates(&set);
        self.put_phases(&set);
        // as the settle before the run left them (a rebuilt service starts from the counts set)
        for &l in &lines {
            let i = l as usize;
            if self.net.line_trains[i].is_some() {
                let t = self.net.slot_trains(i);
                if let Some(s) = self.svc.lines.get_mut(i) {
                    s.trains = t;
                }
            }
        }
        self.net.rest_solved = solved;
        if rest_none {
            self.svc_rest = None;
        }
        self.svc.note_changed(&lines);
        lines
    }

    /// T-4272: `settle_owed` where a commit, an undo or redo or a trial reaches owed services its caller did not work out
    /// first (`TrackApi::pay_owed`): what they touched still reaches the caller (`take_owed_done`), but no train running
    /// now is noted, so only services that move none may be left to this.
    fn settle_owed_here(&mut self) {
        debug_assert!(!self.owed.as_ref().is_some_and(|o| o.trains), "owed services that move running trains reached a commit");
        self.settle_owed();
    }

    /// T-4272: the services edits answered from what they touch left owed (`commit_local`), worked out as for one edit
    /// making all their changes; what they touched waits in `take_owed_done`. The first of them on the undo history
    /// takes back what the services moved (T-4442: for a run of several, `Rates::out`); an undo of a later one settles
    /// as an edit does. The track model's caller runs it before anything that reads or changes the services, with the
    /// trains running now noted and the trains the services need bought (`TrackApi::pay_owed`). Whether any were owed.
    pub fn settle_owed(&mut self) -> bool {
        if self.owed.is_none() {
            return false;
        }
        while self.settle_owed_step() {}
        true
    }

    /// T-4442: one piece of the owed train work (`settle_owed`), so a click can come between them: the weekdays' services
    /// rebuilt, their weekend copy, the settle and placing, then the timing. Whether more is left. A click owed together
    /// before the last piece begins it again over every click owed, from what was read before the first piece.
    pub fn settle_owed_step(&mut self) -> bool {
        let Some(mut o) = self.owed.take() else { return false };
        match o.part.take() {
            Some(mut p) if !p.stale && p.stage < RATES_SET => {
                if p.stage == 1 {
                    self.services_weekend(&p.begun, &o.der);
                } else {
                    self.services_settle(&mut p.begun, &o.t, &p.ahead);
                }
                p.stage += 1;
                o.part = Some(p);
                self.owed = Some(o);
                true
            }
            Some(p) if !p.stale => {
                let dirty = self.services_time(p.begun, &o.t, o.der, &p.ahead);
                self.owed_worked(o.first, o.run, o.later, &p.before, p.solved, dirty);
                false
            }
            p => {
                let (before, solved, rest_none, ahead, prev) = match p {
                    Some(mut p) => {
                        if p.stage >= RATES_SET {
                            let put = self.put_back_run(&p.before, p.solved, p.rest_none);
                            p.begun.put.extend(put);
                            p.begun.put.sort_unstable();
                            p.begun.put.dedup();
                        }
                        (p.before, p.solved, p.rest_none, p.ahead, Some(p.begun))
                    }
                    None => (self.line_rates_all(), self.net.rest_solved, self.svc_rest.is_none(), self.ahead(None), None),
                };
                match self.services_begin(&o.t, &o.der, &ahead, prev) {
                    Ok(begun) => {
                        o.part = Some(Part { stage: 1, stale: false, before, solved, rest_none, ahead, begun });
                        self.owed = Some(o);
                        true
                    }
                    Err(dirty) => {
                        self.owed_worked(o.first, o.run, o.later, &before, solved, dirty);
                        false
                    }
                }
            }
        }
    }

    /// T-4442: owed train work worked out (`settle_owed_step`): what it moved on the first click's undo entry, what it
    /// touched for `take_owed_done`.
    fn owed_worked(&mut self, first: usize, run: u64, later: u32, before: &[Option<LineRates>], solved: bool, dirty: Dirty) {
        let after = self.line_rates_all();
        let out = if later > 0 { after.iter().map(rates_print).collect() } else { vec![] };
        let lines = rates_moved(before, &after);
        if let Some(b) = self.undo.get_mut(first) {
            b.step.1 = Rates { lines, rest_solved: (self.net.rest_solved, solved), unknown: false, run, out };
        }
        match &mut self.owed_done {
            Some(d) => merge_dirty(d, dirty),
            None => self.owed_done = Some(dirty),
        }
    }

    /// T-4442: a later click of run `run` undone, as an edit: the lines its undo moved (`moved`, as `rates_moved` gives
    /// them) that the run's train work did not, as they were before it, on the run's first click, for its undo to put
    /// back too (`Rates::out`). A line moved since the run is left out, so that undo settles as an edit.
    fn note_run_undo(&mut self, run: u64, moved: &[(u32, Option<LineRates>, Option<LineRates>)]) {
        let Some(b) = self.undo.iter_mut().rev().find(|b| b.step.1.run == run && !b.step.1.out.is_empty()) else { return };
        let r = &mut b.step.1;
        for (l, _, was) in moved {
            if !r.lines.iter().any(|e| e.0 == *l) && r.out.get(*l as usize).is_some_and(|&p| p == rates_print(was)) {
                r.lines.push((*l, was.clone(), was.clone()));
            }
        }
    }

    /// T-4272: what owed services touched once worked out (`settle_owed`), since the last call.
    pub fn take_owed_done(&mut self) -> Option<Dirty> {
        self.owed_done.take()
    }

    /// T-4272: whether an applied edit (`t`, `der`) can have moved no running line's trains: no line running now
    /// uses the track, nodes or stations it touched, nor is among the bus lines and ways back it reached
    /// (`lines_touched`), and it made or removed no crossing. Capacity is shared only along track, so then no running
    /// line's capacity moved either.
    fn moves_no_train(&self, t: &super::net::Touch, der: &super::net::Derived) -> bool {
        if !der.crossings.is_empty() {
            return false;
        }
        let running = |l: u32| self.svc.lines.get(l as usize).is_some_and(|s| s.running);
        if self.lines_touched(t, der).into_iter().any(running) {
            return false;
        }
        let mut edges: Vec<u32> = t.edges.iter().chain(&der.edges).copied().collect();
        edges.sort_unstable();
        edges.dedup();
        let mut nodes: Vec<u32> = t.nodes.iter().chain(&t.stations).chain(&der.nodes).copied().collect();
        nodes.sort_unstable();
        nodes.dedup();
        let net = &self.net;
        let clear = |e: u32| edges.binary_search(&e).is_err() && (!net.edge_ok(e) || [net.edge_a[e as usize], net.edge_b[e as usize]].iter().all(|n| nodes.binary_search(n).is_err()));
        (0..net.line_count() as u32).filter(|&l| running(l)).all(|l| net.line_path(l).iter().all(|&p| clear(path_edge(p))))
    }

    /// T-3646: what `back` puts back, if the lines it names are as it expects (`now`, from
    /// `line_rates_all`); None otherwise, and the commit settles as an edit does.
    fn found(&self, back: &Rates, now: &[Option<LineRates>]) -> Option<(Vec<(u32, LineRates)>, bool)> {
        if back.unknown || back.rest_solved.0 != self.net.rest_solved {
            return None;
        }
        // T-4442: a run's first click, its later clicks undone: the network is the one before the run, so the lines the run
        // and their undos moved go back as they were before it, if no other line moved since
        let listed = |l: usize| back.lines.iter().any(|e| e.0 as usize == l);
        let found = if back.out.is_empty() {
            back.lines.iter().all(|(l, want, _)| now.get(*l as usize).cloned().flatten() == *want)
        } else {
            let none = rates_print(&None);
            (0..now.len().max(back.out.len())).all(|l| listed(l) || rates_print(&now.get(l).cloned().flatten()) == back.out.get(l).copied().unwrap_or(none))
        };
        if !found {
            return None;
        }
        #[cfg(test)]
        if !back.out.is_empty() {
            RUNS_PUT_BACK.with(|c| c.set(c.get() + 1));
        }
        Some((back.lines.iter().filter_map(|(l, _, set)| set.clone().map(|s| (*l, s))).collect(), back.rest_solved.1))
    }

    /// T-3646: each line's `LineRates`, None for a line not there.
    fn line_rates_all(&self) -> Vec<Option<LineRates>> {
        let n = &self.net;
        let mut kept: Vec<[Vec<(u32, usize, u32, u64, u32)>; 2]> = vec![Default::default(); n.line_count()];
        for (k, list) in [&n.settle_kept, &n.settle_kept_rest].into_iter().enumerate() {
            for e in list {
                if let Some(v) = kept.get_mut(e.0 as usize) { v[k].push(*e); }
            }
        }
        let z = [0.0; SLOTS];
        let p = [PaceIn::default(); SLOTS];
        (0..n.line_count()).map(|l| n.line_ok(l as u32).then(|| LineRates {
            tph: n.line_tph[l],
            tph_rest: n.line_tph_rest.get(l).copied().unwrap_or(z),
            pace: n.line_pace.get(l).copied().unwrap_or(z),
            pace_rest: n.line_pace_rest.get(l).copied().unwrap_or(z),
            pace_in: self.pace_in.get(l).copied().unwrap_or(p),
            pace_in_rest: self.pace_in_rest.get(l).copied().unwrap_or(p),
            trains: n.trains_of(l),
            phases: [(&n.line_phase, z), (&n.line_split, SPLIT_NONE), (&n.line_phase_rest, z), (&n.line_split_rest, SPLIT_NONE)].map(|(v, d)| v.get(l).copied().unwrap_or(d)),
            kept: std::mem::take(&mut kept[l]),
        })).collect()
    }

    /// T-3646: `restore_to`'s rates, pacing, trains and what the settle kept put back; the lines.
    fn put_rates(&mut self, set: &[(u32, LineRates)]) -> Vec<u32> {
        let count = self.net.line_count();
        let lines: Vec<u32> = set.iter().map(|e| e.0).filter(|&l| (l as usize) < count).collect();
        for (l, r) in set.iter().filter(|e| (e.0 as usize) < count) {
            let i = *l as usize;
            let n = &mut self.net;
            n.line_tph[i] = r.tph;
            put_at(&mut n.line_tph_rest, i, r.tph_rest, [0.0; SLOTS]);
            put_at(&mut n.line_pace, i, r.pace, [0.0; SLOTS]);
            put_at(&mut n.line_pace_rest, i, r.pace_rest, [0.0; SLOTS]);
            put_at(&mut self.pace_in, i, r.pace_in, [PaceIn::default(); SLOTS]);
            put_at(&mut self.pace_in_rest, i, r.pace_in_rest, [PaceIn::default(); SLOTS]);
            match r.trains {
                Some(t) => self.net.set_trains_of(i, Some(t)),
                None => self.net.line_trains[i] = None,
            }
        }
        let n = &mut self.net;
        n.settle_kept.retain(|e| !lines.contains(&e.0));
        n.settle_kept_rest.retain(|e| !lines.contains(&e.0));
        for (_, r) in set.iter().filter(|e| lines.contains(&e.0)) {
            n.settle_kept.extend_from_slice(&r.kept[0]);
            n.settle_kept_rest.extend_from_slice(&r.kept[1]);
        }
        // in line order, as a settle leaves them (and a save writes them)
        n.settle_kept.sort_unstable();
        n.settle_kept_rest.sort_unstable();
        lines
    }

    /// T-3646: the departures `put_rates` left to the placing, as they were.
    fn put_phases(&mut self, set: &[(u32, LineRates)]) {
        let count = self.net.line_count();
        let n = &mut self.net;
        for (l, r) in set.iter().filter(|e| (e.0 as usize) < count) {
            let i = *l as usize;
            for ((v, d), x) in [(&mut n.line_phase, [0.0; SLOTS]), (&mut n.line_split, SPLIT_NONE), (&mut n.line_phase_rest, [0.0; SLOTS]), (&mut n.line_split_rest, SPLIT_NONE)].into_iter().zip(r.phases) {
                put_at(v, i, x, d);
            }
        }
    }

    /// T-4829: the constructed stations with sides held until Construct that `op` sets (a Station edit at any depth of
    /// Batches: Construct with a held way nests one, `plan_ops`), each once at the stop node its spread is counted at
    /// (`spread_node`; the edit may set only another), with the built price of its spread now (`spread_split`'s `built`);
    /// empty unless one has held sides, so most edits cost nothing here.
    fn held_spreads(&self, op: &Op) -> Vec<(u32, f64)> {
        fn walk(net: &Network, op: &Op, out: &mut Vec<u32>) {
            match op {
                Op::Batch(v) => v.iter().for_each(|o| walk(net, o, out)),
                Op::Station { node, .. } if net.station_built(*node) && net.station_planned(*node) => {
                    let n = net.spread_node(*node);
                    if !out.contains(&n) {
                        out.push(n);
                    }
                }
                _ => {}
            }
        }
        let mut nodes = vec![];
        walk(&self.net, op, &mut nodes);
        nodes.into_iter().map(|n| (n, self.net.spread_split(n).1)).collect()
    }

    /// T-4864: when `op` applies items from `net.move_plan` (Construct or its quote), capture the pre-edit built
    /// costs of moved built pieces, moved built stations, crossings, passages, and junctions so `commit_with`
    /// charges Option A (full new price of moved pieces + base price of moved stations + new crossings/spreads,
    /// free upgrades, nothing refunded).
    fn move_plan_before(&self, op: &Op) -> Option<MovePlanBefore> {
        let net = &self.net;
        if net.move_plan.is_empty() {
            return None;
        }
        fn find_plan<'a>(op: &'a Op, has_geom: &mut bool) -> Option<&'a super::net::MovePlan> {
            match op {
                Op::MovePlan(p) => Some(p),
                Op::Node { .. } | Op::Edge { .. } | Op::Station { .. } => {
                    *has_geom = true;
                    None
                }
                Op::Batch(v) => {
                    let mut found = None;
                    for o in v {
                        if let Some(p) = find_plan(o, has_geom) {
                            found = Some(p);
                        }
                    }
                    found
                }
                _ => None,
            }
        }
        let mut has_geom = false;
        let next = find_plan(op, &mut has_geom)?;
        if !has_geom {
            return None;
        }
        let applied_edges: Vec<u32> = net
            .move_plan
            .edges
            .keys()
            .copied()
            .filter(|e| !next.edges.contains_key(e) && net.edge_ok(*e) && net.edge_built[*e as usize])
            .collect();
        let applied_nodes: Vec<u32> = net
            .move_plan
            .nodes
            .keys()
            .copied()
            .filter(|n| !next.nodes.contains_key(n) && net.node_ok(*n))
            .collect();
        let applied_anchors: Vec<u32> = net
            .move_plan
            .anchors
            .keys()
            .copied()
            .filter(|m| !next.anchors.contains_key(m) && net.node_ok(*m))
            .collect();
        if applied_edges.is_empty() && applied_nodes.is_empty() && applied_anchors.is_empty() {
            return None;
        }
        let old_edges_built: f64 = applied_edges
            .iter()
            .map(|&e| net.edge_cost[e as usize] - net.planned_cost(e))
            .sum();
        let mut cand_stations: Vec<u32> = vec![];
        for &n in applied_nodes.iter().chain(applied_anchors.iter()) {
            if net.platform_len(n) > 0 && net.station_built(n) {
                cand_stations.push(n);
            }
        }
        for &e in &applied_edges {
            for m in net.anchors_on(e) {
                if net.station_built(m) {
                    cand_stations.push(m);
                }
            }
        }
        cand_stations.sort_unstable();
        cand_stations.dedup();
        let stations: Vec<MovedStationBefore> = cand_stations
            .into_iter()
            .map(|n| {
                let i = n as usize;
                let wet = || net.node_is_wet(i);
                MovedStationBefore {
                    node: n,
                    x: net.node_x[i],
                    y: net.node_y[i],
                    level: net.node_level[i],
                    base_built: net.station_base_built(i, wet),
                    spread_built: net.spread_split(n).1,
                    upgrades: net.upgrades_cost(i),
                }
            })
            .collect();
        let mut old_crossings_built: std::collections::BTreeMap<(u32, u32), f64> = Default::default();
        for x in &net.crossings {
            if let super::net::CrossKind::Flat(lv) = x.kind {
                if net.edge_built[x.e1 as usize] && net.edge_built[x.e2 as usize] {
                    let pair = (x.e1.min(x.e2), x.e1.max(x.e2));
                    *old_crossings_built.entry(pair).or_default() += super::cost::crossing_cost(lv, net.water_mask.is_water(x.x, x.y));
                }
            }
        }
        let old_passages_built = net.passages_cost(true);
        let junctions: Vec<(u32, f64)> = applied_nodes
            .iter()
            .filter(|&&n| net.priced_ends(n, |e| net.edge_built[e]) >= 3)
            .map(|&n| (n, super::cost::junction_cost(net.node_level[n as usize], net.node_flying[n as usize], net.node_is_wet(n as usize))))
            .collect();
        Some(MovePlanBefore { old_edges_built, stations, old_crossings_built, old_passages_built, junctions })
    }

    fn move_plan_adjust(&self, before: &MovePlanBefore) -> f64 {
        let net = &self.net;
        let mut add = before.old_edges_built;
        for s in &before.stations {
            if !net.node_ok(s.node) {
                continue;
            }
            let i = s.node as usize;
            let moved = (net.node_x[i] - s.x).hypot(net.node_y[i] - s.y) > 0.5 || net.node_level[i] != s.level;
            // Upgrades are free on moved built stations (zero net effect even if dry/wet changed).
            let new_upgrades = net.upgrades_cost(i);
            add += s.upgrades - new_upgrades;
            // Spread never refunds if it shrank.
            let new_spread = net.spread_split(s.node).1;
            add += (s.spread_built - new_spread).max(0.0);
            if moved {
                // Full new base price of every moved built station.
                add += s.base_built;
            } else {
                let new_base = net.station_base_built(i, || net.node_is_wet(i));
                add += (s.base_built - new_base).max(0.0);
            }
        }
        let mut new_crossings_built: std::collections::BTreeMap<(u32, u32), f64> = Default::default();
        for x in &net.crossings {
            if let super::net::CrossKind::Flat(lv) = x.kind {
                if net.edge_built[x.e1 as usize] && net.edge_built[x.e2 as usize] {
                    let pair = (x.e1.min(x.e2), x.e1.max(x.e2));
                    *new_crossings_built.entry(pair).or_default() += super::cost::crossing_cost(lv, net.water_mask.is_water(x.x, x.y));
                }
            }
        }
        for (pair, &old_c) in &before.old_crossings_built {
            let new_c = new_crossings_built.get(pair).copied().unwrap_or(0.0);
            add += (old_c - new_c).max(0.0);
        }
        add += (before.old_passages_built - net.passages_cost(true)).max(0.0);
        for &(n, old_j) in &before.junctions {
            if net.node_ok(n) && net.priced_ends(n, |e| net.edge_built[e]) >= 3 {
                let new_j = super::cost::junction_cost(net.node_level[n as usize], net.node_flying[n as usize], net.node_is_wet(n as usize));
                add += (old_j - new_j).max(0.0);
            } else {
                add += old_j;
            }
        }
        add
    }

    /// `service`: rebuild the services the edit touches (every real edit; a `trial` skips it).
    fn commit_with(&mut self, op: Op, checked: bool, service: bool) -> Result<(EditResult, Op), Vec<Issue>> {
        let (cost_before, built_before) = self.net.total_and_built_cost();
        let held = self.held_spreads(&op);
        let mp_before = self.move_plan_before(&op);
        let ahead = service.then(|| self.ahead(Some(&op)));
        let (inv, t, der) = self.apply_checked(op, checked)?;
        let dirty = match ahead {
            Some(a) => self.services_after(&t, der, &a),
            None => Dirty { edges: der.edges, nodes: der.nodes, crossings: der.crossings, ..Default::default() },
        };
        let (cost_after, built_after) = self.net.total_and_built_cost();
        // below a millionth of a dollar is rounding from re-summing the same shapes (T-624)
        // T-4829: a spread a held change takes away (an island taken back to side platforms) refunds nothing against the rest of the batch
        let refund: f64 = held
            .iter()
            .filter(|&&(n, _)| mp_before.as_ref().map_or(true, |b| !b.stations.iter().any(|s| s.node == n)))
            .map(|&(n, b)| (b - self.net.spread_split(n).1).max(0.0))
            .sum();
        let mp_add = mp_before.as_ref().map_or(0.0, |b| self.move_plan_adjust(b));
        let rise = built_after - built_before + refund + mp_add;
        let charge = if rise > 1e-9 { rise } else { 0.0 };
        Ok((EditResult { dirty, cost_before, cost_after, built_before, built_after, charge }, inv))
    }

    /// What the services read before an edit (`Ahead`); `op` the edit, None for owed services (`settle_owed`).
    fn ahead(&self, op: Option<&Op>) -> Ahead {
        // T-3542: the game's hours move every line (see `reslot` below)
        let game_hours = |o: &Op| matches!(o, Op::Hours { line: None, .. });
        let hours_game = op.is_some_and(|op| match op { Op::Batch(v) => v.iter().any(game_hours), o => game_hours(o) });
        let had = (0..self.net.line_count()).map(|l| self.net.line_ok(l as u32).then(|| [WEEKDAYS, WEEKEND].map(|row| std::array::from_fn(|lev| self.net.line_tph_on(l, row, lev))))).collect();
        let worked = std::array::from_fn(|s| self.net.slot_worked(s));
        let keys = (0..self.net.line_count()).map(|l| self.net.line_ok(l as u32).then(|| std::array::from_fn(|s| fleet_key(&self.net, l, s)))).collect();
        let keys_rest = (0..self.net.line_count()).map(|l| self.net.line_ok(l as u32).then(|| rest_auto(&self.net, l))).collect();
        // (T-3542: also inside a batch, as a line of four or five rows sets its midday and afternoon with it)
        let auto_op = op.and_then(|op| match op {
            Op::Batch(ops) => ops.iter().find(|o| matches!(o, Op::AutoTrains { .. })),
            o => Some(o),
        });
        let switch = match auto_op {
            Some(Op::AutoTrains { id, auto, .. }) if self.net.line_auto.get(*id as usize).is_some_and(|a| a.is_some() != auto.is_some()) => {
                Some((*id, self.net.trains_of(*id as usize).unwrap_or_default().map(|n| n == 0)))
            }
            _ => None,
        };
        let mut nudged = vec![];
        if let Some(op) = op { super::nudge::lines_of(op, &mut nudged); }
        nudged.sort_unstable();
        nudged.dedup();
        Ahead { had, worked, keys, keys_rest, switch, hours_game, nudged }
    }

    /// The edit applied and derived; `checked`: refused for the problems it adds, nothing changed then. Problems
    /// already there (an old save under a newer water mask, say) must not block fixing things nearby.
    fn apply_checked(&mut self, op: Op, checked: bool) -> Result<(Op, super::net::Touch, super::net::Derived), Vec<Issue>> {
        let shares_snap = self.snapshot_shares();
        let again = op.clone();
        let (inv, t, der, spread_issues) = self.apply_rerouted_checked(op, checked)?;
        let mut issues = if checked { self.check(&t, &der) } else { vec![] };
        if checked {
            issues.extend(spread_issues);
        }
        if issues.is_empty() {
            return Ok((inv, t, der));
        }
        let _ = self.apply_raw(inv);
        let t2 = self.net.take_touch();
        let der2 = self.net.derive(&t2);
        self.restore_shares(shares_snap);
        self.note_lines(&t2, &der2);
        let before = self.check(&t, &der);
        let added: Vec<Issue> = issues.into_iter().filter(|i| !before.iter().any(|b| same_issue(i, b))).collect();
        if !added.is_empty() {
            return Err(added);
        }
        self.apply_rerouted(again, checked)
    }

    /// The services an applied edit touched (`t`, `der`) worked out again: rebuilt, settled, placed and timed.
    fn services_after(&mut self, t: &super::net::Touch, der: super::net::Derived, a: &Ahead) -> Dirty {
        match self.services_begin(t, &der, a, None) {
            Ok(b) => {
                self.services_weekend(&b, &der);
                self.services_end(b, t, der, a)
            }
            Err(d) => d,
        }
    }

    /// `services_after` up to the weekdays' services rebuilt, which sets no rate; Err with what it touched where every line
    /// was worked out again (the slots or the game's hours moved). T-4442: `prev`, what it worked out before clicks owed
    /// together since (`settle_owed_step`), whose services it rebuilt, what they shared and what demand saw before them.
    fn services_begin(&mut self, t: &super::net::Touch, der: &super::net::Derived, a: &Ahead, prev: Option<Begun>) -> Result<Begun, Dirty> {
        // T-3542: rows that split or join the slots work every line out again, as a load does
        let old_slots = self.net.period_slot();
        let reslotted = self.net.refresh_slots();
        // T-3542: a line whose hours fall into the slots otherwise (its hours, its rows) settles
        // afresh: what kept it no longer says where its rates go
        let mut moved = std::mem::take(&mut self.net.mix_moved);
        if let Some(p) = &prev {
            moved.extend_from_slice(&p.mixed);
            moved.sort_unstable();
            moved.dedup();
        }
        if !moved.is_empty() {
            self.net.settle_kept.retain(|k| !moved.contains(&k.0));
            self.net.settle_kept_rest.retain(|k| !moved.contains(&k.0));
        }
        // T-4239, T-4283: a line given another headway, or switched between counts and headways,
        // runs other trains over the same round trip (`running_trains`): what a settle kept it by
        // there no longer holds, each day by its own headways
        {
            let net = &self.net;
            let gone: Vec<(u32, usize)> = net.settle_kept.iter()
                .filter(|e| net.line_ok(e.0) && a.keys.get(e.0 as usize).copied().flatten().is_some_and(|k| k[e.1].1 != fleet_key(net, e.0 as usize, e.1).1))
                .map(|e| (e.0, e.1))
                .collect();
            let gone_rest: Vec<(u32, usize)> = net.settle_kept_rest.iter()
                .filter(|e| net.line_ok(e.0) && a.keys_rest.get(e.0 as usize).copied().flatten().is_some_and(|k| k[e.1] != rest_auto(net, e.0 as usize)[e.1]))
                .map(|e| (e.0, e.1))
                .collect();
            if !gone.is_empty() {
                self.net.settle_kept.retain(|e| !gone.contains(&(e.0, e.1)));
            }
            if !gone_rest.is_empty() {
                self.net.settle_kept_rest.retain(|e| !gone_rest.contains(&(e.0, e.1)));
            }
        }
        // the game's hours move every line: worked out again as a periods switch is (London 0.9 s
        // natively against 1.8-6.8 s as an edit of every line's schedule)
        let hours_all = a.hours_game && !moved.is_empty();
        if reslotted || hours_all {
            self.reslot(old_slots);
            let all: Vec<u32> = (0..self.net.line_count() as u32).filter(|&l| self.net.line_ok(l)).collect();
            let service = super::service::ServiceDirty { rebuilt: all.clone(), recomputed: all.clone(), shared: vec![], demand: all.clone() };
            return Err(Dirty { edges: der.edges.clone(), nodes: der.nodes.clone(), crossings: der.crossings.clone(), resources: (0..self.svc.cap.res.len() as u32).collect(), lines: all, service });
        }
        let mut lines = self.lines_touched(t, der);
        if let Some(p) = &prev {
            lines.extend_from_slice(&p.lines);
            lines.sort_unstable();
            lines.dedup();
        }
        let junction_touched = der.nodes.iter().any(|&n| self.net.node_ok(n) && self.net.node_ports[n as usize].n >= 3);
        // A station touched with no line stopping there still changes passing lines' platforms.
        let cap_dirty = !der.crossings.is_empty() || junction_touched || !t.stations.is_empty();
        // The capacity pass rebuilds only around what was touched (T-050).
        let mut cap_nodes = der.nodes.clone();
        cap_nodes.extend_from_slice(&t.stations);
        // T-3646: an undo or redo that finds the state its step left puts back the rates, pacing and
        // trains the step moved, so the settle below starts from a settled state and keeps it
        let set = self.restore_to.take();
        let mut schedules = t.schedules.clone();
        if let Some((set, _)) = &set {
            schedules.extend(set.iter().map(|e| e.0).filter(|&l| (l as usize) < self.net.line_count()));
            schedules.sort_unstable();
            schedules.dedup();
        }
        // T-4442: and those a run begun again put back, whose services the settle had moved
        if let Some(p) = prev.as_ref().filter(|p| !p.put.is_empty()) {
            schedules.extend_from_slice(&p.put);
            schedules.sort_unstable();
            schedules.dedup();
        }
        // T-3646: the lines sharing track with what the edit changed, as they did before it: a line
        // removed, or moved off their track, shares none with them after it, yet they may run more
        let mut changed: Vec<u32> = lines.iter().chain(&t.schedules).copied().collect();
        changed.sort_unstable();
        changed.dedup();
        // (T-4442: for lines changed before the clicks owed since, as `prev` read it before rebuilding them)
        let mut was_sharing = prev.as_ref().map_or(vec![], |p| p.was_sharing.clone());
        let fresh: Vec<u32> = changed.iter().copied().filter(|l| prev.as_ref().map_or(true, |p| p.changed.binary_search(l).is_err())).collect();
        if !fresh.is_empty() {
            for r in 0..self.svc.cap.res.len() {
                let us = self.svc.cap.users_of(r);
                if us.iter().any(|u| fresh.binary_search(&u.line).is_ok()) {
                    was_sharing.extend(us.iter().map(|u| u.line));
                }
            }
        }
        let settles = cap_dirty || !lines.is_empty() || !schedules.is_empty();
        let (seen, done, put) = prev.map_or((None, None, vec![]), |p| (p.before, Some(p.svc), p.put));
        let before = seen.or_else(|| settles.then(|| self.demand_view()));
        // after the demand view, so what is put back counts for demand where it moved
        let restored = set.map(|(set, solved)| {
            let l = self.put_rates(&set);
            // weekends settled on their own or not, as before the step: where that changes, the
            // weekend service is worked out again at the next weekend settle, as after a load
            if solved != self.net.rest_solved {
                self.net.rest_solved = solved;
                self.svc_rest = None;
            }
            (set, l)
        });
        self.svc.recut_only = der.recut_only.clone();
        let mut svc = self.svc.update_scoped(&self.net, &lines, &schedules, cap_dirty, Some((&der.edges, &cap_nodes)));
        if let Some(d) = done {
            for (v, w) in [(&mut svc.rebuilt, d.rebuilt), (&mut svc.recomputed, d.recomputed), (&mut svc.shared, d.shared), (&mut svc.demand, d.demand)] {
                v.extend(w);
                v.sort_unstable();
                v.dedup();
            }
        }
        Ok(Begun { lines, changed, was_sharing, schedules, cap_dirty, cap_nodes, settles, before, restored, svc, put, mixed: moved })
    }

    /// `services_after`'s weekend copy of what `services_begin` rebuilt (`mirror_weekend`), which sets no rate either.
    fn services_weekend(&mut self, b: &Begun, der: &super::net::Derived) {
        if b.settles {
            self.mirror_weekend(&b.lines, &b.schedules, b.cap_dirty, &der.edges, &b.cap_nodes);
        }
    }

    /// The rest of `services_after`: the settle and the placing (`services_settle`), then the timing (`services_time`).
    fn services_end(&mut self, mut b: Begun, t: &super::net::Touch, der: super::net::Derived, a: &Ahead) -> Dirty {
        self.services_settle(&mut b, t, a);
        self.services_time(b, t, der, a)
    }

    /// `services_end` up to the timing: the settle and the departures placed. T-4442: it sets rates, so a click owed
    /// together after it begins the train work again with them put back (`put_back_run`).
    fn services_settle(&mut self, b: &mut Begun, t: &super::net::Touch, a: &Ahead) {
        let Begun { lines, changed, was_sharing, schedules, before, restored, svc, .. } = b;
        let (lines, changed, was_sharing, schedules) = (&*lines, &*changed, &*was_sharing, &*schedules);
        if let Some(before) = before {
            // T-752: a switch between counts and headways never buys or sells a train
            self.switching = a.switch;
            // the rescheduled lines themselves too: a bus or ferry line uses no capacity resource, so
            // `svc.shared` never names it, and its new count would never be settled into a rate (T-3704)
            let mut seeds = lines.clone();
            seeds.extend(svc.rebuilt.iter().chain(&svc.recomputed).chain(&svc.shared).chain(&t.weekend).chain(schedules).chain(was_sharing).copied());
            self.settle_scope = Some(self.sharing_closure(&seeds));
            // the levels a line ran no trains at, or every level of a line the edit made (or brought back)
            self.settle_edited = a.none_at(&changed, 0);
            self.settle_edited_rest = a.none_at(&changed, 1);
            self.settle_reshare = a.reshare_at(&self.net, &changed);
            if self.off_history {
                // only where the line now has fewer trains than its rate runs: one still over it (the
                // load's caps) keeps the rate it was saved with; one under it must come down anyway, and
                // the re-share takes it there from any state alike (T-3646: the cap lowering made again
                // on another state)
                let svc = &self.svc;
                let net = &self.net;
                self.settle_reshare.retain_mut(|(l, at)| {
                    let i = *l as usize;
                    for s in 0..SLOTS {
                        let t = svc.lines.get(i).map_or(0.0, |x| x.round_trip[s]);
                        at[s] &= t > 0.0 && net.running_trains(i, s, t) < net.line_tph[i][s] as f64 * t / 3600.0 - SETTLED;
                    }
                    at.contains(&true)
                });
            }
            self.settle_reshare_rest = self.settle_reshare.clone();
            let counts = match &restored {
                // T-3646: put back as settled, so not settled again: a settle from there is no
                // no-op where a line is kept off its fleet by having been left out of a scope (a
                // switch to headways keeps its counts, T-752, until a settle steps it)
                Some((_, l)) => {
                    // as a settle leaves every line's (a rebuilt service starts from the counts set)
                    for id in (0..self.net.line_count()).filter(|&i| self.net.line_ok(i as u32) && self.net.line_trains[i].is_some() && self.net.daily_of(i).is_none()) {
                        let t = self.net.slot_trains(id);
                        if let Some(s) = self.svc.lines.get_mut(id) { s.trains = t; }
                    }
                    self.sync_daily_rates();
                    self.svc.note_changed(l);
                    l.clone()
                }
                None => self.settle_train_counts(false),
            };
            self.settle_scope = None;
            self.settle_edited.clear();
            self.settle_edited_rest.clear();
            self.settle_reshare.clear();
            self.settle_reshare_rest.clear();
            self.switching = None;
            for id in counts {
                // T-1805: what the settle moved on other lines counts for demand once it shows
                // there: a train more or less, a rate or a stop-to-stop time past demand's tolerance
                if self.demand_moved(id, &before) {
                    svc.demand.push(id);
                }
                svc.recomputed.push(id);
            }
            svc.demand.sort_unstable(); svc.demand.dedup();
            svc.recomputed.sort_unstable(); svc.recomputed.dedup();
        } else if !t.weekend.is_empty() {
            // T-3521: an edit of weekends alone settles only them, the weekdays left to the bit
            self.settle_scope = Some(self.sharing_closure(&t.weekend));
            self.settle_edited_rest = a.none_at(&t.weekend, 1);
            svc.recomputed.extend(self.settle_weekend(false));
            self.settle_edited_rest.clear();
            self.settle_scope = None;
            svc.recomputed.sort_unstable(); svc.recomputed.dedup();
        }
        let mut direct = lines.clone();
        direct.extend_from_slice(&t.schedules);
        direct.sort_unstable();
        direct.dedup();
        // T-1925: the lines the edit changed take departure slots among the others
        self.place_departures(&direct);
        self.pin_twin_phases();
        // T-3735: and on weekends, with the lines whose weekends alone the edit changed
        let mut weekend = direct.clone();
        weekend.extend_from_slice(&t.weekend);
        weekend.sort_unstable();
        weekend.dedup();
        self.place_weekend(&weekend);
        if let Some((set, _)) = &restored {
            self.put_phases(set);
        }
    }

    /// The rest of `services_end`: the timing, and what the edit touched.
    fn services_time(&mut self, b: Begun, t: &super::net::Touch, der: super::net::Derived, a: &Ahead) -> Dirty {
        let mut direct = b.lines;
        direct.extend_from_slice(&t.schedules);
        direct.sort_unstable();
        direct.dedup();
        let svc = b.svc;
        self.retime();
        let mut resources = vec![];
        for (r, res) in self.svc.cap.res.iter().enumerate() {
            let on_track = (res.edge != u32::MAX && der.edges.binary_search(&res.edge).is_ok())
                || (res.node != u32::MAX && der.nodes.binary_search(&res.node).is_ok());
            if on_track || self.svc.cap.users_of(r).iter().any(|u| direct.binary_search(&u.line).is_ok()) {
                resources.push(r as u32);
            }
        }
        // T-3742: a nudge's lines run other times, with nothing to settle or place
        let mut lines = direct;
        if !a.nudged.is_empty() {
            self.svc.note_changed(&a.nudged);
            lines.extend(a.nudged.iter().filter(|&&l| self.net.line_ok(l)));
            lines.sort_unstable();
            lines.dedup();
        }
        Dirty { edges: der.edges, nodes: der.nodes, crossings: der.crossings, resources, lines, service: svc }
    }

    /// Lines to rebuild after an edit: set directly, on track whose change they read (`Derived::moved`), stopping at a
    /// touched station, the bus lines it reached, and the ways back of their own (`Network::line_back`) over touched
    /// track (`back_watch`) or re-routed (`Touch::backs`). T-4249: a bus line's stops follow the stations near its route
    /// and the routes it crosses (T-1464), the kept stops near it (T-4080), its speed the constructed busways (T-3378):
    /// `bus::lines_touched`. `rebuild_all` (the twin tests compare with) takes every bus line and way back.
    fn lines_touched(&self, t: &super::net::Touch, der: &super::net::Derived) -> Vec<u32> {
        let mut lines: Vec<u32> = t.lines.clone();
        for &e in &der.moved {
            lines.extend_from_slice(self.net.lines_on_edge(e));
        }
        lines.extend(self.net.back_watch(&der.edges));
        lines.extend_from_slice(&t.backs);
        if !t.stations.is_empty() {
            for l in 0..self.net.line_count() as u32 {
                if self.net.line_ok(l) && self.net.line_stops(l).iter().any(|s| t.stations.binary_search(s).is_ok()) {
                    lines.push(l);
                }
            }
        }
        if self.rebuild_all && (!t.stations.is_empty() || !t.lines.is_empty()) {
            lines.extend(self.net.bus_lines());
        }
        if self.rebuild_all {
            lines.extend((0..self.net.line_count() as u32).filter(|&l| self.net.line_ok(l) && self.net.line_back[l as usize].is_some()));
        }
        lines.extend(super::bus::lines_touched(&self.net, t));
        lines.sort_unstable();
        lines.dedup();
        lines
    }

    /// T-1382: what the net was changed under these lines, whether or not their service is rebuilt
    /// (an edit refused after its check, a sketch, a batch rolled back leave the net touched and
    /// derived but the service as it was): the clock worker reads their rows again.
    /// Per line, what demand reads of its service: trains, rates, stop-to-stop times by run and level.
    fn demand_view(&self) -> Vec<DemandView> {
        (0..self.net.line_count())
            .map(|l| {
                let ls = self.svc.lines.get(l);
                let times = std::array::from_fn(|r| (0..SLOTS).map(|lev| ls.map_or(vec![], |s| s.stop_to_stop_safe(r, lev))).collect());
                (self.net.trains_of(l), self.net.line_tph[l], times)
            })
            .collect()
    }

    /// Whether line `l` moved for demand since `before` (`demand_view`): its trains, a rate by
    /// `DEMAND_TPH_EPS` or a stop-to-stop time by `DEMAND_TIME_EPS_S`.
    fn demand_moved(&self, l: u32, before: &[DemandView]) -> bool {
        let Some((trains, tph, times)) = before.get(l as usize) else { return true };
        let i = l as usize;
        if self.net.trains_of(i) != *trains || self.net.line_tph[i].iter().zip(tph).any(|(a, b)| (a - b).abs() >= DEMAND_TPH_EPS) {
            return true;
        }
        let Some(ls) = self.svc.lines.get(i) else { return true };
        (0..2).any(|r| self.net.slots().any(|lev| {
            let (now, was) = (ls.stop_to_stop_safe(r, lev), &times[r][lev]);
            now.len() != was.len() || now.iter().zip(was).any(|(a, b)| (a - b).abs() >= DEMAND_TIME_EPS_S)
        }))
    }

    fn note_lines(&mut self, t: &super::net::Touch, der: &super::net::Derived) {
        let lines = self.lines_touched(t, der);
        self.svc.note_changed(&lines);
        // T-4231: a line whose weekend setting changed (percent or manual flag) must be re-read even
        // when its weekend rates and phases stay the same (e.g. small fleets whose rounded-up counts match).
        self.svc.note_changed(&t.weekend);
    }

    pub(crate) fn apply_and_derive(&mut self, op: Op) -> Result<(Op, super::net::Touch, super::net::Derived), Vec<Issue>> {
        let inv = match self.apply_raw(op) {
            Ok(i) => i,
            Err(e) => {
                let t = self.net.take_touch();
                self.note_lines(&t, &Default::default());
                return Err(vec![e]);
            }
        };
        let t = self.net.take_touch();
        let der = self.net.derive(&t);
        self.note_lines(&t, &der);
        Ok((inv, t, der))
    }

    /// `apply_and_derive`, and where `rerouted` and the edit changes the way single track runs
    /// (T-3137), the lines it left running against that way, which it did not break otherwise,
    /// moved through their same stops in the same edit (`way_reroutes`).
    pub(crate) fn apply_rerouted(&mut self, op: Op, rerouted: bool) -> Result<(Op, super::net::Touch, super::net::Derived), Vec<Issue>> {
        let (inv, t, der, _) = self.apply_rerouted_checked(op, rerouted)?;
        Ok((inv, t, der))
    }

    fn apply_rerouted_checked(&mut self, op: Op, rerouted: bool) -> Result<(Op, super::net::Touch, super::net::Derived, Vec<Issue>), Vec<Issue>> {
        fn has_move_plan_op(op: &Op) -> bool {
            match op {
                Op::MovePlan(_) => true,
                Op::Batch(v) => v.iter().any(has_move_plan_op),
                _ => false,
            }
        }
        let spread_plan = rerouted.then(|| plan_spread_edits(&self.net, &op));
        let mp_snap = if rerouted && !self.net.move_plan.is_empty() {
            let has_mp = has_move_plan_op(&op);
            let off_items = self.net.move_plan.off_items(&self.net);
            let edge_ends: Vec<(u32, u32, u32)> = if has_mp {
                vec![]
            } else {
                self.net
                    .move_plan
                    .edges
                    .keys()
                    .copied()
                    .filter(|&e| self.net.edge_ok(e))
                    .map(|e| (e, self.net.edge_a[e as usize], self.net.edge_b[e as usize]))
                    .collect()
            };
            let anchor_pieces: Vec<(u32, u32, u32, u32, f64)> = if has_mp {
                vec![]
            } else {
                self.net
                    .move_plan
                    .anchors
                    .keys()
                    .copied()
                    .filter_map(|m| {
                        let (p, _) = self.net.anchor_of(m)?;
                        self.net.edge_ok(p).then(|| (m, p, self.net.edge_a[p as usize], self.net.edge_b[p as usize], self.net.edge_len[p as usize]))
                    })
                    .collect()
            };
            Some((has_mp, off_items, edge_ends, anchor_pieces))
        } else {
            None
        };
        let broken = rerouted.then(|| self.net.line_broken.clone());
        // T-4897: snapshot live unbroken exact lines' stored stop points before any track/station edit
        // so the edit refuses (`ExactStopInUse`) instead of silently dropping or moving them.
        let exact_snap = if rerouted && has_track_or_station_op(&op) {
            self.snapshot_exact_stops(&op)
        } else {
            vec![]
        };
        let (mut inv, mut t, mut der) = self.apply_and_derive(op)?;
        // T-4037: an anchor on a piece the edit laid again (reshaped, joined, levelled) keeps its platforms' middle, by
        // chainage; its node goes to where that is now, in the same edit
        let ops = if rerouted { self.anchor_follow_ops(&der, false) } else { vec![] };
        let followed_stations: Vec<u32> = ops
            .iter()
            .filter_map(|o| match o {
                Op::Station { node, .. } => Some(*node),
                _ => None,
            })
            .collect();
        if !ops.is_empty() {
            if let Ok((inv2, t2, der2)) = self.apply_and_derive(Op::Batch(ops)) {
                merge_derived(&mut t, &mut der, t2, der2);
                inv = Op::Batch(vec![inv2, inv]);
            }
        }
        // T-5170: compute and store station spreads ONLY on forward edits (`rerouted`) when platforms were placed or
        // edited (or track count changed on a piece already carrying a spread). Undo, redo, and rollbacks (`!rerouted`)
        // restore exact stored spreads via recorded `Op::Spread` ops without recalculating.
        let spread_issues = match spread_plan {
            Some(plan) => self.apply_spread_updates(plan, &followed_stations, true, &mut inv, &mut t, &mut der),
            None => vec![],
        };
        // T-4033: a line's entries on a piece whose tracks were laid again (single doubled, a double made single, the
        // running side flipped) take the track that now runs their way, in the same edit
        let ops = if rerouted { self.rekey_ops(&der) } else { vec![] };
        if !ops.is_empty() {
            if let Ok((inv2, t2, der2)) = self.apply_and_derive(Op::Batch(ops)) {
                merge_derived(&mut t, &mut der, t2, der2);
                inv = Op::Batch(vec![inv2, inv]);
            }
        }
        let ops = match &broken {
            Some(b) => self.way_reroutes(&der, b),
            None => vec![],
        };
        if !ops.is_empty() {
            if let Ok((inv2, t2, der2)) = self.apply_and_derive(Op::Batch(ops)) {
                merge_derived(&mut t, &mut der, t2, der2);
                inv = Op::Batch(vec![inv2, inv]);
            }
        }
        // T-4897: refuse a track/station edit that drops or moves an exact line's stored stop point.
        if !exact_snap.is_empty() {
            if let Some(issue) = self.check_exact_stops(&exact_snap, &t) {
                let _ = self.apply_raw(inv);
                let t2 = self.net.take_touch();
                let der2 = self.net.derive(&t2);
                self.note_lines(&t2, &der2);
                return Err(vec![issue]);
            }
        }
        // T-3333: lines run on both pairs follow the edit in it, as the reroutes do
        let ops = if rerouted && !self.net.shares_on { self.twin_ops() } else { vec![] };
        if !ops.is_empty() {
            if let Ok((inv2, t2, der2)) = self.apply_and_derive(Op::Batch(ops)) {
                merge_derived(&mut t, &mut der, t2, der2);
                inv = Op::Batch(vec![inv2, inv]);
            }
        }
        // T-3960: a stored pick the edit took away (its station gone, or no longer serving that way) is picked again
        let ops = if rerouted { self.pick_ops() } else { vec![] };
        if !ops.is_empty() {
            if let Ok((inv2, t2, der2)) = self.apply_and_derive(Op::Batch(ops)) {
                merge_derived(&mut t, &mut der, t2, der2);
                inv = Op::Batch(vec![inv2, inv]);
            }
        }
        // T-4772: each line's platform picks follow where its path and return run stop now ("the path wins")
        let ops = if rerouted { self.plat_ops(&self.edit_lines(&t, &der)) } else { vec![] };
        if !ops.is_empty() {
            if let Ok((inv2, t2, der2)) = self.apply_and_derive(Op::Batch(ops)) {
                merge_derived(&mut t, &mut der, t2, der2);
                inv = Op::Batch(vec![inv2, inv]);
            }
        }
        // T-4929: each line's waypoints follow where its path passes them now, as the platform picks do
        let ops = if rerouted { self.via_ops(&self.edit_lines(&t, &der)) } else { vec![] };
        if !ops.is_empty() {
            if let Ok((inv2, t2, der2)) = self.apply_and_derive(Op::Batch(ops)) {
                merge_derived(&mut t, &mut der, t2, der2);
                inv = Op::Batch(vec![inv2, inv]);
            }
        }
        // T-3954: the return runs the edit may have changed, routed again and kept in the same edit, so its undo puts
        // back exactly the ones it took (an undo, a redo or a rollback restores them as they were and routes nothing)
        let ops = if rerouted { self.back_ops(&t, &der) } else { vec![] };
        if !ops.is_empty() {
            if let Ok((inv2, t2, der2)) = self.apply_and_derive(Op::Batch(ops)) {
                merge_derived(&mut t, &mut der, t2, der2);
                inv = Op::Batch(vec![inv2, inv]);
            }
        }
        // T-5003: when `shares_on`, rescale player lines whose share count changed (in undo history),
        // then make/update/remove derived share slots outside undo history (on edits, undo and redo alike)
        if self.net.shares_on {
            if rerouted {
                let ops = self.share_rescale_ops();
                if !ops.is_empty() {
                    if let Ok((inv2, t2, der2)) = self.apply_and_derive(Op::Batch(ops)) {
                        merge_derived(&mut t, &mut der, t2, der2);
                        inv = Op::Batch(vec![inv2, inv]);
                    }
                }
            }
            self.sync_shares(Some((&mut t, &mut der)), false);
        }
        // T-4048: a pair kept apart that the edit took out of joining range is let go in it, so the two brought
        // near again later join as any two stations do
        if rerouted && !self.net.apart.is_empty() {
            let moved = |n: u32| t.nodes.contains(&n) || t.stations.contains(&n) || der.nodes.contains(&n);
            let far: Vec<Op> = self.net.apart_live().filter(|&[a, b]| (moved(a) || moved(b)) && !self.net.near_enough(a, b)).map(|pair| Op::Apart { pair, on: false }).collect();
            if !far.is_empty() {
                if let Ok(inv2) = self.apply_raw(Op::Batch(far)) {
                    inv = Op::Batch(vec![inv2, inv]);
                }
            }
        }
        // T-4864: drop MovePlan entries referencing deleted, split, or merged items (so reused IDs never
        // inherit stale moves) and re-key `off` roots, folded into `inv` so Undo restores them.
        if let Some((has_mp, off_items, edge_ends, anchor_pieces)) = mp_snap {
            if !self.net.move_plan.is_empty() {
                let mut pruned = self.net.move_plan.clone();
                if !has_mp {
                    for (e, a, b) in edge_ends {
                        if !self.net.edge_ok(e) || self.net.edge_a[e as usize] != a || self.net.edge_b[e as usize] != b {
                            pruned.edges.remove(&e);
                        }
                    }
                    for (m, p, a, b, len) in anchor_pieces {
                        let same_piece = self.net.node_ok(m)
                            && self.net.anchor_of(m).map(|x| x.0) == Some(p)
                            && self.net.edge_ok(p)
                            && self.net.edge_a[p as usize] == a
                            && self.net.edge_b[p as usize] == b
                            && (self.net.edge_len[p as usize] - len).abs() <= 1e-3;
                        if !same_piece {
                            pruned.anchors.remove(&m);
                        }
                    }
                }
                pruned.prune(&self.net);
                if !has_mp {
                    pruned.remap_off_from(&self.net, &off_items);
                }
                if pruned != self.net.move_plan {
                    if let Ok(inv2) = self.apply_raw(Op::MovePlan(pruned)) {
                        inv = Op::Batch(vec![inv2, inv]);
                    }
                }
            }
        }
        Ok((inv, t, der, spread_issues))
    }

    /// T-5170: recompute and store station spreads for platform edits in `plan` (refreshing affected already-spread
    /// neighbors' S lengths on their existing pieces only, never re-spreading them against newly drawn track). Returns
    /// `NoRoomToSpread` issues only for real platform edits (and nearby stations' held-until-Construct spreads).
    fn apply_spread_updates(
        &mut self,
        plan: SpreadPlan,
        followed_stations: &[u32],
        validate: bool,
        inv: &mut Op,
        t: &mut super::net::Touch,
        der: &mut super::net::Derived,
    ) -> Vec<Issue> {
        let mut spread_issues = vec![];
        let mut soft: Vec<u32> = followed_stations.to_vec();
        soft.extend_from_slice(&plan.surviving_nodes);
        let mut resized_refresh: Vec<u32> = vec![];
        for &e in &plan.resized_edges {
            if self.net.edge_ok(e) {
                for m in self.net.anchors_on(e) {
                    if !self.net.stored_spread(m).is_empty() {
                        resized_refresh.push(m);
                    }
                }
            }
        }
        if plan.laid_validate.is_empty()
            && soft.is_empty()
            && plan.old_partners.is_empty()
            && plan.s_refresh.is_empty()
            && resized_refresh.is_empty()
            && plan.planned_validate.is_empty()
            && plan.planned_neighbors.is_empty()
        {
            return spread_issues;
        }
        // Existing stations whose stored spread on a track is overlapped by any newly placed/edited station's platform
        // (including S + SPREAD_CLEAR_M): after storing the new station's spread, strictly refresh these neighbors' S
        // lengths on their existing pieces so their facing S can shorten (or seam) cleanly, or refuse with NoRoomToSpread.
        let mut hit_others: Vec<u32> = vec![];
        if !plan.laid_validate.is_empty() {
            let mut val_roots: Vec<u32> = plan
                .laid_validate
                .iter()
                .filter(|&&n| self.net.node_ok(n))
                .map(|&n| self.net.spread_node(n))
                .collect();
            val_roots.sort_unstable();
            val_roots.dedup();
            let mut plats: Vec<(u32, u8, f64, f64)> = vec![];
            for &sn in &val_roots {
                let nodes: Vec<u32> = match self.net.station_of(sn) {
                    Some(s) => self.net.station_nodes(s).to_vec(),
                    None => vec![sn],
                };
                for m in nodes {
                    let h = self.net.platform_len(m) as f64 / 2.0;
                    for (_, p) in self.net.node_platforms(m) {
                        if let Some(PlatformAt::On { piece, key, mid, face }) = p.at() {
                            if self.net.edge_ok(piece) && !super::net::face_blueprint(face) {
                                plats.push((piece, key, mid - h, mid + h));
                            }
                        }
                    }
                }
            }
            if !plats.is_empty() {
                for st in self.net.stations.iter().flatten() {
                    if st.spread.is_empty() {
                        continue;
                    }
                    let Some(&leader) = st.nodes.first() else { continue };
                    if val_roots.binary_search(&leader).is_ok() {
                        continue;
                    }
                    let hits = st.spread.iter().any(|q| {
                        let qlo = q.s[0] - q.l[0] - super::params::SPREAD_CLEAR_M;
                        let qhi = q.s[1] + q.l[1] + super::params::SPREAD_CLEAR_M;
                        plats.iter().any(|&(pe, pk, lo, hi)| q.piece == pe && q.key == pk && hi > qlo + 1e-6 && lo < qhi - 1e-6)
                    });
                    if hits {
                        hit_others.push(leader);
                    }
                }
            }
        }
        let mut done: std::collections::HashSet<u32> = std::collections::HashSet::new();
        let mut spread_ops: Vec<Op> = vec![];
        let mut seamed_neighbors: Vec<u32> = vec![];

        let record_result = |net: &Network,
                             sn: u32,
                             cluster: Vec<u32>,
                             res: Result<Vec<super::net::Push>, Issue>,
                             seamed: Vec<u32>,
                             strict: bool,
                             done: &mut std::collections::HashSet<u32>,
                             ops: &mut Vec<Op>,
                             seamed_out: &mut Vec<u32>,
                             issues: &mut Vec<Issue>| {
            match res {
                Ok(pushes) => {
                    let leader = cluster.first().copied().unwrap_or(sn);
                    if net.stored_spread(leader) != pushes.as_slice() {
                        ops.push(Op::Spread { node: leader, pushes });
                    }
                    for &m in cluster.iter().skip(1) {
                        if !net.stored_spread(m).is_empty() {
                            ops.push(Op::Spread { node: m, pushes: vec![] });
                        }
                    }
                    for &m in &cluster {
                        done.insert(m);
                    }
                    seamed_out.extend(seamed);
                }
                Err(i) => {
                    if strict {
                        issues.push(i);
                    }
                    done.insert(sn);
                }
            }
        };

        let process_full = |net: &Network, nodes: &[u32], strict: bool, skip_clear: &[u32], done: &mut std::collections::HashSet<u32>, ops: &mut Vec<Op>, seamed_out: &mut Vec<u32>, issues: &mut Vec<Issue>| {
            let mut roots: Vec<u32> = nodes.iter().filter(|&&n| net.node_ok(n)).map(|&n| net.spread_node(n)).collect();
            roots.sort_unstable();
            roots.dedup();
            for sn in roots {
                if done.contains(&sn) || !net.node_ok(sn) {
                    continue;
                }
                if !net.station_faced(sn) {
                    if !net.stored_spread(sn).is_empty() {
                        ops.push(Op::Spread { node: sn, pushes: vec![] });
                    }
                    done.insert(sn);
                    continue;
                }
                let (cluster, res, seamed) = net.compute_station_spread_excluding(sn, false, skip_clear);
                record_result(net, sn, cluster, res, seamed, strict, done, ops, seamed_out, issues);
            }
        };

        let process_s_only = |net: &Network, nodes: &[u32], strict: bool, done: &mut std::collections::HashSet<u32>, ops: &mut Vec<Op>, seamed_out: &mut Vec<u32>, issues: &mut Vec<Issue>| {
            let mut roots: Vec<u32> = nodes.iter().filter(|&&n| net.node_ok(n)).map(|&n| net.spread_node(n)).collect();
            roots.sort_unstable();
            roots.dedup();
            for sn in roots {
                if done.contains(&sn) || !net.node_ok(sn) {
                    continue;
                }
                if !net.station_faced(sn) {
                    if !net.stored_spread(sn).is_empty() {
                        ops.push(Op::Spread { node: sn, pushes: vec![] });
                    }
                    done.insert(sn);
                    continue;
                }
                let (cluster, res, seamed) = net.refresh_stored_spread_s(sn, &[]);
                record_result(net, sn, cluster, res, seamed, strict, done, ops, seamed_out, issues);
            }
        };

        process_full(&self.net, &plan.laid_validate, validate, &hit_others, &mut done, &mut spread_ops, &mut seamed_neighbors, &mut spread_issues);
        process_full(&self.net, &soft, false, &[], &mut done, &mut spread_ops, &mut seamed_neighbors, &mut spread_issues);

        if !spread_ops.is_empty() {
            if let Ok((inv2, t2, der2)) = self.apply_and_derive(Op::Batch(spread_ops)) {
                merge_derived(t, der, t2, der2);
                *inv = Op::Batch(vec![inv2, std::mem::replace(inv, Op::Batch(vec![]))]);
            }
        }
        // Second pass (after edited stations' spreads are stored): refresh overlapped neighbors (strict, S-only),
        // former cluster partners (restricted to old cluster pieces), shortened/seamed/resized neighbors (S-only),
        // and stations newly seamed onto (S-only). None of these pull in parallel track drawn since.
        if spread_issues.is_empty()
            && (!hit_others.is_empty()
                || !plan.old_partners.is_empty()
                || !plan.s_refresh.is_empty()
                || !resized_refresh.is_empty()
                || !seamed_neighbors.is_empty())
        {
            let mut adj_ops = vec![];
            let mut extra_seamed = vec![];
            if !hit_others.is_empty() {
                process_s_only(&self.net, &hit_others, validate, &mut done, &mut adj_ops, &mut extra_seamed, &mut spread_issues);
            }
            if spread_issues.is_empty() {
                for (m, old_pieces) in &plan.old_partners {
                    if !self.net.node_ok(*m) {
                        continue;
                    }
                    let sm = self.net.spread_node(*m);
                    if done.contains(&sm) || !self.net.station_faced(sm) {
                        continue;
                    }
                    let (cluster, res, seamed) = self.net.compute_station_spread_in(sm, old_pieces, &[]);
                    record_result(&self.net, sm, cluster, res, seamed, false, &mut done, &mut adj_ops, &mut extra_seamed, &mut spread_issues);
                }
                if !plan.s_refresh.is_empty() {
                    process_s_only(&self.net, &plan.s_refresh, false, &mut done, &mut adj_ops, &mut extra_seamed, &mut spread_issues);
                }
                if !resized_refresh.is_empty() {
                    process_s_only(&self.net, &resized_refresh, false, &mut done, &mut adj_ops, &mut extra_seamed, &mut spread_issues);
                }
                seamed_neighbors.extend(extra_seamed);
                seamed_neighbors.sort_unstable();
                seamed_neighbors.dedup();
                if !seamed_neighbors.is_empty() {
                    let mut ignored = vec![];
                    process_s_only(&self.net, &seamed_neighbors, false, &mut done, &mut adj_ops, &mut ignored, &mut spread_issues);
                }
            }
            if !adj_ops.is_empty() && spread_issues.is_empty() {
                if let Ok((inv2, t2, der2)) = self.apply_and_derive(Op::Batch(adj_ops)) {
                    merge_derived(t, der, t2, der2);
                    *inv = Op::Batch(vec![inv2, std::mem::replace(inv, Op::Batch(vec![]))]);
                }
            }
        }
        // Held platform-side changes on constructed stations (`face_plan` / `FACE_BLUEPRINT`): validate both edited
        // stations' planned spreads (including laid-edited stations that still have held sides) and nearby neighbors'
        // existing held spreads so Construct isn't refused later.
        if validate && spread_issues.is_empty() && (!plan.laid_validate.is_empty() || !plan.planned_validate.is_empty() || !plan.planned_neighbors.is_empty()) {
            let mut pv_roots: Vec<u32> = plan
                .planned_validate
                .iter()
                .chain(&plan.laid_validate)
                .filter(|&&n| self.net.node_ok(n))
                .map(|&n| self.net.spread_node(n))
                .filter(|&sn| self.net.station_planned(sn))
                .collect();
            pv_roots.sort_unstable();
            pv_roots.dedup();
            let mut pn_roots: Vec<u32> = plan
                .planned_neighbors
                .iter()
                .filter(|&&n| self.net.node_ok(n))
                .map(|&n| self.net.spread_node(n))
                .filter(|sn| pv_roots.binary_search(sn).is_err())
                .collect();
            pn_roots.sort_unstable();
            pn_roots.dedup();

            let mut pv_res: Vec<(u32, Vec<u32>, Vec<u32>, Vec<super::net::Push>)> = vec![];
            for sn in pv_roots {
                let (cluster, res, seamed) = self.net.compute_station_spread_full(sn, true);
                match res {
                    Ok(pushes) => pv_res.push((sn, cluster, seamed, pushes)),
                    Err(i) => spread_issues.push(i),
                }
            }
            let mut pn_res: Vec<(u32, Vec<u32>, Vec<u32>, Vec<super::net::Push>)> = vec![];
            if spread_issues.is_empty() {
                for sn in pn_roots {
                    if self.net.node_ok(sn) && self.net.station_planned(sn) {
                        let (cluster, res, seamed) = self.net.compute_station_spread_full(sn, true);
                        match res {
                            Ok(pushes) => pn_res.push((sn, cluster, seamed, pushes)),
                            Err(i) => spread_issues.push(i),
                        }
                    }
                }
            }
            // Pairwise clearance when an edited station's held plan meets another station's held plan.
            if spread_issues.is_empty() && !pv_res.is_empty() && pv_res.len() + pn_res.len() > 1 {
                for (i, (sn, cluster, seamed, pushes)) in pv_res.iter().enumerate() {
                    if pushes.is_empty() {
                        continue;
                    }
                    let mut bad = false;
                    for (om, ocluster, oseamed, opushes) in pv_res.iter().skip(i + 1).chain(pn_res.iter()) {
                        if opushes.is_empty()
                            || cluster.contains(om)
                            || ocluster.contains(sn)
                            || seamed.contains(om)
                            || oseamed.contains(sn)
                        {
                            continue;
                        }
                        if !self.net.spread_clear_pushes(pushes, opushes) {
                            bad = true;
                            break;
                        }
                    }
                    if bad {
                        spread_issues.push(Issue::NoRoomToSpread { node: *sn });
                    }
                }
            }
        }
        spread_issues
    }

    /// T-4037: ops moving each anchor on a piece `der` derived again to its platforms' middle on the piece as it is now
    /// (`apply_rerouted`), where it is more than 5 cm off or on another level, and its platforms onto the tracks there
    /// (`anchor_laid`, `planned`: those still in the blueprint too, as Construct will leave them).
    fn anchor_follow_ops(&self, der: &super::net::Derived, planned: bool) -> Vec<Op> {
        let net = &self.net;
        if net.dedges_empty() {
            return vec![];
        }
        let mut ops = vec![];
        for &e in der.edges.iter().filter(|&&e| net.edge_ok(e)) {
            for m in net.anchors_on(e) {
                let (Some((_, mid)), Some(nd)) = (net.anchor_of(m), net.node_data(m)) else { continue };
                let s = mid.clamp(0.0, net.edge_len[e as usize]);
                let (x, y, _) = super::geom::pos_at(net.edge_pieces(e), s);
                let level = super::cost::level_of(super::geom::height_at(net.edge_vert(e), s));
                if (x - nd.x).hypot(y - nd.y) > 0.05 || level != nd.level {
                    ops.push(Op::Node { id: m, data: Some(NodeData { x: quant(x), y: quant(y), level, ..nd }) });
                }
                // T-4037: its piece laid again with other tracks (single or double, a rebuild, Construct giving a held
                // track its own way): its platforms go where its way puts them on the tracks there now (T-4520: on the
                // tracks trains run on, so one in the blueprint gets a platform once built)
                let Some(d) = net.station_data(m) else { continue };
                if let Some(at) = net.anchor_followed(e, mid, d.one, &d.at, planned) {
                    ops.push(Op::Station { node: m, data: Some(StationData { at, ..d }) });
                }
            }
        }
        ops
    }

    /// T-4033: ops giving each rail line on a piece `der` laid again its entries' tracks again (`Network::rekeyed`).
    fn rekey_ops(&self, der: &super::net::Derived) -> Vec<Op> {
        self.rekey_edges(&der.edges)
    }

    /// T-4033: `rekey_ops` for an explicit list of pieces (used when doubling single track inside a batch before joining).
    pub(crate) fn rekey_edges(&self, edges: &[u32]) -> Vec<Op> {
        let net = &self.net;
        let mut lines: Vec<u32> = edges.iter().flat_map(|&e| net.lines_on_edge(e).iter().copied()).collect();
        lines.extend(net.back_watch(edges));
        lines.sort_unstable();
        lines.dedup();
        let mut ops = vec![];
        for l in lines.into_iter().filter(|&l| net.line_ok(l) && !(net.shares_on && net.is_share(l))) {
            let path = net.line_path(l);
            let new: Vec<PathEntry> = path.iter().map(|&p| net.rekeyed(p).unwrap_or(p)).collect();
            if new != path {
                if let Some(mut d) = net.line_data(l) {
                    d.path = new;
                    ops.push(Op::Line { id: l, data: Some(d) });
                }
            }
            if let Some(b) = net.line_back.get(l as usize).and_then(|b| b.as_ref()) {
                let bnew: Vec<PathEntry> = b.path.iter().map(|&p| net.rekeyed(p).unwrap_or(p)).collect();
                if bnew != b.path {
                    ops.push(Op::Back { id: l, back: Some(super::net::RoutedBack { stops: b.stops.clone(), path: bnew }) });
                }
            }
        }
        ops
    }

    /// T-3960: ops picking again each rail line's stored picks that no longer serve (`Network::picks_gone`): those
    /// stops alone, by smart allocation (`smart_picks`), the rest kept. Exact lines never silently re-pick (T-4897).
    fn pick_ops(&self) -> Vec<Op> {
        let net = &self.net;
        (0..net.line_count() as u32)
            .filter(|&l| net.line_ok(l) && !(net.shares_on && net.is_share(l)) && !net.line_exact[l as usize] && !net.line_picks(l).is_empty())
            .filter_map(|l| {
                let gone = net.picks_gone(l);
                if gone.is_empty() {
                    return None;
                }
                let mut d = net.line_data(l)?;
                let (stops, path, ones) = (net.line_stops(l), net.line_path(l), net.line_ones(l));
                let held: Vec<(u32, u32)> = d.picks.iter().copied().filter(|x| !gone.contains(&x.0)).collect();
                let picks = net.smart_picks(stops, path, net.line_rules(l), &held, |s| gone.contains(&s));
                d.picks = super::perdir::tidy_picks(&picks, stops, ones);
                Some(Op::Line { id: l, data: Some(d) })
            })
            .collect()
    }

    /// T-3954 (05-sim section 6): ops keeping each return run an edit may have changed (the lines it set, those on
    /// track it touched or stopping at a station it touched, and `Network::back_watch`'s) as `back_to_keep` routes it
    /// now. A return no edit near it touched stays as kept: new track elsewhere never moves it, as for forward paths.
    /// T-4897: an asymmetric exact line keeps its own return stop list (`b.stops`), re-routing only if its path broke.
    fn back_ops(&self, t: &super::net::Touch, der: &super::net::Derived) -> Vec<Op> {
        let net = &self.net;
        self.edit_lines(t, der)
            .into_iter()
            .filter(|&l| net.line_ok(l) && !(net.shares_on && net.is_share(l)))
            .filter_map(|l| {
                if net.exact_asymmetric(l) {
                    if net.kept_back(l).is_some() {
                        return None;
                    }
                    let b = net.line_back[l as usize].as_ref()?;
                    let tram = net.stops_tram(net.line_stops(l)) || net.stops_tram(&b.stops) || net.path_tram(net.line_path(l));
                    let path = net.route_hops_t(&b.stops, net.line_rules(l).for_run(1), tram).ok()?;
                    let back = Some(super::net::RoutedBack { stops: b.stops.clone(), path });
                    return (back != net.line_back[l as usize]).then_some(Op::Back { id: l, back });
                }
                let back = net.back_to_keep(l);
                // T-4863: keep an explicitly routed continuous far-side tail return (`reroute_share_real_loop`) when
                // `back_to_keep` would overwrite it with `None` (partner lookup) or a non-continuous return.
                if let Some(kept) = &net.line_back[l as usize] {
                    if Self::keep_continuous_back(net, l, kept, back.as_ref()) {
                        return None;
                    }
                }
                (back != net.line_back[l as usize]).then_some(Op::Back { id: l, back })
            })
            .collect()
    }

    /// T-4863: whether `kept` is a live, valid return run for open rail line `l` that connects continuously at both
    /// termini (`move_ok || turn_ok`) while `cand` (or `partner_back` when `cand` is `None`) does not.
    fn keep_continuous_back(net: &Network, l: u32, kept: &super::net::RoutedBack, cand: Option<&super::net::RoutedBack>) -> bool {
        if net.is_bus(l) || net.is_ferry(l) {
            return false;
        }
        let (stops, path) = (net.line_stops(l), net.line_path(l));
        if stops.len() < 2 || stops[0] == stops[stops.len() - 1] || path.is_empty() || kept.path.is_empty() {
            return false;
        }
        let rules = net.line_rules(l);
        let rs: Vec<u32> = stops.iter().rev().copied().collect();
        let mut own = net.way_stops(stops, path, rules, net.line_picks(l)).map_or_else(|| stops.to_vec(), |w| w.1);
        own.reverse();
        if kept.stops != own && kept.stops != rs {
            return false;
        }
        let continuous = |b: &[PathEntry]| -> bool {
            let (Some(&p0), Some(&plast), Some(&b0), Some(&blast)) = (path.first(), path.last(), b.first(), b.last()) else {
                return false;
            };
            (net.move_ok(plast, b0) || net.turn_ok(plast, b0)) && (net.move_ok(blast, p0) || net.turn_ok(blast, p0))
        };
        if !continuous(&kept.path) {
            return false;
        }
        let cand_cont = match cand {
            Some(b) => continuous(&b.path),
            None => net
                .partner_back(stops, path, rules, net.line_picks(l))
                .ok()
                .is_some_and(|(_, b)| continuous(&b)),
        };
        if cand_cont {
            return false;
        }
        if !kept.path.iter().all(|&p| net.track_of(p).is_some() && net.open_to(p, rules.line))
            || !kept.path.windows(2).all(|w| net.move_ok(w[0], w[1]) || net.turn_ok(w[0], w[1]))
        {
            return false;
        }
        let sn = net.stop_nodes_for(&kept.path, &kept.stops);
        net.match_run(&sn.nodes, &kept.stops, &net.stop_turns(&sn, &kept.path), rules, &kept.path).is_some()
    }

    /// The lines an edit may have changed the runs of: those it set, those on track it touched or stopping at a station
    /// it touched, and `Network::back_watch`'s.
    fn edit_lines(&self, t: &super::net::Touch, der: &super::net::Derived) -> Vec<u32> {
        let net = &self.net;
        let mut lines: Vec<u32> = t.lines.clone();
        for &e in &der.edges {
            lines.extend_from_slice(net.lines_on_edge(e));
        }
        lines.extend(net.back_watch(&der.edges));
        if !t.stations.is_empty() {
            lines.extend((0..net.line_count() as u32).filter(|&l| {
                net.line_ok(l)
                    && (net.line_stops(l).iter().any(|s| t.stations.binary_search(s).is_ok())
                        || net.line_back.get(l as usize).and_then(|b| b.as_ref()).is_some_and(|b| b.stops.iter().any(|s| t.stations.binary_search(s).is_ok())))
            }));
        }
        lines.sort_unstable();
        lines.dedup();
        lines
    }

    /// T-4897: snapshot live, unbroken exact rail lines' stored stop points before a track/station edit.
    fn snapshot_exact_stops(&self, op: &Op) -> Vec<ExactStopSnap> {
        let net = &self.net;
        let mut out = vec![];
        for l in 0..net.line_count() as u32 {
            if !net.line_ok(l) || (net.shares_on && net.is_share(l)) || !net.line_exact[l as usize] || net.line_broken[l as usize] || net.is_bus(l) || net.is_ferry(l) || net.line_path(l).is_empty() {
                continue;
            }
            let (expected_plats, plats_changed) = match op_line_data(op, l) {
                Some(None) => continue,
                Some(Some(d)) => {
                    let Some(old) = net.line_data(l) else { continue };
                    if d.stops != old.stops || d.ones != old.ones || d.picks != old.picks || d.exact != old.exact || d.vias != old.vias {
                        continue;
                    }
                    (d.plats.clone(), d.plats != old.plats)
                }
                None => (net.line_plats(l).to_vec(), false),
            };
            let picks = net.line_picks(l).to_vec();
            let places = if plats_changed { vec![] } else { net.line_places(l) };
            let stopped = if plats_changed { vec![] } else { exact_non_by_track_stopped(net, l) };
            if picks.is_empty() && expected_plats.is_empty() && places.is_empty() && stopped.is_empty() {
                continue;
            }
            out.push(ExactStopSnap { line: l, picks, expected_plats, places, stopped });
        }
        out
    }

    /// T-4897: check whether any snapshotted exact line lost or moved a stored stop point; returns the first issue.
    fn check_exact_stops(&self, snap: &[ExactStopSnap], t: &super::net::Touch) -> Option<Issue> {
        let net = &self.net;
        for s in snap {
            let l = s.line;
            if !net.line_ok(l)
                || !net.line_path(l).iter().all(|&p| net.edge_ok(path_edge(p)))
                || !net.line_stops(l).iter().all(|&st| net.node_ok(st))
                || net.line_back.get(l as usize).and_then(|b| b.as_ref()).is_some_and(|b| !b.path.iter().all(|&p| net.edge_ok(path_edge(p))))
            {
                continue;
            }
            if !s.picks.is_empty() {
                if let Some(&gone) = net.picks_gone(l).first() {
                    return Some(Issue::ExactStopInUse { line: l, node: gone });
                }
            }
            let open = net.line_rules(l).line;
            let mut now_places = net.run_places(net.line_stops(l), net.line_path(l), net.line_rules(l));
            if !net.line_runs_once(l) {
                if let Some((own, bp)) = net.back_run(l) {
                    now_places.extend(net.run_places(&own, &bp, net.line_rules(l)));
                }
            }
            for &(st, side, place) in &s.expected_plats {
                let ok = net.node_ok(st)
                    && net.is_station(st)
                    && net.side_places(st, side).contains(&place)
                    && net.anchor_of(st).map_or(true, |(e, _)| net.key_open_to(e, place, open))
                    && now_places.contains(&(st, side, place));
                if !ok {
                    return Some(Issue::ExactStopInUse { line: l, node: st });
                }
            }
            for &(st, side, _place) in &s.places {
                if s.expected_plats.iter().any(|x| x.0 == st && x.1 == side) {
                    continue;
                }
                let ok = net.node_ok(st)
                    && net.is_station(st)
                    && now_places.iter().any(|x| x.0 == st && x.1 == side);
                if !ok {
                    return Some(Issue::ExactStopInUse { line: l, node: st });
                }
            }
            if !s.stopped.is_empty() && !t.stations.is_empty() {
                let now_stopped = exact_non_by_track_stopped(net, l);
                for &(run, st) in &s.stopped {
                    if t.stations.binary_search(&st).is_ok() && !now_stopped.contains(&(run, st)) {
                        return Some(Issue::ExactStopInUse { line: l, node: st });
                    }
                }
            }
        }
        None
    }

    /// T-4772 (notes/T-4758.md "The path wins"): ops setting each of `lines`' platform picks to where its path and return
    /// run stop now (`Network::plats_now`): a pick whose platform no longer serves its way goes, and a stop at a station
    /// with two or more platforms serving the way it arrives gets one.
    fn plat_ops(&self, lines: &[u32]) -> Vec<Op> {
        let net = &self.net;
        lines
            .iter()
            .filter(|&&l| net.line_ok(l) && !(net.shares_on && net.is_share(l)))
            .filter_map(|&l| {
                let now = net.plats_now(l);
                if now == net.line_plats(l) {
                    return None;
                }
                let mut d = net.line_data(l)?;
                d.plats = now;
                Some(Op::Line { id: l, data: Some(d) })
            })
            .collect()
    }

    /// T-4929: ops setting each of `lines`' waypoints to the hops its path passes them in (`Network::vias_now`): one the path
    /// no longer passes goes.
    fn via_ops(&self, lines: &[u32]) -> Vec<Op> {
        let net = &self.net;
        lines
            .iter()
            .filter(|&&l| net.line_ok(l) && !(net.shares_on && net.is_share(l)) && !net.line_vias(l).is_empty())
            .filter_map(|&l| {
                let now = net.vias_now(l);
                if now == net.line_vias(l) {
                    return None;
                }
                let mut d = net.line_data(l)?;
                d.vias = now;
                Some(Op::Line { id: l, data: Some(d) })
            })
            .collect()
    }

    /// T-3333: ops keeping each line run on both pairs of quad track in step with its hidden twin
    /// (`twin.rs`): a parent that can run on both is split into one pair's trains and its twin made
    /// or brought up to date; one that can no longer runs alone with the whole line's trains and loses
    /// its twin; a twin whose parent is gone or switched off goes.
    fn twin_ops(&self) -> Vec<Op> {
        let net = &self.net;
        if net.line_twin.iter().all(|t| *t == Twin::None) {
            return vec![];
        }
        let mut ops = vec![];
        let mut kept: Vec<u32> = vec![];
        let mut made = 0;
        for l in 0..net.line_count() as u32 {
            let Twin::Parent { split } = net.line_twin_of(l) else { continue };
            let Some(mut d) = net.line_data(l) else { continue };
            let twin = net.twin_line(l);
            match net.twin_plan(l) {
                Ok((stops, path, plats)) => {
                    if !split {
                        super::twin::halve(&mut d);
                        d.twin = Twin::Parent { split: true };
                        ops.push(Op::Line { id: l, data: Some(d.clone()) });
                    }
                    let was = twin.and_then(|t| net.line_data(t));
                    let mut want = super::twin::twin_data(l, &d, stops, path, plats, was.as_ref().filter(|_| split));
                    match twin {
                        Some(t) => {
                            kept.push(t);
                            if let Some(w) = &was {
                                want.day = w.day;
                            }
                            // T-3521: a change of weekends alone is a weekend edit, which settles only them
                            if was.as_ref().is_some_and(|w| *w != want && LineData { weekend: want.weekend, ..w.clone() } == want) {
                                ops.push(Op::Weekend { id: t, weekend: want.weekend });
                            } else if was.as_ref() != Some(&want) {
                                ops.push(Op::Line { id: t, data: Some(want) });
                            }
                        }
                        None => {
                            let id = net.spare_line_ids(made + 1)[made];
                            made += 1;
                            ops.push(Op::Line { id, data: Some(want) });
                        }
                    }
                }
                Err(_) if split => {
                    super::twin::double(&mut d);
                    d.twin = Twin::Parent { split: false };
                    ops.push(Op::Line { id: l, data: Some(d) });
                }
                Err(_) => {}
            }
        }
        for t in 0..net.line_count() as u32 {
            if net.line_ok(t) && net.is_twin(t) && !kept.contains(&t) {
                ops.push(Op::Line { id: t, data: None });
            }
        }
        ops
    }

    /// T-5003: ops rescaling any player line whose share count changed in this edit (in the edit's undo batch
    /// so undo restores the line's counts and `line_share_count` together; share rows themselves are made
    /// outside undo history by `sync_shares`).
    fn share_rescale_ops(&self) -> Vec<Op> {
        let net = &self.net;
        if !net.shares_on {
            return vec![];
        }
        let mut ops = vec![];
        for l in 0..net.line_count() as u32 {
            if !net.line_ok(l) || net.is_share(l) {
                continue;
            }
            let old_p = net.line_share_n(l);
            if old_p == 0 {
                continue;
            }
            let Some(mut d) = net.line_data(l) else { continue };
            let plan = net.share_plan(l);
            let new_p = (1 + plan.routes.len()).min(u8::MAX as usize) as u8;
            let stored_count = net.line_share_count.get(l as usize).copied().unwrap_or(0);
            if new_p != old_p {
                super::twin::rescale_shares(&mut d, old_p, new_p);
                d.twin = Twin::Parent { split: new_p > 1 };
                ops.push(Op::Line { id: l, data: Some(d) });
                ops.push(Op::LineShares { id: l, shares: new_p });
            } else if stored_count != new_p {
                ops.push(Op::LineShares { id: l, shares: new_p });
            }
        }
        ops
    }

    /// T-5003: adopt any `LTW1` `Twin::Of` slots into `Network::line_share` and initialize
    /// `line_share_count` for `Twin::Parent` lines (on load/reload when `shares_on` is enabled).
    fn adopt_twins_to_shares(&mut self) {
        let n = self.net.line_count();
        if self.net.line_share.len() < n {
            self.net.line_share.resize(n, None);
        }
        if self.net.line_share_count.len() < n {
            self.net.line_share_count.resize(n, 0);
        }
        let mut counts: std::collections::HashMap<u32, u8> = Default::default();
        for l in 0..n as u32 {
            if !self.net.line_ok(l) {
                continue;
            }
            match self.net.line_twin_of(l) {
                Twin::Of(p) => {
                    let k = counts.entry(p).or_insert(0);
                    *k += 1;
                    self.net.line_share[l as usize] = Some((p, *k));
                    self.net.line_twin[l as usize] = Twin::None;
                }
                Twin::Parent { split } if self.net.line_share_count[l as usize] == 0 => {
                    self.net.line_share_count[l as usize] = if split { 2 } else { 1 };
                }
                _ => {}
            }
        }
    }

    /// T-5003: on load/reload (outside undo history), rescale any switched player line whose share count
    /// changed and sync all derived share slots before services are built.
    fn sync_shares_on_load(&mut self) {
        if !self.net.shares_on {
            return;
        }
        let mut rescaled = false;
        for l in 0..self.net.line_count() as u32 {
            if !self.net.line_ok(l) || self.net.is_share(l) {
                continue;
            }
            let old_p = self.net.line_share_n(l);
            if old_p == 0 {
                continue;
            }
            let plan = self.net.share_plan(l);
            let new_p = (1 + plan.routes.len()).min(u8::MAX as usize) as u8;
            if new_p != old_p {
                if let Some(mut d) = self.net.line_data(l) {
                    super::twin::rescale_shares(&mut d, old_p, new_p);
                    d.twin = Twin::Parent { split: new_p > 1 };
                    if self.net.set_line(l, Some(d)).is_ok() {
                        let _ = self.net.set_line_shares(l, new_p);
                        rescaled = true;
                    }
                }
            }
        }
        if rescaled {
            let t = self.net.take_touch();
            self.net.derive(&t);
        }
        self.sync_shares(None, self.net.rates_from_save);
    }

    /// T-5003: make, update or remove derived share slots (`Network::line_share`) for every player line
    /// with the switch on, outside the undo history. Called at the end of every edit, undo, redo, load and flip.
    fn sync_shares(&mut self, out: Option<(&mut super::net::Touch, &mut super::net::Derived)>, preserve_rates: bool) {
        if !self.net.shares_on {
            return;
        }
        let has_any = self.net.line_share.iter().any(|s| s.is_some())
            || (0..self.net.line_count() as u32).any(|l| self.net.line_ok(l) && !self.net.is_share(l) && self.net.line_share_n(l) > 0);
        if !has_any {
            return;
        }
        let existing: Vec<(u32, u8, u32)> = (0..self.net.line_count() as u32)
            .filter_map(|s| {
                if !self.net.line_ok(s) {
                    return None;
                }
                let (p, k) = self.net.line_share_of(s)?;
                Some((p, k, s))
            })
            .collect();
        let mut plans: Vec<(u32, Vec<super::twin::ShareRoute>)> = vec![];
        for l in 0..self.net.line_count() as u32 {
            if !self.net.line_ok(l) || self.net.is_share(l) || self.net.line_share_n(l) == 0 {
                continue;
            }
            let plan = self.net.share_plan(l);
            if !plan.routes.is_empty() {
                plans.push((l, plan.routes));
            }
        }
        let mut kept: Vec<u32> = vec![];
        let mut changed = false;
        for (l, routes) in plans {
            let Some(d) = self.net.line_data(l) else { continue };
            let old_share_count = existing.iter().filter(|x| x.0 == l).count();
            let same_count = old_share_count == routes.len();
            for (idx, route) in routes.into_iter().enumerate() {
                let k = (idx + 1) as u8;
                let slot = existing.iter().find(|x| x.0 == l && x.1 == k).map(|x| x.2);
                let was = slot.and_then(|s| self.net.line_data(s));
                let mut want = super::twin::share_data(l, &d, route.stops, route.path, route.plats, was.as_ref().filter(|_| same_count));
                match slot {
                    Some(s) => {
                        kept.push(s);
                        if let Some(w) = &was {
                            want.day = w.day;
                        }
                        if was.as_ref().is_some_and(|w| *w != want && LineData { weekend: want.weekend, ..w.clone() } == want) {
                            if self.net.set_weekend(s, want.weekend).is_ok() {
                                changed = true;
                            }
                        } else if was.as_ref() != Some(&want) {
                            let saved_tph = self.net.line_tph[s as usize];
                            if self.net.set_line(s, Some(want)).is_ok() {
                                if preserve_rates && same_count {
                                    self.net.line_tph[s as usize] = saved_tph;
                                }
                                changed = true;
                                let back = self.net.back_to_keep(s);
                                let _ = self.net.set_back(s, back);
                            }
                        } else {
                            let back = self.net.back_to_keep(s);
                            if self.net.line_back.get(s as usize).cloned().flatten() != back {
                                let _ = self.net.set_back(s, back);
                                changed = true;
                            }
                        }
                    }
                    None => {
                        let s = self.net.alloc_line();
                        if self.net.line_share.len() <= s as usize {
                            self.net.line_share.resize(s as usize + 1, None);
                        }
                        self.net.line_share[s as usize] = Some((l, k));
                        if !self.net.stored_moves(s as usize).is_empty() {
                            self.set_moves(s as usize, vec![]);
                        }
                        if self.net.set_line(s, Some(want)).is_ok() {
                            kept.push(s);
                            changed = true;
                            let back = self.net.back_to_keep(s);
                            let _ = self.net.set_back(s, back);
                        } else {
                            self.net.line_share[s as usize] = None;
                        }
                    }
                }
            }
        }
        // Remove obsolete share slots in reverse id order so `line_free` hands back the same ids on undo
        let mut gone: Vec<u32> = existing.into_iter().map(|x| x.2).filter(|s| !kept.contains(s)).collect();
        gone.sort_unstable();
        for s in gone.into_iter().rev() {
            if !self.net.stored_moves(s as usize).is_empty() {
                self.set_moves(s as usize, vec![]);
            }
            if self.net.set_line(s, None).is_ok() {
                changed = true;
            }
        }
        if changed {
            let t2 = self.net.take_touch();
            let der2 = self.net.derive(&t2);
            self.note_lines(&t2, &der2);
            if let Some((t, der)) = out {
                merge_derived(t, der, t2, der2);
            }
        }
    }

    /// T-5003: snapshot live derived share slots before a trial, checked edit or sketch so a rollback
    /// restores them bit for bit (none when `shares_on` is off).
    fn snapshot_shares(&self) -> Option<Vec<ShareSlotSnap>> {
        if !self.net.shares_on {
            return None;
        }
        let n = &self.net;
        let z = [0.0; SLOTS];
        let mut out = vec![];
        for id in 0..n.line_count() as u32 {
            if !n.line_ok(id) {
                continue;
            }
            let Some(share) = n.line_share_of(id) else { continue };
            let Some(data) = n.line_data(id) else { continue };
            let i = id as usize;
            out.push(ShareSlotSnap {
                id,
                share,
                data,
                tph: n.line_tph.get(i).copied().unwrap_or(z),
                tph_rest: n.line_tph_rest.get(i).copied().unwrap_or(z),
                phase: n.line_phase.get(i).copied().unwrap_or(z),
                split: n.line_split.get(i).copied().unwrap_or(SPLIT_NONE),
                pace: n.line_pace.get(i).copied().unwrap_or(z),
                phase_rest: n.line_phase_rest.get(i).copied().unwrap_or(z),
                split_rest: n.line_split_rest.get(i).copied().unwrap_or(SPLIT_NONE),
                pace_rest: n.line_pace_rest.get(i).copied().unwrap_or(z),
                back: n.line_back.get(i).cloned().flatten(),
                moves: n.stored_moves(i).to_vec(),
            });
        }
        Some(out)
    }

    /// T-5003: restore derived share slots from `snapshot_shares` after rolling back a trial, refused edit or sketch.
    fn restore_shares(&mut self, snap: Option<Vec<ShareSlotSnap>>) {
        let Some(want) = snap else { return };
        if want.is_empty() && !self.net.line_share.iter().any(|s| s.is_some()) {
            return;
        }
        let want_ids: Vec<u32> = want.iter().map(|s| s.id).collect();
        let mut gone: Vec<u32> = (0..self.net.line_count() as u32)
            .filter(|&id| self.net.line_ok(id) && self.net.is_share(id) && !want_ids.contains(&id))
            .collect();
        gone.sort_unstable();
        let mut changed = false;
        for s in gone.into_iter().rev() {
            if !self.net.stored_moves(s as usize).is_empty() {
                self.set_moves(s as usize, vec![]);
            }
            if self.net.set_line(s, None).is_ok() {
                changed = true;
            }
        }
        for s in want {
            let i = s.id as usize;
            if self.net.line_share.len() <= i {
                self.net.line_share.resize(i + 1, None);
            }
            self.net.line_share[i] = Some(s.share);
            let _ = self.net.set_line(s.id, Some(s.data));
            self.net.line_tph[i] = s.tph;
            put_at(&mut self.net.line_tph_rest, i, s.tph_rest, [0.0; SLOTS]);
            put_at(&mut self.net.line_phase, i, s.phase, [0.0; SLOTS]);
            put_at(&mut self.net.line_split, i, s.split, SPLIT_NONE);
            put_at(&mut self.net.line_pace, i, s.pace, [0.0; SLOTS]);
            put_at(&mut self.net.line_phase_rest, i, s.phase_rest, [0.0; SLOTS]);
            put_at(&mut self.net.line_split_rest, i, s.split_rest, SPLIT_NONE);
            put_at(&mut self.net.line_pace_rest, i, s.pace_rest, [0.0; SLOTS]);
            let _ = self.net.set_back(s.id, s.back);
            if !s.moves.is_empty() || i < self.net.line_moves.len() {
                self.set_moves(i, s.moves);
            }
            changed = true;
        }
        if changed {
            let t2 = self.net.take_touch();
            let der2 = self.net.derive(&t2);
            self.note_lines(&t2, &der2);
        }
    }

    /// T-4547: per line a nudge moves the phase of (or whose parent's it does, for a twin), its stored moves before and as they
    /// stand once the nudge has moved their departures: a move of a departure in a slot whose phase moves by `d` has its key
    /// moved by `d` (the 7:32 stays the 7:32 the row now runs). Moves of a departure no slot of the nudge sets, and moves
    /// waiting, stay. Weekend rows follow with the weekend moves (T-4549).
    fn shift_moves(&self, set: &[super::nudge::NudgeSet]) -> Vec<(u32, Vec<Move>, Vec<Move>)> {
        let mut out: Vec<(u32, Vec<Move>, Vec<Move>)> = vec![];
        for x in set.iter().filter(|x| !x.weekend && self.net.line_ok(x.line)) {
            let Some(p) = x.phase else { continue };
            let d = (p - self.net.line_phase_of(x.line)[x.slot as usize]) as f64;
            if d.abs() < 1e-6 {
                continue;
            }
            for t in self.net.line_shares(x.line) {
                let l = t as usize;
                let i = match out.iter().position(|o| o.0 == t) {
                    Some(i) => i,
                    None => {
                        let st = self.net.stored_moves(l).to_vec();
                        if st.is_empty() {
                            continue;
                        }
                        out.push((t, st.clone(), st));
                        out.len() - 1
                    }
                };
                let Some(lat) = self.svc.lattice(&self.net, l) else { continue };
                let mut buf = vec![];
                // matched on the list as it was, so a move shifted for one slot is not tried against the next
                let was = out[i].1.clone();
                for (k, m) in was.iter().enumerate() {
                    if !matches!(m.kind, super::moves::MoveKind::Own | super::moves::MoveKind::With) {
                        continue;
                    }
                    if super::service::move_dep(&lat, m, self.svc.ref_day_row(l, m.row as usize), &mut buf).is_some_and(|dep| dep.1 == x.slot) {
                        let now = &mut out[i].2[k];
                        now.at = (now.at + d).rem_euclid(86400.0);
                    }
                }
            }
        }
        out.retain(|o| o.1 != o.2);
        out
    }

    /// T-3333, T-5003: each twin or share's departures `k / n` of a headway after its parent's, level by
    /// level, so the parallel tracks' trains take even turns (the spacing places them as separate lines,
    /// which share nothing).
    fn pin_twin_phases(&mut self) {
        let n = self.net.line_count();
        if !self.net.line_twin.iter().any(|t| matches!(t, Twin::Of(_))) && !self.net.line_share.iter().any(|s| s.is_some()) {
            return;
        }
        self.net.line_phase.resize(self.net.line_phase.len().max(n), [0.0; SLOTS]);
        for t in 0..n {
            let Some((p, k, total)) = self.net.share_slot_of(t as u32) else { continue };
            if !self.net.line_ok(t as u32) || !self.net.line_ok(p) {
                continue;
            }
            let pp = self.net.line_phase_of(p);
            let tph = self.net.line_tph[p as usize];
            let frac = (3600.0 * k as f64 / total as f64) as f32;
            self.net.line_phase[t] = std::array::from_fn(|lev| if tph[lev] > 0.0 { pp[lev] + frac / tph[lev] } else { pp[lev] });
        }
    }

    /// T-3297: the whole network to the other running side, in place (ids kept): the single track
    /// `Network::flip_reversals` names turned round, every line the flip leaves broken moved through
    /// its same stops where it can be, and everything derived again. Not undoable: the history is
    /// dropped, as what it holds was drawn for the other side. The pieces turned round, the lines
    /// moved, and the lines left broken.
    pub fn flip_right_hand(&mut self) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
        let was_broken = self.net.line_broken.clone();
        let reversed = self.net.flip_reversals();
        for &e in &reversed {
            let w = self.net.oneway_of(e);
            self.net.edge_recs[e as usize].set_way(3 - w);
        }
        // T-4770: a bundle running ways of its own turns them with the side, as the running side's turn
        for e in 0..self.net.edge_count() {
            if self.net.edge_ok(e as u32) && self.net.edge_recs[e].own_ways() {
                self.net.edge_recs[e].mirror_ways();
            }
        }
        // T-3332: a one-track station keeps its platform on its track, which now carries the other way
        for n in 0..self.net.node_count() as u32 {
            if self.net.one_side(n).is_some() {
                self.net.flip_one(n);
            }
        }
        self.net.right_hand = !self.net.right_hand;
        // T-3954: every one-way track runs the other way, so every kept return is routed again (`reload`)
        self.net.line_back.iter_mut().for_each(|b| *b = None);
        // junction capacity moves with the side: rates are settled again, not kept from the save
        self.net.rates_from_save = false;
        self.net.pace_from_save = false;
        self.reload();
        // T-4033: a double's tracks swap ways with the side, so each entry takes the track that runs its way now
        let mut rekeyed = false;
        for l in 0..self.net.line_count() as u32 {
            if self.net.shares_on && self.net.is_share(l) {
                continue;
            }
            let Some(mut d) = self.net.line_data(l).filter(|_| self.net.line_ok(l)) else { continue };
            let path: Vec<PathEntry> = d.path.iter().map(|&p| self.net.rekeyed(p).unwrap_or(p)).collect();
            if path != d.path {
                d.path = path;
                rekeyed |= self.net.set_line(l, Some(d)).is_ok();
            }
        }
        // T-4772: picks follow the entries onto their tracks
        rekeyed |= self.net.keep_plats();
        if rekeyed {
            self.net.line_back.iter_mut().for_each(|b| *b = None);
            self.reload();
        }
        self.undo.clear();
        self.redo.clear();
        let (mut ops, mut moved, mut broken) = (vec![], vec![], vec![]);
        let net = &self.net;
        for l in 0..net.line_count() as u32 {
            let li = l as usize;
            if !net.line_ok(l) || (net.shares_on && net.is_share(l)) || !net.line_broken[li] || was_broken.get(li).copied().unwrap_or(false) {
                continue;
            }
            let stops = net.line_stops(l);
            let once = net.line_runs_once(l);
            let rules = net.line_rules(l);
            let path = net.route_hops(stops, rules).ok().filter(|p| once || net.back_path_of(stops, p, rules).is_some());
            match (path, net.line_data(l)) {
                (Some(path), Some(mut d)) => {
                    d.path = path;
                    ops.push(Op::Line { id: l, data: Some(d) });
                    moved.push(l);
                }
                _ => broken.push(l),
            }
        }
        if !ops.is_empty() {
            if self.apply_and_derive(Op::Batch(ops)).is_ok() {
                self.reload();
            } else {
                broken.append(&mut moved);
            }
            self.undo.clear();
            self.redo.clear();
        }
        // T-3333, T-5003: lines on parallel tracks follow the flip, as after any edit
        if self.net.shares_on {
            let has_shares = self.net.line_share.iter().any(|s| s.is_some())
                || (0..self.net.line_count() as u32).any(|l| self.net.line_ok(l) && !self.net.is_share(l) && self.net.line_share_n(l) > 0);
            if has_shares {
                self.reload();
                self.undo.clear();
                self.redo.clear();
            }
        } else {
            let tw = self.twin_ops();
            if !tw.is_empty() && self.apply_and_derive(Op::Batch(tw)).is_ok() {
                self.reload();
                self.undo.clear();
                self.redo.clear();
            }
        }
        (reversed, moved, broken)
    }

    /// T-3137: ops moving each rail line on track whose way the edit changed (`der.ways`) that it
    /// left broken (`broken`: as they were before) onto a path through its same stops that runs every
    /// track's way, as `TrackApi::set_edge_oneway` does; one with no such path stays broken.
    /// T-3541: so too a line that turned back at a track end the edit built on past (no longer a
    /// track end, T-3595: a station there or not), never with more turns back than it had.
    fn way_reroutes(&self, der: &super::net::Derived, broken: &[bool]) -> Vec<Op> {
        let net = &self.net;
        let mut lines: Vec<u32> = der.ways.iter().flat_map(|&e| net.lines_on_edge(e).iter().copied()).collect();
        if !der.ways.is_empty() {
            lines.extend(net.back_watch(&der.edges));
        }
        let turned: Vec<u32> = (0..net.line_count() as u32)
            .filter(|&l| net.line_ok(l) && net.line_broken[l as usize] && {
                let path = net.line_path(l);
                net.path_reversals(path).into_iter().any(|k| {
                    let n = net.path_nodes(path[k]).0;
                    // T-3595: a station there too, when the line does not stop at it
                    der.nodes.contains(&n) && !net.line_stops(l).contains(&n) && !net.turn_end(n)
                })
            })
            .collect();
        lines.extend(&turned);
        lines.sort_unstable();
        lines.dedup();
        let mut ops = vec![];
        for l in lines {
            let li = l as usize;
            if !net.line_ok(l) || (net.shares_on && net.is_share(l)) || !net.line_broken[li] || broken.get(li).copied().unwrap_or(false) || net.is_bus(l) || net.is_ferry(l) || !net.line_path(l).iter().all(|&p| net.edge_ok(path_edge(p))) {
                continue;
            }
            let stops = net.line_stops(l);
            let once = net.line_runs_once(l);
            let turns = net.path_reversals(net.line_path(l)).len();
            let rules = net.line_rules(l);
            let Some(path) = net.route_hops(stops, rules).ok().filter(|p| (once || net.back_path_of(stops, p, rules).is_some()) && (!turned.contains(&l) || net.path_reversals(p).len() <= turns)) else { continue };
            if let Some(mut d) = net.line_data(l).filter(|d| d.path != path) {
                d.path = path;
                ops.push(Op::Line { id: l, data: Some(d) });
            }
        }
        ops
    }

    /// Problems on what an edit touched: its edges, their nodes and stations, their crossings,
    /// and lines it set. A line whose path runs over removed track is left broken, not refused
    /// (removing a station it stopped at with that track, T-859).
    fn check(&self, t: &super::net::Touch, der: &super::net::Derived) -> Vec<Issue> {
        let alive: Vec<u32> = der.edges.iter().copied().filter(|&e| self.net.edge_ok(e)).collect();
        let mut issues = self.net.validate(&alive, &der.nodes, &[]);
        let mut lines = t.lines.clone();
        // T-3332: a one-track station set or turned round is checked against the lines stopping there
        if t.stations.iter().any(|&n| self.net.one_track(n)) {
            lines.extend((0..self.net.line_count() as u32).filter(|&l| self.net.line_ok(l) && self.net.line_stops(l).iter().any(|&s| self.net.one_track(s) && t.stations.contains(&s))));
            lines.sort_unstable();
            lines.dedup();
        }
        for l in lines {
            // T-3911: an edit of a rail line with a port among its stops is refused; loading such a save
            // (`derive`) keeps the line as it is
            if self.net.line_ok(l) && !self.net.is_bus(l) && !self.net.is_ferry(l) &&self.net.line_stops(l).iter().any(|&s| self.net.is_port(s)) {
                issues.push(Issue::PortStop { line: l });
            } else if self.net.line_ok(l) && self.net.line_path(l).iter().all(|&p| self.net.edge_ok(path_edge(p))) {
                if let Err(i) = self.net.check_line(l) {
                    issues.push(i);
                }
            }
        }
        // T-4864: moving a station must not stretch an existing passage past PASSAGE_MAX_M.
        if !self.net.links.is_empty() && (!t.nodes.is_empty() || !der.nodes.is_empty() || !t.stations.is_empty()) {
            let moved = |n: u32| t.nodes.contains(&n) || der.nodes.contains(&n) || t.stations.contains(&n);
            for [a, b] in self.net.links_live() {
                if (moved(a) || moved(b)) && self.net.passage_m(a, b) > super::upgrades::PASSAGE_MAX_M + 1e-6 {
                    issues.push(Issue::PassageTooLong { a, b });
                }
            }
        }
        issues
    }

    /// Apply without deriving or validating; returns the inverse. A failing batch is rolled back.
    fn apply_raw(&mut self, op: Op) -> Result<Op, Issue> {
        let n = &mut self.net;
        Ok(match op {
            Op::Node { id, data } => Op::Node { id, data: n.set_node(id, data)? },
            Op::Edge { id, data } => {
                // T-5170: prune stored spread pushes referencing a deleted edge or removed track key (so reused IDs
                // never inherit stale pushes, and undo restores them cleanly).
                let pruned: Vec<(u32, Vec<super::net::Push>, Vec<super::net::Push>)> = match &data {
                    None => n
                        .stations
                        .iter()
                        .flatten()
                        .filter_map(|st| {
                            if !st.spread.iter().any(|p| p.piece == id) {
                                return None;
                            }
                            let &leader = st.nodes.first()?;
                            let next: Vec<_> = st.spread.iter().copied().filter(|p| p.piece != id).collect();
                            Some((leader, st.spread.clone(), next))
                        })
                        .collect(),
                    Some(d) => n
                        .stations
                        .iter()
                        .flatten()
                        .filter_map(|st| {
                            if !st.spread.iter().any(|p| p.piece == id && d.tracks.slot_of(p.key).is_none()) {
                                return None;
                            }
                            let &leader = st.nodes.first()?;
                            let next: Vec<_> = st
                                .spread
                                .iter()
                                .copied()
                                .filter(|p| p.piece != id || d.tracks.slot_of(p.key).is_some())
                                .collect();
                            Some((leader, st.spread.clone(), next))
                        })
                        .collect(),
                };
                let old = n.set_edge(id, data)?;
                if pruned.is_empty() {
                    Op::Edge { id, data: old }
                } else {
                    let mut back = vec![Op::Edge { id, data: old }];
                    for (leader, was, next) in pruned {
                        n.set_station_spread(leader, next);
                        back.push(Op::Spread { node: leader, pushes: was });
                    }
                    Op::Batch(back)
                }
            }
            Op::Station { node, data } => {
                let gone = data.is_none();
                // T-5170: if this op frees `node`'s station (removed, or leaving a 1-node station to join another),
                // capture its stored spread so undo restores it after recreating the station.
                let leaving_last = n.station(node).is_some_and(|st| {
                    st.nodes.len() == 1
                        && match &data {
                            None => true,
                            Some(d) => d.platform == 0 || d.id.is_some_and(|s| Some(s) != n.station_of(node)),
                        }
                });
                let was_spread = if leaving_last { n.stored_spread(node).to_vec() } else { vec![] };
                // T-4043: a node joining another station sets that station's fields, so the undo puts them back
                let joined = match &data {
                    Some(StationData { id: Some(s), .. }) if n.station_of(node) != Some(*s) => n.station_nodes(*s).first().and_then(|&m| Some((m, n.station_data(m)?))),
                    _ => None,
                };
                let inv = Op::Station { node, data: n.set_station(node, data)? };
                let inv = match joined {
                    Some((m, d)) => Op::Batch(vec![inv, Op::Station { node: m, data: Some(d) }]),
                    None => inv,
                };
                // T-4048: a station removed takes its links and separated pairs with it
                let (links, apart) = if gone { n.take_pairs(node) } else { (vec![], vec![]) };
                // T-4080, T-4083: the kept stops connected to it lose the connection, as passages, so a station later
                // made on the same node id is not connected; one left with no name and no connection that holds goes
                let cut: Vec<u32> = if gone {
                    n.keep_ids().filter(|&k| n.keep(k).unwrap().links.contains(&super::bus::keep::KeepLink::Station(node))).collect()
                } else {
                    vec![]
                };
                if links.is_empty() && apart.is_empty() && cut.is_empty() && was_spread.is_empty() {
                    inv
                } else {
                    let mut back = vec![inv];
                    if !was_spread.is_empty() {
                        back.push(Op::Spread { node, pushes: was_spread });
                    }
                    back.extend(links.into_iter().map(|pair| Op::Link { pair, on: true }));
                    back.extend(apart.into_iter().map(|pair| Op::Apart { pair, on: true }));
                    for k in cut {
                        let mut p = n.keep(k).unwrap().clone();
                        p.links.retain(|&l| l != super::bus::keep::KeepLink::Station(node));
                        let bare = p.name.trim().is_empty() && n.keep_links(k).is_empty();
                        back.push(Op::Keep { id: k, data: n.set_keep(k, (!bare).then_some(p))? });
                    }
                    Op::Batch(back)
                }
            }
            Op::Link { pair, on } => Op::Link { pair, on: n.set_pair(false, pair, on) },
            Op::Apart { pair, on } => Op::Apart { pair, on: n.set_pair(true, pair, on) },
            Op::Conns { node, conns } => {
                if !n.node_ok(node) {
                    return Err(Issue::NoSuchNode { node });
                }
                Op::Conns { node, conns: n.set_conns(node, conns) }
            }
            Op::Line { id, data } => {
                let gone = data.is_none();
                // T-3954: a return run the line kept goes back with it
                let kept = self.net.line_back.get(id as usize).cloned().flatten();
                // T-4547: a line removed takes its moved trains with it, one turned round (its first and last stops swapped)
                // keeps each in the other direction; the undo gives them back
                let was_moves = self.net.stored_moves(id as usize);
                let reversed = !gone && {
                    let new = data.as_ref().map_or(&[][..], |d| &d.stops[..]);
                    let old = if self.net.line_ok(id) { self.net.line_stops(id) } else { &[] };
                    old.len() >= 2 && old.iter().eq(new.iter().rev())
                };
                let new_moves: Option<Vec<Move>> = if was_moves.is_empty() {
                    None
                } else if gone {
                    Some(vec![])
                } else {
                    reversed.then(|| was_moves.iter().map(|m| Move { run: 1 - m.run.min(1), ..*m }).collect())
                };
                // T-5116: preserve an Exact daily timetable across deletion (undo restores it) and swap
                // directions when a two-way line's stops are reversed
                let was_daily = self.net.daily_of(id as usize).cloned();
                // T-5003: preserve stored share count across line deletion so undo restores it
                let was_shares = if gone { self.net.line_share_count.get(id as usize).copied().unwrap_or(0) } else { 0 };
                let swapped_daily = if reversed {
                    was_daily.as_ref().filter(|_| !data.as_ref().is_some_and(|d| d.one_way)).map(|d| {
                        let mut next = (**d).clone();
                        next.deps.swap(0, 1);
                        if let Some(w) = &mut next.weekend {
                            w.swap(0, 1);
                        }
                        std::rc::Rc::new(next)
                    })
                } else {
                    None
                };
                let old = self.net.set_line(id, data)?;
                let inv = if kept.is_some() && self.net.line_back.get(id as usize).cloned().flatten() != kept {
                    Op::Batch(vec![Op::Line { id, data: old }, Op::Back { id, back: kept }])
                } else {
                    Op::Line { id, data: old }
                };
                // T-3742: a line removed holds none of its rows; its undo holds them again
                let held = if gone { super::nudge::release(&mut self.net, id) } else { vec![] };
                let mut back = vec![inv];
                if !held.is_empty() {
                    back.push(Op::Nudge(held));
                }
                if let Some(list) = new_moves {
                    self.set_moves(id as usize, list);
                    back.push(Op::MoveTrain { line: id, moves: was_moves.to_vec() });
                }
                if gone {
                    if let Some(daily) = was_daily {
                        back.push(Op::DailySchedule { id, daily: Some(daily) });
                    }
                    if was_shares > 0 {
                        back.push(Op::LineShares { id, shares: was_shares });
                    }
                } else if let Some(next) = swapped_daily {
                    let prev = self.net.set_daily(id as usize, Some(next));
                    back.push(Op::DailySchedule { id, daily: prev });
                }
                if back.len() == 1 { back.pop().unwrap() } else { Op::Batch(back) }
            }
            Op::Nudge(set) => {
                // T-4547: the moves of the lines whose phase this sets (and their twins') go with their trains
                let shifted = self.shift_moves(&set);
                let inv = super::nudge::apply(&mut self.net, set)?;
                if shifted.is_empty() {
                    inv
                } else {
                    let mut back = vec![inv];
                    for (line, was, now) in shifted {
                        self.set_moves(line as usize, now);
                        back.push(Op::MoveTrain { line, moves: was });
                    }
                    Op::Batch(back)
                }
            }
            Op::MoveTrain { line, moves } => {
                if !self.net.line_ok(line) {
                    return Err(Issue::NoSuchLine { line });
                }
                let was = self.net.stored_moves(line as usize).to_vec();
                self.set_moves(line as usize, moves);
                Op::MoveTrain { line, moves: was }
            }
            Op::Back { id, back } => Op::Back { id, back: n.set_back(id, back)? },
            Op::AutoSpace { id, on } => {
                if !n.line_ok(id) {
                    return Err(Issue::NoSuchLine { line: id });
                }
                Op::AutoSpace { id, on: n.set_autospace(id as usize, on) }
            }
            Op::DailySchedule { id, daily } => {
                if !n.line_ok(id) {
                    return Err(Issue::NoSuchLine { line: id });
                }
                Op::DailySchedule { id, daily: n.set_daily(id as usize, daily) }
            }
            Op::LineShares { id, shares } => Op::LineShares { id, shares: n.set_line_shares(id, shares)? },
            Op::MovePlan(plan) => Op::MovePlan(std::mem::replace(&mut n.move_plan, plan)),
            Op::Spread { node, pushes } => Op::Spread { node, pushes: n.set_station_spread(node, pushes) },
            Op::JoinSpread { target, parts } => {
                let mut changes: Vec<(u32, Vec<super::net::Push>, Vec<super::net::Push>)> = vec![];
                for st in n.stations.iter().flatten() {
                    if !st.spread.iter().any(|p| parts.iter().any(|x| x.0 == p.piece)) {
                        continue;
                    }
                    let Some(&leader) = st.nodes.first() else { continue };
                    let mut next: Vec<super::net::Push> = Vec::with_capacity(st.spread.len());
                    for &p in &st.spread {
                        let Some((_, flip, len_q, off, key_map)) = parts.iter().find(|x| x.0 == p.piece) else {
                            next.push(p);
                            continue;
                        };
                        let key = key_map.iter().find(|&&(ok, _)| ok == p.key).map_or(p.key, |&(_, nk)| nk);
                        let np = if !*flip {
                            super::net::Push { piece: target, key, s: [*off + p.s[0], *off + p.s[1]], d: p.d, l: p.l, v: p.v }
                        } else {
                            super::net::Push {
                                piece: target,
                                key,
                                s: [*off + (*len_q - p.s[1]), *off + (*len_q - p.s[0])],
                                d: -p.d,
                                l: [p.l[1], p.l[0]],
                                v: [p.v[1], p.v[0]],
                            }
                        };
                        let dup = next.iter().any(|q| {
                            q.piece == np.piece
                                && q.key == np.key
                                && (q.s[0] - np.s[0]).abs() < 0.5
                                && (q.s[1] - np.s[1]).abs() < 0.5
                                && (q.d - np.d).abs() < 1e-3
                                && (q.l[0] - np.l[0]).abs() < 0.5
                                && (q.l[1] - np.l[1]).abs() < 0.5
                        });
                        if !dup {
                            // Merge adjacent zero-S halves across a dissolved loose-end joint into one continuous push.
                            if let Some(q) = next.iter_mut().find(|q| {
                                q.piece == np.piece
                                    && q.key == np.key
                                    && (q.d - np.d).abs() < 1e-3
                                    && (((q.s[1] - np.s[0]).abs() < 0.5 && q.l[1] == 0.0 && np.l[0] == 0.0)
                                        || ((np.s[1] - q.s[0]).abs() < 0.5 && np.l[1] == 0.0 && q.l[0] == 0.0))
                            }) {
                                if (q.s[1] - np.s[0]).abs() < 0.5 {
                                    q.s[1] = np.s[1];
                                    q.l[1] = np.l[1];
                                    q.v[1] = np.v[1];
                                } else {
                                    q.s[0] = np.s[0];
                                    q.l[0] = np.l[0];
                                    q.v[0] = np.v[0];
                                }
                            } else {
                                next.push(np);
                            }
                        }
                    }
                    if next != st.spread {
                        changes.push((leader, st.spread.clone(), next));
                    }
                }
                let mut back = Vec::with_capacity(changes.len());
                for (leader, was, next) in changes {
                    n.set_station_spread(leader, next);
                    back.push(Op::Spread { node: leader, pushes: was });
                }
                Op::Batch(back)
            }
            Op::Keep { id, data } => Op::Keep { id, data: n.set_keep(id, data)? },
            Op::TrainCounts { id, trains, tph } => {
                let old = n.line_data(id).ok_or(Issue::NoSuchLine { line: id })?;
                n.set_tph(id, tph)?;
                n.line_trains[id as usize] = trains;
                n.line_auto[id as usize] = old.auto.filter(|_| trains.is_some());
                Op::TrainCounts { id, trains: old.trains, tph: old.tph }
            },
            Op::AutoTrains { id, auto, trains } => {
                let (old_auto, old_trains) = n.set_auto(id, auto, trains)?;
                Op::AutoTrains { id, auto: old_auto, trains: old_trains }
            },
            Op::Weekend { id, weekend } => Op::Weekend { id, weekend: n.set_weekend(id, weekend)? },
            Op::Rows { line, rows } => Op::Rows { line, rows: n.set_rows(line, rows)? },
            Op::Extra { id, x } => Op::Extra { id, x: n.set_extra(id, x)? },
            Op::Hours { line, cuts } => Op::Hours { line, cuts: n.set_hours(line, cuts)? },
            Op::Split { edge, s, node, new_edge } => {
                if n.node_ok(node) {
                    return Err(Issue::NoSuchNode { node });
                }
                if n.edge_ok(new_edge) {
                    return Err(Issue::NoSuchEdge { edge: new_edge });
                }
                let (nd, mut first, mut second) = n.split_plan(edge, s)?;
                first.b = node;
                second.a = node;
                // T-4037: the anchors on the piece by their records (a batch's ops before this one are not derived)
                let anchors = n.anchors_by_record(edge);
                let has_spread = n.stations.iter().flatten().any(|st| st.spread.iter().any(|p| p.piece == edge));
                // where the split falls on the piece (its geometry does not change; lengths are derived later)
                // (from the pieces as the vertices fit them: after an earlier op of the batch on this piece, such as a join
                // or an earlier split in the same batch, the stored pieces are the old ones or empty)
                let len1 = if anchors.is_empty() && !has_spread && !n.edge_pieces(edge).is_empty() {
                    n.project(edge, nd.x, nd.y).0
                } else {
                    n.project_fitted(edge, nd.x, nd.y).0
                };
                let inv = self.apply_raw(Op::Batch(vec![Op::Node { id: node, data: Some(nd) }, Op::Edge { id: edge, data: Some(first) }, Op::Edge { id: new_edge, data: Some(second) }]))?;
                let n = &self.net;
                // those past where it fell (a split snaps its place) go to the second half, and a path's parts
                // follow: the c-th part, cut by the split, is the first half's last and the second's first
                let c = anchors.iter().filter(|a| a.1 < len1).count() as u32;
                let mut ops = vec![];
                for &(m, mid) in anchors.iter().filter(|a| a.1 >= len1) {
                    let Some(mut d) = n.station_data(m) else { continue };
                    for a in d.at.all_mut() {
                        if let PlatformAt::On { piece, mid: x, .. } = a {
                            (*piece, *x) = (new_edge, mid - len1);
                        }
                    }
                    ops.push(Op::Station { node: m, data: Some(d) });
                }
                // T-5170: carry stored spread pushes across the split onto the first and/or second half without re-deriving
                if has_spread {
                    for st in n.stations.iter().flatten() {
                        if !st.spread.iter().any(|p| p.piece == edge) {
                            continue;
                        }
                        let Some(&leader) = st.nodes.first() else { continue };
                        let mut next = Vec::with_capacity(st.spread.len() + 2);
                        for &p in &st.spread {
                            if p.piece != edge {
                                next.push(p);
                                continue;
                            }
                            let (lo, hi) = (p.s[0] - p.l[0], p.s[1] + p.l[1]);
                            if lo < len1 - 1e-6 && hi > 1e-6 {
                                next.push(p);
                            }
                            if hi > len1 + 1e-6 {
                                next.push(super::net::Push { piece: new_edge, s: [p.s[0] - len1, p.s[1] - len1], ..p });
                            }
                        }
                        ops.push(Op::Spread { node: leader, pushes: next });
                    }
                }
                for l in lines_using(n, edge) {
                    let mut d = n.line_data(l).unwrap();
                    let mut path = Vec::with_capacity(d.path.len() + 1);
                    for &p in &d.path {
                        let j = path_part(p);
                        if path_edge(p) != edge || j < c {
                            path.push(p);
                        } else if j > c {
                            path.push(with_part(with_piece(p, new_edge), j - c));
                        } else {
                            // both halves keep the piece's records, so the track keeps its key
                            let second = with_part(with_piece(p, new_edge), 0);
                            path.extend(if path_dir(p) == 0 { [p, second] } else { [second, p] });
                        }
                    }
                    d.path = path;
                    // T-4929: and its waypoints past where it fell go to the second half
                    for v in d.vias.iter_mut().filter(|v| v.piece == edge && v.s as f64 >= len1) {
                        (v.piece, v.s) = (new_edge, v.s - len1 as f32);
                    }
                    ops.push(Op::Line { id: l, data: Some(d) });
                }
                match self.apply_raw(Op::Batch(ops)) {
                    Ok(inv2) => Op::Batch(vec![inv2, inv]),
                    Err(e) => {
                        let _ = self.apply_raw(inv);
                        return Err(e);
                    }
                }
            }
            Op::DeleteEdge { id } => {
                if !n.edge_ok(id) {
                    return Err(Issue::NoSuchEdge { edge: id });
                }
                let users = lines_using(n, id);
                // a reroute never adds a reversal the player did not choose (T-797)
                let turns: Vec<usize> = users.iter().map(|&l| n.turn_count(n.line_stops(l), n.line_path(l))).collect();
                let pruned: Vec<(u32, Vec<super::net::Push>, Vec<super::net::Push>)> = n
                    .stations
                    .iter()
                    .flatten()
                    .filter_map(|st| {
                        if !st.spread.iter().any(|p| p.piece == id) {
                            return None;
                        }
                        let &leader = st.nodes.first()?;
                        let next: Vec<_> = st.spread.iter().copied().filter(|p| p.piece != id).collect();
                        Some((leader, st.spread.clone(), next))
                    })
                    .collect();
                let mut inv = vec![Op::Edge { id, data: n.set_edge(id, None)? }];
                for (leader, _, next) in &pruned {
                    self.net.set_station_spread(*leader, next.clone());
                }
                for (l, turns) in users.into_iter().zip(turns) {
                    let mut d = self.net.line_data(l).unwrap();
                    if let Some(path) = self.net.route(&d.stops, d.rules(self.net.rule_line(l))).filter(|p| self.net.turn_count(&d.stops, p) <= turns && self.net.route_runs(l, &d.stops, p)) {
                        d.path = path;
                        // T-3954: the kept return the new path clears goes back after the line (`inv` is reversed)
                        if let Some(kept) = self.net.line_back[l as usize].clone() {
                            inv.push(Op::Back { id: l, back: Some(kept) });
                        }
                        let old = self.net.set_line(l, Some(d))?;
                        inv.push(Op::Line { id: l, data: old });
                    }
                }
                inv.reverse();
                for (leader, was, _) in pruned {
                    inv.push(Op::Spread { node: leader, pushes: was });
                }
                Op::Batch(inv)
            }
            Op::Batch(ops) => {
                let mut inv = Vec::with_capacity(ops.len());
                for o in ops {
                    match self.apply_raw(o) {
                        Ok(i) => inv.push(i),
                        Err(e) => {
                            for i in inv.into_iter().rev() {
                                let _ = self.apply_raw(i);
                            }
                            return Err(e);
                        }
                    }
                }
                inv.reverse();
                Op::Batch(inv)
            }
        })
    }

    /// Cost and validity of an alignment not yet built (the drawing tool's preview runs the same
    /// code): the fitted geometry, its track cost (water included) and its geometry problems.
    pub fn preview(&self, vertices: &[super::geom::Pi], tracks: u8, kind: super::params::TrackKind) -> (super::geom::Fit, f64, bool) {
        let f = self.net.fit(vertices);
        let mut wet = vec![];
        super::cost::water_spans(f.len, |s| { let (x, y, _) = super::geom::pos_at(&f.pieces, s); (x, y) }, self.net.water_mask.as_ref(), &mut wet);
        let ground = self.ground_of(&f);
        let c = super::cost::track_cost_t(f.len, &f.vert, &wet, &ground, tracks, kind);
        let ground_wet = wet.iter().any(|w| {
            let mut s = w[0];
            while s <= w[1] {
                if super::geom::low_over_water(&f.vert, s) {
                    return true;
                }
                s += WATER_STEP / 2.0;
            }
            false
        });
        let ok = f.issues.is_empty() && !ground_wet;
        (f, c, ok)
    }

    /// The terrain spans of a fitted alignment (T-1270, `cost::terrain_spans`).
    pub fn ground_of(&self, f: &super::geom::Fit) -> Vec<[f64; 3]> {
        let mut ground = vec![];
        let frame = self.net.frame();
        super::cost::terrain_spans(f.len, |s| { let (x, y, _) = super::geom::pos_at(&f.pieces, s); frame.to_lonlat(x, y) }, &self.net.terrain, &mut ground);
        ground
    }

    /// The roads a fitted alignment crosses at ground level, weighted, and their price, US$M (T-1929).
    pub fn road_charge_of(&self, f: &super::geom::Fit, kind: TrackKind) -> (f64, f64) {
        if !kind.spec().road_crossings {
            return (0.0, 0.0);
        }
        let mut cross = vec![];
        let frame = self.net.frame();
        super::roads::crossings(f.len, |s| { let (x, y, _) = super::geom::pos_at(&f.pieces, s); frame.to_lonlat(x, y) }, &self.net.roads, &mut cross);
        super::roads::charge(&f.vert, &cross)
    }

    /// Metres of a fitted alignment for the track tool's tag: in each terrain class where the class
    /// is charged (T-1270: off water, at elevation -1 and above), then over water at any level
    /// (T-1887).
    pub fn ground_metres(&self, f: &super::geom::Fit) -> [f64; 5] {
        let mut out = [0.0; 5];
        let ground = self.ground_of(f);
        let mut wet = vec![];
        super::cost::water_spans(f.len, |s| { let (x, y, _) = super::geom::pos_at(&f.pieces, s); (x, y) }, self.net.water_mask.as_ref(), &mut wet);
        if ground.is_empty() && wet.is_empty() {
            return out;
        }
        super::cost::track_cost_parts_t(f.len, &f.vert, &wet, &ground, 2, super::params::TrackKind::Regular, |level, w, _, class, m, _| {
            if w {
                out[4] += m;
            } else if level > Lv::of(TERRAIN_MIN_LEVEL - 1) {
                out[class.min(3) as usize] += m;
            }
        });
        out
    }

    /// Resources at or above 75% for a level (what T-031 marks on the map).
    pub fn busy(&self, level: usize) -> Vec<(usize, ResKind, f64, f64)> {
        let c = &self.svc.cap;
        (0..c.res.len()).filter(|&r| c.rho[r][level] >= 0.75).map(|r| (r, c.res[r].kind, c.rho[r][level], c.delay[r][level])).collect()
    }
}

/// Two problems are the same one, ignoring where exactly a moved crossing now is.
/// What a second batch inside one edit touched and derived, put with the first's.
fn merge_derived(t: &mut super::net::Touch, der: &mut super::net::Derived, t2: super::net::Touch, der2: super::net::Derived) {
    // (a piece only cut again in one batch but changed in the other is changed)
    let changed = |d: &super::net::Derived| -> Vec<u32> {
        let mut v: Vec<u32> = d.edges.iter().copied().filter(|e| d.recut_only.binary_search(e).is_err()).collect();
        v.sort_unstable();
        v
    };
    let (c1, c2) = (changed(der), changed(&der2));
    let mut recut: Vec<u32> = der.recut_only.iter().chain(&der2.recut_only).copied().filter(|e| c1.binary_search(e).is_err() && c2.binary_search(e).is_err()).collect();
    recut.sort_unstable();
    recut.dedup();
    der.recut_only = recut;
    for (v, w) in [(&mut t.nodes, t2.nodes), (&mut t.edges, t2.edges), (&mut t.stations, t2.stations), (&mut t.lines, t2.lines), (&mut t.schedules, t2.schedules), (&mut t.weekend, t2.weekend), (&mut t.backs, t2.backs), (&mut t.spread_edges, t2.spread_edges), (&mut der.edges, der2.edges), (&mut der.nodes, der2.nodes), (&mut der.ways, der2.ways), (&mut der.moved, der2.moved)] {
        v.extend(w);
        v.sort_unstable();
        v.dedup();
    }
    t.paths_changed |= t2.paths_changed;
    t.busways |= t2.busways;
    t.keeps.extend(t2.keeps);
    t.station_places.extend(t2.station_places);
    t.bus_routes.extend(t2.bus_routes);
    der.crossings.extend(der2.crossings);
}

/// T-5170: pre-edit classification of which stations in an `Op` had platform edits vs pure track/join-carry ops.
#[derive(Default)]
struct SpreadPlan {
    laid_validate: Vec<u32>,
    planned_validate: Vec<u32>,
    /// Existing stations with held `face_plan` near edited stations whose pre-edit planned spread was valid;
    /// re-validated after the edit so Construct won't later fail with `NoRoomToSpread`.
    planned_neighbors: Vec<u32>,
    resized_edges: Vec<u32>,
    /// Surviving stop nodes of a multi-node station that lost a stop node (full recompute).
    surviving_nodes: Vec<u32>,
    /// Former coordinated cluster partners `(partner_spread_node, old_cluster_pieces)` when a cluster member is
    /// deleted or platform-edited (refreshed on `old_cluster_pieces` + partner's own pieces, not newly drawn lanes).
    old_partners: Vec<(u32, Vec<u32>)>,
    /// Already-spread neighboring stations whose stored S-curve was shortened, seamed, or span-extended by a
    /// deleted or platform-edited station (refreshed S-lengths only, never grabbing newly drawn lanes).
    s_refresh: Vec<u32>,
}

fn plan_spread_edits(net: &Network, op: &Op) -> SpreadPlan {
    use super::net::{face_blueprint, face_plan, MovePlan, PlatformsAt, StationId, FACE_SIDES};
    let mut final_stations: std::collections::BTreeMap<u32, Option<StationData>> = Default::default();
    let mut new_node_pos: std::collections::HashMap<u32, (f64, f64)> = Default::default();
    let mut has_edge_delete = false;
    let mut has_geom = false;
    let mut next_mp: Option<&MovePlan> = None;
    let mut resized_edges: Vec<u32> = vec![];
    #[allow(clippy::too_many_arguments)]
    fn walk<'a>(
        net: &Network,
        op: &'a Op,
        final_stations: &mut std::collections::BTreeMap<u32, Option<StationData>>,
        new_node_pos: &mut std::collections::HashMap<u32, (f64, f64)>,
        has_edge_delete: &mut bool,
        has_geom: &mut bool,
        next_mp: &mut Option<&'a MovePlan>,
        resized_edges: &mut Vec<u32>,
    ) {
        match op {
            Op::Batch(v) => v.iter().for_each(|o| walk(net, o, final_stations, new_node_pos, has_edge_delete, has_geom, next_mp, resized_edges)),
            Op::Node { id, data } => {
                *has_geom = true;
                if let Some(d) = data {
                    new_node_pos.insert(*id, (d.x, d.y));
                }
            }
            Op::Edge { id, data } => {
                *has_geom = true;
                match data {
                    None => *has_edge_delete = true,
                    Some(d) => {
                        if net.edge_ok(*id) && d.tracks.n() != net.edge_recs[*id as usize].n() {
                            resized_edges.push(*id);
                        }
                    }
                }
            }
            Op::DeleteEdge { .. } => {
                *has_geom = true;
                *has_edge_delete = true;
            }
            Op::Station { node, data } => {
                *has_geom = true;
                final_stations.insert(*node, data.clone());
            }
            Op::MovePlan(p) => *next_mp = Some(p),
            _ => {}
        }
    }
    walk(net, op, &mut final_stations, &mut new_node_pos, &mut has_edge_delete, &mut has_geom, &mut next_mp, &mut resized_edges);
    resized_edges.sort_unstable();
    resized_edges.dedup();
    let has_move_plan_apply = has_geom && next_mp.is_some() && !net.move_plan.is_empty();

    let mut plan = SpreadPlan { resized_edges, ..Default::default() };

    if has_move_plan_apply {
        if let Some(next) = next_mp {
            for &e in net.move_plan.edges.keys() {
                if !next.edges.contains_key(&e) && net.edge_ok(e) {
                    for m in net.anchors_on(e) {
                        plan.laid_validate.push(m);
                    }
                }
            }
            for &m in net.move_plan.anchors.keys() {
                if !next.anchors.contains_key(&m) && net.node_ok(m) {
                    plan.laid_validate.push(m);
                }
            }
        }
    }

    let laid_sig = |at: &PlatformsAt| -> Vec<(u8, u32, u8, i64, u16)> {
        at.all()
            .filter_map(|p| match *p {
                PlatformAt::Slot(s) => Some((0, 0, s, 0, 0)),
                PlatformAt::On { piece, key, mid, face } if !face_blueprint(face) => {
                    Some((1, piece, key, (mid * 1000.0).round() as i64, face & FACE_SIDES))
                }
                PlatformAt::On { .. } => None,
            })
            .collect()
    };
    let planned_sig = |at: &PlatformsAt| -> Vec<(u8, u32, u8, i64, u16, bool)> {
        at.all()
            .map(|p| match *p {
                PlatformAt::Slot(s) => (0, 0, s, 0, 0, false),
                PlatformAt::On { piece, key, mid, face } => {
                    (1, piece, key, (mid * 1000.0).round() as i64, face_plan(face), face_blueprint(face))
                }
            })
            .collect()
    };
    let face_sides_only = |at: &PlatformsAt| -> Vec<(u16, u16, bool)> {
        at.all()
            .map(|p| match *p {
                PlatformAt::Slot(_) => (0, 0, false),
                PlatformAt::On { face, .. } => (face & FACE_SIDES, face_plan(face), face_blueprint(face)),
            })
            .collect()
    };
    let record_neighbors = |plan: &mut SpreadPlan, node: u32, old_sid: Option<StationId>, lost_node: bool| {
        if lost_node {
            if let Some(sid) = old_sid {
                for &m in net.station_nodes(sid) {
                    if m != node {
                        plan.surviving_nodes.push(m);
                    }
                }
            }
        }
        let sn = net.spread_node(node);
        let mut group_members: Vec<u32> = vec![sn];
        if net.station_faced(node) {
            let (owner, members) = net.stored_spread_group(sn);
            if members.len() > 1 {
                let mut old_cluster_pieces: Vec<u32> = net.live_stored_spread(owner).iter().map(|p| p.piece).collect();
                for &m in &members {
                    let nodes: Vec<u32> = match net.station_of(m) {
                        Some(s) => net.station_nodes(s).to_vec(),
                        None => vec![m],
                    };
                    for mn in nodes {
                        for (_, p) in net.node_platforms(mn) {
                            if let Some(PlatformAt::On { piece, .. }) = p.at() {
                                if net.edge_ok(piece) {
                                    old_cluster_pieces.push(piece);
                                }
                            }
                        }
                    }
                }
                old_cluster_pieces.sort_unstable();
                old_cluster_pieces.dedup();
                for &m in &members {
                    if m != sn {
                        plan.old_partners.push((m, old_cluster_pieces.clone()));
                    }
                }
                group_members = members;
            }
        }
        let mut b_plats: Vec<(u32, u8, f64, f64)> = vec![];
        let b_nodes: Vec<u32> = match net.station_of(sn) {
            Some(s) => net.station_nodes(s).to_vec(),
            None => vec![sn],
        };
        for m in b_nodes {
            let h = net.platform_len(m) as f64 / 2.0;
            for (_, p) in net.node_platforms(m) {
                if let Some(PlatformAt::On { piece, key, mid, face }) = p.at() {
                    if net.edge_ok(piece) && !face_blueprint(face) {
                        b_plats.push((piece, key, mid - h, mid + h));
                    }
                }
            }
        }
        if !b_plats.is_empty() {
            let b_pushes = net.station_spread(sn).unwrap_or_default();
            for st in net.stations.iter().flatten() {
                if st.spread.is_empty() {
                    continue;
                }
                let Some(&leader) = st.nodes.first() else { continue };
                if group_members.contains(&leader) {
                    continue;
                }
                if net.spread_affected_by(leader, &b_plats, &b_pushes) {
                    plan.s_refresh.push(leader);
                }
            }
        }
    };

    for (node, final_data) in final_stations {
        let old = net.station_data(node);
        let old_sid: Option<StationId> = net.station_of(node);
        match (old, final_data.filter(|d| d.platform > 0)) {
            (None, Some(_)) => {
                plan.laid_validate.push(node);
            }
            (Some(_), None) => {
                record_neighbors(&mut plan, node, old_sid, true);
            }
            (Some(o), Some(d)) => {
                let re_stationed = d.id.is_some() && d.id != old_sid;
                let join_carry = has_edge_delete
                    && !has_move_plan_apply
                    && o.platform == d.platform
                    && o.one == d.one
                    && !re_stationed
                    && face_sides_only(&o.at) == face_sides_only(&d.at);
                if join_carry {
                    continue;
                }
                let laid_changed = o.platform != d.platform || o.one != d.one || re_stationed || laid_sig(&o.at) != laid_sig(&d.at);
                let planned_changed = planned_sig(&o.at) != planned_sig(&d.at);
                if laid_changed {
                    plan.laid_validate.push(node);
                    record_neighbors(&mut plan, node, old_sid, re_stationed);
                }
                if planned_changed {
                    plan.planned_validate.push(node);
                }
            }
            (None, None) => {}
        }
    }

    // T-5170: record nearby stations with valid held `face_plan` spreads before `op` so station placement/edits
    // re-validate them and refuse before Construct would fail with `NoRoomToSpread`.
    if !plan.laid_validate.is_empty() || !plan.planned_validate.is_empty() {
        let mut edited_pos: Vec<(f64, f64)> = vec![];
        let mut edited_roots: Vec<u32> = vec![];
        for &n in plan.laid_validate.iter().chain(&plan.planned_validate) {
            if let Some(&pos) = new_node_pos.get(&n) {
                edited_pos.push(pos);
            } else if net.node_ok(n) {
                edited_pos.push((net.node_x[n as usize], net.node_y[n as usize]));
            }
            let root = if net.node_ok(n) { net.spread_node(n) } else { n };
            if !plan.surviving_nodes.contains(&root) {
                edited_roots.push(root);
            }
        }
        edited_roots.sort_unstable();
        edited_roots.dedup();
        if !edited_pos.is_empty() {
            for st in net.stations.iter().flatten() {
                let Some(&leader) = st.nodes.first() else { continue };
                if !net.node_ok(leader) || edited_roots.binary_search(&leader).is_ok() || !net.station_planned(leader) {
                    continue;
                }
                let (lx, ly) = (net.node_x[leader as usize], net.node_y[leader as usize]);
                let reach = 1000.0 * net.k_at(ly);
                if edited_pos.iter().any(|&(ex, ey)| super::frame::wrap_dx(lx - ex).hypot(ly - ey) <= reach)
                    && net.compute_station_spread_full(leader, true).1.is_ok()
                {
                    plan.planned_neighbors.push(leader);
                }
            }
        }
    }
    plan
}

fn same_issue(a: &Issue, b: &Issue) -> bool {
    match (a, b) {
        (Issue::Crossing { e1, e2, overlap, .. }, Issue::Crossing { e1: f1, e2: f2, overlap: o2, .. }) => (e1, e2, overlap) == (f1, f2, o2),
        (Issue::GroundOverWater { edge, .. }, Issue::GroundOverWater { edge: f, .. }) => edge == f,        _ => a == b,
    }
}

fn lines_using(n: &Network, e: u32) -> Vec<u32> {
    (0..n.line_count() as u32).filter(|&l| n.line_ok(l) && !(n.shares_on && n.is_share(l)) && n.line_path(l).iter().any(|&p| path_edge(p) == e)).collect()
}

/// T-4897: pre-edit snapshot of a live exact rail line's stored stop points.
struct ExactStopSnap {
    line: u32,
    picks: Vec<(u32, u32)>,
    expected_plats: Vec<(u32, u8, u8)>,
    places: Vec<(u32, u8, u8)>,
    stopped: Vec<(u8, u32)>,
}

fn has_track_or_station_op(op: &Op) -> bool {
    match op {
        Op::Edge { .. } | Op::Station { .. } | Op::DeleteEdge { .. } | Op::Split { .. } | Op::Conns { .. } => true,
        Op::Batch(v) => v.iter().any(has_track_or_station_op),
        _ => false,
    }
}

fn op_line_data<'a>(op: &'a Op, line: u32) -> Option<Option<&'a LineData>> {
    match op {
        Op::Line { id, data } if *id == line => Some(data.as_ref()),
        Op::Batch(v) => v.iter().rev().find_map(|o| op_line_data(o, line)),
        _ => None,
    }
}

/// T-4897: for an exact rail line's non-`by_track` stops, each `(run, station)` where that run stops (does not pass).
fn exact_non_by_track_stopped(net: &Network, l: u32) -> Vec<(u8, u32)> {
    let mut out = vec![];
    let (stops, path, rules) = (net.line_stops(l), net.line_path(l), net.line_rules(l));
    if path.is_empty() {
        return out;
    }
    let circle = net.loop_kind(stops, path) == super::net::LoopKind::Circle;
    let check_run = |run: u8, rs: &[u32], rp: &[PathEntry], out: &mut Vec<(u8, u32)>| {
        if rp.is_empty() || !rs.iter().any(|&s| net.node_ok(s) && !net.by_track(s)) {
            return;
        }
        let sn = net.stop_nodes_for(rp, rs);
        let Some((at, stopped)) = net.match_run(&sn.nodes, rs, &net.stop_turns(&sn, rp), rules, &sn.arr) else { return };
        let idx: Vec<u32> = at.iter().map(|&k| k as u32).collect();
        let pass = net.run_passes(&sn.arr, &idx, circle);
        for (j, &s) in rs.iter().enumerate() {
            if net.node_ok(s) && !net.by_track(s) && stopped[j] && !pass.get(j).copied().unwrap_or(false) {
                out.push((run, s));
            }
        }
    };
    let fwd = net.fwd_stops_of(stops, path, rules, net.line_picks(l));
    check_run(0, &fwd, path, &mut out);
    if !net.line_runs_once(l) {
        if let Some((rs, bp)) = net.back_run(l) {
            check_run(1, &rs, &bp, &mut out);
        }
    }
    out
}

#[cfg(test)]
mod settle_repeat_tests {
    use super::{repeat_period, CYCLE_MAX};
    use std::collections::VecDeque;

    /// T-4194: a circle that comes back every 5 rounds is caught (the window was 4 rounds once).
    #[test]
    fn a_circle_of_period_five_is_seen() {
        assert!(CYCLE_MAX >= 5);
        let mut seen: VecDeque<u32> = VecDeque::new();
        let mut found = None;
        for round in 0..40usize {
            let state = (round % 5) as u32;
            if let Some(p) = repeat_period(&seen, &state) { found = Some((round, p)); break; }
            if seen.len() == CYCLE_MAX { seen.pop_front(); }
            seen.push_back(state);
        }
        assert_eq!(found, Some((5, 5)));
        // the old window of 4 never sees it
        let mut old: VecDeque<u32> = VecDeque::new();
        for round in 0..40usize {
            let state = (round % 5) as u32;
            assert_eq!(repeat_period(&old, &state), None);
            if old.len() == 4 { old.pop_front(); }
            old.push_back(state);
        }
    }

    /// the nearest repeat wins when a state has come round at several distances
    #[test]
    fn the_nearest_repeat_is_the_period() {
        let seen: VecDeque<u32> = [7, 1, 7, 2, 3].into_iter().collect();
        assert_eq!(repeat_period(&seen, &7), Some(3));
        assert_eq!(repeat_period(&seen, &9), None);
    }
}

/// T-4239: a local whose round trip steps as its rate passes a threshold (its waits at the passing
/// stations) has no rate its fleet fits: the settle circled with its express for 35 rounds, to land
/// where the 80-round cap would.
#[cfg(test)]
mod circle_tests {
    use super::*;
    use crate::track::overtake::tests::{set_passing, shinkansen};

    #[test]
    fn a_local_circling_at_its_passing_waits_settles_where_its_fleet_falls_short() {
        let (mut w, n, local, express) = shinkansen();
        for (id, k) in [(local, 10u32), (express, 12)] {
            w.apply(Op::AutoTrains { id, auto: None, trains: Some([k, k, 0]) }).unwrap();
        }
        let rounds = || SETTLE_UPDATES.with(|c| c.get());
        let r0 = rounds();
        set_passing(&mut w, &n[1..6], true);
        let ran = rounds() - r0;
        let l = local as usize;
        let trip = w.svc.lines[l].round_trip[HIGH];
        let runs = w.net.running_trains(l, HIGH, trip);
        let short = runs - w.net.line_tph[l][HIGH] as f64 * trip / 3600.0;
        let x = express as usize;
        let t = w.svc.lines[x].round_trip[HIGH];
        eprintln!("{ran} settle rounds; local {} tph, round trip {trip:.0} s, {short:.3} of {runs} trains; express {} tph, round trip {t:.0} s", w.net.line_tph[l][HIGH], w.net.line_tph[x][HIGH]);
        assert!(w.net.settle_kept.iter().any(|e| e.0 == local && e.1 == HIGH), "the local is held");
        assert!(short < SWING_NEAR && short > -SWING_SHARE * runs, "the local settles within its circle band: {short}");
        assert!(ran <= 20, "{ran} settle rounds");
        // the express circled with it, and settles within its swing band once the local is held
        let off = w.net.running_trains(x, HIGH, t) - w.net.line_tph[x][HIGH] as f64 * t / 3600.0;
        assert!(off.abs() < SWING_NEAR, "the express settles within its swing band: {off}");
    }

    /// T-4239: a save of a line held on its circle loads with the rates, round trips and trains
    /// it was saved with, the hold included
    #[test]
    fn a_saved_line_held_on_its_circle_loads_as_it_was() {
        let (mut w, n, local, express) = shinkansen();
        for (id, k) in [(local, 10u32), (express, 12)] {
            w.apply(Op::AutoTrains { id, auto: None, trains: Some([k, k, 0]) }).unwrap();
        }
        set_passing(&mut w, &n[1..6], true);
        assert!(w.net.settle_kept.iter().any(|e| e.0 == local && e.1 == HIGH), "the local is held");
        let back = TrackWorld::new(crate::track::save::decode(&crate::track::save::encode(&w.net)).unwrap());
        for l in [local, express] {
            let l = l as usize;
            assert_eq!(back.net.line_trains[l], w.net.line_trains[l], "line {l} trains");
            for lev in w.net.slots() {
                assert_eq!(back.net.line_tph[l][lev].to_bits(), w.net.line_tph[l][lev].to_bits(), "line {l} level {lev} rate");
                assert_eq!(back.svc.lines[l].round_trip[lev].to_bits(), w.svc.lines[l].round_trip[lev].to_bits(), "line {l} level {lev} round trip");
            }
        }
        assert_eq!(back.net.settle_kept, w.net.settle_kept);
    }

    /// T-4239: a line a settle kept off its fleet, given another headway with the same trains, runs
    /// the new headway: what kept it held the old one
    #[test]
    fn a_kept_line_given_another_headway_runs_it() {
        let (mut w, _, local, _) = shinkansen();
        let l = local as usize;
        let trip = w.svc.lines[l].round_trip[HIGH];
        assert_eq!(w.net.line_tph[l][HIGH], 6.0);
        w.net.settle_kept.push((local, HIGH, w.net.line_tph[l][HIGH].to_bits(), trip.to_bits(), w.net.kept_key(l, HIGH)));
        let trains = w.net.line_trains[l];
        let mut auto = w.net.line_auto[l].unwrap();
        auto[0] = 620;
        w.apply(Op::AutoTrains { id: local, auto: Some(auto), trains }).unwrap();
        assert_eq!(w.net.line_trains[l], trains, "the same trains");
        assert!((w.net.line_tph[l][HIGH] - 3600.0 / 620.0).abs() < 1e-3, "{} tph", w.net.line_tph[l][HIGH]);
    }

    /// T-4283: a line a weekend settle kept off its fleet, given another weekend headway with the
    /// same weekend trains, drops its weekend kept entry and runs the new weekend headway
    #[test]
    fn a_kept_weekend_line_given_another_headway_runs_it() {
        let (mut w, _, local, _) = shinkansen();
        let l = local as usize;
        let trains = w.net.line_trains[l].unwrap();
        let auto = w.net.line_auto[l].unwrap();
        w.apply(Op::Weekend { id: local, weekend: Weekend { share: 100, counts: Some(trains), headways: [620, auto[1], auto[2]] } }).unwrap();
        let tph = w.net.line_tph_rest[l][HIGH];
        let trip = w.svc_rest.as_ref().unwrap().lines[l].round_trip[HIGH];
        assert!((tph - 3600.0 / 620.0).abs() < 1e-3, "{tph} tph");
        w.net.settle_kept_rest.push((local, HIGH, tph.to_bits(), trip.to_bits(), trains[0]));
        w.apply(Op::Weekend { id: local, weekend: Weekend { share: 100, counts: Some(trains), headways: [640, auto[1], auto[2]] } }).unwrap();
        assert!(!w.net.settle_kept_rest.iter().any(|e| e.0 == local && e.1 == HIGH), "weekend kept entry dropped");
        assert!((w.net.line_tph_rest[l][HIGH] - 3600.0 / 640.0).abs() < 1e-3, "{} tph", w.net.line_tph_rest[l][HIGH]);
        assert_eq!(w.net.line_tph[l][HIGH], 6.0);
    }

    /// T-4297: a row with no slot of its own (midday 12-14, inside the 10-16 period, whose main row is the morning) given
    /// another headway with the same trains: what a settle kept that slot by no longer holds, weekdays and weekends, and the
    /// line runs that slot as a settle without the hold has it.
    #[test]
    fn t4297_a_shared_slots_other_row_given_another_headway_drops_its_hold() {
        let world = || {
            let (mut w, l, _) = crate::track::hours_tests::corridor(5);
            w.apply(Op::Hours { line: None, cuts: [6, 12, 14, 20, 24] }).unwrap();
            let m = w.net.mix(l).unwrap();
            assert!(m.mixed[1] && m.main[1] == 0 && m.w[1][3] > 0.0, "the midday row runs inside slot 1 only, the morning its main row");
            (w, l)
        };
        // the midday row's headway (place 3) on weekdays, or on weekends with the weekday trains
        let midday = |w: &mut TrackWorld, l: usize, h: u32, weekend: bool| {
            let d = w.net.line_data(l as u32).unwrap();
            let op = if weekend {
                Op::Batch(vec![Op::Weekend { id: l as u32, weekend: Weekend { share: 100, counts: d.trains, headways: d.auto.unwrap() } }, Op::Extra { id: l as u32, x: Extra { weekend_counts: d.x.trains, weekend_headways: [h, d.x.auto[1]], ..d.x } }])
            } else {
                Op::Extra { id: l as u32, x: Extra { auto: [h, d.x.auto[1]], ..d.x } }
            };
            w.apply(op).unwrap();
        };
        // weekdays: the edit keeps the trains, which a headway line's settle then sizes to the new headway
        let (mut fresh, l) = world();
        midday(&mut fresh, l, 330, false);
        let (mut w, _) = world();
        let (tph, trip) = (w.net.line_tph[l][1], w.svc.lines[l].round_trip[1]);
        w.net.settle_kept.push((l as u32, 1, tph.to_bits(), trip.to_bits(), w.net.kept_key(l, 1)));
        midday(&mut w, l, 330, false);
        eprintln!("weekdays: slot 1 {tph} tph, then {} (without the hold {})", w.net.line_tph[l][1], fresh.net.line_tph[l][1]);
        assert!(!w.net.settle_kept.iter().any(|e| e.0 == l as u32 && e.1 == 1), "the weekday hold went");
        assert_ne!(fresh.net.line_tph[l][1], tph, "the midday's headway moves slot 1");
        assert_eq!(w.net.line_tph[l][1].to_bits(), fresh.net.line_tph[l][1].to_bits());
        assert_eq!(w.net.trains_of(l), fresh.net.trains_of(l));
        // weekends: a weekend of their own first, then its midday headway again
        let (mut fresh, _) = world();
        midday(&mut fresh, l, 600, true);
        midday(&mut fresh, l, 900, true);
        let (mut w, _) = world();
        midday(&mut w, l, 600, true);
        let (tph, trip) = (w.net.line_tph_rest[l][1], w.svc_rest.as_ref().unwrap().lines[l].round_trip[1]);
        // (the key as the weekend settle reads it: its rates in `line_tph`, its trains the weekdays')
        std::mem::swap(&mut w.net.line_tph, &mut w.net.line_tph_rest);
        let key = w.net.kept_key(l, 1);
        std::mem::swap(&mut w.net.line_tph, &mut w.net.line_tph_rest);
        w.net.settle_kept_rest.push((l as u32, 1, tph.to_bits(), trip.to_bits(), key));
        midday(&mut w, l, 900, true);
        eprintln!("weekends: slot 1 {tph} tph, then {} (without the hold {})", w.net.line_tph_rest[l][1], fresh.net.line_tph_rest[l][1]);
        assert!(!w.net.settle_kept_rest.iter().any(|e| e.0 == l as u32 && e.1 == 1), "the weekend hold went");
        assert_ne!(fresh.net.line_tph_rest[l][1], tph, "the weekend midday's headway moves slot 1");
        assert_eq!(w.net.line_tph_rest[l][1].to_bits(), fresh.net.line_tph_rest[l][1].to_bits());
    }

    /// T-4431: an edit's weekend copy shares the overtake plans the weekdays' update just built (one plan, its outcomes
    /// kept by rates), so placing the weekend departures on the weekdays' service finds what the weekend settle worked out
    #[test]
    fn the_weekend_service_shares_the_weekdays_plans() {
        let (mut w, n, _, express) = shinkansen();
        set_passing(&mut w, &n[1..6], true);
        w.apply(Op::Weekend { id: express, weekend: Weekend { share: 50, ..Weekend::default() } }).unwrap();
        assert!(w.svc_rest.is_some(), "a weekend service of its own");
        // passing tracks off at one station: both lines' plans built again
        set_passing(&mut w, &n[3..4], false);
        let plans = |c: &crate::track::capacity::Capacity| -> Vec<std::sync::Arc<crate::track::overtake::Plan>> { (0..c.res.len()).flat_map(|r| c.plans_of(r).iter().cloned()).collect() };
        let (week, rest) = (plans(&w.svc.cap), plans(&w.svc_rest.as_ref().unwrap().cap));
        assert!(!rest.is_empty(), "plans on the weekends");
        for p in &rest {
            let same = week.iter().find(|q| q.same_as(p)).expect("the weekdays have the same plan");
            assert!(std::sync::Arc::ptr_eq(same, p), "one plan for both services");
        }
        // what the weekdays' settle and placing read is a whole build's
        let mut g = crate::track::service::Service::default();
        g.update_all(&w.net);
        assert_eq!(w.svc.cap.canonical(), g.cap.canonical());
    }

    /// T-4431: an edit's weekend copy takes the weekdays' builds of the lines it rebuilt, with their profiles in the slots
    /// whose holds come out the same (a line on track of its own, run alike on weekends); every weekend line is laid as a
    /// build of it would be
    #[test]
    fn the_weekend_service_takes_the_weekdays_rebuilt_lines() {
        use crate::track::tests::{edge, headway_line, node, station, terminals_at_dead_ends};
        let (mut w, n, _, express) = shinkansen();
        set_passing(&mut w, &n[1..6], true);
        let m: Vec<u32> = (0..4).map(|k| node(&mut w, k as f64 * 5_000.0, 50_000.0, 0)).collect();
        for k in 0..3 {
            edge(&mut w, m[k], m[k + 1], &[], 0).unwrap();
        }
        for &x in &m {
            station(&mut w, x, 200);
        }
        terminals_at_dead_ends(&mut w);
        let alone = headway_line(&mut w, &m, [6.0, 3.0, 0.0]);
        // and an express over it, stopping at its ends: not rebuilt by the edit below, held otherwise after it
        let over = headway_line(&mut w, &[m[0], m[3]], [6.0, 3.0, 0.0]);
        w.apply(Op::Weekend { id: express, weekend: Weekend { share: 50, ..Weekend::default() } }).unwrap();
        assert!(w.svc_rest.is_some(), "a weekend service of its own");
        // one edit rebuilding all three: passing tracks off at D, where both trunk lines stop, and on at the other line's
        // second station
        let taken = || crate::track::service::PROFILES_TAKEN.with(|c| c.get());
        let held = |w: &TrackWorld| w.svc.lines[over as usize].runs.clone().map(|r| r.holds);
        let was = held(&w);
        let t0 = taken();
        let mut ops = crate::track::overtake::tests::passing_off(&w, n[3]);
        ops.extend(crate::track::overtake::tests::passing_on(&mut w, &[m[1]]));
        w.apply(Op::Batch(ops)).unwrap();
        let slots = w.net.slots().count() as u32;
        let now = held(&w);
        let moved = (0..2).map(|r| w.net.slots().filter(|&lev| now[r][lev] != was[r][lev]).count() as u32).sum::<u32>();
        let rest = w.svc_rest.as_ref().unwrap();
        eprintln!("{} slot profiles taken from the weekdays; the express held otherwise in {moved}", taken() - t0);
        assert!(moved > 0, "the express over the other line is held otherwise");
        assert!(taken() - t0 >= 2 * slots + moved, "the other line's both runs in each of {slots} slots, the express's {moved}: {}", taken() - t0);
        for l in [alone, over] {
            for r in 0..2 {
                assert_eq!(rest.lines[l as usize].runs[r].prof, w.svc.lines[l as usize].runs[r].prof, "line {l} run {r}");
            }
        }
        for l in 0..w.net.line_count() as u32 {
            if rest.lines.get(l as usize).is_some_and(|ls| ls.ok) {
                assert!(crate::track::service::laid_afresh(&w.net, l, &rest.lines[l as usize]), "line {l} on weekends");
            }
        }
    }
}

/// T-4239: the wider catch on shortfalls, round by round (`Swing::turn`), and its holds
/// (`hold_circles`)
#[cfg(test)]
mod swing_tests {
    use super::*;

    /// the round a line's shortfalls (`(round, trains)`, none for a round within `SETTLED`)
    /// first come back to `side` for the wider catch
    fn back_at(short: &[(usize, f64)], near: f64, wide: f64, side: usize) -> Option<usize> {
        let mut sw = Swing::default();
        (0..SETTLE_ROUNDS).find(|&round| sw.turn(short.iter().find(|e| e.0 == round).map_or(0.0, |e| e.1), near, wide) == Some(side))
    }

    /// a swing about the fit of 14 trains, short of it by `a` and over by `b` at first, each
    /// side shrinking by `k` a turn there
    fn swing(a: f64, b: f64, k: f64) -> Vec<(usize, f64)> {
        (0..SETTLE_ROUNDS).map(|r| (r, if r % 2 == 0 { -a } else { b } * k.powi((r / 2) as i32))).collect()
    }

    #[test]
    fn a_swing_that_converges_is_not_held() {
        let s = swing(0.3, 0.25, 0.85);
        assert_eq!(back_at(&s, SWING_NEAR, SWING_SHARE * 14.0, 0), None);
        assert_eq!(back_at(&s, SWING_NEAR, SWING_SHARE * 14.0, 1), None);
    }

    #[test]
    fn a_steady_circle_is_held_on_its_third_return() {
        let s = swing(0.2, 0.2, 1.0);
        assert_eq!(back_at(&s, SWING_NEAR, SWING_SHARE * 14.0, 0), Some(6));
        // wider than the catch: never
        assert_eq!(back_at(&s, SWING_NEAR, 0.2, 0), None);
    }

    /// the load of the community save jwxidghd (Tokyo) on the settle before T-4239 (T-4194's trace)
    #[test]
    fn the_circles_of_a_tokyo_save_are_held() {
        let wide = SWING_SHARE * 14.0;
        // line 16, a local, and line 19, Toyoko Line F Liner: 14 trains each, a circle of period 5
        let l16 = [(0, -0.029138416016822433), (1, 0.13767238641842638), (2, -0.0591691093401856), (3, -0.058514943417209864), (4, 0.13642487968159323), (5, -0.04774635764796287), (6, 0.1191283560058718), (7, -0.06453085224600308)];
        let l19 = [(0, -0.03656131388962791), (1, 0.17039711142815506), (2, -0.08981431755659841), (3, -0.02126123002555147), (4, 0.16225166942267322), (5, -0.10116887156207888), (6, 0.1621730521332001), (7, -0.1052717453564469)];
        assert_eq!(back_at(&l16, SWING_NEAR, wide, 0), Some(7));
        assert_eq!(back_at(&l19, SWING_NEAR, wide, 0), Some(7));
        // line 7, 14 trains, circling with line 198 and never repeating
        let l7 = [(1, 0.0014640157338892124), (2, 0.04007258572628558), (3, -0.011588226628260756), (4, -0.019740295916053086), (5, -0.003236105774320208), (6, 0.022008339341581973), (7, 0.0025542623688163957), (8, -0.05743129737185093), (9, 0.004932342161446002), (10, 0.04546251128869727), (11, 0.07165340778283458), (12, -0.03873270828916198), (13, -0.061135596421451055), (14, 0.015395969046331004), (15, 0.06714894461918419), (16, -0.10622837994728407), (17, 0.07169872852496084), (18, 0.03361923774602893), (19, 0.031286575230014435), (20, -0.0033203874800040722), (21, -0.025899082963684705), (22, 0.027173859730579508), (23, 0.016380441226010234), (24, -0.13580057578977645), (25, 0.045773309792661365), (26, 0.07043510843807432), (27, 0.0866191795252167), (28, 0.030459111128827487), (29, 0.010789906565502605), (30, -0.1232272238980947)];
        assert_eq!(back_at(&l7, SWING_NEAR, wide, 0), Some(30));
        // line 0, 22 trains: short of its fleet less each time, within T-1283's bound, until held
        // on full track with trains to spare
        let l0 = [(0, 0.017467063294340335), (1, 0.012842944666321188), (2, -0.030169990804218116), (3, 0.01842577020852687), (4, 0.006675251658059267), (5, -0.013056160043266374), (6, 0.016134822429485496), (7, -0.008478655816908542), (8, 0.023704356933350823), (9, -0.0015511771042753253), (10, 0.03226904160472088), (11, 0.048813478593753956), (12, 0.009332955940934085), (13, 0.018962253908529902), (14, -0.007263355423244633), (15, 0.01722203854406601), (16, -0.0061977241980528675), (17, 0.019521647598509162), (18, 0.02929297086178906), (19, 0.002389198185458241), (20, 0.02281706315120502), (21, -0.0006079569355996739), (22, 0.019980123459284016), (23, 0.029757487961205698), (24, 0.002861900217933311), (25, 0.02329063114626706), (26, -0.00013188418588327977), (27, 0.020071599207316382), (28, 0.02985831424243557), (29, 0.002964167673834339), (30, 0.023393037963874264)];
        assert_eq!(back_at(&l0, SWING_NEAR, SWING_SHARE * 22.0, 0), None);
    }

    /// lines 0 and 1 share track; line 2 shares none with them
    #[test]
    fn two_lines_circling_each_other_are_held_one_at_a_time() {
        let mates = |j: usize| match j { 0 => vec![1], 1 => vec![0], _ => vec![] };
        let mut sw = vec![[Swing::default(); SLOTS]; 3];
        let held = |sw: &[[Swing; SLOTS]]| [0, 1, 2].map(|j| sw[j][HIGH].held);
        // all come back at once: the wider of the two, and the third
        hold_circles(&mut sw, vec![(0, HIGH, 0.01), (1, HIGH, 0.02), (2, HIGH, 0.01)], mates);
        assert_eq!(held(&sw), [false, true, true]);
        // the other comes back still circling: held, and the first freed to show whether it does
        hold_circles(&mut sw, vec![(0, HIGH, 0.01)], mates);
        assert_eq!(held(&sw), [true, false, true]);
        // it does: held, freeing the second, once each
        hold_circles(&mut sw, vec![(1, HIGH, 0.02)], mates);
        assert_eq!(held(&sw), [false, true, true]);
        hold_circles(&mut sw, vec![(0, HIGH, 0.01)], mates);
        assert_eq!(held(&sw), [true, true, true]);
        // another level is another track's
        hold_circles(&mut sw, vec![(0, LOW, 0.01)], mates);
        assert_eq!(held(&sw), [true, true, true]);
    }
}

#[cfg(test)]
mod run_tests {
    use super::*;
    use crate::track::overtake::tests::{set_passing, shinkansen};

    fn passing_off(w: &TrackWorld, x: u32) -> Op {
        Op::Batch(crate::track::overtake::tests::passing_off(w, x))
    }

    type Settled = (Vec<Option<LineRates>>, String, Vec<String>, Option<String>);

    /// What the train work leaves: every line's rates, the capacity, each line's profiles, holds and timetables, the
    /// weekend service's capacity and profiles.
    fn settled(w: &TrackWorld) -> Settled {
        let lines = |s: &crate::track::service::Service| s.lines.iter().map(|l| format!("{:?}", (&l.runs[0].prof, &l.runs[1].prof, &l.runs[0].holds, &l.runs[1].holds, l.round_trip, &l.trains))).collect::<Vec<_>>();
        let timed = w.svc.lines.iter().map(|l| format!("{:?}", (&l.runs[0].vars, &l.runs[1].vars)));
        (w.line_rates_all(), format!("{:?}", w.svc.cap.canonical()), lines(&w.svc).into_iter().chain(timed).collect(), w.svc_rest.as_ref().map(|s| format!("{:?} {:?}", s.cap.canonical(), lines(s))))
    }

    /// T-4442: two clicks on a trunk two lines share (passing tracks taken off at two stations, which moves both lines'
    /// trains), owed together: worked out as the whole path's one edit making both, also when the second came between the
    /// train work's pieces (begun again, after the settle with the rates put back); and undoing both puts back the rates
    /// before them to the bit.
    #[test]
    fn a_run_owed_together_ends_as_one_edit_making_all_of_it() {
        let make = || {
            let (mut w, n, local, express) = shinkansen();
            set_passing(&mut w, &n[1..6], true);
            w.apply(Op::Weekend { id: express, weekend: Weekend { share: 50, ..Weekend::default() } }).unwrap();
            let _ = local;
            (w, n)
        };
        let (mut a, n) = make();
        let start = settled(&a);
        let ops = |w: &TrackWorld| (passing_off(w, n[2]), passing_off(w, n[4]));
        // the whole path, as one edit
        let (mut b, _) = make();
        let (x, y) = ops(&b);
        b.apply(Op::Batch(vec![x, y])).unwrap();
        // the whole path, edit for edit
        let (mut s, _) = make();
        let (x, y) = ops(&s);
        s.apply(x).unwrap();
        s.apply(y).unwrap();
        // owed together, both before the train work
        let (x, y) = ops(&a);
        assert!(matches!(a.commit_local(x), Ok(Local::Answered(_))));
        assert!(a.owes_trains(), "taking passing tracks off moves the lines' trains");
        assert!(matches!(a.commit_local(y), Ok(Local::Answered(_))));
        assert!(a.settle_owed());
        assert_eq!(settled(&a), settled(&b), "a run owed together is the whole path's one edit");
        assert!(settled(&a) != start, "the run moved something");
        eprintln!("edit for edit as the run: {}", settled(&s) == settled(&a));
        // the second click after one piece, after two, and after the settle (three)
        for k in 1..=RATES_SET {
            let (mut c, _) = make();
            let x = passing_off(&c, n[2]);
            assert!(matches!(c.commit_local(x), Ok(Local::Answered(_))));
            for _ in 0..k {
                assert!(c.settle_owed_step(), "more to come");
            }
            if k == RATES_SET {
                assert!(c.line_rates_all() != start.0, "the settle set rates before the second click");
            }
            let y = passing_off(&c, n[4]);
            assert!(matches!(c.commit_local(y), Ok(Local::Answered(_))));
            assert!(c.settle_owed());
            assert_eq!(settled(&c), settled(&a), "the second click after {k} pieces");
            for _ in 0..2 {
                assert!(c.step_paid(false, f64::INFINITY, &|_| 0.0).is_some_and(|r| r.is_ok()));
            }
            assert_eq!(settled(&c).0, start.0, "both undone after {k} pieces: the rates before the run");
        }
        for _ in 0..2 {
            assert!(a.step_paid(false, f64::INFINITY, &|_| 0.0).is_some_and(|r| r.is_ok()));
        }
        assert_eq!(settled(&a).0, start.0, "both undone: the rates before the run");
    }
}
