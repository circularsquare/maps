//! T-4544 (T-4511 stage 2): single trains moved off their pattern. A line's moves are a list beside its
//! pattern (`Lattice` stays a pure, `Copy` pattern); whatever reads the timetable applies them to the
//! departures the pattern lays out, so the board, the table, the drawn trains, `retime` and the boarding account
//! agree. The 90 s gap and auto-space write to the same list under their own kinds.

use std::sync::Arc;

/// Who made a move: the player for the train (`Own`) or with another train it is timed to (`With`); the game's
/// 90 s gap pass (`Gap`) or a line's auto-space (`Auto`). Only the first two are ever saved.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoveKind {
    Own,
    With,
    Gap,
    Auto,
}

/// One departure moved: run `run`'s departure the pattern lays out nearest `at` leaves `secs` later (negative:
/// earlier). `at` is a key (T-4547): the time of day, in the line's local time, of the pattern's point for that
/// departure (the departure from the first stop plus the line's `lead`), so it names "the 7:32" on every day and
/// does not change when a reroute changes `lead`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Move {
    pub run: u8,
    pub at: f64,
    pub secs: f32,
    pub kind: MoveKind,
    /// T-4549: the kind of day it belongs to (`params::WEEKDAYS`, `WEEKEND`): a move runs on days of its kind only.
    pub row: u8,
    /// T-4915: for `MoveKind::Gap`, the other line whose train caused this shift (`u32::MAX` for none) and when that train
    /// leaves their shared stop, as time of day in game seconds (`0.0` for none).
    pub other_line: u32,
    pub other_at: f32,
}

impl Move {
    pub fn new(run: u8, at: f64, secs: f32, kind: MoveKind, row: u8) -> Self {
        Self { run, at, secs, kind, row, other_line: u32::MAX, other_at: 0.0 }
    }
}

/// A train by its place in its line's day (`Dep`'s level and place: the pattern's own numbering, the table's column), which no
/// move or retime changes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Train {
    pub line: u32,
    pub run: u8,
    pub lev: u8,
    pub place: u32,
}

/// T-4548: two trains `retime` timed directly with each other on a weekday: `timed` runs a timetable of its own worked out
/// against `other`'s train as it runs (a faster train behind a slower one it can't pass, a slower train waiting at a passing
/// station for a faster one). A move of either takes the other with it by the same seconds, one step only: never through
/// a partner's partners.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pair {
    pub timed: Train,
    pub other: Train,
}

impl MoveKind {
    /// Made by the game (`Gap`, `Auto`): worked out again on every edit from the player's moves alone, never saved.
    pub fn derived(self) -> bool {
        matches!(self, MoveKind::Gap | MoveKind::Auto)
    }
}

/// The player's moves among `moves` (`Own` and `With`): what the game's own passes start from.
pub fn player(moves: &[Move]) -> Vec<Move> {
    moves.iter().copied().filter(|m| !m.kind.derived()).collect()
}

/// A line's moves, sorted by `at`, shared by the service and the eras that ran them.
pub type Moves = Arc<[Move]>;

const DAY: f64 = 86400.0;

/// Half a day: a move shifts a time of day, so a train never moves further than this.
pub const MAX_MOVE_S: f64 = 43200.0;
/// A move under this many seconds is none; also the margin before the next local midnight.
pub const MIN_MOVE_S: f64 = 0.5;

/// Seconds a departure at game time `dep` on a line with local-time `shift` may move and stay on its local day
/// (from that day's midnight up to `MIN_MOVE_S` before the next): `(lo, hi)` with `lo <= 0` and `hi >= 0`.
pub fn day_room(dep: f64, shift: f64) -> (f64, f64) {
    let day_start = ((dep + shift) / DAY).floor() * DAY - shift;
    ((day_start - dep).min(0.0), (day_start + DAY - MIN_MOVE_S - dep).max(0.0))
}

/// Largest shift earlier and later (seconds, >= 0) among `moves`, each at most `MAX_MOVE_S`.
pub fn reach(moves: &[Move]) -> (f64, f64) {
    let (mut earlier, mut later) = (0.0f64, 0.0f64);
    for m in moves {
        let s = (m.secs as f64).clamp(-MAX_MOVE_S, MAX_MOVE_S);
        if s < 0.0 {
            earlier = earlier.max(-s);
        } else {
            later = later.max(s);
        }
    }
    (earlier, later)
}

/// A list of moves, sorted.
pub fn sorted(mut v: Vec<Move>) -> Moves {
    v.sort_by(|a, b| a.at.total_cmp(&b.at).then(a.run.cmp(&b.run)));
    v.into()
}

/// The key of a departure at game time `d`: its time of day in local time plus the lead, `ofs` being the lattice's
/// `shift + lead`.
pub fn key_of(d: f64, ofs: f64) -> f64 {
    (d + ofs).rem_euclid(DAY)
}

/// How far apart two keys are, round the clock.
pub fn apart(a: f64, b: f64) -> f64 {
    let x = (a - b).rem_euclid(DAY);
    x.min(DAY - x)
}

/// The seconds run `r`'s departure at game time `d` of headway `hw` is moved: that of the move whose key is nearest it
/// within half a headway on a day of kind `row` (the day of the departure, `Lattice::row_at`), so two moves for one departure leave the nearer, and a move no departure is within half a
/// headway of waits. Reads only the departure and the moves, so every window agrees.
pub fn secs(moves: &[Move], r: usize, d: f64, hw: f64, ofs: f64, row: usize) -> f64 {
    if moves.is_empty() {
        return 0.0;
    }
    let (half, k) = (0.5 * hw, key_of(d, ofs));
    let mut best: Option<(f64, f64)> = None;
    let mut look = |ms: &[Move]| {
        for m in ms.iter().filter(|m| m.run as usize == r && m.row as usize == row) {
            let dist = apart(m.at, k);
            if dist < half && best.map_or(true, |b| dist < b.0) {
                best = Some((dist, m.secs as f64));
            }
        }
    };
    // the moves are sorted by key, so only those within half a headway of `k` round the clock are read (a second either side
    // for rounding), lowest first as a scan of them all would, so a tie goes the same way
    let n = moves.len();
    if half >= 0.5 * DAY - 2.0 || moves[0].at < 0.0 || moves[n - 1].at > DAY {
        look(moves);
    } else {
        let idx = |x: f64| moves.partition_point(|m| m.at < x);
        let (lo, hi) = (k - half - 1.0, k + half + 1.0);
        if lo < 0.0 {
            look(&moves[..idx(hi)]);
            look(&moves[idx(lo + DAY)..]);
        } else if hi > DAY {
            look(&moves[..idx(hi - DAY)]);
            look(&moves[idx(lo)..]);
        } else {
            look(&moves[idx(lo)..idx(hi)]);
        }
    }
    best.map_or(0.0, |b| b.1.clamp(-MAX_MOVE_S, MAX_MOVE_S))
}

/// T-4550: whether a save keeps the move and a load takes it (`LMV1`): the player's or one moved with another train, on a
/// run, on a kind of day this build has, with a key within a day and finite seconds. A save writes only these, so the
/// load never refuses what the game wrote.
pub fn saveable(m: &Move) -> bool {
    matches!(m.kind, MoveKind::Own | MoveKind::With) && m.run <= 1 && (m.row as usize) < super::params::DAY_ROWS && (0.0..=DAY).contains(&m.at) && m.secs.is_finite()
}

/// What a hash of a line's departures reads of its moves (nothing for none, so their keys stay as they were).
pub fn words(moves: &[Move]) -> Vec<u64> {
    moves.iter().flat_map(|m| [m.at.to_bits(), (m.row as u64) << 48 | (m.run as u64) << 40 | (m.kind as u64) << 32 | m.secs.to_bits() as u64]).collect()
}
