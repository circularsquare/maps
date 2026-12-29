//! A laid piece's heights: its ramps, stored where they are, and the few places that make or move them.
//!
//! `decide` places them once from a drawing. From then on a cut slices them, a join puts them end to end, and a reshape
//! keeps each over the same ground (`keep_on_ground`), so nothing done to a piece's corners moves a ramp.

use super::geom::{self, Corner, Fit, GeomIssue, Lv, Pi, Piece, Ramps};
use super::lateral::{q64, EASE_SCALE};
use super::net::CrossKind;

/// How far a ramp may pass its piece's end, or fall short of the kind's shortest, m: a cut's node lies on the millimetre
/// grid, so each cut and join may leave a piece a hair shorter than its ramps say.
pub const END_SLOP_M: f64 = 0.05;

/// One ramp of a laid piece: where it starts and ends, on `q64`'s grid from the piece's a end, and the level it
/// reaches. It starts from the level of the one before it, the first from node a's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LaidRamp {
    pub s0: i64,
    pub s1: i64,
    pub to: Lv,
}

impl LaidRamp {
    pub fn new(a: f64, b: f64, to: Lv) -> Self {
        Self { s0: q64(a), s1: q64(b), to }
    }
    /// Its start and end, m.
    pub fn span(&self) -> (f64, f64) {
        (self.s0 as f64 / EASE_SCALE, self.s1 as f64 / EASE_SCALE)
    }
    /// Its middle, m.
    pub fn mid(&self) -> f64 {
        (self.s0 + self.s1) as f64 / 2.0 / EASE_SCALE
    }
    fn moved(self, by: i64) -> Self {
        Self { s0: self.s0 + by, s1: self.s1 + by, ..self }
    }
    /// Whether this is the same ramp, to a millimetre: laying a piece's ramps again rounds each place.
    fn same(&self, o: &Self) -> bool {
        self.to == o.to && (self.s0 - o.s0).abs() <= 10 && (self.s1 - o.s1).abs() <= 10
    }
    fn within(self, len: i64) -> Self {
        Self { s0: self.s0.clamp(0, len), s1: self.s1.clamp(0, len), ..self }
    }
}

/// A line of laid track: its points, ends included, the level it starts at and its ramps.
#[derive(Clone, Debug, PartialEq)]
pub struct Line {
    pub v: Vec<Corner>,
    pub from: Lv,
    pub ramps: Vec<LaidRamp>,
}

impl Line {
    /// Its corners, without its ends (`EdgeData::pis`).
    pub fn corners(&self) -> Vec<Corner> {
        self.v[1..self.v.len() - 1].to_vec()
    }

    /// The level it ends at.
    pub fn to(&self) -> Lv {
        end_level(self.from, &self.ramps)
    }

    /// It looked along from its other end, `len` m long.
    pub fn flipped(mut self, len: f64) -> Self {
        let to = self.to();
        self.ramps = flip(self.from, &self.ramps, len);
        self.from = to;
        self.v.reverse();
        self
    }

    /// Its points as a drawing's, `f` their shape: each corner at the level its place has, one on a ramp at the level of
    /// the ramp's nearer end.
    pub fn drawn(&self, f: &Fit) -> Vec<Pi> {
        let last = self.v.len() - 1;
        let at = |i: usize| match i {
            0 => self.from,
            i if i == last => self.to(),
            i => level_at(self.from, &self.ramps, f.vert_s[i]),
        };
        self.v.iter().enumerate().map(|(i, c)| c.at(at(i))).collect()
    }
}

/// The height breakpoints of ramps on a line `len` m long (`Fit::vert`).
pub fn vert(from: Lv, ramps: &[LaidRamp], len: f64) -> Vec<[f64; 2]> {
    let mut out = Vec::with_capacity(2 * ramps.len() + 2);
    let mut z = from.m();
    out.push([0.0, z]);
    for r in ramps {
        let (a, b) = r.span();
        out.push([a.min(len), z]);
        z = r.to.m();
        out.push([b.min(len), z]);
    }
    out.push([len, z]);
    out
}

/// What a kind refuses of a line's heights: a level below `lowest` or none there is, a ramp shorter than `floor` m a level
/// or running into the one before it.
pub fn issues(from: Lv, ramps: &[LaidRamp], floor: f64, lowest: Lv) -> Vec<GeomIssue> {
    let bad = |l: Lv| l < Lv::MIN || l > Lv::MAX || l < lowest;
    let mut out = vec![];
    if bad(from) {
        out.push(GeomIssue::LevelRange(0));
    }
    let (mut from, mut end) = (from, 0);
    for (i, r) in ramps.iter().enumerate() {
        if bad(r.to) {
            out.push(GeomIssue::LevelRange(i + 1));
        }
        let short = ((r.s1 - r.s0) as f64 / EASE_SCALE) < floor * r.to.diff(from) - END_SLOP_M;
        if short || r.s0 < end {
            out.push(GeomIssue::RampTooShort(i, floor.round() as u16));
        }
        (from, end) = (r.to, r.s1);
    }
    out
}

pub fn end_level(from: Lv, ramps: &[LaidRamp]) -> Lv {
    ramps.last().map_or(from, |r| r.to)
}

/// The level at `s` m; on a ramp, that of its nearer end.
pub fn level_at(from: Lv, ramps: &[LaidRamp], s: f64) -> Lv {
    end_level(from, &ramps[..ramps.partition_point(|r| r.mid() <= s)])
}

/// The ramps of a drawing `v` as fitted (`f`, whose heights `geom::vertical` made): one per change of level.
pub fn decide(v: &[Pi], f: &Fit) -> Vec<LaidRamp> {
    if f.vert.len() < 2 {
        return vec![];
    }
    let to = v.windows(2).filter(|w| w[0].level != w[1].level).map(|w| w[1].level);
    f.vert[1..f.vert.len() - 1].chunks_exact(2).zip(to).map(|(r, to)| LaidRamp::new(r[0][0], r[1][0], to)).collect()
}

/// A place `s` m along a line where other track crosses it, that track's heights and how far along it that is, whether
/// the two may cross on one level, and whether that is their junction's own crossing.
pub struct Crossed<'a> {
    pub s: f64,
    pub vert: &'a [[f64; 2]],
    pub t: f64,
    pub flat: bool,
    pub own: bool,
}

/// What the ramps of a line have to respect wherever they go.
#[derive(Default)]
pub struct Room<'a> {
    pub crossed: Vec<Crossed<'a>>,
    /// Stretches no ramp may enter or pass: platforms and planned joints.
    pub taken: Vec<[f64; 2]>,
    /// The same for a ramp that touches the ground: water with its shores. On either side of it the line may not lie low over it.
    pub water: Vec<[f64; 2]>,
    /// The ramps that were there before, which stay (`with_starts`).
    pub old: &'a [(Lv, LaidRamp)],
    /// The line's heights before, where no crossing may change between one level and a full level apart.
    pub was: Option<&'a [[f64; 2]]>,
    /// The level at least `LEFT_M` of the line stays on.
    pub keeps: Option<Lv>,
}

/// How much of a piece put on a level is on it once its ramps have moved, m.
const LEFT_M: f64 = 1.0;

impl Room<'_> {
    /// How many crossings the line has on one level from `lo` to `hi`, junctions' own aside. None where one is too close.
    fn flat_ones(&self, vert: &[[f64; 2]], lo: i64, hi: i64) -> Option<usize> {
        let mut n = 0;
        for c in self.crossed.iter().filter(|c| (lo..=hi).contains(&q64(c.s))) {
            let flat = match CrossKind::at(vert, c.s, c.vert, c.t) {
                None => false,
                Some(CrossKind::Flat(_)) if c.flat => true,
                Some(_) => return None,
            };
            let switched = self.was.is_some_and(|w| match CrossKind::at(w, c.s, c.vert, c.t) {
                None => flat,
                Some(CrossKind::Flat(_)) => !flat,
                Some(_) => false,
            });
            if switched {
                return None;
            }
            n += usize::from(flat && !c.own);
        }
        Some(n)
    }

    /// Whether all track the line crosses is on one level with it or a full level away.
    pub fn clear(&self, from: Lv, ramps: &[LaidRamp], len: f64) -> bool {
        self.flat_ones(&vert(from, ramps, len), 0, q64(len)).is_some()
    }

    fn stays(&self, from: Lv, r: &LaidRamp) -> bool {
        self.old.iter().any(|o| o.0 == from && o.1.same(r))
    }

    fn level_left(&self, from: Lv, ramps: &[LaidRamp], len: f64) -> bool {
        self.keeps.is_none_or(|l| {
            let starts = std::iter::once((from, 0)).chain(ramps.iter().map(|r| (r.to, r.s1)));
            let ends = ramps.iter().map(|r| r.s0).chain([q64(len)]);
            starts.zip(ends).any(|((at, s0), s1)| at == l && s1 - s0 >= q64(LEFT_M))
        })
    }

    /// `ramps`, each moved by the least that gives it the fewest crossings on one level, and how many the line then has.
    fn placed(&self, from: Lv, mut ramps: Vec<LaidRamp>, len: f64) -> Option<(usize, Vec<LaidRamp>)> {
        let end = q64(len);
        for i in 0..ramps.len() {
            let was = ramps[i];
            let before = if i == 0 { from } else { ramps[i - 1].to };
            if self.stays(before, &was) {
                continue;
            }
            let (lo, hi) = (if i == 0 { 0 } else { ramps[i - 1].s1 }, ramps.get(i + 1).map_or(end, |r| r.s0));
            let ground = before.min(was.to) < Lv::of(1) && before.max(was.to) > Lv::of(-1);
            let water = || self.water.iter().filter(|w| ground && q64(w[1]) > lo && q64(w[0]) < hi);
            let (first, last) = self.taken.iter().fold((lo, hi), |(a, b), s| {
                if s[0] + s[1] <= 2.0 * was.mid() { (a.max(q64(s[1])), b) } else { (a, b.min(q64(s[0]))) }
            });
            // As it is or as near as it may be, just past or short of each crossing and all water, rounded away from it: right
            // at a crossing a level apart, a metre off one on one level.
            let near = (first - was.s0).max(0) + (last - was.s1).min(0);
            let past = |s: f64| (s * EASE_SCALE).ceil() as i64 - was.s0;
            let short = |s: f64| (s * EASE_SCALE).floor() as i64 - was.s1;
            let crossed = self.crossed.iter().flat_map(|c| [past(c.s), past(c.s + 1.0), short(c.s), short(c.s - 1.0)]);
            let by = std::iter::once(near).chain(crossed).chain(water().flat_map(|w| [past(w[1]), short(w[0])]));
            let mut best: Option<(usize, i64, LaidRamp)> = None;
            for by in by.filter(|by| was.s0 + by >= first && was.s1 + by <= last) {
                ramps[i] = was.moved(by);
                let now = vert(from, &ramps, len);
                let (s0, s1) = ramps[i].span();
                // (a neighbour not placed yet may still stand in water of its own)
                let whole = |w: &[f64; 2]| q64(w[0]) >= lo && q64(w[1]) <= hi;
                if water().any(|w| s0 < w[1] - 1e-4 && s1 > w[0] + 1e-4 || whole(w) && geom::low_wet(&now, &[*w]).is_some()) {
                    continue;
                }
                let Some(n) = self.flat_ones(&now, lo, hi) else { continue };
                if self.level_left(from, &ramps, len) && best.is_none_or(|b| (n, by.abs()) < (b.0, b.1)) {
                    best = Some((n, by.abs(), ramps[i]));
                }
            }
            ramps[i] = best?.2;
        }
        let n = self.flat_ones(&vert(from, &ramps, len), 0, end)?;
        self.level_left(from, &ramps, len).then_some((n, ramps))
    }
}

/// `clear_of`, where the line isn't clear with `ramps` as they stand: an edit's ramps move only then, and so a station's ramp
/// is looked for elsewhere only then.
pub fn moved_clear(from: Lv, ramps: &[LaidRamp], len: f64, tries: Vec<(Ramps, Vec<LaidRamp>)>, room: &Room) -> Option<(Vec<LaidRamp>, Ramps)> {
    if room.clear(from, ramps, len) { None } else { clear_of(from, len, tries, room) }
}

/// A line's ramps moved along it so that all track it crosses is on one level with it or a full level away, and the length
/// they have: the best of `clear_places`. None where there is no such place.
pub fn clear_of(from: Lv, len: f64, tries: Vec<(Ramps, Vec<LaidRamp>)>, room: &Room) -> Option<(Vec<LaidRamp>, Ramps)> {
    clear_places(from, len, tries, room).into_iter().next()
}

/// `clear_of` at each length that has a place, best first: the fewest crossings on one level, then the longest ramps, each
/// at its nearest place. `tries`: the lengths they may have, longest first, each with the ramps where it starts from.
pub fn clear_places(from: Lv, len: f64, tries: Vec<(Ramps, Vec<LaidRamp>)>, room: &Room) -> Vec<(Vec<LaidRamp>, Ramps)> {
    let placed = tries.into_iter().filter_map(|(r, laid)| room.placed(from, laid, len).map(|(n, laid)| (n, laid, r)));
    let mut out: Vec<_> = placed.collect();
    out.sort_by_key(|p| p.0);
    out.into_iter().map(|(_, laid, r)| (laid, r)).collect()
}

/// What `clear_of` tries for `ramps`, laid as `now` says: them, and them laid again about their middles at each other one of
/// the `lengths` they have room for. One of `old` stays as it is, and with it the length of all.
pub fn tries(from: Lv, ramps: &[LaidRamp], len: f64, now: Ramps, lengths: impl Iterator<Item = Ramps>, old: &[(Lv, LaidRamp)]) -> Vec<(Ramps, Vec<LaidRamp>)> {
    let some_stay = with_starts(from, ramps).iter().any(|r| old.iter().any(|o| o.0 == r.0 && o.1.same(&r.1)));
    lengths.filter_map(|r| {
        if r.per_level == now.per_level {
            return Some((r, ramps.to_vec()));
        }
        let laid = lay_again(from, ramps, len, r);
        (!some_stay && issues(from, &laid, r.floor, Lv::MIN).is_empty()).then_some((r, laid))
    }).collect()
}

/// The ramps between `s0` and `s1` of a piece, from `s0`, and the level there: neither is on a ramp.
pub fn slice(from: Lv, ramps: &[LaidRamp], s0: f64, s1: f64) -> (Lv, Vec<LaidRamp>) {
    let (a, b) = (ramps.partition_point(|r| r.mid() < s0), ramps.partition_point(|r| r.mid() < s1));
    let len = q64(s1) - q64(s0);
    (end_level(from, &ramps[..a]), ramps[a..b].iter().map(|r| r.moved(-q64(s0)).within(len)).collect())
}

/// How far a cut stays off a ramp, m.
pub const RAMP_CLEAR_M: f64 = 1.0;

/// T-8208: a piece's ramps before the stretches `gone` (from, to) are cut out of it: a ramp too near a cut for it, and partly
/// on track that goes, moves onto that track, so what stays is level at the cut. A ramp only on track that stays keeps
/// its place. None where no ramp moves.
pub fn off_cuts(ramps: &[LaidRamp], gone: &[(f64, f64)], len: f64) -> Option<Vec<LaidRamp>> {
    let mut out = ramps.to_vec();
    for &(a, b) in gone {
        // (a hair over, since a ramp's ends are rounded to the grid)
        let clear = RAMP_CLEAR_M + 0.01;
        let (lo, hi) = (if a > 0.0 { a + clear } else { 0.0 }, if b < len { b - clear } else { len });
        let on = out.partition_point(|r| r.span().1 <= a)..out.partition_point(|r| r.span().0 < b);
        let (Some(first), Some(last)) = (out[on.clone()].first(), out[on.clone()].last()) else { continue };
        if hi > lo && (a > 0.0 && first.span().0 < lo || b < len && last.span().1 > hi) {
            let want: Vec<_> = out[on.clone()].iter().map(|r| (r.mid() - lo, r.span().1 - r.span().0, r.to)).collect();
            let moved = place(&want, hi - lo).into_iter().map(|r| r.moved(q64(lo)));
            out.splice(on, moved);
        }
    }
    (out != ramps).then_some(out)
}

/// The ramps of a piece `len` m long looking from its b end.
pub fn flip(from: Lv, ramps: &[LaidRamp], len: f64) -> Vec<LaidRamp> {
    let len = q64(len);
    let before = std::iter::once(from).chain(ramps.iter().map(|r| r.to));
    let mut out: Vec<_> = ramps.iter().zip(before).map(|(r, to)| LaidRamp { s0: len - r.s1, s1: len - r.s0, to }.within(len)).collect();
    out.reverse();
    out
}

/// The ramps of pieces put end to end, each given with its length, m.
pub fn concat<'a>(parts: impl IntoIterator<Item = (f64, &'a [LaidRamp])>) -> Vec<LaidRamp> {
    let mut at = 0;
    let mut out = vec![];
    for (len, ramps) in parts {
        let len = q64(len);
        out.extend(ramps.iter().map(|r| r.within(len).moved(at)));
        at += len;
    }
    out
}

/// The ramps of a piece whose length went from `was` to `now` with its shape kept.
pub fn rescale(ramps: &mut [LaidRamp], was: f64, now: f64) {
    if was > 0.0 && was != now {
        let k = now / was;
        for r in ramps {
            (r.s0, r.s1) = ((r.s0 as f64 * k).round() as i64, (r.s1 as f64 * k).round() as i64);
        }
    }
}

/// Ramps on a piece `len` m long, each `(middle, length, level)` in order, as near its middle as the others and the piece's
/// ends leave room; where they are longer than the piece together, each gives the same share.
fn place(want: &[(f64, f64, Lv)], len: f64) -> Vec<LaidRamp> {
    let all: f64 = want.iter().map(|w| w.1).sum();
    let k = if all > len { len / all } else { 1.0 };
    let mut end = 0;
    let mut out: Vec<LaidRamp> = want
        .iter()
        .map(|&(mid, l, to)| {
            // (whole steps of the grid, rounded down, so together they never pass the piece's length)
            let l = (l * k * EASE_SCALE) as i64;
            let s0 = (q64(mid) - l / 2).max(end);
            end = s0 + l;
            LaidRamp { s0, s1: end, to }
        })
        .collect();
    let mut next = q64(len);
    for r in out.iter_mut().rev() {
        *r = r.moved((next - r.s1).min(0));
        next = r.s0;
    }
    out
}

/// The ramps of a piece whose shape went from `was` to `now` (straights and curves): each keeps its length, its middle at the point of the new
/// line nearest to where it was.
pub fn keep_on_ground(ramps: &[LaidRamp], was: &[Piece], now: &Fit) -> Vec<LaidRamp> {
    let Some(first) = now.pieces.first() else { return ramps.to_vec() };
    let want: Vec<_> = ramps
        .iter()
        .map(|r| {
            let (x, y, _) = geom::pos_at(was, r.mid());
            let (a, b) = r.span();
            (geom::project(&now.pieces, super::frame::near_x(x, first.x0), y).0, b - a, r.to)
        })
        .collect();
    place(&want, now.len)
}

/// What is wrong with the ramps of a line `len` m long between nodes at levels `from` and `to`: out of order, past its
/// end, or ending at another level (I7). None where they are right.
pub fn broken(from: Lv, ramps: &[LaidRamp], to: Lv, len: f64) -> Option<&'static str> {
    let ends = std::iter::once(0).chain(ramps.iter().map(|r| r.s1));
    if ramps.iter().zip(ends).any(|(r, end)| r.s0 < end || r.s1 < r.s0) {
        Some("ramps out of order")
    } else if ramps.last().is_some_and(|r| r.s1 > q64(len + END_SLOP_M)) {
        Some("a ramp past its end")
    } else {
        (end_level(from, ramps) != to).then_some("it ends at another level than its node")
    }
}

/// A piece's ramps, each with the level it starts from.
pub fn with_starts(from: Lv, ramps: &[LaidRamp]) -> Vec<(Lv, LaidRamp)> {
    std::iter::once(from).chain(ramps.iter().map(|r| r.to)).zip(ramps.iter().copied()).collect()
}

/// Whether two pieces' ramps are the same to a millimetre.
pub fn same(a: &[LaidRamp], b: &[LaidRamp]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(p, q)| p.same(q))
}

/// The ramps of a piece `len` m long laid again as `r` says, each about its own middle.
pub fn lay_again(from: Lv, ramps: &[LaidRamp], len: f64, r: Ramps) -> Vec<LaidRamp> {
    let before = std::iter::once(from).chain(ramps.iter().map(|r| r.to));
    let want: Vec<_> = ramps.iter().zip(before).map(|(x, from)| (x.mid(), r.per_level * x.to.diff(from), x.to)).collect();
    place(&want, len)
}

/// The ramps of a piece `len` m long, its a end at `from`, once its ends are at levels `ends`: the first and last ramp
/// change to reach them, laid as `r` says about their middles where they change height by another amount, and one with
/// nothing left to climb goes. Level track gets its one ramp halfway along.
pub fn between(from: Lv, ramps: &[LaidRamp], ends: [Lv; 2], len: f64, r: Ramps) -> Vec<LaidRamp> {
    let (mut was, mut at) = (from, ends[0]);
    let mut want = vec![];
    for (i, x) in ramps.iter().enumerate() {
        let to = if i + 1 == ramps.len() { ends[1] } else { x.to };
        let (old, new) = (x.to.diff(was), to.diff(at));
        was = x.to;
        if to != at {
            let (a, b) = x.span();
            want.push((x.mid(), if new == old { b - a } else { r.per_level * new }, to));
            at = to;
        }
    }
    if at != ends[1] {
        want.push((len / 2.0, r.per_level * ends[1].diff(at), ends[1]));
    }
    place(&want, len)
}
