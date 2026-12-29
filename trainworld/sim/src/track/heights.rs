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

/// A place `s` m along a line where other track crosses it, that track's heights and how far along it that is, and whether
/// the two may cross on one level.
pub struct Crossed<'a> {
    pub s: f64,
    pub vert: &'a [[f64; 2]],
    pub t: f64,
    pub flat: bool,
}

/// A line's ramps moved along it so that all track it crosses is on one level with it or a full level away, each by the
/// least that does and at its own length. None where they do as they are, or can't.
pub fn clear_of(from: Lv, ramps: &[LaidRamp], len: f64, crossed: &[Crossed]) -> Option<Vec<LaidRamp>> {
    let clear = |ramps: &[LaidRamp], lo: i64, hi: i64| {
        let own = vert(from, ramps, len);
        crossed.iter().filter(|c| (lo..=hi).contains(&q64(c.s))).all(|c| match CrossKind::at(&own, c.s, c.vert, c.t) {
            None => true,
            Some(kind) => c.flat && matches!(kind, CrossKind::Flat(_)),
        })
    };
    let end = q64(len);
    if clear(ramps, 0, end) {
        return None;
    }
    let mut out = ramps.to_vec();
    for i in 0..out.len() {
        let (lo, hi) = (if i == 0 { 0 } else { out[i - 1].s1 }, out.get(i + 1).map_or(end, |r| r.s0));
        if clear(&out, lo, hi) {
            continue;
        }
        let was = out[i];
        // Just past each crossing or just short of it: rounded away from it, as a crossing on one level is a metre off a ramp.
        let past = |c: &Crossed| ((c.s + 1.0) * EASE_SCALE).ceil() as i64 - was.s0;
        let short = |c: &Crossed| ((c.s - 1.0) * EASE_SCALE).floor() as i64 - was.s1;
        let mut by: Vec<i64> = crossed.iter().flat_map(|c| [past(c), short(c)]).filter(|by| was.s0 + by >= lo && was.s1 + by <= hi).collect();
        by.sort_by_key(|by| by.abs());
        let fits = by.into_iter().map(|by| was.moved(by)).find(|&r| {
            out[i] = r;
            clear(&out, lo, hi)
        });
        out[i] = fits.unwrap_or(was);
    }
    clear(&out, 0, end).then_some(out)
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

/// Whether two pieces' ramps are the same to a millimetre.
pub fn same(a: &[LaidRamp], b: &[LaidRamp]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(p, q)| p.to == q.to && (p.s0 - q.s0).abs() <= 10 && (p.s1 - q.s1).abs() <= 10)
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
