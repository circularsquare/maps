//! T-5418b (notes/T-5418.md §2): a track's stored lateral offset profile, and the one place it is sliced, flipped,
//! scaled and joined. A record (`TrackEase`) is an end ramp pair evaluated in its own shape over a window of piece
//! chainage; a track holds several. The rule every operation keeps: **the sum of a track's records at any point of the
//! ground is the same before and after**, so a split, flip, join or rescale never moves a rail.
//!
//! - A window that reaches a piece end is stored open there (`OPEN_LO` / `OPEN_HI`), so `s = 0` and `s = len` always
//!   lie inside the end records with no epsilon at evaluation, and a piece's length may drift a little in a refit.
//! - A record's shape is its own (`Shape`), never the piece's current track count, so deleting one track of a double
//!   (`Tracks::keep_one`) or widening a piece leaves every kept rail where it was.
//! - Seams where `concat` joined parts share one `i32`, `w1` of one part's record and `w0` of the next.

use super::net::{Network, Push};
use super::params::{EASE_M, TAPER_M};
use super::tracks::Tracks;
use super::world::Op;

/// Units per metre for stored geometry (0.1 mm resolution, ±214 km range in `i32`).
pub const EASE_SCALE: f64 = 10_000.0;
/// A window open toward the piece's a end.
pub const OPEN_LO: i32 = i32::MIN;
/// A window open toward the piece's b end.
pub const OPEN_HI: i32 = i32::MAX;
/// An open window bound as the app is told it, m (finite, so no JSON path turns it into null).
pub const OPEN_M: f64 = 1e9;
/// The most records one track holds (2 per part, 8 parts joined); a join that would need more is refused.
pub const MAX_RECS: usize = 16;
/// How far a join may move a rail to put a split ramp back together (`concat`), units: the 1 mm no rail moves by.
const SEAM_SLIP: f64 = 10.0;

/// Ground metres to stored units.
#[inline]
pub fn q(v: f64) -> i32 {
    (v * EASE_SCALE).round() as i32
}

/// How a record's ramps run from their end value to 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shape {
    /// Smoothstep (single track's ease).
    Smooth,
    /// Straight (a bundle's taper).
    Linear,
}

impl Shape {
    /// The shape a new record takes on a piece of `n` tracks.
    pub fn of(n: usize) -> Shape {
        if n == 1 { Shape::Smooth } else { Shape::Linear }
    }
    pub fn code(self) -> u8 {
        self as u8
    }
    pub fn of_code(c: u64) -> Option<Shape> {
        // (matched on the u64 itself: `as usize` truncates on wasm32)
        match c {
            0 => Some(Shape::Smooth),
            1 => Some(Shape::Linear),
            _ => None,
        }
    }
}

/// T-5168: smoothstep on [0, 1].
#[inline]
pub(crate) fn smooth_unit(x: f64) -> f64 {
    let t = x.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// T-5401: an end ramp pair at chainage `s`: `d[0]` before `pos[0]` fading to 0 over `rlen[0]`, and the mirror at end
/// b (all ground m).
#[inline]
pub fn ease_value(shape: Shape, d: [f64; 2], pos: [f64; 2], rlen: [f64; 2], s: f64) -> f64 {
    let ramp = |u: f64| if shape == Shape::Smooth { 1.0 - smooth_unit(u) } else { (1.0 - u).clamp(0.0, 1.0) };
    let mut o = 0.0;
    if d[0].abs() > 1e-9 && rlen[0] > 0.0 {
        o += d[0] * ramp((s - pos[0]) / rlen[0]);
    }
    if d[1].abs() > 1e-9 && rlen[1] > 0.0 {
        o += d[1] * ramp((pos[1] - s) / rlen[1]);
    }
    o
}

/// End ramp lengths `[len_a, len_b]` for end deltas `d` on a piece `len` m long of `n_tracks`, with optional station
/// spread speeds `v` (m/s) at each end: where an end meets a station-pushed rail (`Some(v)`), its ramp uses that
/// station's S length (`geom::s_len(|d|, v)`); otherwise single track uses `EASE_M` (or the whole piece for an S whose
/// ends lie either side) and 2+ tracks use `TAPER_M`. When both ends ease on a 2+ track piece shorter than their sum,
/// both run the whole piece.
#[inline]
pub fn taper_lens(n_tracks: usize, d: [f64; 2], len: f64, v: [Option<f64>; 2]) -> [f64; 2] {
    let has = d.map(|x| x.abs() > 1e-6);
    if (!has[0] && !has[1]) || len <= 0.0 {
        return [0.0, 0.0];
    }
    let base = if n_tracks == 1 { EASE_M } else { TAPER_M };
    let want = [0, 1].map(|k| {
        if !has[k] {
            0.0
        } else if let Some(vk) = v[k] {
            base.max(super::geom::s_len(d[k].abs(), vk))
        } else {
            base
        }
    });
    if has[0] && has[1] {
        let full = (n_tracks == 1 && d[0] * d[1] < -1e-6) || (n_tracks >= 2 && len < want[0] + want[1]);
        if full {
            return [len, len];
        }
    }
    [want[0].min(len), want[1].min(len)]
}

/// T-5401, T-5418b: one stored ramp pair of track `key`, in 0.1 mm of piece chainage from its a end.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrackEase {
    pub key: u8,
    /// Each end's amplitude relative to the base offset, left looking a to b.
    pub d: [i32; 2],
    /// Where each end's ramp starts (end a's ramps up after it, end b's before it).
    pub pos: [i32; 2],
    /// Each ramp's length.
    pub len: [i32; 2],
    /// The chainage the record counts over, `w[0] <= q(s) < w[1]`, either bound open (`OPEN_LO`, `OPEN_HI`).
    pub win: [i32; 2],
    pub shape: Shape,
}

impl TrackEase {
    /// A record over the whole piece.
    pub fn from_m(key: u8, d: [f64; 2], pos: [f64; 2], len: [f64; 2], shape: Shape) -> Self {
        Self { key, d: d.map(q), pos: pos.map(q), len: len.map(q), win: [OPEN_LO, OPEN_HI], shape }
    }
    pub fn d_m(&self) -> [f64; 2] {
        self.d.map(|v| v as f64 / EASE_SCALE)
    }
    pub fn pos_m(&self) -> [f64; 2] {
        self.pos.map(|v| v as f64 / EASE_SCALE)
    }
    pub fn len_m(&self) -> [f64; 2] {
        self.len.map(|v| v as f64 / EASE_SCALE)
    }
    /// The window in metres, an open bound as `∓OPEN_M`.
    pub fn win_m(&self) -> [f64; 2] {
        let m = |v: i32| match v {
            OPEN_LO => -OPEN_M,
            OPEN_HI => OPEN_M,
            v => v as f64 / EASE_SCALE,
        };
        self.win.map(m)
    }
    /// Its value at `s` m, inside its window or not.
    pub fn value(&self, s: f64) -> f64 {
        ease_value(self.shape, self.d_m(), self.pos_m(), self.len_m(), s)
    }
    pub fn holds(&self, s: f64) -> bool {
        let x = (s * EASE_SCALE).round() as i64;
        self.win[0] as i64 <= x && x < self.win[1] as i64
    }
    pub fn is_zero(&self) -> bool {
        self.win[0] >= self.win[1] || self.zero_over(i64::MIN, i64::MAX)
    }
    /// Whether it is 0 all over `[lo, hi]` (units): end a's ramp is 0 from `pos[0] + len[0]` on, end b's up to `pos[1] - len[1]`.
    fn zero_over(&self, lo: i64, hi: i64) -> bool {
        let a = self.d[0] == 0 || self.len[0] <= 0 || self.pos[0] as i64 + self.len[0] as i64 <= lo;
        let b = self.d[1] == 0 || self.len[1] <= 0 || self.pos[1] as i64 - self.len[1] as i64 >= hi;
        a && b
    }
    /// Kept, with a bound within a unit of a piece end `l` units long open there; None where nothing of it is left on the piece.
    fn normalised(mut self, l: i32) -> Option<Self> {
        if self.win[0] <= 1 {
            self.win[0] = OPEN_LO;
        }
        if self.win[1] >= l.saturating_sub(1) {
            self.win[1] = OPEN_HI;
        }
        let (lo, hi) = (self.win[0].max(0) as i64, self.win[1].min(l) as i64);
        (self.win[0] < self.win[1] && lo < hi && !self.zero_over(lo, hi)).then_some(self)
    }
    /// The same ramps `by` units further along (finite bounds only).
    fn shifted(mut self, by: i32) -> Self {
        self.pos = self.pos.map(|p| p.saturating_add(by));
        self.win = self.win.map(|w| if w == OPEN_LO || w == OPEN_HI { w } else { w.saturating_add(by) });
        self
    }
    /// Its part on each half of the piece `total_len` m long split `len1` m from a; the second half's in its own chainage.
    pub fn split_at(&self, len1: f64, total_len: f64) -> (Option<Self>, Option<Self>) {
        let (l, t) = (q(len1), q(total_len));
        let first = (self.win[0] < l).then_some(*self).and_then(|r| r.normalised(l));
        let second = (self.win[1] > l).then(|| self.shifted(-l)).and_then(|r| r.normalised(t - l));
        (first, second)
    }
    /// Seen from the piece's other end (`len` m long).
    pub fn flipped(&self, len: f64) -> Self {
        let f = q(len);
        let w = |v: i32| match v {
            OPEN_LO => OPEN_HI,
            OPEN_HI => OPEN_LO,
            v => f.saturating_sub(v),
        };
        Self { d: [-self.d[1], -self.d[0]], pos: [f.saturating_sub(self.pos[1]), f.saturating_sub(self.pos[0])], len: [self.len[1], self.len[0]], win: [w(self.win[1]), w(self.win[0])], ..*self }
    }
    /// Chainage stretched by `ratio` onto a piece now `new_len` m long (a frame conversion, a reshaped piece), amplitudes kept.
    pub fn scaled_chainage(&self, ratio: f64, new_len: f64) -> Option<Self> {
        let sc = |v: i32| (v as f64 * ratio).round() as i32;
        let w = |v: i32| if v == OPEN_LO || v == OPEN_HI { v } else { sc(v) };
        Self { pos: self.pos.map(sc), len: self.len.map(|v| sc(v).max(0)), win: self.win.map(w), ..*self }.normalised(q(new_len))
    }
}

/// The stored profile of track `key` at `s` m: the sum of its records whose window holds `s`. The only evaluator.
pub fn ease_sum(recs: &[TrackEase], key: u8, s: f64) -> f64 {
    recs.iter().filter(|r| r.key == key && r.holds(s)).map(|r| r.value(s)).sum()
}

/// One piece of a join (`concat`): its records, length, where it starts along the joined piece, whether it runs
/// against it, and its keys on the joined piece (`(own, joined)`; a key not listed keeps its number).
pub struct Part<'a> {
    pub eases: &'a [TrackEase],
    pub len: f64,
    pub start: f64,
    pub flip: bool,
    pub keys: Vec<(u8, u8)>,
}

/// The records of pieces joined end to end, each part's clipped to where it lies (seams one shared `i32`), sub-windows of
/// an already joined part kept, and records equal but for touching windows merged back into one.
pub fn concat(parts: &[Part]) -> Vec<TrackEase> {
    let starts: Vec<i32> = parts.iter().map(|p| q(p.start)).collect();
    let last = parts.len().saturating_sub(1);
    let mut out: Vec<TrackEase> = vec![];
    for (i, p) in parts.iter().enumerate() {
        let (lo, hi) = (if i == 0 { OPEN_LO } else { starts[i] }, if i == last { OPEN_HI } else { starts[i + 1] });
        for r in p.eases {
            let mut r = if p.flip { r.flipped(p.len) } else { *r }.shifted(starts[i]);
            r.key = p.keys.iter().find(|k| k.0 == r.key).map_or(r.key, |k| k.1);
            r.win = [r.win[0].max(lo), r.win[1].min(hi)];
            if r.win[0] < r.win[1] {
                out.push(r);
            }
        }
    }
    out.sort_by_key(|r| (r.key, r.win[0]));
    let mut merged: Vec<TrackEase> = Vec::with_capacity(out.len());
    for r in out {
        // A split cuts at chainage measured on the whole piece and each half is fitted again, so the halves' lengths, and
        // with them the second half's ramp positions, can be millimetres off (15 mm on a 150 m curve). They are one ramp
        // while moving both its ends back by the differences moves the rail by no more than `SEAM_SLIP` (a smoothstep's
        // steepest slope is 1.5 d / len). The merged ramp keeps the first part's positions.
        let near = |m: &TrackEase| {
            let moved = |i: usize| {
                let slip = (m.pos[i] as f64 - r.pos[i] as f64).abs();
                if slip <= 1.0 || r.d[i] == 0 { 0.0 } else { 1.5 * slip * (r.d[i] as f64).abs() / r.len[i] as f64 }
            };
            moved(0) + moved(1) <= SEAM_SLIP
        };
        match merged.iter_mut().rev().find(|m| m.key == r.key && m.win[1] == r.win[0] && near(m) && TrackEase { win: r.win, pos: r.pos, ..**m } == r) {
            Some(m) => m.win[1] = r.win[1],
            None => merged.push(r),
        }
    }
    merged
}

/// Whether no track holds more than `MAX_RECS` records.
pub fn fits(recs: &[TrackEase]) -> bool {
    recs.iter().all(|r| recs.iter().filter(|o| o.key == r.key).count() <= MAX_RECS)
}

/// T-5399..T-5401: a new route's end piece `piece_len` m long eased onto the rails its ends were anchored to (`targets`,
/// each slot's `(offset, station push speed)` at end a and b, None where that end is free): each track off its target
/// gets one open record in place of any it had (a new piece has no joined history).
pub fn pin_end_ramps(tracks: &mut Tracks, targets: [Option<&[(f64, Option<f64>)]>; 2], piece_len: f64) {
    let n = tracks.n() as usize;
    let mut cur = tracks.eases().to_vec();
    for slot in 0..n {
        let own = tracks.slot_off_m(slot);
        let d = targets.map(|t| t.map_or(0.0, |t| t[slot].0 - own)).map(|v| if v.abs() > 1e-3 { v } else { 0.0 });
        let v = targets.map(|t| t.and_then(|t| t[slot].1));
        let rlen = taper_lens(n, d, piece_len, v);
        if rlen[0] <= 1e-6 && rlen[1] <= 1e-6 {
            continue;
        }
        let key = tracks.recs()[slot].key;
        cur.retain(|x| x.key != key);
        cur.push(TrackEase::from_m(key, d, [0.0, piece_len], rlen, Shape::of(n)));
    }
    tracks.set_eases(cur);
}

impl Network {
    /// T-5418b: piece `e` (`orig_len` m) cut `len1` m from a into pieces `ids` (first, second), its stored profile and
    /// its stations' spread pushes sliced onto each: the records of each half and the `Op::Spread`s.
    /// `shift[0]` lengthens the first half at its a end, `shift[1]` the second at its b end (a station's stub run on past
    /// its old end, `end_station_shift`): what lay at the lengthened end stays at it, the rest stays on the ground. A
    /// record's ramp is flat past its end, so the lengthened b end needs nothing of the records.
    pub fn slice_lateral(&self, e: u32, ids: [u32; 2], len1: f64, orig_len: f64, shift: [f64; 2]) -> ([Vec<TrackEase>; 2], Vec<Op>) {
        let mut halves: [Vec<TrackEase>; 2] = [vec![], vec![]];
        for te in self.edge_recs[e as usize].eases() {
            let (a, b) = te.split_at(len1, orig_len);
            halves[0].extend(a.map(|r| r.shifted(q(shift[0]))));
            halves[1].extend(b);
        }
        let mut ops = vec![];
        for st in self.stations.iter().flatten() {
            let Some(&leader) = st.nodes.first().filter(|_| st.spread.iter().any(|p| p.piece == e)) else { continue };
            let mut next = Vec::with_capacity(st.spread.len() + 2);
            for &p in &st.spread {
                if p.piece != e {
                    next.push(p);
                    continue;
                }
                let (lo, hi) = (p.s[0] - p.l[0], p.s[1] + p.l[1]);
                if lo < len1 - 1e-6 && hi > 1e-6 {
                    let s0 = if p.s[0] <= 1e-6 { p.s[0] } else { p.s[0] + shift[0] };
                    next.push(Push { piece: ids[0], s: [s0, p.s[1] + shift[0]], ..p });
                }
                if hi > len1 + 1e-6 {
                    let s1 = p.s[1] - len1 + if p.s[1] >= orig_len - 1e-6 { shift[1] } else { 0.0 };
                    next.push(Push { piece: ids[1], s: [p.s[0] - len1, s1], ..p });
                }
            }
            ops.push(Op::Spread { node: leader, pushes: next });
        }
        (halves, ops)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sum(recs: &[TrackEase], s: f64) -> f64 {
        ease_sum(recs, 0, s)
    }

    fn rec(shape: Shape) -> TrackEase {
        TrackEase::from_m(0, [2.5, -1.5], [0.0, 300.0], [80.0, 120.0], shape)
    }

    /// The halves of a split sum to the whole at every point; split then concat gives the record back.
    #[test]
    fn t5418_split_flip_concat_keep_the_profile() {
        for shape in [Shape::Smooth, Shape::Linear] {
            let r = rec(shape);
            for cut in [0.5, 30.0, 79.99, 150.0, 200.0, 299.5] {
                let (a, b) = r.split_at(cut, 300.0);
                let (a, b): (Vec<_>, Vec<_>) = (a.into_iter().collect(), b.into_iter().collect());
                let back = concat(&[Part { eases: &a, len: cut, start: 0.0, flip: false, keys: vec![] }, Part { eases: &b, len: 300.0 - cut, start: cut, flip: false, keys: vec![] }]);
                for k in 0..=600 {
                    let s = k as f64 / 2.0;
                    let got = if s < cut { sum(&a, s) } else { sum(&b, s - cut) };
                    assert!((got - r.value(s)).abs() < 1e-4, "{shape:?} cut {cut} s {s}");
                    assert!((sum(&back, s) - r.value(s)).abs() < 1e-4, "{shape:?} cut {cut} s {s} joined");
                }
                assert!(back.len() <= 1, "{shape:?} cut {cut}: split then join merges back");
                if a.len() == 1 && b.len() == 1 {
                    assert_eq!(back, vec![r], "{shape:?} cut {cut}");
                }
            }
            // a ramp that is 0 over the far half leaves no copy there
            let only_a = TrackEase::from_m(0, [2.0, 0.0], [0.0, 300.0], [80.0, 0.0], shape);
            assert_eq!(only_a.split_at(150.0, 300.0).1, None);
            // the second half run against the joined piece
            let (a, b) = r.split_at(120.0, 300.0);
            let fb = [b.unwrap().flipped(180.0)];
            let back = concat(&[Part { eases: &[a.unwrap()], len: 120.0, start: 0.0, flip: false, keys: vec![] }, Part { eases: &fb, len: 180.0, start: 120.0, flip: true, keys: vec![] }]);
            assert_eq!(back, vec![r]);
        }
    }

    /// Open bounds survive every operation; seams share one bound; `s = len` lies in the last record.
    #[test]
    fn t5418_sentinels_and_seams() {
        let r = rec(Shape::Smooth);
        let (a, b) = r.split_at(100.0, 300.0);
        let (a, b) = (a.unwrap(), b.unwrap());
        assert_eq!((a.win, b.win), ([OPEN_LO, OPEN_HI], [OPEN_LO, OPEN_HI]));
        assert_eq!(r.flipped(300.0).win, [OPEN_LO, OPEN_HI]);
        assert_eq!(r.scaled_chainage(0.7, 210.0).unwrap().win, [OPEN_LO, OPEN_HI]);
        assert_eq!(r.win_m(), [-OPEN_M, OPEN_M]);
        // a part with a different record each side of a seam keeps both, clipped at one shared bound
        let other = TrackEase::from_m(0, [1.0, 0.0], [0.0, 200.0], [40.0, 0.0], Shape::Linear);
        let j = concat(&[Part { eases: &[a], len: 100.0, start: 0.0, flip: false, keys: vec![] }, Part { eases: &[other], len: 200.0, start: 100.0, flip: false, keys: vec![] }]);
        assert_eq!(j.len(), 2);
        assert_eq!(j[0].win[1], j[1].win[0]);
        assert_eq!((j[0].win[0], j[1].win[1]), (OPEN_LO, OPEN_HI));
        assert!(j[1].holds(300.0), "s = len lies inside the last record");
        // joined again onto a third piece, that part keeps its sub-windows
        let j2 = concat(&[Part { eases: &j, len: 300.0, start: 0.0, flip: false, keys: vec![] }, Part { eases: &[], len: 50.0, start: 300.0, flip: false, keys: vec![] }]);
        assert_eq!(j2.len(), 2);
        assert_eq!(j2[0].win, j[0].win);
        assert_eq!(j2[1].win, [j[1].win[0], q(300.0)]);
        for k in 0..=350 {
            let s = k as f64;
            let want = if s < 100.0 { a.value(s) } else if s < 300.0 { other.value(s - 100.0) } else { 0.0 };
            assert!((sum(&j2, s) - want).abs() < 1e-4, "s {s}");
        }
    }

    /// A record keeps its shape whatever the piece's track count.
    #[test]
    fn t5418_shape_is_the_records() {
        let r = rec(Shape::Linear);
        assert!((r.value(40.0) - 1.25).abs() < 1e-9, "linear halfway down its ramp");
        assert!((rec(Shape::Smooth).value(20.0) - 2.5 * (1.0 - smooth_unit(0.25))).abs() < 1e-9);
    }
}
