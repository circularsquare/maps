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
use super::params::{EASE_JUMP_M, EASE_M, TAPER_M};
use super::world::Op;

/// Units per metre for stored geometry (0.1 mm resolution, ±214 km range in `i32`).
pub const EASE_SCALE: f64 = 10_000.0;
/// A window open toward the piece's a end.
pub const OPEN_LO: i32 = i32::MIN;
/// A window open toward the piece's b end.
pub const OPEN_HI: i32 = i32::MAX;
/// An open window bound as the app is told it, m (finite, so no JSON path turns it into null).
pub const OPEN_M: f64 = 1e9;
/// Per-track merge limit. Larger merges leave the joint in place.
pub const MAX_RECS: usize = 16;
/// How far a join may move a rail to put a split ramp back together (`concat`), units: the 1 mm no rail moves by.
const SEAM_SLIP: f64 = 10.0;

/// A rail's sideways distance from its piece's line, ground m, left positive looking a to b. Only distances from one
/// piece's line can be added or compared: across a node each piece has its own line and direction, so rails there are
/// compared by their place on the node (`net::rail_end`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LineOff(f64);

/// Never NaN, so records that hold one may be `Eq`.
impl Eq for LineOff {}

impl LineOff {
    pub const ZERO: LineOff = LineOff(0.0);
    /// `m` metres left of the line looking a to b.
    pub fn left(m: f64) -> Self {
        Self(m)
    }
    pub fn from_cm(cm: i16) -> Self {
        Self(cm as f64 / 100.0)
    }
    pub fn cm(self) -> i16 {
        (self.0 * 100.0).round() as i16
    }
    /// Metres left of the piece's own line looking a to b, to draw, save or sum with others of the same piece. Where the
    /// rail lies at a node takes the line's own end there too: ask `net::rail_end`.
    pub fn own_line_m(self) -> f64 {
        self.0
    }
    /// How far left of `other`, a rail of the same piece, this lies looking a to b, m.
    pub fn gap(self, other: Self) -> f64 {
        self.0 - other.0
    }
    pub fn mid(self, other: Self) -> Self {
        Self((self.0 + other.0) * 0.5)
    }
    /// The distance to either side, m.
    pub fn out(self) -> f64 {
        self.0.abs()
    }
    /// The same rail from a line lying on this one (this piece turned around, or a line made on it), which runs the same way
    /// where `same_dir`. Never across a node, where lines may end apart (`Network::off_across`, `line_step`).
    pub fn on_copy(self, same_dir: bool) -> Self {
        Self(if same_dir { self.0 } else { -self.0 })
    }
}

impl std::ops::Add for LineOff {
    type Output = LineOff;
    fn add(self, o: LineOff) -> LineOff {
        LineOff(self.0 + o.0)
    }
}

impl std::ops::AddAssign for LineOff {
    fn add_assign(&mut self, o: LineOff) {
        self.0 += o.0;
    }
}

impl std::iter::Sum for LineOff {
    fn sum<I: Iterator<Item = LineOff>>(it: I) -> LineOff {
        LineOff(it.map(|o| o.0).sum())
    }
}

/// Ground metres to stored units.
#[inline]
pub fn q(v: f64) -> i32 {
    (v * EASE_SCALE).round() as i32
}

#[inline]
pub fn q64(v: f64) -> i64 {
    (v * EASE_SCALE).round() as i64
}

/// How a record's ramps run from their end value to 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shape {
    /// Smoothstep for new track.
    Smooth,
    /// Straight for old bundle ramps and leads.
    Linear,
}

impl Shape {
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
pub fn ease_value(shape: Shape, d: [LineOff; 2], pos: [f64; 2], rlen: [f64; 2], s: f64) -> LineOff {
    let ramp = |u: f64| if shape == Shape::Smooth { 1.0 - smooth_unit(u) } else { (1.0 - u).clamp(0.0, 1.0) };
    let mut o = 0.0;
    let d = d.map(|v| v.0);
    if d[0].abs() > 1e-9 && rlen[0] > 0.0 {
        o += d[0] * ramp((s - pos[0]) / rlen[0]);
    }
    if d[1].abs() > 1e-9 && rlen[1] > 0.0 {
        o += d[1] * ramp((pos[1] - s) / rlen[1]);
    }
    LineOff(o)
}

fn ramp_ends(d: [f64; 2]) -> [bool; 2] {
    d.map(|x| x.abs() > 1e-6)
}

/// Separate ramps let a passing loop open to its own spacing even when both ends close onto the same rail.
pub fn ramp_lens(jump: [f64; 2], len: f64, blend: impl FnOnce(f64) -> bool) -> [f64; 2] {
    let owes = ramp_ends(jump);
    let want = [0, 1].map(|k| if owes[k] { EASE_M.max(EASE_M * jump[k] / EASE_JUMP_M) } else { 0.0 });
    let total = want[0] + want[1];
    if owes != [true, true] {
        want.map(|r| r.min(len))
    } else if blend(total) {
        [len; 2]
    } else if total > len {
        want.map(|r| r * (len / total))
    } else {
        want
    }
}

/// Shortest `Shape::Smooth` ramp that moves `jump` m sideways without dipping below `min_radius` m
/// (smoothstep's peak curvature is `6 * |jump| / len^2` at its ends).
pub fn min_ramp_len(jump: f64, min_radius: f64) -> f64 {
    (6.0 * jump.abs() * min_radius.max(0.0)).sqrt()
}

/// The count-dependent ramps saves were made with, for stored profiles and save conversion.
pub fn old_ramp(n: usize, d: [LineOff; 2], len: f64) -> (Shape, [f64; 2]) {
    let (shape, base) = if n == 1 { (Shape::Smooth, EASE_M) } else { (Shape::Linear, TAPER_M) };
    let has = ramp_ends(d.map(|v| v.0));
    let full = has == [true, true] && (n == 1 || (n >= 2 && len < 2.0 * base));
    let reach = if full { len } else { base.min(len) };
    (shape, has.map(|owed| if owed && len > 0.0 { reach } else { 0.0 }))
}

/// T-5401, T-5418b: one stored ramp pair of track `key`, in 0.1 mm of piece chainage from its a end.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrackEase {
    pub key: u8,
    /// Each end's amplitude relative to the base offset, left looking a to b.
    d: [i32; 2],
    /// Where each end's ramp starts (end a's ramps up after it, end b's before it).
    pub pos: [i64; 2],
    /// Each ramp's length.
    pub len: [i64; 2],
    /// The chainage the record counts over, `w[0] <= q(s) < w[1]`, either bound open (`OPEN_LO`, `OPEN_HI`).
    pub win: [i32; 2],
    pub shape: Shape,
}

impl TrackEase {
    /// A record over the whole piece. Private: new track's ramps come from `spacing_ramps`, so no slide of all its tracks
    /// can be stored where its line should have moved (R6).
    fn from_m(key: u8, d: [LineOff; 2], pos: [f64; 2], len: [f64; 2], shape: Shape) -> Self {
        Self { key, d: d.map(|v| q(v.0)), pos: pos.map(q64), len: len.map(q64), win: [OPEN_LO, OPEN_HI], shape }
    }
    /// A track moved onto the end it meets (`Network::end_eases`), on its own or with all its piece's tracks: T-7619 lays
    /// the piece again there and takes this out.
    pub(super) fn slide_to_end(key: u8, d: [LineOff; 2], pos: [f64; 2], len: [f64; 2], shape: Shape) -> Self {
        Self::from_m(key, d, pos, len, shape)
    }
    pub fn d_m(&self) -> [LineOff; 2] {
        self.d.map(|v| LineOff(v as f64 / EASE_SCALE))
    }
    /// The amplitudes as a save writes them.
    pub(super) fn d_units(&self) -> [i32; 2] {
        self.d
    }
    /// As a save holds it.
    pub(super) fn stored(key: u8, d: [i32; 2], pos: [i64; 2], len: [i64; 2], shape: Shape) -> Self {
        Self { key, d, pos, len, win: [OPEN_LO, OPEN_HI], shape }
    }
    pub(super) fn with_key(self, key: u8) -> Self {
        Self { key, ..self }
    }
    /// With end `w`'s ramp gone.
    pub(super) fn drop_end(&mut self, w: usize) {
        self.d[w] = 0;
    }
    /// Flat at one value: both amplitudes the same.
    pub(super) fn is_flat(&self) -> bool {
        self.d[0] == self.d[1]
    }
    /// Holding `target` minus `delta` at both ends, rounded as the ramp that takes over from it is.
    pub(super) fn hold(&mut self, target: LineOff, delta: LineOff) {
        self.d = [q(target.0) - q(delta.0); 2];
    }
    pub(super) fn has_ramp(&self) -> bool {
        self.d != [0, 0]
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
    pub fn value(&self, s: f64) -> LineOff {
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
        let a = self.d[0] == 0 || self.len[0] <= 0 || self.pos[0].saturating_add(self.len[0]) <= lo;
        let b = self.d[1] == 0 || self.len[1] <= 0 || self.pos[1].saturating_sub(self.len[1]) >= hi;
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
        self.pos = self.pos.map(|p| p.saturating_add(by as i64));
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
        let (f, f64_u) = (q(len), q64(len));
        let w = |v: i32| match v {
            OPEN_LO => OPEN_HI,
            OPEN_HI => OPEN_LO,
            v => f.saturating_sub(v),
        };
        Self { d: [-self.d[1], -self.d[0]], pos: [f64_u.saturating_sub(self.pos[1]), f64_u.saturating_sub(self.pos[0])], len: [self.len[1], self.len[0]], win: [w(self.win[1]), w(self.win[0])], ..*self }
    }
    /// On a line laid beside its own, whose chainages are those of `along` (`beside_s`).
    fn beside(self, along: &[[f64; 2]]) -> Self {
        if along.is_empty() {
            return self;
        }
        let at = |v: i64| q64(beside_s(along, v as f64 / EASE_SCALE));
        let w = |v: i32| if v == OPEN_LO || v == OPEN_HI { v } else { at(v as i64) as i32 };
        let ([a, b], [la, lb]) = (self.pos, self.len);
        Self { pos: [at(a), at(b)], len: [at(a + la) - at(a), at(b) - at(b - lb)], win: self.win.map(w), ..self }
    }
    /// Chainage stretched by `ratio` onto a piece now `new_len` m long (a frame conversion, a reshaped piece), amplitudes kept.
    pub fn scaled_chainage(&self, ratio: f64, new_len: f64) -> Option<Self> {
        let sc = |v: i32| (v as f64 * ratio).round() as i32;
        let sc64 = |v: i64| (v as f64 * ratio).round() as i64;
        let w = |v: i32| if v == OPEN_LO || v == OPEN_HI { v } else { sc(v) };
        Self { pos: self.pos.map(sc64), len: self.len.map(|v| sc64(v).max(0)), win: self.win.map(w), ..*self }.normalised(q(new_len))
    }
}

/// The ramps of a piece `len` m long whose tracks lie `tracks` (key, and how far off their own spacing at each end): all of
/// its tracks, so what they share is no ramp but a move of the line's ends, handed back for the caller to lay (R6).
pub fn spacing_ramps(tracks: &[(u8, [LineOff; 2])], len: f64) -> ([LineOff; 2], Vec<TrackEase>) {
    let line = [0, 1].map(|w| {
        let all = || tracks.iter().map(|t| t.1[w].0);
        LineOff(all().fold(f64::INFINITY, f64::min).max(0.0) + all().fold(f64::NEG_INFINITY, f64::max).min(0.0))
    });
    let own = tracks.iter().map(|&(key, d)| (key, [0, 1].map(|w| LineOff(d[w].0 - line[w].0))));
    let jump = own.clone().fold([0.0_f64; 2], |j, (_, d)| [0, 1].map(|w| j[w].max(d[w].out())));
    let reach = ramp_lens(jump, len, |_| true);
    let ramps = own
        .filter(|(_, d)| d.iter().any(|v| v.out() > 1e-4) && reach.iter().any(|&r| r > 1e-6))
        .map(|(key, d)| TrackEase::from_m(key, d, [0.0, len], reach, Shape::Smooth))
        .collect();
    (line, ramps)
}

/// The stored profile of track `key` at `s` m: the sum of its records whose window holds `s`. The only evaluator.
pub fn ease_sum(recs: &[TrackEase], key: u8, s: f64) -> LineOff {
    recs.iter().filter(|r| r.key == key && r.holds(s)).map(|r| r.value(s)).sum()
}

/// One piece of a join (`concat`): its records, length, where it starts along the joined piece, whether it runs
/// against it, its keys on the joined piece (`(own, joined)`; a key not listed keeps its number), and how its line runs
/// along the joined one where that was laid beside it (`beside_s`).
pub struct Part<'a> {
    pub along: &'a [[f64; 2]],
    pub eases: &'a [TrackEase],
    pub len: f64,
    pub start: f64,
    pub flip: bool,
    pub keys: Vec<(u8, u8)>,
}

/// Chainage `s` of a line on the line laid beside it: `along` pairs the two where a straight or a curve starts or ends,
/// between which both run evenly. Empty for the line itself.
pub fn beside_s(along: &[[f64; 2]], s: f64) -> f64 {
    let Some(i) = along.windows(2).position(|p| s <= p[1][0]).or(along.len().checked_sub(2)) else { return s };
    let (a, b) = (along[i], along[i + 1]);
    if s <= a[0] {
        s - a[0] + a[1]
    } else if s >= b[0] {
        s - b[0] + b[1]
    } else {
        a[1] + (s - a[0]) * (b[1] - a[1]) / (b[0] - a[0])
    }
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
            let mut r = if p.flip { r.flipped(p.len) } else { *r }.beside(p.along).shifted(starts[i]);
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

pub fn fits(recs: &[TrackEase]) -> bool {
    recs.iter().all(|r| recs.iter().filter(|o| o.key == r.key).count() <= MAX_RECS)
}

#[derive(Default)]
pub struct Slice {
    pub eases: Vec<TrackEase>,
    nodes: Vec<super::tracks::BlueprintNode>,
}

impl Slice {
    pub fn apply(self, tracks: &mut super::tracks::Tracks) {
        tracks.set_eases(self.eases);
        tracks.set_blueprint_nodes(self.nodes);
    }
}

impl Network {
    /// T-5418b: piece `e` (`orig_len` m) cut `len1` m from a into pieces `ids` (first, second), its stored profile and
    /// its stations' spread pushes sliced onto each: the records of each half and the `Op::Spread`s.
    /// `shift[0]` lengthens the first half at its a end, `shift[1]` the second at its b end (a station's stub run on past
    /// its old end, `end_station_shift`): what lay at the lengthened end stays at it, the rest stays on the ground. A
    /// record's ramp is flat past its end, so the lengthened b end needs nothing of the records.
    pub fn slice_lateral(&self, e: u32, ids: [u32; 2], len1: f64, orig_len: f64, shift: [f64; 2]) -> ([Slice; 2], Vec<Op>) {
        let mut halves = [Slice::default(), Slice::default()];
        let cut = q64(len1);
        for mut b in self.edge_recs[e as usize].blueprint_nodes().iter().cloned() {
            if b.s == cut { continue; }
            let side = usize::from(b.s > cut);
            b.s += if side == 0 { q64(shift[0]) } else { -cut };
            halves[side].nodes.push(b);
        }
        for te in self.edge_recs[e as usize].eases() {
            let (a, b) = te.split_at(len1, orig_len);
            halves[0].eases.extend(a.map(|r| r.shifted(q(shift[0]))));
            halves[1].eases.extend(b);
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
                slice_push(p, ids, len1, orig_len, shift, &mut next);
            }
            ops.push(Op::Spread { node: leader, pushes: next });
        }
        (halves, ops)
    }
}

/// Slice one stored push on a cut piece onto its two halves `ids`.
pub(crate) fn slice_push(p: Push, ids: [u32; 2], len1: f64, orig_len: f64, shift: [f64; 2], out: &mut Vec<Push>) {
    let (lo, hi) = (p.s[0] - p.l[0], p.s[1] + p.l[1]);
    if lo < len1 - 1e-6 && hi > 1e-6 {
        let s0 = if p.s[0] <= 1e-6 { p.s[0] } else { p.s[0] + shift[0] };
        out.push(Push { piece: ids[0], s: [s0, p.s[1] + shift[0]], ..p });
    }
    if hi > len1 + 1e-6 {
        let s1 = p.s[1] - len1 + if p.s[1] >= orig_len - 1e-6 { shift[1] } else { 0.0 };
        out.push(Push { piece: ids[1], s: [p.s[0] - len1, s1], ..p });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sum(recs: &[TrackEase], s: f64) -> f64 {
        ease_sum(recs, 0, s).own_line_m()
    }

    fn rec(shape: Shape) -> TrackEase {
        TrackEase::from_m(0, [2.5, -1.5].map(LineOff), [0.0, 300.0], [80.0, 120.0], shape)
    }

    /// The halves of a split sum to the whole at every point; split then concat gives the record back.
    #[test]
    fn t5418_split_flip_concat_keep_the_profile() {
        for shape in [Shape::Smooth, Shape::Linear] {
            let r = rec(shape);
            for cut in [0.5, 30.0, 79.99, 150.0, 200.0, 299.5] {
                let (a, b) = r.split_at(cut, 300.0);
                let (a, b): (Vec<_>, Vec<_>) = (a.into_iter().collect(), b.into_iter().collect());
                let back = concat(&[Part { along: &[], eases: &a, len: cut, start: 0.0, flip: false, keys: vec![] }, Part { along: &[], eases: &b, len: 300.0 - cut, start: cut, flip: false, keys: vec![] }]);
                for k in 0..=600 {
                    let s = k as f64 / 2.0;
                    let got = if s < cut { sum(&a, s) } else { sum(&b, s - cut) };
                    assert!((got - r.value(s).0).abs() < 1e-4, "{shape:?} cut {cut} s {s}");
                    assert!((sum(&back, s) - r.value(s).0).abs() < 1e-4, "{shape:?} cut {cut} s {s} joined");
                }
                assert!(back.len() <= 1, "{shape:?} cut {cut}: split then join merges back");
                if a.len() == 1 && b.len() == 1 {
                    assert_eq!(back, vec![r], "{shape:?} cut {cut}");
                }
            }
            // a ramp that is 0 over the far half leaves no copy there
            let only_a = TrackEase::from_m(0, [2.0, 0.0].map(LineOff), [0.0, 300.0], [80.0, 0.0], shape);
            assert_eq!(only_a.split_at(150.0, 300.0).1, None);
            // the second half run against the joined piece
            let (a, b) = r.split_at(120.0, 300.0);
            let fb = [b.unwrap().flipped(180.0)];
            let back = concat(&[Part { along: &[], eases: &[a.unwrap()], len: 120.0, start: 0.0, flip: false, keys: vec![] }, Part { along: &[], eases: &fb, len: 180.0, start: 120.0, flip: true, keys: vec![] }]);
            assert_eq!(back, vec![r]);
        }
        // heights: up a level and down again
        use crate::track::heights::{self, LaidRamp};
        use crate::track::lv::Lv;
        let (g, up) = (Lv::GROUND, Lv::of(1));
        let whole = vec![LaidRamp::new(40.0, 100.0, up), LaidRamp::new(210.0, 280.0, g)];
        for cut in [0.5, 40.0, 100.0, 150.0, 210.0, 299.5] {
            let (_, a) = heights::slice(g, &whole, 0.0, cut);
            let (at, b) = heights::slice(g, &whole, cut, 300.0);
            assert_eq!(heights::end_level(g, &a), at, "cut {cut}: the halves meet at one level");
            assert_eq!(heights::concat([(cut, &a[..]), (300.0 - cut, &b[..])]), whole, "cut {cut}");
            let (fa, fb) = (heights::flip(g, &a, cut), heights::flip(at, &b, 300.0 - cut));
            let back = heights::concat([(300.0 - cut, &fb[..]), (cut, &fa[..])]);
            assert_eq!(heights::flip(g, &back, 300.0), whole, "cut {cut}, both halves turned round");
        }
    }

    /// A record keeps its shape whatever the piece's track count.
    #[test]
    fn t5418_shape_is_the_records() {
        let r = rec(Shape::Linear);
        assert!((r.value(40.0).0 - 1.25).abs() < 1e-9, "linear halfway down its ramp");
        assert!((rec(Shape::Smooth).value(20.0).0 - 2.5 * (1.0 - smooth_unit(0.25))).abs() < 1e-9);
    }
}
