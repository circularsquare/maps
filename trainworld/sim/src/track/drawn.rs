//! Where each track is drawn (R4, notes/T-5474.md): `Rail` sums its own offset from its piece's centre line,
//! its stored profile (`TrackEase`, laid when it was placed: `ends.rs`) and its station's spread push (E1).
//!
//! Offsets are metres, positive to the left looking from the piece's a to its b, as `Track::off`.

use std::sync::Arc;

use super::compile::{HostSpan, TrackId};
use super::cross;
use super::geom;
use super::lateral::{ease_sum, ease_value, old_ramp, LineOff};
use super::net::{push_at, Network, Spreads};
use super::params::OFFSET_STEP_M;

/// Offsets closer than this, m, are the same (a grid point inside a stretch where nothing moves is left out).
const SAME_M: f64 = 1e-6;
/// Chainages closer than this, m, are drawn as one point.
pub(super) const SAME_S: f64 = 1e-3;

/// `ss` inside `[a, b]` ascending, none within `SAME_S` of another, starting at exactly `a` and ending at exactly `b`
/// (so a polyline always has both its ends, two points at least, and meets its neighbour's).
pub(super) fn spaced(a: f64, b: f64, mut ss: Vec<f64>) -> Vec<f64> {
    ss.retain(|&s| s > a + SAME_S && s < b - SAME_S);
    ss.sort_by(|p, q| p.total_cmp(q));
    ss.dedup_by(|p, q| (*p - *q).abs() < SAME_S);
    ss.insert(0, a);
    ss.push(b);
    ss
}

/// End ramp adding `ends` (`[a, b]`, target drawn offsets) on top of `base` (the track's stored+push offsets at
/// `[0, len]`) at chainage `s` along a piece of `n` tracks and length `len`.
pub(crate) fn end_ramp(n: usize, len: f64, ends: [Option<LineOff>; 2], base: impl Fn(usize) -> LineOff, s: f64) -> LineOff {
    if !ends.iter().any(Option::is_some) {
        return LineOff::ZERO;
    }
    let d = [0, 1].map(|k| ends[k].map_or(LineOff::ZERO, |v| LineOff::left(v.gap(base(k)))));
    if d == [LineOff::ZERO; 2] {
        return LineOff::ZERO;
    }
    let (shape, rlen) = old_ramp(n, d, len);
    ease_value(shape, d, [0.0, len], rlen, s)
}

/// Own offset + stored profile (`TrackEase`) for track `key` on piece `e` at chainage `s` (clamped).
fn laid_off(net: &Network, e: u32, key: u8, own: LineOff, s: f64) -> LineOff {
    if !net.edge_ok(e) {
        return LineOff::ZERO;
    }
    own + ease_sum(net.edge_recs[e as usize].eases(), key, s.clamp(0.0, net.edge_len[e as usize]))
}

/// One track's drawn lateral offset along its piece, with its station pushes looked up once.
/// Every reader of where a rail sits (drawing, previews, simulation) sums the layers through `Rail`.
/// Distance over which a rail's shared-middle pull eases to what the rail across a joint sends, m.
pub(crate) const SHARED_MID_FADE_M: f64 = 30.0;
/// Along a rail from a point, m, to read its tangent.
const TANGENT_M: f64 = 1.0;

/// Interior double-middle source for a rail before end fades.
enum SharedMidBase<'a> {
    Zero,
    TwoTrack(Rail<'a>),
    Crossover {
        chain_len: f64,
        spans: Vec<(HostSpan, Rail<'a>, Rail<'a>)>,
    },
}

/// Precomputed double-middle context for `Rail::shared_mid_with`, built once per sampled row.
pub(crate) struct SharedMid<'a> {
    base: SharedMidBase<'a>,
    len: f64,
    /// Sampled row window `[lo, hi]`, fade span `SHARED_MID_FADE_M.min(hi - lo)`, and end-fade corrections `[d0, d1]`.
    window: [f64; 2],
    fade: f64,
    end_deltas: [f64; 2],
}

#[derive(Clone)]
pub struct Rail<'a> {
    pub(crate) net: &'a Network,
    pub(crate) e: u32,
    pub(crate) key: u8,
    pub(crate) own: LineOff,
    /// Where it is drawn at its piece's a and b instead of its own profile's ends (a lead's moved end).
    ends: [Option<LineOff>; 2],
    spreads: Option<Arc<Spreads>>,
    pushes: Vec<usize>,
    /// Drawn at `own` all along: nothing eases or pushes it.
    pub(crate) plain: bool,
}

pub(super) fn offset_chainages(a: f64, b: f64, mut ss: Vec<f64>, off: impl Fn(f64) -> LineOff) -> Vec<f64> {
    let grid: Vec<(f64, LineOff)> = ((a / OFFSET_STEP_M).ceil() as i64..=(b / OFFSET_STEP_M).floor() as i64)
        .map(|j| j as f64 * OFFSET_STEP_M)
        .map(|s| (s, off(s)))
        .collect();
    for (j, &(s, o)) in grid.iter().enumerate() {
        let moves = |k: Option<usize>| k.and_then(|k| grid.get(k)).is_some_and(|q| q.1.gap(o).abs() > SAME_M);
        if moves(j.checked_sub(1)) || moves(Some(j + 1)) {
            ss.push(s);
        }
    }
    spaced(a, b, ss)
}

impl<'a> Rail<'a> {
    /// Chainages to draw `[a, b]` at, ascending: the centre line's (`geom::render_chainages`) and, where the offset moves, every
    /// `OFFSET_STEP_M` of the piece's grid (so a line's slice of a rail lands on the rail's own points).
    pub(super) fn chainages(&self, a: f64, b: f64) -> Vec<f64> {
        let n = self.net;
        let ss = geom::render_chainages(n.edge_pieces(self.e), n.edge_vert(self.e));
        if self.plain { spaced(a, b, ss) } else { offset_chainages(a, b, ss, |s| self.off_at(s)) }
    }

    /// Whether end `end` (0 lo, 1 hi) of `window` lies on this piece's own end (`SAME_S` tolerance).
    fn at_piece_end(&self, window: [f64; 2], end: usize) -> bool {
        if end == 0 { window[0] <= SAME_S } else { window[1] >= self.len() - SAME_S }
    }

    /// Chainages for line sampling (`sample_into::<LINE_PT_STRIDE>` and `mid_chainages`): `chainages` plus the
    /// fade knots wherever an end eases its shared-middle pull (kept out of `chainages` so `chords` stay unchanged).
    pub(super) fn line_chainages(&self, a: f64, b: f64, targeted: [bool; 2]) -> Vec<f64> {
        let mut ss = self.chainages(a, b);
        let fade = SHARED_MID_FADE_M.min((b - a).max(0.0));
        let mut extra = false;
        if (targeted[0] || (self.at_piece_end([a, b], 0) && self.has_end_fade(0))) && a + fade < b - SAME_S {
            ss.push(a + fade);
            extra = true;
        }
        if (targeted[1] || (self.at_piece_end([a, b], 1) && self.has_end_fade(1))) && b - fade > a + SAME_S {
            ss.push(b - fade);
            extra = true;
        }
        if extra {
            return spaced(a, b, ss);
        }
        ss
    }

    // The chord's ground distance is the centre-line chainage span, so hits interpolate
    // between the same two samples even on an offset curve or a spread.
    pub(super) fn chords(&self, a: f64, b: f64) -> Vec<geom::Piece> {
        if b - a <= SAME_S {
            return vec![];
        }
        let mut points = self.chainages(a, b).into_iter().map(|s| (s, self.pos_at(s)));
        let mut prev = points.next().unwrap();
        points.map(|next| {
            let (s0, (x0, y0, _)) = std::mem::replace(&mut prev, next);
            let (s, (x, y, _)) = next;
            let (dx, dy) = (x - x0, y - y0);
            let (len, plen) = (s - s0, dx.hypot(dy));
            geom::Piece { s0, len, x0, y0, th0: dy.atan2(dx), k: 0.0, plen, g: plen / len, rhumb: false, lat0: 0.0 }
        }).collect()
    }

    /// Drawn to meet `v` (m, as drawn: its pushes included) at its piece's end `k` instead, ramped in as the piece's
    /// tracks taper.
    pub(crate) fn moved_to(mut self, k: usize, v: LineOff) -> Self {
        self.ends[k] = Some(v);
        self.plain = false;
        self
    }

    pub fn len(&self) -> f64 {
        if self.net.edge_ok(self.e) { self.net.edge_len[self.e as usize] } else { 0.0 }
    }

    /// Own offset + stored profile (without station pushes or end ramp) at chainage `s`, m left looking a to b.
    pub fn laid_at(&self, s: f64) -> LineOff {
        if self.plain {
            return self.own;
        }
        laid_off(self.net, self.e, self.key, self.own, s)
    }

    /// Station spread pushes (other than `exclude`) at chainage `s`, m left looking a to b.
    pub fn push_excluding(&self, s: f64, exclude: &[u32]) -> LineOff {
        let Some(spreads) = &self.spreads else { return LineOff::ZERO };
        let len = self.len();
        let sc = s.clamp(0.0, len);
        self.pushes
            .iter()
            .map(|&i| &spreads.pushes[i])
            .filter(|(n, _)| !exclude.contains(n))
            .map(|(_, p)| push_at(p, sc, len))
            .sum()
    }

    /// Active station spread pushes at chainage `s`, m left looking a to b.
    pub fn push_at(&self, s: f64) -> LineOff {
        self.push_excluding(s, &[])
    }

    /// Offset at chainage `s` before `ends` move it (`laid_at + push_at`, the value a link lands on), m left looking a to b.
    pub fn stored_at(&self, s: f64) -> LineOff {
        self.laid_at(s) + self.push_at(s)
    }

    /// Drawn offset at chainage `s` (clamped): laid + station pushes + end ramp, m left looking a to b.
    pub fn off_at(&self, s: f64) -> LineOff {
        if self.plain {
            return self.own;
        }
        let len = self.len();
        let sc = s.clamp(0.0, len);
        let n = self.net.edge_tracks[self.e as usize] as usize;
        self.stored_at(sc) + end_ramp(n, len, self.ends, |k| self.stored_at(k as f64 * len), sc)
    }

    /// Drawn offset without this track's own station pushes (`off_at - push_at`), m left looking a to b.
    pub fn unpushed_at(&self, s: f64) -> LineOff {
        LineOff::left(self.off_at(s).gap(self.push_at(s)))
    }

    /// The 2-track piece and its end `(piece, end)` that this 1-track rail meets at its own `end` (0 a, 1 b):
    /// the double its track continues onto (`linked_ends`); if it has no linked ends at all, the double at the
    /// node with the rail end nearest this rail's end.
    pub(crate) fn end_double(&self, end: usize) -> Option<(u32, usize)> {
        let n = self.net.end_node(self.e, end as u32);
        if !self.net.node_ok(n) {
            return None;
        }
        let is_double = |c: u32| {
            let d = c >> 1;
            d != self.e && self.net.edge_ok(d) && self.net.edge_tracks[d as usize] == 2
        };
        let linked = self.net.linked_ends(self.e << 1 | end as u32, 0);
        let mut cands: Vec<(u32, usize)> = if linked.is_empty() {
            self.net.node_ports[n as usize]
                .ends()
                .iter()
                .copied()
                .filter(|&c| is_double(c))
                .map(|c| (c >> 1, (c & 1) as usize))
                .collect()
        } else {
            linked
                .into_iter()
                .filter(|&(o, _)| is_double(o))
                .map(|(o, _)| (o >> 1, (o & 1) as usize))
                .collect()
        };
        cands.sort_unstable();
        cands.dedup();
        if cands.len() <= 1 {
            return cands.first().copied();
        }
        let (px, py, _) = self.pos_at(if end == 0 { 0.0 } else { self.len() });
        cands.into_iter().min_by(|&(d0, w0), &(d1, w1)| {
            let dist2 = |d: u32, w: usize| {
                let s = if w == 0 { 0.0 } else { self.net.edge_len[d as usize] };
                self.net.edge_recs[d as usize]
                    .recs()
                    .iter()
                    .map(|r| {
                        let (rx, ry, _) = self.net.rail(d, r.key).pos_at(s);
                        (rx - px).powi(2) + (ry - py).powi(2)
                    })
                    .reduce(f64::min)
                    .unwrap_or(f64::INFINITY)
            };
            dist2(d0, w0).total_cmp(&dist2(d1, w1))
        })
    }

    /// Unit tangent at chainage `s` heading toward a higher chainage (`sign` 1) or a lower (-1), read along the rail
    /// itself (its offset turning it); the centre line's where the rail is too short.
    pub(crate) fn tangent(&self, s: f64, sign: f64) -> [f64; 2] {
        let (p, q) = (self.point(s - sign * TANGENT_M / 2.0), self.point(s + sign * TANGENT_M / 2.0));
        let (dx, dy) = (q[0] - p[0], q[1] - p[1]);
        let d = dx.hypot(dy);
        if d > 1e-9 {
            return [dx / d, dy / d];
        }
        let (_, _, th) = geom::pos_at(self.net.edge_pieces(self.e), s);
        [sign * th.cos(), sign * th.sin()]
    }

    /// Metres along this rail's left normal (`across = [-ty, tx]`) from drawn point `p` to world point `m`.
    pub(crate) fn double_mid_from(&self, p: [f64; 3], across: [f64; 2], m: [f64; 2]) -> f64 {
        ((m[0] - p[0]) * across[0] + (m[1] - p[1]) * across[1]) / self.net.k_at(p[1])
    }

    /// Whether this 1-track rail is a crossover whose host pieces are all doubles.
    fn is_double_crossover(&self) -> bool {
        self.net.edge_tracks[self.e as usize] == 1
            && self.net.edge_recs[self.e as usize].is_crossover()
            && self.net.crossover(self.e).is_some_and(|run| {
                !run.chain.is_empty() && run.chain.iter().all(|h| self.net.edge_tracks[h.piece as usize] == 2)
            })
    }

    /// Whether this rail meets only 3+ track piece(s) (which send `shared_mid = 0`) at its `end` (0 a, 1 b).
    fn end_meets_multi(&self, end: usize) -> bool {
        let Some(slot) = self.net.edge_recs[self.e as usize].slot_of(self.key) else {
            return false;
        };
        let linked = self.net.linked_ends(self.e << 1 | end as u32, slot as usize);
        !linked.is_empty()
            && linked.into_iter().all(|(o, _)| {
                let d = o >> 1;
                d != self.e && self.net.edge_ok(d) && self.net.edge_tracks[d as usize] >= 3
            })
    }

    /// Whether this rail eases its `shared_mid` at `end` (0 a, 1 b) to match what the rail across the joint sends.
    fn has_end_fade(&self, end: usize) -> bool {
        match self.net.edge_tracks[self.e as usize] {
            1 if self.is_double_crossover() => self.end_meets_multi(end),
            1 => self.end_double(end).is_some(),
            2 => self.end_meets_multi(end),
            _ => false,
        }
    }

    fn base_shared_mid(&self, base: &SharedMidBase<'a>, sc: f64, len: f64, p: [f64; 3], across: [f64; 2]) -> f64 {
        match base {
            SharedMidBase::Zero => 0.0,
            SharedMidBase::TwoTrack(other) => {
                // Use stored_at for this piece's own rail so a lead-moved end still aims at the double's true middle.
                let mid_off = self.stored_at(sc).mid(other.off_at(sc));
                let (mx, my, _) = self.centre_at(sc).at_off(mid_off);
                self.double_mid_from(p, across, [mx, my])
            }
            SharedMidBase::Crossover { chain_len, spans } => {
                let s_chain = (sc / len) * *chain_len;
                let (span, r0, r1) = spans.iter().find(|(h, _, _)| s_chain < h.s1).or_else(|| spans.last()).unwrap();
                let hs = span.to_host(sc, len, *chain_len);
                let (x0, y0, _) = r0.pos_at(hs);
                let (x1, y1, _) = r1.pos_at(hs);
                self.double_mid_from(p, across, [0.5 * (x0 + x1), 0.5 * (y0 + y1)])
            }
        }
    }

    /// Resolve partner rail, host rails, and end-fade deltas once before sampling a row (`shared_mid_with`).
    /// Both ends anchor at `window` (`[lo, hi]`) and fade over `SHARED_MID_FADE_M.min(hi - lo)`: a targeted end
    /// aims at its target point, an untargeted piece end keeps `has_end_fade`, and an interior untargeted end is 0.
    pub(crate) fn shared_mid_ctx(&self, window: [f64; 2], targets: [Option<[f64; 2]>; 2]) -> SharedMid<'a> {
        let len = self.len();
        let [lo, hi] = [window[0].clamp(0.0, len), window[1].clamp(0.0, len)];
        let fade = SHARED_MID_FADE_M.min((hi - lo).max(0.0));
        let tracks = self.net.edge_tracks[self.e as usize];
        let base = if tracks == 2 {
            match self.net.edge_recs[self.e as usize].recs().iter().find(|t| t.key != self.key) {
                Some(other) => SharedMidBase::TwoTrack(self.net.rail(self.e, other.key)),
                None => SharedMidBase::Zero,
            }
        } else if tracks == 1 && self.is_double_crossover() && len > 0.0 {
            let spans = self.net.crossover(self.e).and_then(|run| {
                let (spans, chain_len) = run.spans(self.net);
                (chain_len > 0.0).then(|| {
                    spans
                        .into_iter()
                        .map(|span| {
                            let [r0, r1] = self.net.edge_recs[span.piece as usize].recs() else { return None };
                            Some((span, self.net.rail(span.piece, r0.key), self.net.rail(span.piece, r1.key)))
                        })
                        .collect::<Option<Vec<_>>>()
                        .map(|s| (chain_len, s))
                })?
            });
            match spans {
                Some((chain_len, spans)) => SharedMidBase::Crossover { chain_len, spans },
                None => SharedMidBase::Zero,
            }
        } else {
            SharedMidBase::Zero
        };
        let end_deltas = [0, 1].map(|end| {
            let s_end = if end == 0 { lo } else { hi };
            if let Some(target) = targets[end] {
                let p_end = self.point(s_end);
                let [tx, ty] = self.tangent(s_end, 1.0);
                let across = [-ty, tx];
                return self.double_mid_from(p_end, across, target) - self.base_shared_mid(&base, s_end, len, p_end, across);
            }
            if !self.at_piece_end([lo, hi], end) || !self.has_end_fade(end) {
                return 0.0;
            }
            let s_piece = if end == 0 { 0.0 } else { len };
            match &base {
                SharedMidBase::Zero => {
                    let Some((d, dw)) = self.end_double(end) else { return 0.0 };
                    let [r0, r1] = self.net.edge_recs[d as usize].recs() else { return 0.0 };
                    let ds = if dw == 0 { 0.0 } else { self.net.edge_len[d as usize] };
                    let (x0, y0, _) = self.net.rail(d, r0.key).pos_at(ds);
                    let (x1, y1, _) = self.net.rail(d, r1.key).pos_at(ds);
                    let p_end = self.point(s_piece);
                    let [tx, ty] = self.tangent(s_piece, 1.0);
                    self.double_mid_from(p_end, [-ty, tx], [0.5 * (x0 + x1), 0.5 * (y0 + y1)])
                }
                SharedMidBase::TwoTrack(_) | SharedMidBase::Crossover { .. } => {
                    let p_end = self.point(s_piece);
                    let [tx, ty] = self.tangent(s_piece, 1.0);
                    -self.base_shared_mid(&base, s_piece, len, p_end, [-ty, tx])
                }
            }
        });
        SharedMid { base, len, window: [lo, hi], fade, end_deltas }
    }

    /// Metres left of this rail toward its double's two-rail middle at chainage `s`, given precomputed `ctx`,
    /// drawn point `p` and left unit normal `across`.
    pub(crate) fn shared_mid_with(&self, ctx: &SharedMid<'a>, s: f64, p: [f64; 3], across: [f64; 2]) -> f64 {
        let sc = s.clamp(0.0, ctx.len);
        let base = self.base_shared_mid(&ctx.base, sc, ctx.len, p, across);
        let [d0, d1] = ctx.end_deltas;
        if d0 == 0.0 && d1 == 0.0 {
            return base;
        }
        if ctx.fade <= 0.0 {
            return base + 0.5 * (d0 + d1);
        }
        let w0 = (1.0 - (sc - ctx.window[0]) / ctx.fade).clamp(0.0, 1.0);
        let w1 = (1.0 - (ctx.window[1] - sc) / ctx.fade).clamp(0.0, 1.0);
        base + w0 * d0 + w1 * d1
    }

    /// Piece centre at already-clamped chainage `sc`, with heading trig and Mercator scale.
    pub fn centre_at(&self, sc: f64) -> RailCentre {
        let (x, y, th) = geom::pos_at(self.net.edge_pieces(self.e), sc);
        RailCentre { x, y, th, sin: th.sin(), cos: th.cos(), k: self.net.k_at(y) }
    }

    /// World plane position `(x, y, heading)` at chainage `s`, offset laterally by `off_at(s)`.
    pub fn pos_at(&self, s: f64) -> (f64, f64, f64) {
        let sc = s.clamp(0.0, self.len());
        self.centre_at(sc).at_off(self.off_at(sc))
    }

    /// World plane point `[x, y, height]` at chainage `s`.
    pub fn point(&self, s: f64) -> [f64; 3] {
        let sc = s.clamp(0.0, self.len());
        let (x, y, _) = self.pos_at(sc);
        [x, y, geom::height_at(self.net.edge_vert(self.e), sc)]
    }
}

/// Piece centre at a clamped chainage, shared when placing paired rails on the same piece.
#[derive(Clone, Copy)]
pub struct RailCentre {
    pub x: f64,
    pub y: f64,
    pub th: f64,
    pub sin: f64,
    pub cos: f64,
    pub k: f64,
}

impl RailCentre {
    /// World plane position `(x, y, heading)` at lateral offset `off` (m left looking a to b).
    pub fn at_off(self, off: LineOff) -> (f64, f64, f64) {
        let o = off.own_line_m() * self.k;
        (self.x - self.sin * o, self.y + self.cos * o, self.th)
    }
}

/// A drawn lead link: along `piece`, from its end `end` (0 a, 1 b) at `node`, from the track at offset `from`
/// at the node to the one at `to` (metres, `Track::off`); `single` the piece across it serves (a single, or one of a
/// multi-track junction's pieces), `track` that piece's track it leaves from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lead {
    pub node: u32,
    pub piece: u32,
    pub single: u32,
    pub track: TrackId,
    pub end: u8,
    pub from: LineOff,
    pub to: LineOff,
}

impl Network {
    pub(super) fn rail_hits(&self, e: u32, f: u32) -> Vec<(f64, f64, bool, f64, f64)> {
        let rails = |p: u32| self.edge_recs[p as usize].recs().iter()
            .map(|r| self.rail(p, r.key).chords(0.0, self.edge_len[p as usize])).collect::<Vec<_>>();
        let left = rails(e);
        let other = (e != f).then(|| rails(f));
        Self::chord_hits(&left, other.as_ref().unwrap_or(&left), e == f)
    }

    pub(super) fn chord_hits(left: &[Vec<geom::Piece>], right: &[Vec<geom::Piece>], same: bool) -> Vec<(f64, f64, bool, f64, f64)> {
        let mut out = vec![];
        let mut hits = vec![];
        for (i, p) in left.iter().enumerate() {
            for (j, q) in right.iter().enumerate().skip(if same { i } else { 0 }) {
                let moved = cross::same_copy(p, q);
                cross::intersect_alignments(p, moved.as_deref().unwrap_or(q), same && i == j, &mut hits);
                for (s, t, overlap) in hits.drain(..) {
                    if same && cross::near_diagonal(s, t) {
                        continue;
                    }
                    let (x, y, _) = geom::pos_at(p, s);
                    // A self-crossing's centre hit always lists the earlier chainage first.
                    let (s, t) = if same && s > t { (t, s) } else { (s, t) };
                    out.push((s, t, overlap, x, y));
                }
            }
        }
        out
    }

    fn new_rail(&self, e: u32, key: u8, own: LineOff) -> Rail<'_> {
        if !self.edge_ok(e) {
            return Rail { net: self, e, key, own: LineOff::ZERO, ends: [None; 2], spreads: None, pushes: vec![], plain: true };
        }
        let spreads = self.spread_all();
        let pushes: Vec<usize> = if spreads.pieces.contains(&e) {
            spreads.on(e).iter().copied().filter(|&i| spreads.pushes[i].1.key == key).collect()
        } else {
            vec![]
        };
        let mut rail = self.rail_without_pushes(e, key, own);
        if !pushes.is_empty() {
            rail.plain = false;
            rail.spreads = Some(spreads);
            rail.pushes = pushes;
        }
        rail
    }

    /// Compiled track `t`, as drawn (`Rail`).
    pub fn track_rail(&self, t: TrackId) -> Rail<'_> {
        let tr = self.track(t);
        self.new_rail(tr.piece, tr.key, tr.off)
    }

    /// Track `key` on piece `e`, as drawn (`Rail`); a dead piece gives a plain rail at 0.
    pub fn rail(&self, e: u32, key: u8) -> Rail<'_> {
        let own = if self.edge_ok(e) { self.track_own(e, key) } else { LineOff::ZERO };
        self.new_rail(e, key, own)
    }

    /// T-5168: how far active station spreads (other than `exclude`) push track `key` of piece `e` aside
    /// at chainage `s` (ground m, left looking a to b), following each S-curve smoothly (`push_at`).
    pub fn spread_push_at(&self, e: u32, key: u8, s: f64, exclude: &[u32]) -> LineOff {
        self.rail(e, key).push_excluding(s, exclude)
    }

    /// Track `key`'s laid offset (own + stored profile, without reading station spreads) at chainage `s` on piece `e`.
    pub fn track_laid_at(&self, e: u32, key: u8, s: f64) -> LineOff {
        if !self.edge_ok(e) {
            return LineOff::ZERO;
        }
        laid_off(self, e, key, self.track_own(e, key), s)
    }

    pub(super) fn linked_rail_source(&self, c: u32) -> Option<(u32, u8)> {
        let e = c >> 1;
        if !self.edge_ok(e) {
            return None;
        }
        let [r] = self.edge_recs[e as usize].recs() else { return None };
        if !r.join[(c & 1) as usize].is_link() {
            return None;
        }
        let mut wide = self.linked_ends(c, 0).into_iter().filter(|&(o, slot)| {
            let oe = o >> 1;
            self.edge_ok(oe) && {
                let recs = self.edge_recs[oe as usize].recs();
                recs.len() >= 2 && slot < recs.len()
            }
        });
        let (o, slot) = wide.next()?;
        wide.next().is_none().then(|| (o, self.edge_recs[(o >> 1) as usize].recs()[slot].key))
    }

    /// Old saves drew a single's linked ends over its existing profile and station pushes.
    pub(super) fn old_link_targets(&self, e: u32) -> [Option<LineOff>; 2] {
        [0, 1].map(|w| {
            let (o, okey) = self.linked_rail_source(e << 1 | w)?;
            let n = self.end_node(e, w);
            Some(self.off_across(n, o, self.rail(o >> 1, okey).stored_at(self.port_s(n, o)), e << 1 | w))
        })
    }

    pub(super) fn store_linked_ends(&mut self) {
        use super::lateral::{q, q64, TrackEase};

        for e in 0..self.edge_count() as u32 {
            let i = e as usize;
            if !self.edge_ok(e) || self.edge_tracks[i] != 1 {
                continue;
            }
            let targets = self.old_link_targets(e);
            if targets == [None; 2] {
                continue;
            }
            let key = self.edge_recs[i].recs()[0].key;
            let rail = self.rail(e, key);
            let len = rail.len();
            let d = [0, 1].map(|k| targets[k].map_or(LineOff::ZERO, |v| LineOff::left(v.gap(rail.stored_at(k as f64 * len)))));
            let (shape, reach) = old_ramp(1, d, len);
            let ramp = TrackEase::stored(key, d.map(|v| q(v.own_line_m())), [0, q64(len)], reach.map(q64), shape);
            if !ramp.is_zero() {
                let mut records = self.edge_recs[i].eases().to_vec();
                records.push(ramp);
                self.edge_recs[i].set_eases(records);
                self.touch.edges.push(e);
            }
        }
        let touched = self.take_touch();
        if !touched.is_empty() {
            self.derive(&touched);
        }
        self.links_old = false;
    }

    /// Node order excludes station pushes. Looking up spreads
    /// here would also rebuild the whole spread index during trial edits.
    pub(super) fn node_rail(&self, t: TrackId) -> Rail<'_> {
        let tr = self.track(t);
        self.rail_without_pushes(tr.piece, tr.key, tr.off)
    }

    fn rail_without_pushes(&self, e: u32, key: u8, own: LineOff) -> Rail<'_> {
        let plain = !self.edge_recs[e as usize].has_ease(key);
        Rail { net: self, e, key, own, ends: [None; 2], spreads: None, pushes: vec![], plain }
    }

    /// Compiled track `t`'s unpushed end offsets at its piece's a and b; None for an id no live piece holds.
    pub fn track_end_offs(&self, t: TrackId) -> Option<[LineOff; 2]> {
        let tr = self.track(t);
        if !self.edge_ok(tr.piece) {
            return None;
        }
        let r = self.track_rail(t);
        Some([r.unpushed_at(0.0), r.unpushed_at(r.len())])
    }

    /// Track `key`'s base offset on piece `e`: its compiled track's, else its slot's.
    pub fn track_own(&self, e: u32, key: u8) -> LineOff {
        match self.piece_tracks(e).find(|&t| self.track(t).key == key) {
            Some(t) => self.track(t).off,
            None => {
                let recs = &self.edge_recs[e as usize];
                recs.slot_of(key).map_or(LineOff::ZERO, |slot| recs.slot_off_m(slot as usize))
            }
        }
    }

    /// T-5168: the drawn lateral offset (ground m, left looking a to b) of track `key` on piece `e` at chainage `s`:
    /// base offset + stored profile + station spread, as `rail_polylines` draws it.
    pub fn track_off_at(&self, e: u32, key: u8, s: f64) -> LineOff {
        self.rail(e, key).off_at(s)
    }

    /// T-5168: drawn lateral offsets of every slot of piece `e` at chainage `s`.
    pub fn slot_offs_at(&self, e: u32, s: f64) -> Vec<LineOff> {
        if !self.edge_ok(e) {
            return vec![];
        }
        self.edge_recs[e as usize].recs().iter().map(|r| self.rail(e, r.key).off_at(s)).collect()
    }

    #[cfg(test)]
    pub(crate) fn slot_offs_m(&self, e: u32, s: f64) -> Vec<f64> {
        self.slot_offs_at(e, s).into_iter().map(|o| o.own_line_m()).collect()
    }

    /// I-6028 (R37): where the reshape square of each interior vertex of `verts` (piece `e`'s control polygon, fitted
    /// as `fit`) sits, as plane x, y pairs: the vertex moved along its legs' mitre by the middle of the piece's drawn
    /// tracks at that corner, so the square sits on the drawn middle as the ghost and the rails draw it. A corner's
    /// chainage is its share of `fit.len` taken on `e` as laid, which is the same number when `e` holds this shape.
    pub fn corner_spots(&self, e: u32, verts: &[geom::Corner], fit: &geom::Fit) -> Vec<f64> {
        let n = verts.len();
        let mut out = Vec::with_capacity(2 * n.saturating_sub(2));
        let busway = self.edge_ok(e) && self.edge_kind[e as usize].is_busway();
        for k in 1..n.saturating_sub(1) {
            let (p, a, b) = (verts[k], verts[k - 1], verts[k + 1]);
            let s = if fit.len > 0.0 && self.edge_ok(e) { fit.vert_s.get(k).copied().unwrap_or(0.0) / fit.len * self.edge_len[e as usize] } else { 0.0 };
            // busways are drawn on their centre line (`preview_route_pieces`, `rail_polylines`)
            let offs = if busway { vec![] } else { self.slot_offs_at(e, s) };
            let mid = offs.iter().map(|o| o.own_line_m()).reduce(f64::min).zip(offs.iter().map(|o| o.own_line_m()).reduce(f64::max)).map_or(0.0, |(lo, hi)| (lo + hi) / 2.0);
            let (mx, my) = mitre(a, p, b).unwrap_or((0.0, 0.0));
            let o = mid * self.k_at(p.y);
            out.extend([p.x + mx * o, p.y + my * o]);
        }
        out
    }

    /// T-5168: world plane position `(x, y, heading)` of track `key` on piece `e` at chainage `s`,
    /// offset laterally by `track_off_at(e, key, s)`.
    pub fn track_pos_at(&self, e: u32, key: u8, s: f64) -> (f64, f64, f64) {
        self.rail(e, key).pos_at(s)
    }
}

/// The mitre at `p` between legs `a`-`p` and `p`-`b`: the sum of the legs' left normals (as `track_pos_at` offsets)
/// over `1 + n0·n1`, so a lateral offset `o` along it lands `o` from both legs; capped at length 4. None where a leg
/// has no length or the legs nearly fold back.
fn mitre(a: geom::Corner, p: geom::Corner, b: geom::Corner) -> Option<(f64, f64)> {
    let (dx0, dy0, dx1, dy1) = (p.x - a.x, p.y - a.y, b.x - p.x, b.y - p.y);
    let (l0, l1) = (dx0.hypot(dy0), dx1.hypot(dy1));
    if !(l0 > 1e-9 && l1 > 1e-9) {
        return None;
    }
    let (nx0, ny0, nx1, ny1) = (-dy0 / l0, dx0 / l0, -dy1 / l1, dx1 / l1);
    let c = 1.0 + nx0 * nx1 + ny0 * ny1;
    if c <= 1e-3 {
        return None;
    }
    let (mx, my) = ((nx0 + nx1) / c, (ny0 + ny1) / c);
    let l = mx.hypot(my);
    Some(if l > 4.0 { (mx * 4.0 / l, my * 4.0 / l) } else { (mx, my) })
}
