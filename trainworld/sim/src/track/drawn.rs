//! Where each track is drawn (T-3444 stage 3d, notes/T-3955.md): every track at its own offset from its piece's centre
//! line, and at each end the offset where it meets the tracks it connects to across the node, from the compile's moves
//! and the piece end's join. The map draws from these and works out nothing at nodes itself.
//!
//! The rule at a node, in this order:
//! - **Join**: single track whose end has a join that counts (`join_away`) meets the double's track the join names.
//! - **One-way leg**: one-way single track at a junction meets the track its trains come from or go to: the one track
//!   its moves reach on the piece across the node it runs most nearly straight into. So does single track linked by
//!   hand there (`Join::Link`, T-4067), at any node, whichever way it runs.
//! - **Merge**: where double track's tracks connect across the node only to single track that was not drawn onto one
//!   of its tracks, its tracks meet that single track's line (the old automatic merge, which old saves keep until
//!   stage 3e's tools stop making it).
//! - **Single lead**: a two-way single drawn onto one track that also connects to the double's other track (the
//!   compile gives it both) has that move drawn as a lead, along the double from the one track to the other.
//! - **Base offset**: single track with its own offset (`TrackRec::off`, T-4727) meeting single track on another line
//!   across the node meets it on the node's point.
//!
//! Offsets are metres, positive to the left looking from the piece's a to its b, as `Track::off`. Ends are drawn at
//! the node's point: a piece end's place across the node (`TrackEnd::pos`, rank spacing included) is for crossing
//! tests only.

use super::compile::{TrackId, WAY_AB, WAY_BA};
use super::geom;
use super::net::{push_at, Network};
use super::params::{EASE_M, LEG_REACH_M, TAPER_M, TRACK_PITCH_M};

/// T-5168: smoothstep on [0, 1], matching `network.ts::smoothUnit`.
#[inline]
fn smooth_unit(x: f64) -> f64 {
    let t = x.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// T-5121 / T-5168: whether a single-track piece eases as one full-length smooth S (crossover or parting S):
/// both ends sit on opposite sides of its base offset `own` (`network.ts::isFullS`).
#[inline]
pub fn is_full_s(n_tracks: usize, own: f64, end_a: f64, end_b: f64) -> bool {
    n_tracks == 1 && (end_a - own) * (end_b - own) < -1e-6
}

/// T-5401: unified offset ease/taper evaluator for a track at chainage `s`, given per-end amplitudes `d`,
/// origin chainages `pos`, and ramp lengths `rlen` (all in ground m). Works identically for default unsplit
/// pieces (`pos = [0, len]`, `rlen = [lt, lt]` or `[ls, ls]`) and split pieces (`pos` shifted by `-len1`).
#[inline]
pub fn ease_value(n_tracks: usize, d: [f64; 2], pos: [f64; 2], rlen: [f64; 2], s: f64) -> f64 {
    let mut o = 0.0;
    if d[0].abs() > 1e-9 && rlen[0] > 0.0 {
        let u = (s - pos[0]) / rlen[0];
        o += d[0] * if n_tracks == 1 { 1.0 - smooth_unit(u) } else { (1.0 - u).clamp(0.0, 1.0) };
    }
    if d[1].abs() > 1e-9 && rlen[1] > 0.0 {
        let u = (pos[1] - s) / rlen[1];
        o += d[1] * if n_tracks == 1 { 1.0 - smooth_unit(u) } else { (1.0 - u).clamp(0.0, 1.0) };
    }
    o
}

/// Unified end-ease / taper ramp lengths `[len_a, len_b]` for a track with end deltas `d = [da, db]`
/// on a piece of length `len` m (`n_tracks == 1`: smoothstep over `EASE_M`, or full-length S when
/// `da * db < 0`; `n_tracks >= 2`: linear taper over `TAPER_M` at each end when `len >= 2 * TAPER_M`,
/// full-piece linear interpolation `[len, len]` when both ends taper on a short piece `len < 2 * TAPER_M`,
/// or `TAPER_M.min(len)` when only one end tapers). Mirrors `trackStrokes.ts::taperLens`.
#[inline]
pub fn taper_lens(n_tracks: usize, d: [f64; 2], len: f64) -> [f64; 2] {
    let has_a = d[0].abs() > 1e-6;
    let has_b = d[1].abs() > 1e-6;
    if (!has_a && !has_b) || len <= 0.0 {
        return [0.0, 0.0];
    }
    if n_tracks == 1 {
        let r = if d[0] * d[1] < -1e-6 { len } else { EASE_M.min(len) };
        [if has_a { r } else { 0.0 }, if has_b { r } else { 0.0 }]
    } else if has_a && has_b {
        let r = if len < 2.0 * TAPER_M { len } else { TAPER_M };
        [r, r]
    } else {
        let r = TAPER_M.min(len);
        [if has_a { r } else { 0.0 }, if has_b { r } else { 0.0 }]
    }
}

/// T-5168: a track's eased offset (without station spreads) at chainage `s` on a piece `len` m long
/// with `n_tracks` tracks, base offset `own` and drawn end offsets `end_a`, `end_b` (ground m, left a->b),
/// matching `network.ts::easedAlong`.
pub fn eased_off_at(n_tracks: usize, own: f64, end_a: f64, end_b: f64, s: f64, len: f64) -> f64 {
    let (da, db) = (end_a - own, end_b - own);
    if da.abs() <= 1e-9 && db.abs() <= 1e-9 {
        return own;
    }
    let rlen = taper_lens(n_tracks, [da, db], len);
    own + ease_value(n_tracks, [da, db], [0.0, len], rlen, s)
}

/// T-3120 / T-5171: neighbouring piece geometry holding a single track's shifted end off its centre line near a
/// shallow junction (`LEG_REACH_M`), matching `network.ts::heldAt`.
#[derive(Clone, Debug)]
pub(crate) struct HeldNear {
    pts: Vec<[f64; 2]>,
    tracks: u8,
}

#[derive(Clone, Debug)]
pub(crate) struct Held {
    ends: [Vec<HeldNear>; 2],
}

fn dist_to_xy(pts: &[[f64; 2]], x: f64, y: f64) -> f64 {
    let mut best = f64::INFINITY;
    for w in pts.windows(2) {
        let (ax, ay) = (w[0][0], w[0][1]);
        let (dx, dy) = (w[1][0] - ax, w[1][1] - ay);
        let l2 = dx * dx + dy * dy;
        let t = if l2 > 0.0 { (((x - ax) * dx + (y - ay) * dy) / l2).clamp(0.0, 1.0) } else { 0.0 };
        best = best.min((ax + dx * t - x).hypot(ay + dy * t - y));
    }
    best
}

/// T-3120 / T-5171: how far a single track's shifted end is held off its base offset `own` at `(x, y)`, chainage `s`
/// along a piece `len` m long (`k = net.k_at(y)`), matching `network.ts::holdAt`.
pub(crate) fn hold_off(held: &Held, own: f64, ends: [f32; 2], s: f64, len: f64, x: f64, y: f64, k: f64) -> f64 {
    let half_gap = TRACK_PITCH_M / 2.0;
    let mut o = 0.0;
    for end in 0..2 {
        let near = &held.ends[end];
        let d = if end == 0 { s } else { len - s };
        let ea = if ends[end].is_finite() { ends[end] as f64 } else { own };
        let e = ea - own;
        if near.is_empty() || e.abs() <= 1e-9 || d > LEG_REACH_M {
            continue;
        }
        let mut m = 0.0f64;
        for q in near {
            let g = dist_to_xy(&q.pts, x, y) / k;
            m = m.max(if q.tracks >= 2 { (q.tracks - 1) as f64 * half_gap - g } else { half_gap - g / 2.0 });
        }
        let t = ((LEG_REACH_M - d) / (0.2 * LEG_REACH_M)).clamp(0.0, 1.0);
        let far = if len > 0.0 && len < LEG_REACH_M { smooth_unit((d / len - 0.5) / 0.5) } else { 0.0 };
        o += e.signum() * e.abs().min(m.max(0.0) * smooth_unit(t) * (1.0 - far));
    }
    o
}

/// A drawn single-lead link: along `piece`, from its end `end` (0 a, 1 b) at `node`, from the track at offset `from`
/// at the node to the one at `to` (metres, `Track::off`); `single` the single track's piece it serves.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lead {
    pub node: u32,
    pub piece: u32,
    pub single: u32,
    pub end: u8,
    pub from: f32,
    pub to: f32,
}

impl Network {
    /// T-3120 / T-5171: neighbouring tracks leaving the same node within 60° on the side a single track's shifted end
    /// eases toward (`network.ts::heldAt`), skipped for full-S crossovers/partings and strictly excluding collinear edges.
    pub(crate) fn held_for(&self, e: u32, own: f64, ends: [f32; 2]) -> Option<Held> {
        if !self.edge_ok(e) || self.edge_tracks[e as usize] != 1 || self.edge_kind[e as usize].is_busway() {
            return None;
        }
        let ea = if ends[0].is_finite() { ends[0] as f64 } else { own };
        let eb = if ends[1].is_finite() { ends[1] as f64 } else { own };
        if ((ea - own).abs() <= 1e-9 && (eb - own).abs() <= 1e-9) || is_full_s(1, own, ea, eb) {
            return None;
        }
        let dir_of = |edge: u32, from_a: bool| -> Option<(f64, f64)> {
            let pcs = self.edge_pieces(edge);
            let len = self.edge_len[edge as usize];
            if pcs.is_empty() || len <= 1e-9 {
                return None;
            }
            let (s0, s1) = if from_a { (0.0, len.min(20.0)) } else { (len, (len - 20.0).max(0.0)) };
            let (x0, y0, _) = geom::pos_at(pcs, s0);
            let (x1, y1, _) = geom::pos_at(pcs, s1);
            let d = (x1 - x0).hypot(y1 - y0);
            (d > 1e-9).then_some(((x1 - x0) / d, (y1 - y0) / d))
        };
        let from_node = |edge: u32, from_a: bool| -> Vec<[f64; 2]> {
            let pcs = self.edge_pieces(edge);
            let len = self.edge_len[edge as usize];
            let reach = (1.5 * LEG_REACH_M).min(len);
            let steps = (reach / 10.0).ceil().max(1.0) as usize;
            (0..=steps)
                .map(|j| {
                    let d = reach * j as f64 / steps as f64;
                    let s = if from_a { d } else { (len - d).max(0.0) };
                    let (x, y, _) = geom::pos_at(pcs, s);
                    [x, y]
                })
                .collect()
        };
        let mut out = [vec![], vec![]];
        let mut any = false;
        let shifts = [ea - own, eb - own];
        let nodes = [self.edge_a[e as usize], self.edge_b[e as usize]];
        let cos60 = (std::f64::consts::PI / 3.0).cos();
        for end in 0..2 {
            let shift = shifts[end];
            if shift.abs() <= 1e-9 {
                continue;
            }
            let Some(me) = dir_of(e, end == 0) else { continue };
            let out_left = if end == 0 { shift > 0.0 } else { shift < 0.0 };
            let node = nodes[end];
            if !self.node_ok(node) {
                continue;
            }
            for &c in self.node_ports[node as usize].ends() {
                let (other, w) = (c >> 1, (c & 1) as usize);
                if other == e || !self.edge_ok(other) {
                    continue;
                }
                let Some(d) = dir_of(other, w == 0) else { continue };
                if d.0 * me.0 + d.1 * me.1 <= cos60 {
                    continue;
                }
                // World coords have y north: `cross < 0` is strictly to the ground's right of `me`, `cross > 0` strictly left.
                let cross = me.0 * d.1 - me.1 * d.0;
                if if out_left { cross >= -1e-6 } else { cross <= 1e-6 } {
                    continue;
                }
                out[end].push(HeldNear { pts: from_node(other, w == 0), tracks: self.edge_tracks[other as usize] });
                any = true;
            }
        }
        any.then_some(Held { ends: out })
    }

    /// T-5168: how far active station spreads (other than `exclude`) push track `key` of piece `e` aside
    /// at chainage `s` (ground m, left looking a to b), following each S-curve smoothly (`push_at`).
    pub fn spread_push_at(&self, e: u32, key: u8, s: f64, exclude: &[u32]) -> f64 {
        if !self.edge_ok(e) {
            return 0.0;
        }
        let len = self.edge_len[e as usize];
        let sc = s.clamp(0.0, len);
        let spreads = self.spread_all();
        if !spreads.pieces.contains(&e) {
            return 0.0;
        }
        spreads
            .pushes
            .iter()
            .filter(|(n, p)| p.piece == e && p.key == key && !exclude.contains(n))
            .map(|(_, p)| push_at(p, sc, len))
            .sum()
    }

    /// T-5401: track `key`'s eased offset (without station spreads) at chainage `s` on piece `e`, combining
    /// any stored `TrackEase` (split-invariant) with `drawn_at` end offsets `ends`.
    pub fn track_ease_off(&self, e: u32, key: u8, own: f64, ends: [f32; 2], s: f64) -> f64 {
        let len = self.edge_len[e as usize];
        let n = self.edge_tracks[e as usize] as usize;
        let ea = if ends[0].is_finite() { ends[0] as f64 } else { own };
        let eb = if ends[1].is_finite() { ends[1] as f64 } else { own };
        if let Some(te) = self.edge_recs[e as usize].ease_of(key) {
            let (td, tp, tl) = (te.d_m(), te.pos_m(), te.len_m());
            let base = ease_value(n, td, tp, tl, s);
            let extra_a = (ea - own) - ease_value(n, td, tp, tl, 0.0);
            let extra_b = (eb - own) - ease_value(n, td, tp, tl, len);
            if extra_a.abs() <= 1e-4 && extra_b.abs() <= 1e-4 {
                return own + base;
            }
            let def_rlen = taper_lens(n, [extra_a, extra_b], len);
            return own + base + ease_value(n, [extra_a, extra_b], [0.0, len], def_rlen, s);
        }
        eased_off_at(n, own, ea, eb, s, len)
    }

    /// T-5401: snapshot piece `e`'s current effective `TrackEase`s (stored if already present, else captured from
    /// `drawn_tracks_for`) for splitting at `piece_len` m without moving any rail.
    pub fn effective_eases(&self, e: u32, piece_len: f64) -> Vec<super::tracks::TrackEase> {
        if !self.edge_ok(e) {
            return vec![];
        }
        let stored = self.edge_recs[e as usize].eases();
        if !stored.is_empty() {
            return stored.to_vec();
        }
        if self.edge_pieces(e).is_empty() || piece_len <= 1e-6 {
            return vec![];
        }
        let n = self.edge_tracks[e as usize] as usize;
        let drawn = self.drawn_tracks_for(&[e]);
        let mut out = vec![];
        for t in self.piece_tracks(e) {
            let tr = self.track(t);
            let own = tr.off as f64;
            let ends = drawn.get(&t).copied().unwrap_or([tr.off; 2]);
            let ea = if ends[0].is_finite() { ends[0] as f64 } else { own };
            let eb = if ends[1].is_finite() { ends[1] as f64 } else { own };
            let (da, db) = (ea - own, eb - own);
            if da.abs() > 1e-5 || db.abs() > 1e-5 {
                let rlen = taper_lens(n, [da, db], piece_len);
                if rlen[0] > 1e-6 || rlen[1] > 1e-6 {
                    out.push(super::tracks::TrackEase::from_m(tr.key, [da, db], [0.0, piece_len], rlen));
                }
            }
        }
        out
    }

    /// T-5168 / T-5171: the exact visually drawn lateral offset (ground m, left looking a to b) of compiled track `t`
    /// on piece `e` at chainage `s`, given its precomputed drawn end offsets `ends` and optional shallow-junction
    /// `held`: base + end easing (or hold) + station spread, matching `network.ts::offsetAlong` / `trackPoints`.
    pub(crate) fn track_off_with_held(&self, e: u32, t: TrackId, ends: [f32; 2], held: Option<&Held>, s: f64) -> f64 {
        let tr = self.track(t);
        let len = self.edge_len[e as usize];
        let sc = s.clamp(0.0, len);
        let own = tr.off as f64;
        let eased = self.track_ease_off(e, tr.key, own, ends, sc);
        let base = if let Some(h) = held {
            let (x, y, _) = geom::pos_at(self.edge_pieces(e), sc);
            let k = self.k_at(y);
            let a = eased - own;
            let ho = hold_off(h, own, ends, sc, len, x, y, k);
            own + if ho.abs() > a.abs() { ho } else { a }
        } else {
            eased
        };
        base + self.spread_push_at(e, tr.key, sc, &[])
    }

    /// T-5168 / T-5171: the exact visually drawn lateral offset (ground m, left looking a to b) of compiled track `t`
    /// on piece `e` at chainage `s`, given its precomputed drawn end offsets `ends`: base + end easing (with
    /// shallow-junction hold) + station spread, matching `network.ts::trackPoints`.
    pub fn track_off_with(&self, e: u32, t: TrackId, ends: [f32; 2], s: f64) -> f64 {
        let own = self.track(t).off as f64;
        let held = self.held_for(e, own, ends);
        self.track_off_with_held(e, t, ends, held.as_ref(), s)
    }

    /// T-5168: the exact visually drawn lateral offset (ground m, left looking a to b) of track `key`
    /// on piece `e` at chainage `s`: base offset + end easing (`drawn_tracks_for`) + station spread (`spread_push_at`),
    /// matching `network.ts::offsetAlong`.
    pub fn track_off_at(&self, e: u32, key: u8, s: f64) -> f64 {
        if !self.edge_ok(e) {
            return 0.0;
        }
        let len = self.edge_len[e as usize];
        let sc = s.clamp(0.0, len);
        match self.piece_tracks(e).find(|&t| self.track(t).key == key) {
            Some(t) => {
                let own = self.track(t).off;
                let drawn = self.drawn_tracks_for(&[e]);
                let ends = drawn.get(&t).copied().unwrap_or([own; 2]);
                self.track_off_with(e, t, ends, sc)
            }
            None => {
                let recs = &self.edge_recs[e as usize];
                let own = recs.slot_of(key).map_or(0.0, |slot| recs.slot_off_m(slot as usize));
                own + self.spread_push_at(e, key, sc, &[])
            }
        }
    }

    /// T-5168: visually drawn lateral offsets (ground m, left looking a to b) of every slot of piece `e` at chainage `s`,
    /// computing `drawn_tracks_for(&[e])` once for the piece.
    pub fn slot_offs_at(&self, e: u32, s: f64) -> Vec<f64> {
        if !self.edge_ok(e) {
            return vec![];
        }
        let len = self.edge_len[e as usize];
        let sc = s.clamp(0.0, len);
        let recs = self.edge_recs[e as usize].recs();
        let drawn = self.drawn_tracks_for(&[e]);
        recs.iter()
            .enumerate()
            .map(|(i, r)| match self.piece_tracks(e).find(|&t| self.track(t).key == r.key) {
                Some(t) => {
                    let ends = drawn.get(&t).copied().unwrap_or([self.track(t).off; 2]);
                    self.track_off_with(e, t, ends, sc)
                }
                None => self.edge_recs[e as usize].slot_off_m(i) + self.spread_push_at(e, r.key, sc, &[]),
            })
            .collect()
    }

    /// T-5168: world plane position `(x, y, heading)` of track `key` on piece `e` at chainage `s`,
    /// offset laterally by `track_off_at(e, key, s)`.
    pub fn track_pos_at(&self, e: u32, key: u8, s: f64) -> (f64, f64, f64) {
        let len = self.edge_len[e as usize];
        let sc = s.clamp(0.0, len);
        let (x, y, th) = geom::pos_at(self.edge_pieces(e), sc);
        let o = self.track_off_at(e, key, sc) * self.k_at(y);
        (x - th.sin() * o, y + th.cos() * o, th)
    }

    /// Initial drawn end offsets `[end_a, end_b]` for compiled track `t` from its base offset plus any stored `TrackEase`.
    fn init_drawn_ends(&self, t: TrackId) -> [f32; 2] {
        let tr = self.track(t);
        if tr.piece == u32::MAX {
            return [f32::NAN; 2];
        }
        let e = tr.piece;
        if let Some(te) = self.edge_recs[e as usize].ease_of(tr.key) {
            let own = tr.off as f64;
            let len = self.edge_len[e as usize];
            let n = self.edge_tracks[e as usize] as usize;
            let (d, p, l) = (te.d_m(), te.pos_m(), te.len_m());
            return [(own + ease_value(n, d, p, l, 0.0)) as f32, (own + ease_value(n, d, p, l, len)) as f32];
        }
        [tr.off; 2]
    }

    /// Per track id, the offset it is drawn at where it meets the node at its piece's end a and end b (its own
    /// offset where nothing moves it; `f32::NAN` for an id no live piece holds), and the single-lead links.
    pub fn drawn_tracks(&self) -> (Vec<[f32; 2]>, Vec<Lead>) {
        let mut at: Vec<[f32; 2]> = (0..self.track_id_count()).map(|t| self.init_drawn_ends(TrackId(t as u32))).collect();
        let mut leads = vec![];
        for n in 0..self.node_count() as u32 {
            if self.node_ok(n) && self.node_ports[n as usize].n >= 2 {
                self.drawn_at(n, &mut at, &mut leads);
            }
        }
        (at, leads)
    }

    /// T-5128: `drawn_tracks` restricted to the tracks of `pieces`, visiting only their endpoint nodes (O(1) per preview
    /// instead of scanning every node and track in the network).
    pub fn drawn_tracks_for(&self, pieces: &[u32]) -> std::collections::HashMap<TrackId, [f32; 2]> {
        let mut at = std::collections::HashMap::new();
        let mut nodes = Vec::with_capacity(pieces.len() * 2);
        for &e in pieces {
            if !self.edge_ok(e) {
                continue;
            }
            for t in self.piece_tracks(e) {
                at.entry(t).or_insert_with(|| self.init_drawn_ends(t));
            }
            for n in [self.edge_a[e as usize], self.edge_b[e as usize]] {
                if self.node_ok(n) && self.node_ports[n as usize].n >= 2 && !nodes.contains(&n) {
                    nodes.push(n);
                }
            }
        }
        let mut leads = vec![];
        for n in nodes {
            for &c in self.node_ports[n as usize].ends() {
                for t in self.piece_tracks(c >> 1) {
                    at.entry(t).or_insert_with(|| self.init_drawn_ends(t));
                }
            }
            self.drawn_at(n, &mut at, &mut leads);
        }
        at
    }

    fn drawn_at<M: DrawnEnds>(&self, n: u32, at: &mut M, leads: &mut Vec<Lead>) {
        let p = self.node_ports[n as usize];
        let k = p.n as usize;
        let piece = |j: usize| p.end[j] >> 1;
        let end = |j: usize| (p.end[j] & 1) as usize;
        let single = |j: usize| self.edge_tracks[piece(j) as usize] == 1;
        // every rule starts from single track, a track linked onto one of a wider piece (T-4674), or two pieces of the
        // same count with different track spacing/spread/ease meeting end to end (T-4865, T-5343, T-5401)
        let linked = |j: usize| self.piece_tracks(piece(j)).any(|t| self.track(t).linked[end(j)]);
        let spreads = self.spread_all();
        let has_shift = |j: usize| {
            let e = piece(j);
            self.edge_recs[e as usize].recs().iter().any(|r| r.off.is_some())
                || !self.edge_recs[e as usize].eases().is_empty()
                || spreads.pieces.contains(&e)
        };
        let has_spaced = (0..k).any(|j0| {
            self.edge_tracks[piece(j0) as usize] >= 2
                && (j0 + 1..k).any(|j1| {
                    p.side[j0] != p.side[j1]
                        && self.edge_tracks[piece(j0) as usize] == self.edge_tracks[piece(j1) as usize]
                        && (has_shift(j0) || has_shift(j1))
                })
        });
        let any_active = (0..k).any(|j| single(j) || linked(j));
        if !any_active && !has_spaced {
            return;
        }
        let push_of = |j: usize, t: TrackId| -> f32 {
            let e = piece(j);
            if !spreads.pieces.contains(&e) {
                return 0.0;
            }
            let len = self.edge_len[e as usize];
            let s = if end(j) == 0 { 0.0 } else { len };
            let key = self.track(t).key;
            spreads.pushes.iter().filter(|(_, q)| q.piece == e && q.key == key).map(|(_, q)| push_at(q, s, len)).sum::<f64>() as f32
        };
        // a track's offset as seen along the node's heading is `sign * off` (as `compile_node` places them)
        let sign = |j: usize| if (p.end[j] & 1 == 0) == (p.side[j] == 1) { 1.0f32 } else { -1.0 };
        let mut heads = [0.0f64; super::net::MAX_PORTS];
        if any_active || k > 2 {
            for (j, h) in heads.iter_mut().enumerate().take(k) {
                let pcs = self.edge_pieces(piece(j));
                *h = if end(j) == 0 { geom::pos_at(pcs, 0.0).2 } else { geom::pos_at(pcs, self.edge_len[piece(j) as usize]).2 + std::f64::consts::PI };
            }
        }
        let heading = |j: usize| heads[j];
        let straightest = |j: usize, of: &mut dyn Iterator<Item = usize>| {
            let h = heading(j);
            of.max_by(|&a, &b| (-(heading(a) - h).cos()).total_cmp(&-(heading(b) - h).cos()))
        };
        // T-5401: align continuing same-count multi-track pairs across the node regardless of `k` or `any_active`
        // (e.g. when a crossover or branch joins at the node), before single/linked rules read their offsets.
        if has_spaced {
            let side_tracks = |at: &M, j: usize| {
                let s = sign(j);
                let mut v: Vec<(TrackId, f32)> = self.piece_tracks(piece(j)).map(|t| (t, s * (at.get(t, end(j)) + push_of(j, t)))).collect();
                v.sort_by(|a, b| b.1.total_cmp(&a.1));
                v
            };
            let pairs: Vec<(usize, usize)> = if k == 2 {
                vec![(0, 1)]
            } else {
                let mut ps = vec![];
                for j0 in 0..k {
                    let n0 = self.edge_tracks[piece(j0) as usize];
                    if n0 < 2 {
                        continue;
                    }
                    let Some(j1) = straightest(
                        j0,
                        &mut (0..k).filter(|&q| p.side[q] != p.side[j0] && self.edge_tracks[piece(q) as usize] == n0),
                    ) else {
                        continue;
                    };
                    if j0 >= j1 {
                        continue;
                    }
                    let back = straightest(
                        j1,
                        &mut (0..k).filter(|&q| p.side[q] != p.side[j1] && self.edge_tracks[piece(q) as usize] == n0),
                    );
                    if back == Some(j0) && (has_shift(j0) || has_shift(j1)) {
                        ps.push((j0, j1));
                    }
                }
                ps
            };
            for (j0, j1) in pairs {
                let (v0, v1) = (side_tracks(at, j0), side_tracks(at, j1));
                for ((t0, o0), (t1, o1)) in v0.iter().zip(&v1) {
                    if (o0 - o1).abs() > 1e-3 {
                        let p0 = push_of(j0, *t0);
                        let p1 = push_of(j1, *t1);
                        let e0 = self.edge_recs[piece(j0) as usize].ease_of(self.track(*t0).key).is_some();
                        let e1 = self.edge_recs[piece(j1) as usize].ease_of(self.track(*t1).key).is_some();
                        // Keep a spread station track fixed, else a track with a stored ease, else built, else earlier piece
                        // so whichever piece is placed second tapers to meet existing rails without moving them (T-5230, T-5343, T-5401).
                        if p0.abs() > 1e-3 && p1.abs() <= 1e-3 {
                            at.set(*t1, end(j1), sign(j1) * *o0);
                        } else if p1.abs() > 1e-3 && p0.abs() <= 1e-3 {
                            at.set(*t0, end(j0), sign(j0) * *o1);
                        } else if e0 && !e1 {
                            at.set(*t1, end(j1), sign(j1) * *o0 - p1);
                        } else if e1 && !e0 {
                            at.set(*t0, end(j0), sign(j0) * *o1 - p0);
                        } else if self.edge_built[piece(j1) as usize] && !self.edge_built[piece(j0) as usize] {
                            at.set(*t0, end(j0), sign(j0) * *o1 - p0);
                        } else {
                            at.set(*t1, end(j1), sign(j1) * *o0 - p1);
                        }
                    }
                }
            }
        }
        if !any_active {
            return;
        }
        // T-5401: read live `at` (which includes stored eases and `spaced` alignment above) rather than stale `tr.off`.
        let eff_off = |at: &M, j: usize, t: TrackId| -> f32 { at.get(t, end(j)) + push_of(j, t) };
        let nt = self.node_compiled(n);
        let double = |j: usize| self.edge_tracks[piece(j) as usize] >= 2;
        // the track ends each track end connects to through the node (either way a train runs), each once: a two-way
        // pair is two moves
        let links = |x: usize| {
            let mut v: Vec<usize> = nt.moves.iter().filter_map(|&(a, b)| if a as usize == x { Some(b as usize) } else if b as usize == x { Some(a as usize) } else { None }).collect();
            v.sort_unstable();
            v.dedup();
            v
        };
        let end_of = |j: usize| nt.ends.iter().position(|x| x.port as usize == j);
        let mut moved = [false; super::net::MAX_PORTS];
        for j in 0..k {
            if !single(j) {
                continue;
            }
            let Some(x) = end_of(j) else { continue };
            let t = nt.ends[x].track;
            let across: Vec<usize> = (0..k).filter(|&q| p.side[q] != p.side[j] && double(q)).collect();
            if across.is_empty() {
                let own = sign(j) * eff_off(at, j, t);
                // T-5261: a Join::Link single meeting a single across the node (e.g. a 1-segment tail merge)
                // eases to its linked single's drawn offset without moving the continuing track.
                if self.track(t).linked[end(j)] {
                    let c = p.end[j];
                    let linked_singles: Vec<(usize, TrackId)> = self
                        .linked_ends(c, 0)
                        .into_iter()
                        .filter_map(|(o, slot)| {
                            let q = p.find(o >> 1, o & 1)?;
                            if !single(q) || p.side[q] == p.side[j] {
                                return None;
                            }
                            let key = self.edge_recs[(o >> 1) as usize].recs().get(slot)?.key;
                            let u = self.piece_tracks(o >> 1).find(|&u| self.track(u).key == key)?;
                            Some((q, u))
                        })
                        .collect();
                    if let Some(q) = straightest(j, &mut linked_singles.iter().map(|&(q, _)| q)) {
                        if let Some(&(_, u)) = linked_singles.iter().find(|&&(qq, _)| qq == q) {
                            let target = sign(j) * sign(q) * eff_off(at, q, u) - push_of(j, t);
                            at.set(t, end(j), target);
                            moved[j] = true;
                            continue;
                        }
                    }
                }
                let singles: Vec<(usize, TrackId)> = (0..k)
                    .filter(|&q| p.side[q] != p.side[j] && single(q))
                    .filter_map(|q| end_of(q).map(|y| (q, nt.ends[y].track)))
                    .collect();
                // T-5261: a continuing single track (matched in offset across the node) never moves when a branch merges in.
                if singles.iter().any(|&(q, u)| (sign(q) * eff_off(at, q, u) - own).abs() <= 0.5) {
                    continue;
                }
                // A merging branch meeting a continuing shifted single eases onto that single's line instead of moving it.
                if let Some(&(q, u)) = singles.iter().find(|&&(q, u)| {
                    let q_off = sign(q) * eff_off(at, q, u);
                    (0..k).any(|m| {
                        m != j
                            && p.side[m] == p.side[j]
                            && single(m)
                            && end_of(m).is_some_and(|ym| (sign(m) * eff_off(at, m, nt.ends[ym].track) - q_off).abs() <= 0.5)
                    })
                }) {
                    let target = sign(j) * sign(q) * eff_off(at, q, u) - push_of(j, t);
                    at.set(t, end(j), target);
                    moved[j] = true;
                    continue;
                }
                // T-4727: single track with a base offset meeting single track on another line meets it on the node's point
                if let Some(q) = straightest(j, &mut singles.iter().map(|&(q, _)| q)) {
                    if let Some(&(_, u)) = singles.iter().find(|&&(qq, _)| qq == q) {
                        if own != 0.0 && (sign(q) * eff_off(at, q, u) - own).abs() > 0.5 {
                            at.set(t, end(j), -push_of(j, t));
                        }
                    }
                }
                continue;
            }
            let c = p.end[j];
            if self.side_join_applies(c) {
                // 1 the track to the left looking out from the node along the piece, which runs b to a at end b
                let left = self.end_join(c) == crate::track::net::Join::Left;
                let side_j = if p.side[j] == 1 { 1.0f32 } else { -1.0 };
                let picked = {
                    let at_ref: &M = &*at;
                    across
                        .iter()
                        .flat_map(|&q| {
                            let sq = sign(q);
                            self.piece_tracks(piece(q)).map(move |u| side_j * sq * eff_off(at_ref, q, u))
                        })
                        .reduce(|a, b| if left { a.max(b) } else { a.min(b) })
                        .unwrap_or(if left { (TRACK_PITCH_M / 2.0) as f32 } else { -(TRACK_PITCH_M / 2.0) as f32 })
                };
                let off = picked * if end(j) == 0 { 1.0 } else { -1.0 };
                at.set(t, end(j), off - push_of(j, t));
                moved[j] = true;
                // the lead: its other moves onto the double it runs into
                if self.track(t).way == WAY_AB | WAY_BA {
                    let Some(q) = straightest(j, &mut across.iter().copied()) else { continue };
                    let from = sign(q) * sign(j) * off;
                    for y in links(x) {
                        if nt.ends[y].port as usize != q {
                            continue;
                        }
                        let to = eff_off(at, q, nt.ends[y].track);
                        if (to - from).abs() > 0.5 {
                            leads.push(Lead { node: n, piece: piece(q), single: piece(j), end: end(q) as u8, from, to });
                        }
                    }
                }
            } else if self.track(t).way != WAY_AB | WAY_BA && k >= 3 || self.track(t).linked[end(j)] {
                // (T-3209: a leg carrying straight on as single track, a double branching there, stays on its line)
                let reached = links(x);
                if let Some(q) = straightest(j, &mut reached.iter().map(|&y| nt.ends[y].port as usize)).filter(|&q| double(q)) {
                    let mut on_q = reached.iter().filter(|&&y| nt.ends[y].port as usize == q);
                    if let (Some(&y), None) = (on_q.next(), on_q.next()) {
                        let target = sign(j) * sign(q) * eff_off(at, q, nt.ends[y].track) - push_of(j, t);
                        at.set(t, end(j), target);
                        moved[j] = true;
                    }
                } else if self.track(t).linked[end(j)] {
                    // T-5172: a Join::Link single paired with one track across (even if ways temporarily oppose)
                    // still draws onto its paired track rather than collapsing onto the centre line.
                    let linked_ports: Vec<(usize, TrackId)> = self
                        .linked_ends(c, 0)
                        .into_iter()
                        .filter_map(|(o, slot)| {
                            let q = p.find(o >> 1, o & 1)?;
                            if !double(q) {
                                return None;
                            }
                            let key = self.edge_recs[(o >> 1) as usize].recs().get(slot)?.key;
                            let u = self.piece_tracks(o >> 1).find(|&u| self.track(u).key == key)?;
                            Some((q, u))
                        })
                        .collect();
                    if let Some(q) = straightest(j, &mut linked_ports.iter().map(|&(q, _)| q)) {
                        let mut on_q = linked_ports.iter().filter(|&&(qq, _)| qq == q);
                        if let (Some(&(_, u)), None) = (on_q.next(), on_q.next()) {
                            let target = sign(j) * sign(q) * eff_off(at, q, u) - push_of(j, t);
                            at.set(t, end(j), target);
                            moved[j] = true;
                        }
                    }
                }
            }
        }
        // T-4674: a track of two or more linked onto a track of a wider piece across (`TrackApi::bundle_ends`) meets that one
        for j in (0..k).filter(|&j| !single(j) && linked(j)) {
            for x in (0..nt.ends.len()).filter(|&x| nt.ends[x].port as usize == j) {
                let t = nt.ends[x].track;
                if !self.track(t).linked[end(j)] {
                    continue;
                }
                let reached = links(x);
                let Some(q) = straightest(j, &mut reached.iter().map(|&y| nt.ends[y].port as usize)) else { continue };
                if self.edge_tracks[piece(q) as usize] <= self.edge_tracks[piece(j) as usize] {
                    continue;
                }
                let mut on_q = reached.iter().filter(|&&y| nt.ends[y].port as usize == q);
                if let (Some(&y), None) = (on_q.next(), on_q.next()) {
                    let target = sign(j) * sign(q) * eff_off(at, q, nt.ends[y].track) - push_of(j, t);
                    at.set(t, end(j), target);
                }
            }
        }
        for j in 0..k {
            if !double(j) {
                continue;
            }
            let mine: Vec<usize> = (0..nt.ends.len()).filter(|&x| nt.ends[x].port as usize == j).collect();
            let mut to: Vec<usize> = mine.iter().flat_map(|&x| links(x)).map(|y| nt.ends[y].port as usize).collect();
            to.sort_unstable();
            to.dedup();
            if to.is_empty() || !to.iter().all(|&q| single(q) && !moved[q] && !self.side_join_applies(p.end[q])) {
                continue;
            }
            // onto the single track's line (several: between them, on the centre line)
            let line = if to.len() == 1 {
                nt.ends.iter().find(|y| y.port as usize == to[0]).map_or(0.0, |y| sign(j) * sign(to[0]) * (at.get(y.track, end(to[0])) + push_of(to[0], y.track)))
            } else {
                0.0
            };
            for &x in &mine {
                let xt = nt.ends[x].track;
                at.set(xt, end(j), line - push_of(j, xt));
            }
        }
    }
}

trait DrawnEnds {
    fn get(&self, t: TrackId, end: usize) -> f32;
    fn set(&mut self, t: TrackId, end: usize, v: f32);
}

impl DrawnEnds for Vec<[f32; 2]> {
    fn get(&self, t: TrackId, end: usize) -> f32 {
        self[t.0 as usize][end]
    }
    fn set(&mut self, t: TrackId, end: usize, v: f32) {
        self[t.0 as usize][end] = v;
    }
}

impl DrawnEnds for std::collections::HashMap<TrackId, [f32; 2]> {
    fn get(&self, t: TrackId, end: usize) -> f32 {
        self.get(&t).map_or(0.0, |v| v[end])
    }
    fn set(&mut self, t: TrackId, end: usize, v: f32) {
        if let Some(e) = self.get_mut(&t) {
            e[end] = v;
        }
    }
}
