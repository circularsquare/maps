//! Where each track is drawn (R4, E16, notes/T-5474.md): its own offset from its piece's centre line, plus its stored
//! profile (`TrackEase`, laid when it was placed: `ends.rs`), plus its station's spread push, plus on a 1-track piece
//! with a `Join::Link` end onto a wider piece the end ramp following that track (`linked_end_offs`).
//!
//! Offsets are metres, positive to the left looking from the piece's a to its b, as `Track::off`.

use super::compile::TrackId;
use super::geom::{self, Pi};
use super::lateral::{ease_sum, ease_value, taper_lens, Shape};
use super::net::{push_at, Network};

/// End ramp adding `ends` (`[a, b]`, target drawn offsets) on top of `base` (the track's stored+push offsets at
/// `[0, len]`) at chainage `s` along a piece of `n` tracks and length `len`.
pub(crate) fn end_ramp(n: usize, len: f64, ends: [Option<f64>; 2], base: impl Fn(usize) -> f64, s: f64) -> f64 {
    if !ends.iter().any(Option::is_some) {
        return 0.0;
    }
    let d = [0, 1].map(|k| ends[k].map_or(0.0, |v| v - base(k)));
    if d[0] == 0.0 && d[1] == 0.0 {
        return 0.0;
    }
    ease_value(Shape::of(n), d, [0.0, len], taper_lens(n, d, len, [None; 2]), s)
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
    pub from: f32,
    pub to: f32,
}

impl Network {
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
            .on(e)
            .iter()
            .map(|&i| &spreads.pushes[i])
            .filter(|(n, p)| p.key == key && !exclude.contains(n))
            .map(|(_, p)| push_at(p, sc, len))
            .sum()
    }

    /// Speed (m/s) of the station spread push moving track `key` of piece `e` at chainage `s`, if any.
    pub fn push_v_at(&self, e: u32, key: u8, s: f64) -> Option<f64> {
        if !self.edge_ok(e) {
            return None;
        }
        let len = self.edge_len[e as usize];
        let sc = s.clamp(0.0, len);
        let spreads = self.spread_all();
        if !spreads.pieces.contains(&e) {
            return None;
        }
        spreads
            .on(e)
            .iter()
            .map(|&i| &spreads.pushes[i])
            .filter(|(_, p)| p.key == key && push_at(p, sc, len).abs() > 1e-6)
            .map(|(_, p)| if sc <= 0.5 * (p.s[0] + p.s[1]) { p.v[0] } else { p.v[1] })
            .filter(|&v| v > 0.0)
            .reduce(f64::max)
    }

    /// Track `key`'s eased offset (without station spreads) at chainage `s` on piece `e`: base `own` and its stored profile.
    pub fn track_ease_off(&self, e: u32, key: u8, own: f64, s: f64) -> f64 {
        own + ease_sum(self.edge_recs[e as usize].eases(), key, s)
    }

    /// E16: for a 1-track piece `e`, each end (`0` a, `1` b) whose `Join::Link` reaches a single track of a wider piece
    /// (`2+` tracks), as that track's drawn offset (`track_ease_off + spread_push_at`, without its own ramp) in `e`'s
    /// frame (m, left looking a to b). None on wider pieces or unlinked ends, so the lookup cannot recurse.
    pub fn linked_end_offs(&self, e: u32) -> [Option<f64>; 2] {
        if !self.edge_ok(e) {
            return [None; 2];
        }
        let [r] = self.edge_recs[e as usize].recs() else { return [None; 2] };
        let mut out = [None; 2];
        for w in 0..2 {
            if !r.join[w].is_link() {
                continue;
            }
            let wide: Vec<(u32, usize)> = self
                .linked_ends(e << 1 | w as u32, 0)
                .into_iter()
                .filter(|&(o, slot)| {
                    let oe = o >> 1;
                    self.edge_ok(oe) && {
                        let recs = self.edge_recs[oe as usize].recs();
                        recs.len() >= 2 && slot < recs.len()
                    }
                })
                .collect();
            let [(o, slot)] = wide[..] else { continue };
            let (oe, ow) = (o >> 1, o & 1);
            let okey = self.edge_recs[oe as usize].recs()[slot].key;
            let os = if ow == 0 { 0.0 } else { self.edge_len[oe as usize] };
            let off = self.track_ease_off(oe, okey, self.track_own(oe, okey), os) + self.spread_push_at(oe, okey, os, &[]);
            out[w] = Some(if (ow == 1) == (w == 0) { off } else { -off });
        }
        out
    }

    /// Compiled track `t`'s drawn end offsets at its piece's a and b (E16 linked ends follow their target track;
    /// other ends are stored profile without station spreads); NaN for an id no live piece holds.
    pub fn track_end_offs(&self, t: TrackId) -> [f64; 2] {
        let tr = self.track(t);
        if !self.edge_ok(tr.piece) {
            return [f64::NAN; 2];
        }
        let linked = self.linked_end_offs(tr.piece);
        let len = self.edge_len[tr.piece as usize];
        [0, 1].map(|w| linked[w].unwrap_or_else(|| self.track_ease_off(tr.piece, tr.key, tr.off as f64, w as f64 * len)))
    }

    /// Track `key`'s base offset on piece `e`: its compiled track's, else its slot's.
    pub fn track_own(&self, e: u32, key: u8) -> f64 {
        match self.piece_tracks(e).find(|&t| self.track(t).key == key) {
            Some(t) => self.track(t).off as f64,
            None => {
                let recs = &self.edge_recs[e as usize];
                recs.slot_of(key).map_or(0.0, |slot| recs.slot_off_m(slot as usize))
            }
        }
    }

    /// How far station spreads (E1) and linked-end following (E16) move track `key` of piece `e` from its stored
    /// profile (`track_ease_off`) at chainage `s` (ground m, left looking a to b).
    pub fn track_moved_at(&self, e: u32, key: u8, s: f64) -> f64 {
        if !self.edge_ok(e) {
            return 0.0;
        }
        let len = self.edge_len[e as usize];
        let sc = s.clamp(0.0, len);
        let push = self.spread_push_at(e, key, sc, &[]);
        let linked = self.linked_end_offs(e);
        if !linked.iter().any(Option::is_some) {
            return push;
        }
        let own = self.track_own(e, key);
        let base = |k: usize| {
            let es = k as f64 * len;
            self.track_ease_off(e, key, own, es) + self.spread_push_at(e, key, es, &[])
        };
        push + end_ramp(self.edge_tracks[e as usize] as usize, len, linked, base, sc)
    }

    /// T-5168: the drawn lateral offset (ground m, left looking a to b) of track `key` on piece `e` at chainage `s`:
    /// base offset + stored profile + station spread + E16 linked-end ramp, as `rail_polylines` draws it.
    pub fn track_off_at(&self, e: u32, key: u8, s: f64) -> f64 {
        if !self.edge_ok(e) {
            return 0.0;
        }
        let sc = s.clamp(0.0, self.edge_len[e as usize]);
        self.track_ease_off(e, key, self.track_own(e, key), sc) + self.track_moved_at(e, key, sc)
    }

    /// T-5168: drawn lateral offsets of every slot of piece `e` at chainage `s`.
    pub fn slot_offs_at(&self, e: u32, s: f64) -> Vec<f64> {
        if !self.edge_ok(e) {
            return vec![];
        }
        self.edge_recs[e as usize].recs().iter().map(|r| self.track_off_at(e, r.key, s)).collect()
    }

    /// I-6028 (R37): where the reshape square of each interior vertex of `verts` (piece `e`'s control polygon, fitted
    /// as `fit`) sits, as plane x, y pairs: the vertex moved along its legs' mitre by the middle of the piece's drawn
    /// tracks at that corner, so the square sits on the drawn middle as the ghost and the rails draw it. A corner's
    /// chainage is its share of `fit.len` taken on `e` as laid, which is the same number when `e` holds this shape.
    pub fn corner_spots(&self, e: u32, verts: &[Pi], fit: &geom::Fit) -> Vec<f64> {
        let n = verts.len();
        let mut out = Vec::with_capacity(2 * n.saturating_sub(2));
        let busway = self.edge_ok(e) && self.edge_kind[e as usize].is_busway();
        for k in 1..n.saturating_sub(1) {
            let (p, a, b) = (verts[k], verts[k - 1], verts[k + 1]);
            let s = if fit.len > 0.0 && self.edge_ok(e) { fit.vert_s.get(k).copied().unwrap_or(0.0) / fit.len * self.edge_len[e as usize] } else { 0.0 };
            // busways are drawn on their centre line (`preview_route_pieces`, `rail_polylines`)
            let offs = if busway { vec![] } else { self.slot_offs_at(e, s) };
            let mid = offs.iter().copied().reduce(f64::min).zip(offs.iter().copied().reduce(f64::max)).map_or(0.0, |(lo, hi)| (lo + hi) / 2.0);
            let (mx, my) = mitre(a, p, b).unwrap_or((0.0, 0.0));
            let o = mid * self.k_at(p.y);
            out.extend([p.x + mx * o, p.y + my * o]);
        }
        out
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
}

/// The mitre at `p` between legs `a`-`p` and `p`-`b`: the sum of the legs' left normals (as `track_pos_at` offsets)
/// over `1 + n0·n1`, so a lateral offset `o` along it lands `o` from both legs; capped at length 4. None where a leg
/// has no length or the legs nearly fold back.
fn mitre(a: Pi, p: Pi, b: Pi) -> Option<(f64, f64)> {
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
