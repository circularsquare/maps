//! Where each track is drawn (R4, notes/T-5474.md): its own offset from its piece's centre line, plus its stored profile
//! (`TrackEase`, laid when it was placed: `ends.rs`), plus its station's spread push. Nothing is worked out at nodes here.
//!
//! Offsets are metres, positive to the left looking from the piece's a to its b, as `Track::off`.

use super::compile::TrackId;
use super::geom;
use super::lateral::ease_sum;
use super::net::{push_at, Network};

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
            .pushes
            .iter()
            .filter(|(n, p)| p.piece == e && p.key == key && !exclude.contains(n))
            .map(|(_, p)| push_at(p, sc, len))
            .sum()
    }

    /// Track `key`'s eased offset (without station spreads) at chainage `s` on piece `e`: base `own` and its stored profile.
    pub fn track_ease_off(&self, e: u32, key: u8, own: f64, s: f64) -> f64 {
        own + ease_sum(self.edge_recs[e as usize].eases(), key, s)
    }

    /// Compiled track `t`'s eased offsets (without station spreads) at its piece's a and b; NaN for an id no live piece holds.
    pub fn track_end_offs(&self, t: TrackId) -> [f64; 2] {
        let tr = self.track(t);
        if !self.edge_ok(tr.piece) {
            return [f64::NAN; 2];
        }
        [0.0, self.edge_len[tr.piece as usize]].map(|s| self.track_ease_off(tr.piece, tr.key, tr.off as f64, s))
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

    /// T-5168: the drawn lateral offset (ground m, left looking a to b) of track `key` on piece `e` at chainage `s`:
    /// base offset + stored profile + station spread, as `rail_polylines` draws it.
    pub fn track_off_at(&self, e: u32, key: u8, s: f64) -> f64 {
        if !self.edge_ok(e) {
            return 0.0;
        }
        let sc = s.clamp(0.0, self.edge_len[e as usize]);
        self.track_ease_off(e, key, self.track_own(e, key), sc) + self.spread_push_at(e, key, sc, &[])
    }

    /// T-5168: drawn lateral offsets of every slot of piece `e` at chainage `s`.
    pub fn slot_offs_at(&self, e: u32, s: f64) -> Vec<f64> {
        if !self.edge_ok(e) {
            return vec![];
        }
        self.edge_recs[e as usize].recs().iter().map(|r| self.track_off_at(e, r.key, s)).collect()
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
