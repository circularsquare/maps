//! T-7894: the next track beside a station, which its platforms are drawn clear of.

use super::*;

/// How far past a station's outer track the next track is looked for (`beside_at`), ground m: past any platform's width.
const BESIDE_REACH_M: f64 = 16.0;
/// The half side of the box a neighbour's centre line is looked for in: that reach and half a wide piece, ground m.
const BESIDE_BOX_M: f64 = 40.0;
/// How far from square across a neighbour's nearest point may lie, ground m.
const ABREAST_M: f64 = 1.0;

impl Network {
    /// The next track left and right of station `n`'s piece all along its platforms (`beside_at`), as drawn.
    /// A station standing at a track's end (no anchor) has none: its own track would count.
    pub(crate) fn station_beside(&self, n: u32) -> [Option<f64>; 2] {
        let Some((e, mid)) = self.anchor_of(n).filter(|a| self.edge_ok(a.0)) else { return [None; 2] };
        self.beside_at(e, mid, self.platform_len(n), |p, key, s| self.track_off_at(p, key, s).own_line_m())
    }
    /// The next track left and right of piece `e`'s own along a platform `platform` m long with its middle at
    /// `mid`, in `station_slot_offs`'s frame. `off` gives a track's drawn offset on its piece (piece, key, chainage).
    /// A side counts only where the platform's middle and both its ends have a track beside them, and the narrowest of
    /// the three gaps is the gap, so a track forking off or ending partway leaves the platform its full width.
    pub(crate) fn beside_at(&self, e: u32, mid: f64, platform: u16, off: impl Fn(u32, u8, f64) -> f64) -> [Option<f64>; 2] {
        if self.edge_busway(e) {
            return [None; 2];
        }
        let span = self.corridor_span_skip(e, mid, platform as f64 / 2.0, &[]).0;
        let offs = |p: u32, s: f64, turned: bool| -> Vec<f64> {
            self.edge_recs[p as usize].recs().iter().map(|r| off(p, r.key, s)).map(|o| if turned { -o } else { o }).collect()
        };
        let outer = |v: &[f64]| [v.iter().copied().fold(f64::NEG_INFINITY, f64::max), v.iter().copied().fold(f64::INFINITY, f64::min)];
        let (first, last) = (span[0], span[span.len() - 1]);
        let mut gap = [Some(f64::INFINITY); 2];
        for (p, s, rev) in [(e, mid, false), (first.piece, first.at(false), first.rev), (last.piece, last.at(true), last.rev)] {
            let (x, y, th) = geom::pos_at(self.edge_pieces(p), s);
            let (sin, cos) = (if rev { th + PI } else { th }).sin_cos();
            let k = self.k_at(y);
            let own = outer(&offs(p, s, rev));
            let height = geom::height_at(self.edge_vert(p), s);
            let r = BESIDE_BOX_M * k;
            let mut near = [f64::INFINITY; 2];
            for f in self.grid.in_box([x - r, y - r, x + r, y + r]).unwrap_or_else(|| (0..self.edge_count() as u32).collect()) {
                if !self.edge_ok(f) || self.edge_busway(f) || span.iter().any(|w| w.piece == f) {
                    continue;
                }
                let sf = self.project(f, x, y).0;
                let (fx, fy, fth) = geom::pos_at(self.edge_pieces(f), sf);
                let (dx, dy) = (frame::wrap_dx(fx - x), fy - y);
                // (`project` stops at a piece's ends, so a track that ends short of here still gives a point)
                if (dx * cos + dy * sin).abs() > ABREAST_M * k || !spread::parallel(fth, th) || (geom::height_at(self.edge_vert(f), sf) - height).abs() > spread::LANE_LEVEL_M {
                    continue;
                }
                let lat = (dy * cos - dx * sin) / k;
                for o in offs(f, sf, fth.cos() * cos + fth.sin() * sin < 0.0) {
                    for (side, d) in [lat + o - own[0], own[1] - lat - o].into_iter().enumerate() {
                        // (nearer than `LANE_SAME_M` is the station's own track running on past a joint)
                        if (spread::LANE_SAME_M..=BESIDE_REACH_M).contains(&d) {
                            near[side] = near[side].min(d);
                        }
                    }
                }
            }
            gap = std::array::from_fn(|i| gap[i].filter(|_| near[i].is_finite()).map(|g| g.min(near[i])));
            if gap == [None; 2] {
                return gap;
            }
        }
        let own = outer(&offs(e, mid, false));
        [gap[0].map(|g| own[0] + g), gap[1].map(|g| own[1] - g)]
    }
}
