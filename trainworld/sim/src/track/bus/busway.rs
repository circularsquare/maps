//! Construction follows the route's busway marks. Speed follows built busways even on unmarked roads.

use crate::track::geom;
use crate::track::net::Network;
use crate::track::params::{BUSWAY_MATCH_DEG, BUSWAY_MATCH_M};
use std::collections::HashMap;

/// Ground metres between the points a busway is cut into.
pub(super) const SAMPLE_M: f64 = 10.0;
/// The grid's square, ground metres: more than `BUSWAY_MATCH_M`, so a point looks in its own square only.
const CELL_M: f64 = 50.0;

#[derive(Debug, Default)]
pub struct Busways {
    segs: Vec<([[f64; 2]; 2], u32, bool)>,
    has_built: bool,
    grid: HashMap<(i64, i64), Vec<u32>>,
    /// the grid's square, frame units
    cell: f64,
    /// ground metres within which a point matches a busway
    match_m: f64,
}

impl Busways {
    pub fn build(net: &Network) -> Busways {
        Self::build_within(net, BUSWAY_MATCH_M)
    }

    pub fn build_within(net: &Network, match_m: f64) -> Busways {
        let mut out = Busways { match_m, ..Busways::default() };
        for (e, built) in net.live_busways() {
            let (pcs, len) = (net.edge_pieces(e), net.edge_len[e as usize]);
            if pcs.is_empty() || len <= 0.0 {
                continue;
            }
            let n = (len / SAMPLE_M).ceil().max(1.0) as usize;
            let at = |j: usize| {
                let (x, y, _) = geom::pos_at(pcs, len * j as f64 / n as f64);
                [x, y]
            };
            let mut prev = at(0);
            if out.segs.is_empty() {
                out.cell = CELL_M * net.k_at(prev[1]);
            }
            out.has_built |= built;
            for j in 1..=n {
                let p = at(j);
                out.segs.push(([prev, p], e, built));
                prev = p;
            }
        }
        for (j, (s, _, _)) in out.segs.iter().enumerate() {
            let pad = out.match_m * net.k_at(0.5 * (s[0][1] + s[1][1])) * 1.05;
            let (x0, x1) = (s[0][0].min(s[1][0]) - pad, s[0][0].max(s[1][0]) + pad);
            let (y0, y1) = (s[0][1].min(s[1][1]) - pad, s[0][1].max(s[1][1]) + pad);
            let c = out.cell;
            for cx in (x0 / c).floor() as i64..=(x1 / c).floor() as i64 {
                for cy in (y0 / c).floor() as i64..=(y1 / c).floor() as i64 {
                    out.grid.entry((cx, cy)).or_default().push(j as u32);
                }
            }
        }
        out
    }

    pub fn has_built(&self) -> bool {
        self.has_built
    }

    pub fn on(&self, x: f64, y: f64, dx: f64, dy: f64, k: f64) -> bool {
        self.edges_on(x, y, dx, dy, k).any(|(_, built, _)| built)
    }

    /// Near a join, the next piece can be within range even when the route ends here.
    /// A new blueprint tied with a built piece must not stop a running line.
    pub fn nearest(&self, x: f64, y: f64, dx: f64, dy: f64, k: f64) -> Option<u32> {
        self.edges_on(x, y, dx, dy, k)
            .min_by(|a, b| a.2.total_cmp(&b.2).then_with(|| b.1.cmp(&a.1)))
            .map(|(edge, _, _)| edge)
    }

    /// Whether a route at (x, y) heading (dx, dy) (frame, any length) runs along a busway: within `BUSWAY_MATCH_M`
    /// of one (`k` frame units a ground metre there) and within `BUSWAY_MATCH_DEG` of its way, either way, so a route
    /// passing under a busway on a bridge does not count.
    fn edges_on(&self, x: f64, y: f64, dx: f64, dy: f64, k: f64) -> impl Iterator<Item = (u32, bool, f64)> + '_ {
        let cand = self.grid.get(&((x / self.cell).floor() as i64, (y / self.cell).floor() as i64));
        let d = dx.hypot(dy);
        let cos = BUSWAY_MATCH_DEG.to_radians().cos();
        let tol = self.match_m * k;
        cand.into_iter().flatten().filter_map(move |&j| {
            let (s, edge, built) = self.segs[j as usize];
            let (ex, ey) = (s[1][0] - s[0][0], s[1][1] - s[0][1]);
            let e = ex.hypot(ey);
            if e <= 0.0 || (d > 0.0 && (ex * dx + ey * dy).abs() < cos * e * d) {
                return None;
            }
            let t = (((x - s[0][0]) * ex + (y - s[0][1]) * ey) / (e * e)).clamp(0.0, 1.0);
            let distance = (x - s[0][0] - t * ex).hypot(y - s[0][1] - t * ey);
            (distance <= tol).then_some((edge, built, distance))
        })
    }
}
