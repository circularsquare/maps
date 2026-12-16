use super::*;

impl Network {
    /// Each lane around `(e, mid)` over `plen`, its corridor pieces, outside neighbours, faces (in `e`'s frame),
    /// shift (ground m, left of `e`), `k` at `(e, mid)`, and the union `[rel_lo, rel_hi]` span across its corridor
    /// platforms. None when no lane has a platform face.
    pub(super) fn lane_shifts(&self, e: u32, mid: f64, plen: f64, plats: &[SpreadPlatform], allowed: Option<&Covered>) -> Option<LaneShifts> {
        let (s, _) = self.cover_sample(e, mid, plen / 2.0);
        let (lanes, outside) = self.lanes_around_in(e, s, plen, allowed, true);
        let k = self.k_at(geom::pos_at(self.edge_pieces(e), s).1);
        let (mut slo, mut shi) = (-plen / 2.0, plen / 2.0);
        for l in &lanes {
            for &(pp, pk, pm, ph, _) in plats {
                if pp == l.piece && pk == l.key {
                    let (lo, hi) = if l.turned { (l.chain - (pm + ph), l.chain - (pm - ph)) } else { (pm - ph - l.chain, pm + ph - l.chain) };
                    slo = slo.min(lo);
                    shi = shi.max(hi);
                }
            }
        }
        let corrs: Vec<Vec<(u32, u8, bool, f64)>> = lanes.iter().map(|l| self.lane_corridor(l, slo, shi)).collect();
        let (faces, mut rel) = Self::lane_faces(&lanes, &corrs, plats);
        if !rel[0].is_finite() {
            rel = [-plen / 2.0, plen / 2.0];
        }
        let shift = Self::solve_shifts(&lanes, &faces, k)?;
        Some(LaneShifts { lanes, corrs, outside, faces, shift, k, rel })
    }

    fn lane_faces(lanes: &[Lane], corrs: &[Vec<(u32, u8, bool, f64)>], plats: &[SpreadPlatform]) -> (Vec<Option<u8>>, [f64; 2]) {
        let (mut rel_lo, mut rel_hi) = (f64::INFINITY, f64::NEG_INFINITY);
        let faces: Vec<Option<u8>> = lanes
            .iter()
            .zip(corrs)
            .map(|(l, corr)| {
                corr.iter().fold(None, |a: Option<u8>, &(cp, ck, crev, cchain)| {
                    plats.iter().filter(|p| p.0 == cp && p.1 == ck).fold(a, |acc, &(_, _, pm, ph, pf)| {
                        let turned = l.turned ^ crev;
                        let (lo, hi) = if turned { (cchain - (pm + ph), cchain - (pm - ph)) } else { (pm - ph - cchain, pm + ph - cchain) };
                        rel_lo = rel_lo.min(lo);
                        rel_hi = rel_hi.max(hi);
                        Some(acc.unwrap_or(0) | if turned { swap_face(u16::from(pf)) as u8 } else { pf })
                    })
                })
            })
            .collect();
        (faces, [rel_lo, rel_hi])
    }

    fn deficit(lanes: &[Lane], faces: &[Option<u8>], k: f64, g: usize) -> f64 {
        let strip = faces[g].is_some_and(|f| u16::from(f) & FACE_RIGHT != 0) || faces[g + 1].is_some_and(|f| u16::from(f) & FACE_LEFT != 0);
        let need = TRACK_PITCH_M + if strip { PLATFORM_STRIP_M } else { 0.0 };
        let short = need - (lanes[g].off - lanes[g + 1].off) / k;
        if !strip && (0.0..QUANT).contains(&short) { 0.0 } else { short }
    }

    fn solve_shifts(lanes: &[Lane], faces: &[Option<u8>], k: f64) -> Option<Vec<f64>> {
        let (i0, i1) = (faces.iter().position(Option::is_some)?, faces.iter().rposition(Option::is_some)?);
        let middle = (lanes[i0].off + lanes[i1].off) / 2.0;
        let mut shift = vec![0.0f64; lanes.len()];
        // A negative deficit absorbs movement from the next track in, including room already made by a jog.
        let deficit = |g| Self::deficit(lanes, faces, k, g);
        let at = |g: usize| (lanes[g].off + lanes[g + 1].off) / 2.0;
        let last = lanes.len() - 1;
        let left = (0..last).take_while(|&g| at(g) > middle + 0.01 * k).count();
        let right = left + usize::from(left < last && at(left) >= middle - 0.01 * k);
        if right != left {
            shift[left] = deficit(left).max(0.0) / 2.0;
            shift[right] = -shift[left];
        }
        for g in (0..left).rev() {
            shift[g] = (shift[g + 1] + deficit(g)).max(0.0);
        }
        for g in right..last {
            shift[g + 1] = (shift[g] - deficit(g)).min(0.0);
        }
        Some(shift)
    }

    pub(super) fn spread_delta(&self, ls: &mut LaneShifts, before: &Before, added: Option<&[(u32, u8)]>) -> bool {
        if (added.is_none() && before.pushes.is_empty()) || before.plats.iter().any(|p| !self.edge_ok(p.0))
            || (added.is_some() && before.pushes.iter().any(|p| !self.edge_ok(p.piece))) {
            return false;
        }
        let old = if added.is_none() {
            let (faces, _) = Self::lane_faces(&ls.lanes, &ls.corrs, &before.plats);
            Self::solve_shifts(&ls.lanes, &faces, ls.k)
        } else {
            None
        };
        let mut pinned = Vec::with_capacity(ls.lanes.len());
        let kept = |l: &Lane| !added.is_some_and(|a| a.contains(&(l.piece, l.key)));
        for (i, lane) in ls.lanes.iter().enumerate() {
            // The copied push on a new track predates the relay. Only kept tracks give a reliable origin.
            let j = if kept(lane) {
                i
            } else {
                let Some((j, _)) = ls.lanes.iter().enumerate().filter(|(_, l)| kept(l))
                    .min_by_key(|(j, _)| i.abs_diff(*j)) else { return false };
                j
            };
            let (l, corr) = (&ls.lanes[j], &ls.corrs[j]);
            let stored = corr.iter().find_map(|&(piece, key, rev, chain)| {
                let turned = l.turned ^ rev;
                let [lo, hi] = if turned { [chain - ls.rel[1], chain - ls.rel[0]] } else { [chain + ls.rel[0], chain + ls.rel[1]] };
                before.pushes.iter().find(|p| p.piece == piece && p.key == key && p.s[1] > lo && p.s[0] < hi)
                    .map(|p| if turned { -p.d } else { p.d })
            }).unwrap_or(0.0);
            let base = if added.is_some() { ls.shift[j] } else { old.as_ref().map_or(0.0, |d| d[i]) };
            pinned.push(stored + (ls.shift[i] - base));
        }
        if pinned.windows(2).enumerate().any(|(g, d)| Self::deficit(&ls.lanes, &ls.faces, ls.k, g) > d[0] - d[1] + 1e-6) {
            return false;
        }
        ls.shift = pinned;
        true
    }
}
