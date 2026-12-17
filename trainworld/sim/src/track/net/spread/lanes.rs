use super::*;

fn pushed_d(pushes: &[Push], piece: u32, key: u8, [lo, hi]: [f64; 2]) -> Option<f64> {
    pushes.iter().filter(|p| p.piece == piece && p.key == key && p.s[1] > lo && p.s[0] < hi)
        .map(|p| p.d).reduce(|a, b| a + b)
}

impl LaneShifts {
    pub(super) fn shifted_tracks(&self) -> impl Iterator<Item = (u32, u8, f64)> + '_ {
        self.lanes.iter().zip(&self.corrs).zip(&self.shift).filter(|(_, d)| d.abs() >= 1e-6)
            .flat_map(|((l, corr), &d)| corr.iter().map(move |&(piece, key, rev, _)| {
                (piece, key, if l.turned ^ rev { -d } else { d })
            }))
    }
}

impl Network {
    pub(crate) fn added_track_pushes(&self, mut stations: std::collections::BTreeSet<u32>, added: &[(u32, u8)]) -> Vec<(u32, Vec<Push>)> {
        let mut tracks = added.to_vec();
        tracks.sort_unstable();
        let mut beside = Beside { tracks: Covered(tracks), shifts: Default::default() };
        let mut work = vec![];
        // Both approaches need the other station's shift before either can choose a return curve.
        while let Some(sn) = stations.pop_first() {
            let (nodes, plats) = self.station_plats(sn, false);
            let (nodes, plats, cluster) = self.expand_cluster(&nodes, plats, false, None);
            for m in &cluster { stations.remove(m); }
            let mut groups = vec![];
            self.for_each_group(&plats, None, |e, mid, mut ls| {
                if Self::beside_delta(&mut ls, added) {
                    for (piece, key, d) in ls.shifted_tracks() {
                        for &m in &cluster {
                            beside.shifts.insert((m, piece, key), d);
                        }
                    }
                    groups.push((e, mid, ls));
                }
                Ok::<_, std::convert::Infallible>(())
            }).unwrap();
            work.push((sn, nodes, groups));
        }
        work.into_iter().filter_map(|(sn, nodes, groups)| {
            let ask = SpreadAsk { node: sn, beside: Some(&beside), room: Room::Squeeze, ..Default::default() };
            let mut extra = vec![];
            for (e, mid, ls) in groups {
                extra.extend(self.spread_group(e, mid, ls, &nodes, ask, &mut vec![]).expect("squeezed spread needs no clearance"));
            }
            (!extra.is_empty()).then_some((sn, extra))
        }).collect()
    }

    /// Each lane around `(e, mid)` over `plen`, its corridor pieces, outside neighbours, faces (in `e`'s frame),
    /// shift (ground m, left of `e`), `k` at `(e, mid)`, and the union `[rel_lo, rel_hi]` span across its corridor
    /// platforms. None when no lane has a platform face.
    pub(super) fn lane_shifts(&self, e: u32, mid: f64, plen: f64, plats: &[SpreadPlatform], allowed: Option<&Covered>) -> Option<LaneShifts> {
        let (s, _) = self.cover_sample(e, mid, plen / 2.0);
        let (lanes, outside) = self.lanes_around_in(e, s, plen, allowed, true);
        let k = self.k_at(geom::pos_at(self.edge_pieces(e), s).1);
        let span = [-plen / 2.0, plen / 2.0];
        let corrs = self.lane_corridors(&lanes, plats, span);
        let (faces, mut rel) = Self::lane_faces(&lanes, &corrs, plats);
        if !rel[0].is_finite() {
            rel = span;
        }
        let gaps = self.narrowest_gaps(&lanes, &corrs, rel, k);
        let shift = Self::solve_shifts(&lanes, &faces, &gaps, k)?;
        Some(LaneShifts { lanes, corrs, outside, faces, gaps, shift, k, rel })
    }

    fn lane_corridors(&self, lanes: &[Lane], plats: &[SpreadPlatform], [mut slo, mut shi]: [f64; 2]) -> Vec<Vec<(u32, u8, bool, f64)>> {
        for l in lanes {
            for &(pp, pk, pm, ph, _) in plats {
                if pp == l.piece && pk == l.key {
                    let (lo, hi) = if l.turned { (l.chain - (pm + ph), l.chain - (pm - ph)) } else { (pm - ph - l.chain, pm + ph - l.chain) };
                    slo = slo.min(lo);
                    shi = shi.max(hi);
                }
            }
        }
        lanes.iter().map(|l| self.lane_corridor(l, slo, shi)).collect()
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

    fn narrowest_gaps(&self, lanes: &[Lane], corrs: &[Vec<(u32, u8, bool, f64)>], rel: [f64; 2], k: f64) -> Vec<f64> {
        corrs.windows(2).enumerate().map(|(g, pair)| {
            let mut gap = f64::INFINITY;
            for &(piece, key, rev, chain) in &pair[0] {
                let Some(&(_, other, _, _)) = pair[1].iter().find(|p| p.0 == piece) else { continue };
                let [lo, hi] = Self::lane_span(lanes[g].turned ^ rev, chain, rel);
                let (lo, hi) = (lo.max(0.0), hi.min(self.edge_len[piece as usize]));
                if lo > hi { continue; }
                let steps = ((hi - lo) / CLEAR_STEP_M).ceil() as usize;
                for i in 0..=steps {
                    let s = (lo + i as f64 * CLEAR_STEP_M).min(hi);
                    // The solver replaces station pushes, so only the laid taper counts as existing room.
                    let width = self.track_laid_at(piece, key, s) - self.track_laid_at(piece, other, s);
                    gap = gap.min(width.abs());
                }
            }
            if gap.is_finite() { gap } else { (lanes[g].off - lanes[g + 1].off) / k }
        }).collect()
    }

    fn lane_span(turned: bool, chain: f64, rel: [f64; 2]) -> [f64; 2] {
        if turned { [chain - rel[1], chain - rel[0]] } else { [chain + rel[0], chain + rel[1]] }
    }

    // A rail starting partway along a strip is too short for lanes_around_in to move.
    // It still has to clear the strip, even when none of the other rails moved.
    pub(super) fn strips_clear<'a, I: Iterator<Item = &'a Push>>(&self, plats: &[SpreadPlatform], pushes: &'a [Push], others: impl Fn(u32) -> I, allowed: Option<&Covered>) -> bool {
        let need = PLATFORM_STRIP_M;
        let offset = |e: u32, key, s, shifts: &[&Push]| {
            self.track_laid_at(e, key, s) + shifts.iter().filter(|p| p.key == key)
                .map(|p| push_at(p, s, self.edge_len[e as usize])).sum::<f64>()
        };
        let shifts = |e| pushes.iter().filter(move |p| p.piece == e).chain(others(e)).collect::<Vec<_>>();
        let reach = |e: u32, ps: &[&Push]| self.edge_recs[e as usize].reach_m() + ps.iter().map(|p| p.d.abs()).sum::<f64>();
        for &(home, key, mid, half, face) in plats {
            // The anchor spans all its cover tuples, including those with off-piece midpoints.
            if face == 0 || !(0.0..=self.edge_len[home as usize]).contains(&mid) { continue; }
            let Some(slot) = self.edge_recs[home as usize].slot_of(key) else { continue };
            for (w, key) in self.track_span(home, slot as usize, mid, half).0 {
                let e = w.piece;
                let face = if w.rev { swap_face(face.into()) } else { face.into() };
                let own = shifts(e);
                let (x, y, _) = geom::pos_at(self.edge_pieces(e), (w.from + w.to) / 2.0);
                let radius = (w.to - w.from) / 2.0 + reach(e, &own) + need;
                let pad_for = |width| (radius + width) * self.k_at(y);
                let pad = pad_for(outer_offset_at(MAX_TRACKS, TRACK_PITCH_MAX_M));
                let near = self.grid.in_box([x - pad, y - pad, x + pad, y + pad]).unwrap_or_else(|| (0..self.edge_count() as u32).collect());
                let steps = ((w.to - w.from) / CLEAR_STEP_M).ceil() as usize;
                for f in near {
                    if !self.clearance_neighbor(e, f) { continue; }
                    let other = shifts(f);
                    let width = reach(f, &other);
                    if f != e && self.project(f, x, y).1 > pad_for(width) { continue; }
                    let restricted = allowed.is_some_and(|a| !a.has_piece(f)) && !pushes.iter().any(|p| p.piece == f);
                    for i in 0..=steps {
                        let s = (w.from + i as f64 * CLEAR_STEP_M).min(w.to);
                        let base = offset(e, key, s, &own);
                        let (sf, lateral, sign) = if f == e {
                            (s, -base, 1.0)
                        } else {
                            let (px, py, th) = geom::pos_at(self.edge_pieces(e), s);
                            let k = self.k_at(py);
                            let (nx, ny) = (-th.sin(), th.cos());
                            let (ax, ay) = (px + nx * base * k, py + ny * base * k);
                            let (sf, d) = self.project(f, ax, ay);
                            if d > (width + need) * k || sf <= 0.0 || sf >= self.edge_len[f as usize] { continue; }
                            if (geom::height_at(self.edge_vert(f), sf) - geom::height_at(self.edge_vert(e), s)).abs() >= LEVEL_H - 1e-6 { continue; }
                            let (fx, fy, ft) = geom::pos_at(self.edge_pieces(f), sf);
                            if !parallel(ft, th) { continue; }
                            let sign = (ft - th).cos().signum();
                            let across = super::super::frame::wrap_dx(fx - ax) * -ft.sin() + (fy - ay) * ft.cos();
                            (sf, sign * across / k, sign)
                        };
                        for r in self.edge_recs[f as usize].recs() {
                            if f == e && r.key == key { continue; }
                            let off = offset(f, r.key, sf, &other);
                            if restricted && (off - self.track_laid_at(f, r.key, sf)).abs() < 1e-6 { continue; }
                            let gap = lateral + off * sign;
                            let side = if gap > 0.0 { FACE_LEFT } else { FACE_RIGHT };
                            if face & side != 0 && gap.abs() < need - 1e-6 { return false; }
                        }
                    }
                }
            }
        }
        true
    }

    fn deficit(gaps: &[f64], faces: &[Option<u8>], g: usize) -> f64 {
        let strip = faces[g].is_some_and(|f| u16::from(f) & FACE_RIGHT != 0) || faces[g + 1].is_some_and(|f| u16::from(f) & FACE_LEFT != 0);
        let need = TRACK_PITCH_M + if strip { PLATFORM_STRIP_M } else { 0.0 };
        let short = need - gaps[g];
        if !strip && (0.0..QUANT).contains(&short) { 0.0 } else { short }
    }

    fn solve_shifts(lanes: &[Lane], faces: &[Option<u8>], gaps: &[f64], k: f64) -> Option<Vec<f64>> {
        let (i0, i1) = (faces.iter().position(Option::is_some)?, faces.iter().rposition(Option::is_some)?);
        let middle = (lanes[i0].off + lanes[i1].off) / 2.0;
        let mut shift = vec![0.0f64; lanes.len()];
        // A negative deficit absorbs movement from the next track in, including room already made by a jog.
        let deficit = |g| Self::deficit(gaps, faces, g);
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

    /// T-5089, T-5170: how far station `m` pushes track `(piece, key)` aside (ground m, left of `piece` looking a to b).
    /// Reads stored pushes once `spreads_known` (so an unspread station beside new track reports 0); falls back to
    /// `lane_shifts` only during legacy load (`!spreads_known`) or for held `planned` faces.
    pub(super) fn station_track_shift(&self, m: u32, piece: u32, key: u8, planned: bool) -> f64 {
        if !self.station_faced(m) {
            return 0.0;
        }
        if self.spreads_known && !(planned && self.station_planned(m)) {
            if let Ok(pushes) = self.station_spread(m) {
                return pushed_d(&pushes, piece, key, [0.0, self.edge_len[piece as usize]]).unwrap_or_default();
            }
            return 0.0;
        }
        let (nodes, plats) = self.station_plats(m, planned);
        let (_, plats, _) = self.expand_cluster(&nodes, plats, planned, None);
        if !plats.iter().any(|p| p.4 != 0) {
            return 0.0;
        }
        let mut seen: Vec<u32> = vec![];
        for &(em, _, mid, half, _) in &plats {
            if seen.contains(&em) || self.edge_vert(em).is_empty() {
                continue;
            }
            let Some(mut ls) = self.lane_shifts(em, mid, half * 2.0, &plats, None) else {
                seen.push(em);
                continue;
            };
            for l in &ls.lanes {
                if !seen.contains(&l.piece) {
                    seen.push(l.piece);
                }
            }
            if let Some(i) = ls.lanes.iter().position(|l| l.piece == piece && l.key == key) {
                // A full walk here could ask the same question back across the seam.
                if self.spreads_known {
                    self.spread_delta(&mut ls, &self.spread_before(m, self.stored_spread_group(m).0), None);
                }
                return if ls.lanes[i].turned { -ls.shift[i] } else { ls.shift[i] };
            }
        }
        0.0
    }

    fn nearest_kept(lanes: &[Lane], i: usize, added: &[(u32, u8)]) -> Option<usize> {
        let kept = |j: usize| !added.contains(&(lanes[j].piece, lanes[j].key));
        if kept(i) { Some(i) } else { (0..lanes.len()).filter(|&j| kept(j)).min_by_key(|&j| (lanes[j].piece != lanes[i].piece, i.abs_diff(j))) }
    }

    pub(super) fn beside_delta(ls: &mut LaneShifts, added: &[(u32, u8)]) -> bool {
        // The new track already has its neighbour's stored pushes.
        let mut extra = vec![0.0; ls.lanes.len()];
        for (i, d) in extra.iter_mut().enumerate() {
            let Some(j) = Self::nearest_kept(&ls.lanes, i, added) else { return false };
            *d = ls.shift[i] - ls.shift[j];
        }
        ls.shift = extra;
        ls.shift.iter().any(|d| d.abs() >= 1e-6)
    }

    pub(super) fn spread_delta(&self, ls: &mut LaneShifts, before: &Before, added: Option<&[(u32, u8)]>) -> bool {
        if (added.is_none() && before.pushes.is_empty()) || before.plats.iter().any(|p| !self.edge_ok(p.0))
            || (added.is_some() && before.pushes.iter().any(|p| !self.edge_ok(p.piece))) {
            return false;
        }
        let old = if added.is_none() {
            // The old faces can all be across a joint from the current anchor.
            let corrs = self.lane_corridors(&ls.lanes, &before.plats, ls.rel);
            let (faces, rel) = Self::lane_faces(&ls.lanes, &corrs, &before.plats);
            let gaps = self.narrowest_gaps(&ls.lanes, &corrs, rel, ls.k);
            Self::solve_shifts(&ls.lanes, &faces, &gaps, ls.k)
        } else {
            None
        };
        let mut pinned = Vec::with_capacity(ls.lanes.len());
        for i in 0..ls.lanes.len() {
            let Some(j) = Self::nearest_kept(&ls.lanes, i, added.unwrap_or_default()) else { return false };
            let (l, corr) = (&ls.lanes[j], &ls.corrs[j]);
            let stored = corr.iter().find_map(|&(piece, key, rev, chain)| {
                let turned = l.turned ^ rev;
                pushed_d(&before.pushes, piece, key, Self::lane_span(turned, chain, ls.rel))
                    .map(|d| if turned { -d } else { d })
            }).unwrap_or(0.0);
            let base = if added.is_some() { ls.shift[j] } else { old.as_ref().map_or(0.0, |d| d[i]) };
            pinned.push(stored + (ls.shift[i] - base));
        }
        if pinned.windows(2).enumerate().any(|(g, d)| Self::deficit(&ls.gaps, &ls.faces, g) > d[0] - d[1] + 1e-6) {
            return false;
        }
        ls.shift = pinned;
        true
    }
}
