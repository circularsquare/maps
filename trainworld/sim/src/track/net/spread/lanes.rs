use super::*;

/// Centre-to-centre gap needed for a platform strip of `strip` m between two tracks: tracks already at least
/// `TRACK_PITCH_M + PLATFORM_STRIP_MIN_M` (8 m) apart stay put; spare room above `TRACK_PITCH_M + PLATFORM_STRIP_M`
/// (10 m) still absorbs movement from neighbouring tracks. Legacy loads (`legacy`) keep the old flat 6 m strip rule.
pub(crate) fn platform_gap_need(gap: f64, strip: f64, legacy: bool) -> f64 {
    if !legacy && gap >= TRACK_PITCH_M + PLATFORM_STRIP_MIN_M - 1e-6 {
        gap.min(TRACK_PITCH_M + PLATFORM_STRIP_M)
    } else {
        TRACK_PITCH_M + if legacy { PLATFORM_STRIP_M } else { strip }
    }
}

fn pushed_d(pushes: &[Push], piece: u32, key: u8, [lo, hi]: [f64; 2]) -> Option<f64> {
    pushes.iter().filter(|p| p.piece == piece && p.key == key && p.s[1] > lo && p.s[0] < hi)
        .map(|p| p.d.own_line_m()).reduce(|a, b| a + b)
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
    /// The live pieces within `LANE_REACH_M` of `pieces`, one of those only when near another.
    pub(super) fn pieces_beside(&self, pieces: &[u32]) -> std::collections::BTreeSet<u32> {
        let mut out = std::collections::BTreeSet::new();
        for &e in pieces {
            if !self.edge_ok(e) { continue; }
            let Some([x0, y0, x1, y1]) = self.edge_pieces(e).iter().map(geom::Piece::bbox)
                .reduce(|a, b| [a[0].min(b[0]), a[1].min(b[1]), a[2].max(b[2]), a[3].max(b[3])]) else { continue };
            let pad = LANE_REACH_M * self.k_at(y0).max(self.k_at(y1));
            let near = self.grid.in_box([x0 - pad, y0 - pad, x1 + pad, y1 + pad])
                .unwrap_or_else(|| (0..self.edge_count() as u32).collect());
            out.extend(near.into_iter().filter(|&f| f != e && self.edge_ok(f)));
        }
        out
    }

    pub(crate) fn stations_near(&self, pieces: &[u32]) -> std::collections::BTreeSet<u32> {
        self.pieces_beside(pieces).into_iter().flat_map(|f| {
            let ends = [self.edge_a[f as usize], self.edge_b[f as usize]];
            self.platforms_on(f, 0.0).into_iter().map(|p| p.node).chain(ends)
        }).filter(|&n| self.station_faced(n)).map(|n| self.spread_node(n)).collect()
    }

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
            let gone = self.gone_crossovers(&nodes);
            let scope = SpreadScope { allowed: None, gone: &gone };
            let mut groups = vec![];
            self.for_each_group(&plats, scope, Some(added), PLATFORM_STRIP_M, |e, mid, mut ls| {
                if self.beside_delta(sn, &mut ls, added) {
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

    /// T-4827: the tracks side by side at chainage `s` of piece `e` over a span `span` m long, left to right looking a to
    /// b: `e`'s own, and those of the live pieces beside it (parallel there and at the span's ends, level, neither a busway,
    /// long enough for the span), chained outward according to `lane_gap_max`.
    /// T-3976: and the offsets of the nearest such track past that run on the left and on the right, where there is one.
    pub fn lanes_around(&self, e: u32, s: f64, span: f64) -> (Vec<Lane>, [Option<f64>; 2]) {
        let (lanes, outside, _) = self.lanes_around_in(e, s, span, SpreadScope::default(), false, None);
        (lanes, outside)
    }

    /// T-5170: `lanes_around`, optionally restricted to pieces in `scope.allowed` (so S-only refreshes and stored-subset
    /// pricing never pull in parallel track drawn since the spread was stored). When `keep_own`, a gap between two
    /// tracks of `e` itself never ends the group (a first-row add or middle-track delete leaves a wide gap inside `e`).
    /// Also returns any extra crossover ids from blueprint stations on neighbouring pieces that made those pieces whole.
    pub(super) fn lanes_around_in(&self, e: u32, s: f64, span: f64, scope: SpreadScope<'_>, keep_own: bool, partial: Option<&[(u32, u8)]>) -> (Vec<Lane>, [Option<f64>; 2], Vec<u32>) {
        let len = self.edge_len[e as usize];
        let s = s.clamp(0.0, len);
        let (x, y, th) = geom::pos_at(self.edge_pieces(e), s);
        let k = self.k_at(y);
        let pitch = TRACK_PITCH_M * k;
        let half = span / 2.0;
        let h0 = geom::height_at(self.edge_vert(e), s);
        let left = |px: f64, py: f64, th: f64| super::super::frame::wrap_dx(px - x) * -th.sin() + (py - y) * th.cos();
        // a track's place left of its piece's centre line, plane m: its slot's, or its own base offset (T-4727)
        let place = |r: &TrackRec, i: usize, n: usize| r.off.map_or(((n - 1 - i) as f64 - (n as f64 - 1.0) / 2.0) * pitch, |c| c.own_line_m() * k);
        let n = self.edge_recs[e as usize].recs().len();
        let mut lanes: Vec<Lane> = self.edge_recs[e as usize].recs().iter().enumerate().map(|(i, r)| Lane { piece: e, chain: s, slot: i, key: r.key, off: place(r, i, n), turned: false }).collect();
        let reach = LANE_REACH_M * k;
        // T-5418: split track is the same track, so spans and the parallel test run on across inline nodes; `e`'s own
        // corridor is `e`, and of a piece beside split near the click only the half nearest it counts
        let span_e = self.corridor_span_skip(e, s, half + reach, scope.gone).0;
        let mut spans: Vec<(u32, Vec<u32>)> = vec![(e, span_e.iter().map(|w| w.piece).collect())];
        let mut extra_gone: Vec<u32> = vec![];
        if !self.edge_busway(e) && (!keep_own || self.corridor_span_skip(e, s, half, scope.gone).1) {
            let span_plat = partial.map(|_| self.corridor_span_skip(e, s, half, scope.gone).0);
            let box_r = if partial.is_some() { reach + half * k } else { reach };
            let b = [x - box_r, y - box_r, x + box_r, y + box_r];
            let near = self.grid.in_box(b).unwrap_or_else(|| (0..self.edge_count() as u32).collect());
            let aside = |qx: f64, qy: f64| {
                let (w, sp, _) = self.project_span(&span_e, qx, qy);
                let (ex, ey, eth) = geom::pos_at(self.edge_pieces(w.piece), sp);
                let side = super::super::frame::wrap_dx(qx - ex) * -eth.sin() + (qy - ey) * eth.cos();
                if w.rev { -side } else { side }
            };
            let end_at = |w: &super::super::Win, last: bool| geom::pos_at(self.edge_pieces(w.piece), w.at(last));
            let pos_in = |wins: &[super::super::Win], p: u32, at: f64| -> f64 {
                let mut acc = 0.0;
                for w in wins {
                    if w.piece == p {
                        return acc + if w.rev { w.to - at } else { at - w.from };
                    }
                    acc += w.to - w.from;
                }
                acc
            };
            for f in near {
                if spans[0].1.contains(&f) || !self.edge_ok(f) || scope.allowed.is_some_and(|a| !a.has_piece(f)) || self.edge_busway(f) {
                    continue;
                }
                let is_partial = partial.is_some_and(|a| a.iter().any(|&(p, _)| p == f));
                let (sf, dist) = self.project(f, x, y);
                if !is_partial && dist > reach {
                    continue;
                }
                let (mut span_f, mut whole) = self.corridor_span_skip(f, sf, half, scope.gone);
                if !whole && !is_partial {
                    let mut try_gone = scope.gone.to_vec();
                    let add_from = |piece: u32, try_gone: &mut Vec<u32>| -> bool {
                        let mut hit = false;
                        for po in self.platforms_on(piece, 1.0) {
                            for xo in self.crossovers_in_way(po.node) {
                                if !try_gone.contains(&xo) {
                                    try_gone.push(xo);
                                    hit = true;
                                }
                            }
                        }
                        hit
                    };
                    let mut added = add_from(f, &mut try_gone);
                    loop {
                        for (w, outer_end) in [
                            (&span_f[0], if span_f[0].rev { 1 } else { 0 }),
                            (span_f.last().unwrap(), if span_f.last().unwrap().rev { 0 } else { 1 }),
                        ] {
                            let at_end = if outer_end == 0 { w.from <= 1e-6 } else { w.to + 1e-6 >= self.edge_len[w.piece as usize] };
                            if !at_end { continue; }
                            let node = if outer_end == 0 { self.edge_a[w.piece as usize] } else { self.edge_b[w.piece as usize] };
                            for &c in self.node_ports[node as usize].ends() {
                                if let Some(hr) = self.crossover(c >> 1) {
                                    for h in hr.chain {
                                        added |= add_from(h.piece, &mut try_gone);
                                    }
                                }
                            }
                        }
                        if !added { break; }
                        (span_f, whole) = self.corridor_span_skip(f, sf, half, &try_gone);
                        if whole {
                            for xo in try_gone {
                                if !scope.gone.contains(&xo) && !extra_gone.contains(&xo) {
                                    extra_gone.push(xo);
                                }
                            }
                            break;
                        }
                        added = false;
                    }
                }
                let nearer = |g: u32| g != f && (self.project(g, x, y).1, g) < (dist, f);
                if (!whole && !is_partial) || span_f.iter().any(|w| nearer(w.piece)) {
                    continue;
                }
                let (px, py, thf) = geom::pos_at(self.edge_pieces(f), sf);
                let (lat, turned, chain) = if whole && dist <= reach {
                    if !parallel(thf, th) || (geom::height_at(self.edge_vert(f), sf) - h0).abs() > LANE_LEVEL_M {
                        continue;
                    }
                    (left(px, py, th), (thf - th).cos() < 0.0, sf)
                } else {
                    let plat = span_plat.as_deref().unwrap();
                    let (_, _, lat_d) = self.project_span(&span_e, px, py);
                    let (wp, spp, lat_p) = self.project_span(plat, px, py);
                    if lat_p > reach || (lat_p * lat_p - lat_d * lat_d).max(0.0).sqrt() > 0.1 * k {
                        continue;
                    }
                    let (ex, ey, mut eth) = geom::pos_at(self.edge_pieces(wp.piece), spp);
                    if wp.rev { eth += PI; }
                    if !parallel(thf, eth) || (geom::height_at(self.edge_vert(f), sf) - geom::height_at(self.edge_vert(wp.piece), spp)).abs() > LANE_LEVEL_M {
                        continue;
                    }
                    let lat = super::super::frame::wrap_dx(px - ex) * -eth.sin() + (py - ey) * eth.cos();
                    let turned = (thf - eth).cos() < 0.0;
                    let delta = pos_in(plat, wp.piece, spp) - pos_in(plat, e, s);
                    (lat, turned, if turned { sf + delta } else { sf - delta })
                };
                // parallel over the span: as far to the side of `e` at its ends as at the click, each read square to `e` where it
                // is nearest, so a piece beside a curve is beside it
                let (qa, qb) = (end_at(&span_f[0], false), end_at(&span_f[span_f.len() - 1], true));
                let mid_aside = aside(px, py);
                if [qa, qb].iter().any(|q| (aside(q.0, q.1) - mid_aside).abs() > LANE_PARALLEL_M * k) {
                    continue;
                }
                let nf = self.edge_recs[f as usize].recs().len();
                for (i, r) in self.edge_recs[f as usize].recs().iter().enumerate() {
                    let own = place(r, i, nf);
                    lanes.push(Lane { piece: f, chain, slot: i, key: r.key, off: lat + if turned { -own } else { own }, turned });
                }
                spans.push((f, span_f.iter().map(|w| w.piece).collect()));
            }
        }
        lanes.sort_by(|a, b| b.off.total_cmp(&a.off));
        // the run of lanes with no gap over `lane_gap_max` that holds the hovered piece's, a lane within `LANE_SAME_M` of
        // its neighbour dropped
        let joined = |a: &Lane, b: &Lane| spans.iter().any(|(p, ps)| *p == a.piece && ps.contains(&b.piece));
        let gap_max = |a: &Lane, b: &Lane| self.lane_gap_max(a, b, joined(a, b), k);
        let e_min = lanes.iter().filter(|l| l.piece == e).map(|l| l.off).fold(f64::INFINITY, f64::min);
        let mut run: Vec<Lane> = vec![];
        let mut out = [None; 2];
        for l in lanes {
            match run.last() {
                Some(p) if p.off - l.off < LANE_SAME_M * k => {
                    if l.piece == e {
                        *run.last_mut().unwrap() = l;
                    }
                }
                Some(p) if p.off - l.off > gap_max(p, &l) && !(keep_own && run.iter().any(|r| r.piece == e) && l.off >= e_min) => {
                    if run.iter().any(|r| r.piece == e) {
                        out[1] = Some(l.off);
                        break;
                    }
                    out[0] = Some(p.off);
                    run.clear();
                    run.push(l);
                }
                _ => run.push(l),
            }
        }
        (run, out, extra_gone)
    }

    /// Each lane around `(e, mid)` over `plen`, its corridor pieces, outside neighbours, faces (in `e`'s frame),
    /// shift (ground m, left of `e`), `k` at `(e, mid)`, and the union `[rel_lo, rel_hi]` span across its corridor
    /// platforms. None when no lane has a platform face.
    pub(super) fn lane_shifts(&self, e: u32, mid: f64, plen: f64, plats: &[SpreadPlatform], scope: SpreadScope<'_>, partial: Option<&[(u32, u8)]>, strip_m: f64) -> Option<LaneShifts> {
        let (s, _) = self.cover_sample(e, mid, plen / 2.0);
        let (lanes, outside, extra_gone) = self.lanes_around_in(e, s, plen, scope, true, partial);
        let mut gone = scope.gone.to_vec();
        gone.extend(extra_gone);
        let k = self.k_at(geom::pos_at(self.edge_pieces(e), s).1);
        let span = [-plen / 2.0, plen / 2.0];
        let corrs = self.lane_corridors(&lanes, plats, span, &gone);
        let (faces, mut rel) = Self::lane_faces(&lanes, &corrs, plats);
        if !rel[0].is_finite() {
            rel = span;
        }
        let gaps = self.narrowest_gaps(&lanes, &corrs, rel, k);
        let shift = Self::solve_shifts(&lanes, &faces, &gaps, k, None, strip_m, !self.spreads_known, None)?;
        Some(LaneShifts { lanes, corrs, outside, faces, gaps, shift, k, rel, gone })
    }

    fn lane_corridors(&self, lanes: &[Lane], plats: &[SpreadPlatform], [mut slo, mut shi]: [f64; 2], gone: &[u32]) -> Vec<Vec<(u32, u8, bool, f64)>> {
        for l in lanes {
            for &(pp, pk, pm, ph, _) in plats {
                if pp == l.piece && pk == l.key {
                    let (lo, hi) = if l.turned { (l.chain - (pm + ph), l.chain - (pm - ph)) } else { (pm - ph - l.chain, pm + ph - l.chain) };
                    slo = slo.min(lo);
                    shi = shi.max(hi);
                }
            }
        }
        lanes.iter().map(|l| self.lane_corridor(l, slo, shi, gone)).collect()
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
                    let width = self.track_laid_at(piece, key, s).gap(self.track_laid_at(piece, other, s));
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
    pub(super) fn strips_clear<'a, I: Iterator<Item = &'a Push>>(&self, plats: &[SpreadPlatform], pushes: &'a [Push], others: impl Fn(u32) -> I, scope: SpreadScope<'_>) -> bool {
        let need = PLATFORM_STRIP_M;
        let offset = |e: u32, key, s, shifts: &[&Push]| {
            (self.track_laid_at(e, key, s) + shifts.iter().filter(|p| p.key == key)
                .map(|p| push_at(p, s, self.edge_len[e as usize])).sum()).own_line_m()
        };
        let shifts = |e| pushes.iter().filter(move |p| p.piece == e).chain(others(e)).collect::<Vec<_>>();
        let reach = |e: u32, ps: &[&Push]| self.edge_recs[e as usize].reach_m() + ps.iter().map(|p| p.d.out()).sum::<f64>();
        for &(home, key, mid, half, face) in plats {
            // The anchor spans all its cover tuples, including those with off-piece midpoints.
            if face == 0 || !(0.0..=self.edge_len[home as usize]).contains(&mid) { continue; }
            let Some(slot) = self.edge_recs[home as usize].slot_of(key) else { continue };
            for (w, key) in self.track_span(home, slot as usize, mid, half, scope.gone).0 {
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
                    let restricted = scope.allowed.is_some_and(|a| !a.has_piece(f)) && !pushes.iter().any(|p| p.piece == f);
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
                            if restricted && (off - self.track_laid_at(f, r.key, sf).own_line_m()).abs() < 1e-6 { continue; }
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

    fn has_strip(faces: &[Option<u8>], g: usize) -> bool {
        faces[g].is_some_and(|f| u16::from(f) & FACE_RIGHT != 0) || faces[g + 1].is_some_and(|f| u16::from(f) & FACE_LEFT != 0)
    }

    fn gap_deficit(gap: f64, faces: &[Option<u8>], g: usize, strip_m: f64, legacy: bool, kept: Option<f64>) -> f64 {
        let strip = Self::has_strip(faces, g);
        let need = if !strip {
            TRACK_PITCH_M
        } else if let Some(k) = kept {
            k
        } else {
            platform_gap_need(gap, strip_m, legacy)
        };
        let short = need - gap;
        if !strip && (0.0..QUANT).contains(&short) { 0.0 } else { short }
    }

    fn faced_middle(lanes: &[Lane], faces: &[Option<u8>]) -> Option<f64> {
        let (i0, i1) = (faces.iter().position(Option::is_some)?, faces.iter().rposition(Option::is_some)?);
        Some((lanes[i0].off + lanes[i1].off) / 2.0)
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_shifts(lanes: &[Lane], faces: &[Option<u8>], gaps: &[f64], k: f64, middle: Option<f64>, strip_m: f64, legacy: bool, kept: Option<&[Option<f64>]>) -> Option<Vec<f64>> {
        let middle = middle.or_else(|| Self::faced_middle(lanes, faces))?;
        let mut shift = vec![0.0f64; lanes.len()];
        // A negative deficit absorbs movement from the next track in, including room already made by a jog.
        let deficit = |g| Self::gap_deficit(gaps[g], faces, g, strip_m, legacy, kept.and_then(|k| k[g]));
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
    /// `lane_shifts` only during legacy load (`!spreads_known`) or for a station laid `with` the ones being solved.
    pub(super) fn station_track_shift(&self, m: u32, piece: u32, key: u8, with: LaidWith<'_>) -> f64 {
        if !self.station_faced(m) {
            return 0.0;
        }
        if self.spreads_known && !self.is_laid_with(with, m) {
            if let Ok(pushes) = self.station_spread(m) {
                return pushed_d(&pushes, piece, key, [0.0, self.edge_len[piece as usize]]).unwrap_or_default();
            }
            return 0.0;
        }
        let (all_nodes, plats) = if let LaidWith::Held(_) = with {
            gather_members(&self.held_members(m, None).0, |s| self.station_plats(s, true))
        } else {
            let (nodes, plats) = self.station_plats(m, with.planned());
            let (nodes, plats, _) = self.expand_cluster(&nodes, plats, with.planned(), None);
            (nodes, plats)
        };
        let gone = self.gone_crossovers(&all_nodes);
        let scope = SpreadScope { allowed: None, gone: &gone };
        let mut found = 0.0;
        let _ = self.for_each_group(&plats, scope, None, PLATFORM_STRIP_M, |_, _, mut ls| -> Result<(), ()> {
            if let Some(i) = ls.lanes.iter().position(|l| l.piece == piece && l.key == key) {
                // A full walk here could ask the same question back across the seam.
                if self.spreads_known {
                    self.spread_delta(&mut ls, &self.spread_before(m, self.stored_spread_group(m).0), None, PLATFORM_STRIP_M);
                }
                found = if ls.lanes[i].turned { -ls.shift[i] } else { ls.shift[i] };
                return Err(());
            }
            Ok(())
        });
        found
    }

    fn nearest_kept(lanes: &[Lane], i: usize, added: &[(u32, u8)]) -> Option<usize> {
        let kept = |j: usize| !added.contains(&(lanes[j].piece, lanes[j].key));
        if kept(i) { Some(i) } else { (0..lanes.len()).filter(|&j| kept(j)).min_by_key(|&j| (lanes[j].piece != lanes[i].piece, i.abs_diff(j))) }
    }

    fn lane_stored(ls: &LaneShifts, i: usize, pushes: &[Push], rel: [f64; 2]) -> f64 {
        let (l, corr) = (&ls.lanes[i], &ls.corrs[i]);
        corr.iter().find_map(|&(piece, key, rev, chain)| {
            let turned = l.turned ^ rev;
            pushed_d(pushes, piece, key, Self::lane_span(turned, chain, rel))
                .map(|d| if turned { -d } else { d })
        }).unwrap_or(0.0)
    }

    fn added_positions(&self, ls: &LaneShifts, stored_pushes: &[Push], added: &[(u32, u8)], strip_m: f64) -> Option<Vec<f64>> {
        let n = ls.lanes.len();
        let nearest: Vec<usize> = (0..n).map(|i| Self::nearest_kept(&ls.lanes, i, added)).collect::<Option<_>>()?;
        let mut pos: Vec<f64> = (0..n).map(|i| if nearest[i] == i { Self::lane_stored(ls, i, stored_pushes, ls.rel) } else { 0.0 }).collect();
        let legacy = !self.spreads_known;
        let deficit = |g| Self::gap_deficit(ls.gaps[g], &ls.faces, g, strip_m, legacy, None);
        for i in (0..n).rev() {
            if nearest[i] > i {
                pos[i] = (pos[i + 1] + deficit(i)).max(0.0);
            }
        }
        for i in 0..n {
            if nearest[i] < i {
                pos[i] = (pos[i - 1] - deficit(i - 1)).min(0.0);
            }
        }
        Some(pos)
    }

    pub(super) fn beside_delta(&self, sn: u32, ls: &mut LaneShifts, added: &[(u32, u8)]) -> bool {
        let stored_pushes = self.stored_spread(self.stored_spread_group(sn).0);
        let Some(pos) = self.added_positions(ls, stored_pushes, added, PLATFORM_STRIP_M) else { return false };
        let mut extra = vec![0.0; ls.lanes.len()];
        for (i, d) in extra.iter_mut().enumerate() {
            let Some(j) = Self::nearest_kept(&ls.lanes, i, added) else { return false };
            if j == i {
                continue;
            }
            // A same-piece added track already inherited its neighbour's stored pushes; a lane on a new piece has none.
            let base = if ls.lanes[i].piece == ls.lanes[j].piece { pos[j] } else { 0.0 };
            *d = pos[i] - base;
        }
        ls.shift = extra;
        ls.shift.iter().any(|d| d.abs() >= 1e-6)
    }

    pub(super) fn spread_delta(&self, ls: &mut LaneShifts, before: &Before, added: Option<&[(u32, u8)]>, strip_m: f64) -> bool {
        // With no laid faces to subtract, adding the planned shift to a retained curve would count it twice.
        if (added.is_none() && (!before.has_pushes() || before.plats.is_empty())) || before.plats.iter().any(|p| !self.edge_ok(p.0))
            || (added.is_some() && before.pushes().any(|p| !self.edge_ok(p.piece))) {
            return false;
        }
        let before_pushes = before.all_pushes();
        let legacy = !self.spreads_known;
        if let Some(added) = added {
            let Some(pinned) = self.added_positions(ls, &before_pushes, added, strip_m) else { return false };
            let corrs = self.lane_corridors(&ls.lanes, &before.plats, ls.rel, &ls.gone);
            let (old_faces, _) = Self::lane_faces(&ls.lanes, &corrs, &before.plats);
            let kept = |i: usize| !added.contains(&(ls.lanes[i].piece, ls.lanes[i].key));
            let need_of = |g: usize| {
                let kept_need = (kept(g) && kept(g + 1) && Self::has_strip(&old_faces, g))
                    .then(|| (ls.gaps[g] + (pinned[g] - pinned[g + 1])).min(TRACK_PITCH_M + PLATFORM_STRIP_M));
                Self::gap_deficit(ls.gaps[g], &ls.faces, g, strip_m, legacy, kept_need)
            };
            if pinned.windows(2).enumerate().any(|(g, d)| need_of(g) > d[0] - d[1] + 1e-6) {
                return false;
            }
            ls.shift = pinned;
            return true;
        }
        // The old faces can all be across a joint from the current anchor, or shifted by a rejoin.
        let corrs = self.lane_corridors(&ls.lanes, &before.plats, ls.rel, &ls.gone);
        let (old_faces, rel) = Self::lane_faces(&ls.lanes, &corrs, &before.plats);
        let old_gaps = self.narrowest_gaps(&ls.lanes, &corrs, rel, ls.k);
        let stored_rel = if rel[0].is_finite() { rel } else { ls.rel };
        let stored: Vec<f64> = (0..ls.lanes.len()).map(|i| Self::lane_stored(ls, i, &before_pushes, stored_rel)).collect();
        let kept_need: Vec<Option<f64>> = (0..ls.lanes.len().saturating_sub(1)).map(|g| {
            Self::has_strip(&old_faces, g).then(|| {
                let laid = old_gaps[g] + (stored[g] - stored[g + 1]);
                laid.min(TRACK_PITCH_M + PLATFORM_STRIP_M)
            })
        }).collect();
        let mid = Self::faced_middle(&ls.lanes, &old_faces);
        let old = mid.and_then(|m| Self::solve_shifts(&ls.lanes, &old_faces, &old_gaps, ls.k, Some(m), strip_m, legacy, Some(&kept_need)));
        let target = old.as_ref().and_then(|_| Self::solve_shifts(&ls.lanes, &ls.faces, &ls.gaps, ls.k, mid, strip_m, legacy, Some(&kept_need)));
        let new_shift = target.as_deref().unwrap_or(&ls.shift);
        let pinned: Vec<f64> = (0..ls.lanes.len()).map(|i| {
            let base = old.as_ref().map_or(0.0, |d| d[i]);
            stored[i] + (new_shift[i] - base)
        }).collect();
        if pinned.windows(2).enumerate().any(|(g, d)| Self::gap_deficit(ls.gaps[g], &ls.faces, g, strip_m, legacy, kept_need[g]) > d[0] - d[1] + 1e-6) {
            return false;
        }
        ls.shift = pinned;
        true
    }
}
