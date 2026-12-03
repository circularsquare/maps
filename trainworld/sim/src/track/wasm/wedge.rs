//! T-3979: tapering (wedge / Keilbahnhof) platforms between diverging tracks at a Y, and drawn platforms (T-3859)
//! compiled as a placement gesture to ordinary `PlatformAt::On` records (no custom polygon save block).

use super::super::draw::{template_faces, Pick, TEMPLATE_ISLAND, TEMPLATE_SIDE};
use super::super::*;
use super::{slots_of, Part};
use crate::track::building;
use crate::track::frame::wrap_dx;
use crate::track::net::{PlatformAt, FACE_LEFT, FACE_RIGHT, FACE_SIDES};
use crate::track::tracks::MAX_TRACKS;

/// Narrow-tip minimum centre-to-centre gap between facing inner tracks of a wedge, ground m (leaves >= 2 m platform).
pub const WEDGE_MIN_GAP_M: f64 = 6.0;
/// Widest centre-to-centre gap for Island auto-wedge detection, ground m.
pub const WEDGE_MAX_GAP_M: f64 = 50.0;
/// Widest centre-to-centre gap for rendering an existing derived wedge (e.g. after lengthening), ground m.
pub const WEDGE_RENDER_MAX_GAP_M: f64 = 80.0;
/// Maximum heading divergence sin(|th_b - th_a|) for a wedge (~45 deg).
pub const WEDGE_MAX_SIN: f64 = 0.7;
/// Maximum height difference between wedge legs or drawn-platform tracks, m (matches `LANE_LEVEL_M`).
pub const WEDGE_LEVEL_M: f64 = 2.0;
/// How close a track outside a drawn polygon may run to a polygon edge and still be served, ground m.
pub const DRAWN_EDGE_TOL_M: f64 = 3.0;
/// Step along each candidate piece when measuring drawn-polygon contact, m.
const DRAWN_SAMPLE_M: f64 = 2.0;
/// Length rounding step for drawn platforms, m (Anita's call #4).
const DRAWN_LEN_STEP: u16 = 20;

/// Result of Island auto-wedge detection at a Y.
pub(in super::super) enum WedgePick {
    Parts(Vec<Part>),
    TooNarrow,
}

fn dist_to_poly_edges(poly: &[[f64; 2]], pt: [f64; 2]) -> f64 {
    let n = poly.len();
    let mut best = f64::INFINITY;
    for i in 0..n {
        let d = building::seg_gap(pt, pt, poly[i], poly[(i + 1) % n]);
        if d < best {
            best = d;
        }
    }
    best
}

fn track_world_pos(net: &Network, _api: &TrackApi, e: u32, slot: usize, s: f64) -> (f64, f64, f64, f64) {
    let len = net.edge_len[e as usize];
    let sc = s.clamp(0.0, len);
    let (x, y, th) = geom::pos_at(net.edge_pieces(e), sc);
    let k = net.k_at(y);
    let rec = &net.edge_recs[e as usize].recs()[slot];
    let off = net.track_off_at(e, rec.key, sc) * k;
    (x - off * th.sin(), y + off * th.cos(), th, k)
}

impl TrackApi {
    /// Measure a potential wedge pair between track `(ea, slot_a)` with face `face_a` (in `ea`'s left/right frame)
    /// and track `(eb, slot_b)` with face `face_b` (in `eb`'s left/right frame).
    /// Returns `Some((turned, min_gap, max_gap))` if the tracks are same family & level, within `WEDGE_MAX_SIN`,
    /// face each other across a non-crossing gap, and `max_gap <= max_gap_limit`.
    #[allow(clippy::too_many_arguments)]
    fn measure_wedge_pair(
        &self,
        ea: u32,
        ma: f64,
        slot_a: usize,
        face_a: u16,
        plat_a: f64,
        eb: u32,
        mb: f64,
        slot_b: usize,
        face_b: u16,
        plat_b: f64,
        max_gap_limit: f64,
    ) -> Option<(bool, f64, f64)> {
        let net = &self.w.net;
        if ea == eb || !net.edge_ok(ea) || !net.edge_ok(eb) {
            return None;
        }
        if net.edge_kind[ea as usize].spec().family != net.edge_kind[eb as usize].spec().family {
            return None;
        }
        let (len_a, len_b) = (net.edge_len[ea as usize], net.edge_len[eb as usize]);
        let (ma_c, mb_c) = (ma.clamp(0.0, len_a), mb.clamp(0.0, len_b));
        if (geom::height_at(net.edge_vert(ea), ma_c) - geom::height_at(net.edge_vert(eb), mb_c)).abs() > WEDGE_LEVEL_M {
            return None;
        }
        let (ax, ay, ath, _) = track_world_pos(net, self, ea, slot_a, ma_c);
        let (bx, by, bth, _) = track_world_pos(net, self, eb, slot_b, mb_c);
        if (bth - ath).sin().abs() > WEDGE_MAX_SIN {
            return None;
        }
        let turned = (bth - ath).cos() < 0.0;
        let lat_mid = wrap_dx(bx - ax) * -ath.sin() + (by - ay) * ath.cos();
        if lat_mid.abs() < 1e-3 {
            return None;
        }
        let side = lat_mid.signum(); // +1: B is left of A, -1: B is right of A
        let a_faces_b = if side > 0.0 { face_a & FACE_LEFT != 0 } else { face_a & FACE_RIGHT != 0 };
        let a_side_on_b = if turned { side } else { -side };
        let b_faces_a = if a_side_on_b > 0.0 { face_b & FACE_LEFT != 0 } else { face_b & FACE_RIGHT != 0 };
        if !a_faces_b || !b_faces_a {
            return None;
        }
        let (ha, hb) = (plat_a / 2.0, plat_b / 2.0);
        let (mut min_gap, mut max_gap) = (f64::INFINITY, 0.0f64);
        for i in 0..=4 {
            let t = i as f64 / 4.0;
            let sa_t = (ma - ha + t * plat_a).clamp(0.0, len_a);
            let sb_t = (if turned { mb + hb - t * plat_b } else { mb - hb + t * plat_b }).clamp(0.0, len_b);
            let (apx, apy, ath_t, k_t) = track_world_pos(net, self, ea, slot_a, sa_t);
            let (bpx, bpy, _, _) = track_world_pos(net, self, eb, slot_b, sb_t);
            let (dx, dy) = (wrap_dx(bpx - apx), bpy - apy);
            let lat_t = dx * -ath_t.sin() + dy * ath_t.cos();
            if lat_t * side <= 0.0 {
                return None;
            }
            let gap = dx.hypot(dy) / k_t;
            min_gap = min_gap.min(gap);
            max_gap = max_gap.max(gap);
        }
        if max_gap > max_gap_limit {
            return None;
        }
        Some((turned, min_gap, max_gap))
    }

    /// T-3979: Island auto-wedge in a Y. Called when `TEMPLATE_ISLAND` hovers piece `e` and `across_parts` found no
    /// parallel neighbour. Finds the nearest diverging leg `f` on the pointer's side of `e` (or either side for single
    /// track when hovering near the centreline). Returns `TooNarrow` when a diverging leg exists but the narrow tip is
    /// tighter than `WEDGE_MIN_GAP_M` (6 m).
    pub(in super::super) fn wedge_parts(&self, e: u32, s: f64, platform: u16, pick: Pick) -> Option<WedgePick> {
        let pt = pick.pt.filter(|_| pick.template == TEMPLATE_ISLAND)?;
        let net = &self.w.net;
        if !net.edge_ok(e) {
            return None;
        }
        let len_e = net.edge_len[e as usize];
        let plat = platform as f64;
        let half = plat / 2.0;
        let sc = s.clamp(0.0, len_e);
        let (x, y, th) = geom::pos_at(net.edge_pieces(e), sc);
        let k = net.k_at(y);
        let lp = wrap_dx(pt[0] - x) * -th.sin() + (pt[1] - y) * th.cos();
        let recs_e = net.edge_recs[e as usize].recs();
        let n_e = recs_e.len();
        let e_left = net.track_off_at(e, recs_e[0].key, sc) * k;
        let e_right = net.track_off_at(e, recs_e[n_e - 1].key, sc) * k;
        let want_side: Option<f64> = if n_e >= 2 {
            // Pointer over `e`'s own tracks -> normal island on `e`, not a wedge
            if lp <= e_left && lp >= e_right {
                return None;
            }
            Some(if lp > e_left { 1.0 } else { -1.0 })
        } else if lp.abs() > 0.5 * TRACK_PITCH_M * k {
            Some(lp.signum())
        } else {
            None
        };

        let reach = (WEDGE_MAX_GAP_M + MAX_TRACKS as f64 * TRACK_PITCH_M + 10.0) * k;
        let bbox = [x - reach, y - reach, x + reach, y + reach];
        let cand = net.grid.in_box(bbox).unwrap_or_else(|| (0..net.edge_count() as u32).collect());

        let mut best: Option<(f64, Vec<Part>)> = None;
        let mut saw_too_narrow = false;
        for f in cand {
            if f == e || !net.edge_ok(f) || net.edge_kind[f as usize].spec().family != net.edge_kind[e as usize].spec().family {
                continue;
            }
            let lf = net.edge_len[f as usize];
            if lf < plat + 2.0 {
                continue;
            }
            let (sf_raw, dist) = net.project(f, x, y);
            if dist > reach {
                continue;
            }
            let sf = sf_raw.clamp(half + 1.0, lf - half - 1.0);
            if (sf - sf_raw).abs() > 0.25 * plat {
                continue;
            }
            let (px, py, thf) = geom::pos_at(net.edge_pieces(f), sf);
            if (thf - th).sin().abs() > WEDGE_MAX_SIN {
                continue;
            }
            let lat_mid = wrap_dx(px - x) * -th.sin() + (py - y) * th.cos();
            if lat_mid.abs() < 1e-3 {
                continue;
            }
            let side = lat_mid.signum();
            if want_side.is_some_and(|ws| ws != side) {
                continue;
            }
            let turned = (thf - th).cos() < 0.0;
            let n_f = net.edge_recs[f as usize].recs().len();
            let (slot_e, face_e) = if side > 0.0 { (0, FACE_LEFT) } else { (n_e - 1, FACE_RIGHT) };
            let e_side_on_f = if turned { side } else { -side };
            let (slot_f, face_f) = if e_side_on_f > 0.0 { (0, FACE_LEFT) } else { (n_f - 1, FACE_RIGHT) };

            let Some((_, min_gap, max_gap)) =
                self.measure_wedge_pair(e, s, slot_e, face_e, plat, f, sf, slot_f, face_f, plat, WEDGE_MAX_GAP_M)
            else {
                continue;
            };
            if min_gap < WEDGE_MIN_GAP_M - 1e-6 {
                saw_too_narrow = true;
                continue;
            }
            let score = (min_gap + max_gap) * 0.5;
            if best.as_ref().is_none_or(|b| score < b.0) {
                let (fe, ff) = if pick.room { (face_e as u32, face_f as u32) } else { (0, 0) };
                best = Some((score, vec![(e, s, 1 << slot_e, fe << (2 * slot_e)), (f, sf, 1 << slot_f, ff << (2 * slot_f))]));
            }
        }
        if let Some((_, parts)) = best {
            Some(WedgePick::Parts(parts))
        } else if saw_too_narrow {
            Some(WedgePick::TooNarrow)
        } else {
            None
        }
    }

    /// T-3979, T-5253: `station_pick`'s row format for a wedge (`[joined, count, x0, y0, x1, y1, way, state, off, face, ...]`)
    /// over all tracks of the two wedge legs, aligned in `e`'s direction.
    pub(in super::super) fn station_pick_wedge(&self, e: u32, s: f64, platform: u16, parts: &[Part], pick: Pick) -> Vec<f64> {
        let net = &self.w.net;
        let sc = s.clamp(0.0, net.edge_len[e as usize]);
        let (ex, ey, eth) = geom::pos_at(net.edge_pieces(e), sc);
        let kh = net.k_at(ey);

        let key_of = |p: &PlatformAt| match p {
            PlatformAt::On { key, .. } => Some(*key),
            _ => None,
        };
        let mut joined = -1.0;
        let mut plan: Vec<(u32, f64, u16, Vec<u8>, Vec<u8>, u32)> = vec![];
        for &(p, sp, mask, faces) in parts {
            let (mid, plat, have) = match self.anchor_joined(p, sp, platform) {
                Some(m) => {
                    let Some((d, mid)) = net.station_data(m).zip(net.anchor_of(m).map(|x| x.1)) else { return vec![] };
                    if joined < 0.0 {
                        joined = m as f64;
                    }
                    (mid, d.platform, d.at.all().filter_map(key_of).collect())
                }
                None => (sp, platform, vec![]),
            };
            let want = self.part_to_planned((p, mid, mask, faces), pick.room).2.iter().filter_map(key_of).collect();
            plan.push((p, mid, plat, have, want, faces));
        }

        let total_tracks: usize = plan.iter().map(|q| net.edge_recs[q.0 as usize].recs().len()).sum();
        let mut out = vec![joined, total_tracks as f64];
        for &(p, mid, plat, ref have, ref want, faces) in &plan {
            let len = net.edge_len[p as usize];
            let half = plat as f64 / 2.0;
            let at = |c: f64| geom::pos_at(net.edge_pieces(p), c.clamp(0.0, len));
            let mid_pos = at(mid);
            let turned = p != e && (mid_pos.2 - eth).cos() < 0.0;
            let recs = net.edge_recs[p as usize].recs();
            let ways = net.slot_ways(p);
            for (slot, r) in recs.iter().enumerate() {
                let k = net.k_at(mid_pos.1);
                let own = net.track_off_at(p, r.key, mid) * k;
                let (mut a, mut b) = (at(mid - half), at(mid + half));
                if turned {
                    (a, b) = (b, a);
                }
                let (ax, ay) = (a.0 - own * a.2.sin(), a.1 + own * a.2.cos());
                let (bx, by) = (b.0 - own * b.2.sin(), b.1 + own * b.2.cos());
                let (mx, my) = ((ax + bx) * 0.5, (ay + by) * 0.5);
                let off_m = (wrap_dx(mx - ex) * -eth.sin() + (my - ey) * eth.cos()) / kh;
                let w = ways.get(slot).copied().unwrap_or(0);
                let (ab, ba) = if turned {
                    (crate::track::compile::WAY_BA, crate::track::compile::WAY_AB)
                } else {
                    (crate::track::compile::WAY_AB, crate::track::compile::WAY_BA)
                };
                let way = (w & ab != 0) as u8 + 2 * (w & ba != 0) as u8;
                let state = if have.contains(&r.key) { 2.0 } else if want.contains(&r.key) { 1.0 } else { 0.0 };
                let raw_face = ((faces >> (2 * slot)) & 3) as u16;
                let face = if turned { crate::track::net::spread_face_swap(raw_face) } else { raw_face };
                let row: [f64; super::super::stations::STATION_PICK_STRIDE] = [ax, ay, bx, by, way as f64, state, off_m, face as f64];
                out.extend(row);
            }
        }
        out
    }

    /// T-3979 / T-3859: compile a drawn polygon (`corners`: flat plane x, y pairs) into `(parts, platform_len)` for
    /// `station_across`. Length is the shortest matched leg's contact length rounded down to 20 m steps, clamped to
    /// `[pmin, pmax]`. Enforces 6 m narrow-tip clearance between diverging facing legs.
    fn compile_drawn_platform(&self, corners: &[f64]) -> Result<(Vec<Part>, u16), Issue> {
        let net = &self.w.net;
        if corners.len() % 2 != 0 {
            return Err(Issue::BuildingCorners);
        }
        let c: Vec<[f64; 2]> = corners.chunks_exact(2).map(|p| [p[0], p[1]]).collect();
        if c.len() < building::MIN_CORNERS
            || c.len() > building::MAX_CORNERS
            || c.iter().any(|p| !p[0].is_finite() || !p[1].is_finite() || !net.inside_world(p[0], p[1]))
        {
            return Err(Issue::BuildingCorners);
        }
        let mean_y = c.iter().map(|p| p[1]).sum::<f64>() / c.len() as f64;
        let k = net.k_at(mean_y);
        let o = c[0];
        let g: Vec<[f64; 2]> = c.iter().map(|p| [wrap_dx(p[0] - o[0]) / k, (p[1] - o[1]) / k]).collect();
        let n = g.len();
        if (0..n).any(|i| (g[i][0] - g[(i + 1) % n][0]).hypot(g[i][1] - g[(i + 1) % n][1]) < building::MIN_EDGE_M) {
            return Err(Issue::BuildingCorners);
        }
        if building::edges_cross(&g) {
            return Err(Issue::BuildingEdgesCross);
        }

        let (mut x0, mut y0, mut x1, mut y1) = (f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
        for p in &c {
            (x0, y0, x1, y1) = (x0.min(p[0]), y0.min(p[1]), x1.max(p[0]), y1.max(p[1]));
        }
        let pad = (DRAWN_EDGE_TOL_M + MAX_TRACKS as f64 * TRACK_PITCH_M + 10.0) * k;
        let bbox = [x0 - pad, y0 - pad, x1 + pad, y1 + pad];
        let cand = net.grid.in_box(bbox).unwrap_or_else(|| (0..net.edge_count() as u32).collect());

        // Per matched track: (piece, slot, mid, contact_len, raw_face, both_inside)
        struct Hit {
            piece: u32,
            slot: usize,
            mid: f64,
            contact_len: f64,
            face: u16,
            both_in: bool,
        }
        let mut hits: Vec<Hit> = vec![];
        for e in cand {
            if !net.edge_ok(e) {
                continue;
            }
            let len = net.edge_len[e as usize];
            let (pmin, _) = net.edge_kind[e as usize].spec().platform;
            if len < pmin as f64 {
                continue;
            }
            let steps = (len / DRAWN_SAMPLE_M).ceil().max(1.0) as usize;
            let recs = net.edge_recs[e as usize].recs();
            for slot in 0..recs.len() {
                let mut best_run: Option<(f64, f64)> = None;
                let mut cur_start: Option<f64> = None;
                let mut last_in = 0.0f64;
                for i in 0..=steps {
                    let s = len * i as f64 / steps as f64;
                    let (tx, ty, _, _) = track_world_pos(net, self, e, slot, s);
                    let pt_g = [wrap_dx(tx - o[0]) / k, (ty - o[1]) / k];
                    let in_contact = building::inside(&g, pt_g) || dist_to_poly_edges(&g, pt_g) <= DRAWN_EDGE_TOL_M;
                    if in_contact {
                        if cur_start.is_none() {
                            cur_start = Some(s);
                        }
                        last_in = s;
                    } else if let Some(a) = cur_start.take() {
                        let span = last_in - a;
                        if best_run.is_none_or(|b| span > b.1 - b.0) {
                            best_run = Some((a, last_in));
                        }
                    }
                }
                if let Some(a) = cur_start {
                    let span = last_in - a;
                    if best_run.is_none_or(|b| span > b.1 - b.0) {
                        best_run = Some((a, last_in));
                    }
                }
                let Some((s_lo, s_hi)) = best_run else { continue };
                let contact_len = s_hi - s_lo;
                if contact_len + 1e-6 < pmin as f64 {
                    continue;
                }
                let mid = (s_lo + s_hi) * 0.5;
                let (mx, my, mth, _) = track_world_pos(net, self, e, slot, mid);
                let pt_g = [wrap_dx(mx - o[0]) / k, (my - o[1]) / k];
                let probe = 1.5;
                let pt_left = [pt_g[0] - probe * mth.sin(), pt_g[1] + probe * mth.cos()];
                let pt_right = [pt_g[0] + probe * mth.sin(), pt_g[1] - probe * mth.cos()];
                let (l_in, r_in) = (building::inside(&g, pt_left), building::inside(&g, pt_right));
                let (face, both_in) = match (l_in, r_in) {
                    (true, false) => (FACE_LEFT, false),
                    (false, true) => (FACE_RIGHT, false),
                    (true, true) => (0, true),
                    (false, false) => {
                        let dl = dist_to_poly_edges(&g, pt_left);
                        let dr = dist_to_poly_edges(&g, pt_right);
                        (if dl <= dr { FACE_LEFT } else { FACE_RIGHT }, false)
                    }
                };
                hits.push(Hit { piece: e, slot, mid, contact_len, face, both_in });
            }
        }

        if hits.is_empty() {
            return Err(Issue::PlatformOffTrack { node: u32::MAX });
        }

        // Check uniform track family and level
        let fam = net.edge_kind[hits[0].piece as usize].spec().family;
        let (pmin, pmax) = net.edge_kind[hits[0].piece as usize].spec().platform;
        let h0 = geom::height_at(net.edge_vert(hits[0].piece), hits[0].mid);
        for h in &hits[1..] {
            if net.edge_kind[h.piece as usize].spec().family != fam {
                return Err(Issue::StationFamily { node: u32::MAX });
            }
            if (geom::height_at(net.edge_vert(h.piece), h.mid) - h0).abs() > WEDGE_LEVEL_M {
                return Err(Issue::PlatformNotLevel { node: u32::MAX });
            }
        }

        // Shortest leg's contact length rounded down to 20 m steps, clamped to [pmin, pmax]
        let min_contact = hits.iter().map(|h| h.contact_len).fold(f64::INFINITY, f64::min);
        let raw_len = ((min_contact / DRAWN_LEN_STEP as f64).floor() as u16) * DRAWN_LEN_STEP;
        let platform = raw_len.clamp(pmin, pmax);

        // Group hits by piece into Parts
        let mut by_piece: Vec<(u32, Vec<&Hit>)> = vec![];
        for h in &hits {
            match by_piece.iter_mut().find(|x| x.0 == h.piece) {
                Some(entry) => entry.1.push(h),
                None => by_piece.push((h.piece, vec![h])),
            }
        }
        let mut parts: Vec<Part> = vec![];
        for (p, mut phits) in by_piece {
            phits.sort_by_key(|h| h.slot);
            let mid = phits.iter().map(|h| h.mid).sum::<f64>() / phits.len() as f64;
            let all_inside = phits.iter().all(|h| h.both_in);
            let side_faces = if all_inside && phits.len() >= 2 {
                Some(template_faces(TEMPLATE_SIDE, phits.len()))
            } else {
                None
            };
            let (mut mask, mut faces) = (0u32, 0u32);
            for (idx, h) in phits.iter().enumerate() {
                mask |= 1 << h.slot;
                let f = if let Some(sf) = &side_faces {
                    sf[idx]
                } else if h.both_in {
                    // Single track wholly inside polygon: pick the side with more interior room
                    let (mx, my, mth, _) = track_world_pos(net, self, p, h.slot, h.mid);
                    let pt_g = [wrap_dx(mx - o[0]) / k, (my - o[1]) / k];
                    let far = 4.0;
                    let l_far = building::inside(&g, [pt_g[0] - far * mth.sin(), pt_g[1] + far * mth.cos()]);
                    let r_far = building::inside(&g, [pt_g[0] + far * mth.sin(), pt_g[1] - far * mth.cos()]);
                    if r_far && !l_far { FACE_RIGHT } else { FACE_LEFT }
                } else {
                    h.face
                };
                faces |= (f as u32) << (2 * h.slot);
            }
            parts.push((p, mid, mask, faces));
        }

        // Enforce 6 m narrow-tip clearance between any two diverging facing legs
        let plat_f = platform as f64;
        for i in 0..parts.len() {
            let (ea, ma, mask_a, faces_a) = parts[i];
            let lanes_a = net.lanes_around(ea, ma, plat_f).0;
            let slots_a = slots_of(mask_a);
            for j in i + 1..parts.len() {
                let (eb, mb, mask_b, faces_b) = parts[j];
                if lanes_a.iter().any(|l| l.piece == eb) {
                    continue;
                }
                let slots_b = slots_of(mask_b);
                // Check innermost facing pair of slots between ea and eb
                for &sa in &[slots_a[0], *slots_a.last().unwrap()] {
                    let fa = ((faces_a >> (2 * sa)) & 3) as u16;
                    for &sb in &[slots_b[0], *slots_b.last().unwrap()] {
                        let fb = ((faces_b >> (2 * sb)) & 3) as u16;
                        if let Some((_, min_gap, _)) =
                            self.measure_wedge_pair(ea, ma, sa, fa, plat_f, eb, mb, sb, fb, plat_f, WEDGE_RENDER_MAX_GAP_M)
                        {
                            if min_gap < WEDGE_MIN_GAP_M - 1e-6 {
                                return Err(Issue::NoRoomToSpread { node: u32::MAX });
                            }
                        }
                    }
                }
            }
        }

        Ok((parts, platform))
    }

    fn drawn_platform_at(&mut self, corners: &[f64], name: String, dry: bool) -> u32 {
        let (parts, platform) = match self.compile_drawn_platform(corners) {
            Ok(v) => v,
            Err(i) => return self.refuse(i),
        };
        let own = self.new_own(&name);
        let st = StationData {
            platform,
            name,
            named: false,
            built: false,
            off: false,
            upgrades: 0,
            berth: None,
            day: 0,
            one: 0,
            fare: 0,
            own,
            road: None,
            at: Default::default(),
            id: None,
        };
        let pick = Pick { template: TEMPLATE_SIDE, count: 2, pt: None, room: true };
        let planned = self.parts_to_planned(&parts, pick.room);
        self.place_planned(&planned, &st, dry, false, pick)
    }
}

#[wasm_bindgen]
impl TrackApi {
    /// T-3979 / T-3859: place a station compiled from a drawn polygon (`corners`: flat plane x, y pairs).
    /// 0 done; 1 refused (`issue_kinds()` says why). One undoable edit.
    pub fn add_drawn_platform(&mut self, corners: &[f64], name: String) -> u32 {
        self.drawn_platform_at(corners, name, false)
    }

    /// T-3979 / T-3859: dry-run check of `add_drawn_platform` (sets `station_cost` and `issue_kinds()`).
    pub fn preview_drawn_platform(&mut self, corners: &[f64]) -> u32 {
        self.drawn_platform_at(corners, String::new(), true)
    }

    /// T-3979 / T-3859: live track preview for a drawn polygon: `[platform_len, track_count, x0, y0, x1, y1, way, state, off, ...]`
    /// (same 7-number-per-track format as `station_pick`, with `platform_len` in slot 0). Empty if invalid or 0 tracks.
    pub fn drawn_platform_pick(&self, corners: &[f64]) -> Vec<f64> {
        let Ok((parts, platform)) = self.compile_drawn_platform(corners) else { return vec![] };
        if parts.is_empty() {
            return vec![];
        }
        let pick = Pick { template: TEMPLATE_SIDE, count: 2, pt: None, room: true };
        let (e0, s0, _, _) = parts[0];
        let mut rows = self.station_pick_wedge(e0, s0, platform, &parts, pick);
        if !rows.is_empty() {
            rows[0] = platform as f64;
        }
        rows
    }

    /// T-3979: derived wedge pairs across all stations: flat 5-tuples `[node_a, node_b, turned, slot_a, slot_b]`
    /// where `node_a` and `node_b` are two anchors of the same `StationId` on diverging pieces whose innermost served
    /// tracks (`slot_a`, `slot_b`) face each other across the gap (`turned == 1` if `node_b`'s piece runs opposite to `node_a`'s).
    pub fn station_wedges(&self) -> Vec<u32> {
        let net = &self.w.net;
        let mut out = vec![];
        for n in 0..net.node_count() as u32 {
            if !net.node_ok(n) || net.anchor_of(n).is_none() || net.spread_node(n) != n {
                continue;
            }
            let Some(sid) = net.station_of(n) else { continue };
            let nodes = net.station_nodes(sid);
            if nodes.len() < 2 {
                continue;
            }
            // Gather (node, piece, mid, plat_len, slots_with_faces) for live anchors of this station
            let mut anchors: Vec<(u32, u32, f64, f64, Vec<(usize, u16)>)> = vec![];
            for &m in nodes {
                let Some((e, mid)) = net.anchor_of(m) else { continue };
                if !net.edge_ok(e) {
                    continue;
                }
                let recs = &net.edge_recs[e as usize];
                let mut sf: Vec<(usize, u16)> = vec![];
                for (_, p) in net.node_platforms(m) {
                    let Some(PlatformAt::On { piece, key, mid: pm, face }) = p.at() else { continue };
                    if piece != e {
                        continue;
                    }
                    let Some(slot) = recs.slot_of(key) else { continue };
                    let f = net.face_on_piece(piece, pm, face) & FACE_SIDES;
                    if let Some(x) = sf.iter_mut().find(|x| x.0 == slot as usize) {
                        x.1 |= f;
                    } else {
                        sf.push((slot as usize, f));
                    }
                }
                if sf.is_empty() {
                    continue;
                }
                sf.sort_unstable_by_key(|x| x.0);
                anchors.push((m, e, mid, net.platform_len(m) as f64, sf));
            }
            for i in 0..anchors.len() {
                let (na, ea, ma, pa, ref sfa) = anchors[i];
                let lanes_a = net.lanes_around(ea, ma, pa).0;
                for j in i + 1..anchors.len() {
                    let (nb, eb, mb, pb, ref sfb) = anchors[j];
                    if ea == eb || lanes_a.iter().any(|l| l.piece == eb) {
                        continue;
                    }
                    let mut best: Option<(f64, u32, usize, usize)> = None;
                    for &(sa, fa) in &[sfa[0], *sfa.last().unwrap()] {
                        for &(sb, fb) in &[sfb[0], *sfb.last().unwrap()] {
                            if let Some((turned, min_gap, max_gap)) =
                                self.measure_wedge_pair(ea, ma, sa, fa, pa, eb, mb, sb, fb, pb, WEDGE_RENDER_MAX_GAP_M)
                            {
                                if min_gap >= WEDGE_MIN_GAP_M - 0.5 {
                                    let score = (min_gap + max_gap) * 0.5;
                                    if best.as_ref().is_none_or(|b| score < b.0) {
                                        best = Some((score, turned as u32, sa, sb));
                                    }
                                }
                            }
                        }
                    }
                    if let Some((_, turned, sa, sb)) = best {
                        out.extend([na, nb, turned, sa as u32, sb as u32]);
                    }
                }
            }
        }
        out
    }
}

#[cfg(test)]
#[path = "wedge_tests.rs"]
mod wedge_tests;
