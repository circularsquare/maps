//! T-3979, T-5166: unified sim geometry rule for joined facing side platforms and Y wedges.
//! One derived rule (`island_stretch`, no saved island record): same track family, within 2 m height and 45 deg,
//! no live track between at that level, clear platform width strictly > 5 m up to 30 m (track centres > 9 m to 34 m),
//! over the longest contiguous qualifying stretch >= family minimum platform length (60 m rail, 20 m tram).

use super::super::draw::{Pick, TEMPLATE_ISLAND, TEMPLATE_SIDE, TEMPLATE_SINGLE};
use super::super::*;
use super::{Part, PlannedPiece};
use crate::track::building;
use crate::track::frame::wrap_dx;
use crate::track::net::{face_planned, PlatformAt, FACE_LEFT, FACE_RIGHT, FACE_SIDES};
use crate::track::tracks::MAX_TRACKS;

/// Minimum clear platform width between facing tracks of a joined island or Y wedge, ground m (strictly > 5 m).
pub const ISLAND_MIN_WIDTH_M: f64 = 5.0;
/// Maximum clear platform width between facing tracks of a joined island or Y wedge, ground m (<= 30 m).
pub const ISLAND_MAX_WIDTH_M: f64 = 30.0;
/// Minimum centre-to-centre gap (strictly > 9 m: 4 m track pitch + >5 m platform).
pub const ISLAND_MIN_GAP_M: f64 = TRACK_PITCH_M + ISLAND_MIN_WIDTH_M;
/// Maximum centre-to-centre gap (<= 34 m: 4 m track pitch + 30 m platform).
pub const ISLAND_MAX_GAP_M: f64 = TRACK_PITCH_M + ISLAND_MAX_WIDTH_M;
/// Sampling step along track A when finding the qualifying island stretch, ground m.
const ISLAND_SAMPLE_M: f64 = 5.0;
/// Maximum heading divergence sin(|th_b - th_a|) for a joined island or Y wedge (~45 deg).
pub const WEDGE_MAX_SIN: f64 = 0.7;
/// Maximum height difference between island legs, m (matches `LANE_LEVEL_M`).
pub const WEDGE_LEVEL_M: f64 = 2.0;

/// Result of Island auto-wedge detection at a Y.
pub(in super::super) enum WedgePick {
    Parts(Vec<Part>),
    TooNarrow,
}

/// Measured qualifying island stretch between two tracks on non-lane pieces.
#[derive(Clone, Copy, Debug)]
pub(in super::super) struct IslandStretch {
    pub turned: bool,
    /// Stretch endpoints as fractions in [0, 1] along A's platform (`[ma - plat_a/2, ma + plat_a/2]`), `a0 < a1`.
    pub a0: f64,
    pub a1: f64,
    /// Corresponding stretch endpoints as fractions in [0, 1] along B's platform (`b0` opposite `a0`, `b1` opposite `a1`).
    pub b0: f64,
    pub b1: f64,
    /// Facing side on A (`FACE_LEFT` or `FACE_RIGHT`, in A's piece frame).
    pub face_a: u16,
    /// Facing side on B (`FACE_LEFT` or `FACE_RIGHT`, in B's piece frame).
    pub face_b: u16,
    /// Minimum and maximum centre-to-centre gap over the qualifying stretch, ground m.
    pub min_gap: f64,
    pub max_gap: f64,
}

/// A facing station partner found when placing a Side/Single station across a qualifying gap.
#[derive(Clone, Copy, Debug)]
pub(in super::super) struct FacingJoin {
    pub partner: u32,
    pub partner_piece: u32,
    pub partner_slot: usize,
    /// Facing side in partner's piece frame (laid if partner's facing track has `face == 0`).
    pub partner_face: u16,
    pub our_piece: u32,
    pub our_key: u8,
    /// Facing side in our piece frame (laid if our facing track has `face == 0`).
    pub our_face: u16,
}

/// One derived island pair: `(node_a, node_b, turned, slot_a, slot_b, a0, a1, b0, b1)`.
pub(in super::super) type IslandRow = (u32, u32, u32, u32, u32, f64, f64, f64, f64);

/// Lay `face_piece_frame` (`FACE_LEFT` / `FACE_RIGHT` in `piece`'s frame) on any platform of `d` on `(piece, slot)`
/// that has no laid or planned face. When `hold_if_built && d.built`, holds the side in `face_plan` until Construct (T-4829).
pub(in super::super) fn lay_missing_face(
    net: &Network,
    d: &mut StationData,
    piece: u32,
    slot: usize,
    face_piece_frame: u16,
    hold_if_built: bool,
) -> bool {
    if !net.edge_ok(piece) || face_piece_frame == 0 {
        return false;
    }
    let Some(key) = net.edge_recs[piece as usize].recs().get(slot).map(|r| r.key) else {
        return false;
    };
    let mut changed = false;
    for i in 0..d.at.len() {
        let Some(p) = d.at.get_mut(i) else { continue };
        if let PlatformAt::On { piece: pp, key: pk, mid, face } = p {
            if *pp == piece && *pk == key && face_planned(*face) & FACE_SIDES == 0 {
                let fixed = net.face_on_piece(piece, *mid, face_piece_frame) & FACE_SIDES;
                *face = if hold_if_built && d.built {
                    crate::track::net::with_face_plan(*face, fixed)
                } else {
                    (*face & !FACE_SIDES) | fixed
                };
                changed = true;
            }
        }
    }
    changed
}

fn track_world_pos(net: &Network, e: u32, slot: usize, s: f64) -> (f64, f64, f64, f64) {
    let len = net.edge_len[e as usize];
    let sc = s.clamp(0.0, len);
    let (x, y, th) = geom::pos_at(net.edge_pieces(e), sc);
    let k = net.k_at(y);
    let rec = &net.edge_recs[e as usize].recs()[slot];
    let off = net.track_off_at(e, rec.key, sc) * k;
    (x - off * th.sin(), y + off * th.cos(), th, k)
}

/// True if any live track other than `ea` and `eb` at roughly the same level (within `WEDGE_LEVEL_M`)
/// enters or crosses the island polygon spanning `(ea, slot_a, sa0..sa1)` to `(eb, slot_b, sb0..sb1)`.
#[allow(clippy::too_many_arguments)]
fn has_track_between(
    net: &Network,
    ea: u32,
    slot_a: usize,
    sa0: f64,
    sa1: f64,
    eb: u32,
    slot_b: usize,
    sb0: f64,
    sb1: f64,
    side: f64,
    turned: bool,
) -> bool {
    let inset_m = TRACK_PITCH_M * 0.5;
    let m_steps = ((sa1 - sa0) / 10.0).ceil().clamp(2.0, 16.0) as usize;
    let (ox, oy, _, k) = track_world_pos(net, ea, slot_a, (sa0 + sa1) * 0.5);
    let a_side_on_b = if turned { side } else { -side };
    let mut poly: Vec<[f64; 2]> = Vec::with_capacity(2 * (m_steps + 1));
    let (mut x0, mut y0, mut x1, mut y1) = (f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
    let (mut h_min, mut h_max) = (f64::INFINITY, f64::NEG_INFINITY);

    let mut add_pt = |wx: f64, wy: f64, h: f64| {
        x0 = x0.min(wx);
        y0 = y0.min(wy);
        x1 = x1.max(wx);
        y1 = y1.max(wy);
        h_min = h_min.min(h);
        h_max = h_max.max(h);
        poly.push([wrap_dx(wx - ox) / k, (wy - oy) / k]);
    };

    for i in 0..=m_steps {
        let t = i as f64 / m_steps as f64;
        let sa = sa0 + (sa1 - sa0) * t;
        let (ax, ay, ath, ka) = track_world_pos(net, ea, slot_a, sa);
        let wx = ax + side * inset_m * ka * -ath.sin();
        let wy = ay + side * inset_m * ka * ath.cos();
        add_pt(wx, wy, geom::height_at(net.edge_vert(ea), sa));
    }
    for i in (0..=m_steps).rev() {
        let t = i as f64 / m_steps as f64;
        let sb = sb0 + (sb1 - sb0) * t;
        let (bx, by, bth, kb) = track_world_pos(net, eb, slot_b, sb);
        let wx = bx + a_side_on_b * inset_m * kb * -bth.sin();
        let wy = by + a_side_on_b * inset_m * kb * bth.cos();
        add_pt(wx, wy, geom::height_at(net.edge_vert(eb), sb));
    }

    let pad = (MAX_TRACKS as f64 * TRACK_PITCH_M + 4.0) * k;
    let bbox = [x0 - pad, y0 - pad, x1 + pad, y1 + pad];
    let cand = net.grid.in_box(bbox).unwrap_or_else(|| (0..net.edge_count() as u32).collect());
    let poly_len = poly.len();
    let seg_hits_poly = |p0: [f64; 2], p1: [f64; 2]| -> bool {
        if building::inside(&poly, p0) || building::inside(&poly, p1) {
            return true;
        }
        (0..poly_len).any(|i| building::seg_gap(p0, p1, poly[i], poly[(i + 1) % poly_len]) < 1e-6)
    };

    for ec in cand {
        if ec == ea || ec == eb || !net.edge_ok(ec) {
            continue;
        }
        let recs_c = net.edge_recs[ec as usize].recs();
        let n_c = recs_c.len();
        let pieces_c = net.edge_pieces(ec);
        let vert_c = net.edge_vert(ec);
        for p in pieces_c {
            if p.len <= 1e-6 {
                continue;
            }
            let segs = if p.k.abs() < 1e-12 {
                ((p.len / 25.0).ceil() as usize).max(1)
            } else {
                ((p.len / 10.0).ceil() as usize).max(1)
            };
            // Quick piece-end reject for straight pieces wholly outside the padded bbox
            if p.k.abs() < 1e-12 {
                let (ex0, ey0, _) = geom::pos_at(pieces_c, p.s0);
                let (ex1, ey1, _) = geom::pos_at(pieces_c, p.s0 + p.len);
                if ex0.max(ex1) < bbox[0] || ex0.min(ex1) > bbox[2] || ey0.max(ey1) < bbox[1] || ey0.min(ey1) > bbox[3] {
                    continue;
                }
            }
            for slot in 0..n_c {
                let (mut px, mut py, _, _) = track_world_pos(net, ec, slot, p.s0);
                let mut prev = [wrap_dx(px - ox) / k, (py - oy) / k];
                for j in 1..=segs {
                    let s_cur = p.s0 + p.len * (j as f64 / segs as f64);
                    let s_mid = p.s0 + p.len * ((j as f64 - 0.5) / segs as f64);
                    let (cx, cy, _, _) = track_world_pos(net, ec, slot, s_cur);
                    let cur = [wrap_dx(cx - ox) / k, (cy - oy) / k];
                    let in_box = !(px.max(cx) < bbox[0] || px.min(cx) > bbox[2] || py.max(cy) < bbox[1] || py.min(cy) > bbox[3]);
                    if in_box {
                        let hc = geom::height_at(vert_c, s_mid);
                        if hc >= h_min - WEDGE_LEVEL_M - 1e-6 && hc <= h_max + WEDGE_LEVEL_M + 1e-6 && seg_hits_poly(prev, cur) {
                            return true;
                        }
                    }
                    (px, py, prev) = (cx, cy, cur);
                }
            }
        }
    }
    false
}

impl TrackApi {
    /// T-5166: unified island geometry rule for both joined facing side platforms and Y wedges.
    /// Measures the longest contiguous stretch along `(ea, slot_a)` facing `(eb, slot_b)` where:
    /// - same track family, heights within 2 m, headings within 45 deg, lateral sign never flips (no crossing)
    /// - each slot is the facing-side outer slot of its piece (no own-piece track between)
    /// - clear platform width `gap - TRACK_PITCH_M` is strictly `> 5 m` and `<= 30 m` (centres `> 9 m` to `<= 34 m`)
    /// - stretch length is at least the family's minimum platform length (60 m rail, 20 m tram)
    /// - no other live track at that level (2 m) enters or crosses the island polygon over the stretch.
    /// When `allow_unfaced` is true, a platform with `face == 0` counts as eligible to face either way (used when
    /// offering/performing a join, which then lays the missing face).
    #[allow(clippy::too_many_arguments)]
    pub(in super::super) fn island_stretch(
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
        allow_unfaced: bool,
    ) -> Option<IslandStretch> {
        let net = &self.w.net;
        if ea == eb || !net.edge_ok(ea) || !net.edge_ok(eb) || plat_a <= 0.0 || plat_b <= 0.0 {
            return None;
        }
        let spec_a = net.edge_kind[ea as usize].spec();
        if spec_a.family != net.edge_kind[eb as usize].spec().family {
            return None;
        }
        let n_a = net.edge_recs[ea as usize].recs().len();
        let n_b = net.edge_recs[eb as usize].recs().len();
        if slot_a >= n_a || slot_b >= n_b {
            return None;
        }
        let fa = face_a & FACE_SIDES;
        let fb = face_b & FACE_SIDES;
        if !allow_unfaced && (fa == 0 || fb == 0) {
            return None;
        }
        let (len_a, len_b) = (net.edge_len[ea as usize], net.edge_len[eb as usize]);
        let (a_start, a_end) = (ma - plat_a * 0.5, ma + plat_a * 0.5);
        let (b_start, b_end) = (mb - plat_b * 0.5, mb + plat_b * 0.5);
        let (a_lo, a_hi) = (a_start.clamp(0.0, len_a), a_end.clamp(0.0, len_a));
        let (b_lo, b_hi) = (b_start.clamp(0.0, len_b), b_end.clamp(0.0, len_b));
        let min_len = spec_a.platform.0 as f64;
        if a_hi - a_lo < min_len - 1e-3 || b_hi - b_lo < min_len - 1e-3 {
            return None;
        }

        let probe = |sa: f64| -> Option<(f64, f64, bool, f64, u16, u16)> {
            let (ax, ay, ath, ka) = track_world_pos(net, ea, slot_a, sa);
            let ha = geom::height_at(net.edge_vert(ea), sa);
            let (sb_raw, _) = net.project(eb, ax, ay);
            if sb_raw < b_lo - 1e-3 || sb_raw > b_hi + 1e-3 {
                return None;
            }
            let sb = sb_raw.clamp(b_lo, b_hi);
            let hb = geom::height_at(net.edge_vert(eb), sb);
            if (ha - hb).abs() > WEDGE_LEVEL_M + 1e-6 {
                return None;
            }
            let (bx, by, bth, _) = track_world_pos(net, eb, slot_b, sb);
            if (bth - ath).sin().abs() > WEDGE_MAX_SIN + 1e-6 {
                return None;
            }
            let turned = (bth - ath).cos() < 0.0;
            let (dx, dy) = (wrap_dx(bx - ax), by - ay);
            let lat = dx * -ath.sin() + dy * ath.cos();
            if lat.abs() < 1e-3 {
                return None;
            }
            let side = lat.signum(); // +1: B is left of A, -1: B is right of A
            let a_side_on_b = if turned { side } else { -side };
            // Must be the facing-side outer track of each piece so no own-piece track lies between
            if (side > 0.0 && slot_a != 0) || (side < 0.0 && slot_a != n_a - 1) {
                return None;
            }
            if (a_side_on_b > 0.0 && slot_b != 0) || (a_side_on_b < 0.0 && slot_b != n_b - 1) {
                return None;
            }
            let need_a = if side > 0.0 { FACE_LEFT } else { FACE_RIGHT };
            let need_b = if a_side_on_b > 0.0 { FACE_LEFT } else { FACE_RIGHT };
            let a_ok = (fa & need_a != 0) || (allow_unfaced && fa == 0);
            let b_ok = (fb & need_b != 0) || (allow_unfaced && fb == 0);
            if !a_ok || !b_ok {
                return None;
            }
            let gap = dx.hypot(dy) / ka;
            let width = gap - TRACK_PITCH_M;
            // Strictly > 5 m clear width up to 30 m (track centres > 9 m to 34 m)
            if width <= ISLAND_MIN_WIDTH_M + 1e-6 || width > ISLAND_MAX_WIDTH_M + 1e-6 {
                return None;
            }
            Some((sb, side, turned, gap, need_a, need_b))
        };

        let steps = ((a_hi - a_lo) / ISLAND_SAMPLE_M).ceil().max(1.0) as usize;
        let sample_s = |i: usize| a_lo + (a_hi - a_lo) * (i as f64 / steps as f64);

        let mut best_run: Option<(usize, usize, f64, bool, u16, u16, f64, f64)> = None;
        let mut cur: Option<(usize, usize, f64, bool, u16, u16, f64, f64)> = None;
        let mut commit = |run: (usize, usize, f64, bool, u16, u16, f64, f64)| {
            if best_run.is_none_or(|b| (run.1 - run.0) > (b.1 - b.0)) {
                best_run = Some(run);
            }
        };

        for i in 0..=steps {
            let sa = sample_s(i);
            if let Some((_, side, turned, gap, need_a, need_b)) = probe(sa) {
                match cur {
                    Some((s0, _, c_side, c_turned, c_na, c_nb, mn, mx)) if c_side == side && c_turned == turned => {
                        cur = Some((s0, i, c_side, c_turned, c_na, c_nb, mn.min(gap), mx.max(gap)));
                    }
                    Some(prev) => {
                        commit(prev);
                        cur = Some((i, i, side, turned, need_a, need_b, gap, gap));
                    }
                    None => cur = Some((i, i, side, turned, need_a, need_b, gap, gap)),
                }
            } else if let Some(prev) = cur.take() {
                commit(prev);
            }
        }
        if let Some(prev) = cur {
            commit(prev);
        }

        let (i0, i1, side, turned, need_a, need_b, mut min_gap, mut max_gap) = best_run?;
        let matches = |sa: f64| probe(sa).filter(|p| p.1 == side && p.2 == turned);

        // Bisect boundary intervals to ~8 cm precision so stretch endpoints and 60 m / 20 m cutoffs are accurate
        let mut sa0 = sample_s(i0);
        if i0 > 0 {
            let (mut lo, mut hi) = (sample_s(i0 - 1), sa0);
            for _ in 0..6 {
                let mid = (lo + hi) * 0.5;
                if matches(mid).is_some() {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
            sa0 = hi;
        }
        let mut sa1 = sample_s(i1);
        if i1 < steps {
            let (mut lo, mut hi) = (sa1, sample_s(i1 + 1));
            for _ in 0..6 {
                let mid = (lo + hi) * 0.5;
                if matches(mid).is_some() {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            sa1 = lo;
        }

        let (sb0, _, _, gap0, _, _) = matches(sa0)?;
        let (sb1, _, _, gap1, _, _) = matches(sa1)?;
        min_gap = min_gap.min(gap0).min(gap1);
        max_gap = max_gap.max(gap0).max(gap1);

        let stretch_a = sa1 - sa0;
        let stretch_b = (sb1 - sb0).abs();
        if stretch_a <= 0.0 || stretch_b <= 0.0 || 0.5 * (stretch_a + stretch_b) < min_len - 1e-3 {
            return None;
        }
        if has_track_between(net, ea, slot_a, sa0, sa1, eb, slot_b, sb0, sb1, side, turned) {
            return None;
        }

        let a0 = ((sa0 - a_start) / plat_a).clamp(0.0, 1.0);
        let a1 = ((sa1 - a_start) / plat_a).clamp(0.0, 1.0);
        let b0 = ((sb0 - b_start) / plat_b).clamp(0.0, 1.0);
        let b1 = ((sb1 - b_start) / plat_b).clamp(0.0, 1.0);
        Some(IslandStretch { turned, a0, a1, b0, b1, face_a: need_a, face_b: need_b, min_gap, max_gap })
    }

    /// True if `(ea, slot_a)` and `(eb, slot_b)` run near each other at the same level & family with a gap <= `ISLAND_MIN_GAP_M`
    /// along their platforms (used by `wedge_parts` to report `TooNarrow` when hovering a tight Y tip).
    #[allow(clippy::too_many_arguments)]
    fn is_narrow_wedge(&self, ea: u32, ma: f64, slot_a: usize, plat_a: f64, eb: u32, mb: f64, slot_b: usize, plat_b: f64) -> bool {
        let net = &self.w.net;
        let (len_a, len_b) = (net.edge_len[ea as usize], net.edge_len[eb as usize]);
        let (a_lo, a_hi) = ((ma - plat_a * 0.5).clamp(0.0, len_a), (ma + plat_a * 0.5).clamp(0.0, len_a));
        let (b_lo, b_hi) = ((mb - plat_b * 0.5).clamp(0.0, len_b), (mb + plat_b * 0.5).clamp(0.0, len_b));
        for i in 0..=4 {
            let sa = a_lo + (a_hi - a_lo) * (i as f64 / 4.0);
            let (ax, ay, ath, ka) = track_world_pos(net, ea, slot_a, sa);
            let (sb_raw, _) = net.project(eb, ax, ay);
            if sb_raw < b_lo - 1e-3 || sb_raw > b_hi + 1e-3 {
                continue;
            }
            let sb = sb_raw.clamp(b_lo, b_hi);
            if (geom::height_at(net.edge_vert(ea), sa) - geom::height_at(net.edge_vert(eb), sb)).abs() > WEDGE_LEVEL_M {
                continue;
            }
            let (bx, by, bth, _) = track_world_pos(net, eb, slot_b, sb);
            if (bth - ath).sin().abs() > WEDGE_MAX_SIN {
                continue;
            }
            let gap = wrap_dx(bx - ax).hypot(by - ay) / ka;
            if gap <= ISLAND_MIN_GAP_M + 1e-6 {
                return true;
            }
        }
        false
    }

    /// T-3979, T-5166: Island auto-wedge in a Y. Called when `TEMPLATE_ISLAND` hovers piece `e` and `across_parts`
    /// found no parallel neighbour. Finds the nearest diverging leg `f` on the pointer's side of `e` (or either side
    /// for single track when hovering near the centreline) that satisfies `island_stretch`. Returns `TooNarrow` when
    /// a diverging leg exists but has no qualifying stretch because its gap is <= `ISLAND_MIN_GAP_M` (9 m).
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

        let lanes_e = net.lanes_around(e, sc, plat).0;
        let reach = (ISLAND_MAX_GAP_M + MAX_TRACKS as f64 * TRACK_PITCH_M + 10.0) * k;
        let bbox = [x - reach, y - reach, x + reach, y + reach];
        let cand = net.grid.in_box(bbox).unwrap_or_else(|| (0..net.edge_count() as u32).collect());

        let mut best: Option<(f64, Vec<Part>)> = None;
        let mut saw_too_narrow = false;
        for f in cand {
            if f == e || !net.edge_ok(f) || lanes_e.iter().any(|l| l.piece == f) {
                continue;
            }
            if net.edge_kind[f as usize].spec().family != net.edge_kind[e as usize].spec().family {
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

            if let Some(st) = self.island_stretch(e, s, slot_e, face_e, plat, f, sf, slot_f, face_f, plat, false) {
                let score = (st.min_gap + st.max_gap) * 0.5;
                if best.as_ref().is_none_or(|b| score < b.0) {
                    let (fe, ff) = if pick.room { (face_e as u32, face_f as u32) } else { (0, 0) };
                    best = Some((score, vec![(e, s, 1 << slot_e, fe << (2 * slot_e)), (f, sf, 1 << slot_f, ff << (2 * slot_f))]));
                }
            } else if self.is_narrow_wedge(e, s, slot_e, plat, f, sf, slot_f, plat) {
                saw_too_narrow = true;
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


    /// T-5166: find an existing station anchor on a non-lane piece that `planned` (Side/Single template) would form a
    /// joined island with. Does not snap `mid` (overhangs stay where placed).
    pub(in super::super) fn facing_island_partner(&self, planned: &[PlannedPiece], platform: u16, pick: Pick) -> Option<FacingJoin> {
        if !pick.room || !matches!(pick.template, TEMPLATE_SIDE | TEMPLATE_SINGLE) {
            return None;
        }
        let net = &self.w.net;
        let plat_a = platform as f64;
        let mut best: Option<(f64, FacingJoin)> = None;

        for (pe, mid_a, plats) in planned {
            let (pe, mid_a) = (*pe, *mid_a);
            if !net.edge_ok(pe) || self.anchor_joined(pe, mid_a, platform).is_some() {
                continue;
            }
            let recs_a = &net.edge_recs[pe as usize];
            let n_a = recs_a.recs().len();
            let mut slots_a: Vec<(usize, u8, u16)> = vec![];
            for p in plats {
                let PlatformAt::On { piece, key, mid, face } = *p else { continue };
                if piece != pe {
                    continue;
                }
                let Some(slot) = recs_a.slot_of(key) else { continue };
                let f = net.face_on_piece(pe, mid, face_planned(face)) & FACE_SIDES;
                if let Some(x) = slots_a.iter_mut().find(|x| x.0 == slot as usize) {
                    x.2 |= f;
                } else {
                    slots_a.push((slot as usize, key, f));
                }
            }
            if slots_a.is_empty() {
                continue;
            }
            let lanes_a = net.lanes_around(pe, mid_a, plat_a).0;
            let sc = mid_a.clamp(0.0, net.edge_len[pe as usize]);
            let (ax, ay, _) = geom::pos_at(net.edge_pieces(pe), sc);
            let k = net.k_at(ay);
            // Cover overhangs between long platforms (up to 400 m platforms overlapping by 60 m -> 340 m centre distance)
            let reach = (ISLAND_MAX_GAP_M + plat_a * 0.5 + 250.0) * k;
            let bbox = [ax - reach, ay - reach, ax + reach, ay + reach];
            let cand = net.grid.in_box(bbox).unwrap_or_else(|| (0..net.edge_count() as u32).collect());
            let fam_a = net.edge_kind[pe as usize].spec().family;

            for eb in cand {
                if eb == pe || !net.edge_ok(eb) || lanes_a.iter().any(|l| l.piece == eb) {
                    continue;
                }
                if net.edge_kind[eb as usize].spec().family != fam_a {
                    continue;
                }
                let recs_b = &net.edge_recs[eb as usize];
                let n_b = recs_b.recs().len();
                for m in net.anchors_on(eb) {
                    if net.station_berth(m).is_some() || net.station_road(m).is_some() {
                        continue;
                    }
                    let Some((_, mb)) = net.anchor_of(m) else { continue };
                    let pb = net.platform_len(m) as f64;
                    let mut slots_b: Vec<(usize, u16)> = vec![];
                    for (_, p) in net.node_platforms(m) {
                        let Some(PlatformAt::On { piece, key, mid: pm, face }) = p.at() else { continue };
                        if piece != eb {
                            continue;
                        }
                        let Some(slot) = recs_b.slot_of(key) else { continue };
                        let f = net.face_on_piece(eb, pm, face_planned(face)) & FACE_SIDES;
                        if let Some(x) = slots_b.iter_mut().find(|x| x.0 == slot as usize) {
                            x.1 |= f;
                        } else {
                            slots_b.push((slot as usize, f));
                        }
                    }
                    for &(sa, key_a, fa) in &slots_a {
                        if sa != 0 && sa != n_a - 1 {
                            continue;
                        }
                        for &(sb, fb) in &slots_b {
                            if sb != 0 && sb != n_b - 1 {
                                continue;
                            }
                            if let Some(st) = self.island_stretch(pe, mid_a, sa, fa, plat_a, eb, mb, sb, fb, pb, true) {
                                let score = (st.min_gap + st.max_gap) * 0.5;
                                if best.as_ref().is_none_or(|b| score < b.0) {
                                    best = Some((
                                        score,
                                        FacingJoin {
                                            partner: m,
                                            partner_piece: eb,
                                            partner_slot: sb,
                                            partner_face: st.face_b,
                                            our_piece: pe,
                                            our_key: key_a,
                                            our_face: st.face_a,
                                        },
                                    ));
                                }
                            }
                        }
                    }
                }
            }
        }
        best.map(|x| x.1)
    }

    /// T-5166: pairs of stop nodes `(na, sa, face_a, nb, sb, face_b)` between station A's nodes `na_list` and station B's
    /// nodes `nb_list` that would form a joined island under `island_stretch(..., allow_unfaced = true)`.
    pub(in super::super) fn join_island_pairs(&self, na_list: &[u32], nb_list: &[u32]) -> Vec<(u32, usize, u16, u32, usize, u16)> {
        let net = &self.w.net;
        let gather = |nodes: &[u32]| -> Vec<(u32, u32, f64, f64, Vec<(usize, u16)>)> {
            let mut out = vec![];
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
                    let f = net.face_on_piece(e, pm, face_planned(face)) & FACE_SIDES;
                    if let Some(x) = sf.iter_mut().find(|x| x.0 == slot as usize) {
                        x.1 |= f;
                    } else {
                        sf.push((slot as usize, f));
                    }
                }
                if !sf.is_empty() {
                    sf.sort_unstable_by_key(|x| x.0);
                    out.push((m, e, mid, net.platform_len(m) as f64, sf));
                }
            }
            out
        };
        let aa = gather(na_list);
        let bb = gather(nb_list);
        let mut out = vec![];
        for (na, ea, ma, pa, sfa) in &aa {
            let lanes_a = net.lanes_around(*ea, *ma, *pa).0;
            for (nb, eb, mb, pb, sfb) in &bb {
                if ea == eb || lanes_a.iter().any(|l| l.piece == *eb) {
                    continue;
                }
                let mut best: Option<(f64, usize, u16, usize, u16)> = None;
                for &(sa, fa) in &[sfa[0], *sfa.last().unwrap()] {
                    for &(sb, fb) in &[sfb[0], *sfb.last().unwrap()] {
                        if let Some(st) = self.island_stretch(*ea, *ma, sa, fa, *pa, *eb, *mb, sb, fb, *pb, true) {
                            let score = (st.min_gap + st.max_gap) * 0.5;
                            if best.as_ref().is_none_or(|b| score < b.0) {
                                best = Some((score, sa, st.face_a, sb, st.face_b));
                            }
                        }
                    }
                }
                if let Some((_, sa, face_a, sb, face_b)) = best {
                    out.push((*na, sa, face_a, *nb, sb, face_b));
                }
            }
        }
        out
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

    /// T-5166: derived joined-island and Y-wedge pairs across all stations.
    pub(in super::super) fn station_islands_list(&self) -> Vec<IslandRow> {
        let net = &self.w.net;
        let mut out = vec![];
        for n in 0..net.node_count() as u32 {
            if !net.node_ok(n) || net.spread_node(n) != n {
                continue;
            }
            let Some(sid) = net.station_of(n) else { continue };
            let nodes = net.station_nodes(sid);
            if nodes.len() < 2 {
                continue;
            }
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
                    let mut best: Option<(f64, IslandStretch, usize, usize)> = None;
                    for &(sa, fa) in &[sfa[0], *sfa.last().unwrap()] {
                        for &(sb, fb) in &[sfb[0], *sfb.last().unwrap()] {
                            if let Some(st) = self.island_stretch(ea, ma, sa, fa, pa, eb, mb, sb, fb, pb, false) {
                                let score = (st.min_gap + st.max_gap) * 0.5;
                                if best.as_ref().is_none_or(|b| score < b.0) {
                                    best = Some((score, st, sa, sb));
                                }
                            }
                        }
                    }
                    if let Some((_, st, sa, sb)) = best {
                        out.push((na, nb, st.turned as u32, sa as u32, sb as u32, st.a0, st.a1, st.b0, st.b1));
                    }
                }
            }
        }
        out
    }
}

#[wasm_bindgen]
impl TrackApi {
    /// T-5166: derived joined-island and Y-wedge pairs across all stations: flat 9-tuples
    /// `[node_a, node_b, turned, slot_a, slot_b, a0, a1, b0, b1]`. `a0, a1` are the stretch endpoints as fractions in
    /// `[0, 1]` along `node_a`'s platform (`a0 < a1`); `b0, b1` are the opposite stretch endpoints along `node_b`'s
    /// platform (`b0` opposite `a0`, `b1` opposite `a1`, so `b0 > b1` when `turned == 1`).
    pub fn station_islands(&self) -> Vec<f64> {
        let rows = self.station_islands_list();
        let mut out = Vec::with_capacity(rows.len() * 9);
        for (na, nb, turned, sa, sb, a0, a1, b0, b1) in rows {
            out.extend([na as f64, nb as f64, turned as f64, sa as f64, sb as f64, a0, a1, b0, b1]);
        }
        out
    }

    /// T-3979: legacy 5-tuple view of `station_islands` (`[node_a, node_b, turned, slot_a, slot_b]`).
    /// Stage 3 switches `app/` to `station_islands` and removes this wrapper.
    pub fn station_wedges(&self) -> Vec<u32> {
        let rows = self.station_islands_list();
        let mut out = Vec::with_capacity(rows.len() * 5);
        for (na, nb, turned, sa, sb, _, _, _, _) in rows {
            out.extend([na, nb, turned, sa, sb]);
        }
        out
    }

    /// T-5166: true if joining station `node` to station `to` (`join_station`) would form a joined island platform.
    pub fn can_join_island(&self, node: u32, to: u32) -> bool {
        let net = &self.w.net;
        let (Some(a), Some(b)) = (net.station_of(node), net.station_of(to)) else { return false };
        if a == b {
            return false;
        }
        if [node, to].iter().any(|&n| net.station_berth(n).is_some() || net.station_road(n).is_some()) {
            return false;
        }
        if net.station_built(node) != net.station_built(to) || net.station_upgrades(node) != net.station_upgrades(to) {
            return false;
        }
        !self.join_island_pairs(net.station_nodes(a), net.station_nodes(b)).is_empty()
    }

    // Draw platform sim code removed in T-5166 Stage 2; Stage 3 removes these stubs along with app callers.
    pub fn add_drawn_platform(&mut self, _corners: &[f64], _name: String) -> u32 {
        1
    }
    pub fn preview_drawn_platform(&mut self, _corners: &[f64]) -> u32 {
        1
    }
    pub fn drawn_platform_pick(&self, _corners: &[f64]) -> Vec<f64> {
        vec![]
    }
}

#[cfg(test)]
#[path = "wedge_tests.rs"]
mod wedge_tests;
