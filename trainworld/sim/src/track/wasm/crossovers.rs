//! T-3974 / T-4798 / T-3975: crossover geometry, free-spot finder and turnback crossover placement.
//!
//! A crossover is single track between two nodes split out of a piece of two or more tracks (`plan_crossover`), linked
//! at each end to one track across. Its speed is the highest its S allows up to the track's own (`Network::s_cap`).
//! `Network::free_spans` and `spot_on_piece` are shared by turnback placement (T-4798) and the crossover placer (T-3975).
//! Which crossovers a line needs is one rule, its cheapest cycle (`turns.rs`, T-5415).

use super::*;
use crate::track::lateral::LineOff;
use crate::track::net::{path_dir, path_edge, path_key, path_part, EditFrom, PathEntry, View, DAY_UNKNOWN};
use crate::track::pair_walk::placement::{split_pair, Walk};
use crate::track::shunt::{FarTurn, WalkAction, WalkStep, XoStretch, WALK_LEGS};
use crate::track::throat::{SNAP_SLACK_M, THROAT_MAX_M};
pub(super) use manual_crossover::{invert_map, ChainSeg, ManualCrossoverReq, NodeEnd, XoEnd};
use manual_crossover::{XoCut, XoCuts, XoSingle};
pub(super) use turns::CycleInput;
pub(super) use turns::{CycleSeed, Laid, LayErr, MidRun, Relay};

#[derive(Default)]
pub(super) struct MovedCrossovers {
    pub(super) value: f64,
    pub(super) edges: Vec<u32>,
    pub(super) junctions: Vec<u32>,
    pub(super) by_station: Vec<(u32, f64)>,
}

impl MovedCrossovers {
    pub(super) fn extend(&mut self, other: Self) {
        self.value += other.value;
        self.edges.extend(other.edges);
        self.junctions.extend(other.junctions);
        self.by_station.extend(other.by_station);
    }
}

#[path = "detour.rs"]
pub(super) mod detour;
#[path = "manual_crossover.rs"]
mod manual_crossover;
#[path = "turns.rs"]
pub(super) mod turns;

/// Result of planning a crossover (`plan_crossover` on one piece, or `plan_crossover_across` between two singles).
pub(crate) struct PlannedCrossover {
    pub ops: Vec<Op>,
    pub verts: Vec<Pi>,
    pub nodes: Vec<u32>,
    pub edges: Vec<u32>,
    pub single: u32,
    pub single_end0: u32,
    pub ends: [(u32, [f64; 2]); 2],
}

#[cfg(test)]
impl PlannedCrossover {
    /// The ops laying a crossover split out of double-track piece `e`, with the stub between it and one end of the piece
    /// (the `b` end where `high`) two-way.
    pub(crate) fn ops_with_two_way_stub(self, e: u32, high: bool, right_hand: bool) -> Vec<Op> {
        let last_new = self.ops.iter().rev().find_map(|op| if let Op::Split { new_edge, .. } = op { Some(*new_edge) } else { None });
        let stub = if high { last_new.expect("a crossover splits its piece") } else { e };
        let mut ops = self.ops;
        let d = ops.iter_mut().find_map(|op| match op {
            Op::Edge { id, data: Some(d) } if *id == stub => Some(d),
            _ => None,
        });
        let tracks = &mut d.expect("the crossover links its stub").tracks;
        tracks.set_slot_way(0, 3, right_hand);
        tracks.set_slot_way(1, 3, right_hand);
        ops
    }
}

/// Build the crossover single-track `EdgeData`, centred at the midpoint of `off_a` and `off_b` (m, left looking a->b)
/// so its linked ends, stored when it is laid (`ends.rs`), make one monotonic full-length smooth S.
pub(super) fn crossover_single_data(
    a: u32,
    b: u32,
    pis: Vec<Pi>,
    single_id: u32,
    off_a: f64,
    off_b: f64,
    way: u8,
    built: bool,
    kind: TrackKind,
    ramp: u16,
    shift: [EndShift; 2],
) -> EdgeData {
    let mut tracks = Tracks::single(way, [Join::Link; 2]);
    tracks.mark_crossover();
    tracks.recs_mut()[0].end = [single_id, single_id + 1];
    let mid_cm = ((off_a + off_b) * 50.0).round() as i16;
    tracks.recs_mut()[0].off = (mid_cm != 0).then(|| LineOff::from_cm(mid_cm));
    let day = if built { DAY_UNKNOWN } else { 0 };
    EdgeData { a, b, tracks, pis, built, off: false, kind, sep: false, day, limit: 0, ramp, bundle: Default::default(), shift }
}

/// Metadata recorded for an auto-laid turnback crossover so cleanup only removes game-laid crossovers
/// and restores any buffer-stop track ways / station pin before rejoining the split halves.
#[derive(Clone, Debug, Default, PartialEq)]
pub(in crate::track) struct TurnbackRecord {
    /// Pieces whose slot ways were changed to two-way (or frozen on 3+ tracks): `(edge, slot, old_way, old_set)`.
    pub buffer_ways: Vec<(u32, usize, u8, bool)>,
    /// By-axis stations pinned to slots when their piece gained own ways: `(station, old_at, stub_edge)`.
    pub pinned_stations: Vec<(u32, crate::track::net::PlatformsAt, u32)>,
}

/// How far (m) a split point's projected chainage may stray from where it was asked for and still count as not snapped.
/// Projecting a point back onto a curved piece's fitted arcs is only good to about 0.2 mm; `split_plan`'s snaps move it
/// metres.
const PROJECT_EPS: f64 = 1e-3;

/// A free spot for a turnback crossover on piece `edge` between `slots[0]` (arriving) and `slots[1]` (leaving).
#[derive(Clone, Debug)]
pub(super) struct TurnbackSpot {
    pub edge: u32,
    /// Chainage `[lo, hi]` with `lo < hi`.
    pub span: [f64; 2],
    /// Slots on `edge` (in `edge`'s a->b frame): `[slot_in, slot_out]`.
    pub slots: [usize; 2],
    /// True when the turning stop lies past `span[1]` (toward `b`), false when before `span[0]` (toward `a`).
    pub toward_hi: bool,
    /// T-5181: the crossover stretch it shares, for a parallel crossover on a disjoint track pair of 4+ tracks.
    pub alongside: Option<XoStretch>,
    pub fit: Fit,
}

/// Trace `slot` on `te` back to the matching slot on `mid` across plain joints and crossover nodes.
fn mid_slot_for(net: &Network, te: u32, slot: usize, mid: u32) -> Option<usize> {
    if te == mid {
        return Some(slot);
    }
    for start_w in 0..2usize {
        let (mut cur_e, mut cur_w, mut cur_s) = (te, start_w, slot);
        let mut seen = vec![te];
        for _ in 0..WALK_LEGS {
            let Some((ne, nw, ns)) = net.track_on_past_crossover(cur_e, cur_w, cur_s) else {
                break;
            };
            if ne == mid {
                return Some(ns);
            }
            if seen.contains(&ne) {
                break;
            }
            seen.push(ne);
            cur_e = ne;
            cur_w = 1 - nw;
            cur_s = ns;
        }
    }
    None
}

/// Validate one split point `s` on piece `e`: `SPLIT_ROOM` from both ends, post-snap chainage within
/// `PROJECT_EPS` of `SPLIT_ROOM`, not on a ramp, and not inside another track's platform. Returns post-snap chainage.
fn split_point_ok(net: &Network, e: u32, s: f64, slots: Option<[usize; 2]>) -> Result<f64, Issue> {
    let refuse = Issue::SplitPoint { edge: e };
    if !net.edge_ok(e) {
        return Err(refuse);
    }
    let len = net.edge_len[e as usize];
    if s < SPLIT_ROOM || s > len - SPLIT_ROOM {
        return Err(refuse);
    }
    let (nd, _, _) = net.split_plan(e, s)?;
    let at = net.project(e, nd.x, nd.y).0;
    if at < SPLIT_ROOM - PROJECT_EPS || at > len - SPLIT_ROOM + PROJECT_EPS {
        return Err(refuse);
    }
    let (p_lo, p_hi) = (s.min(at), s.max(at));
    if net.ramp_spans(e).into_iter().any(|(a, b)| a - 2.0 < p_hi && p_lo < b + 2.0) {
        return Err(refuse);
    }
    if net.split_blocked_by_other_platform(e, s, slots) || net.split_blocked_by_other_platform(e, at, slots) {
        return Err(Issue::NoRoomForCrossover { edge: e });
    }
    Ok(at)
}

/// Curvature-proof sliding search over span `(a, b)`: try `extra` anchors and 10 m steps nearest first, stepping
/// length down from `want` to `least` at each anchor until `check` accepts.
fn slide_spot<T>(
    (a, b): (f64, f64),
    near_hi: bool,
    near_limit: Option<f64>,
    min_margin: f64,
    extra: &[f64],
    mut lengths: impl FnMut(f64) -> Option<(f64, f64)>,
    mut check: impl FnMut(f64, f64, f64) -> Option<T>,
) -> Option<T> {
    let mut anchors: Vec<f64> = vec![if near_hi { b } else { a }];
    anchors.extend(extra.iter().copied().filter(|&x| x >= a && x <= b));
    let step = 10.0;
    let mut cur = if near_hi { b - step } else { a + step };
    while (near_hi && cur >= a + min_margin) || (!near_hi && cur <= b - min_margin) {
        anchors.push(cur);
        cur = if near_hi { cur - step } else { cur + step };
    }
    anchors.sort_by(|x, y| if near_hi { y.total_cmp(x) } else { x.total_cmp(y) });
    anchors.dedup_by(|x, y| (*x - *y).abs() < 0.5);
    for anchor in anchors {
        if near_limit.is_some_and(|lim| if near_hi { anchor < lim - 1e-6 } else { anchor > lim + 1e-6 }) {
            continue;
        }
        let Some((least, want)) = lengths(anchor) else { continue };
        let avail = if near_hi { anchor - a } else { b - anchor };
        if avail < least - 1e-6 {
            continue;
        }
        // Projection can shave a few µm off a split, so the shortest try keeps a small margin over `least`.
        let floor = if avail >= least + 0.35 { least + 0.25 } else { least };
        let mut try_len = avail.min(want).max(floor);
        loop {
            let (tlo, thi) = if near_hi { (anchor - try_len, anchor) } else { (anchor, anchor + try_len) };
            if let Some(hit) = check(tlo, thi, least) {
                return Some(hit);
            }
            if try_len <= floor + 1e-6 {
                break;
            }
            try_len = (try_len - ((try_len - floor) / 2.0).clamp(2.0, 20.0)).max(floor);
        }
    }
    None
}

/// A free spot for a turnback crossover between two split singles: `(edge, split_s, outward_fwd)` on arrival single
/// `a` (outer half linked) and departure single `b` (inner half linked).
#[derive(Clone, Copy, Debug)]
pub(super) struct SplitSpot {
    pub a: (u32, f64, bool),
    pub b: (u32, f64, bool),
}

struct SingleSeg {
    edge: u32,
    fwd: bool,
    dist0: f64,
    len: f64,
}

fn single_chain(net: &Network, start_e: u32, start_w: u32, max_dist: f64, station: u32, fit: Fit) -> Vec<SingleSeg> {
    let mut out = vec![];
    let (mut cur_e, mut cur_w, mut dist) = (start_e, start_w, 0.0);
    let mut seen = vec![start_e];
    for _ in 0..WALK_LEGS {
        if !net.edge_ok(cur_e) || net.edge_tracks[cur_e as usize] != 1 {
            break;
        }
        let len = net.edge_len[cur_e as usize];
        let fwd = cur_w == 0;
        out.push(SingleSeg { edge: cur_e, fwd, dist0: dist, len });
        let start_s = if fwd { 0.0 } else { len };
        if net.anchor_obstacle(cur_e, start_s, fwd, station, Some([0, 0]), fit, crate::track::net::View::Planned).is_some() {
            break;
        }
        dist += len;
        if dist >= max_dist {
            break;
        }
        let far_n = net.end_node(cur_e, fwd as u32);
        let Some((ne, nw)) = net.plain_joint_other(far_n, cur_e) else { break };
        if seen.contains(&ne) || net.edge_tracks[ne as usize] != 1 {
            break;
        }
        seen.push(ne);
        cur_e = ne;
        cur_w = nw;
    }
    out
}

impl TrackApi {
    /// T-3974 / T-4798 / T-5208: validate chainages `clicks` on piece `e` for a crossover between `slots[0]` and
    /// `slots[1]`, as tight as `fit` allows.
    fn crossover_span(&self, e: u32, clicks: [f64; 2], slots: [usize; 2], fit: Fit) -> Result<[f64; 2], Issue> {
        let net = &self.w.net;
        let (refuse, no_room) = (Issue::SplitPoint { edge: e }, Issue::NoRoomForCrossover { edge: e });
        if !net.edge_ok(e) {
            return Err(refuse);
        }
        let n = net.edge_recs[e as usize].n() as usize;
        if n < 2 || slots[0] == slots[1] || slots[0] >= n || slots[1] >= n {
            return Err(no_room);
        }
        let recs = net.edge_recs[e as usize].recs();
        let d = net.track_off_at(e, recs[slots[1]].key, clicks[1]).gap(net.track_off_at(e, recs[slots[0]].key, clicks[0])).abs();
        let least = fit.least_len(d, net.edge_kind[e as usize].spec().min_radius);
        let (lo, hi) = (clicks[0].min(clicks[1]), clicks[0].max(clicks[1]));
        let (lo_at, hi_at) = (split_point_ok(net, e, lo, Some(slots))?, split_point_ok(net, e, hi, Some(slots))?);
        let (span_lo, span_hi) = (lo.min(lo_at), hi.max(hi_at));
        if net.ramp_spans(e).into_iter().any(|(a, b)| a - 2.0 < span_hi && span_lo < b + 2.0) {
            return Err(refuse);
        }
        if net.busy_spans(e, Some(slots), fit, false).iter().any(|&(a, b)| (a < hi && lo < b) || (a < hi_at && lo_at < b)) {
            return Err(no_room);
        }
        if (hi_at - lo_at) < least - 1e-6 {
            return Err(no_room);
        }
        Ok(clicks)
    }

    /// T-3974 / T-5121: the S of a crossover along its centreline pieces `pcs` (length `l`), from offset `offs[0]` at
    /// `s = 0` to `offs[1]` at `s = l` (ground m, left looking a->b), two equal curves (`geom::s_radius`) whose tangent
    /// points lie on those two tracks' lines. Works for single-piece, non-adjacent, multi-piece, and scissors crossovers.
    pub(super) fn crossover_s_along(&self, pcs: &[geom::Piece], l: f64, levels: [Lv; 2], offs: [f64; 2]) -> Vec<Pi> {
        let net = &self.w.net;
        let at = |s: f64, off: f64, level: Lv| {
            let (x, y, th) = geom::pos_at(pcs, s.clamp(0.0, l));
            let o = off * net.k_at(y);
            Pi::new(x - th.sin() * o, y + th.cos() * o, 0.0, level)
        };
        let d = (offs[1] - offs[0]).abs();
        if d <= 1e-3 {
            return vec![
                at(0.0, offs[0], levels[0]),
                at(l / 3.0, offs[0], levels[0]),
                at(2.0 * l / 3.0, offs[1], levels[1]),
                at(l, offs[1], levels[1]),
            ];
        }
        let r = geom::s_radius(l, d);
        let sin_a = (l / (2.0 * r)).clamp(-1.0, 1.0);
        let t = l / (2.0 * (1.0 + sin_a.asin().cos()));
        let mut p1 = at(t, offs[0], levels[0]);
        let mut p2 = at(l - t, offs[1], levels[1]);
        (p1.radius, p2.radius) = (r, r);
        vec![at(0.0, offs[0], levels[0]), p1, p2, at(l, offs[1], levels[1])]
    }

    /// T-3974 / T-4798 / T-5121: plan the ops laying a crossover on piece `e` from chainage `clicks[0]` on `slots[0]` to
    /// `clicks[1]` on `slots[1]`. `way` sets the single's `TrackRec::way` (0 automatic, 1 a->b, 2 b->a, 3 two-way);
    /// `built` sets whether the single is built (false for blueprint). Centred at the two tracks' midpoint (`TrackRec::off`).
    pub(crate) fn plan_crossover(&mut self, e: u32, clicks: [f64; 2], slots: [usize; 2], way: u8, built: bool, fit: Fit) -> Result<PlannedCrossover, Issue> {
        let s = self.crossover_span(e, clicks, slots, fit)?;
        let net = &self.w.net;
        let fwd = s[0] <= s[1];
        let ((nd0, _, _, at0), (nd1, _, _, at1)) = (net.split_plan_at(e, s[0])?, net.split_plan_at(e, s[1])?);
        let off = |slot: usize, at: f64| {
            let o = net.track_off_at(e, net.edge_recs[e as usize].recs()[slot].key, at);
            o.on_copy(fwd).own_line_m()
        };
        let offs = [off(slots[0], at0), off(slots[1], at1)];
        let end = |k: usize| XoEnd::Split { edge: e, s: s[k], slot: slots[k] };
        let seg = ChainSeg { edge: e, fwd, s0: s[0].min(s[1]), s1: s[0].max(s[1]), slots };
        let req = ManualCrossoverReq { segs: vec![seg], ends: [end(0), end(1)], way, fit };
        self.lay_along(&req, [Some((at0, nd0)), Some((at1, nd1))], &[(at0.min(at1), at0.max(at1))], offs, built, XoCut::Real)
    }

    /// T-6889: plan a crossover between two 1-track singles `a = (edge, s, outward_fwd)` and `b = (edge, s, outward_fwd)`,
    /// linking `a`'s outer half (away from the split) and `b`'s inner half (toward the split) with a two-arc S on `a`.
    pub(super) fn plan_crossover_across(&mut self, a: (u32, f64, bool), b: (u32, f64, bool), way: u8, built: bool) -> Result<PlannedCrossover, Issue> {
        let ((a_edge, a_s, a_fwd), (b_edge, b_s, b_fwd)) = (a, b);
        let net = &self.w.net;
        if a_edge == b_edge || !net.edge_ok(a_edge) || !net.edge_ok(b_edge)
            || net.edge_tracks[a_edge as usize] != 1 || net.edge_tracks[b_edge as usize] != 1
        {
            return Err(Issue::NoRoomForCrossover { edge: a_edge });
        }
        split_point_ok(net, a_edge, a_s, Some([0, 0]))?;
        split_point_ok(net, b_edge, b_s, Some([0, 0]))?;
        let ((ma, _, _, at_a), (mb, _, _, at_b)) = (net.split_plan_at(a_edge, a_s)?, net.split_plan_at(b_edge, b_s)?);
        let [(o_a, ax, ay, th_a), (o_b, bx, by, th_b)] = [(a_edge, at_a), (b_edge, at_b)].map(|(e, s)| {
            let key = net.edge_recs[e as usize].recs()[0].key;
            let (x, y, _) = net.track_pos_at(e, key, s);
            (net.track_off_at(e, key, s), x, y, geom::pos_at(net.edge_pieces(e), s).2)
        });
        let gap = (ax - bx).hypot(ay - by) / net.k_at(ay);
        let scaled = net.frame().scaled();
        let dir_a = if a_fwd { th_a + std::f64::consts::PI } else { th_a };
        let dir_b = if b_fwd { th_b } else { th_b + std::f64::consts::PI };
        let (la, lb) = end_leads(
            |t| lead_in_capped(ma.x, ma.y, ma.level, dir_a, t, scaled, R_CAP),
            |t| lead_in_capped(mb.x, mb.y, mb.level, dir_b, t, scaled, R_CAP),
            (ma.x, ma.y),
            (mb.x, mb.y),
            &[],
        );
        let mut cverts = vec![Pi::new(ma.x, ma.y, 0.0, ma.level)];
        cverts.extend(la);
        cverts.extend(lb);
        cverts.push(Pi::new(mb.x, mb.y, 0.0, mb.level));
        tighten_leads(&mut cverts, la.is_some(), lb.is_some(), R_CAP, scaled);
        let fit = net.fit(&cverts);
        if fit.len <= 1e-6 || gap <= 0.5 || ma.level != mb.level {
            return Err(Issue::NoRoomForCrossover { edge: a_edge });
        }
        let offs = [o_a.on_copy(!a_fwd).own_line_m(), o_b.on_copy(!b_fwd).own_line_m()];
        let [ka, kb] = [a_edge, b_edge].map(|e| net.edge_kind[e as usize]);
        let s = XoSingle {
            verts: self.crossover_s_along(&fit.pieces, fit.len, [ma.level, mb.level], offs),
            pis: cverts[1..cverts.len() - 1].to_vec(),
            offs,
            way,
            built,
            kind: if ka.spec().v_cap_kmh <= kb.spec().v_cap_kmh { ka } else { kb },
            ramp: 0,
            shift: Default::default(),
        };
        let mut cuts = XoCuts::new(net, XoCut::Real);
        let meets = self.cut_end(&mut cuts, a_edge, a_s, (at_a, ma), 0, a_fwd)
            .and_then(|m| Ok([m, self.cut_end(&mut cuts, b_edge, b_s, (at_b, mb), 0, !b_fwd)?]));
        match meets {
            Ok(meets) => self.join_crossover(cuts, meets, s, a_edge),
            Err(err) => {
                self.release(&cuts.nodes, &cuts.edges);
                Err(err)
            }
        }
    }

    /// T-4798 / T-3975 / T-5049: find the nearest free spot on piece `e` inside `window = (w0, w1)` for a `fit` crossover
    /// between `slots[0]` and `slots[1]`, taking the highest speed that fits up to `AUTO_XO_V` or `e`'s own if lower (down
    /// to `fit.least_len`), or a length of `want_cap` m where crossovers share a gap.
    /// Curvature-proof: validates post-snap chainages and slides past arc-end snap zones / steps length down when needed.
    pub(super) fn spot_on_piece(
        &self,
        e: u32,
        window: (f64, f64),
        slots: [usize; 2],
        near_hi: bool,
        near_limit: Option<f64>,
        want_cap: Option<f64>,
        turn: Option<FarTurn<'_>>,
        fit: Fit,
    ) -> Option<[f64; 2]> {
        let net = &self.w.net;
        if !net.edge_ok(e) || net.is_crossover_host(e) {
            return None;
        }
        let n = net.edge_recs[e as usize].n() as usize;
        if n < 2 || slots[0] == slots[1] || slots[0] >= n || slots[1] >= n {
            return None;
        }
        let recs = &net.edge_recs[e as usize];
        let (k0, k1) = (recs.recs()[slots[0]].key, recs.recs()[slots[1]].key);
        let (r0, r1) = (net.rail(e, k0), net.rail(e, k1));
        let base_d = r1.own.gap(r0.own).abs();
        let v_cap = net.v_cap(e);
        let r_min = net.edge_kind[e as usize].spec().min_radius;
        let lengths = |gap| {
            let full = geom::s_len(gap, AUTO_XO_V.min(v_cap));
            let least = fit.least_len(gap, r_min);
            (least, want_cap.map_or(full, |c| c.clamp(least, full)))
        };
        let (least, want) = lengths(base_d);
        // (a cheap gate: `xo_room` answers for a tight fit only)
        if fit == Fit::Tight && net.xo_room(e, window, slots) < least {
            return None;
        }
        let want_in = |a: f64, b: f64| -> f64 {
            if r0.plain && r1.plain {
                return want;
            }
            let s0 = (b - a).min(want);
            let (lo0, hi0) = if near_hi { (b - s0, b) } else { (a, a + s0) };
            let d_true = r1.off_at(hi0).gap(r0.off_at(lo0)).abs().max(base_d);
            lengths(d_true).1
        };
        let len = net.edge_len[e as usize];
        let (w0, w1) = (window.0.max(0.0), window.1.min(len));
        if w1 - w0 < least {
            return None;
        }
        let mut free = net.free_spans(e, slots, fit);
        if near_hi {
            free.reverse();
        }
        let valid_in = |lo: f64, hi: f64, a: f64, b: f64| -> bool {
            if lo < a - 1e-6 || hi > b + 1e-6 || hi - lo < least - 1e-6 {
                return false;
            }
            let (Ok((nd0, _, _)), Ok((nd1, _, _))) = (net.split_plan(e, lo), net.split_plan(e, hi)) else {
                return false;
            };
            let (lo_at, hi_at) = (net.project(e, nd0.x, nd0.y).0, net.project(e, nd1.x, nd1.y).0);
            if lo_at < a - PROJECT_EPS || hi_at > b + PROJECT_EPS || hi_at - lo_at < least - PROJECT_EPS {
                return false;
            }
            if near_limit.is_some_and(|lim| if near_hi { hi_at < lim - PROJECT_EPS } else { lo_at > lim + PROJECT_EPS }) {
                return false;
            }
            let far = if near_hi { lo_at } else { hi_at };
            turn.is_none_or(|t| net.far_turn_run(e, far, (!near_hi) as usize, slots, t).is_some())
                && self.crossover_span(e, [lo, hi], slots, fit).is_ok()
        };
        let mut fit_pieces: Option<Vec<(f64, f64)>> = None;
        for (fa, fb) in free {
            let (a, b) = (fa.max(w0), fb.min(w1));
            if b - a < least {
                continue;
            }
            // A span flush with `len - SPLIT_ROOM` projects a hair past it, so keep clear of the exact edges.
            let (a, b) = if b - a > least + 0.1 { (a + 0.05, b - 0.05) } else { (a, b) };
            let span_want = want_in(a, b);
            let s_len = (b - a).min(span_want);
            let (lo, hi) = if near_hi { (b - s_len, b) } else { (a, a + s_len) };
            if valid_in(lo, hi, a, b) {
                return Some([lo, hi]);
            }
            // If `split_plan`'s 2 m boundary snap trimmed the length just under `least`, widen the far end if room allows.
            let (lo2, hi2) = if near_hi { ((lo - SNAP_SLACK_M).max(a), hi) } else { (lo, (hi + SNAP_SLACK_M).min(b)) };
            if valid_in(lo2, hi2, a, b) {
                return Some([lo2, hi2]);
            }
            // T-5049: curvature-proof sliding search — jump past arc-end snap zones and step s_len down from want to least.
            let pcs = fit_pieces.get_or_insert_with(|| {
                let f = net.fit(&net.edge_vertices(e));
                f.pieces.iter().map(|p| (p.s0, p.s0 + p.len)).collect()
            });
            let mut extra: Vec<f64> = pcs.iter().flat_map(|&(ps0, ps1)| [ps0, ps1]).collect();
            if fit.plat_clear(false).is_none() {
                let margin = fit.own_plat_clear();
                for p in net.platforms_on(e, margin) {
                    if !p.hits_slots(net, e, Some(slots)) {
                        let c = net.platform_reach(p.node) + margin;
                        extra.extend([p.mid - c, p.mid + c]);
                    }
                }
            }
            if let Some(hit) = slide_spot(
                (a, b),
                near_hi,
                near_limit,
                least,
                &extra,
                |_| Some((least, span_want)),
                |tlo, thi, _| valid_in(tlo, thi, a, b).then_some([tlo, thi]),
            ) {
                return Some(hit);
            }
        }
        None
    }

    /// T-6889: where a double ends within `THROAT_MAX_M` and splits into two singles (`trip`'s, at a fork: `split_pair`),
    /// find the nearest free spot between them for an arrival-side turnback crossover.
    pub(super) fn spot_past_split(
        &self,
        station: u32,
        edge: u32,
        start_s: f64,
        fwd: bool,
        slots: [usize; 2],
        trip: Option<&[PathEntry]>,
        fit: Fit,
    ) -> Option<SplitSpot> {
        let net = &self.w.net;
        let mut last: Option<WalkStep> = None;
        net.walk_turnback_side::<()>(edge, start_s, fwd, slots, Walk::Throat, |st| {
            let obs = net.anchor_obstacle(st.edge, st.start_s, st.fwd, station, Some(st.slots), fit, crate::track::net::View::Planned);
            if obs.is_some() {
                last = None;
                WalkAction::Stop
            } else {
                last = Some(st);
                WalkAction::Continue
            }
        });
        let st = last?;
        let walked = st.dist + if st.fwd { net.edge_len[st.edge as usize] - st.start_s } else { st.start_s };
        let remain = THROAT_MAX_M - walked;
        if remain <= 0.0 {
            return None;
        }
        let [(ea, wa, _), (eb, wb, _)] = split_pair(net, st.edge, st.fwd as u32, st.slots, trip)?;
        let chain_a = single_chain(net, ea, wa, remain, station, fit);
        let chain_b = single_chain(net, eb, wb, remain, station, fit);
        if chain_a.is_empty() || chain_b.is_empty() {
            return None;
        }
        let busy_b: Vec<Vec<(f64, f64)>> = chain_b.iter().map(|seg| net.busy_spans(seg.edge, Some([0, 0]), fit, true)).collect();
        for seg_a in &chain_a {
            let max_u = (remain - seg_a.dist0).min(seg_a.len);
            if max_u <= 0.0 {
                continue;
            }
            let (w0, w1) = if seg_a.fwd { (0.0, max_u) } else { (seg_a.len - max_u, seg_a.len) };
            let near_hi = !seg_a.fwd;
            let mut free = net.free_spans(seg_a.edge, [0, 0], fit);
            if near_hi {
                free.reverse();
            }
            let pcs: Vec<f64> = net.fit(&net.edge_vertices(seg_a.edge)).pieces.iter().flat_map(|p| [p.s0, p.s0 + p.len]).collect();
            let a_key = net.edge_recs[seg_a.edge as usize].recs()[0].key;
            let a_fam = net.edge_kind[seg_a.edge as usize].spec().family;
            let a_v = net.v_cap(seg_a.edge);
            let a_rmin = net.edge_kind[seg_a.edge as usize].spec().min_radius;
            for (fa, fb) in free {
                let (a, b) = (fa.max(w0), fb.min(w1));
                if b - a <= 1e-6 {
                    continue;
                }
                let (a, b) = if b - a > 0.2 { (a + 0.05, b - 0.05) } else { (a, b) };
                let proj = std::cell::Cell::new(None::<(usize, f64)>);
                let hit = slide_spot(
                    (a, b),
                    near_hi,
                    None,
                    0.0,
                    &pcs,
                    |anchor| {
                        let (ax, ay, _) = net.track_pos_at(seg_a.edge, a_key, anchor);
                        let best = chain_b
                            .iter()
                            .enumerate()
                            .filter(|(_, sb)| net.edge_kind[sb.edge as usize].spec().family == a_fam)
                            .filter_map(|(bi, sb)| {
                                let (s_b, _) = net.project(sb.edge, ax, ay);
                                let b_key = net.edge_recs[sb.edge as usize].recs()[0].key;
                                let (bx, by, _) = net.track_pos_at(sb.edge, b_key, s_b);
                                let d_b = (ax - bx).hypot(ay - by) / net.k_at(ay);
                                let u_b = if sb.fwd { s_b } else { sb.len - s_b };
                                (sb.dist0 + u_b <= remain + 1e-6 && d_b > 0.5).then_some((bi, s_b, d_b))
                            })
                            .min_by(|x, y| x.2.total_cmp(&y.2))?;
                        proj.set(Some((best.0, best.1)));
                        let sb = &chain_b[best.0];
                        let v_cap = a_v.min(net.v_cap(sb.edge));
                        let r_min = a_rmin.max(net.edge_kind[sb.edge as usize].spec().min_radius);
                        let want = geom::s_len(best.2, AUTO_XO_V.min(v_cap));
                        let least = fit.least_len(best.2, r_min);
                        // (`s_cap` can hold a single joining two doubles under `S_LEAST_V`; a tight fit's least is its radius)
                        Some((if fit == Fit::Normal { least.min(want) } else { least }, want))
                    },
                    |tlo, thi, least| {
                        let (bi, s_b) = proj.get()?;
                        let sb = &chain_b[bi];
                        let (s_near, s_far) = if seg_a.fwd { (tlo, thi) } else { (thi, tlo) };
                        let a_at = split_point_ok(net, seg_a.edge, s_far, Some([0, 0])).ok()?;
                        if a_at < a - PROJECT_EPS || a_at > b + PROJECT_EPS || (a_at - s_near).abs() < least - PROJECT_EPS {
                            return None;
                        }
                        let b_at = split_point_ok(net, sb.edge, s_b, Some([0, 0])).ok()?;
                        if busy_b[bi].iter().any(|&(ba, bb)| (s_b > ba && s_b < bb) || (b_at > ba && b_at < bb)) {
                            return None;
                        }
                        let (Ok((nd_a, _, _)), Ok((nd_b, _, _))) = (net.split_plan(seg_a.edge, s_far), net.split_plan(sb.edge, s_b)) else {
                            return None;
                        };
                        if nd_a.level != nd_b.level {
                            return None;
                        }
                        Some(SplitSpot { a: (seg_a.edge, s_far, seg_a.fwd), b: (sb.edge, s_b, sb.fwd) })
                    },
                );
                if hit.is_some() {
                    return hit;
                }
            }
        }
        None
    }

    /// Walk out from `(edge, start_s, fwd)` through the terminal throat (`THROAT_MAX_M`, so a train can turn on it by a
    /// stub turn) along continuing tracks (`pair_on`) to find the nearest free spot for a turnback crossover between
    /// `slots[0]` (arriving) and `slots[1]` (leaving).
    fn spot_on_side(
        &self,
        station: u32,
        edge: u32,
        start_s: f64,
        fwd: bool,
        slots: [usize; 2],
        want_cap: Option<f64>,
        turn: Option<FarTurn<'_>>,
        fit: Fit,
        walk: Walk<'_>,
    ) -> Option<TurnbackSpot> {
        let net = &self.w.net;
        let mut parallel_cand: Option<TurnbackSpot> = None;
        let found = net.walk_turnback_side(edge, start_s, fwd, slots, walk, |st| {
            let (window, obs) = net.turn_step_window(&st, station, fit);
            if !st.host {
                let remain = (THROAT_MAX_M - st.dist).max(0.0);
                let near_limit = Some(if st.fwd { st.start_s + remain } else { st.start_s - remain });
                if let Some(span) = self.spot_on_piece(st.edge, window, st.slots, !st.fwd, near_limit, want_cap, turn, fit) {
                    return WalkAction::Take(TurnbackSpot { edge: st.edge, span, slots: st.slots, toward_hi: !st.fwd, alongside: None, fit });
                }
            }
            if parallel_cand.is_none() {
                parallel_cand = net.stretch_spot(&st, window, fit, None, turn)
                    .map(|xs| TurnbackSpot { edge: st.edge, span: xs.span, slots: st.slots, toward_hi: !st.fwd, alongside: Some(xs), fit });
            }
            if obs.is_some() { WalkAction::Stop } else { WalkAction::Continue }
        });
        found.or(parallel_cand)
    }

    /// Whether edge `xo` is still an auto-placed blueprint crossover candidate for cleanup or finalization.
    pub(super) fn is_blueprint_turnback(&self, xo: u32) -> bool {
        self.is_auto_turnback(xo) && !self.w.net.edge_built[xo as usize]
    }

    pub(super) fn is_auto_turnback(&self, xo: u32) -> bool {
        let net = &self.w.net;
        if !net.edge_ok(xo) || net.edge_tracks[xo as usize] != 1 {
            return false;
        }
        let end0 = net.edge_recs[xo as usize].recs()[0].end[0];
        end0 != 0 && self.placed_turnbacks.contains_key(&(xo, end0))
    }

    /// The live rail and tram lines.
    pub(super) fn rail_lines(&self) -> impl Iterator<Item = u32> + '_ {
        let net = &self.w.net;
        (0..net.line_count() as u32).filter(|&l| net.line_ok(l) && !net.is_bus(l) && !net.is_ferry(l))
    }

    /// Reconstruct `TurnbackRecord` for an auto-placed crossover reloaded from a save so cleanup can restore
    /// its two-way stub / frozen 3+ track ways and unpin any buffer-stop station before rejoining the split halves.
    pub(super) fn reconstruct_turnback_record(&self, xo: u32) -> TurnbackRecord {
        let net = &self.w.net;
        let mut rec = TurnbackRecord::default();
        let Some(mid) = net.crossover(xo).and_then(|r| r.only_host()).or_else(|| net.orphan_host(xo)) else {
            return rec;
        };
        let n = net.edge_recs[mid as usize].n() as usize;
        let rh = net.right_hand;
        let mid_recs = net.edge_recs[mid as usize].recs();
        let mid_ways = net.edge_recs[mid as usize].ways(rh);
        let mid_has_two_way = n >= 3 && mid_ways.iter().any(|&w| w == 3);
        let mid_is_frozen = |ms: usize| {
            mid_has_two_way && mid_recs[ms].set && mid_ways[ms] == crate::track::compile::default_way(n, ms, rh)
        };
        let flip_way = |w: u8, flip: bool| if flip && (w == 1 || w == 2) { 3 - w } else { w };
        for sw in 0..2u32 {
            let sw_node = net.end_node(xo, sw);
            let mid_w = if net.edge_a[mid as usize] == sw_node { 0 } else { 1 };
            for (ce, slot) in net.linked_ends(xo << 1 | sw, 0) {
                let outer = ce >> 1;
                let outer_w = ce & 1;
                if outer == mid || !net.edge_ok(outer) || net.edge_recs[outer as usize].n() as usize != n {
                    continue;
                }
                // Match the slot on `mid` across `sw_node`: if `mid` was already two-way there, `plan_turnback_ops`
                // skipped setting it, so cleanup must not revert it to one-way.
                let mid_slot = net.linked_slot(outer << 1 | outer_w, slot, mid << 1 | mid_w).unwrap_or(slot);
                if mid_slot >= n || mid_ways[mid_slot] == 3 {
                    continue;
                }
                let (mut cur_e, mut cur_w, mut cur_slot) = (outer, outer_w, slot);
                let mut cur_flip = mid_w == outer_w;
                let old_set = mid_recs[mid_slot].set && !mid_is_frozen(mid_slot);
                let mut cur_old_way = if old_set { flip_way(mid_recs[mid_slot].way, cur_flip) } else { 0 };
                let mut walk: Vec<(u32, usize, u8, bool)> = vec![];
                let mut pin_cand: Option<(u32, u32)> = None;
                let mut reached_end = false;
                let record_piece = |walk: &mut Vec<(u32, usize, u8, bool)>, e: u32, slot: usize, flip: bool, old_way: u8, ways: &[u8]| {
                    if !walk.iter().any(|&(pe, ps, _, _)| pe == e && ps == slot) {
                        walk.push((e, slot, old_way, old_set));
                    }
                    if n >= 3 {
                        let e_recs = net.edge_recs[e as usize].recs();
                        if e_recs.len() == n {
                            for s in 0..n {
                                let ms = if flip { n - 1 - s } else { s };
                                if s != slot
                                    && (!mid_recs[ms].set || mid_is_frozen(ms))
                                    && e_recs[s].set
                                    && ways[s] == flip_way(mid_ways[ms], flip)
                                    && !walk.iter().any(|&(pe, ps, _, _)| pe == e && ps == s)
                                {
                                    walk.push((e, s, 0, false));
                                }
                            }
                        }
                    }
                };
                let mut seen = vec![cur_e];
                for _ in 0..WALK_LEGS {
                    let cur_ways = net.edge_recs[cur_e as usize].ways(rh);
                    if cur_ways.get(cur_slot).copied() != Some(3) {
                        break;
                    }
                    record_piece(&mut walk, cur_e, cur_slot, cur_flip, cur_old_way, &cur_ways);
                    if !net.platforms_on_strict(cur_e, 0.0).is_empty() {
                        reached_end = true;
                        break;
                    }
                    let far_node = net.end_node(cur_e, 1 - cur_w);
                    if net.node_ok(far_node) && net.is_station(far_node) && net.anchor_of(far_node).is_none() {
                        reached_end = true;
                        if net.by_track(far_node) {
                            let other_own = net.node_ports[far_node as usize]
                                .ends()
                                .iter()
                                .map(|&c| c >> 1)
                                .any(|q| q != cur_e && net.edge_ok(q) && net.edge_recs[q as usize].own_ways());
                            if !other_own
                                && net.station_data(far_node).is_some_and(|sd| {
                                    sd.at.len() <= 2
                                        && sd.at.all().all(|a| !matches!(a, crate::track::net::PlatformAt::On { .. }))
                                })
                            {
                                pin_cand = Some((far_node, cur_e));
                            }
                        }
                        break;
                    }
                    if net.node_ok(far_node) && net.port_count(far_node) == 1 {
                        reached_end = true;
                        break;
                    }
                    let Some((next_e, next_w, next_s)) = net.track_on_past_crossover(cur_e, (1 - cur_w) as usize, cur_slot) else {
                        break;
                    };
                    if next_e == mid || seen.contains(&next_e) {
                        break;
                    }
                    let next_w = next_w as u32;
                    if next_w == (1 - cur_w) {
                        cur_flip = !cur_flip;
                        cur_old_way = flip_way(cur_old_way, true);
                    }
                    seen.push(next_e);
                    cur_e = next_e;
                    cur_w = next_w;
                    cur_slot = next_s;
                }
                if reached_end {
                    for entry in walk {
                        if !rec.buffer_ways.iter().any(|&(e, s, _, _)| e == entry.0 && s == entry.1) {
                            rec.buffer_ways.push(entry);
                        }
                    }
                    if let Some((st, edge)) = pin_cand {
                        if !rec.pinned_stations.iter().any(|&(s, _, _)| s == st) {
                            rec.pinned_stations.push((st, crate::track::net::PlatformsAt::default(), edge));
                        }
                    }
                }
            }
        }
        rec
    }

    pub(super) fn with_detour_offer(&mut self, id: u32, f: impl FnOnce(&mut Self) -> u32) -> u32 {
        let before_hops = if self.dry.is_none() { self.snapshot_line_hops(id) } else { HashSet::new() };
        let r = f(self);
        if r == 0 && self.dry.is_none() {
            self.crossover_offer = Some(OfferState::Detour { id, before_hops });
        }
        r
    }

    /// T-4798 / T-5049 / T-5415: run a rail stop/platform/via edit (`Op::Line`),
    /// laying as blueprints the crossovers each line of it needs for its cheapest cycle and Terminal scissors
    /// (`turns.rs`), writing its runs as that cycle where they did not join, and removing blueprint turnbacks no line
    /// uses any more, in one undoable edit without charging construction. Refuses with `NoRoomForCrossovers` where a
    /// crossover the line needs finds no room and it closed a cycle before.
    pub(super) fn run_line_turnbacks_kind(&mut self, id: u32, d: LineData, pre_ops: Vec<Op>, allow_dup: bool, kind: EditKind, seed: Option<CycleSeed>) -> u32 {
       match self.run_line_turnbacks_core(id, d, pre_ops, allow_dup, kind, seed) {
            Ok(r) => r,
            Err(issue) => self.refuse(issue),
        }
    }

    /// With turnbacks off nothing is laid, but a line whose edit as sent has no way back still runs the cheapest
    /// cycle the track there is closes (a loop, a stub, a crossover laid before): `Op::Line` with its kept return.
    fn cycle_on_track(&mut self, id: u32, base_op: Op) -> Op {
        let Op::Line { data: Some(d), .. } = &base_op else { return base_op };
        let no_way_back = |v: &[Issue]| v.iter().any(|i| matches!(i, Issue::NoWayBack { .. } | Issue::NoLapBack { .. }));
        if !matches!(self.w.trial_check(base_op.clone(), |_| ()), Err(v) if no_way_back(&v)) {
            return base_op;
        }
        let mut d = d.clone();
        let from = self.w.net.edit_from(id);
        let view = from.see(&self.w.net, &d);
        if d.runs[0].is_empty() {
            d.runs = crate::track::runs::autofill(&self.w.net, &d.runs, &d.stops, d.one_way, crate::track::runs::PathHint::Search(view));
        }
        if CycleInput::on_track(&self.w.net, id, &mut d, view) {
            Op::Line { id, data: Some(d) }
        } else {
            base_op
        }
    }

    pub(super) fn note_placed_turnbacks(&mut self, placed: Vec<((u32, u32), TurnbackRecord)>) {
        if placed.is_empty() { return; }
        self.note_dry_placed(&placed);
        self.placed_turnbacks.extend(placed);
    }

    pub(super) fn commit_turnback_op(&mut self, id: u32, op: Op, kind: EditKind) -> Result<u32, Issue> {
        let r = if kind == EditKind::Priced { self.commit(op, EditMode::free(false)) } else { self.run_answered(op) };
        if r == 0 {
            if kind != EditKind::Removal && self.w.net.line_ok(id) && self.w.net.line_broken[id as usize] {
                self.take_back();
                return Err(Issue::LinePath { line: id });
            }
            self.note_dry_replayable();
        }
        Ok(r)
    }

    /// With turnbacks off, `commit_line_in` never sends an unrouted Add here; an unrouted removal goes through
    /// `cycle_on_track` and commits not running.
    fn run_line_turnbacks_core(&mut self, id: u32, mut d: LineData, pre_ops: Vec<Op>, allow_dup: bool, kind: EditKind, seed: Option<CycleSeed>) -> Result<u32, Issue> {
        let pre_inv = (!pre_ops.is_empty())
            .then(|| self.w.sketch(Op::Batch(pre_ops.clone()), false).map_err(|mut v| v.swap_remove(0)))
            .transpose()?;
        let is_rail = d.bus.is_none() && d.ferry.is_none();
        let dup = kind != EditKind::Removal && self.w.net.new_dup_refused(id, &d, allow_dup);
        if !dup {
            self.w.net.fit_kind(id, &mut d);
        }
        if let Some(inv) = pre_inv {
            self.w.unsketch(inv);
        }
        if dup {
            return Err(Issue::PlatformTwice { line: id });
        }
        let (enabled, removal) = (self.turnbacks_enabled() && is_rail, kind == EditKind::Removal);
        let mut base_ops = pre_ops;
        base_ops.push(Op::Line { id, data: Some(d) });
        let base_op = if base_ops.len() == 1 { base_ops[0].clone() } else { Op::Batch(base_ops.clone()) };
        // Removals never refuse for NoRoomForCrossovers (notes/T-5416.md §2.3).
        let refuse_room = !removal && enabled && (!self.w.net.line_ok(id) || self.line_cycle_closes(id));
        let old_xos = if enabled && self.w.net.line_ok(id) { self.line_crossovers(id) } else { vec![] };
        let from = self.w.net.edit_from(id);
        let base_inv = if enabled { self.w.sketch(base_op.clone(), false).ok() } else { None };
        let Some(base_inv) = base_inv else {
            let base_op = if is_rail && !enabled { self.cycle_on_track(id, base_op) } else { base_op };
            return self.commit_turnback_op(id, base_op, kind);
        };
        let sent_unrouted = self.w.net.line_path(id).is_empty() && CycleInput::line(&self.w.net, id, crate::track::net::View::Planned).is_some();
        let mut laid = Laid { sketched: vec![base_inv], from, ..Laid::default() };
        let no_room = self.lay_edit(id, refuse_room, &mut laid, seed).err();
        let still_empty = self.w.net.line_path(id).is_empty();
        self.sketch_cleanup_turnbacks(&old_xos, &mut laid.sketched, &mut laid.ops);
        self.unsketch_laid(&mut laid);
        let short_room = match no_room {
            Some(LayErr::Refused(from, to)) => {
                self.release(&laid.nodes, &laid.edges);
                return Err(Issue::NoRoomForCrossovers { line: id, from, to });
            }
            Some(LayErr::Short(from, to)) => Some((from, to)),
            None => None,
        };
        let finish = |res: Result<u32, Issue>| match (res, short_room) {
            (Err(Issue::LinePath { .. }), Some((from, to))) => Err(Issue::NoRoomForCrossovers { line: id, from, to }),
            (r, _) => r,
        };
        if sent_unrouted && still_empty {
            self.release(&laid.nodes, &laid.edges);
            return if removal {
                finish(self.commit_turnback_op(id, base_op, kind))
            } else if let Some((from, to)) = short_room {
                Err(Issue::NoRoomForCrossovers { line: id, from, to })
            } else {
                Err(Issue::NoWayBack { line: id })
            };
        }
        if laid.ops.is_empty() {
            return finish(self.commit_turnback_op(id, base_op, kind));
        }
        let mut all = base_ops;
        all.extend(laid.ops);
        match self.commit_turnback_op(id, Op::Batch(all), kind) {
            Ok(0) => {
                self.note_placed_turnbacks(laid.placed);
                Ok(0)
            }
            res => {
                self.release(&laid.nodes, &laid.edges);
                if res.is_err() { return finish(res); }
                finish(self.commit_turnback_op(id, base_op, kind))
            }
        }
    }

    /// Sketch `base_op`, clean up any blueprint auto crossovers in `old_xos` left unneeded, and commit both as one
    /// batch (falling back to `base_op` alone if the combined batch fails).
    pub(super) fn run_and_clean(&mut self, base_op: Op, old_xos: &[u32]) -> u32 {
        if !old_xos.iter().any(|&xo| self.is_blueprint_turnback(xo)) {
            return self.run_answered(base_op);
        }
        let Ok(base_inv) = self.w.sketch(base_op.clone(), false) else {
            return self.run_answered(base_op);
        };
        let mut sketched = vec![base_inv];
        let mut extra_ops: Vec<Op> = vec![];
        self.sketch_cleanup_turnbacks(old_xos, &mut sketched, &mut extra_ops);
        for inv in sketched.into_iter().rev() {
            self.w.unsketch(inv);
        }
        if extra_ops.is_empty() {
            return self.run_answered(base_op);
        }
        let mut all = vec![base_op.clone()];
        all.extend(extra_ops);
        let r = self.run_answered(Op::Batch(all));
        if r != 0 {
            return self.run_answered(base_op);
        }
        r
    }

    /// T-4798: run `remove_line` for a rail/tram line, removing any blueprint turnback crossovers left unused by it.
    pub(super) fn run_remove_line_turnbacks(&mut self, id: u32, base_op: Op) -> u32 {
        let old_xos = if self.turnbacks_enabled() && self.w.net.line_ok(id) {
            let mut xos = self.line_crossovers(id);
            xos.extend(self.waits_for(id));
            xos
        } else {
            vec![]
        };
        self.run_and_clean(base_op, &old_xos)
    }
}

/// T-5350: alternate platform (the arrival track's partner, from `other_platform_slot`) & opposing crossover leg at a
/// `TERMINAL` terminus with arrival-side scissors.
pub(super) struct TerminalAlt {
    pub run: u8,
    pub station: u32,
    pub alt_track: crate::track::compile::TrackId,
    pub rows: Vec<[f64; super::runrows::ROW]>,
}

pub(super) fn alt_ends_in(net: &Network, id: u32, ls: &crate::track::service::LineSvc) -> Vec<TerminalAlt> {
    let rail = net.line_bus.get(id as usize).map_or(true, |b| b.is_none())
        && net.line_ferry.get(id as usize).map_or(true, |f| f.is_none());
    if !rail || !ls.ok || ls.is_bus() || ls.kind == crate::track::net::LoopKind::Circle {
        return vec![];
    }
    let count = ls.live_runs();
    if count == 0 || count > ls.runs.len() || ls.runs.iter().take(count).any(|r| r.segs.is_empty()) {
        return vec![];
    }
    if ls.ends.iter().take(count).all(|e| e.alt.is_none()) {
        return vec![];
    }
    let paths: Vec<_> = ls.runs.iter().take(count).map(|r| r.piece_path(net)).collect();
    if paths.iter().any(Vec::is_empty) { return vec![]; }
    let mut used = Vec::new();
    for path in &paths {
        for st in net.stretches(path) {
            let key = (path_edge(st.entry), path_key(st.entry), crate::track::net::part_field(st.entry));
            if !used.contains(&key) {
                used.push(key);
            }
        }
    }
    let mut out = vec![];
    for r in 0..count {
        let Some(station) = ls.ends[r].station else { continue };
        let Some(alt) = ls.ends[r].alt else { continue };
        let run = r as u8;
        let stretch = if r == 0 || ls.is_loop() { ls.runs[r].stop_idx.len().saturating_sub(2) as u32 } else { 0 };
        let (e_stub, slot_alt, alt_track) = (alt.piece, alt.slot_alt, alt.alt_track);
        if !net.edge_ok(e_stub) {
            continue;
        }
        let mut rows: Vec<[f64; super::runrows::ROW]> = vec![];
        let push_key_row = |rows: &mut Vec<[f64; super::runrows::ROW]>, pe: u32, key: u8, w0: f64, w1: f64, dir: u32| {
            let tracks: Vec<crate::track::compile::TrackId> = net.piece_tracks(pe).collect();
            let Some(at) = tracks.iter().position(|&t| net.track(t).key == key) else { return };
            let (w0, w1) = (w0.clamp(0.0, 1.0), w1.clamp(0.0, 1.0));
            if let Some(r) = rows.last_mut().filter(|r| {
                r[0] == pe as f64 && r[1] == at as f64 && r[4] == dir as f64 && r[5] == stretch as f64
                    && ((r[2] - w1).abs() < 1e-6 || (r[3] - w0).abs() < 1e-6)
            }) {
                (r[2], r[3]) = (r[2].min(w0), r[3].max(w1));
            } else {
                rows.push([pe as f64, at as f64, w0, w1, dir as f64, stretch as f64, -1.0]);
            }
        };
        // Partner ways' entries not already on either run (cut with `stretches` too so `used` and ways compare like with like).
        let stub_fwd = alt.branch().first().is_some_and(|&p| path_dir(p) == 0);
        let mut emitted = vec![];
        for st in net.stretches(alt.way_out.as_slice()).into_iter().chain(net.stretches(alt.way_in.as_slice())) {
            let p = st.entry;
            let (pe, key, pf) = (path_edge(p), path_key(p), crate::track::net::part_field(p));
            if !net.edge_ok(pe) || used.contains(&(pe, key, pf)) || emitted.contains(&(pe, key, pf)) {
                continue;
            }
            emitted.push((pe, key, pf));
            let len = net.edge_len[pe as usize].max(1e-9);
            let (a, b) = net.path_window(p).unwrap_or((0.0, len));
            let (n0, n1) = net.path_nodes(p);
            let (w0, w1) = if pe == e_stub && (n0 == station || n1 == station) {
                if let Some((from, to)) = net.platform_extent(station, e_stub) {
                    if stub_fwd { (from / len, b / len) } else { (a / len, to / len) }
                } else {
                    (a / len, b / len)
                }
            } else {
                (a / len, b / len)
            };
            push_key_row(&mut rows, pe, key, w0, w1, path_dir(p));
        }
        // Step B: continuing half-platform stub at a through node station (non-anchor).
        if net.anchor_of(station).is_none() && net.port_count(station) >= 2 {
            let st_w = if net.edge_a[e_stub as usize] == station { 0 } else { 1 };
            if let Some((e2, w2, s2)) = net.track_on_past_crossover(e_stub, st_w, slot_alt) {
                if net.edge_ok(e2) {
                    if let Some(key) = net.edge_recs.get(e2 as usize).and_then(|r| r.recs().get(s2)).map(|r| r.key) {
                        let half = net.platform_len(station) as f64 * 0.5;
                        let f = (half / net.edge_len[e2 as usize].max(1e-9)).clamp(0.0, 1.0);
                        let (w0, w1) = if w2 == 0 { (0.0, f) } else { (1.0 - f, 1.0) };
                        push_key_row(&mut rows, e2, key, w0, w1, if w2 == 0 { 0 } else { 1 });
                    }
                }
            }
        }
        out.push(TerminalAlt { run, station, alt_track, rows });
    }
    out
}

impl TrackApi {
    /// T-5350, T-6200, T-7000: alternate platform & opposing crossover legs from `LineSvc::ends`, for `line_polylines`
    /// (map drawing), `station_picture` (platform badges) and Edit stops.
    pub(super) fn terminal_alt_ends(&self, id: u32) -> Vec<TerminalAlt> {
        self.svc_geom(id).map_or_else(Vec::new, |ls| alt_ends_in(&self.w.net, id, ls))
    }

    /// T-5049, T-5350: when `upgrades::TERMINAL` is turned on at `stations`, lay both legs of the arrival-side scissors
    /// for every open rail/tram line terminating there (built on built station and track, blueprint on blueprint,
    /// degrading cleanly if room allows one leg only); when turned off, clean up the blueprint ones no line uses.
    pub(super) fn plan_terminal_scissors_ops(&mut self, base_ops: &[Op], stations: &[u32], on: bool) -> (Vec<Op>, Vec<u32>, Vec<u32>, Vec<((u32, u32), TurnbackRecord)>) {
        let lines: Vec<u32> = self.rail_lines().filter(|&l| self.line_turns(l).iter().any(|n| stations.contains(&n.station))).collect();
        if !self.turnbacks_enabled() || base_ops.is_empty() || lines.is_empty() {
            return (vec![], vec![], vec![], vec![]);
        }
        let mut old_xos: Vec<u32> = lines
            .iter()
            .flat_map(|&l| self.line_crossovers(l).into_iter().chain(self.waits_for(l)))
            .filter(|&x| self.is_blueprint_turnback(x))
            .collect();
        old_xos.sort_unstable();
        old_xos.dedup();
        let base_op = if base_ops.len() == 1 { base_ops[0].clone() } else { Op::Batch(base_ops.to_vec()) };
        let Ok(base_inv) = self.w.sketch(base_op, false) else { return (vec![], vec![], vec![], vec![]) };
        let mut laid = Laid { sketched: vec![base_inv], ..Laid::default() };
        if on {
            for l in lines {
                let built = self.line_turns(l).iter().filter(|n| stations.contains(&n.station)).all(|n| self.w.net.station_built(n.station));
                self.ensure_terminal_scissors(l, built, View::Planned, &mut laid);
                self.write_cycle_runs(l, false, View::Planned, &mut laid, &mut None);
            }
        } else {
            self.sketch_cleanup_turnbacks(&old_xos, &mut laid.sketched, &mut laid.ops);
        }
        self.unsketch_laid(&mut laid);
        (laid.ops, laid.nodes, laid.edges, laid.placed)
    }
}

// -----------------------------------------------------------------------------
// T-3975: Crossover placer for unreachable tracks / platforms / waypoints
// -----------------------------------------------------------------------------

/// T-3975: one planned crossover in a pending offer, stored by endpoint world coordinates and track keys
/// so `accept_crossover_offer` can lay it even after earlier crossovers split the same piece.
#[derive(Clone, Debug)]
pub(super) struct CrossoverSpec {
    pub ends: [[f64; 2]; 2],
    pub keys: [u8; 2],
    /// Single track way: 1 (a->b, the run's direction) or 3 (two-way when both runs share the same crossover).
    pub way: u8,
    /// A turnback: a train reverses through it at a stop.
    pub turn: bool,
    /// The node its first end meets, where that was there already (`lay_join`).
    pub node: Option<u32>,
}

/// T-3975: the line edit paired with a pending crossover offer.
#[derive(Clone, Debug)]
pub(super) enum PendingLineEdit {
    Line {
        id: u32,
        data: LineData,
        allow_dup: bool,
    },
    Via {
        id: u32,
        data: LineData,
        via: crate::track::vias::Via,
        /// World coordinates of `via` before crossovers split its piece, so `build_pending_line` relocates it.
        xy: (f64, f64),
    },
    /// T-5055: re-route an already-committed line onto newly built detour crossovers, relocating any split vias.
    Detour {
        id: u32,
        data: LineData,
        via_xys: Vec<Option<(f64, f64)>>,
    },
}

pub(super) enum OfferState {
    Detour { id: u32, before_hops: HashSet<detour::RunHop> },
    Ready(Box<CrossoverOffer>),
}

/// T-3975 / T-5055: a pending crossover offer ready for preview (`crossover_offer_info` / `crossover_offer_verts`)
/// and single-undo apply (`accept_crossover_offer`).
#[derive(Clone, Debug)]
pub(super) struct CrossoverOffer {
    pub line: u32,
    pub price: f64,
    pub previews: Vec<Vec<Pi>>,
    pub specs: Vec<CrossoverSpec>,
    pub edit: PendingLineEdit,
    /// T-5140: prerequisite flexible track-way ops committed before laying crossovers and applying `edit`.
    pub pre_ops: Vec<Op>,
    /// T-5055: running time saved (s) when this is a detour offer (`None` for unreachable-track offers).
    pub saved_s: Option<f64>,
}

/// Result of `TrackApi::plan_crossovers_for_line`.
pub(super) enum PlacerOutcome {
    Offer,
    NoRoom { from: u32, to: u32 },
    Unreachable,
}

/// Project a `CrossoverSpec` endpoint onto piece `e` within offer-matching tolerance and split bounds.
fn spec_end_on(net: &Network, e: u32, end: [f64; 2]) -> Option<(f64, f64)> {
    let (s, d) = net.project(e, end[0], end[1]);
    let len = net.edge_len[e as usize];
    (d < 2.0 && s >= SPLIT_ROOM - 1.0 && s <= len - SPLIT_ROOM + 1.0).then_some((s, d))
}

/// Find the live 2+ track piece containing `spec.ends` with `spec.keys`, returning `(edge, [s0, s1], [slot0, slot1])`.
fn find_piece_for_spec(net: &Network, spec: &CrossoverSpec) -> Option<(u32, [f64; 2], [usize; 2])> {
    let mut best: Option<(f64, u32, [f64; 2], [usize; 2])> = None;
    for e in 0..net.edge_count() as u32 {
        if !net.edge_ok(e) || net.edge_tracks[e as usize] < 2 || net.is_crossover_host(e) {
            continue;
        }
        let recs = &net.edge_recs[e as usize];
        let (Some(s0), Some(s1)) = (recs.slot_of(spec.keys[0]), recs.slot_of(spec.keys[1])) else { continue };
        let (s0, s1) = (s0 as usize, s1 as usize);
        if s0 == s1 {
            continue;
        }
        let (Some((mut c0, d0)), Some((mut c1, d1))) = (spec_end_on(net, e, spec.ends[0]), spec_end_on(net, e, spec.ends[1])) else { continue };
        let d = d0.max(d1);
        let len = net.edge_len[e as usize];
        // Keep re-projected endpoints clear of `busy_spans` boundaries after 1 mm node quantization.
        for (ba, bb) in net.busy_spans(e, Some([s0, s1]), Fit::Normal, false) {
            for c in [&mut c0, &mut c1] {
                if *c > ba - 0.05 && *c < bb + 0.05 {
                    if (*c - ba).abs() <= (*c - bb).abs() {
                        *c = (ba - 0.01).max(SPLIT_ROOM);
                    } else {
                        *c = (bb + 0.01).min(len - SPLIT_ROOM);
                    }
                }
            }
        }
        if best.as_ref().map_or(true, |b| d < b.0) {
            best = Some((d, e, [c0, c1], [s0, s1]));
        }
    }
    best.map(|b| (b.1, b.2, b.3))
}

/// Find the live 2+ track piece `spec` runs along from node `n`, returning `lay_join`'s end, slots and length.
fn find_join_for_spec(net: &Network, n: u32, spec: &CrossoverSpec) -> Option<(u32, [usize; 2], f64)> {
    if !net.node_ok(n) {
        return None;
    }
    net.ports_at(n).ends().iter().find_map(|&c| {
        let recs = &net.edge_recs[(c >> 1) as usize];
        let [Some(s0), Some(s1)] = spec.keys.map(|k| recs.slot_of(k)) else { return None };
        let (s, d) = net.project(c >> 1, spec.ends[1][0], spec.ends[1][1]);
        let length = if c & 1 == 0 { s - net.port_s(n, c) } else { net.port_s(n, c) - s };
        // (a centimetre over, for the stored point's rounding)
        (s0 != s1 && d < 2.0 && length > 0.0).then_some((c, [s0 as usize, s1 as usize], length + 0.01))
    })
}

/// Find the two live 1-track singles containing `spec.ends` with `spec.keys`, returning
/// `((a_edge, a_s, a_fwd), (b_edge, b_s, b_fwd))` for `plan_crossover_across`.
fn find_singles_for_spec(net: &Network, spec: &CrossoverSpec) -> Option<((u32, f64, bool), (u32, f64, bool))> {
    let find_end = |k: usize| -> Option<(u32, f64)> {
        let mut best: Option<(f64, u32, f64)> = None;
        for e in 0..net.edge_count() as u32 {
            if !net.edge_ok(e) || net.edge_tracks[e as usize] != 1 || net.edge_recs[e as usize].slot_of(spec.keys[k]).is_none() {
                continue;
            }
            let Some((s, d)) = spec_end_on(net, e, spec.ends[k]) else { continue };
            let len = net.edge_len[e as usize];
            if best.as_ref().map_or(true, |b| d < b.0) {
                best = Some((d, e, s.clamp(SPLIT_ROOM, len - SPLIT_ROOM)));
            }
        }
        best.map(|b| (b.1, b.2))
    };
    let ((ea, sa), (eb, sb)) = (find_end(0)?, find_end(1)?);
    if ea == eb {
        return None;
    }
    let (dx, dy) = (spec.ends[1][0] - spec.ends[0][0], spec.ends[1][1] - spec.ends[0][1]);
    let (_, _, tha) = geom::pos_at(net.edge_pieces(ea), sa);
    let (_, _, thb) = geom::pos_at(net.edge_pieces(eb), sb);
    let a_fwd = dx * tha.cos() + dy * tha.sin() < 0.0;
    let b_fwd = dx * thb.cos() + dy * thb.sin() < 0.0;
    Some(((ea, sa, a_fwd), (eb, sb, b_fwd)))
}

/// T-5416 / T-6460: whether a line edit is adding/moving stops, removing stops (always succeeds), or a
/// priced service-setting edit (`set_line_with_trains` on a new line, `set_line_one_way`) that keeps the money check.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::track) enum EditKind {
    Add,
    Removal,
    Priced,
}

/// Build and route `LineData` for `edit` on the current (sketched or live) network using `route_cycle` + `settle_auto`,
/// with `laid` sketched for it.
fn build_pending_line(net: &Network, edit: &PendingLineEdit, laid: &Laid) -> Option<(u32, LineData)> {
    match edit {
        PendingLineEdit::Line { id, data, allow_dup } => {
            let mut d = data.clone();
            if super::platforms::routes_simply(&d) {
                if let Some(ld) = super::platforms::simple_split(net, *id, &d, laid.see(net, &d)) {
                    d = ld;
                }
            }
            let runs = CycleInput::route(net, *id, &d, laid.see(net, &d))?;
            d.back = CycleInput::apply_runs(net, *id, &mut d, runs);
            if !super::platforms::on_track_ok(net, *id, &d, *allow_dup) {
                return None;
            }
            Some((*id, d))
        }
        PendingLineEdit::Via { id, data, via, xy } => {
            let mut d = data.clone();
            // Relocate `via` onto whichever live half contains `xy` after crossovers split its original piece.
            let mut relocated = *via;
            let mut best: Option<(f64, u32, f32)> = None;
            for e in 0..net.edge_count() as u32 {
                if !net.edge_ok(e) || net.edge_recs[e as usize].slot_of(via.key).is_none() {
                    continue;
                }
                let (s, dist) = net.project(e, xy.0, xy.1);
                if dist < 2.0 && best.as_ref().map_or(true, |b| dist < b.0) {
                    best = Some((dist, e, s as f32));
                }
            }
            if let Some((_, e, s)) = best {
                relocated.piece = e;
                relocated.s = s;
                for v in &mut d.vias {
                    if *v == *via {
                        *v = relocated;
                    }
                }
            }
            // (a search leaves out a waypoint whose piece is gone)
            if !net.via_live(&relocated) {
                return None;
            }
            let runs = super::vias::route_via_cand(net, *id, &d, true, f64::INFINITY, laid.see(net, &d))?.runs;
            if runs[relocated.run as usize].is_empty() {
                return None;
            }
            d.back = CycleInput::apply_runs(net, *id, &mut d, runs);
            Some((*id, d))
        }
        PendingLineEdit::Detour { id, data, via_xys } => {
            let mut d = data.clone();
            for (v, xy_opt) in d.vias.iter_mut().zip(via_xys.iter()) {
                let Some((x, y)) = *xy_opt else { continue };
                if net.edge_ok(v.piece) && net.edge_recs[v.piece as usize].slot_of(v.key).is_some() {
                    let (s, dist) = net.project(v.piece, x, y);
                    if dist < 2.0 {
                        v.s = s as f32;
                        continue;
                    }
                }
                let mut best: Option<(f64, u32, f32)> = None;
                for e in 0..net.edge_count() as u32 {
                    if !net.edge_ok(e) || net.edge_recs[e as usize].slot_of(v.key).is_none() {
                        continue;
                    }
                    let (s, dist) = net.project(e, x, y);
                    if dist < 2.0 && best.as_ref().map_or(true, |b| dist < b.0) {
                        best = Some((dist, e, s as f32));
                    }
                }
                if let Some((_, e, s)) = best {
                    v.piece = e;
                    v.s = s;
                }
            }
            let runs = CycleInput::route(net, *id, &d, laid.see(net, &d))?;
            d.back = CycleInput::apply_runs(net, *id, &mut d, runs);
            Some((*id, d))
        }
    }
}

impl CrossoverOffer {
    /// Whether every crossover it lays is a turnback.
    pub(super) fn turns_only(&self) -> bool {
        !self.specs.is_empty() && self.specs.iter().all(|s| s.turn)
    }
}

impl TrackApi {
    /// T-3975 / T-5415: plan the crossovers a line edit the strict route refused (`edit`) needs: its cheapest cycle with
    /// candidates (`turns.rs`) over the same runs `build_pending_line` verifies, laid on a sketch, and the edit checked
    /// on it. Stores `self.crossover_offer` on success.
    pub(super) fn plan_crossovers_for_edit(&mut self, edit: PendingLineEdit, from: EditFrom) -> PlacerOutcome {
        let (outcome, offer) = self.plan_crossovers_for_edit_inner(edit, None, from);
        if let Some(o) = offer {
            self.set_offer(o);
        }
        outcome
    }

    /// Read-only crossover planner: returns `(PlacerOutcome, Option<CrossoverOffer>)` without touching `self.crossover_offer`.
    /// `from` is the line before anything of the edit was sketched.
    pub(super) fn plan_crossovers_for_edit_inner(&mut self, edit: PendingLineEdit, seed: Option<CycleSeed>, from: EditFrom) -> (PlacerOutcome, Option<CrossoverOffer>) {
        let (id, d, via) = match &edit {
            PendingLineEdit::Line { id, data, .. } | PendingLineEdit::Detour { id, data, .. } => (*id, data, false),
            PendingLineEdit::Via { id, data, .. } => (*id, data, true),
        };
        let Some(inp) = CycleInput::of(&self.w.net, id, d, from.see(&self.w.net, d)) else { return (PlacerOutcome::Unreachable, None) };
        let inp = if via { inp.without_plats() } else { inp };
        let mut laid = Laid { from, ..Laid::default() };
        let (mut seed, mut res) = (seed, Ok(()));
        let verified = self.lay_used(id, &mut laid, |api, laid, again| {
            if !again {
                let mut known = turns::seed_known(laid, seed.take());
                res = api.lay_input(&inp, false, MidRun::Lay, true, laid, &mut known);
            }
            api.sketch_pending(&edit, laid)
        });
        let price = self.price_laid(&mut laid, verified);
        match (verified, res) {
            (true, _) if laid.specs.len() == laid.singles.len() => (
                PlacerOutcome::Offer,
                Some(CrossoverOffer { line: id, price, previews: laid.previews, specs: laid.specs, edit, pre_ops: vec![], saved_s: None }),
            ),
            (_, r) if laid.ops.is_empty() => (r.err().map(LayErr::stops).map_or(PlacerOutcome::Unreachable, |(from, to)| PlacerOutcome::NoRoom { from, to }), None),
            _ => (PlacerOutcome::Unreachable, None),
        }
    }

    /// T-3975 / T-5049: handle a `PlacerOutcome`: when `auto_crossovers` is ON (or `turnbacks_enabled()` for
    /// turnback-only offers) and an offer is ready, auto-apply it as temporary blueprint crossovers; otherwise emit
    /// `NeedCrossovers` or `NoRoomForCrossovers`, or `None` when `Unreachable`.
    pub(super) fn finish_placer(&mut self, line: u32, outcome: PlacerOutcome) -> Option<u32> {
        match outcome {
            PlacerOutcome::Offer => {
                let tb_only = self.resolved_offer().is_some_and(|o| o.turns_only());
                if self.auto_crossovers || (tb_only && self.turnbacks_enabled()) {
                    Some(self.apply_crossover_offer())
                } else {
                    Some(self.refuse(Issue::NeedCrossovers { line }))
                }
            }
            PlacerOutcome::NoRoom { from, to } => Some(self.refuse(Issue::NoRoomForCrossovers { line, from, to })),
            PlacerOutcome::Unreachable => None,
        }
    }

    /// T-3975 / T-5049: apply the pending crossover offer together with its line edit (and any turnback crossovers) in one
    /// undoable edit, without charging construction for blueprint crossovers on constructed track.
    pub(super) fn apply_crossover_offer(&mut self) -> u32 {
        self.resolved_offer();
        let Some(OfferState::Ready(offer)) = self.crossover_offer.take() else { return 1 };
        match self.apply_offer_inner(*offer) {
            Ok(r) => r,
            Err(issue) => self.refuse(issue),
        }
    }

    pub(super) fn set_offer(&mut self, offer: CrossoverOffer) {
        self.crossover_offer = Some(OfferState::Ready(Box::new(offer)));
    }

    // The worker can post the line before this search. Take the question first so a miss is final too.
    pub(super) fn resolved_offer(&mut self) -> Option<&CrossoverOffer> {
        if let Some(OfferState::Detour { id, before_hops }) = self.crossover_offer.take_if(|s| matches!(s, OfferState::Detour { .. })) {
            self.check_detour_offer(id, &before_hops);
        }
        match &self.crossover_offer {
            Some(OfferState::Ready(offer)) => Some(offer),
            _ => None,
        }
    }

    /// Lays each of `specs` as a blueprint crossover; false at the first that does not fit.
    pub(super) fn lay_specs(&mut self, specs: &[CrossoverSpec], laid: &mut Laid) -> bool {
        specs.iter().all(|spec| {
            if let Some(n) = spec.node {
                find_join_for_spec(&self.w.net, n, spec).is_some_and(|(c, slots, length)| self.lay_join(n, c, slots, length, false, laid))
            } else {
                let plan = if let Some((e, clicks, slots)) = find_piece_for_spec(&self.w.net, spec) {
                    Fit::ORDER.into_iter().find_map(|fit| self.plan_crossover(e, clicks, slots, spec.way, false, fit).ok())
                } else {
                    find_singles_for_spec(&self.w.net, spec).and_then(|(a, b)| self.plan_crossover_across(a, b, spec.way, false).ok())
                };
                plan.is_some_and(|plan| self.lay_plan(plan, spec.keys, spec.turn, laid))
            }
        })
    }

    /// Sketches the line of `edit` over the crossovers in `laid`; false where there are none or it can't run on them.
    pub(super) fn sketch_pending(&mut self, edit: &PendingLineEdit, laid: &mut Laid) -> bool {
        if laid.singles.is_empty() {
            return false;
        }
        let Some((id, mut d)) = build_pending_line(&self.w.net, edit, laid) else { return false };
        self.w.net.fit_kind(id, &mut d);
        self.w.sketch(Op::Line { id, data: Some(d) }, true).map(|inv| laid.sketched.push(inv)).is_ok()
    }

    /// Takes `laid` off and answers what the player pays for the blueprint its ops lay, junctions included
    /// (`trial_cost`); 0 where no player sees the figure or the ops are refused. `offered`: whether the plan is kept as
    /// an offer.
    pub(super) fn price_laid(&mut self, laid: &mut Laid, offered: bool) -> f64 {
        self.unsketch_laid(laid);
        // automatic crossovers lay the offer without asking, and a hover only asks whether there is one
        let shown = offered && !self.auto_crossovers && self.dry.is_none();
        let price = if shown {
            let mut reader = super::kept::PriceReader::new(&mut self.kept, &mut self.touched);
            self.w.trial_cost(Op::Batch(laid.ops.clone()), &mut reader).unwrap_or(0.0)
        } else {
            0.0
        };
        self.release(&laid.nodes, &laid.edges);
        price
    }

    fn apply_offer_inner(&mut self, offer: CrossoverOffer) -> Result<u32, Issue> {
        let line = offer.line;
        let abort = |this: &mut Self, mut laid: Laid| -> Result<u32, Issue> {
            this.unsketch_laid(&mut laid);
            this.release(&laid.nodes, &laid.edges);
            Err(Issue::LinePath { line })
        };
        let mut laid = Laid { from: self.w.net.edit_from(line), ..Laid::default() };
        if !offer.pre_ops.is_empty() {
            let Ok(inv) = self.w.sketch(Op::Batch(offer.pre_ops.clone()), false) else { return abort(self, laid) };
            laid.sketched.push(inv);
            laid.ops.extend(offer.pre_ops.iter().cloned());
        }
        if !self.lay_specs(&offer.specs, &mut laid) {
            return abort(self, laid);
        }
        if !self.auto_crossovers {
            let mut specs = offer.specs.iter();
            laid.placed.retain(|_| specs.next().is_some_and(|s| s.turn));
        }
        let Some((id, mut d)) = build_pending_line(&self.w.net, &offer.edit, &laid) else { return abort(self, laid) };
        self.w.net.fit_kind(id, &mut d);
        let line_op = Op::Line { id, data: Some(d) };
        if self.turnbacks_enabled() {
            let old_xos = if self.w.net.line_ok(id) { self.line_crossovers(id) } else { vec![] };
            let Ok(inv) = self.w.sketch(line_op.clone(), false) else { return abort(self, laid) };
            laid.sketched.push(inv);
            laid.ops.push(line_op);
            let _ = self.lay_edit(id, false, &mut laid, None);
            self.sketch_cleanup_turnbacks(&old_xos, &mut laid.sketched, &mut laid.ops);
        } else {
            laid.ops.push(line_op);
        }
        self.unsketch_laid(&mut laid);
        let broken = |w: &crate::track::world::TrackWorld| w.net.line_ok(line) && w.net.line_broken[line as usize];
        let r = self.commit(Op::Batch(std::mem::take(&mut laid.ops)), EditMode::free(false));
        if r != 0 {
            self.release(&laid.nodes, &laid.edges);
            return Ok(r);
        }
        if broken(&self.w) {
            self.take_back();
            self.release(&laid.nodes, &laid.edges);
            return Err(Issue::LinePath { line });
        }
        self.note_placed_turnbacks(laid.placed);
        Ok(0)
    }
}

#[wasm_bindgen]
impl TrackApi {
    /// T-5049 / T-5120: set whether stop/platform/via edits auto-build crossovers as temporary blueprints
    /// (charged on built host track when `finalize_line_crossovers` is called on exiting Edit stops).
    pub fn set_auto_crossovers(&mut self, on: bool) {
        if std::mem::replace(&mut self.auto_crossovers, on) != on {
            self.w.line_edits_changed();
        }
    }

    /// T-5049 / T-5120: whether auto-build crossovers is enabled.
    pub fn auto_crossovers(&self) -> bool {
        self.auto_crossovers
    }

    /// T-5049 / T-5120: finalize auto-placed blueprint crossovers for `line` (and its shares/twins) on exiting Edit stops.
    /// Cleans up stale unused temporary auto-blueprints; promotes crossovers on built host track to `built = true` and
    /// charges immediately (leaving them in blueprint if cash is short); keeps crossovers on blueprint host track in blueprint.
    /// Returns `[built_count, built_cost, unpaid_count, unpaid_cost, blueprint_count, cleaned_count]`, or empty if `line` is invalid.
    /// `built_cost` is the construction alone; `unpaid_cost` is all the edit needs, trains included.
    pub fn finalize_line_crossovers(&mut self, line: u32) -> Vec<f64> {
        self.issues.clear();
        self.money_short = None;
        if !self.w.net.line_ok(line) || self.w.net.is_bus(line) || self.w.net.is_ferry(line) {
            return vec![];
        }
        // 1. Clean up any stale unused temporary auto-blueprints across the network.
        let mut cleaned = 0usize;
        let candidates: Vec<u32> = self.placed_turnbacks.keys().map(|&(xo, _)| xo).collect();
        let stale = self.unneeded_turnbacks(&candidates);
        if !stale.is_empty() {
            let mut sketched = vec![];
            let mut clean_ops = vec![];
            for &xo in &stale {
                self.drop_turnback_ops(xo, &mut sketched, &mut clean_ops);
            }
            for inv in sketched.into_iter().rev() {
                self.w.unsketch(inv);
            }
            if !clean_ops.is_empty() && self.commit(Op::Batch(clean_ops), EditMode::free(false)) == 0 {
                cleaned = stale.len();
            }
        }
        // 2. Collect auto-placed blueprint crossovers used by `line` and partition by host piece `built`.
        let xos = self.line_crossovers(line);
        let mut to_build: Vec<u32> = vec![];
        let mut stay_bp: usize = 0;
        for xo in xos.into_iter().filter(|&xo| self.is_blueprint_turnback(xo)) {
            let host_built = (0..2).all(|w| {
                let links = self.w.net.linked_ends(xo << 1 | w, 0);
                !links.is_empty() && links.iter().all(|&(c, _)| self.w.net.edge_built[(c >> 1) as usize])
            });
            if host_built {
                to_build.push(xo);
            } else {
                stay_bp += 1;
            }
        }
        if to_build.is_empty() {
            return vec![0.0, 0.0, 0.0, 0.0, stay_bp as f64, cleaned as f64];
        }
        let ops: Vec<Op> = to_build
            .iter()
            .filter_map(|&xo| {
                let mut d = self.w.net.edge_data(xo)?;
                d.built = true;
                d.tracks = d.tracks.all_built();
                Some(Op::Edge { id: xo, data: Some(d) })
            })
            .collect();
        if ops.is_empty() {
            return vec![0.0, 0.0, 0.0, 0.0, stay_bp as f64, cleaned as f64];
        }
        let op = if ops.len() == 1 { ops[0].clone() } else { Op::Batch(ops) };
        if self.commit(op, EditMode::charged()) != 0 {
            // a refused commit changes nothing, so the crossovers stay blueprint: unpaid only where money was the reason
            return match self.money_short {
                Some((need, _)) => vec![0.0, 0.0, to_build.len() as f64, need, stay_bp as f64, cleaned as f64],
                None => vec![0.0, 0.0, 0.0, 0.0, (stay_bp + to_build.len()) as f64, cleaned as f64],
            };
        }
        let charged = self.last.as_ref().map_or(0.0, |r| r.charge);
        // Keep `placed_turnbacks` entry intact (`is_blueprint_turnback` checks `!edge_built`), so if an edge
        // ever returns to blueprint it keeps its record.
        vec![to_build.len() as f64, charged, 0.0, 0.0, stay_bp as f64, cleaned as f64]
    }
    /// T-3975: info for the pending crossover offer: `[line, count, price_usdm]`, or empty when none is pending.
    pub fn crossover_offer_info(&mut self) -> Vec<f64> {
        let Some(o) = self.resolved_offer() else { return vec![] };
        vec![o.line as f64, o.specs.len() as f64, o.price]
    }

    /// T-5055: running time saved (s) by the pending detour crossover offer, or 0 when none is pending or it is an
    /// unreachable-track offer (`T-5054`).
    pub fn crossover_offer_saved_s(&mut self) -> f64 {
        self.resolved_offer().and_then(|o| o.saved_s).unwrap_or(0.0)
    }

    /// T-3975: preview S-curve vertices of the pending crossover offer: 4 vertices `[x, y, radius, level]` per
    /// planned crossover (16 floats each), or empty when none is pending.
    pub fn crossover_offer_verts(&mut self) -> Vec<f64> {
        let Some(o) = self.resolved_offer() else { return vec![] };
        let mut out = Vec::with_capacity(o.previews.len() * 16);
        for verts in &o.previews {
            for p in verts {
                out.extend_from_slice(&[p.x, p.y, p.radius, p.level.levels()]);
            }
        }
        out
    }

    /// T-3975: build the pending crossover offer and apply its line edit in one undoable edit (0 on success).
    pub fn accept_crossover_offer(&mut self) -> u32 {
        self.apply_crossover_offer()
    }

    /// T-3975: discard any pending crossover offer.
    pub fn clear_crossover_offer(&mut self) {
        self.crossover_offer = None;
    }

    /// T-5049 test helper: lay a real built turnback crossover on double-track `edge` near end `a` (if `near_a`) or
    /// end `b`, setting only the short stub between the crossover and that end to two-way (`way = [3, 3]`) so the rest
    /// of `edge` keeps full double-track capacity.
    #[cfg(test)]
    pub(crate) fn lay_test_turnback(w: &mut crate::track::world::TrackWorld, edge: u32, near_a: bool) {
        let mut api = TrackApi::new(-73.985, 40.758, w.net.right_hand);
        api.set_cash(1e9);
        std::mem::swap(&mut api.w, w);
        let len = api.w.net.edge_len[edge as usize];
        let (lo, hi) = if near_a { (250.0, 420.0_f64.min(len - 50.0)) } else { ((len - 420.0).max(50.0), len - 250.0) };
        let slots = if api.w.net.right_hand { [0, 1] } else { [1, 0] };
        let plan = api.plan_crossover(edge, [lo, hi], slots, 3, true, Fit::Normal).expect("test turnback crossover");
        let ops = plan.ops_with_two_way_stub(edge, !near_a, api.w.net.right_hand);
        assert_eq!(api.commit(Op::Batch(ops), EditMode::free(false)), 0, "{}", api.issues());
        std::mem::swap(&mut api.w, w);
    }
}
