//! Route planning and layout for the drawing tool: `route_op`, end shifts, track-to-track linking,
//! bundle joining/widening and parting.

use super::bridges::{lift_end, ramp_tries, ramps_in, set_node_level, Ramp};
use super::crossovers::{invert_map, NodeEnd};
use super::draw::{
    back_on_bare, bare_end, branch_end, end_id_now, end_width, leave_away, narrow_open_ends,
    on_ramp_end, resolve_plain_ends, route_min_radius, set_end_id, set_end_join, split_room,
    PLAT_TURNOUT_CLEAR,
};
use super::stroke_fit::{fit_stroke, Stroke, StrokeHow};
use super::*;
use super::end_join::{EndJoin, Write};

type EndWrite = (u32, usize, usize, u32, Option<Join>);
type NodeConns = (u32, Vec<(u32, u32)>);

/// Convert `node` (`Network::convert_node`), write each new end id into `ops` (matching by track key
/// when a pending record shifted slots), and return the pairs `node` had.
fn take_node_ids(ops: &mut Vec<Op>, net: &Network, node: u32, ids: &mut u32) -> Vec<(u32, u32)> {
    if !net.node_ok(node) {
        return vec![];
    }
    let Some(cv) = net.convert_node(node, ids) else {
        return net.conns_at(node).to_vec();
    };
    for (p, t) in &cv.edges {
        for (s, rec) in t.recs().iter().enumerate() {
            for w in 0..2 {
                if rec.end[w] != 0 && net.edge_recs[*p as usize].recs()[s].end[w] == 0 {
                    let target_s = ops.iter().rev().find_map(|o| match o {
                        Op::Edge { id, data: Some(d) } if *id == *p => d.tracks.slot_of(rec.key).map(|x| x as usize),
                        _ => None,
                    }).unwrap_or(s);
                    set_end_id(ops, net, *p, target_s, w, rec.end[w]);
                }
            }
        }
    }
    cv.conns
}

impl TrackApi {
    // ---- the drawing tool (T-023, T-092)

    /// `ends`: start then end, 5 numbers each: kind (0 free, 1 node, 2 edge), id, x, y, level
    /// (level used for a free end). `pis`: the player's PIs between, x, y, radius (0 = auto),
    /// level: the track cuts the corner at each with a circular curve (SPEC 6.1). A start or end on
    /// existing track gets a lead-in PI on that track's heading, so it leaves like a turnout.
    /// T-1615: with `route_ramp`, a route crossing track at its own level ramps over or under it,
    /// the preferred way, else the other, else crosses flat: the first whose edit passes the checks.
    /// T-3092: `flying` lays each new junction on double track as a flyover of real track where it
    /// has room (`with_flyovers`).
    ///
    /// T-3027, T-8158: its ramps aim for the target speed's length per level (`ramp_for`: 400 m at
    /// 320 on high-speed track), shorter where their legs or a bridge/crossing end have less room
    /// (`geom::Ramps`, `bridge::over`). Where a route with a level change is refused for what a
    /// ramp crosses (a platform, a crossing), it is tried again with 200 m ramps, then the kind's
    /// floor; a ramp over track is tried at every length before the route crosses flat. The last
    /// try's answer stands.
    pub(super) fn route_op(&mut self, ends: &[f64], pis: &[f64], tracks: u8, flying: bool) -> Result<(Op, Vec<Pi>, Vec<u32>, Vec<u32>), Issue> {
        self.pick_at = self.route_pick.take().unwrap_or([None; 2]);
        #[cfg(test)]
        if let Some(at) = self.test_join.take() {
            let parsed_pis = pis_from(pis);
            let e_ends = [end_from(&ends[0..5]), end_from(&ends[5..10])];
            for k in 0..2 {
                if self.pick_at[k].is_none() && at[2 * k].is_finite() && at[2 * k + 1].is_finite() {
                    let other = e_ends[1 - k];
                    let other_pt = match other {
                        End::Free { x, y, .. } | End::Edge { x, y, .. } => (x, y),
                        End::Node(n) if self.w.net.node_ok(n) => (self.w.net.node_x[n as usize], self.w.net.node_y[n as usize]),
                        End::Node(_) => (0.0, 0.0),
                    };
                    let toward = if k == 0 {
                        parsed_pis.first().map_or(other_pt, |p| (p.x, p.y))
                    } else {
                        parsed_pis.last().map_or(other_pt, |p| (p.x, p.y))
                    };
                    self.pick_at[k] = self.test_pick_from_point(e_ends[k], [at[2 * k], at[2 * k + 1]], toward);
                }
            }
        }
        let kind = self.route_kind_of(tracks);
        let tries = ramp_tries(self.route_kmh, kind);
        // the ramps of the route's bridges at each length, and the longest refused only for track it crosses
        let (mut bridged, mut first) = (vec![], None);
        for (k, &len) in tries.iter().enumerate() {
            self.ramp_last = k + 1 == tries.len();
            self.route_levels = false;
            let r = self.route_op_long(ends, pis, tracks, flying, len);
            let bridges = self.route_bridges.clone();
            // only a route with a level change is worth another try
            let last = std::mem::replace(&mut self.ramp_last, true);
            let refused = match &r {
                _ if !self.route_levels || last && bridges.is_empty() => None,
                Ok((op, ..)) => self.refused_for(op),
                Err(_) => Some(vec![]),
            };
            let Some(issues) = refused else { return r };
            if let (Ok((op, ..)), false) = (&r, bridges.is_empty()) {
                bridged.push((len, ramps_in(&self.w.net, op, &bridges)));
                if !issues.is_empty() && issues.iter().all(|i| matches!(i, Issue::Crossing { .. })) {
                    first.get_or_insert(len);
                }
            }
            if !last {
                self.release_route(&r);
                continue;
            }
            let Some(first) = first else { return r };
            self.release_route(&r);
            let mut r = self.route_op_long(ends, pis, tracks, flying, first);
            if r.as_mut().is_ok_and(|r| self.bridges_cleared(&mut r.0, first, &bridged)) {
                return r;
            }
            self.release_route(&r);
            return self.route_op_long(ends, pis, tracks, flying, len);
        }
        unreachable!("ramp_tries is never empty")
    }

    /// `route_op_at` with ramps of `len` m a level.
    fn route_op_long(&mut self, ends: &[f64], pis: &[f64], tracks: u8, flying: bool, len: u16) -> Result<(Op, Vec<Pi>, Vec<u32>, Vec<u32>), Issue> {
        self.route_ramp_m = len;
        geom::with_ramps(Ramps::of(len, self.route_kind_of(tracks)), || self.route_op_at(ends, pis, tracks, flying))
    }

    /// What refuses the route just made, laid by `op`: water it lies too low over, else the checks.
    pub(super) fn refused_for(&mut self, op: &Op) -> Option<Vec<Issue>> {
        match &self.water_refused {
            Some(i) => Some(vec![i.clone()]),
            None => self.w.sketch(op.clone(), true).map(|inv| self.w.unsketch(inv)).err(),
        }
    }

    fn release_route(&mut self, r: &Result<(Op, Vec<Pi>, Vec<u32>, Vec<u32>), Issue>) {
        if let Ok((_, _, nn, ne)) = r {
            self.release(nn, ne);
        }
    }

    /// Moves the ramps of the route's bridges over water in its edit `op`, laid `first` m a level, clear of other track
    /// (`clear_ramps`), or lays them as at a shorter length and moves those. `bridged`: the ramps of each at each length, a
    /// shorter one may come down between two waters. False where `op` stays refused.
    fn bridges_cleared(&mut self, op: &mut Op, first: u16, bridged: &[(u16, Vec<Vec<(Lv, LaidRamp)>>)]) -> bool {
        let bridges = std::mem::take(&mut self.route_bridges);
        let now = ramps_in(&self.w.net, op, &bridges);
        let laid = bridges.iter().enumerate().map(|(i, &e)| {
            let shorter = bridged.iter().filter(|b| b.0 < first && b.1.len() == bridges.len());
            // (between the same levels, as its ends are laid)
            let ends = |r: &[(Lv, LaidRamp)]| (r.first().map(|r| r.0), r.last().map(|r| r.1.to));
            let starts = shorter.filter(|b| ends(&b.1[i]) == ends(&now[i])).map(|b| (b.0, b.1[i].iter().map(|r| r.1).collect())).collect();
            (e, RampsLaid { starts, ..Default::default() })
        });
        let laid = laid.collect();
        let mut ops = [op.clone()];
        if self.clear_ramps(&mut ops, &laid).is_empty() {
            return false;
        }
        let [clear] = ops;
        let Ok(inv) = self.w.sketch(clear.clone(), true) else { return false };
        // The preview draws and labels the lines it is given.
        let net = &self.w.net;
        let (drawn, express): (Vec<u32>, Vec<u32>) = bridges.into_iter().partition(|e| self.route_pieces.contains(e));
        for (pieces, line) in [(drawn, &mut self.route_line), (express, &mut self.route_express)] {
            if let Some(l) = line.as_mut().filter(|_| !pieces.is_empty()) {
                l.ramps = heights::concat(pieces.iter().map(|&e| (net.edge_len[e as usize], net.laid_ramps(e))));
            }
        }
        self.w.unsketch(inv);
        *op = clear;
        true
    }

    /// `route_op` with the ramps the scope lays (`geom::with_ramps`).
    fn route_op_at(&mut self, ends: &[f64], pis: &[f64], tracks: u8, flying: bool) -> Result<(Op, Vec<Pi>, Vec<u32>, Vec<u32>), Issue> {
        self.route_legs.clear();
        self.route_flyover_edges.clear();
        self.flyover_fell_back = 0;
        self.route_pieces.clear();
        self.preview_dots.clear();
        let beside = self.route_beside;
        let first = self.route_op_plain(ends, pis, tracks);
        let viable = |s: &mut Self, r: &Result<(Op, Vec<Pi>, Vec<u32>, Vec<u32>), Issue>| match r {
            Ok((op, ..)) => s.refused_for(op).is_none(),
            Err(_) => false,
        };
        // T-3713: a route that must turn back on itself to meet a bare end (the player let go on the track
        // near its end) is tried as a branch 5 m in; the route as drawn stays when that does no better
        let r = if !self.route_end_bare(ends) || viable(self, &first) {
            first
        } else {
            if let Ok((_, _, nn, ne)) = &first {
                self.release(nn, ne);
            }
            self.route_beside = beside;
            self.bare_slide = true;
            let again = self.route_op_plain(ends, pis, tracks);
            self.bare_slide = false;
            if viable(self, &again) {
                again
            } else {
                if let Ok((_, _, nn, ne)) = &again {
                    self.release(nn, ne);
                }
                self.route_beside = beside;
                self.route_op_plain(ends, pis, tracks)
            }
        }?;
        let laid = if self.route_express.is_none() { self.route_tracks } else { tracks };
        Ok(if flying { self.with_flyovers(r, laid) } else { r })
    }

    /// T-3949: track drawn beside track shares a bundle with the run's pieces it lies along (`beside_ends`): the bundle
    /// one of them is in, else a new one, the route in another slot. Those pieces of no bundle join it, unless the
    /// route's own edit changes them (a start on the run splits one).
    fn beside_bundle(&mut self, op: Op, along: &[u32]) -> Op {
        let Op::Batch(mut ops) = op else { return op };
        fn touches(ops: &[Op], e: u32) -> bool {
            ops.iter().any(|o| match o {
                Op::Edge { id, .. } | Op::DeleteEdge { id } => *id == e,
                Op::Split { edge, new_edge, .. } => *edge == e || *new_edge == e,
                Op::Batch(inner) => touches(inner, e),
                _ => false,
            })
        }
        let had = along.iter().map(|&e| self.w.net.edge_bundle[e as usize]).find(|b| b.is_some());
        let run = had.unwrap_or_else(|| Bundle { id: self.w.net.new_bundle(), slot: 0 });
        let pieces = self.route_pieces.clone();
        put_in_bundle(&mut ops, &pieces, Bundle { id: run.id, slot: 1 - run.slot.min(1) });
        for &e in along {
            if touches(&ops, e) {
                continue;
            }
            if let Some(d) = self.w.net.edge_data(e).filter(|d| !d.bundle.is_some()) {
                ops.push(Op::Edge { id: e, data: Some(EdgeData { bundle: run, ..d }) });
            }
        }
        Op::Batch(ops)
    }

    /// T-4776: the 4 button lays two pairs everywhere (`old_quads`, the tests' old saves), not one piece.
    fn two_pair_quads(&self) -> bool {
        #[cfg(test)]
        return self.old_quads;
        #[cfg(not(test))]
        false
    }

    /// The route's last end is an existing bare track end (T-3713); its start is the player's own pick of that end.
    fn route_end_bare(&self, ends: &[f64]) -> bool {
        matches!(end_from(&ends[5..10]), End::Node(n) if bare_end(&self.w.net, n))
    }

    fn route_op_plain(&mut self, ends: &[f64], pis: &[f64], tracks: u8) -> Result<(Op, Vec<Pi>, Vec<u32>, Vec<u32>), Issue> {
        self.route_is_crossover = false;
        if let Some(r) = self.drawn_crossover(ends, pis, tracks) {
            self.route_beside = None;
            return r;
        }
        if let Some(r) = self.drawn_tail_merge(ends, pis, tracks) {
            self.route_beside = None;
            return r;
        }
        if let Some(eb) = self.route_beside.take().filter(|_| pis.is_empty()) {
            let scaled = self.w.net.frame().scaled();
            let Some(lie) = self.beside_lie(ends, self.beside_from, eb, tracks) else {
                return self.route_op_ramped(ends, pis, tracks);
            };
            let gap = lie.gap;
            // T-1895: never across the track followed, lead-ins included (a start on that track
            // meets it there)
            let crossed = |s: &Self, run: &[u32], verts: &[Pi]| {
                let skip = 0.5 * gap * kk(scaled, verts[0].y);
                let on_run = run.iter().any(|&e| s.w.net.edge_ok(e) && s.w.net.project(e, verts[0].x, verts[0].y).1 < skip);
                run.iter().any(|&e| s.w.net.edge_ok(e) && beside::route_crosses(verts, s.w.net.edge_pieces(e), scaled, if on_run { 2.0 * skip } else { 0.0 }))
            };
            match self.beside_ends(ends, lie, tracks) {
                beside::BesideEnds::Line(b_ends, b_pis, on_line, run, along) => {
                    // a start on the line leaves along it; one coming in keeps its lead-in
                    self.beside_on = on_line;
                    let r = self.route_op_ramped(&b_ends, &b_pis, tracks);
                    self.beside_on = false;
                    match &r {
                        Ok((_, verts, nn, ne)) if crossed(self, &run, verts) => {
                            let (nn, ne) = (nn.clone(), ne.clone());
                            self.release(&nn, &ne);
                        }
                        _ if tracks > 2 && self.two_pair_quads() => return r,
                        _ => return r.map(|(op, verts, nn, ne)| (self.beside_bundle(op, &along), verts, nn, ne)),
                    }
                }
                beside::BesideEnds::Folds => {
                    return Err(Issue::Geom { edge: u32::MAX, issue: GeomIssue::RadiusTooSmall(0) });
                }
                beside::BesideEnds::None => {}
            }
            // A fold is a curve too tight; anything else lays the plain route.
            return self.route_op_ramped(ends, pis, tracks);
        }
        self.route_op_ramped(ends, pis, tracks)
    }

    /// T-5121 Stage 3: if `(e, w)` meets a through station node, find the continuing same-count piece on the opposite
    /// side (used solely to refuse a crossover dragged across a station with `CrossoverOnPlatform`).
    fn station_step(net: &Network, e: u32, w: u32) -> Option<(u32, u32)> {
        let node = net.end_node(e, w);
        if !net.node_ok(node) || net.platform_len(node) == 0 {
            return None;
        }
        let n = net.edge_recs[e as usize].n();
        let p = &net.node_ports[node as usize];
        let j = p.find(e, w)?;
        (0..p.n as usize).find_map(|q| {
            if p.side[q] == p.side[j] {
                return None;
            }
            let (oe, ow) = (p.end[q] >> 1, p.end[q] & 1);
            (oe != e && net.edge_ok(oe) && net.edge_recs[oe as usize].n() == n).then_some((oe, ow))
        })
    }

    /// T-3974 / T-5121 / T-5156 / T-5172: single track drawn with no corners between two distinct tracks of a
    /// contiguous 2+ track bundle chain (same piece, non-adjacent slots, multi-piece across plain joints or existing
    /// crossover nodes, or shared/existing nodes for scissors crossovers) is laid as a manual crossover
    /// (`plan_manual_crossover`). Each end's track comes directly from its `TrackPick` (`set_route_pick`).
    /// Also refuses same-slot or unpicked (zoomed-out) duplicate overlays (`CrossingOverlap`) and crossover attempts
    /// overlapping a station platform (`CrossoverOnPlatform`).
    fn drawn_crossover(&mut self, ends: &[f64], pis: &[f64], tracks: u8) -> Option<Result<(Op, Vec<Pi>, Vec<u32>, Vec<u32>), Issue>> {
        if tracks != 1 || !pis.is_empty() {
            return None;
        }
        let net = &self.w.net;
        let (ea, eb) = (end_from(&ends[0..5]), end_from(&ends[5..10]));
        let placed = |k: usize, end: End| {
            let End::Edge { e, x, y } = end else { return (end, None) };
            if !net.edge_ok(e) { return (end, None); }
            let s_proj = net.project(e, x, y).0.clamp(0.0, net.edge_len[e as usize]);
            let recs = &net.edge_recs[e as usize];
            let (s, slot) = match self.pick_at[k] {
                Some(pk) if pk.piece == e => {
                    let s = if pk.chainage.is_finite() {
                        pk.chainage.clamp(0.0, net.edge_len[e as usize])
                    } else {
                        s_proj
                    };
                    (s, recs.slot_of(pk.key).map(|sl| sl as usize))
                }
                _ => (s_proj, None),
            };
            match super::draw::split_room_at(net, e, s, None) {
                Ok(at) => (end, Some((at, slot))),
                Err(n) => (End::Node(n), None),
            }
        };
        let ((ea, pa), (eb, pb)) = (placed(0, ea), placed(1, eb));
        let station_on = |end: End, e: u32| -> bool {
            let End::Node(n) = end else { return false };
            net.node_ok(n)
                && net.platform_len(n) > 0
                && (net.anchor_of(n).is_some_and(|(ae, _)| ae == e) || net.edge_a[e as usize] == n || net.edge_b[e as usize] == n)
        };
        let platform_at = |e, slots, s: f64| {
            net.busy_spans(e, slots, Fit::Normal, false).iter().any(|&(a, b)| a <= s && s <= b)
        };
        let free_on_platform = |end: End, e: u32| -> bool {
            let End::Free { x, y, level } = end else { return false };
            let (sf, _) = net.project(e, x, y);
            let len = net.edge_len[e as usize];
            let sc = sf.clamp(0.0, len);
            if (geom::height_at(net.edge_vert(e), sc) - level.m()).abs() >= LEVEL_H - 1e-6 {
                return false;
            }
            if !platform_at(e, None, sf) {
                return false;
            }
            let (cx, cy, th) = geom::pos_at(net.edge_pieces(e), sc);
            let k = net.k_at(cy);
            let (dx, dy) = (crate::track::frame::wrap_dx(x - cx), y - cy);
            let along = (dx * th.cos() + dy * th.sin()) / k;
            if along.abs() > PLAT_TURNOUT_CLEAR {
                return false;
            }
            let left = (dx * -th.sin() + dy * th.cos()) / k;
            let offs = net.slot_offs_at(e, sc);
            let (min_o, max_o) = offs.iter().map(|o| o.own_line_m()).fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), o| (lo.min(o), hi.max(o)));
            min_o.is_finite() && left >= min_o - TRACK_PITCH_M && left <= max_o + TRACK_PITCH_M
        };

        // 1. Free-end and station-node platform-overlap guards (T-5156).
        match (ea, eb) {
            (End::Edge { e, .. }, other @ End::Free { .. }) | (other @ End::Free { .. }, End::Edge { e, .. })
                if net.edge_ok(e) && net.edge_recs[e as usize].n() >= 2 =>
            {
                return free_on_platform(other, e).then_some(Err(Issue::CrossoverOnPlatform { edge: e }));
            }
            (End::Node(n), other @ End::Free { .. }) | (other @ End::Free { .. }, End::Node(n)) if net.node_ok(n) => {
                for &c in net.ports_at(n).ends() {
                    let e = c >> 1;
                    if net.edge_ok(e) && net.edge_recs[e as usize].n() >= 2 && free_on_platform(other, e) {
                        return Some(Err(Issue::CrossoverOnPlatform { edge: e }));
                    }
                }
                return None;
            }
            (End::Free { .. }, _) | (_, End::Free { .. }) => return None,
            (End::Edge { e, .. }, other) | (other, End::Edge { e, .. }) if net.edge_ok(e) && net.edge_recs[e as usize].n() >= 2 && station_on(other, e) => {
                return Some(Err(Issue::CrossoverOnPlatform { edge: e }));
            }
            (End::Node(na), End::Node(nb)) if na != nb && net.node_ok(na) && net.node_ok(nb) => {
                for (st, other) in [(na, nb), (nb, na)] {
                    if net.platform_len(st) == 0 {
                        continue;
                    }
                    if let Some((e, _)) = net.anchor_of(st) {
                        if net.edge_ok(e)
                            && net.edge_recs[e as usize].n() >= 2
                            && (net.edge_a[e as usize] == other || net.edge_b[e as usize] == other || net.anchor_of(other).is_some_and(|(oe, _)| oe == e))
                        {
                            return Some(Err(Issue::CrossoverOnPlatform { edge: e }));
                        }
                    }
                }
            }
            _ => {}
        }

        let pick_on_node = |k: usize, host_e: u32, outer_e: u32, outer_to_host: &[usize]| -> Option<usize> {
            let pk = self.pick_at[k]?;
            if pk.piece == host_e {
                net.edge_recs[host_e as usize].slot_of(pk.key).map(|s| s as usize)
            } else if pk.piece == outer_e {
                net.edge_recs[outer_e as usize].slot_of(pk.key).and_then(|os| outer_to_host.get(os as usize).copied())
            } else {
                None
            }
        };
        let pick_on_end_node = |k: usize, host_e: u32, host_w: u32| -> Option<usize> {
            let pk = self.pick_at[k]?;
            if pk.piece == host_e {
                return net.edge_recs[host_e as usize].slot_of(pk.key).map(|s| s as usize);
            }
            if !net.edge_ok(pk.piece) {
                return None;
            }
            let node = net.end_node(host_e, host_w);
            let pw = if net.edge_a[pk.piece as usize] == node {
                0u32
            } else if net.edge_b[pk.piece as usize] == node {
                1u32
            } else {
                return None;
            };
            let p_slot = net.edge_recs[pk.piece as usize].slot_of(pk.key)? as usize;
            let host_end = host_e << 1 | host_w;
            if net.edge_recs[pk.piece as usize].recs()[p_slot].join[pw as usize].is_link() {
                let mut found = None;
                for (o, s) in net.linked_ends(pk.piece << 1 | pw, p_slot) {
                    if o == host_end {
                        if found.is_some() {
                            return None;
                        }
                        found = Some(s);
                    }
                }
                found
            } else {
                net.track_partner(pk.piece, pw as usize, p_slot)
                    .and_then(|(oe, ow, os)| (oe == host_e && ow as u32 == host_w).then_some(os))
            }
        };

        // The walk leaves its start node, so a crossover with no length never reaches the other pick.
        if let (End::Node(n), End::Node(m), [Some(a), Some(b)]) = (ea, eb, self.pick_at) {
            if n == m && net.node_ok(n) && net.edge_ok(a.piece) {
                let slot = |p: TrackPick| {
                    if p.piece == a.piece {
                        net.edge_recs[a.piece as usize].slot_of(p.key).map(|s| s as usize)
                    } else {
                        Self::carry_pick_across(net, p, a.piece, n)
                    }
                };
                if let Some((x, y)) = slot(a).zip(slot(b)).filter(|(x, y)| x != y) {
                    let edge = a.piece;
                    let w = u32::from(net.end_node(edge, 1) == n);
                    if net.platform_len(n) > 0 || platform_at(edge, Some([x, y]), net.port_s(n, edge << 1 | w)) {
                        return Some(Err(Issue::CrossoverOnPlatform { edge }));
                    }
                    return Some(Err(Issue::NoRoomForCrossover { edge }));
                }
            }
        }

        // 2. Fast path: both clicks mid-piece on the exact same 2+ track piece (adjacent or non-adjacent).
        if let (End::Edge { e, .. }, End::Edge { e: e2, .. }) = (ea, eb) {
            if e == e2 && net.edge_ok(e) {
                let n = net.edge_recs[e as usize].n();
                let ((sa, from), (sb, to)) = (pa?, pb?);
                let (lo, hi) = (sa.min(sb), sa.max(sb));
                if let (Some(a), Some(b)) = (from, to) {
                    if n >= 2 && a != b {
                        let segs = vec![super::crossovers::ChainSeg { edge: e, fwd: sa <= sb, s0: lo, s1: hi, slots: [a, b] }];
                        let ends = [
                            super::crossovers::XoEnd::Split { edge: e, s: sa, slot: a },
                            super::crossovers::XoEnd::Split { edge: e, s: sb, slot: b },
                        ];
                        return Some(self.crossover_ops(segs, ends));
                    }
                }
                if net.busy_spans(e, None, Fit::Normal, false).iter().any(|&(a, b)| a < hi && lo < b) {
                    return Some(Err(Issue::CrossoverOnPlatform { edge: e }));
                }
                let same_or_unpicked = match (from, to) {
                    (Some(a), Some(b)) => a == b,
                    _ => true,
                };
                if same_or_unpicked {
                    if (sa - sb).abs() < 1e-6 {
                        return Some(Err(Issue::EdgeLoop { edge: e }));
                    }
                    let (mx, my, _) = geom::pos_at(net.edge_pieces(e), (lo + hi) * 0.5);
                    return Some(Err(Issue::Crossing { e1: e, e2: e, x: mx, y: my, overlap: true }));
                }
                return None;
            }
        }

        // 3. The corridor walk (`corridor_walk`: plain joints, existing crossover nodes) from each start to the second
        // click (multi-piece, node-end, scissors); past a through station only to refuse a crossover across its platform.
        #[derive(Clone)]
        enum StartKind {
            Split { edge: u32, s: f64, slot: Option<usize> },
            Node { s: Option<f64>, end: Option<NodeEnd>, slot: Option<usize> },
        }
        let mut starts: Vec<(u32, bool, f64, StartKind)> = vec![];
        match ea {
            End::Edge { e, .. } if net.edge_ok(e) && net.edge_recs[e as usize].n() >= 2 => {
                let (sa, sl0) = pa?;
                let len = net.edge_len[e as usize];
                starts.push((e, true, len - sa, StartKind::Split { edge: e, s: sa, slot: sl0 }));
                starts.push((e, false, sa, StartKind::Split { edge: e, s: sa, slot: sl0 }));
            }
            End::Node(na) if net.node_ok(na) => {
                if let Some((e, _, bp)) = net.blueprint_host(na) {
                    if net.edge_ok(e) && net.edge_recs[e as usize].n() >= 2 {
                        let (s, len) = (bp.chainage(), net.edge_len[e as usize]);
                        for w in 0..2 {
                            let Some(end) = NodeEnd::of(net, na, e, w) else { continue };
                            let slot = pick_on_node(0, e, end.outer_e, &end.to_host);
                            starts.push((e, w == 0, if w == 0 { len - s } else { s }, StartKind::Node { s: Some(s), end: Some(end), slot }));
                        }
                    }
                }
                for &c in net.node_ports[na as usize].ends() {
                    let (e, w) = (c >> 1, c & 1);
                    if !net.edge_ok(e) || net.edge_recs[e as usize].n() < 2 {
                        continue;
                    }
                    if let Some(end) = NodeEnd::of(net, na, e, w) {
                        let slot = pick_on_node(0, e, end.outer_e, &end.to_host);
                        starts.push((e, w == 0, net.edge_len[e as usize], StartKind::Node { s: None, end: Some(end), slot }));
                    } else {
                        let (slot, len) = (pick_on_end_node(0, e, w), net.edge_len[e as usize]);
                        if let Ok(s) = net.cut_spot(e, net.port_s(na, c)) {
                            starts.push((e, w == 0, if w == 0 { len - s } else { s }, StartKind::Split { edge: e, s, slot }));
                        } else {
                            // Walk even from a blocked end. Only distinct slots on one corridor ask for a crossover.
                            starts.push((e, w == 0, len, StartKind::Node { s: None, end: None, slot }));
                        }
                    }
                }
            }
            _ => return None,
        }

        struct Candidate {
            total_len: f64,
            segs: Vec<super::crossovers::ChainSeg>,
            hop_maps: Vec<Vec<usize>>,
            end0: Option<super::crossovers::XoEnd>,
            end1: Option<super::crossovers::XoEnd>,
            mapped_slot0: Option<usize>,
            slot1: Option<usize>,
        }
        let mut best: Option<Candidate> = None;
        let mut station_err: Option<u32> = None;

        for (start_e, start_fwd, first_len, start_kind) in starts {
            let (first_s0, first_s1, mut cur_slot0) = match &start_kind {
                StartKind::Split { s, slot, .. } | StartKind::Node { s: Some(s), slot, .. } => {
                    let len = net.edge_len[start_e as usize];
                    if start_fwd { (*s, len, *slot) } else { (0.0, *s, *slot) }
                }
                StartKind::Node { s: None, slot, .. } => (0.0, net.edge_len[start_e as usize], *slot),
            };
            let mut segs = vec![super::crossovers::ChainSeg { edge: start_e, fwd: start_fwd, s0: first_s0, s1: first_s1, slots: [cur_slot0.unwrap_or(0), 0] }];
            let mut hop_maps: Vec<Vec<usize>> = vec![];
            let mut seen = vec![start_e];
            let mut legs: Vec<(u32, bool, Option<Vec<usize>>)> = vec![(start_e, start_fwd, None)];
            legs.extend(net.corridor_walk(start_e, start_fwd as u32, &mut seen).map(|(e, w, map)| (e, w == 0, Some(map))));
            let on_corridor = legs.len();
            let (last_e, last_fwd) = (legs[on_corridor - 1].0, legs[on_corridor - 1].1);
            if let Some((ne, nw)) = Self::station_step(net, last_e, last_fwd as u32).filter(|x| !seen.contains(&x.0)) {
                legs.push((ne, nw == 0, None));
                if let Some((e2, w2, _)) = net.corridor_step(ne, (nw == 0) as u32).filter(|x| x.0 != ne && !seen.contains(&x.0)) {
                    legs.push((e2, w2 == 0, None));
                }
            }
            let mut acc_len = first_len;

            for (i, (cur_e, cur_fwd, map)) in legs.into_iter().enumerate() {
                let hit_station = i >= on_corridor;
                if let Some(map) = map {
                    cur_slot0 = cur_slot0.map(|s| map[s]);
                    hop_maps.push(map);
                    let len = net.edge_len[cur_e as usize];
                    acc_len += len;
                    segs.push(super::crossovers::ChainSeg { edge: cur_e, fwd: cur_fwd, s0: 0.0, s1: len, slots: [cur_slot0.unwrap_or(0), 0] });
                }
                // the walk ends at chainage `s` of `cur_e`: the last segment cut there, and the walk's length to it
                let len = net.edge_len[cur_e as usize];
                let close = |segs: &mut Vec<super::crossovers::ChainSeg>, s: f64| -> f64 {
                    let single = segs.len() == 1;
                    let last = segs.last_mut().unwrap();
                    match &start_kind {
                        StartKind::Split { s: sa, .. } if single => {
                            (last.fwd, last.s0, last.s1) = (*sa <= s, sa.min(s), sa.max(s));
                            (s - *sa).abs()
                        }
                        StartKind::Node { s: Some(sa), .. } if single => {
                            if cur_fwd { (last.s0, last.s1) = (*sa, s); s - *sa } else { (last.s0, last.s1) = (s, *sa); *sa - s }
                        }
                        _ if cur_fwd => { (last.s0, last.s1) = (0.0, s); acc_len - len + s }
                        _ => { (last.s0, last.s1) = (s, len); acc_len - s }
                    }
                };
                let wrong_dir = |segs: &[super::crossovers::ChainSeg], sb: f64| -> bool {
                    segs.len() == 1 && match &start_kind {
                        StartKind::Split { s: sa, .. } | StartKind::Node { s: Some(sa), .. } => if cur_fwd { sb <= *sa } else { sb >= *sa },
                        _ => false,
                    }
                };
                let mut reached: Option<(f64, Option<super::crossovers::XoEnd>, Option<usize>)> = None;
                match eb {
                    End::Edge { e: e_end, .. } if cur_e == e_end => {
                        if hit_station { station_err.get_or_insert(start_e); break; }
                        let (sb, sl1) = pb?;
                        if matches!(start_kind, StartKind::Node { s: Some(_), .. }) && wrong_dir(&segs, sb) { continue; }
                        let end1 = sl1.map(|slot| super::crossovers::XoEnd::Split { edge: e_end, s: sb, slot });
                        reached = Some((close(&mut segs, sb), end1, sl1));
                    }
                    End::Node(nb) if net.host_at(nb, cur_e).is_some() => {
                        let sb = net.host_at(nb, cur_e).unwrap().chainage();
                        if wrong_dir(&segs, sb) { continue; }
                        if hit_station || net.platform_len(nb) > 0 { station_err.get_or_insert(start_e); break; }
                        let Some(end) = NodeEnd::of(net, nb, cur_e, cur_fwd as u32) else { break };
                        let sl1 = pick_on_node(1, cur_e, end.outer_e, &end.to_host);
                        reached = Some((close(&mut segs, sb), sl1.map(|s1| end.end(s1)), sl1));
                    }
                    End::Node(nb) if net.end_node(cur_e, cur_fwd as u32) == nb => {
                        if hit_station || net.platform_len(nb) > 0 { station_err.get_or_insert(start_e); break; }
                        if let Some(end) = NodeEnd::of(net, nb, cur_e, cur_fwd as u32) {
                            let sl1 = pick_on_node(1, cur_e, end.outer_e, &end.to_host);
                            reached = Some((acc_len, sl1.map(|s1| end.end(s1)), sl1));
                        } else if let Ok(s_in) = net.cut_spot(cur_e, net.port_s(nb, cur_e << 1 | cur_fwd as u32)) {
                            let sl1 = pick_on_end_node(1, cur_e, cur_fwd as u32);
                            let end1 = sl1.map(|slot| super::crossovers::XoEnd::Split { edge: cur_e, s: s_in, slot });
                            reached = Some((close(&mut segs, s_in), end1, sl1));
                        } else {
                            reached = Some((acc_len, None, pick_on_end_node(1, cur_e, cur_fwd as u32)));
                        }
                    }
                    _ => {}
                }
                if let Some((total_len, end1, slot1)) = reached {
                    let end0 = match &start_kind {
                        StartKind::Split { edge, s, slot } => slot.map(|sl| super::crossovers::XoEnd::Split { edge: *edge, s: *s, slot: sl }),
                        StartKind::Node { end, slot, .. } => slot.and_then(|sl| end.as_ref().map(|e| e.end(sl))),
                    };
                    if best.as_ref().is_none_or(|b| total_len < b.total_len) {
                        best = Some(Candidate { total_len, segs, hop_maps, end0, end1, mapped_slot0: cur_slot0, slot1 });
                    }
                    break;
                }
            }
        }

        if let Some(mut cand) = best {
            if let (Some(a), Some(b)) = (cand.mapped_slot0, cand.slot1) {
                if matches!(ea, End::Node(n) if net.platform_len(n) > 0) {
                    return (a != b).then_some(Err(Issue::CrossoverOnPlatform { edge: cand.segs[0].edge }));
                }
                if a != b {
                    let mut s1 = b;
                    for i in (0..cand.segs.len()).rev() {
                        cand.segs[i].slots[1] = s1;
                        if i > 0 {
                            let inv = invert_map(&cand.hop_maps[i - 1]);
                            s1 = inv[s1];
                        }
                    }
                    if let (Some(end0), Some(end1)) = (cand.end0, cand.end1) {
                        return Some(self.crossover_ops(cand.segs, [end0, end1]));
                    }
                }
                // Even a blocked end can sit on a platform whose anchor is on the next piece.
                for seg in &cand.segs {
                    let slots = (a != b).then_some(seg.slots);
                    if net.busy_spans(seg.edge, slots, Fit::Normal, false).iter().any(|&(lo, hi)| lo < seg.s1 && seg.s0 < hi) {
                        return Some(Err(Issue::CrossoverOnPlatform { edge: seg.edge }));
                    }
                }
                if a != b {
                    return Some(Err(Issue::NoRoomForCrossover { edge: cand.segs[0].edge }));
                }
                let pt_of = |end: End| match end {
                    End::Edge { x, y, .. } | End::Free { x, y, .. } => (x, y),
                    End::Node(n) => (net.node_x[n as usize], net.node_y[n as usize]),
                };
                let (p0, p1) = (pt_of(ea), pt_of(eb));
                let chord = crate::track::frame::wrap_dx(p1.0 - p0.0).hypot(p1.1 - p0.1) / net.k_at((p0.1 + p1.1) * 0.5);
                if cand.total_len <= 1e-6 || chord >= 0.99 * cand.total_len {
                    let e0 = cand.segs[0].edge;
                    let mid = (cand.segs[0].s0 + cand.segs[0].s1) * 0.5;
                    let (mx, my, _) = geom::pos_at(net.edge_pieces(e0), mid);
                    return Some(Err(Issue::Crossing { e1: e0, e2: cand.segs.last().unwrap().edge, x: mx, y: my, overlap: true }));
                }
            }
            return None;
        }
        if let Some(e) = station_err {
            return Some(Err(Issue::CrossoverOnPlatform { edge: e }));
        }
        None
    }

    /// T-3974 / T-5121: lay a manually drawn crossover via `plan_manual_crossover` and populate route-tool state.
    fn crossover_ops(&mut self, segs: Vec<super::crossovers::ChainSeg>, ends: [super::crossovers::XoEnd; 2]) -> Result<(Op, Vec<Pi>, Vec<u32>, Vec<u32>), Issue> {
        let plan = self.plan_manual_crossover(&super::crossovers::ManualCrossoverReq { segs, ends, way: 0, fit: Fit::Normal }, false)?;
        self.route_is_crossover = true;
        Ok(self.drawn_single(plan, [None; 2]))
    }

    /// Set the route tool's state from a crossover or merge as planned.
    fn drawn_single(&mut self, plan: super::crossovers::PlannedCrossover, picks: [Option<TrackPick>; 2]) -> (Op, Vec<Pi>, Vec<u32>, Vec<u32>) {
        self.route_pieces = vec![plan.single];
        self.route_junctions = plan.ends.to_vec();
        self.route_end = plan.ends[1].0;
        self.route_picked = [0, 1].map(|k| picks[k].map(|_| plan.ends[k].0));
        self.route_arc.clear();
        (self.route_line, self.route_express) = (None, None);
        self.route_bridges.clear();
        self.water_refused = None;
        (Op::Batch(plan.ops), plan.verts, plan.nodes, plan.edges)
    }

    /// T-5261: single track drawn with no corners from a 2+ track bundle end (e.g. an island station's other rail)
    /// to merge onto a single tail track leaving that node on another rail: laid as one smooth full-length S-curve
    /// (its ends stored as it is laid, `ends.rs`) alongside the tail without moving or redrawing the existing tail track.
    /// This finds the tail and the tracks to link; the crossover code cuts and joins them (`lay_along`).
    fn drawn_tail_merge(&mut self, ends: &[f64], pis: &[f64], tracks: u8) -> Option<Result<(Op, Vec<Pi>, Vec<u32>, Vec<u32>), Issue>> {
        use super::crossovers::{ChainSeg, ManualCrossoverReq, XoEnd};
        if tracks != 1 || !pis.is_empty() {
            return None;
        }
        let net = &self.w.net;
        let (resolved_ends, picks) = resolve_plain_ends(net, ends, self.pick_at, tracks)?;
        let want_fam = self.route_kind_of(1).spec().family;

        const MAX_TAIL_HOPS: usize = 8;
        for bundle_k in 0..2 {
            let tail_k = 1 - bundle_k;
            let End::Node(n_bundle) = resolved_ends[bundle_k] else { continue };
            if !net.node_ok(n_bundle) || net.platform_len(n_bundle) > 0 {
                continue;
            }
            let p_b = &net.node_ports[n_bundle as usize];
            for jh in 0..p_b.n as usize {
                let (e_host, w_host) = (p_b.end[jh] >> 1, (p_b.end[jh] & 1) as usize);
                if !net.edge_ok(e_host)
                    || net.edge_recs[e_host as usize].n() < 2
                    || net.edge_kind[e_host as usize].spec().family != want_fam
                {
                    continue;
                }
                let host_side = p_b.side[jh];
                for jt in 0..p_b.n as usize {
                    if p_b.side[jt] == host_side {
                        continue;
                    }
                    let (e_tail_0, w_tail_0) = (p_b.end[jt] >> 1, (p_b.end[jt] & 1) as usize);
                    if !net.edge_ok(e_tail_0)
                        || net.edge_recs[e_tail_0 as usize].n() != 1
                        || net.edge_kind[e_tail_0 as usize].spec().family != want_fam
                        || net.host_run(e_tail_0).is_some()
                    {
                        continue;
                    }
                    // Walk 1-track tail chain from `(e_tail_0, w_tail_0)` toward `resolved_ends[tail_k]`.
                    let mut segs: Vec<ChainSeg> = vec![];
                    let mut seen = vec![e_tail_0];
                    let mut cur_e = e_tail_0;
                    let mut cur_fwd = w_tail_0 == 0;
                    let mut target: Option<XoEnd> = None;
                    for _ in 0..MAX_TAIL_HOPS {
                        let len = net.edge_len[cur_e as usize];
                        // A blueprint node on the tail is a cut there too (`cut_at` reuses it).
                        let cut_s = match resolved_ends[tail_k] {
                            End::Edge { e, x, y } if cur_e == e => Some(net.project(e, x, y).0.clamp(0.0, len)),
                            End::Node(n) => net.host_at(n, cur_e).map(|b| b.chainage()),
                            _ => None,
                        };
                        if let Some(s) = cut_s {
                            if geom::on_ramp(net.edge_vert(cur_e), s - 1.0, s + 1.0) {
                                return Some(Err(Issue::SplitRamp { edge: cur_e, what: Placing::Branch }));
                            }
                            let (s0, s1) = if cur_fwd { (0.0, s) } else { (s, len) };
                            segs.push(ChainSeg { edge: cur_e, fwd: cur_fwd, s0, s1, slots: [0, 0] });
                            target = Some(XoEnd::Split { edge: cur_e, s, slot: 0 });
                            break;
                        }
                        match resolved_ends[tail_k] {
                            End::Node(n_end) if net.end_node(cur_e, cur_fwd as u32) == n_end => {
                                if !net.node_ok(n_end) || net.platform_len(n_end) > 0 {
                                    break;
                                }
                                let pn = &net.node_ports[n_end as usize];
                                let Some(in_q) = pn.find(cur_e, cur_fwd as u32) else { break };
                                let after = (0..pn.n as usize)
                                    .filter(|&q| pn.side[q] != pn.side[in_q])
                                    .map(|q| (pn.end[q] >> 1, pn.end[q] & 1))
                                    .find(|&(ne, _)| ne != cur_e && net.edge_ok(ne) && net.edge_recs[ne as usize].n() == 1);
                                let Some((outer_edge, outer_w)) = after else { break };
                                segs.push(ChainSeg { edge: cur_e, fwd: cur_fwd, s0: 0.0, s1: len, slots: [0, 0] });
                                target = Some(XoEnd::Node { node: n_end, outer_edge, outer_w, outer_slot: 0, slot_map: vec![] });
                                break;
                            }
                            _ => {}
                        }
                        segs.push(ChainSeg { edge: cur_e, fwd: cur_fwd, s0: 0.0, s1: len, slots: [0, 0] });
                        let next_n = net.end_node(cur_e, cur_fwd as u32);
                        if !net.node_ok(next_n) || net.platform_len(next_n) > 0 {
                            break;
                        }
                        let pn = &net.node_ports[next_n as usize];
                        if net.port_count(next_n) != 2 || pn.side[0] == pn.side[1] {
                            break;
                        }
                        let Some(in_q) = pn.find(cur_e, cur_fwd as u32) else { break };
                        let (ne, nw) = (pn.end[1 - in_q] >> 1, (pn.end[1 - in_q] & 1) as usize);
                        if ne == cur_e
                            || seen.contains(&ne)
                            || !net.edge_ok(ne)
                            || net.edge_recs[ne as usize].n() != 1
                            || net.edge_kind[ne as usize].spec().family != want_fam
                        {
                            break;
                        }
                        seen.push(ne);
                        cur_e = ne;
                        cur_fwd = nw == 0;
                    }
                    let Some(target) = target else { continue };
                    for seg in &segs {
                        if net.busy_spans(seg.edge, None, Fit::Normal, false).iter().any(|&(lo, hi)| lo < seg.s1 && seg.s0 < hi) {
                            return Some(Err(Issue::CrossoverOnPlatform { edge: seg.edge }));
                        }
                    }
                    // Determine picked slot on `e_host` at `n_bundle`.
                    let tail_host_slot = net.linked_slot(e_tail_0 << 1 | w_tail_0 as u32, 0, e_host << 1 | w_host as u32);
                    let slot_src = match picks[bundle_k] {
                        Some(pk) => {
                            let picked = if pk.piece == e_host {
                                net.edge_recs[e_host as usize].slot_of(pk.key).map(|s| s as usize)
                            } else {
                                Self::carry_pick_across(net, pk, e_host, n_bundle)
                            };
                            let Some(s) = picked else { continue };
                            s
                        }
                        None if net.edge_recs[e_host as usize].n() == 2 => match tail_host_slot {
                            Some(ts) => 1 - ts,
                            None => continue,
                        },
                        None => continue,
                    };
                    if tail_host_slot == Some(slot_src) {
                        let last = segs.last().unwrap();
                        let (mx, my, _) = geom::pos_at(net.edge_pieces(last.edge), (last.s0 + last.s1) * 0.5);
                        return Some(Err(Issue::Crossing { e1: e_host, e2: last.edge, x: mx, y: my, overlap: true }));
                    }
                    let bundle = XoEnd::Node { node: n_bundle, outer_edge: e_host, outer_w: w_host as u32, outer_slot: slot_src, slot_map: vec![] };
                    let mut ends = [bundle, target];
                    if bundle_k == 1 {
                        ends.reverse();
                        segs.reverse();
                        segs.iter_mut().for_each(|g| g.fwd = !g.fwd);
                    }
                    let req = ManualCrossoverReq { segs, ends, way: 0, fit: Fit::Normal };
                    let offs = req.offs(net, [None; 2]);
                    if (offs[1] - offs[0]).abs() <= 0.5 {
                        continue;
                    }
                    return Some(self.merge_ops(req, offs, tail_k, picks));
                }
            }
        }
        None
    }

    /// Lay the merge `drawn_tail_merge` found, its end `tail_k` on the single track, and populate route-tool state.
    fn merge_ops(&mut self, mut req: super::crossovers::ManualCrossoverReq, offs: [f64; 2], tail_k: usize, picks: [Option<TrackPick>; 2]) -> Result<(Op, Vec<Pi>, Vec<u32>, Vec<u32>), Issue> {
        use super::crossovers::{xo_room, XoCut, XoEnd};
        let net = &self.w.net;
        xo_room(net, &req.segs, offs, req.segs.iter().map(|s| s.s1 - s.s0).sum())?;
        // The single runs along the tail up to where the cut snaps.
        let mut snapped = [None, None];
        if let XoEnd::Split { edge, s, .. } = req.ends[tail_k] {
            let (nd, at) = net.split_joint(edge, s).map_err(|i| i.placing(Placing::Branch))?;
            let last = tail_k * (req.segs.len() - 1);
            let seg = &mut req.segs[last];
            *(if seg.fwd == (tail_k == 1) { &mut seg.s1 } else { &mut seg.s0 }) = at;
            snapped[tail_k] = Some((at, nd));
        }
        let spans: Vec<_> = req.segs.iter().map(|s| (s.s0, s.s1)).collect();
        let plan = self.lay_along(&req, snapped, &spans, offs, false, XoCut::Merge)?;
        self.route_tracks = 1;
        self.preview_dots.clear();
        Ok(self.drawn_single(plan, picks))
    }

    fn route_op_ramped(&mut self, ends: &[f64], pis: &[f64], tracks: u8) -> Result<(Op, Vec<Pi>, Vec<u32>, Vec<u32>), Issue> {
        if self.route_ramp {
            for t in [Ramp::First, Ramp::Second] {
                self.ramp_try = t;
                (self.ramp_found, self.ramp_failed) = (false, false);
                let r = self.route_op_as(ends, pis, tracks);
                if !self.ramp_found {
                    self.ramp_try = Ramp::Flat;
                    return r;
                }
                self.route_levels = true;
                if let Ok((op, _, nn, ne)) = &r {
                    if !self.ramp_failed && self.refused_for(op).is_none() {
                        self.ramp_try = Ramp::Flat;
                        return r;
                    }
                    let (nn, ne) = (nn.clone(), ne.clone());
                    self.release(&nn, &ne);
                }
            }
            // T-3027: shorter ramps over the track before a flat crossing
            if self.route_levels && !self.ramp_last {
                self.ramp_try = Ramp::Flat;
                return Err(Issue::BridgeNoRoom);
            }
        }
        self.ramp_try = Ramp::Flat;
        self.route_op_as(ends, pis, tracks)
    }

    fn route_op_as(&mut self, ends: &[f64], pis: &[f64], tracks: u8) -> Result<(Op, Vec<Pi>, Vec<u32>, Vec<u32>), Issue> {
        self.preview_dots.clear();
        let pis = pis_from(pis);
        let scaled = self.w.net.frame().scaled();
        let (a, b) = (end_from(&ends[0..5]), end_from(&ends[5..10]));
        let lift = [matches!(a, End::Free { .. }), matches!(b, End::Free { .. })];
        let mut new_nodes = vec![];
        let mut new_edges = vec![];
        let net = &self.w.net;
        let station = |end: End| matches!(end, End::Node(n) if net.station_at_end(n));
        let mut at_station = [station(a), station(b)];
        let b_at = match b {
            End::Free { x, y, .. } | End::Edge { x, y, .. } => (x, y),
            End::Node(n) if net.node_ok(n) => (net.node_x[n as usize], net.node_y[n as usize]),
            End::Node(_) => (0.0, 0.0),
        };
        let toward_a = pis.first().map_or(b_at, |p| (p.x, p.y));
        let (a, from_a, pick0) = branch_end(net, a, toward_a, self.pick_at[0], tracks)?;
        let a = split_room(net, a, toward_a);
        on_ramp_end(net, a)?;
        let mut ids = self.w.net.next_end;
        let mut ra = self.resolve(a, pick0, None, &mut ids, &mut new_nodes, &mut new_edges)?;
        leave_away(&mut ra, from_a);
        let toward_b = pis.last().map_or((ra.x, ra.y), |p| (p.x, p.y));
        let (b, from_b, pick1) = match branch_end(&self.w.net, b, toward_b, self.pick_at[1], tracks) {
            Ok(v) => v,
            Err(i) => {
                self.release(&new_nodes, &new_edges);
                return Err(i);
            }
        };
        let b = split_room(&self.w.net, if self.bare_slide { back_on_bare(&self.w.net, b, toward_b) } else { b }, toward_b);
        if let Err(i) = on_ramp_end(&self.w.net, b) {
            self.release(&new_nodes, &new_edges);
            return Err(i);
        }
        let existing = [matches!(a, End::Node(_)), matches!(b, End::Node(_))];
        at_station = [at_station[0] || from_a.is_some(), at_station[1] || from_b.is_some()];
        let mut rb = self.resolve(b, pick1, Some(&ra), &mut ids, &mut new_nodes, &mut new_edges)
            .inspect_err(|_| self.release(&new_nodes, &new_edges))?;
        leave_away(&mut rb, from_b);
        let picks = [pick0, pick1];
        if ra.node == rb.node {
            self.release(&new_nodes, &new_edges);
            return Err(Issue::EdgeLoop { edge: u32::MAX });
        }
        self.route_arc.clear();
        self.route_line = None;
        self.route_bridges.clear();
        (self.bridge_failed, self.water_refused) = (false, None);
        let drawn = tracks;
        let tracks = [(&ra, pick0), (&rb, pick1)]
            .into_iter()
            .filter_map(|(r, p)| end_width(&self.w.net, r, p))
            .fold(drawn, u8::max);
        // T-418: ending on open ground, the segment is one arc through the end; ending on track it
        // must join that like a turnout, so it keeps the usual shape
        // T-4776 (T-4758 stage F): the 4 button lays one piece of 4 tracks; from or to a loose end of an old two-pair quad
        // (`bundle_end_beside` finds the other pair's end beside it) it lays two pairs as before, so both carry on
        let quad = tracks == 4 && tracks == drawn && (self.two_pair_quads() || [ra.node, rb.node].into_iter().any(|n| bundle_end_beside(&self.w.net, n).is_some()));
        // T-3121: a target speed under the kind's smallest curve's lays out that curve; T-4776: on a piece of 3 or more
        // tracks, its inner track's (`tight_for`'s rule)
        let r_min = route_min_radius(self.route_kind_of(tracks), if quad { 2 } else { tracks }, self.route_pitch);
        let through = self.route_tangent && pis.is_empty();
        // T-423: quad drawn through points carries both pairs on from a loose quad end, the other
        // pair's end beside the one clicked (on either side); from other track it swings out as in
        // Corners, which needs a straight, so that segment is not one arc
        // T-3261: a snapped route (the real network's, the roads') through its corners too: both pairs carry on
        // side by side from a loose quad end and end apart on open ground, as drawn through points
        let carry = quad && self.route_tangent;
        let beside_a = if carry { bundle_end_beside(&self.w.net, ra.node) } else { None };
        let side = beside_a.map_or(1.0, |b| b.1);
        let mut beside_b = if carry { bundle_end_beside(&self.w.net, rb.node).filter(|b| b.1 == -side) } else { None };
        let mut beside_a = beside_a;
        // T-3949: quad's two pairs are one bundle, the drawn pair's slot first; carried on from a loose quad end, the
        // bundle that end is in, each pair in the slot of the pair it carries on
        let slots = quad.then(|| {
            let net = &self.w.net;
            [(ra.node, beside_a), (rb.node, beside_b)].into_iter().find_map(|(n, b)| {
                let (own, other) = (end_bundle(net, n), end_bundle(net, b?.0));
                (own.is_some() && own.id == other.id && own.slot != other.slot).then_some([own, other])
            })
        });
        let slots = slots.map(|s| s.unwrap_or_else(|| {
            let id = self.w.net.new_bundle();
            [Bundle { id, slot: 0 }, Bundle { id, slot: 1 }]
        }));
        // a dead-end station keeps its platform where it is (T-1667); on quad, its twin too. `own`
        // reads a moved twin end's position from `was`, its node not being in the network yet.
        let mut was = vec![];
        for (r, beside) in [(&mut ra, &mut beside_a), (&mut rb, &mut beside_b)] {
            if let Some((ops, m, x, y)) = self.end_station_shift(r.node, &mut new_nodes, &mut new_edges) {
                r.ops.extend(ops);
                (r.node, r.x, r.y) = (m, x, y);
            }
            if let Some(b) = beside.as_mut() {
                if let Some((ops, m, x, y)) = self.end_station_shift(b.0, &mut new_nodes, &mut new_edges) {
                    r.ops.extend(ops);
                    was.push((m, x, y));
                    b.0 = m;
                }
            }
        }
        self.route_end = rb.node;
        self.route_picked = [pick0.map(|_| ra.node), pick1.map(|_| rb.node)];
        let shifted = [&ra, &rb].map(|r| Self::shifted_orig(&self.w.net, r));
        let count = if quad { 2 } else { tracks };
        let mut out = vec![Pi::new(ra.x, ra.y, 0.0, ra.level)];
        out.extend_from_slice(&pis);
        out.push(Pi::new(rb.x, rb.y, 0.0, rb.level));
        let a = self.end_join(shifted[0].as_ref().map_or(&ra, |s| &s.2), &rb, &out, (picks[0], toward_a), count, quad);
        out.reverse();
        let b = self.end_join(shifted[1].as_ref().map_or(&rb, |s| &s.2), &ra, &out, (picks[1], toward_b), count, quad);
        let joins = [a, b];
        let aside = if quad { [0.0; 2] } else { joins.each_ref().map(EndJoin::aim) };
        let how = StrokeHow {
            scaled,
            cap: self.route_kind_of(tracks).lay_radius(self.route_cap).max(r_min),
            beside: self.beside_on,
            through: through && rb.dirs.is_empty() && (!quad || beside_a.is_some()) && !self.beside_on,
            street: (self.route_kind.spec().on_sight && !self.beside_on && !through).then(|| self.route_kind.spec().min_radius),
        };
        let rail_end = |r: &Resolved, aside: f64, next: Option<&Pi>, other: &Resolved| {
            RailEnd::of_rails((r.x, r.y), r.level, &r.dirs, aside, next.map_or((other.x, other.y), |p| (p.x, p.y)), scaled)
        };
        let (sa, sb) = (rail_end(&ra, aside[0], pis.first(), &rb), rail_end(&rb, aside[1], pis.last(), &ra));
        let Stroke { mut verts, shift, clicks: kept, first_click, arc } = match fit_stroke(&sa, &sb, pis, &how) {
            Ok(v) => v,
            Err(e) => { self.release(&new_nodes, &new_edges); return Err(e); }
        };
        self.route_arc = arc;
        let mut ops = Resolved::route_ops(&self.w.net, &ra, &rb);
        // Quad track (T-255): the drawn pair, and an express pair beside it from end to end.
        // High-speed quad is two high-speed doubles (T-3126); single track is never high-speed.
        let kind = self.route_kind_of(tracks);
        let tracks = if quad { 2 } else { tracks };
        self.route_tracks = tracks;
        // One piece of track per corner clicked (T-244), joined at plain nodes, the shape unchanged.
        // T-656: ground level over water is a bridge, raised over the water with ramps on land, clicked corners
        // (T-667, the real-network snap's routes, T-727) too.
        let on = [Self::pieces_met(&self.w.net, &ra, &rb), Self::pieces_met(&self.w.net, &rb, &ra)];
        let on = [&on[0][..], &on[1][..]];
        let can_raise = !quad && (existing[0] && self.dead_end_on_ground(ra.node) || existing[1] && self.dead_end_on_ground(rb.node));
        let mut line = self.shaped(&verts, lift, on, can_raise);
        let mut lifted = false;
        // T-2414, T-8158, T-8159: no room for a full ramp between a dead end of blueprint track and
        // the water: try lifting that end (only if the lifted piece passes checks), else shorten the
        // drawn ramp down to the kind's floor, else lift with the drawn ramp down to the floor.
        if self.bridge_failed && can_raise {
            let mut raise = [None, None];
            for (k, node) in [(0, ra.node), (1, rb.node)] {
                if existing[k] {
                    if let Some(o) = self.raise_end(node) {
                        if let Ok(inv) = self.w.sketch(Op::Batch(o.clone()), true) {
                            self.w.unsketch(inv);
                            raise[k] = Some(o);
                        }
                    }
                }
            }
            let before = (self.ramp_found, self.ramp_failed);
            let try_lifts = |api: &mut Self, full: bool, ra: &mut Resolved, rb: &mut Resolved, ops: &mut Vec<Op>, verts: &mut Vec<Pi>, line: &mut Line| {
                for which in [[true, false], [false, true], [true, true]] {
                    if (0..2).any(|k| which[k] && raise[k].is_none()) { continue; }
                    let mut up = verts.clone();
                    let last = up.len() - 1;
                    for (k, i) in [(0, 0), (1, last)] { if which[k] { up[i].level = up[i].level.up(1); } }
                    (api.bridge_failed, api.ramp_found, api.ramp_failed) = (false, false, false);
                    if let Some(b) = api.ramped(&up, lift, on, full) {
                        for (k, r) in [(0, &mut *ra), (1, &mut *rb)] {
                            if let (true, Some(o)) = (which[k], &raise[k]) {
                                ops.extend(o.iter().cloned());
                                r.level = r.level.up(1);
                            }
                        }
                        (*verts, *line) = (up, b);
                        return true;
                    }
                }
                false
            };
            if try_lifts(self, true, &mut ra, &mut rb, &mut ops, &mut verts, &mut line) {
                lifted = true;
            } else {
                (self.bridge_failed, self.ramp_found, self.ramp_failed) = (false, false, false);
                let floor_line = self.shaped(&verts, lift, on, false);
                if !self.bridge_failed {
                    line = floor_line;
                } else if try_lifts(self, false, &mut ra, &mut rb, &mut ops, &mut verts, &mut line) {
                    lifted = true;
                } else {
                    self.bridge_failed = true;
                    (self.ramp_found, self.ramp_failed) = before;
                }
            }
        }
        let on_bridge = self.route_on_bridge;
        self.water_refused = self.low_over_water(&line, lift).map(|s| {
            if self.bridge_failed { self.short_end(&verts, [&ra, &rb], lift, at_station) } else { Issue::GroundOverWater { edge: u32::MAX, s } }
        });
        lift_end(&mut ops, &mut ra, line.from);
        lift_end(&mut ops, &mut rb, line.to());
        // T-3027: a route whose ramps a shorter length might fit (`route_op`)
        self.route_levels |= lifted || !line.ramps.is_empty();
        // T-2927: street tram track's curves that leave the street are tram track
        let pieces = if kind == TrackKind::StreetTram {
            street_over_water(&self.w.net, street_pieces(&line, first_click, kept, scaled, &self.route_street))
        } else {
            stroke_pieces(&line, first_click, kept, scaled, r_min).into_iter().map(|p| (p, kind)).collect()
        };
        let first_piece = new_edges.len();
        self.push_pieces(&pieces, [ra.node, rb.node], shift, tracks, quad.then_some((side > 0.0, false)), tracks == drawn, &mut ops, &mut new_nodes, &mut new_edges);
        self.route_pieces = new_edges[first_piece..].to_vec();
        if on_bridge {
            self.route_bridges.extend(&self.route_pieces);
        }
        let back: Vec<Pi> = verts.iter().rev().copied().collect();
        let end_lens = [&pieces[0], &pieces[pieces.len() - 1]].map(|p| self.w.net.fit_shape(&p.0.v).len);
        if tracks > drawn {
            narrow_open_ends(&self.w.net, &mut ops, &self.route_pieces, end_lens, [(&ra, &verts), (&rb, &back)], lift, drawn, self.route_pitch);
        }
        self.route_line = Some(line);
        let mut express = None;
        if quad {
            let outer_m = outer_offset_at(2, self.route_pitch);
            let offset = beside::pair_gap(self.route_pitch, outer_m, outer_m);
            // T-423: the express pair's own ends, at a loose quad end or (through points) open ground
            let mut own = |at: usize, beside: Option<(u32, f64)>, r: &Resolved, ops: &mut Vec<Op>, nodes: &mut Vec<u32>| -> Option<(u32, (f64, f64), bool)> {
                if let Some((m, _)) = beside {
                    let net = &self.w.net;
                    let pt = was.iter().find(|w| w.0 == m).map_or_else(|| (net.node_x[m as usize], net.node_y[m as usize]), |w| (w.1, w.2));
                    return Some((m, pt, express_swing(&verts, at, pt, side, offset, scaled)));
                }
                if !(carry && r.dirs.is_empty()) {
                    return None;
                }
                let (x, y) = express_end(&verts, at, side, offset, scaled);
                let n = self.w.net.alloc_node();
                nodes.push(n);
                ops.push(Op::Node { id: n, data: Some(NodeData { x, y, level: r.level, flying: false }) });
                Some((n, (x, y), false))
            };
            let (own_a, own_b) = (own(0, beside_a, &ra, &mut ops, &mut new_nodes), own(1, beside_b, &rb, &mut ops, &mut new_nodes));
            let Some((ex, first, clicks)) = express_verts(&verts, first_click, kept, scaled, side, offset, r_min, own_a.map(|o| (o.1.0, o.1.1, o.2)), own_b.map(|o| (o.1.0, o.1.1, o.2))) else {
                self.release(&new_nodes, &new_edges);
                return Err(Issue::Geom { edge: u32::MAX, issue: GeomIssue::ZeroLeg(0) });
            };
            // the express pair crosses the water on its own bridge; an end it shares
            // with the drawn pair stays up only where that one does
            let ex_lift = [lift[0] && beside_a.is_none(), lift[1] && beside_b.is_none()];
            let ex = self.shaped(&ex, ex_lift, on, false);
            if self.water_refused.is_none() && self.low_over_water(&ex, ex_lift).is_some() {
                self.water_refused = Some(Issue::BridgeNoRoom);
            }
            let on_bridge = self.route_on_bridge;
            let ex_ends = [ex.from, ex.to()];
            for (k, own, r) in [(0, own_a, &ra), (1, own_b, &rb)] {
                match own {
                    Some((m, _, _)) if ex_lift[k] => set_node_level(&mut ops, m, ex_ends[k]),
                    None if ex_ends[k] != r.level => {
                        self.release(&new_nodes, &new_edges);
                        return Err(Issue::BridgeNoRoom);
                    }
                    _ => {}
                }
            }
            let pair = if kind == TrackKind::StreetTram { TrackKind::Tram } else { kind };
            let pieces: Vec<_> = stroke_pieces(&ex, first, clicks, scaled, r_min).into_iter().map(|p| (p, pair)).collect();
            let first_express = new_edges.len();
            self.push_pieces(&pieces, [own_a.map_or(ra.node, |o| o.0), own_b.map_or(rb.node, |o| o.0)], Default::default(), tracks, Some((side > 0.0, true)), true, &mut ops, &mut new_nodes, &mut new_edges);
            if on_bridge {
                self.route_bridges.extend(&new_edges[first_express..]);
            }
            if let Some([drawn, beside]) = slots {
                put_in_bundle(&mut ops, &new_edges[first_piece..first_express], drawn);
                put_in_bundle(&mut ops, &new_edges[first_express..], beside);
            }
            express = Some(ex);
        }
        let ends = [&ra, &rb];
        if !quad {
            self.bundle_ends(&mut ops, ends, &joins, &shifted, end_lens, &mut ids);
        }
        self.pair_route_ends(&mut ops, ends, &joins, &new_edges[first_piece..], &mut ids);
        self.route_junctions.clear();
        for r in [&ra, &rb] {
            if r.new_junction {
                self.route_junctions.push((r.node, [r.x, r.y]));
            }
        }
        self.route_express = express;
        Ok((Op::Batch(ops), verts, new_nodes, new_edges))
    }

    /// T-5172 (Slices 4 & 5): resolve a picked track `(pk.piece, pk.key)` onto piece `target_e` across a shared node
    /// (e.g. when clicking a node station slid `branch_end` onto the neighbouring piece, or clicking a plain joint
    /// picked the same-side piece before dragging).
    fn carry_pick_across(net: &Network, pk: TrackPick, target_e: u32, node: u32) -> Option<usize> {
        if !net.edge_ok(pk.piece) || !net.edge_ok(target_e) || !net.node_ok(node) {
            return None;
        }
        let p = &net.ports_at(node);
        let pk_slot = net.edge_recs[pk.piece as usize].slot_of(pk.key)? as usize;
        let ends = net.node_ends(node);
        let at: Vec<_> = ends.iter().map(|x| x.at).collect();
        let connect = net.connector(node, p, &at, true);
        let mine = ends.iter().position(|x| x.edge == pk.piece && x.slot == pk_slot)?;
        (0..ends.len()).find(|&y| ends[y].edge == target_e && connect(mine, y)).map(|y| ends[y].slot)
    }

    /// Original node in `net` when `end_station_shift` moved a dead-end station's bare end onto a new stub node:
    /// returns `(stub_edge_id, stub_end_w, original_view)`.
    pub(super) fn shifted_orig(net: &Network, r: &Resolved) -> Option<(u32, usize, Resolved)> {
        if r.ops.is_empty() || net.node_ok(r.node) || r.ops.iter().any(|o| matches!(o, Op::Split { .. })) {
            return None;
        }
        r.ops.iter().find_map(|o| match o {
            Op::Edge { id, data: Some(d) } if d.a == r.node || d.b == r.node => {
                let (sw, orig) = if d.a == r.node { (0usize, d.b) } else { (1, d.a) };
                net.node_ok(orig).then(|| (*id, sw, Resolved { node: orig, ops: vec![], ..r.clone() }))
            }
            _ => None,
        })
    }

    /// Sketch `ops`, let `choose` collect `(edge, slot, end, id, join)` updates and node pairs on the
    /// sketched network, unsketch, and write those updates and pairs back into `ops`.
    fn join_on_trial(&mut self, ops: &mut Vec<Op>, choose: impl FnOnce(&Network, &mut Vec<EndWrite>, &mut Vec<NodeConns>)) {
        let Ok(inv) = self.w.sketch(Op::Batch(ops.clone()), false) else { return };
        let net = &self.w.net;
        let mut fresh: Vec<EndWrite> = vec![];
        let mut conns: Vec<NodeConns> = vec![];
        choose(net, &mut fresh, &mut conns);
        let mut laid: Vec<(u32, EdgeData)> = vec![];
        for &(e, slot, w, id, join) in &fresh {
            if !laid.iter().any(|l| l.0 == e) {
                let Some(d) = net.edge_data(e) else { continue };
                laid.push((e, d));
            }
            if let Some(l) = laid.iter_mut().find(|l| l.0 == e) {
                l.1.tracks.recs_mut()[slot].end[w] = id;
                if let Some(j) = join {
                    l.1.tracks.recs_mut()[slot].join[w] = j;
                }
            }
        }
        self.w.unsketch(inv);
        let split: Vec<u32> = ops.iter().flat_map(|o| if let Op::Split { edge, new_edge, .. } = o { vec![*edge, *new_edge] } else { vec![] }).collect();
        for (e, d) in laid {
            // a piece the edit lays or changes, split by none of it: its own records take the ids (later ops keep them)
            if !split.contains(&e) && ops.iter().any(|o| matches!(o, Op::Edge { id, data: Some(_) } if *id == e)) {
                for o in ops.iter_mut() {
                    let Op::Edge { id, data: Some(od) } = o else { continue };
                    if *id != e { continue; }
                    for &(_, slot, w, id, join) in fresh.iter().filter(|f| f.0 == e) {
                        od.tracks.recs_mut()[slot].end[w] = id;
                        if let Some(j) = join {
                            od.tracks.recs_mut()[slot].join[w] = j;
                        }
                    }
                }
            } else {
                ops.push(Op::Edge { id: e, data: Some(d) });
            }
        }
        ops.extend(conns.into_iter().map(|(node, conns)| Op::Conns { node, conns }));
    }

    /// Link track end `(piece, slot, w)` in `ops` to `(target.0, target.1, target.2)` across their shared node:
    /// converts the node if needed, assigns ids, records the pair in `conns`, writes `Join::Link`/`end[w]` on `(piece, slot, w)`.
    #[allow(clippy::too_many_arguments)]
    fn link_end(&self, ops: &mut Vec<Op>, conns: &mut Vec<(u32, Vec<(u32, u32)>)>, target: (u32, usize, usize), piece: u32, slot: usize, w: usize, next: &mut u32) -> bool {
        let net = &self.w.net;
        let (e, target_slot, end) = target;
        // At a shifted station the stub and its outer node exist only in the edit.
        let pending = ops.iter().rev().find_map(|o| match o {
            Op::Edge { id, data: Some(d) } if *id == e => Some(([d.a, d.b][end], d.tracks.recs()[target_slot].join[end])),
            _ => None,
        });
        let (node, join) = pending.unwrap_or_else(|| (net.end_node(e, end as u32), net.edge_recs[e as usize].recs()[target_slot].join[end]));
        // (both ends of a route linked at one node: the first holds, the second stays as `bundle_ends` made it)
        if conns.iter().any(|x| x.0 == node) { return false; }
        let mut base = take_node_ids(ops, net, node, next);
        let mut picked = end_id_now(ops, net, e, target_slot, end);
        if picked == 0 {
            (picked, *next) = (*next, *next + 1);
            set_end_id(ops, net, e, target_slot, end, picked);
        }
        let fresh = *next;
        *next += 1;
        base.push((fresh.min(picked), fresh.max(picked)));
        conns.retain(|x| x.0 != node);
        conns.push((node, base));
        if let Some(Op::Edge { data: Some(d), .. }) = ops.iter_mut().rev().find(|o| matches!(o, Op::Edge { id, data: Some(_) } if *id == piece)) {
            let rec = &mut d.tracks.recs_mut()[slot];
            (rec.join[w], rec.end[w]) = (Join::Link, fresh);
        }
        if matches!(join, Join::Loose | Join::Link) {
            set_end_join(ops, net, e, target_slot, end, Join::Link);
        }
        true
    }

    fn pair_route_ends(&mut self, ops: &mut Vec<Op>, ends: [&Resolved; 2], joins: &[EndJoin; 2], drawn: &[u32], ids: &mut u32) {
        let mut meets = vec![];
        for (r, join) in ends.into_iter().zip(joins) {
            let Write::Trial { split, pairs } = &join.write else { continue };
            let base = take_node_ids(ops, &self.w.net, r.node, ids);
            meets.push((r.node, *split, pairs, base));
        }
        if meets.is_empty() { return; }
        self.join_on_trial(ops, |net, fresh, conns| {
            for (node, split, targets, mut pairs) in meets {
                let mut at = net.meet_ends(node, drawn);
                for (x, e, slot, w) in at.iter_mut() {
                    if x.id == 0 {
                        (x.id, *ids) = (*ids, *ids + 1);
                        fresh.push((*e, *slot, *w, x.id, None));
                    }
                }
                // T-5145: resolve the two split halves from the sketched node (w == 1 and w == 0, non-drawn)
                // rather than pre-second-split edge ids, so a dual split with s2 < s1 still pairs the halves at n1.
                if split && net.blueprint_host(node).is_none() {
                    for (x, _, slot, _) in at.iter().filter(|t| !t.0.drawn && t.3 == 1) {
                        pairs.extend(at.iter().filter(|t| !t.0.drawn && t.3 == 0 && t.2 == *slot && t.0.side != x.side).map(|t| (x.id.min(t.0.id), x.id.max(t.0.id))));
                    }
                }
                for &(x, e, slot, w) in at.iter().filter(|t| t.0.drawn) {
                    let k = net.edge_recs[e as usize].n() as usize;
                    let i = if w == 0 { slot } else { k - 1 - slot };
                    let mut link = false;
                    for &(_, target) in targets.iter().filter(|t| t.0 == i) {
                        for &(y, pe, _, _) in at.iter().filter(|t| !t.0.drawn && t.2 == target.slot && t.3 == target.w && (split || t.1 == target.edge)) {
                            pairs.push((x.id.min(y.id), x.id.max(y.id)));
                            link |= k == 1 && net.edge_recs[pe as usize].n() >= 2;
                        }
                    }
                    if link { fresh.push((e, slot, w, x.id, Some(Join::Link))); }
                }
                let at_ends: Vec<_> = at.iter().map(|&(x, _, _, _)| crate::track::net::conns::EndAt { port: x.port, pos: x.pos as f32, id: x.id, loose: x.loose, linked: x.onto }).collect();
                net.keep_on_track(&net.ports_at(node), &at_ends, &mut pairs);
                conns.push((node, pairs));
            }
        });
    }

    fn bundle_ends(&mut self, ops: &mut Vec<Op>, ends: [&Resolved; 2], joins: &[EndJoin; 2], shifted: &[Option<(u32, usize, Resolved)>; 2], end_lens: [f64; 2], ids: &mut u32) {
        let k = self.route_tracks as usize;
        let mut conns = vec![];
        for (end_k, r) in ends.into_iter().enumerate() {
            let net = &self.w.net;
            let EndJoin { row, write, th } = &joins[end_k];
            let th = *th;
            let ring = match write {
                Write::Pick | Write::Carry { .. } => true,
                Write::Trial { split: true, .. } => row.iter().any(|e| net.edge_recs[e.edge as usize].n() as usize > k),
                _ => false,
            };
            if ring {
                let ks = kk(net.frame().scaled(), r.y);
                for e in row {
                    // The ring is where Construct will put the picked track; the line is fitted to where it is.
                    let (s, key) = (net.project(e.edge, r.x, r.y).0, net.edge_recs[e.edge as usize].recs()[e.slot].key);
                    let along = (geom::pos_at(net.edge_pieces(e.edge), s).2 - th).cos() >= 0.0;
                    let seen = |net: &Network| net.place_seen(None, net.track_off_at(e.edge, key, s), along);
                    let place = e.place + if net.construct_moves() { net.in_construct_layout(seen) - seen(net) } else { 0.0 };
                    self.preview_dots.extend([r.x - th.sin() * place * ks, r.y + th.cos() * place * ks, end_k as f64]);
                }
            }
            let w = end_k;
            let piece = if w == 0 { self.route_pieces[0] } else { *self.route_pieces.last().unwrap() };
            let node = r.node;
            let shifted = &shifted[end_k];
            let r_eff = shifted.as_ref().map_or(r, |s| &s.2);
            let stub = shifted.as_ref().map(|s| (s.0, s.1));
            let slot = |i: usize, n: usize| if w == 0 { i } else { n - 1 - i };
            if let Write::Link = write {
                let e = row[0];
                let (dest, end) = stub.unwrap_or((e.edge, e.w));
                self.link_end(ops, &mut conns, (dest, e.slot, end), piece, 0, w, ids);
            } else if matches!(write, Write::Pick | Write::Carry { .. }) {
                // the node's own ends keep what they connected (`convert_node`); the picked tracks' ids as it leaves them
                let base = take_node_ids(ops, net, node, ids);
                let mut target_ids: Vec<u32> = row.iter().map(|e| {
                    let t = &net.edge_recs[e.edge as usize].recs()[e.slot];
                    let id = net.end_id_at(node, e.edge, t.key, e.w);
                    if id != 0 { id } else { end_id_now(ops, net, e.edge, e.slot, e.w) }
                }).collect();
                // T-5172 / T-6081: ensure every track end of each picked piece at its end has a nonzero id (even at a
                // loose end where `convert_node` returns None), so later edits such as One way can move pairs.
                let mut picked_ends: Vec<(u32, usize)> = row.iter().filter(|e| net.host_at(node, e.edge).is_none()).map(|e| (e.edge, e.w)).collect();
                picked_ends.sort_unstable();
                picked_ends.dedup();
                for &(pe, pw) in &picked_ends {
                    let (dest, end) = stub.unwrap_or((pe, pw));
                    for s in 0..net.edge_recs[pe as usize].n() as usize {
                        let has_id = end_id_now(ops, net, dest, s, end);
                        let eid = if has_id != 0 { has_id } else {
                            let new_id = *ids;
                            *ids += 1;
                            set_end_id(ops, net, dest, s, end, new_id);
                            new_id
                        };
                        for (i, e) in row.iter().enumerate() {
                            if e.edge == pe && e.w == pw && e.slot == s {
                                target_ids[i] = eid;
                                // The connector refuses a loose end even with explicit pairs.
                                if net.edge_recs[pe as usize].recs()[s].join[pw] == Join::Loose {
                                    set_end_join(ops, net, dest, s, end, Join::Auto);
                                }
                            }
                        }
                    }
                }
                if let Write::Carry { groups, mapped } = write {
                    let mut pairs = base;
                    let mut moves = vec![];
                    if let Some(Op::Edge { data: Some(d), .. }) = ops.iter_mut().rev().find(|o| matches!(o, Op::Edge { id, data: Some(_) } if *id == piece)) {
                        let looking_ab = w == 0;
                        let len = end_lens[w];
                        for &(di, gi) in mapped {
                            let s = slot(di, k);
                            let by = groups[gi].0 - d.end_place_seen(s, w, len, looking_ab);
                            let rec = &mut d.tracks.recs_mut()[s];
                            if by.abs() > 1e-6 {
                                moves.push((piece << 1 | w as u32, rec.key, crate::track::net::rail_end::move_seen(by, looking_ab)));
                            }
                            let id = *ids;
                            *ids += 1;
                            (rec.end[w], rec.join[w]) = (id, Join::Link);
                            for &idx in &groups[gi].1 {
                                let target = target_ids[idx];
                                pairs.push((id.min(target), id.max(target)));
                            }
                        }
                    }
                    ops.push(Op::Conns { node, conns: pairs });
                    if !moves.is_empty() {
                        ops.push(Op::Laid(LaidEnds { moves, ..Default::default() }));
                    }
                } else {
                    let mut pairs = base;
                    if let Some(Op::Edge { data: Some(d), .. }) = ops.iter_mut().rev().find(|o| matches!(o, Op::Edge { id, data: Some(_) } if *id == piece)) {
                        for (i, &target) in target_ids.iter().enumerate() {
                            let id = *ids;
                            *ids += 1;
                            let rec = &mut d.tracks.recs_mut()[slot(i, k)];
                            (rec.end[w], rec.join[w]) = (id, Join::Link);
                            pairs.push((id.min(target), id.max(target)));
                        }
                    }
                    // T-3344 / T-3609 / T-5172: when a second single splits off a double at a node where an existing
                    // `Join::Auto` single already leaves on the route's own side (only singles on that side), pair that
                    // earlier single exclusively with the double's other track (`Join::Link`) so both legs run cleanly
                    // without crossing.
                    let first = row[0];
                    if k == 1 && net.edge_recs[first.edge as usize].n() == 2 {
                        let p = &net.ports_at(r_eff.node);
                        let same_side: Vec<(u32, usize)> = p
                            .ends()
                            .iter()
                            .enumerate()
                            .filter_map(|(j, &c)| {
                                if net.linked_onto(r_eff.node, p, j).is_some() { return None; }
                                let (e, ww) = (c >> 1, (c & 1) as usize);
                                let h = net.bearing_at(r_eff.node, c)?;
                                ((h - th).cos() > 0.0).then_some((e, ww))
                            })
                            .collect();
                        if !same_side.is_empty() && same_side.iter().all(|&(e, _)| net.edge_recs[e as usize].n() == 1) {
                            let other_target = end_id_now(ops, net, first.edge, 1 - first.slot, first.w);
                            let taken = target_ids[0];
                            for (se, sw) in same_side {
                                if net.edge_recs[se as usize].recs()[0].join[sw] != Join::Auto { continue; }
                                let sid = end_id_now(ops, net, se, 0, sw);
                                if sid != 0 && other_target != 0 && pairs.contains(&(sid.min(other_target), sid.max(other_target))) {
                                    pairs.retain(|&pr| pr != (sid.min(taken), sid.max(taken)));
                                    set_end_join(ops, net, se, 0, sw, Join::Link);
                                }
                            }
                        }
                    }
                    ops.push(Op::Conns { node, conns: pairs });
                }
            } else if let Write::Widen(widen) = write {
                let mut widen = widen.clone();
                let count = net.edge_recs[widen.edge as usize].n() as usize;
                let (mut base, mut their_ids) = if let Some((stub_e, stub_w)) = stub {
                    (widen.edge, widen.w) = (stub_e, stub_w);
                    (vec![], vec![0u32; count])
                } else {
                    let base = take_node_ids(ops, net, node, ids);
                    let their_ids: Vec<u32> = net.edge_recs[widen.edge as usize].recs().iter().enumerate().map(|(s, t)| {
                        let id = net.end_id_at(node, widen.edge, t.key, widen.w);
                        if id != 0 { id } else { end_id_now(ops, net, widen.edge, s, widen.w) }
                    }).collect();
                    (base, their_ids)
                };
                for &(_, ts) in &widen.pairs {
                    if their_ids[ts] == 0 {
                        (their_ids[ts], *ids) = (*ids, *ids + 1);
                        set_end_id(ops, net, widen.edge, ts, widen.w, their_ids[ts]);
                    }
                }
                let mut drawn_ids = vec![0u32; k];
                if let Some(Op::Edge { data: Some(d), .. }) = ops.iter_mut().rev().find(|o| matches!(o, Op::Edge { id, data: Some(_) } if *id == piece)) {
                    for (i, id) in drawn_ids.iter_mut().enumerate() {
                        (*id, *ids) = (*ids, *ids + 1);
                        d.tracks.recs_mut()[slot(i, k)].end[w] = *id;
                    }
                }
                for &(di, ts) in &widen.pairs {
                    let (a, b) = (drawn_ids[di], their_ids[ts]);
                    base.push((a.min(b), a.max(b)));
                }
                ops.push(Op::Conns { node, conns: base });
            }
        }
        ops.extend(conns.into_iter().map(|(node, conns)| Op::Conns { node, conns }));
    }

    /// T-5172: test-only adapter keeping pre-Slice-4 point-based `set_route_join` calls working by resolving each
    /// test point to exact `TrackPick` identity before entering the production pipeline.
    #[cfg(test)]
    pub fn set_route_join(&mut self, p: &[f64]) {
        self.test_join = (p.len() >= 4).then(|| [p[0], p[1], p[2], p[3]]);
    }

    #[cfg(test)]
    fn test_pick_from_point(&self, end: End, pt: [f64; 2], toward: (f64, f64)) -> Option<TrackPick> {
        let net = &self.w.net;
        match end {
            End::Edge { e, x, y } if net.edge_ok(e) => {
                let recs = net.edge_recs[e as usize].recs();
                if recs.is_empty() {
                    return None;
                }
                let s = net.project(e, x, y).0.clamp(0.0, net.edge_len[e as usize]);
                // Project `pt` onto `e` so tight-curve sagitta between `(x, y)` and `pt` never biases the picked slot.
                let s_pt = net.project(e, pt[0], pt[1]).0.clamp(0.0, net.edge_len[e as usize]);
                let slot = self.pointer_slot(e, s_pt, pt).round().clamp(0.0, (recs.len() - 1) as f64) as usize;
                Some(TrackPick { piece: e, key: recs[slot].key, key2: None, chainage: s })
            }
            End::Node(n) if net.node_ok(n) => {
                if let Some((e, mid)) = net.anchor_of(n) {
                    let recs = net.edge_recs[e as usize].recs();
                    if recs.is_empty() {
                        return None;
                    }
                    let slot = self.pointer_slot(e, mid, pt).round().clamp(0.0, (recs.len() - 1) as f64) as usize;
                    return Some(TrackPick { piece: e, key: recs[slot].key, key2: None, chainage: mid });
                }
                let (nx, ny) = (net.node_x[n as usize], net.node_y[n as usize]);
                let (dx, dy) = (toward.0 - nx, toward.1 - ny);
                let has_dir = dx.hypot(dy) > 1e-6;
                let dir_to = dy.atan2(dx);
                let k = kk(net.frame().scaled(), ny);
                let p = &net.ports_at(n);
                let mut best: Option<(f64, bool, bool, u8, TrackPick)> = None;
                for (j, &c) in p.ends().iter().enumerate() {
                    if net.linked_onto(n, p, j).is_some() {
                        continue;
                    }
                    let (e, which) = (c >> 1, (c & 1) as usize);
                    let Some(h) = net.bearing_at(n, c) else { continue };
                    let across = !has_dir || (h - dir_to).cos() <= 0.0;
                    let ab = if which == 0 { h } else { h - PI };
                    let s_end = net.port_s(n, c);
                    let recs = net.edge_recs[e as usize].recs();
                    let n_tr = recs.len() as u8;
                    let host = net.host_at(n, e);
                    let mut on_piece: Vec<(f64, u8, f64, bool)> = recs
                        .iter()
                        .map(|rec| {
                            let off_m = net.place_seen(Some((n, c)), net.track_off_at(e, rec.key, s_end), true);
                            let off = off_m * k;
                            let (x, y) = (nx - off * ab.sin(), ny + off * ab.cos());
                            ((x - pt[0]).hypot(y - pt[1]), rec.key, off_m, matches!(rec.port_join(host, which), Join::Loose | Join::Link))
                        })
                        .collect();
                    on_piece.sort_by(|a, b| a.0.total_cmp(&b.0));
                    if let Some(&(d, key, off0, apart)) = on_piece.first() {
                        let key2 = on_piece.get(1).and_then(|&(d1, k1, off1, _)| {
                            let gap = (off0 - off1).abs() * k;
                            (gap > 1e-3 && (d1 - d).abs() < 0.5 * gap).then_some(k1)
                        });
                        let pk = TrackPick { piece: e, key, key2, chainage: s_end };
                        let better = match best {
                            None => true,
                            Some((bd, ba, bap, bn, _)) => {
                                if (d - bd).abs() > 1e-3 {
                                    d < bd
                                } else if across != ba {
                                    across
                                } else if apart != bap {
                                    apart
                                } else {
                                    n_tr > bn
                                }
                            }
                        };
                        if better {
                            best = Some((d, across, apart, n_tr, pk));
                        }
                    }
                }
                best.map(|b| b.4)
            }
            _ => None,
        }
    }
}
