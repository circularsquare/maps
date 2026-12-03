//! Route planning and layout for the drawing tool: `route_op`, end shifts, track-to-track linking,
//! bundle joining/widening and parting.

use super::bridges::{lift_end, ramp_tries, set_node_level, Ramp};
use super::draw::{
    back_on_bare, bare_end, branch_end, end_pick, end_widen,
    leave_away, leaving, link_pick, moved_left, on_ramp_end, on_track, route_min_radius,
    set_end_id, set_end_join, split_room, SingleTarget,
    BRANCH_CLEAR, PLAT_TURNOUT_CLEAR, STRAIGHT_ON_M,
};
use super::*;
use crate::track::compile::{WAY_AB, WAY_BA};
use crate::track::net::conns::{nearest_pairs, MeetEnd};

/// T-3969: a double-track parting at a bundle's end deferred from `bundle_ends` so `with_flyovers` can lay the
/// crossing track on a flyover first, falling back to `part_route` where there is no room.
pub(super) struct PendingSplit {
    pub node: u32,
    pub piece: u32,
    pub w: usize,
    pub places: Vec<(usize, f64)>,
    pub targets: Vec<u32>,
    pub runs: Vec<(usize, usize)>,
    pub base: Vec<(u32, u32)>,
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
    /// T-3027: its ramps aim for the target speed's length per level (`ramp_for`: 400 m at 320 on
    /// high-speed track), shorter where their legs have no room (`geom::Ramps`). Where a route with
    /// a level change is refused at that length (a platform, a crossing, no room for a bridge's
    /// ramps), it is tried again with 200 m ramps, then the kind's floor; a ramp over track is tried
    /// at every length before the route crosses flat. The last try's answer stands.
    pub(super) fn route_op(&mut self, ends: &[f64], pis: &[f64], tracks: u8, flying: bool) -> Result<(Op, Vec<Pi>, Vec<u32>, Vec<u32>), Issue> {
        if !self.w.net.move_plan.is_empty() {
            let mp = &self.w.net.move_plan;
            if ends.len() >= 10 {
                for end in [end_from(&ends[0..5]), end_from(&ends[5..10])] {
                    match end {
                        End::Node(n) if mp.touches_node(&self.w.net, n) => return Err(Issue::PendingMove),
                        End::Edge { e, .. } if mp.touches_edge(&self.w.net, e) => return Err(Issue::PendingMove),
                        _ => {}
                    }
                }
            }
            if self.route_beside.is_some_and(|eb| mp.touches_edge(&self.w.net, eb)) {
                return Err(Issue::PendingMove);
            }
        }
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
        for (k, &len) in tries.iter().enumerate() {
            self.route_ramp_m = len;
            self.ramp_last = k + 1 == tries.len();
            self.route_levels = false;
            let r = geom::with_ramps(Ramps::of(len, kind), || {
                let r = self.route_op_at(ends, pis, tracks, flying);
                // only a route with a level change is worth another try
                let ok = self.ramp_last || !self.route_levels || match &r {
                    Ok((op, ..)) => self.w.sketch(op.clone(), true).map(|inv| self.w.unsketch(inv)).is_ok(),
                    Err(_) => false,
                };
                (r, ok)
            });
            if r.1 {
                self.ramp_last = true;
                return r.0;
            }
            if let Ok((_, _, nn, ne)) = &r.0 {
                let (nn, ne) = (nn.clone(), ne.clone());
                self.release(&nn, &ne);
            }
        }
        unreachable!("ramp_tries is never empty")
    }

    /// `route_op` with the ramps the scope lays (`geom::with_ramps`).
    fn route_op_at(&mut self, ends: &[f64], pis: &[f64], tracks: u8, flying: bool) -> Result<(Op, Vec<Pi>, Vec<u32>, Vec<u32>), Issue> {
        self.route_legs.clear();
        self.route_flyover_edges.clear();
        self.flyover_fell_back = 0;
        self.route_flying = flying;
        (self.route_pieces, self.route_shift) = (vec![], 0.0);
        self.preview_dots.clear();
        let beside = self.route_beside;
        let first = self.route_op_plain(ends, pis, tracks);
        let viable = |s: &mut Self, r: &Result<(Op, Vec<Pi>, Vec<u32>, Vec<u32>), Issue>| match r {
            Ok((op, ..)) => s.w.sketch(op.clone(), true).map(|inv| s.w.unsketch(inv)).is_ok(),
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
        self.route_flying = false;
        if flying { self.with_flyovers(r, tracks) } else { Ok(r) }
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
        self.pending_splits.clear();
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
            let gap = self.beside_gap(eb, tracks);
            // T-1895: never across the track followed, lead-ins included (a start on that track
            // meets it there)
            let crossed = |s: &Self, run: &[u32], verts: &[Pi]| {
                let skip = 0.5 * gap * kk(scaled, verts[0].y);
                let on_run = run.iter().any(|&e| s.w.net.edge_ok(e) && s.w.net.project(e, verts[0].x, verts[0].y).1 < skip);
                run.iter().any(|&e| s.w.net.edge_ok(e) && beside::route_crosses(verts, s.w.net.edge_pieces(e), scaled, if on_run { 2.0 * skip } else { 0.0 }))
            };
            let mut followed = None;
            if let Some((b_ends, b_pis, on_line, run, along)) = self.beside_ends(ends, eb, gap) {
                // a start on the line leaves along it; one coming in keeps its lead-in
                self.beside_on = on_line;
                let r = self.route_op_ramped(&b_ends, &b_pis, tracks);
                self.beside_on = false;
                match &r {
                    Ok((_, verts, nn, ne)) if crossed(self, &run, verts) => {
                        let (nn, ne) = (nn.clone(), ne.clone());
                        self.release(&nn, &ne);
                    }
                    _ if tracks > 2 => return r,
                    _ => return r.map(|(op, verts, nn, ne)| (self.beside_bundle(op, &along), verts, nn, ne)),
                }
                followed = Some(run);
            }
            // no clean line beside the track (the concentric line crosses it, as on the inside of
            // a curve tighter than the spacing): the plain route, unless that crosses the track too
            let run = followed.or_else(|| self.beside_run(eb, eb, scaled).map(|r| r.1));
            let r = self.route_op_ramped(ends, pis, tracks);
            return match (&r, run) {
                (Ok((_, verts, nn, ne)), Some(run)) if crossed(self, &run, verts) => {
                    let (nn, ne) = (nn.clone(), ne.clone());
                    self.release(&nn, &ne);
                    Err(Issue::BesideNoRoom)
                }
                _ => r,
            };
        }
        self.route_op_ramped(ends, pis, tracks)
    }

    /// T-5121 Stage 3 / T-5260: step a full `n`-track bundle (`n >= 2`) from `(e, w)` across its endpoint node onto the
    /// unique continuing `n`-track piece of the same family (through plain joints, existing crossover nodes, and branch
    /// nodes where a single-track siding splits off, stopping at stations or multi-way junctions). Returns
    /// `(next_e, next_w, slot_map)` where `slot_map[s]` is the slot on `next_e` that slot `s` of `e` continues onto.
    fn bundle_step(net: &Network, e: u32, w: u32) -> Option<(u32, u32, Vec<usize>)> {
        if !net.edge_ok(e) {
            return None;
        }
        let n = net.edge_recs[e as usize].n() as usize;
        if n < 2 {
            return None;
        }
        let node = net.end_node(e, w);
        if !net.node_ok(node) || net.platform_len(node) > 0 {
            return None;
        }
        let fam = net.edge_kind[e as usize].spec().family;
        let mut target: Option<(u32, u32)> = None;
        let mut map = Vec::with_capacity(n);
        let mut seen = vec![false; n];
        let mut strict_ok = true;
        for s in 0..n {
            let Some((oe, ow, os)) = net.track_on_past_crossover(e, w as usize, s) else {
                strict_ok = false;
                break;
            };
            if oe == e || !net.edge_ok(oe) || net.edge_recs[oe as usize].n() as usize != n || net.edge_kind[oe as usize].spec().family != fam || os >= n || seen[os] {
                strict_ok = false;
                break;
            }
            match target {
                None => target = Some((oe, ow as u32)),
                Some((te, tw)) if te == oe && tw == ow as u32 => {}
                _ => {
                    strict_ok = false;
                    break;
                }
            }
            seen[os] = true;
            map.push(os);
        }
        if strict_ok {
            return target.map(|(oe, ow)| (oe, ow, map));
        }
        // Fallback when a 1-track branch shares a slot at `node`: accept the unique same-count, same-family piece on
        // the opposite side if every slot of `(e, w)` maps cleanly to a distinct slot on it.
        let p = &net.node_ports[node as usize];
        let j = p.find(e, w)?;
        let mut cand: Option<(u32, u32)> = None;
        for q in 0..p.n as usize {
            if p.side[q] == p.side[j] {
                continue;
            }
            let (oe, ow) = (p.end[q] >> 1, p.end[q] & 1);
            if oe == e || !net.edge_ok(oe) || net.edge_recs[oe as usize].n() as usize != n || net.edge_kind[oe as usize].spec().family != fam {
                continue;
            }
            if cand.is_some() {
                return None;
            }
            cand = Some((oe, ow));
        }
        let (oe, ow) = cand?;
        let mut map = Vec::with_capacity(n);
        let mut seen = vec![false; n];
        let recs = net.edge_recs[e as usize].recs();
        let target_end = oe << 1 | ow;
        for s in 0..n {
            let os = if recs[s].join[w as usize].is_link() {
                let mut found = None;
                for (o, slot) in net.linked_ends(e << 1 | w, s) {
                    if o == target_end {
                        if found.is_some() {
                            return None;
                        }
                        found = Some(slot);
                    }
                }
                found?
            } else if w != ow {
                s
            } else {
                n - 1 - s
            };
            if os >= n || seen[os] {
                return None;
            }
            seen[os] = true;
            map.push(os);
        }
        Some((oe, ow, map))
    }

    /// T-5260: chainage `SPLIT_ROOM` inward from end `w` (0 = a, 1 = b) of piece `e`, nudged past any piece boundary
    /// that `split_plan` would snap back into the forbidden `SPLIT_ROOM` margin.
    fn inward_split_s(net: &Network, e: u32, w: u32) -> Option<f64> {
        let len = net.edge_len[e as usize];
        if len <= 2.0 * SPLIT_ROOM {
            return None;
        }
        let mut s = if w == 0 { SPLIT_ROOM } else { len - SPLIT_ROOM };
        for p in net.edge_pieces(e) {
            for b in [p.s0, p.s0 + p.len] {
                if w == 0 && b < SPLIT_ROOM && (s - b).abs() < 2.0 {
                    s = s.max(b + 2.05);
                } else if w == 1 && b > len - SPLIT_ROOM && (s - b).abs() < 2.0 {
                    s = s.min(b - 2.05);
                }
            }
        }
        (s >= SPLIT_ROOM && s <= len - SPLIT_ROOM).then_some(s)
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
        let station_on = |end: End, e: u32| -> bool {
            let End::Node(n) = end else { return false };
            net.node_ok(n)
                && net.platform_len(n) > 0
                && (net.anchor_of(n).is_some_and(|(ae, _)| ae == e) || net.edge_a[e as usize] == n || net.edge_b[e as usize] == n)
        };
        let free_on_platform = |end: End, e: u32| -> bool {
            let End::Free { x, y, level } = end else { return false };
            let (sf, _) = net.project(e, x, y);
            let len = net.edge_len[e as usize];
            let sc = sf.clamp(0.0, len);
            if (geom::height_at(net.edge_vert(e), sc) - level.m()).abs() >= LEVEL_H - 1e-6 {
                return false;
            }
            if !super::crossovers::busy_spans(net, e, None, false).iter().any(|&(a, b)| sf >= a && sf <= b) {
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
            let (min_o, max_o) = offs.iter().copied().fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), o| (lo.min(o), hi.max(o)));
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
                for &c in net.node_ports[n as usize].ends() {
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

        let pick_on_edge = |k: usize, e: u32, x: f64, y: f64| -> (f64, Option<usize>) {
            let s_proj = net.project(e, x, y).0.clamp(0.0, net.edge_len[e as usize]);
            let recs = &net.edge_recs[e as usize];
            match self.pick_at[k] {
                Some(pk) if pk.piece == e => {
                    let s = if pk.chainage.is_finite() {
                        pk.chainage.clamp(0.0, net.edge_len[e as usize])
                    } else {
                        s_proj
                    };
                    (s, recs.slot_of(pk.key).map(|sl| sl as usize))
                }
                _ => (s_proj, None),
            }
        };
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
        let invert_map = |m: &[usize]| -> Vec<usize> {
            let mut inv = vec![0usize; m.len()];
            for (i, &j) in m.iter().enumerate() {
                inv[j] = i;
            }
            inv
        };

        // 2. Fast path: both clicks mid-piece on the exact same 2+ track piece (adjacent or non-adjacent).
        if let (End::Edge { e, x: xa, y: ya }, End::Edge { e: e2, x: xb, y: yb }) = (ea, eb) {
            if e == e2 && net.edge_ok(e) {
                let n = net.edge_recs[e as usize].n();
                let ((sa, from), (sb, to)) = (pick_on_edge(0, e, xa, ya), pick_on_edge(1, e, xb, yb));
                let (lo, hi) = (sa.min(sb), sa.max(sb));
                if let (Some(a), Some(b)) = (from, to) {
                    if n >= 2 && a != b {
                        let req = super::crossovers::ManualCrossoverReq {
                            segs: vec![super::crossovers::ChainSeg { edge: e, fwd: sa <= sb, s0: lo, s1: hi, slots: [a, b] }],
                            ends: [
                                super::crossovers::XoEnd::Split { edge: e, s: sa, slot: a },
                                super::crossovers::XoEnd::Split { edge: e, s: sb, slot: b },
                            ],
                        };
                        return Some(self.crossover_ops(&req));
                    }
                }
                if super::crossovers::busy_spans(net, e, None, false).iter().any(|&(a, b)| a < hi && lo < b) {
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

        // 3. General chain walk across plain joints and existing crossover nodes (multi-piece, node-end, scissors).
        const MAX_XO_HOPS: usize = 8;
        #[derive(Clone)]
        enum StartKind {
            Split { edge: u32, s: f64, slot: Option<usize> },
            Node { node: u32, outer_e: u32, outer_w: u32, host_to_outer: Vec<usize>, outer_to_host: Vec<usize>, slot: Option<usize> },
        }
        let mut starts: Vec<(u32, bool, f64, StartKind)> = vec![];
        match ea {
            End::Edge { e, x, y } if net.edge_ok(e) && net.edge_recs[e as usize].n() >= 2 => {
                let (sa, sl0) = pick_on_edge(0, e, x, y);
                let len = net.edge_len[e as usize];
                starts.push((e, true, len - sa, StartKind::Split { edge: e, s: sa, slot: sl0 }));
                starts.push((e, false, sa, StartKind::Split { edge: e, s: sa, slot: sl0 }));
            }
            End::Node(na) if net.node_ok(na) && net.platform_len(na) == 0 => {
                for &c in net.node_ports[na as usize].ends() {
                    let (e, w) = (c >> 1, c & 1);
                    if !net.edge_ok(e) || net.edge_recs[e as usize].n() < 2 {
                        continue;
                    }
                    if let Some((outer_e, outer_w, host_to_outer)) = Self::bundle_step(net, e, w) {
                        let outer_to_host = invert_map(&host_to_outer);
                        let sl0 = pick_on_node(0, e, outer_e, &outer_to_host);
                        starts.push((
                            e,
                            w == 0,
                            net.edge_len[e as usize],
                            StartKind::Node { node: na, outer_e, outer_w, host_to_outer, outer_to_host, slot: sl0 },
                        ));
                    } else if let Some(s_in) = Self::inward_split_s(net, e, w) {
                        let sl0 = pick_on_end_node(0, e, w);
                        let len = net.edge_len[e as usize];
                        let first_len = if w == 0 { len - s_in } else { s_in };
                        starts.push((e, w == 0, first_len, StartKind::Split { edge: e, s: s_in, slot: sl0 }));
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
                StartKind::Split { s, slot, .. } => {
                    let len = net.edge_len[start_e as usize];
                    if start_fwd { (*s, len, *slot) } else { (0.0, *s, *slot) }
                }
                StartKind::Node { slot, .. } => (0.0, net.edge_len[start_e as usize], *slot),
            };
            let mut segs = vec![super::crossovers::ChainSeg { edge: start_e, fwd: start_fwd, s0: first_s0, s1: first_s1, slots: [cur_slot0.unwrap_or(0), 0] }];
            let mut hop_maps: Vec<Vec<usize>> = vec![];
            let mut seen = vec![start_e];
            let mut cur_e = start_e;
            let mut cur_fwd = start_fwd;
            let mut acc_len = first_len;
            let mut hit_station = false;
            let mut station_hops = 0usize;

            for _ in 0..MAX_XO_HOPS {
                // Check if `cur_e` reaches `eb`.
                let mut reached: Option<(f64, Option<super::crossovers::XoEnd>, Option<usize>)> = None;
                match eb {
                    End::Edge { e: e_end, x, y } if cur_e == e_end => {
                        if hit_station {
                            station_err.get_or_insert(start_e);
                            break;
                        }
                        let (sb, sl1) = pick_on_edge(1, e_end, x, y);
                        let len = net.edge_len[e_end as usize];
                        let single_seg = segs.len() == 1;
                        let last_seg = segs.last_mut().unwrap();
                        let seg_len = if single_seg {
                            match &start_kind {
                                StartKind::Split { s: sa, .. } => {
                                    last_seg.fwd = *sa <= sb;
                                    last_seg.s0 = sa.min(sb);
                                    last_seg.s1 = sa.max(sb);
                                    (sb - *sa).abs()
                                }
                                StartKind::Node { .. } => {
                                    if cur_fwd {
                                        last_seg.s0 = 0.0;
                                        last_seg.s1 = sb;
                                        sb
                                    } else {
                                        last_seg.s0 = sb;
                                        last_seg.s1 = len;
                                        len - sb
                                    }
                                }
                            }
                        } else if cur_fwd {
                            last_seg.s0 = 0.0;
                            last_seg.s1 = sb;
                            acc_len - len + sb
                        } else {
                            last_seg.s0 = sb;
                            last_seg.s1 = len;
                            acc_len - sb
                        };
                        let end1 = sl1.map(|slot| super::crossovers::XoEnd::Split { edge: e_end, s: sb, slot });
                        reached = Some((seg_len, end1, sl1));
                    }
                    End::Node(nb) if net.end_node(cur_e, cur_fwd as u32) == nb => {
                        if hit_station || net.platform_len(nb) > 0 {
                            station_err.get_or_insert(start_e);
                            break;
                        }
                        if let Some((outer1, outer1_w, host_to_outer1)) = Self::bundle_step(net, cur_e, cur_fwd as u32) {
                            let outer1_to_host = invert_map(&host_to_outer1);
                            let sl1 = pick_on_node(1, cur_e, outer1, &outer1_to_host);
                            let end1 = sl1.map(|s1| super::crossovers::XoEnd::Node {
                                node: nb,
                                outer_edge: outer1,
                                outer_w: outer1_w,
                                outer_slot: host_to_outer1[s1],
                                slot_map: outer1_to_host,
                            });
                            reached = Some((acc_len, end1, sl1));
                        } else if let Some(s_in) = Self::inward_split_s(net, cur_e, cur_fwd as u32) {
                            let sl1 = pick_on_end_node(1, cur_e, cur_fwd as u32);
                            let len = net.edge_len[cur_e as usize];
                            let single_seg = segs.len() == 1;
                            let last_seg = segs.last_mut().unwrap();
                            let seg_len = if single_seg {
                                match &start_kind {
                                    StartKind::Split { s: sa, .. } => {
                                        last_seg.fwd = *sa <= s_in;
                                        last_seg.s0 = sa.min(s_in);
                                        last_seg.s1 = sa.max(s_in);
                                        (s_in - *sa).abs()
                                    }
                                    StartKind::Node { .. } => {
                                        if cur_fwd {
                                            last_seg.s0 = 0.0;
                                            last_seg.s1 = s_in;
                                            s_in
                                        } else {
                                            last_seg.s0 = s_in;
                                            last_seg.s1 = len;
                                            len - s_in
                                        }
                                    }
                                }
                            } else if cur_fwd {
                                last_seg.s0 = 0.0;
                                last_seg.s1 = s_in;
                                acc_len - len + s_in
                            } else {
                                last_seg.s0 = s_in;
                                last_seg.s1 = len;
                                acc_len - s_in
                            };
                            let end1 = sl1.map(|slot| super::crossovers::XoEnd::Split { edge: cur_e, s: s_in, slot });
                            reached = Some((seg_len, end1, sl1));
                        } else {
                            break;
                        }
                    }
                    _ => {}
                }
                if let Some((total_len, end1, slot1)) = reached {
                    let end0 = match &start_kind {
                        StartKind::Split { edge, s, slot } => slot.map(|sl| super::crossovers::XoEnd::Split { edge: *edge, s: *s, slot: sl }),
                        StartKind::Node { node, outer_e, outer_w, host_to_outer, outer_to_host, slot } => slot.map(|sl| super::crossovers::XoEnd::Node {
                            node: *node,
                            outer_edge: *outer_e,
                            outer_w: *outer_w,
                            outer_slot: host_to_outer[sl],
                            slot_map: outer_to_host.clone(),
                        }),
                    };
                    if best.as_ref().is_none_or(|b| total_len < b.total_len) {
                        best = Some(Candidate { total_len, segs, hop_maps, end0, end1, mapped_slot0: cur_slot0, slot1 });
                    }
                    break;
                }

                // Step to next piece across `exit_w`.
                let exit_w = cur_fwd as u32;
                if !hit_station {
                    if let Some((ne, nw, map)) = Self::bundle_step(net, cur_e, exit_w) {
                        if seen.contains(&ne) {
                            break;
                        }
                        seen.push(ne);
                        cur_slot0 = cur_slot0.map(|s| map[s]);
                        hop_maps.push(map);
                        let len = net.edge_len[ne as usize];
                        cur_e = ne;
                        cur_fwd = nw == 0;
                        acc_len += len;
                        segs.push(super::crossovers::ChainSeg { edge: ne, fwd: cur_fwd, s0: 0.0, s1: len, slots: [cur_slot0.unwrap_or(0), 0] });
                        continue;
                    }
                    if let Some((ne, nw)) = Self::station_step(net, cur_e, exit_w) {
                        if seen.contains(&ne) {
                            break;
                        }
                        seen.push(ne);
                        hit_station = true;
                        station_hops = 1;
                        let len = net.edge_len[ne as usize];
                        cur_e = ne;
                        cur_fwd = nw == 0;
                        acc_len += len;
                        continue;
                    }
                    break;
                } else {
                    if station_hops >= 2 {
                        break;
                    }
                    if let Some((ne, nw, _)) = Self::bundle_step(net, cur_e, exit_w) {
                        if seen.contains(&ne) {
                            break;
                        }
                        seen.push(ne);
                        station_hops += 1;
                        cur_e = ne;
                        cur_fwd = nw == 0;
                        continue;
                    }
                    break;
                }
            }
        }

        if let Some(mut cand) = best {
            if let (Some(a), Some(b), Some(end0), Some(end1)) = (cand.mapped_slot0, cand.slot1, cand.end0, cand.end1) {
                if a != b {
                    let mut s1 = b;
                    for i in (0..cand.segs.len()).rev() {
                        cand.segs[i].slots[1] = s1;
                        if i > 0 {
                            let inv = invert_map(&cand.hop_maps[i - 1]);
                            s1 = inv[s1];
                        }
                    }
                    let req = super::crossovers::ManualCrossoverReq { segs: cand.segs, ends: [end0, end1] };
                    return Some(self.crossover_ops(&req));
                }
                // Same track along the bundle: refuse if it overlaps a station platform or lies collinearly along the bundle.
                for seg in &cand.segs {
                    if super::crossovers::busy_spans(net, seg.edge, None, false).iter().any(|&(lo, hi)| lo < seg.s1 && seg.s0 < hi) {
                        return Some(Err(Issue::CrossoverOnPlatform { edge: seg.edge }));
                    }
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
    fn crossover_ops(&mut self, req: &super::crossovers::ManualCrossoverReq) -> Result<(Op, Vec<Pi>, Vec<u32>, Vec<u32>), Issue> {
        let plan = self.plan_manual_crossover(req)?;
        self.route_pieces = vec![plan.single];
        self.route_junctions = plan.ends.to_vec();
        self.route_end = plan.ends[1].0;
        self.route_arc.clear();
        self.route_bridged.clear();
        self.route_express.clear();
        self.bridge_refused = false;
        Ok((Op::Batch(plan.ops), plan.verts, plan.nodes, plan.edges))
    }

    /// T-5261: single track drawn with no corners from a 2+ track bundle end (e.g. an island station's other rail)
    /// to merge onto a single tail track leaving that node on another rail: laid as one smooth full-length S-curve
    /// (`is_full_s`) alongside the tail without moving or redrawing the existing tail track.
    fn drawn_tail_merge(&mut self, ends: &[f64], pis: &[f64], tracks: u8) -> Option<Result<(Op, Vec<Pi>, Vec<u32>, Vec<u32>), Issue>> {
        if tracks != 1 || !pis.is_empty() {
            return None;
        }
        let net = &self.w.net;
        let (ea0, eb0) = (end_from(&ends[0..5]), end_from(&ends[5..10]));
        if matches!(ea0, End::Free { .. }) || matches!(eb0, End::Free { .. }) {
            return None;
        }
        let end_pt = |end: End| -> Option<(f64, f64)> {
            match end {
                End::Free { x, y, .. } | End::Edge { x, y, .. } => Some((x, y)),
                End::Node(n) if net.node_ok(n) => Some((net.node_x[n as usize], net.node_y[n as usize])),
                End::Node(_) => None,
            }
        };
        let (pt_a, pt_b) = (end_pt(ea0)?, end_pt(eb0)?);
        let ea = branch_end(net, ea0, pt_b, self.pick_at[0], tracks).ok()?.0;
        let ea = split_room(net, back_on_bare(net, ea, pt_b), pt_b);
        let eb = branch_end(net, eb0, pt_a, self.pick_at[1], tracks).ok()?.0;
        let eb = split_room(net, back_on_bare(net, eb, pt_a), pt_a);
        let resolved_ends = [ea, eb];
        let want_fam = self.route_kind_of(1).spec().family;

        #[derive(Clone, Copy)]
        struct TailSeg {
            edge: u32,
            fwd: bool,
            s0: f64,
            s1: f64,
        }
        #[derive(Clone, Copy)]
        enum TailTarget {
            Split { edge: u32, s: f64 },
            Node { node: u32, after_edge: u32, after_w: usize },
        }
        struct TailPlan {
            bundle_k: usize,
            n_bundle: u32,
            e_host: u32,
            w_host: usize,
            slot_src: usize,
            segs: Vec<TailSeg>,
            target: TailTarget,
            off_src: f64,
            off_dst: f64,
        }

        const MAX_TAIL_HOPS: usize = 8;
        let mut found: Option<TailPlan> = None;

        'search: for bundle_k in 0..2 {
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
                        || net.is_crossover_single(e_tail_0)
                        || net.tail_merge_host_chain(e_tail_0).is_some()
                    {
                        continue;
                    }
                    // Walk 1-track tail chain from `(e_tail_0, w_tail_0)` toward `resolved_ends[tail_k]`.
                    let mut segs: Vec<TailSeg> = vec![];
                    let mut seen = vec![e_tail_0];
                    let mut cur_e = e_tail_0;
                    let mut cur_fwd = w_tail_0 == 0;
                    let mut target: Option<TailTarget> = None;
                    for _ in 0..MAX_TAIL_HOPS {
                        let len = net.edge_len[cur_e as usize];
                        match resolved_ends[tail_k] {
                            End::Edge { e: e_end, x, y } if cur_e == e_end => {
                                let s_end = net.project(e_end, x, y).0.clamp(0.0, len);
                                if s_end < SPLIT_ROOM || s_end > len - SPLIT_ROOM {
                                    return Some(Err(Issue::SplitPoint { edge: e_end }));
                                }
                                if geom::on_ramp(net.edge_vert(e_end), s_end - 1.0, s_end + 1.0) {
                                    return Some(Err(Issue::SplitRamp { edge: e_end }));
                                }
                                let (s0, s1) = if cur_fwd { (0.0, s_end) } else { (s_end, len) };
                                segs.push(TailSeg { edge: cur_e, fwd: cur_fwd, s0, s1 });
                                target = Some(TailTarget::Split { edge: e_end, s: s_end });
                                break;
                            }
                            End::Node(n_end) if net.end_node(cur_e, cur_fwd as u32) == n_end => {
                                if !net.node_ok(n_end) || net.platform_len(n_end) > 0 {
                                    break;
                                }
                                let pn = &net.node_ports[n_end as usize];
                                let Some(in_q) = pn.find(cur_e, cur_fwd as u32) else { break };
                                let after = (0..pn.n as usize)
                                    .filter(|&q| pn.side[q] != pn.side[in_q])
                                    .map(|q| (pn.end[q] >> 1, (pn.end[q] & 1) as usize))
                                    .find(|&(ne, _)| ne != cur_e && net.edge_ok(ne) && net.edge_recs[ne as usize].n() == 1);
                                let Some((after_edge, after_w)) = after else { break };
                                segs.push(TailSeg { edge: cur_e, fwd: cur_fwd, s0: 0.0, s1: len });
                                target = Some(TailTarget::Node { node: n_end, after_edge, after_w });
                                break;
                            }
                            _ => {}
                        }
                        segs.push(TailSeg { edge: cur_e, fwd: cur_fwd, s0: 0.0, s1: len });
                        let next_n = net.end_node(cur_e, cur_fwd as u32);
                        if !net.node_ok(next_n) || net.platform_len(next_n) > 0 {
                            break;
                        }
                        let pn = &net.node_ports[next_n as usize];
                        if pn.n != 2 || pn.side[0] == pn.side[1] {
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
                        if super::crossovers::busy_spans(net, seg.edge, None, false).iter().any(|&(lo, hi)| lo < seg.s1 && seg.s0 < hi) {
                            return Some(Err(Issue::CrossoverOnPlatform { edge: seg.edge }));
                        }
                    }
                    // Determine picked slot on `e_host` at `n_bundle`.
                    let picked_slot = self.pick_at[bundle_k].and_then(|pk| {
                        if pk.piece == e_host {
                            net.edge_recs[e_host as usize].slot_of(pk.key).map(|s| s as usize)
                        } else {
                            Self::carry_pick_across(net, pk, e_host, n_bundle)
                        }
                    });
                    let tail_host_slot = net
                        .linked_ends(e_tail_0 << 1 | w_tail_0 as u32, 0)
                        .into_iter()
                        .find_map(|(o, sl)| ((o >> 1) == e_host && (o & 1) as usize == w_host).then_some(sl));
                    let slot_src = match picked_slot {
                        Some(s) => s,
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
                    let s_host = if w_host == 0 { 0.0 } else { net.edge_len[e_host as usize] };
                    let key_src = net.edge_recs[e_host as usize].recs()[slot_src].key;
                    let raw_src = net.track_off_at(e_host, key_src, s_host);
                    let off_src = if w_host == 1 { raw_src } else { -raw_src };
                    let last = segs.last().unwrap();
                    let s_dst = if last.fwd { last.s1 } else { last.s0 };
                    let key_dst = net.edge_recs[last.edge as usize].recs()[0].key;
                    let raw_dst = net.track_off_at(last.edge, key_dst, s_dst);
                    let off_dst = if last.fwd { raw_dst } else { -raw_dst };
                    if (off_dst - off_src).abs() <= 0.5 {
                        continue;
                    }
                    found = Some(TailPlan { bundle_k, n_bundle, e_host, w_host, slot_src, segs, target, off_src, off_dst });
                    break 'search;
                }
            }
        }
        let plan = found?;
        let net = &self.w.net;
        let d = (plan.off_dst - plan.off_src).abs();
        let total_len: f64 = plan.segs.iter().map(|s| s.s1 - s.s0).sum();
        let r_min = plan
            .segs
            .iter()
            .map(|s| net.edge_kind[s.edge as usize].spec().min_radius)
            .fold(self.route_kind_of(1).spec().min_radius, f64::max);
        let least = super::crossovers::min_radius_s_len(d, r_min);
        if total_len < least - 1e-6 {
            return Some(Err(Issue::NoRoomForCrossover { edge: plan.segs[0].edge }));
        }

        // Allocate split (if mid-piece) and new single edge.
        let mut nodes: Vec<u32> = vec![];
        let mut edges: Vec<u32> = vec![];
        let mut splits: Vec<Op> = vec![];
        let last_seg = *plan.segs.last().unwrap();
        let (n_merge, tail_top, tail_after) = match plan.target {
            TailTarget::Split { edge, s } => {
                let n_new = self.w.net.alloc_node();
                let e_new = self.w.net.alloc_edge();
                nodes.push(n_new);
                edges.push(e_new);
                splits.push(Op::Split { edge, s, node: n_new, new_edge: e_new });
                if last_seg.fwd {
                    (n_new, (edge, 1usize), (e_new, 0usize))
                } else {
                    (n_new, (e_new, 0usize), (edge, 1usize))
                }
            }
            TailTarget::Node { node, after_edge, after_w } => {
                (node, (last_seg.edge, if last_seg.fwd { 1 } else { 0 }), (after_edge, after_w))
            }
        };
        let single = self.w.net.alloc_edge();
        edges.push(single);

        // Sketch split (if any) to read post-split geometry, edges, and node connections.
        let inv = if splits.is_empty() {
            None
        } else {
            match self.w.sketch(Op::Batch(splits.clone()), false) {
                Ok(inv) => Some(inv),
                Err(_) => {
                    self.release(&nodes, &edges);
                    return Some(Err(Issue::SplitPoint { edge: plan.segs[0].edge }));
                }
            }
        };
        let mut host_chain: Vec<(u32, bool)> = plan.segs.iter().map(|s| (s.edge, s.fwd)).collect();
        host_chain.last_mut().unwrap().0 = tail_top.0;

        let mut next_id = self.w.net.next_end;
        let single_id = next_id;
        next_id += 2;
        let read = {
            let net = &self.w.net;
            let mut emap: std::collections::BTreeMap<u32, (EdgeData, bool)> = std::collections::BTreeMap::new();
            let mut need: Vec<u32> = vec![plan.e_host, tail_top.0, tail_after.0];
            need.extend(host_chain.iter().map(|&(e, _)| e));
            let cv_bundle = net.convert_node(plan.n_bundle, &mut next_id);
            let cv_merge = if matches!(plan.target, TailTarget::Node { .. }) {
                net.convert_node(n_merge, &mut next_id)
            } else {
                None
            };
            if let Some(cv) = &cv_bundle {
                need.extend(cv.edges.iter().map(|&(e, _)| e));
            }
            if let Some(cv) = &cv_merge {
                need.extend(cv.edges.iter().map(|&(e, _)| e));
            }
            need.sort_unstable();
            need.dedup();
            let mut ok = true;
            for q in need {
                match net.edge_data(q) {
                    Some(d) => {
                        emap.insert(q, (d, false));
                    }
                    None => ok = false,
                }
            }
            if let (true, Some(mb), Some(mm)) = (ok, net.node_data(plan.n_bundle), net.node_data(n_merge)) {
                let mut parts: Vec<(Vec<Pi>, Vec<f64>)> = host_chain
                    .iter()
                    .map(|&(e, fwd)| {
                        let mut v = vertices_of(net, &emap[&e].0, &[]);
                        let mut r = net.fit(&v).radius;
                        if !fwd {
                            v.reverse();
                            r.reverse();
                        }
                        (v, r)
                    })
                    .collect();
                if plan.bundle_k == 1 {
                    parts.reverse();
                    for (v, r) in &mut parts {
                        v.reverse();
                        r.reverse();
                    }
                }
                let single_verts = Self::concat_part_pis(net, parts);
                let single_fit = net.fit(&single_verts);
                let first_d = &emap[&host_chain[0].0].0;
                let single_kind = if host_chain.iter().all(|&(e, _)| emap[&e].0.kind == first_d.kind) {
                    first_d.kind
                } else {
                    self.route_kind_of(1)
                };
                let ramp = first_d.ramp;
                let conns_bundle = cv_bundle.as_ref().map_or_else(|| net.conns_at(plan.n_bundle).to_vec(), |cv| cv.conns.clone());
                let conns_merge = cv_merge.as_ref().map_or_else(
                    || if matches!(plan.target, TailTarget::Node { .. }) { net.conns_at(n_merge).to_vec() } else { vec![] },
                    |cv| cv.conns.clone(),
                );
                Some((emap, cv_bundle, cv_merge, mb, mm, conns_bundle, conns_merge, single_verts, single_fit, single_kind, ramp))
            } else {
                None
            }
        };
        if let Some(inv) = inv {
            self.w.unsketch(inv);
        }
        let Some((mut emap, cv_bundle, cv_merge, mb, mm, mut conns_bundle, mut conns_merge, single_verts, single_fit, single_kind, ramp)) = read else {
            self.release(&nodes, &edges);
            return Some(Err(Issue::SplitPoint { edge: plan.segs[0].edge }));
        };

        // Apply any converted end ids onto existing edges without changing their join, off, or geometry.
        for cv in [cv_bundle, cv_merge].into_iter().flatten() {
            for (pe, t) in cv.edges {
                if let Some((d, dirty)) = emap.get_mut(&pe) {
                    for (s, rec) in t.recs().iter().enumerate() {
                        for w in 0..2 {
                            if rec.end[w] != 0 && d.tracks.recs()[s].end[w] == 0 {
                                d.tracks.recs_mut()[s].end[w] = rec.end[w];
                                *dirty = true;
                            }
                        }
                    }
                }
            }
        }
        let ensure_id = |emap: &mut std::collections::BTreeMap<u32, (EdgeData, bool)>, next: &mut u32, e: u32, slot: usize, w: usize| -> u32 {
            let (d, dirty) = emap.get_mut(&e).unwrap();
            let rec = &mut d.tracks.recs_mut()[slot];
            if rec.end[w] == 0 {
                rec.end[w] = *next;
                *next += 1;
                *dirty = true;
            }
            rec.end[w]
        };

        let (id_bundle, id_merge) = if plan.bundle_k == 0 { (single_id, single_id + 1) } else { (single_id + 1, single_id) };
        let host_id = ensure_id(&mut emap, &mut next_id, plan.e_host, plan.slot_src, plan.w_host);
        if let Some((d, dirty)) = emap.get_mut(&plan.e_host) {
            if d.tracks.recs()[plan.slot_src].join[plan.w_host] == Join::Loose {
                d.tracks.recs_mut()[plan.slot_src].join[plan.w_host] = Join::Auto;
                *dirty = true;
            }
        }
        conns_bundle.push((id_bundle.min(host_id), id_bundle.max(host_id)));

        let after_id = ensure_id(&mut emap, &mut next_id, tail_after.0, 0, tail_after.1);
        if matches!(plan.target, TailTarget::Split { .. }) {
            let top_id = ensure_id(&mut emap, &mut next_id, tail_top.0, 0, tail_top.1);
            conns_merge.push((top_id.min(after_id), top_id.max(after_id)));
        }
        conns_merge.push((id_merge.min(after_id), id_merge.max(after_id)));

        let (n_a, n_b, ma, mb_end, off_a, off_b) = if plan.bundle_k == 0 {
            (plan.n_bundle, n_merge, mb, mm, plan.off_src, plan.off_dst)
        } else {
            (n_merge, plan.n_bundle, mm, mb, -plan.off_dst, -plan.off_src)
        };
        let pis_out = single_verts[1..single_verts.len() - 1].to_vec();
        let data = super::crossovers::crossover_single_data(n_a, n_b, pis_out, single_id, off_a, off_b, 0, false, single_kind, ramp);
        let verts = self.crossover_s_along(&single_fit.pieces, single_fit.len, [ma.level, mb_end.level], [off_a, off_b]);

        let mut ops = splits;
        for (id, (d, dirty)) in emap {
            if dirty {
                ops.push(Op::Edge { id, data: Some(d) });
            }
        }
        ops.push(Op::Edge { id: single, data: Some(data) });
        ops.push(Op::Conns { node: plan.n_bundle, conns: conns_bundle });
        ops.push(Op::Conns { node: n_merge, conns: conns_merge });

        self.route_pieces = vec![single];
        self.route_junctions = vec![(n_a, [ma.x, ma.y]), (n_b, [mb_end.x, mb_end.y])];
        self.route_end = n_b;
        self.route_tracks = 1;
        self.route_arc.clear();
        self.route_bridged.clear();
        self.route_express.clear();
        self.bridge_refused = false;
        self.preview_dots.clear();
        Some(Ok((Op::Batch(ops), verts, nodes, edges)))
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
                    if !self.ramp_failed {
                        if let Ok(inv) = self.w.sketch(op.clone(), true) {
                            self.w.unsketch(inv);
                            self.ramp_try = Ramp::Flat;
                            return r;
                        }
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
        let mut pis = pis_from(pis);
        let scaled = self.w.net.frame().scaled();
        let (a, b) = (end_from(&ends[0..5]), end_from(&ends[5..10]));
        let lift = [matches!(a, End::Free { .. }), matches!(b, End::Free { .. })];
        let mut new_nodes = vec![];
        let mut new_edges = vec![];
        let net = &self.w.net;
        let station = |end: End| matches!(end, End::Node(n) if net.node_ok(n) && net.platform_len(n) > 0);
        let mut at_station = [station(a), station(b)];
        let b_at = match b {
            End::Free { x, y, .. } | End::Edge { x, y, .. } => (x, y),
            End::Node(n) if net.node_ok(n) => (net.node_x[n as usize], net.node_y[n as usize]),
            End::Node(_) => (0.0, 0.0),
        };
        let toward_a = pis.first().map_or(b_at, |p| (p.x, p.y));
        let pick0 = self.pick_at[0];
        let pick1 = self.pick_at[1];
        let (a, from_a) = branch_end(net, a, toward_a, pick0, tracks)?;
        let a = split_room(net, a, toward_a);
        on_ramp_end(net, a)?;
        // Both ends on one edge: the second split must name the half it falls in.
        let first_split = if let End::Edge { e, x, y } = a { Some((e, self.w.net.project(e, x, y).0)) } else { None };
        let mut ra = self.resolve(a, None, &mut new_nodes, &mut new_edges)?;
        leave_away(&mut ra, from_a);
        let toward_b = pis.last().map_or((ra.x, ra.y), |p| (p.x, p.y));
        let (b, from_b) = match branch_end(&self.w.net, b, toward_b, pick1, tracks) {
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
        let mut rb = self.resolve(b, first_split, &mut new_nodes, &mut new_edges)?;
        leave_away(&mut rb, from_b);
        if ra.node == rb.node {
            self.release(&new_nodes, &new_edges);
            return Err(Issue::EdgeLoop { edge: u32::MAX });
        }
        self.route_arc.clear();
        self.route_bridged.clear();
        self.bridge_refused = false;
        self.bridge_short = Issue::BridgeNoRoom;
        // T-418: ending on open ground, the segment is one arc through the end; ending on track it
        // must join that like a turnout, so it keeps the usual shape
        // T-4776 (T-4758 stage F): the 4 button lays one piece of 4 tracks; from or to a loose end of an old two-pair quad
        // (`bundle_end_beside` finds the other pair's end beside it) it lays two pairs as before, so both carry on
        let quad = tracks == 4 && (self.two_pair_quads() || [ra.node, rb.node].into_iter().any(|n| bundle_end_beside(&self.w.net, n).is_some()));
        // T-3121: a target speed under the kind's smallest curve's lays out that curve; T-4776: on a piece of 3 or more
        // tracks, its inner track's (`tight_for`'s rule)
        let r_min = route_min_radius(self.route_kind_of(tracks), if quad { 2 } else { tracks }, self.route_pitch);
        let cap = self.route_cap.max(r_min);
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
        // T-2997: a street tram route from or to track turns onto the street at the kind's
        // smallest radius, its street corners within reach of that curve dropped
        let tram_leads = if self.route_kind.spec().family != 0 && !pis.is_empty() && !self.beside_on && !through {
            let (p, la, lb) = tram_ends(&ra, &rb, pis.clone(), scaled, self.route_kind.spec().min_radius, cap);
            pis = p;
            Some((la, lb))
        } else {
            None
        };
        // T-4727, T-5091, T-5400: resolve exact per-end target rail offsets before laying the route. When only one end
        // is anchored or both ends share the same midpoint, shift the whole route onto that line; when anchored ends
        // disagree, keep the centreline between the nodes and pin per-end `TrackEase`s so both ends stay exact without
        // moving any existing rail.
        let (end_targets, mut shift) = if !quad && !self.beside_on && tram_leads.is_none() {
            self.route_end_targets(&ra, &rb, &pis, lift, tracks)
        } else {
            ([None, None], 0.0)
        };
        self.route_shift = shift;
        let outer_m = outer_offset_at(if quad { 2 } else { tracks } as usize, self.route_pitch);
        let r_min = r_min.max(self.route_kind_of(tracks).spec().min_radius + if outer_m > TRACK_PITCH_M / 2.0 + 1e-6 { outer_m } else { 0.0 });
        let cap = self.route_cap.max(r_min);
        let lay_verts = |ra: &Resolved, rb: &Resolved, shift: f64, route_arc: &mut Vec<f64>| -> Result<(Vec<Pi>, usize, Resolved, Resolved, Option<Pi>, Option<Pi>), Issue> {
            route_arc.clear();
            let cap = if shift != 0.0 { cap.max(r_min + shift.abs()) } else { cap };
            let sa = on_track(ra, shift, pis.first().map_or((rb.x, rb.y), |p| (p.x, p.y)), scaled);
            let sb = on_track(rb, -shift, pis.last().map_or((ra.x, ra.y), |p| (p.x, p.y)), scaled);
            let mut verts: Vec<Pi> = vec![Pi::new(sa.x, sa.y, 0.0, sa.level)];
            let next_a = pis.first().map_or((sb.x, sb.y), |p| (p.x, p.y));
            let beside_on = self.beside_on;
            let plain = |r: &Resolved, toward| lead_in(r, toward, scaled, cap).filter(|_| !beside_on);
            let (lead_a, lead_b) = tram_leads.unwrap_or_else(|| end_leads(|t| plain(&sa, t), |t| plain(&sb, t), (sa.x, sa.y), (sb.x, sb.y), &pis));
            let tangent = through && rb.dirs.is_empty() && (!quad || beside_a.is_some()) && !self.beside_on;
            let mut has_lead_a = false;
            if let (true, Some(dir)) = (tangent, nearer_dir(&sa, next_a)) {
                let (pi, circle) = tangent_arc(sa.x, sa.y, sa.level, sb.level, dir, next_a, scaled, cap);
                if let Some(c) = circle {
                    *route_arc = c.to_vec();
                }
                match pi {
                    Ok(p) => verts.extend(p),
                    Err(()) => return Err(Issue::Geom { edge: u32::MAX, issue: GeomIssue::Reversal(1) }),
                }
            } else if let Some(p) = lead_a {
                verts.push(p);
                has_lead_a = true;
            }
            let first_click = verts.len();
            verts.extend_from_slice(&pis);
            let has_lead_b = lead_b.is_some();
            if let Some(p) = lead_b {
                verts.push(p);
            }
            verts.push(Pi::new(sb.x, sb.y, 0.0, sb.level));
            tighten_leads(&mut verts, has_lead_a, has_lead_b, cap, scaled);
            // T-817: the corners made here; T-3121: under 160 the clicked ones too, so every curve follows the
            // target; T-3421: and over 160, so a clicked corner keeps the target's speed
            let made: Vec<usize> = (1..verts.len() - 1).collect();
            design_radii(&mut verts, &made, cap, scaled);
            Ok((verts, first_click, sa, sb, lead_a, lead_b))
        };
        let (mut verts, mut first_click, sa, sb, lead_a, lead_b) = match lay_verts(&ra, &rb, shift, &mut self.route_arc) {
            Ok(v) => v,
            Err(e) => {
                self.release(&new_nodes, &new_edges);
                return Err(e);
            }
        };
        // (the route as laid on its track, which each end's join and pick below read, as `route_end_targets` did)
        let mut laid = None;
        if shift != 0.0 {
            let moved_raw = moved_left(&verts, -shift, scaled);
            let moved_ok = moved_raw.as_ref().and_then(|moved| {
                let last = moved.len() - 1;
                // Reject if forcing a fixed end back onto its node would jump sideways or collapse its lead-in leg.
                let bad_a = !lift[0]
                    && ((moved[0].x - ra.x).hypot(moved[0].y - ra.y) > 0.05
                        || (lead_a.is_some()
                            && sa.dirs.first().is_some_and(|&d| (moved[1].x - ra.x) * d.cos() + (moved[1].y - ra.y) * d.sin() < 0.5)));
                let bad_b = !lift[1]
                    && ((moved[last].x - rb.x).hypot(moved[last].y - rb.y) > 0.05
                        || (lead_b.is_some()
                            && sb.dirs.first().is_some_and(|&d| (moved[last - 1].x - rb.x) * d.cos() + (moved[last - 1].y - rb.y) * d.sin() < 0.5)));
                (!bad_a && !bad_b).then(|| moved.clone())
            });
            if let Some(mut moved) = moved_ok {
                let last = moved.len() - 1;
                for (r, i, free) in [(&mut ra, 0, lift[0]), (&mut rb, last, lift[1])] {
                    if free {
                        // (an end on open ground moves with the centre line, so the track ends where it was clicked)
                        (r.x, r.y) = (moved[i].x, moved[i].y);
                        for o in r.ops.iter_mut() {
                            if let Op::Node { id, data: Some(d) } = o {
                                if *id == r.node {
                                    (d.x, d.y) = (r.x, r.y);
                                }
                            }
                        }
                    } else {
                        (moved[i].x, moved[i].y) = (r.x, r.y);
                    }
                }
                laid = Some(std::mem::replace(&mut verts, moved));
            } else if !lift[0] && !lift[1] && pis.is_empty() && tram_leads.is_none() {
                // Re-lay directly between the pinned end nodes so forcing moved[i] = r cannot kink a lead-in.
                let pa = Resolved { dirs: sa.dirs.clone(), ..ra.clone() };
                let pb = Resolved { dirs: sb.dirs.clone(), ..rb.clone() };
                let cap_s = cap.max(r_min + shift.abs());
                let beside_on = self.beside_on;
                let plain = |r: &Resolved, toward| lead_in(r, toward, scaled, cap_s).filter(|_| !beside_on);
                let (la, lb) = end_leads(|t| plain(&pa, t), |t| plain(&pb, t), (pa.x, pa.y), (pb.x, pb.y), &[]);
                let mut direct = vec![Pi::new(ra.x, ra.y, 0.0, ra.level)];
                if let Some(p) = la {
                    direct.push(p);
                }
                first_click = direct.len();
                if let Some(p) = lb {
                    direct.push(p);
                }
                direct.push(Pi::new(rb.x, rb.y, 0.0, rb.level));
                tighten_leads(&mut direct, la.is_some(), lb.is_some(), cap_s, scaled);
                let made: Vec<usize> = (1..direct.len() - 1).collect();
                design_radii(&mut direct, &made, cap_s, scaled);
                laid = Some(std::mem::replace(&mut verts, direct));
            } else if moved_raw.is_some() {
                // T-5400: shifting the polyline by `-shift` collapsed an anchored lead-in; fall back to `shift = 0`
                // on the unshifted centreline and let per-end `TrackEase` anchor the clicked rail(s) cleanly.
                shift = 0.0;
                self.route_shift = 0.0;
                match lay_verts(&ra, &rb, 0.0, &mut self.route_arc) {
                    Ok((v, fc, ..)) => {
                        verts = v;
                        first_click = fc;
                    }
                    Err(e) => {
                        self.release(&new_nodes, &new_edges);
                        return Err(e);
                    }
                }
            } else {
                self.release(&new_nodes, &new_edges);
                return Err(Issue::Geom { edge: u32::MAX, issue: GeomIssue::Reversal(1) });
            }
        }
        let mut ops = ra.ops.clone();
        ops.extend(rb.ops.clone());
        // Quad track (T-255): the drawn pair, and an express pair beside it from end to end.
        // High-speed quad is two high-speed doubles (T-3126); single track is never high-speed.
        let kind = self.route_kind_of(tracks);
        let tracks = if quad { 2 } else { tracks };
        self.route_tracks = tracks;
        // One piece of track per corner clicked (T-244), joined at plain nodes, the shape unchanged.
        // T-656: ground level over water is a bridge, raised over the water with ramps on land.
        // Clicked corners at ground level too (T-667, the real-network snap's routes, T-727): the
        // corners the bridge adds are cut into pieces like the clicked ones.
        let mut bridged = self.shaped(&verts, lift);
        // T-2414: no room for a ramp between a dead end of blueprint track and the water: that end
        // goes a level up, its track ramping up to it, and the bridge starts there. One end, then
        // the other, then both.
        if self.bridge_refused && !quad {
            let raise = [existing[0].then(|| self.raise_end(ra.node)).flatten(), existing[1].then(|| self.raise_end(rb.node)).flatten()];
            for which in [[true, false], [false, true], [true, true]] {
                if (0..2).any(|k| which[k] && raise[k].is_none()) {
                    continue;
                }
                let mut up = verts.clone();
                let last = up.len() - 1;
                for (k, i) in [(0, 0), (1, last)] {
                    if which[k] {
                        up[i].level = up[i].level.up(1);
                    }
                }
                self.bridge_refused = false;
                let b = self.shaped(&up, lift);
                if !self.bridge_refused && b.is_some() {
                    for (k, r) in [(0, &mut ra), (1, &mut rb)] {
                        if let (true, Some(o)) = (which[k], &raise[k]) {
                            ops.extend(o.iter().cloned());
                            r.level = r.level.up(1);
                        }
                    }
                    (verts, bridged) = (up, b);
                    break;
                }
                self.bridge_refused = true;
            }
        }
        if self.bridge_refused {
            self.bridge_short = self.short_end(&verts, [&ra, &rb], lift, at_station);
        }
        if let Some(b) = &bridged {
            lift_end(&mut ops, &mut ra, b[0].level);
            lift_end(&mut ops, &mut rb, b[b.len() - 1].level);
        }
        let cut =|b: &Option<Vec<Pi>>, n: usize, clicks: usize| match b {
            Some(b) if clicks > 0 => (clicks + b.len()).saturating_sub(n),
            _ => clicks,
        };
        let (shape, clicks) = (bridged.as_deref().unwrap_or(&verts), cut(&bridged, verts.len(), pis.len()));
        // T-3027: a route whose ramps a shorter length might fit (`route_op`)
        self.route_levels |= self.bridge_refused || shape.iter().any(|p| p.level != shape[0].level);
        // T-4776, T-4865: no curve of a piece wider than a standard double puts its inner track under the kind's least radius
        if outer_m > TRACK_PITCH_M / 2.0 + 1e-6 {
            if let Some(j) = geom::fit_min(shape, scaled, R_CAP, r_min).issues.iter().find_map(|g| if let GeomIssue::RadiusTooSmall(j) = g { Some(*j) } else { None }) {
                self.release(&new_nodes, &new_edges);
                return Err(Issue::Geom { edge: u32::MAX, issue: GeomIssue::RadiusTooSmall(j) });
            }
        }
        // T-2927: street tram track's curves that leave the street are tram track
        let pieces = if kind == TrackKind::StreetTram {
            street_over_water(&self.w.net, street_pieces(shape, first_click, clicks, scaled, &self.route_street))
        } else {
            stroke_pieces(shape, first_click, clicks, scaled, r_min).into_iter().map(|p| (p, kind)).collect()
        };
        let first_piece = new_edges.len();
        self.push_pieces(&pieces, ra.node, rb.node, tracks, &mut ops, &mut new_nodes, &mut new_edges);
        self.route_pieces = new_edges[first_piece..].to_vec();
        let cm = (shift * 100.0).round() as i16;
        if cm != 0 {
            for o in ops.iter_mut() {
                if let Op::Edge { id, data: Some(d) } = o {
                    if self.route_pieces.contains(id) {
                        let recs = d.tracks.recs_mut();
                        let n = recs.len();
                        let half = (n as f64 - 1.0) / 2.0;
                        for (slot, t) in recs.iter_mut().enumerate() {
                            let def = ((half - slot as f64) * TRACK_PITCH_M * 100.0).round() as i16;
                            let off = t.off.unwrap_or(def).saturating_add(cm);
                            t.off = (n >= 2 || off != 0).then_some(off);
                        }
                    }
                }
            }
        }
        // T-5400 / T-5401: pin per-end `TrackEase`s directly on the new route's end piece(s) for ALL track counts
        // (`tracks >= 1`) whenever an anchored end's target rail offset differs from the new piece's base offset.
        // This guarantees both ends anchor on their exact clicked/target rails in preview and built track while
        // keeping every existing rail immutable.
        if !quad && !self.route_pieces.is_empty() {
            let k_tr = tracks as usize;
            let mut piece_lens: [f64; 2] = [0.0; 2];
            for end_idx in 0..2 {
                let Some(target) = &end_targets[end_idx] else { continue };
                if target.len() != k_tr {
                    continue;
                }
                let p_idx = if end_idx == 0 { 0 } else { pieces.len() - 1 };
                let e_new = self.route_pieces[p_idx];
                let pv = &pieces[p_idx].0;
                if pv.len() < 2 {
                    continue;
                }
                let piece_len = self.w.net.fit(pv).len;
                if piece_len <= 1e-6 {
                    continue;
                }
                piece_lens[end_idx] = piece_len;
                if let Some(Op::Edge { data: Some(d), .. }) = ops.iter_mut().find(|o| matches!(o, Op::Edge { id, data: Some(_) } if *id == e_new)) {
                    let rlen = if k_tr == 1 {
                        crate::track::params::EASE_M.min(piece_len)
                    } else {
                        crate::track::params::TAPER_M.min(piece_len / 2.0)
                    };
                    let mut cur = d.tracks.eases().to_vec();
                    let mut changed = false;
                    for slot in 0..k_tr {
                        let own = d.tracks.slot_off_m(slot);
                        let delta = target[slot] - own;
                        if delta.abs() <= 1e-3 {
                            continue;
                        }
                        let key = d.tracks.recs()[slot].key;
                        changed = true;
                        let pos = if end_idx == 0 { 0.0 } else { piece_len };
                        if let Some(te) = cur.iter_mut().find(|te| te.key == key) {
                            let (mut dm, mut pm, mut lm) = (te.d_m(), te.pos_m(), te.len_m());
                            dm[end_idx] = delta;
                            pm[end_idx] = pos;
                            lm[end_idx] = rlen;
                            *te = crate::track::tracks::TrackEase::from_m(key, dm, pm, lm);
                        } else {
                            let (mut dm, mut pm, mut lm) = ([0.0; 2], [0.0, piece_len], [0.0; 2]);
                            dm[end_idx] = delta;
                            pm[end_idx] = pos;
                            lm[end_idx] = rlen;
                            cur.push(crate::track::tracks::TrackEase::from_m(key, dm, pm, lm));
                        }
                    }
                    if changed {
                        d.tracks.set_eases(cur);
                    }
                }
            }
            // Short single-track piece easing across its own centreline (`is_full_s`): use one monotonic full-length S.
            if k_tr == 1 && pieces.len() == 1 && piece_lens[0] > 1e-6 && piece_lens[0] <= 2.0 * crate::track::params::EASE_M {
                let e_new = self.route_pieces[0];
                if let Some(Op::Edge { data: Some(d), .. }) = ops.iter_mut().find(|o| matches!(o, Op::Edge { id, data: Some(_) } if *id == e_new)) {
                    let mut cur = d.tracks.eases().to_vec();
                    let mut changed = false;
                    for te in &mut cur {
                        let (dm, pm, _) = (te.d_m(), te.pos_m(), te.len_m());
                        if dm[0] * dm[1] < -1e-6 {
                            *te = crate::track::tracks::TrackEase::from_m(te.key, dm, pm, [piece_lens[0]; 2]);
                            changed = true;
                        }
                    }
                    if changed {
                        d.tracks.set_eases(cur);
                    }
                }
            }
        }
        let seen = laid.unwrap_or_else(|| verts.clone());
        let back: Vec<Pi> = seen.iter().rev().copied().collect();
        self.route_bridged = bridged.unwrap_or_default();
        let mut express = vec![];
        if quad {
            // T-423: the express pair's own ends, at a loose quad end or (through points) open ground
            let mut own = |at: usize, beside: Option<(u32, f64)>, r: &Resolved, ops: &mut Vec<Op>, nodes: &mut Vec<u32>| -> Option<(u32, (f64, f64))> {
                if let Some((m, _)) = beside {
                    let net = &self.w.net;
                    let at = was.iter().find(|w| w.0 == m).map_or_else(|| (net.node_x[m as usize], net.node_y[m as usize]), |w| (w.1, w.2));
                    return Some((m, at));
                }
                if !(carry && r.dirs.is_empty()) {
                    return None;
                }
                let (x, y) = express_end(&verts, at, side, scaled);
                let n = self.w.net.alloc_node();
                nodes.push(n);
                ops.push(Op::Node { id: n, data: Some(NodeData { x, y, level: r.level, flying: false }) });
                Some((n, (x, y)))
            };
            let own_a = own(0, beside_a, &ra, &mut ops, &mut new_nodes);
            let own_b = own(1, beside_b, &rb, &mut ops, &mut new_nodes);
            let (ex, first, clicks) = match express_verts(&verts, first_click, pis.len(), scaled, side, own_a.map(|o| o.1), own_b.map(|o| o.1)) {
                Some(v) => v,
                None => {
                    self.release(&new_nodes, &new_edges);
                    return Err(Issue::Geom { edge: u32::MAX, issue: GeomIssue::ZeroLeg(0) });
                }
            };
            // the express pair crosses the water on its own bridge, in one piece; an end it shares
            // with the drawn pair stays up only where that one does
            let ex_lift = [lift[0] && beside_a.is_none(), lift[1] && beside_b.is_none()];
            let ex_bridged = self.shaped(&ex, ex_lift);
            let got = ex_bridged.as_deref().unwrap_or(&ex);
            let ex_ends = [got[0].level, got[got.len() - 1].level];
            for (k, own, r) in [(0, own_a, &ra), (1, own_b, &rb)] {
                match own {
                    Some((m, _)) if ex_lift[k] => set_node_level(&mut ops, m, ex_ends[k]),
                    None if ex_ends[k] != r.level => {
                        self.release(&new_nodes, &new_edges);
                        return Err(Issue::BridgeNoRoom);
                    }
                    _ => {}
                }
            }
            let min_r = kind.spec().min_radius;
            let pieces = match &ex_bridged {
                Some(b) if pis.is_empty() => stroke_pieces(b, first, 0, scaled, min_r),
                Some(b) => stroke_pieces(b, first, cut(&ex_bridged, ex.len(), clicks), scaled, min_r),
                None => stroke_pieces(&ex, first, clicks, scaled, min_r),
            };
            let pair = if kind == TrackKind::StreetTram { TrackKind::Tram } else { kind };
            let pieces: Vec<_> = pieces.into_iter().map(|p| (p, pair)).collect();
            let first_express = new_edges.len();
            self.push_pieces(&pieces, own_a.map_or(ra.node, |o| o.0), own_b.map_or(rb.node, |o| o.0), tracks, &mut ops, &mut new_nodes, &mut new_edges);
            if let Some([drawn, beside]) = slots {
                put_in_bundle(&mut ops, &new_edges[first_piece..first_express], drawn);
                put_in_bundle(&mut ops, &new_edges[first_express..], beside);
            }
            express = ex_bridged.unwrap_or(ex);
        }
        // T-4067 / T-5172: a single drawn from a loose track end (or one already linked) across its node links to that
        // end alone; every other end meeting 2+ tracks links track-to-track (`Join::Link` + `Op::Conns`).
        let mut ids = self.w.net.next_end;
        let picks = self.pick_at;
        let linked = if tracks == 1 { self.link_ends(&mut ops, [(&ra, &seen, picks[0]), (&rb, &back, picks[1])], &mut ids) } else { [false; 2] };
        // T-4674 / T-4993 / T-5172: ends meeting a wider, standard double, or narrower piece across join track to track
        let bundled = if quad {
            [false; 2]
        } else {
            match self.bundle_ends(&mut ops, [(&ra, &seen), (&rb, &back)], tracks, &mut ids, linked, &mut new_nodes, &mut new_edges) {
                Ok(b) => b,
                Err(i) => {
                    self.release(&new_nodes, &new_edges);
                    return Err(i);
                }
            }
        };
        self.pair_route_ends(&mut ops, [(&ra, &seen), (&rb, &back)], &new_edges[first_piece..], tracks, &mut ids, [linked[0] || bundled[0], linked[1] || bundled[1]]);
        self.route_junctions.clear();
        for r in [&ra, &rb] {
            if r.new_junction {
                self.route_junctions.push((r.node, [r.x, r.y]));
            }
        }
        self.route_express = express;
        Ok((Op::Batch(ops), verts, new_nodes, new_edges))
    }

    /// T-5121: original piece in `net` that route end `r`'s `Op::Split` cuts, resolving through `other`'s split when
    /// both ends of a route split the same piece.
    fn split_orig(net: &Network, r: &Resolved, other: &Resolved) -> Option<u32> {
        let e = r.ops.iter().find_map(|o| if let Op::Split { edge, .. } = o { Some(*edge) } else { None })?;
        if net.edge_ok(e) {
            return Some(e);
        }
        other.ops.iter().find_map(|o| match o {
            Op::Split { edge, new_edge, .. } if *new_edge == e && net.edge_ok(*edge) => Some(*edge),
            _ => None,
        })
    }

    /// T-5172 (Slices 4 & 5): resolve a picked track `(pk.piece, pk.key)` onto piece `target_e` across a shared node
    /// (e.g. when clicking a node station slid `branch_end` onto the neighbouring piece, or clicking a plain joint
    /// picked the same-side piece before dragging).
    fn carry_pick_across(net: &Network, pk: TrackPick, target_e: u32, node: u32) -> Option<usize> {
        if !net.edge_ok(pk.piece) || !net.edge_ok(target_e) || !net.node_ok(node) {
            return None;
        }
        let p = &net.node_ports[node as usize];
        let pk_slot = net.edge_recs[pk.piece as usize].slot_of(pk.key)? as usize;
        let ends = net.node_ends(node);
        let at: Vec<_> = ends.iter().map(|x| x.at).collect();
        let connect = net.connector(node, p, &at, true);
        let mine = ends.iter().position(|x| x.edge == pk.piece && x.slot == pk_slot)?;
        if let Some(other) = (0..ends.len()).find(|&y| ends[y].edge == target_e && connect(mine, y)) {
            return Some(ends[other].slot);
        }
        // Fallback when not connected: match lateral offset at `node`.
        let w_pk = ends[mine].w;
        let s_pk = if w_pk == 0 { 0.0 } else { net.edge_len[pk.piece as usize] };
        let h_pk = geom::pos_at(net.edge_pieces(pk.piece), s_pk).2;
        let off_pk = net.track_off_at(pk.piece, pk.key, s_pk);
        let target_end = ends.iter().find(|x| x.edge == target_e)?;
        let s_t = if target_end.w == 0 { 0.0 } else { net.edge_len[target_e as usize] };
        let h_t = geom::pos_at(net.edge_pieces(target_e), s_t).2;
        let sign = (h_t - h_pk).cos().signum();
        let want = off_pk * sign;
        let recs = net.edge_recs[target_e as usize].recs();
        (0..recs.len()).min_by(|&a, &b| {
            let da = (net.track_off_at(target_e, recs[a].key, s_t) - want).abs();
            let db = (net.track_off_at(target_e, recs[b].key, s_t) - want).abs();
            da.total_cmp(&db)
        })
    }

    /// T-5121 / T-5172 (Slices 4 & 5): unified single-track target picker at route end `r` (`other` the route's other
    /// end, `out` corners out from `r`, `pick` exact track identity from the map). Handles ALL 2+ track pieces —
    /// standard doubles, custom-way doubles, shifted doubles, spread doubles, and 3+ bundles — both mid-piece splits
    /// and existing nodes; returns `None` only for single track or a dead-straight unpicked single off a bare double.
    fn single_track_pick(&self, r: &Resolved, other: &Resolved, out: &[Pi], pick: Option<TrackPick>) -> Option<SingleTarget> {
        let net = &self.w.net;
        if r.dirs.is_empty() || r.dirs.len() > 2 || out.len() < 2 {
            return None;
        }
        if let Some(orig_e) = Self::split_orig(net, r, other) {
            let recs = &net.edge_recs[orig_e as usize];
            let n = recs.n() as usize;
            if n < 2 {
                return None;
            }
            let s_orig = net.project(orig_e, r.x, r.y).0.clamp(0.0, net.edge_len[orig_e as usize]);
            let (th, mine) = leaving(net, r, out);
            let h_ab = geom::pos_at(net.edge_pieces(orig_e), s_orig).2;
            let along = (h_ab - th).cos() >= 0.0;
            let picked_slot = pick.and_then(|pk| {
                if pk.piece == orig_e {
                    recs.slot_of(pk.key).map(|s| s as usize)
                } else {
                    // Station click slid onto neighbouring piece `orig_e`: carry identity across the shared node.
                    let shared = [net.edge_a[orig_e as usize], net.edge_b[orig_e as usize]]
                        .into_iter()
                        .find(|&nd| net.edge_ok(pk.piece) && (net.edge_a[pk.piece as usize] == nd || net.edge_b[pk.piece as usize] == nd))?;
                    Self::carry_pick_across(net, pk, orig_e, shared)
                }
            });
            let slot = picked_slot.unwrap_or_else(|| {
                let left = if mine > STRAIGHT_ON_M {
                    true
                } else if mine < -STRAIGHT_ON_M {
                    false
                } else {
                    !net.right_hand
                };
                if left == along { 0 } else { n - 1 }
            });
            let off_ab = net.track_off_at(orig_e, recs.recs()[slot].key, s_orig);
            let offset_m = if along { off_ab } else { -off_ab };
            return Some(SingleTarget { edge: orig_e, w: if along { 1 } else { 0 }, slot, offset_m, split: true });
        }
        if !r.ops.is_empty() || !net.node_ok(r.node) {
            return None;
        }
        let (th, mine) = leaving(net, r, out);
        let p = &net.node_ports[r.node as usize];
        let mut across_multi: Vec<(u32, usize, f64)> = vec![];
        let mut same_side: Vec<(u32, usize, f64, bool)> = vec![];
        let left_of = |x: f64, y: f64| th.cos() * (y - r.y) - th.sin() * (x - r.x);
        for (j, &c) in p.ends().iter().enumerate() {
            if net.linked_onto(r.node, p, j).is_some() {
                continue;
            }
            let (e, which) = (c >> 1, (c & 1) as usize);
            let (pcs, len) = (net.edge_pieces(e), net.edge_len[e as usize]);
            if pcs.is_empty() {
                continue;
            }
            let h = if which == 0 { geom::pos_at(pcs, 0.0).2 } else { geom::pos_at(pcs, len).2 + PI };
            let cos = (h - th).cos();
            if cos <= 0.0 {
                if net.edge_recs[e as usize].n() >= 2 {
                    across_multi.push((e, which, -cos));
                }
            } else {
                let d = len.min(200.0);
                let (x, y, _) = if which == 0 { geom::pos_at(pcs, d) } else { geom::pos_at(pcs, len - d) };
                same_side.push((e, which, left_of(x, y), net.edge_recs[e as usize].n() >= 2));
            }
        }
        if across_multi.is_empty() {
            return None;
        }
        let target_of = |e: u32, w: usize, slot: usize| -> SingleTarget {
            let s_end = if w == 0 { 0.0 } else { net.edge_len[e as usize] };
            let recs = &net.edge_recs[e as usize];
            let key = recs.recs()[slot].key;
            // T-3609 / T-5172: a double that currently tapers into an unjoined single draws both tracks at 0 at the
            // node, but untapers to its own track offsets once a second single splits it.
            let off_m = if recs.n() == 2
                && (net.track_off_at(e, recs.recs()[0].key, s_end) - net.track_off_at(e, recs.recs()[1].key, s_end)).abs() < 1e-3
            {
                recs.slot_off_m(slot)
            } else {
                net.track_off_at(e, key, s_end)
            };
            let offset_m = if w == 1 { off_m } else { -off_m };
            SingleTarget { edge: e, w, slot, offset_m, split: false }
        };
        if let Some(pk) = pick {
            if let Some(&(e, w, _)) = across_multi.iter().find(|&&(e, _, _)| e == pk.piece) {
                let w = if net.edge_a[e as usize] == r.node && net.edge_b[e as usize] == r.node && pk.chainage.is_finite() {
                    let len = net.edge_len[e as usize];
                    if pk.chainage > len * 0.5 { 1 } else { 0 }
                } else {
                    w
                };
                let slot = net.edge_recs[e as usize].slot_of(pk.key)? as usize;
                return Some(target_of(e, w, slot));
            }
            // Pick named a piece on the route's own side at this node (e.g. clicking a plain joint before dragging):
            // carry identity across the node to the straightest multi-track piece across.
            if let Some(&(e, w, _)) = across_multi.iter().max_by(|a, b| a.2.total_cmp(&b.2)) {
                if let Some(slot) = Self::carry_pick_across(net, pk, e, r.node) {
                    return Some(target_of(e, w, slot));
                }
            }
        }
        // T-3609 / T-5194: when no track slot was explicitly picked and double track splits into singles
        // (only singles on the route's side), take the track on the route's own side so the legs don't cross.
        if across_multi.len() == 1 && !same_side.is_empty() && same_side.iter().all(|s| !s.3) {
            let (e_d, w_d, _) = across_multi[0];
            if net.edge_recs[e_d as usize].n() == 2 {
                let want_left = if same_side.iter().all(|s| mine > s.2) {
                    Some(true)
                } else if same_side.iter().all(|s| mine < s.2) {
                    Some(false)
                } else {
                    None
                };
                if let Some(left) = want_left {
                    let t0 = target_of(e_d, w_d, 0);
                    let t1 = target_of(e_d, w_d, 1);
                    let pick_t = if (t0.offset_m >= t1.offset_m) == left { t0 } else { t1 };
                    return Some(pick_t);
                }
            }
        }
        // T-3609 / T-3956: a route drawn dead straight with no track picked from a bare double end stays unjoined
        // (`Join::Auto`) for a second single drawn beside it to split cleanly.
        if pick.is_none()
            && mine.abs() <= STRAIGHT_ON_M
            && p.n == 1
            && across_multi.len() == 1
            && net.edge_recs[across_multi[0].0 as usize].n() == 2
        {
            return None;
        }
        let bp = end_pick(net, r, out, None, 1, false)?;
        let (slot, offset_m) = *bp.slots.first()?;
        Some(SingleTarget { edge: bp.edge, w: bp.w, slot, offset_m, split: false })
    }

    /// Original node in `net` when `end_station_shift` moved a dead-end station's bare end onto a new stub node:
    /// returns `(stub_edge_id, stub_end_w, orig_node)`.
    fn shifted_orig(net: &Network, r: &Resolved) -> Option<(u32, usize, u32)> {
        if r.ops.is_empty() || net.node_ok(r.node) || r.ops.iter().any(|o| matches!(o, Op::Split { .. })) {
            return None;
        }
        r.ops.iter().find_map(|o| match o {
            Op::Edge { id, data: Some(d) } if d.a == r.node || d.b == r.node => {
                let (sw, orig) = if d.a == r.node { (0usize, d.b) } else { (1, d.a) };
                net.node_ok(orig).then_some((*id, sw, orig))
            }
            _ => None,
        })
    }

    /// T-4727, T-5091, T-5400: per-end target rail offsets (in the route's a->b frame) and uniform lateral shift for a
    /// `tracks`-track route from `ra` to `rb`. An open-ground end (`free[i]`) is unconstrained; an anchored end fixes
    /// its exact clicked/target rail offset(s). When only one end is anchored or both midpoints agree, the whole route
    /// shifts onto their line; when anchored midpoints disagree, `shift` stays 0 and per-end `TrackEase` anchors both
    /// ends without moving existing rails.
    fn route_end_targets(&self, ra: &Resolved, rb: &Resolved, pis: &[Pi], free: [bool; 2], tracks: u8) -> ([Option<Vec<f64>>; 2], f64) {
        let mut out = vec![Pi::new(ra.x, ra.y, 0.0, ra.level)];
        out.extend_from_slice(pis);
        out.push(Pi::new(rb.x, rb.y, 0.0, rb.level));
        let picks = self.pick_at;
        let offs_a = (!free[0]).then(|| self.end_target_offs(ra, rb, &out, picks[0], tracks)).flatten();
        out.reverse();
        let offs_b = (!free[1])
            .then(|| self.end_target_offs(rb, ra, &out, picks[1], tracks))
            .flatten()
            .map(|mut v| {
                v.reverse();
                for o in &mut v {
                    *o = -*o;
                }
                v
            });
        let mid = |offs: &Option<Vec<f64>>, is_free: bool| -> Option<f64> {
            if is_free {
                None
            } else {
                Some(offs.as_ref().map_or(0.0, |v| (v[0] + v[v.len() - 1]) * 0.5))
            }
        };
        let shift = match (mid(&offs_a, free[0]), mid(&offs_b, free[1])) {
            (Some(a), Some(b)) if (a - b).abs() > 0.005 => 0.0,
            (Some(s), _) | (None, Some(s)) => s,
            (None, None) => 0.0,
        };
        ([offs_a, offs_b], shift)
    }

    /// T-4727, T-5091, T-5172, T-5400: exact visually drawn rail offsets (m left looking out along `out`) that a
    /// `tracks`-track route leaving anchored end `r` must meet: for single track, the linked/picked track of a multi-track
    /// piece or an existing single track's drawn rail; for 2+ tracks, adjacent picked slots on a wider piece, the
    /// straightest same-count piece across, or centered on a narrower shifted piece across. Resolves through
    /// `end_station_shift` stubs automatically.
    fn end_target_offs(&self, r: &Resolved, other: &Resolved, out: &[Pi], pick: Option<TrackPick>, tracks: u8) -> Option<Vec<f64>> {
        let net = &self.w.net;
        if r.dirs.is_empty() || r.dirs.len() > 2 || out.len() < 2 {
            return None;
        }
        let shifted_view = Self::shifted_orig(net, r).map(|(_, _, orig)| Resolved { node: orig, ops: vec![], ..r.clone() });
        let r_eff = shifted_view.as_ref().unwrap_or(r);
        let k = tracks as usize;
        if k == 1 {
            let across = |e: u32, key: u8, w: u32| {
                let s_end = if w == 0 { 0.0 } else { net.edge_len[e as usize] };
                let off = net.track_off_at(e, key, s_end);
                if w == 1 { off } else { -off }
            };
            if let Some((c, slot)) = link_pick(net, r_eff, out, pick) {
                return Some(vec![across(c >> 1, net.edge_recs[(c >> 1) as usize].recs()[slot].key, c & 1)]);
            }
            if let Some(target) = self.single_track_pick(r_eff, other, out, pick) {
                return Some(vec![target.offset_m]);
            }
        }
        if k >= 2 && r_eff.ops.is_empty() && net.node_ok(r_eff.node) {
            if let Some(p) = end_pick(net, r_eff, out, pick, k, self.route_outer_parting) {
                let adjacent = p.slots.len() == k && p.slots.windows(2).all(|w| w[0].0.abs_diff(w[1].0) == 1);
                if adjacent {
                    return Some(p.slots.iter().map(|&(_, off)| off).collect());
                }
            }
        }
        let (th, _) = leaving(net, r_eff, out);
        let split = Self::split_orig(net, r_eff, other).map(|e| (e, net.project(e, r_eff.x, r_eff.y).0));
        // Each piece end at `r_eff`: `(edge, chainage, heading a->b, straightness dot > 0 across the node)`.
        let ends: Vec<(u32, f64, f64, f64)> = match split {
            Some((e, s)) => {
                let sc = s.clamp(0.0, net.edge_len[e as usize]);
                vec![(e, sc, geom::pos_at(net.edge_pieces(e), sc).2, 1.0)]
            }
            None if net.node_ok(r_eff.node) => net.node_ports[r_eff.node as usize]
                .ends()
                .iter()
                .filter(|&&c| !net.edge_pieces(c >> 1).is_empty())
                .map(|&c| {
                    let (e, w) = (c >> 1, c & 1);
                    let s = if w == 0 { 0.0 } else { net.edge_len[e as usize] };
                    let h = geom::pos_at(net.edge_pieces(e), s).2;
                    let h_out = if w == 0 { h } else { h + PI };
                    (e, s, h, -(h_out - th).cos())
                })
                .collect(),
            None => vec![],
        };
        if k == 1 {
            // Single track meeting an existing single track (including shifted loose ends): start on its drawn rail.
            let best_single = ends
                .iter()
                .filter(|&&(e, ..)| net.edge_tracks[e as usize] == 1)
                .max_by(|a, b| a.3.total_cmp(&b.3));
            return best_single.and_then(|&(e, s, h, _)| {
                let [t] = net.edge_recs[e as usize].recs() else { return None };
                let off = net.track_off_at(e, t.key, s);
                Some(vec![off * (th - h).cos().signum()])
            });
        }
        // Same-count piece across: match its exact drawn track offsets (handles spread, wide, and shifted ends).
        if let Some(&(e, s, h, _)) = ends
            .iter()
            .filter(|&&(e, _, _, dot)| dot > 0.0 && net.edge_tracks[e as usize] == tracks)
            .max_by(|a, b| a.3.total_cmp(&b.3))
        {
            let mut offs = net.slot_offs_at(e, s);
            if offs.len() == k {
                if (th - h).cos() < 0.0 {
                    offs.reverse();
                    for o in &mut offs {
                        *o = -*o;
                    }
                }
                return Some(offs);
            }
        }
        // Narrower shifted piece across (e.g. drawing 2 tracks from a shifted 1-track loose end): center on its midpoint.
        if let Some(&(e, s, h, _)) = ends
            .iter()
            .filter(|&&(e, _, _, dot)| dot > 0.0 && net.edge_tracks[e as usize] < tracks)
            .max_by(|a, b| a.3.total_cmp(&b.3))
        {
            let offs = net.slot_offs_at(e, s);
            if let (Some(&lo), Some(&hi)) = (offs.iter().min_by(|a, b| a.total_cmp(b)), offs.iter().max_by(|a, b| a.total_cmp(b))) {
                let mid = ((lo + hi) * 0.5) * (th - h).cos().signum();
                if mid.abs() > 1e-4 {
                    let half = (k as f64 - 1.0) * 0.5;
                    return Some((0..k).map(|slot| (half - slot as f64) * self.route_pitch + mid).collect());
                }
            }
        }
        None
    }

    /// T-4067 / T-5172: a single route's ends (start, end: its resolved end, its corners out from there, the picked
    /// track identity) each linked by hand (`Join::Link`) to the track end across its node where that one connects to
    /// nothing (`Join::Loose`) or is linked already (a second single then pairs with it too, a turnout): the route's
    /// end piece and that track's record in `ops`, the node converted first (`Network::convert_node`, T-4826), its
    /// pairs set with the new end's. Takes new ids from `ids` on; returns which of the two ends it linked.
    fn link_ends(&mut self, ops: &mut Vec<Op>, ends: [(&Resolved, &Vec<Pi>, Option<TrackPick>); 2], ids: &mut u32) -> [bool; 2] {
        let mut next = *ids;
        let mut linked = [false; 2];
        let mut conns: Vec<(u32, Vec<(u32, u32)>)> = vec![];
        for (k, (r, out, pick)) in ends.into_iter().enumerate() {
            let net = &self.w.net;
            let Some((c, slot)) = link_pick(net, r, out, pick) else { continue };
            // (a piece this route splits is laid again by the split: leave it unlinked)
            if ops.iter().any(|o| matches!(o, Op::Split { edge, .. } if *edge == c >> 1)) {
                continue;
            }
            let (e, end) = (c >> 1, (c & 1) as usize);
            let node = net.end_node(e, end as u32);
            // (both ends of a route linked at one node: the first holds, the second stays as `bundle_ends` made it)
            if conns.iter().any(|x| x.0 == node) {
                continue;
            }
            let set_end = |ops: &mut Vec<Op>, piece: u32, slot: usize, end: usize, id: u32| set_end_id(ops, net, piece, slot, end, id);
            let mut base: Vec<(u32, u32)> = conns.iter().find(|x| x.0 == node).map_or_else(|| net.conns_at(node).to_vec(), |x| x.1.clone());
            let converted = net.convert_node(node, &mut next);
            if let Some(cv) = &converted {
                for (p, t) in &cv.edges {
                    for (s, rec) in t.recs().iter().enumerate() {
                        for w in 0..2 {
                            if rec.end[w] != 0 && net.edge_recs[*p as usize].recs()[s].end[w] == 0 {
                                set_end(ops, *p, s, w, rec.end[w]);
                            }
                        }
                    }
                }
                base = cv.conns.clone();
            }
            // (the picked end's id as the conversion gives it: the network still holds none)
            let converted_id = converted.as_ref().and_then(|cv| cv.edges.iter().find(|x| x.0 == e)).map_or(0, |x| x.1.recs()[slot].end[end]);
            let mut picked = net.edge_recs[e as usize].recs()[slot].end[end].max(converted_id);
            if picked == 0 {
                // (a node with one end has nothing to convert)
                (picked, next) = (next, next + 1);
                set_end(ops, e, slot, end, picked);
            }
            let fresh = next;
            next += 1;
            // (a second single linked to a linked end is paired with that end only: what the end is paired with lies on the new
            // end's own side of the node, where no move runs)
            base.push((fresh.min(picked), fresh.max(picked)));
            conns.retain(|x| x.0 != node);
            conns.push((node, base));
            let piece = if k == 0 { self.route_pieces.first() } else { self.route_pieces.last() };
            if let Some(Op::Edge { data: Some(d), .. }) = ops.iter_mut().find(|o| matches!(o, Op::Edge { id, .. } if Some(id) == piece)) {
                d.tracks.set_join(k, Join::Link);
                d.tracks.recs_mut()[0].end[k] = fresh;
            }
            linked[k] = true;
            if let Some(Op::Edge { data: Some(d), .. }) = ops.iter_mut().rev().find(|o| matches!(o, Op::Edge { id, data: Some(_) } if *id == e)) {
                d.tracks.recs_mut()[slot].join[end] = Join::Link;
            } else if let Some(mut d) = self.w.net.edge_data(e) {
                d.tracks.recs_mut()[slot].join[end] = Join::Link;
                ops.push(Op::Edge { id: e, data: Some(d) });
            }
        }
        ops.extend(conns.into_iter().map(|(node, conns)| Op::Conns { node, conns }));
        *ids = next;
        linked
    }

    /// T-4913 / T-5172: the route's ends where it meets track across them, other than those `link_ends` or `bundle_ends`
    /// already joined (`skip`), get their connections saved track to track: a split's halves carry on slot to slot, a
    /// node's own ends keep what they connected before (`Network::convert_node`), and each drawn track (`drawn`, the
    /// route's pieces) joins the nearest track across each way (`nearest_pairs`). Each end without an id gets one from
    /// `ids` on; a single paired with a 2+ track piece across takes `Join::Link`.
    #[allow(clippy::too_many_arguments)]
    fn pair_route_ends(&mut self, ops: &mut Vec<Op>, ends: [(&Resolved, &[Pi]); 2], drawn: &[u32], tracks: u8, ids: &mut u32, skip: [bool; 2]) {
        struct Meet {
            node: u32,
            split: bool,
            base: Vec<(u32, u32)>,
            lean: f64,
        }
        let mut meets: Vec<Meet> = vec![];
        for (k, (r, out)) in ends.into_iter().enumerate() {
            let net = &self.w.net;
            if skip[k] || r.dirs.is_empty() || r.dirs.len() > 2 || out.len() < 2 {
                continue;
            }
            let split = r.ops.iter().any(|o| matches!(o, Op::Split { node, .. } if *node == r.node));
            let ports = if net.node_ok(r.node) { net.node_ports[r.node as usize].n } else { 0 };
            if !split && ports < 2 {
                continue;
            }
            let (_, mine) = leaving(net, r, out);
            let lean = if mine > STRAIGHT_ON_M {
                1.0
            } else if mine < -STRAIGHT_ON_M {
                -1.0
            } else {
                0.0
            };
            // what the node's own ends connect before the route is there
            let mut base = net.conns_at(r.node).to_vec();
            if !split {
                if let Some(cv) = net.convert_node(r.node, ids) {
                    for (p, t) in &cv.edges {
                        for (s, rec) in t.recs().iter().enumerate() {
                            for w in 0..2 {
                                if rec.end[w] != 0 && net.edge_recs[*p as usize].recs()[s].end[w] == 0 {
                                    set_end_id(ops, net, *p, s, w, rec.end[w]);
                                }
                            }
                        }
                    }
                    base = cv.conns;
                }
            }
            meets.push(Meet { node: r.node, split, base, lean });
        }
        if meets.is_empty() {
            return;
        }
        // the ends as the edit leaves them
        let Ok(inv) = self.w.sketch(Op::Batch(ops.clone()), false) else { return };
        let net = &self.w.net;
        let mut fresh: Vec<(u32, usize, usize, u32, Option<Join>)> = vec![];
        let mut conns: Vec<(u32, Vec<(u32, u32)>)> = vec![];
        for m in meets {
            let mut at = net.meet_ends(m.node, drawn);
            for (x, e, slot, w) in at.iter_mut() {
                if x.id == 0 {
                    (x.id, *ids) = (*ids, *ids + 1);
                    fresh.push((*e, *slot, *w, x.id, None));
                }
            }
            let mut pairs = m.base;
            // T-5145: resolve the two split halves from the sketched node (w == 1 and w == 0, non-drawn)
            // rather than pre-second-split edge ids, so a dual split with s2 < s1 still pairs the halves at n1.
            if m.split {
                for (x, _, slot, _) in at.iter().filter(|t| !t.0.drawn && t.3 == 1) {
                    pairs.extend(at.iter().filter(|t| !t.0.drawn && t.3 == 0 && t.2 == *slot && t.0.side != x.side).map(|t| (x.id.min(t.0.id), x.id.max(t.0.id))));
                }
            }
            let ends: Vec<MeetEnd> = at.iter().map(|t| t.0).collect();
            let added = nearest_pairs(&ends, m.lean, net.right_hand);
            if tracks == 1 {
                for &(x, e, slot, w) in at.iter().filter(|t| t.0.drawn) {
                    let links_multi = added.iter().any(|&(a, b)| {
                        let other = if a == x.id { Some(b) } else if b == x.id { Some(a) } else { None };
                        other.is_some_and(|oid| at.iter().any(|t| !t.0.drawn && t.0.id == oid && net.edge_recs[t.1 as usize].n() >= 2))
                    });
                    if links_multi {
                        fresh.push((e, slot, w, x.id, Some(Join::Link)));
                    }
                }
            }
            pairs.extend(added);
            conns.push((m.node, pairs));
        }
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
                    if let Op::Edge { id, data: Some(od) } = o {
                        if *id == e {
                            for &(_, slot, w, id, join) in fresh.iter().filter(|f| f.0 == e) {
                                od.tracks.recs_mut()[slot].end[w] = id;
                                if let Some(j) = join {
                                    od.tracks.recs_mut()[slot].join[w] = j;
                                }
                            }
                        }
                    }
                }
            } else {
                ops.push(Op::Edge { id: e, data: Some(d) });
            }
        }
        ops.extend(conns.into_iter().map(|(node, conns)| Op::Conns { node, conns }));
    }

    /// T-4674 (T-4758 stage G, notes/T-4674.md): the route's ends, other than those `skip` names, at a node where the one
    /// piece across has more tracks than the route (`Network::bundle_pick`): each drawn track joins a free track of it
    /// there, those nearest the pointer's join point (`join_at`; none: the middle), linked (`Join::Link`) and paired with
    /// it alone, in order left to right so the drawn tracks never cross each other. Single track only onto a piece of 3 or
    /// more (at a double's end it keeps its Left or Right join, T-3137). Where the tracks picked are not side by side, the
    /// route parts: back along its last piece the drawn piece ends at a new node, and from there each run of picked tracks
    /// side by side is a piece of its own, linked at both ends, as long as the widest S at the route's speed needs
    /// (`geom::s_len`), shorter where the piece is short down to the 40 km/h length, else refused (`NoRoomToSpread`).
    /// Takes new ids from `ids` on; returns which ends it joined.
    #[allow(clippy::too_many_arguments)]
    fn bundle_ends(&mut self, ops: &mut Vec<Op>, ends: [(&Resolved, &[Pi]); 2], tracks: u8, ids: &mut u32, skip: [bool; 2], nodes: &mut Vec<u32>, edges: &mut Vec<u32>) -> Result<[bool; 2], Issue> {
        let k = tracks as usize;
        let mut done = [false; 2];
        self.preview_dots.clear();
        let mut split_picks: Vec<(usize, u32, u32, usize, SingleTarget)> = vec![];
        for (end_k, (r, out)) in ends.into_iter().enumerate() {
            let other = ends[1 - end_k].0;
            let net = &self.w.net;
            if skip[end_k] || r.dirs.is_empty() || r.dirs.len() > 2 || out.len() < 2 {
                continue;
            }
            // the route's piece ending here, and which of its ends that is
            let Some((piece, w)) = ops.iter().rev().find_map(|o| match o {
                Op::Edge { id, data: Some(d) } if self.route_pieces.contains(id) && (d.a == r.node || d.b == r.node) => Some((*id, if d.a == r.node { 0usize } else { 1 })),
                _ => None,
            }) else {
                continue;
            };
            let node = r.node;
            let pick_end = self.pick_at[end_k];
            // T-5121 / T-5172: single track branching/merging mid-piece on any 2+ track piece
            if k == 1 {
                if let Some(target) = self.single_track_pick(r, other, out, pick_end).filter(|t| t.split) {
                    let th = leaving(net, r, out).0;
                    let ks = kk(net.frame().scaled(), r.y);
                    self.preview_dots.extend([r.x - th.sin() * target.offset_m * ks, r.y + th.cos() * target.offset_m * ks, end_k as f64]);
                    split_picks.push((end_k, node, piece, w, target));
                    done[end_k] = true;
                    continue;
                }
            }
            // T-4993: `end_station_shift` moves a dead-end station's bare end out to a new node on a stub of the same
            // piece; read the original end from `net` and write the pairs on the stub's new end.
            let shifted = Self::shifted_orig(net, r);
            if shifted.is_none() && (!r.ops.is_empty() || !net.node_ok(r.node)) {
                continue;
            }
            let slot = |i: usize, n: usize| if w == 0 { i } else { n - 1 - i };
            let pick = if shifted.is_some() {
                None
            } else if k == 1 {
                self.single_track_pick(r, other, out, pick_end).map(|t| crate::track::net::conns::BundlePick {
                    edge: t.edge,
                    w: t.w,
                    slots: vec![(t.slot, t.offset_m)],
                })
            } else {
                end_pick(net, r, out, pick_end, k, self.route_outer_parting)
            };
            if let Some(pick) = pick {
                // T-4994: the picked tracks' positions at the node, recorded before parting so even a short-stroke refusal shows them
                let th = leaving(net, r, out).0;
                let ks = kk(net.frame().scaled(), r.y);
                for &(_, place) in &pick.slots {
                    self.preview_dots.extend([r.x - th.sin() * place * ks, r.y + th.cos() * place * ks, end_k as f64]);
                }
                // the node's own ends keep what they connected (`convert_node`); the picked tracks' ids as it leaves them
                let mut base = net.conns_at(node).to_vec();
                let mut target_ids: Vec<u32> = pick.slots.iter().map(|&(s, _)| net.edge_recs[pick.edge as usize].recs()[s].end[pick.w]).collect();
                if let Some(cv) = net.convert_node(node, ids) {
                    for (p, t) in &cv.edges {
                        for (s, rec) in t.recs().iter().enumerate() {
                            for ww in 0..2 {
                                if rec.end[ww] != 0 && net.edge_recs[*p as usize].recs()[s].end[ww] == 0 {
                                    set_end_id(ops, net, *p, s, ww, rec.end[ww]);
                                }
                            }
                        }
                        if *p == pick.edge {
                            for (i, &(s, _)) in pick.slots.iter().enumerate() {
                                target_ids[i] = t.recs()[s].end[pick.w];
                            }
                        }
                    }
                    base = cv.conns;
                }
                // T-5172: ensure every track end of `pick.edge` at `pick.w` has a nonzero id (even at a bare end
                // where `convert_node` returns None), so later edits such as One way can move pairs to another track.
                for s in 0..net.edge_recs[pick.edge as usize].n() as usize {
                    let has_id = ops
                        .iter()
                        .rev()
                        .find_map(|o| match o {
                            Op::Edge { id, data: Some(d) } if *id == pick.edge => Some(d.tracks.recs()[s].end[pick.w]),
                            _ => None,
                        })
                        .unwrap_or_else(|| net.edge_recs[pick.edge as usize].recs()[s].end[pick.w]);
                    if has_id == 0 {
                        let new_id = *ids;
                        *ids += 1;
                        set_end_id(ops, net, pick.edge, s, pick.w, new_id);
                        for (i, &(ps, _)) in pick.slots.iter().enumerate() {
                            if ps == s {
                                target_ids[i] = new_id;
                            }
                        }
                    }
                }
                for (i, &(s, _)) in pick.slots.iter().enumerate() {
                    if target_ids[i] == 0 {
                        (target_ids[i], *ids) = (*ids, *ids + 1);
                        set_end_id(ops, net, pick.edge, s, pick.w, target_ids[i]);
                    }
                    // (a loose track joined is loose no more: `connector` refuses a loose end whatever its pairs)
                    if net.edge_recs[pick.edge as usize].recs()[s].join[pick.w] == Join::Loose {
                        set_end_join(ops, net, pick.edge, s, pick.w, Join::Auto);
                    }
                }
                // runs of picked tracks side by side, as [first, last + 1) of the pick
                let mut runs: Vec<(usize, usize)> = vec![];
                for i in 0..k {
                    match runs.last_mut() {
                        Some(run) if pick.slots[i].0.abs_diff(pick.slots[i - 1].0) == 1 => run.1 = i + 1,
                        _ => runs.push((i, i + 1)),
                    }
                }
                let mut fresh = || {
                    *ids += 1;
                    *ids - 1
                };
                if let [_] = runs[..] {
                    let mut pairs = base;
                    if let Some(Op::Edge { data: Some(d), .. }) = ops.iter_mut().rev().find(|o| matches!(o, Op::Edge { id, data: Some(_) } if *id == piece)) {
                        for (i, &target) in target_ids.iter().enumerate() {
                            let id = fresh();
                            let rec = &mut d.tracks.recs_mut()[slot(i, k)];
                            (rec.end[w], rec.join[w]) = (id, Join::Link);
                            pairs.push((id.min(target), id.max(target)));
                        }
                    }
                    // T-3344 / T-3609 / T-5172: when a second single splits off a double at a node where an existing
                    // `Join::Auto` single already leaves on the route's own side (only singles on that side), pair that
                    // earlier single exclusively with the double's other track (`Join::Link`) so both legs run cleanly
                    // without crossing.
                    if k == 1 && net.edge_recs[pick.edge as usize].n() == 2 {
                        let p = &net.node_ports[node as usize];
                        let same_side: Vec<(u32, usize)> = p
                            .ends()
                            .iter()
                            .enumerate()
                            .filter_map(|(j, &c)| {
                                if net.linked_onto(node, p, j).is_some() {
                                    return None;
                                }
                                let (e, ww) = (c >> 1, (c & 1) as usize);
                                let (pcs, len) = (net.edge_pieces(e), net.edge_len[e as usize]);
                                if pcs.is_empty() {
                                    return None;
                                }
                                let h = if ww == 0 { geom::pos_at(pcs, 0.0).2 } else { geom::pos_at(pcs, len).2 + PI };
                                ((h - th).cos() > 0.0).then_some((e, ww))
                            })
                            .collect();
                        if !same_side.is_empty() && same_side.iter().all(|&(e, _)| net.edge_recs[e as usize].n() == 1) {
                            let end_id_now = |ops: &[Op], e: u32, s: usize, ww: usize| {
                                ops.iter()
                                    .rev()
                                    .find_map(|o| match o {
                                        Op::Edge { id, data: Some(d) } if *id == e => Some(d.tracks.recs()[s].end[ww]),
                                        _ => None,
                                    })
                                    .unwrap_or_else(|| net.edge_recs[e as usize].recs()[s].end[ww])
                            };
                            let other_slot = 1 - pick.slots[0].0;
                            let other_target = end_id_now(ops, pick.edge, other_slot, pick.w);
                            let taken = target_ids[0];
                            for (se, sw) in same_side {
                                if net.edge_recs[se as usize].recs()[0].join[sw] != Join::Auto {
                                    continue;
                                }
                                let sid = end_id_now(ops, se, 0, sw);
                                if sid != 0 && other_target != 0 && pairs.contains(&(sid.min(other_target), sid.max(other_target))) {
                                    let drop_pair = (sid.min(taken), sid.max(taken));
                                    pairs.retain(|&pr| pr != drop_pair);
                                    set_end_join(ops, net, se, 0, sw, Join::Link);
                                }
                            }
                        }
                    }
                    ops.push(Op::Conns { node, conns: pairs });
                } else if self.route_flying
                    && k == 2
                    && self.route_kind_of(2).spec().family == 0
                    && self.w.net.platform_len(node) == 0
                    && !self.w.net.node_flying[node as usize]
                    && self.w.net.node_ports[node as usize].n >= 2
                {
                    self.pending_splits.push(PendingSplit { node, piece, w, places: pick.slots, targets: target_ids, runs, base });
                } else {
                    self.part_route(ops, (piece, w, node), &pick.slots, &target_ids, &runs, base, ids, nodes, edges)?;
                }
                done[end_k] = true;
            } else if let Some(mut widen) = end_widen(net, r, out, k, w, shifted.map_or(node, |s| s.2)) {
                // T-4993: the narrower end's tracks carry on into the nearest drawn tracks, the rest start from the
                // nearest same-way track (`Network::bundle_widen`)
                let count = net.edge_recs[widen.edge as usize].n() as usize;
                let (mut base, mut their_ids) = if let Some((stub_e, stub_w, _)) = shifted {
                    (widen.edge, widen.w) = (stub_e, stub_w);
                    (vec![], vec![0u32; count])
                } else {
                    let mut base = net.conns_at(node).to_vec();
                    let mut their_ids: Vec<u32> = (0..count).map(|s| net.edge_recs[widen.edge as usize].recs()[s].end[widen.w]).collect();
                    if let Some(cv) = net.convert_node(node, ids) {
                        for (p, t) in &cv.edges {
                            for (s, rec) in t.recs().iter().enumerate() {
                                for ww in 0..2 {
                                    if rec.end[ww] != 0 && net.edge_recs[*p as usize].recs()[s].end[ww] == 0 {
                                        set_end_id(ops, net, *p, s, ww, rec.end[ww]);
                                    }
                                }
                            }
                            if *p == widen.edge {
                                for s in 0..count {
                                    their_ids[s] = t.recs()[s].end[widen.w];
                                }
                            }
                        }
                        base = cv.conns;
                    }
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
                done[end_k] = true;
            } else if k == 2 && shifted.is_none() && net.node_ok(node) {
                // T-3344 / T-5172: a double drawn out of a node where one-way single ends already sit across links each
                // such `Join::Auto` single (`Join::Link` + `Op::Conns`) to the track of the new double that carries its
                // way; two-way singles stay unjoined (`Join::Auto`).
                let (th, _) = leaving(net, r, out);
                let p = &net.node_ports[node as usize];
                let oneway_singles: Vec<(u32, usize, u8)> = p
                    .ends()
                    .iter()
                    .filter_map(|&c| {
                        let (e, sw) = (c >> 1, (c & 1) as usize);
                        if net.edge_recs[e as usize].n() != 1 || net.end_join(c) != Join::Auto {
                            return None;
                        }
                        let ow = net.oneway_of(e);
                        if !matches!(ow, 1 | 2) {
                            return None;
                        }
                        let (pcs, len) = (net.edge_pieces(e), net.edge_len[e as usize]);
                        if pcs.is_empty() {
                            return None;
                        }
                        let h = if sw == 0 { geom::pos_at(pcs, 0.0).2 } else { geom::pos_at(pcs, len).2 + PI };
                        ((h - th).cos() < 0.0).then_some((e, sw, ow))
                    })
                    .collect();
                if !oneway_singles.is_empty() {
                    let mut base = net.conns_at(node).to_vec();
                    if let Some(cv) = net.convert_node(node, ids) {
                        for (pe, t) in &cv.edges {
                            for (s, rec) in t.recs().iter().enumerate() {
                                for ww in 0..2 {
                                    if rec.end[ww] != 0 && net.edge_recs[*pe as usize].recs()[s].end[ww] == 0 {
                                        set_end_id(ops, net, *pe, s, ww, rec.end[ww]);
                                    }
                                }
                            }
                        }
                        base = cv.conns;
                    }
                    let mut drawn_ids = [0u32; 2];
                    let mut drawn_ways = [0u8; 2];
                    if let Some(Op::Edge { data: Some(d), .. }) = ops.iter_mut().rev().find(|o| matches!(o, Op::Edge { id, data: Some(_) } if *id == piece)) {
                        let ways = d.tracks.ways(net.right_hand);
                        for s in 0..2 {
                            let id = *ids;
                            *ids += 1;
                            d.tracks.recs_mut()[s].end[w] = id;
                            drawn_ids[s] = id;
                            drawn_ways[s] = ways[s];
                        }
                    }
                    let end_id_now = |ops: &[Op], e: u32, sw: usize| {
                        ops.iter()
                            .rev()
                            .find_map(|o| match o {
                                Op::Edge { id, data: Some(d) } if *id == e => Some(d.tracks.recs()[0].end[sw]),
                                _ => None,
                            })
                            .unwrap_or_else(|| net.edge_recs[e as usize].recs()[0].end[sw])
                    };
                    for &(se, sw, ow) in &oneway_singles {
                        let mut sid = end_id_now(ops, se, sw);
                        if sid == 0 {
                            sid = *ids;
                            *ids += 1;
                            set_end_id(ops, net, se, 0, sw, sid);
                        }
                        set_end_join(ops, net, se, 0, sw, Join::Link);
                        // Trains enter `se` from `node` when `(ow == 1) == (sw == 0)` -> need the double track arriving at `node`.
                        let into_single = (ow == 1) == (sw == 0);
                        let need = if into_single {
                            if w == 0 { WAY_BA } else { WAY_AB }
                        } else if w == 0 {
                            WAY_AB
                        } else {
                            WAY_BA
                        };
                        if let Some(ds) = (0..2).find(|&s| drawn_ways[s] & need != 0) {
                            let did = drawn_ids[ds];
                            base.push((sid.min(did), sid.max(did)));
                        }
                    }
                    ops.push(Op::Conns { node, conns: base });
                    if p.n as usize == oneway_singles.len() {
                        done[end_k] = true;
                    }
                }
            }
        }
        if !split_picks.is_empty() {
            if let Ok(inv) = self.w.sketch(Op::Batch(ops.clone()), false) {
                let net = &self.w.net;
                let mut fresh: Vec<(u32, usize, usize, u32, Option<Join>)> = vec![];
                let mut conns: Vec<(u32, Vec<(u32, u32)>)> = vec![];
                for &(_, node, piece, w_drawn, target) in &split_picks {
                    let p = &net.node_ports[node as usize];
                    let Some((h0, _)) = p.ends().iter().map(|&c| (c >> 1, (c & 1) as usize)).find(|&(e, w)| e != piece && w == 1) else {
                        continue;
                    };
                    let Some((h1, _)) = p.ends().iter().map(|&c| (c >> 1, (c & 1) as usize)).find(|&(e, w)| e != piece && w == 0) else {
                        continue;
                    };
                    let n = net.edge_recs[h0 as usize].n() as usize;
                    let mut next = || {
                        *ids += 1;
                        *ids - 1
                    };
                    let mut h0_ids = Vec::with_capacity(n);
                    let mut h1_ids = Vec::with_capacity(n);
                    let mut pairs = Vec::with_capacity(n + 1);
                    for s in 0..n {
                        let a = net.edge_recs[h0 as usize].recs()[s].end[1];
                        let a = if a != 0 {
                            a
                        } else {
                            let id = next();
                            fresh.push((h0, s, 1, id, None));
                            id
                        };
                        let b = net.edge_recs[h1 as usize].recs()[s].end[0];
                        let b = if b != 0 {
                            b
                        } else {
                            let id = next();
                            fresh.push((h1, s, 0, id, None));
                            id
                        };
                        h0_ids.push(a);
                        h1_ids.push(b);
                        pairs.push((a.min(b), a.max(b)));
                    }
                    let drawn_id = next();
                    fresh.push((piece, 0, w_drawn, drawn_id, Some(Join::Link)));
                    let across_id = if target.w == 1 { h0_ids[target.slot] } else { h1_ids[target.slot] };
                    pairs.push((drawn_id.min(across_id), drawn_id.max(across_id)));
                    conns.push((node, pairs));
                }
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
                    if !split.contains(&e) && ops.iter().any(|o| matches!(o, Op::Edge { id, data: Some(_) } if *id == e)) {
                        for o in ops.iter_mut() {
                            if let Op::Edge { id, data: Some(od) } = o {
                                if *id == e {
                                    for &(_, slot, w, id, join) in fresh.iter().filter(|f| f.0 == e) {
                                        od.tracks.recs_mut()[slot].end[w] = id;
                                        if let Some(j) = join {
                                            od.tracks.recs_mut()[slot].join[w] = j;
                                        }
                                    }
                                }
                            }
                        }
                    } else {
                        ops.push(Op::Edge { id: e, data: Some(d) });
                    }
                }
                ops.extend(conns.into_iter().map(|(node, conns)| Op::Conns { node, conns }));
            }
        }
        Ok(done)
    }

    /// T-4674: `bundle_ends`' parting at end `w` (node `node`) of route piece `piece`: back along it a new node where the
    /// drawn piece ends, and from there to the node one piece per run of `runs` (ranges of the drawn tracks left to right
    /// looking out from the node, each run onto tracks side by side), linked at both ends: to the drawn tracks at the new
    /// node, to the picked tracks (`places`, their ids `targets`) at the node, where `base` are the node's pairs before.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn part_route(&mut self, ops: &mut Vec<Op>, (piece, w, node): (u32, usize, u32), places: &[(usize, f64)], targets: &[u32], runs: &[(usize, usize)], base: Vec<(u32, u32)>, ids: &mut u32, nodes: &mut Vec<u32>, edges: &mut Vec<u32>) -> Result<(), Issue> {
        let k = places.len();
        let slot = |i: usize, n: usize| if w == 0 { i } else { n - 1 - i };
        let refuse = || Issue::StrokeTooShort { node };
        // each run's S: from the drawn tracks' places to the picked tracks', at the route's speed
        let drawn_at = |i: usize| ((k as f64 - 1.0) / 2.0 - i as f64) * self.route_pitch;
        let shift = |&(i0, i1): &(usize, usize)| ((i0..i1).map(|i| places[i].1 - drawn_at(i)).sum::<f64>() / (i1 - i0) as f64).abs();
        let v = self.route_kind_of(k as u8).v_cap().min(geom::curve_speed(self.route_cap));
        let want = runs.iter().map(|r| geom::s_len(shift(r), v)).fold(0.0, f64::max);
        let least = runs.iter().map(|r| geom::s_len(shift(r), 40.0 / 3.6)).fold(0.0, f64::max);
        // (every id taken while `ops` is sketched in so a prior sketch's undo can't hand back the route's own ids)
        let inv = self.w.sketch(Op::Batch(ops.clone()), false).map_err(|errs| errs.into_iter().next().unwrap_or_else(refuse))?;
        let len = self.w.net.edge_len[piece as usize];
        let (p, half) = (self.w.net.alloc_node(), self.w.net.alloc_edge());
        let more: Vec<u32> = (1..runs.len()).map(|_| self.w.net.alloc_edge()).collect();
        let room = len - BRANCH_CLEAR;
        let l = if want <= room {
            Some(want)
        } else if least <= room {
            Some(room)
        } else {
            None
        };
        let split_on_ramp = l.is_some_and(|l| {
            let split_s = if w == 0 { l } else { len - l };
            let v = self.w.net.edge_vertices(piece);
            let f = geom::with_ramps(self.w.net.edge_ramps(piece), || self.w.net.fit(&v));
            geom::on_ramp(&f.vert, split_s - 1.0, split_s + 1.0)
        });
        self.w.unsketch(inv);
        nodes.push(p);
        edges.push(half);
        edges.extend(&more);
        let Some(l) = l else {
            return Err(refuse());
        };
        if split_on_ramp {
            return Err(Issue::SplitRamp { edge: piece });
        }
        let split = Op::Split { edge: piece, s: if w == 0 { l } else { len - l }, node: p, new_edge: half };
        let mut trial = ops.clone();
        trial.push(split.clone());
        let (first, second) = match self.w.sketch(Op::Batch(trial), false) {
            Ok(inv) => {
                let got = (self.w.net.edge_data(piece), self.w.net.edge_data(half));
                self.w.unsketch(inv);
                match got {
                    (Some(a), Some(b)) => (a, b),
                    _ => return Err(refuse()),
                }
            }
            Err(errs) => return Err(errs.into_iter().next().unwrap_or_else(refuse)),
        };
        // the split keeps `piece` from its end a: the half at the node is the other one where the node is its end b
        // (the far half meets the new node at its end `w` too, the runs at their other end)
        let ((near_id, near), (far_id, mut far)) = if w == 1 { ((half, second), (piece, first)) } else { ((piece, first), (half, second)) };
        let mut fresh = || {
            *ids += 1;
            *ids - 1
        };
        let mut at_p = vec![];
        let mut at_q = base;
        let mut laid = vec![];
        for (r, &(i0, i1)) in runs.iter().enumerate() {
            let m = i1 - i0;
            let mut d = EdgeData { tracks: Tracks::new(m as u8), bundle: Default::default(), ..near.clone() };
            for j in 0..m {
                let i = i0 + j;
                let (to_p, to_q) = (fresh(), fresh());
                let rec = &mut d.tracks.recs_mut()[slot(j, m)];
                rec.join = [Join::Link; 2];
                (rec.end[1 - w], rec.end[w]) = (to_p, to_q);
                let back = fresh();
                far.tracks.recs_mut()[slot(i, k)].end[w] = back;
                at_p.push((back.min(to_p), back.max(to_p)));
                at_q.push((to_q.min(targets[i]), to_q.max(targets[i])));
            }
            laid.push((if r == 0 { near_id } else { more[r - 1] }, d));
        }
        ops.push(split);
        ops.push(Op::Edge { id: far_id, data: Some(far) });
        for (id, d) in laid {
            if !self.route_pieces.contains(&id) {
                self.route_pieces.push(id);
            }
            ops.push(Op::Edge { id, data: Some(d) });
        }
        if !self.route_pieces.contains(&far_id) {
            self.route_pieces.push(far_id);
        }
        ops.push(Op::Conns { node: p, conns: at_p });
        ops.push(Op::Conns { node, conns: at_q });
        Ok(())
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
                let p = &net.node_ports[n as usize];
                let mut best: Option<(f64, bool, bool, u8, TrackPick)> = None;
                for (j, &c) in p.ends().iter().enumerate() {
                    if net.linked_onto(n, p, j).is_some() {
                        continue;
                    }
                    let (e, which) = (c >> 1, (c & 1) as usize);
                    let (pcs, len) = (net.edge_pieces(e), net.edge_len[e as usize]);
                    if pcs.is_empty() {
                        continue;
                    }
                    let h = if which == 0 { geom::pos_at(pcs, 0.0).2 } else { geom::pos_at(pcs, len).2 + PI };
                    let across = !has_dir || (h - dir_to).cos() <= 0.0;
                    let ab = if which == 0 { h } else { h - PI };
                    let s_end = if which == 0 { 0.0 } else { len };
                    let recs = net.edge_recs[e as usize].recs();
                    let n_tr = recs.len() as u8;
                    let mut on_piece: Vec<(f64, u8, f64, bool)> = recs
                        .iter()
                        .map(|rec| {
                            let off_m = net.track_off_at(e, rec.key, s_end);
                            let off = off_m * k;
                            let (x, y) = (nx - off * ab.sin(), ny + off * ab.cos());
                            ((x - pt[0]).hypot(y - pt[1]), rec.key, off_m, matches!(rec.join[which], Join::Loose | Join::Link))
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
