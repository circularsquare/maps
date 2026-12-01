//! The drawing tool: routes, previews and reshaping a blueprint edge.

use super::*;
use crate::track::net::conns::{nearest_pairs, MeetEnd};
use crate::track::net::{PlatformAt, PlatformsAt};
use crate::track::tracks::MAX_TRACKS;

/// T-4877: pieces a station's move joined into another (`clear_station_ops`): the piece that went, the one it joined, and
/// whether it ran against that one (its slots and ways turn).
pub(super) type Remap = Vec<(u32, u32, bool)>;

/// T-4877: piece `e` as it is after the joins of `remap`, and whether the joined piece runs against it.
pub(super) fn remapped(mut e: u32, remap: &Remap) -> (u32, bool) {
    let mut turned = false;
    for &(o, k, flip) in remap {
        if e == o {
            (e, turned) = (k, turned != flip);
        }
    }
    (e, turned)
}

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

#[wasm_bindgen]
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
        self.flyover_fell_back = 0;
        self.route_flying = flying;
        self.join_at = self.route_join.take().unwrap_or([f64::NAN; 4]);
        (self.route_join_out, self.route_pieces, self.route_bundle) = ([0; 2], vec![], false);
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

    /// T-3974: single track drawn with no corners from one track of a piece of two or more to the track beside it, both
    /// ends inside that piece, is a crossover (`crossover_ops`). Each end's track is the one under the pointer's join
    /// point (`set_route_join`), else under the click. None for any other route, tracks not side by side included,
    /// which is drawn as before.
    fn drawn_crossover(&mut self, ends: &[f64], pis: &[f64], tracks: u8) -> Option<Result<(Op, Vec<Pi>, Vec<u32>, Vec<u32>), Issue>> {
        if tracks != 1 || !pis.is_empty() {
            return None;
        }
        let (End::Edge { e, x: xa, y: ya }, End::Edge { e: eb, x: xb, y: yb }) = (end_from(&ends[0..5]), end_from(&ends[5..10])) else { return None };
        let net = &self.w.net;
        if e != eb || !net.edge_ok(e) || net.edge_recs[e as usize].n() < 2 {
            return None;
        }
        let n = net.edge_recs[e as usize].n();
        let at = self.join_at;
        let slot = |k: usize, x: f64, y: f64| {
            let s = net.project(e, x, y).0;
            let pt = if at[2 * k].is_finite() && at[2 * k + 1].is_finite() { [at[2 * k], at[2 * k + 1]] } else { [x, y] };
            (s, self.pointer_slot(e, s, pt).round().clamp(0.0, n as f64 - 1.0) as usize)
        };
        let ((sa, from), (sb, to)) = (slot(0, xa, ya), slot(1, xb, yb));
        if from.abs_diff(to) != 1 {
            return None;
        }
        Some(self.crossover_ops(e, [sa, sb], [from, to]))
    }

    /// T-3974: the ops laying a crossover on piece `e` from chainage `clicks[0]` on `slots[0]` to `clicks[1]` on
    /// `slots[1]` (`TrackApi::plan_crossover` in `wasm/crossovers.rs`), with the drawing tool's route fields set.
    fn crossover_ops(&mut self, e: u32, clicks: [f64; 2], slots: [usize; 2]) -> Result<(Op, Vec<Pi>, Vec<u32>, Vec<u32>), Issue> {
        let p = self.plan_crossover(e, clicks, slots, 0, false)?;
        self.route_pieces = vec![p.single];
        self.route_junctions = p.ends.to_vec();
        self.route_end = p.ends[1].0;
        self.route_join_out = [3, 3];
        self.route_arc.clear();
        self.route_bridged.clear();
        self.route_express.clear();
        self.bridge_refused = false;
        Ok((Op::Batch(p.ops), p.verts, p.nodes, p.edges))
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
        let (a, from_a) = branch_end(net, a, toward_a)?;
        let a = split_room(net, a, toward_a);
        on_ramp_end(net, a)?;
        // Both ends on one edge: the second split must name the half it falls in.
        let first_split = if let End::Edge { e, x, y } = a { Some((e, self.w.net.project(e, x, y).0)) } else { None };
        let mut ra = self.resolve(a, None, &mut new_nodes, &mut new_edges)?;
        leave_away(&mut ra, from_a);
        let toward_b = pis.last().map_or((ra.x, ra.y), |p| (p.x, p.y));
        let (b, from_b) = match branch_end(&self.w.net, b, toward_b) {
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
        // T-4727, T-5091: a route carrying on from track(s) off the centre line (a single off a double or wider piece,
        // or adjacent tracks off a wider piece / shifted piece) is laid in those tracks' frame (`sa`, `sb`), and its
        // centre line is that moved `shift` m to the right, so it leaves each node on the node's heading; curves keep
        // the least radius on the centre line
        self.route_shift = if !quad && !self.beside_on && tram_leads.is_none() { self.route_shift_of(&ra, &rb, &pis, lift, tracks) } else { 0.0 };
        let shift = self.route_shift;
        let cap = if shift != 0.0 { cap.max(r_min + shift.abs()) } else { cap };
        let sa = on_track(&ra, shift, pis.first().map_or((rb.x, rb.y), |p| (p.x, p.y)), scaled);
        let sb = on_track(&rb, -shift, pis.last().map_or((ra.x, ra.y), |p| (p.x, p.y)), scaled);
        let mut verts: Vec<Pi> = vec![Pi::new(sa.x, sa.y, 0.0, sa.level)];
        let next_a = pis.first().map_or((sb.x, sb.y), |p| (p.x, p.y));
        let beside_on = self.beside_on;
        let plain = |r: &Resolved, toward| lead_in(r, toward, scaled, cap).filter(|_| !beside_on);
        let (lead_a, lead_b) = tram_leads.unwrap_or_else(|| end_leads(|t| plain(&sa, t), |t| plain(&sb, t), (sa.x, sa.y), (sb.x, sb.y), &pis));
        let tangent = through && rb.dirs.is_empty() && (!quad || beside_a.is_some()) && !self.beside_on;
        if let (true, Some(dir)) = (tangent, nearer_dir(&sa, next_a)) {
            let (pi, circle) = tangent_arc(sa.x, sa.y, sa.level, sb.level, dir, next_a, scaled, cap);
            if let Some(c) = circle {
                self.route_arc = c.to_vec();
            }
            match pi {
                Ok(p) => verts.extend(p),
                Err(()) => {
                    self.release(&new_nodes, &new_edges);
                    return Err(Issue::Geom { edge: u32::MAX, issue: GeomIssue::Reversal(1) });
                }
            }
        } else if let Some(p) = lead_a {
            verts.push(p);
        }
        let first_click = verts.len();
        verts.extend_from_slice(&pis);
        if let Some(p) = lead_b {
            verts.push(p);
        }
        verts.push(Pi::new(sb.x, sb.y, 0.0, sb.level));
        // T-817: the corners made here; T-3121: under 160 the clicked ones too, so every curve follows the
        // target; T-3421: and over 160, so a clicked corner keeps the target's speed
        let made: Vec<usize> = (1..verts.len() - 1).collect();
        design_radii(&mut verts, &made, cap, scaled);
        // (the route as laid on its track, which each end's join and pick below read, as `route_shift_of` did)
        let mut laid = None;
        if shift != 0.0 {
            let Some(mut moved) = moved_left(&verts, -shift, scaled) else {
                self.release(&new_nodes, &new_edges);
                return Err(Issue::Geom { edge: u32::MAX, issue: GeomIssue::Reversal(1) });
            };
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
        if outer_offset_at(tracks as usize, self.route_pitch) > TRACK_PITCH_M / 2.0 + 1e-6 {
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
        // T-3137: which track of double track single track meets at each end
        let seen = laid.unwrap_or_else(|| verts.clone());
        let (at, back) = (self.join_at, seen.iter().rev().copied().collect::<Vec<Pi>>());
        for (k, (r, out, at)) in [(&ra, &seen, (at[0], at[1])), (&rb, &back, (at[2], at[3]))].into_iter().enumerate() {
            let (own, mut theirs) = end_joins(&self.w.net, r, out, at, tracks == 1);
            // T-4668: a single linked to a loose track end there (`link_ends`) leaves the single track already at the node as it is: joining
            // it to a track beside the new one could name the loose track, which connects to nothing
            if tracks == 1 && link_pick(&self.w.net, r, out, at).is_some() {
                theirs.clear();
            }
            self.route_join_out[k] = own;
            let piece = if k == 0 { self.route_pieces.first() } else { self.route_pieces.last() };
            if let Some(Op::Edge { data: Some(d), .. }) = ops.iter_mut().find(|o| matches!(o, Op::Edge { id, .. } if Some(id) == piece)) {
                d.tracks.set_join(k, Join::of_code(own).unwrap_or_default());
            }
            for (c, j) in theirs {
                // T-3609: a piece joined at both its ends by one route (a pair of singles between two
                // doubles) takes both joins in one op
                if let Some(Op::Edge { data: Some(d), .. }) = ops.iter_mut().rev().find(|o| matches!(o, Op::Edge { id, data: Some(_) } if *id == c >> 1)) {
                    d.tracks.set_join((c & 1) as usize, Join::of_code(j).unwrap_or_default());
                } else if let Some(mut d) = self.w.net.edge_data(c >> 1) {
                    d.tracks.set_join((c & 1) as usize, Join::of_code(j).unwrap_or_default());
                    ops.push(Op::Edge { id: c >> 1, data: Some(d) });
                }
            }
        }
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
        // T-4067: a single drawn from a loose track end (or one already linked) across its node links to that end alone;
        // T-4913: the route's other ends at track get their connections saved track to track
        let mut ids = self.w.net.next_end;
        let linked = if tracks == 1 { self.link_ends(&mut ops, [(&ra, &seen, (at[0], at[1])), (&rb, &back, (at[2], at[3]))], &mut ids) } else { [false; 2] };
        // T-4674 / T-4993: the ends meeting a wider or narrower piece across join track to track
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

    /// T-4727, T-5091: how far left of a route's centre line, m looking from its start `ra` to its end `rb` (`pis` the
    /// corners between, `free` the ends on open ground), its tracks run: the midpoint offset of the tracks each other
    /// end carries on (`end_track_off`, 0 on a centre line or at a node with no track, which stays where it is), where
    /// they agree; 0 where they differ, so each end meets its own tracks as before.
    fn route_shift_of(&self, ra: &Resolved, rb: &Resolved, pis: &[Pi], free: [bool; 2], tracks: u8) -> f64 {
        let mut out = vec![Pi::new(ra.x, ra.y, 0.0, ra.level)];
        out.extend_from_slice(pis);
        out.push(Pi::new(rb.x, rb.y, 0.0, rb.level));
        let at = self.join_at;
        let a = (!free[0]).then(|| self.end_track_off(ra, &out, (at[0], at[1]), tracks));
        out.reverse();
        let b = (!free[1]).then(|| -self.end_track_off(rb, &out, (at[2], at[3]), tracks));
        match (a, b) {
            (Some(a), Some(b)) if (a - b).abs() > 0.005 => 0.0,
            (Some(s), _) | (None, Some(s)) => s,
            (None, None) => 0.0,
        }
    }

    /// T-4727, T-5091: where across its node, m left looking out along the route (`out` its corners from there, `at`
    /// the pointer's join point), the tracks lie that a `tracks`-track route drawn from route end `r` carries on:
    /// for single track, the track end it links to (`link_pick`), the track of a piece of 3 or more it joins
    /// (`bundle_ends`), the track of double track its join names (`end_joins`), or a shifted single's base offset;
    /// for 2 or more tracks, the midpoint of adjacent tracks picked on a wider piece (`bundle_ends`) or of an already
    /// shifted piece of the same track count; 0 for none or a non-adjacent split.
    fn end_track_off(&self, r: &Resolved, out: &[Pi], at: (f64, f64), tracks: u8) -> f64 {
        let net = &self.w.net;
        if r.dirs.is_empty() || r.dirs.len() > 2 || out.len() < 2 {
            return 0.0;
        }
        let k = tracks as usize;
        if k == 1 {
            // (track `key` of piece `e`, its offset looking out from the node across its end `w` there)
            let across = |e: u32, key: u8, w: u32| {
                let off = net.piece_tracks(e).map(|t| net.track(t)).find(|t| t.key == key).map_or(0.0, |t| t.off as f64);
                if w == 1 { off } else { -off }
            };
            if let Some((c, slot)) = link_pick(net, r, out, at) {
                return across(c >> 1, net.edge_recs[(c >> 1) as usize].recs()[slot].key, c & 1);
            }
        }
        if r.ops.is_empty() && net.node_ok(r.node) {
            if let Some(p) = end_pick(net, r, out, at, k).filter(|p| k >= 2 || net.edge_recs[p.edge as usize].n() >= 3) {
                let adjacent = p.slots.windows(2).all(|w| w[0].0.abs_diff(w[1].0) == 1);
                return if adjacent && !p.slots.is_empty() { (p.slots[0].1 + p.slots[p.slots.len() - 1].1) / 2.0 } else { 0.0 };
            }
        }
        let (th, _) = leaving(net, r, out);
        let split = r.ops.iter().find_map(|o| if let Op::Split { edge, s, .. } = o { Some((*edge, *s)) } else { None });
        // the piece ends there: the piece, its heading a to b there, and whether it lies across the node from the route
        let ends: Vec<(u32, f64, bool)> = match split {
            Some((e, s)) => vec![(e, geom::pos_at(net.edge_pieces(e), s.clamp(0.0, net.edge_len[e as usize])).2, true)],
            None if net.node_ok(r.node) => net.node_ports[r.node as usize]
                .ends()
                .iter()
                .filter(|&&c| !net.edge_pieces(c >> 1).is_empty())
                .map(|&c| {
                    let (e, w) = (c >> 1, c & 1);
                    let h = geom::pos_at(net.edge_pieces(e), if w == 0 { 0.0 } else { net.edge_len[e as usize] }).2;
                    (e, h, ((if w == 0 { h } else { h + PI }) - th).cos() < 0.0)
                })
                .collect(),
            None => vec![],
        };
        if k == 1 {
            let own = end_joins(net, r, out, at, true).0;
            if own == 1 || own == 2 {
                let h = net.join_reach(ends.iter().filter(|x| x.2 && net.edge_tracks[x.0 as usize] >= 2).map(|x| x.0));
                return if own == 1 { h } else { -h };
            }
            // single track with a base offset of its own: the route starts on its track
            return ends
                .iter()
                .find_map(|&(e, h, _)| match net.edge_recs[e as usize].recs() {
                    [t] => t.off.map(|c| c as f64 / 100.0 * (th - h).cos().signum()),
                    _ => None,
                })
                .unwrap_or(0.0);
        }
        // T-5091: a shifted piece of the same track count carries on along its tracks' midpoint
        ends.iter()
            .find_map(|&(e, h, across)| {
                if !across || net.edge_tracks[e as usize] != tracks {
                    return None;
                }
                let (lo, hi) = net.piece_tracks(e).map(|t| net.track(t).off as f64).fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), o| (lo.min(o), hi.max(o)));
                let mid = (lo + hi) / 2.0;
                (lo.is_finite() && mid.abs() > 1e-4).then(|| mid * (th - h).cos().signum())
            })
            .unwrap_or(0.0)
    }

    /// T-4067: a single route's ends (start, end: its resolved end, its corners out from there, the pointer's join
    /// point) each linked by hand (`Join::Link`) to the track end across its node the pointer picks where that one
    /// connects to nothing (`Join::Loose`) or is linked already (a second single then pairs with it too, a turnout): the route's end piece and that track's record in `ops`, the node converted first
    /// (`Network::convert_node`, T-4826), its pairs set with the new end's. Other ends are left as `end_joins` made them.
    /// Takes new ids from `ids` on; returns which of the two ends it linked.
    fn link_ends(&mut self, ops: &mut Vec<Op>, ends: [(&Resolved, &Vec<Pi>, (f64, f64)); 2], ids: &mut u32) -> [bool; 2] {
        let mut next = *ids;
        let mut linked = [false; 2];
        let mut conns: Vec<(u32, Vec<(u32, u32)>)> = vec![];
        for (k, (r, out, at)) in ends.into_iter().enumerate() {
            let net = &self.w.net;
            let Some((c, slot)) = link_pick(net, r, out, at) else { continue };
            // (a piece this route splits is laid again by the split: leave it unlinked)
            if ops.iter().any(|o| matches!(o, Op::Split { edge, .. } if *edge == c >> 1)) {
                continue;
            }
            let (e, end) = (c >> 1, (c & 1) as usize);
            let node = net.end_node(e, end as u32);
            // (both ends of a route linked at one node: the first holds, the second stays as `end_joins` made it)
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
            self.route_join_out[k] = 3;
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

    /// T-4913 (notes/T-4913.md): the route's ends where it meets track across them, other than those `link_ends` linked
    /// (`skip`), get their connections saved track to track: a split's halves carry on slot to slot, a node's own ends
    /// keep what they connected before (`Network::convert_node`), and each drawn track (`drawn`, the route's pieces)
    /// joins the nearest track across each way (`nearest_pairs`), a single toward its Left or Right join
    /// (`route_join_out`). That is at a split, at a node of two piece ends or more, and for a single picking a track of
    /// a double's end; a plain joint is left to `Auto`'s slot by slot, a wider or narrower piece's end to stage G
    /// (T-4674). Each end without an id gets one from `ids` on; the records are written as the edit leaves them, after
    /// its other ops.
    fn pair_route_ends(&mut self, ops: &mut Vec<Op>, ends: [(&Resolved, &[Pi]); 2], drawn: &[u32], tracks: u8, ids: &mut u32, skip: [bool; 2]) {
        struct Meet {
            node: u32,
            halves: Option<[u32; 2]>,
            base: Vec<(u32, u32)>,
            lean: f64,
        }
        let mut meets: Vec<Meet> = vec![];
        for (k, (r, out)) in ends.into_iter().enumerate() {
            let net = &self.w.net;
            if skip[k] || r.dirs.is_empty() || r.dirs.len() > 2 || out.len() < 2 {
                continue;
            }
            let halves = r.ops.iter().find_map(|o| match o {
                Op::Split { edge, node, new_edge, .. } if *node == r.node => Some([*edge, *new_edge]),
                _ => None,
            });
            let ports = if net.node_ok(r.node) { net.node_ports[r.node as usize].n } else { 0 };
            let own = if tracks == 1 { self.route_join_out[k] } else { 0 };
            if halves.is_none() && ports < 2 && !(ports == 1 && matches!(own, 1 | 2)) {
                continue;
            }
            // (looking out along the route: its Left or Right join, else the side it bends to)
            let (_, mine) = leaving(net, r, out);
            let lean = match own {
                1 => 1.0,
                2 => -1.0,
                _ if mine > STRAIGHT_ON_M => 1.0,
                _ if mine < -STRAIGHT_ON_M => -1.0,
                _ => 0.0,
            };
            // what the node's own ends connect before the route is there
            let mut base = net.conns_at(r.node).to_vec();
            if halves.is_none() {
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
            meets.push(Meet { node: r.node, halves, base, lean });
        }
        if meets.is_empty() {
            return;
        }
        // the ends as the edit leaves them
        let Ok(inv) = self.w.sketch(Op::Batch(ops.clone()), false) else { return };
        let net = &self.w.net;
        let mut fresh: Vec<(u32, usize, usize, u32)> = vec![];
        let mut conns: Vec<(u32, Vec<(u32, u32)>)> = vec![];
        for m in meets {
            let mut at = net.meet_ends(m.node, drawn);
            for (x, e, slot, w) in at.iter_mut() {
                if x.id == 0 {
                    (x.id, *ids) = (*ids, *ids + 1);
                    fresh.push((*e, *slot, *w, x.id));
                }
            }
            let mut pairs = m.base;
            if let Some(h) = m.halves {
                for (x, _, slot, _) in at.iter().filter(|t| t.1 == h[0]) {
                    pairs.extend(at.iter().filter(|t| t.1 == h[1] && t.2 == *slot && t.0.side != x.side).map(|t| (x.id.min(t.0.id), x.id.max(t.0.id))));
                }
            }
            let ends: Vec<MeetEnd> = at.iter().map(|t| t.0).collect();
            pairs.extend(nearest_pairs(&ends, m.lean, net.right_hand));
            conns.push((m.node, pairs));
        }
        let mut laid: Vec<(u32, EdgeData)> = vec![];
        for &(e, slot, w, id) in &fresh {
            if !laid.iter().any(|l| l.0 == e) {
                let Some(d) = net.edge_data(e) else { continue };
                laid.push((e, d));
            }
            if let Some(l) = laid.iter_mut().find(|l| l.0 == e) {
                l.1.tracks.recs_mut()[slot].end[w] = id;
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
                            for &(_, slot, w, id) in fresh.iter().filter(|f| f.0 == e) {
                                od.tracks.recs_mut()[slot].end[w] = id;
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
        self.route_bundle = false;
        self.preview_dots.clear();
        for (end_k, (r, out)) in ends.into_iter().enumerate() {
            let net = &self.w.net;
            if skip[end_k] || r.dirs.is_empty() || r.dirs.len() > 2 || out.len() < 2 {
                continue;
            }
            // T-4993: `end_station_shift` moves a dead-end station's bare end out to a new node on a stub of the same
            // piece; read the original end from `net` and write the pairs on the stub's new end.
            let shifted = (!r.ops.is_empty() && !net.node_ok(r.node) && !r.ops.iter().any(|o| matches!(o, Op::Split { .. })))
                .then(|| {
                    r.ops.iter().find_map(|o| match o {
                        Op::Edge { id, data: Some(d) } if d.a == r.node || d.b == r.node => {
                            let (sw, orig) = if d.a == r.node { (0usize, d.b) } else { (1, d.a) };
                            net.node_ok(orig).then_some((*id, sw, orig))
                        }
                        _ => None,
                    })
                })
                .flatten();
            if shifted.is_none() && (!r.ops.is_empty() || !net.node_ok(r.node)) {
                continue;
            }
            // the route's piece ending here, and which of its ends that is
            let Some((piece, w)) = ops.iter().rev().find_map(|o| match o {
                Op::Edge { id, data: Some(d) } if self.route_pieces.contains(id) && (d.a == r.node || d.b == r.node) => Some((*id, if d.a == r.node { 0usize } else { 1 })),
                _ => None,
            }) else {
                continue;
            };
            let slot = |i: usize, n: usize| if w == 0 { i } else { n - 1 - i };
            let node = r.node;
            if let Some(pick) = shifted.is_none().then(|| end_pick(net, r, out, (self.join_at[2 * end_k], self.join_at[2 * end_k + 1]), k)).flatten() {
                if k == 1 && net.edge_recs[pick.edge as usize].n() < 3 {
                    continue;
                }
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
                if k == 1 {
                    self.route_join_out[end_k] = 3;
                }
                self.route_bundle = true;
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
        let refuse = || Issue::NoRoomToSpread { node };
        // each run's S: from the drawn tracks' places to the picked tracks', at the route's speed
        let drawn_at = |i: usize| ((k as f64 - 1.0) / 2.0 - i as f64) * self.route_pitch;
        let shift = |&(i0, i1): &(usize, usize)| ((i0..i1).map(|i| places[i].1 - drawn_at(i)).sum::<f64>() / (i1 - i0) as f64).abs();
        let v = self.route_kind_of(k as u8).v_cap().min(geom::curve_speed(self.route_cap));
        let want = runs.iter().map(|r| geom::s_len(shift(r), v)).fold(0.0, f64::max);
        let least = runs.iter().map(|r| geom::s_len(shift(r), 40.0 / 3.6)).fold(0.0, f64::max);
        // (every id taken while `ops` is sketched in so a prior sketch's undo can't hand back the route's own ids)
        let inv = self.w.sketch(Op::Batch(ops.clone()), false).map_err(|_| refuse())?;
        let len = self.w.net.edge_len[piece as usize];
        let (p, half) = (self.w.net.alloc_node(), self.w.net.alloc_edge());
        let more: Vec<u32> = (1..runs.len()).map(|_| self.w.net.alloc_edge()).collect();
        self.w.unsketch(inv);
        nodes.push(p);
        edges.push(half);
        edges.extend(&more);
        let room = len - BRANCH_CLEAR;
        let l = if want <= room {
            want
        } else if least <= room {
            room
        } else {
            return Err(refuse());
        };
        let split = Op::Split { edge: piece, s: if w == 0 { l } else { len - l }, node: p, new_edge: half };
        let mut trial = ops.clone();
        trial.push(split.clone());
        let read = match self.w.sketch(Op::Batch(trial), false) {
            Ok(inv) => {
                let got = (self.w.net.edge_data(piece), self.w.net.edge_data(half));
                self.w.unsketch(inv);
                got
            }
            Err(_) => (None, None),
        };
        let (Some(first), Some(second)) = read else { return Err(refuse()) };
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

    pub(super) fn resolve(&mut self, end: End, other_split: Option<(u32, f64)>, nodes: &mut Vec<u32>, edges: &mut Vec<u32>) -> Result<Resolved, Issue> {
        let net = &self.w.net;
        match end {
            End::Free { x, y, level } => {
                let node = self.w.net.alloc_node();
                nodes.push(node);
                Ok(Resolved { node, x, y, level, dirs: vec![], new_junction: false, double: false, ops: vec![Op::Node { id: node, data: Some(NodeData { x, y, level, flying: false }) }] })
            }
            End::Node(n) => {
                if !net.node_ok(n) {
                    return Err(Issue::NoSuchNode { node: n });
                }
                let i = n as usize;
                let p = &net.node_ports[i];
                let h = net.node_heading[i];
                let dirs = match p.n {
                    0 => vec![],
                    // A track end: carry on away from the track that is there.
                    1 => vec![if p.side[0] == 1 { h + PI } else { h }],
                    _ => vec![h, h + PI],
                };
                Ok(Resolved { node: n, x: net.node_x[i], y: net.node_y[i], level: net.node_level[i], dirs, new_junction: p.n == 2 && net.platform_len(i as u32) == 0, double: p.ends().iter().any(|&c| net.edge_tracks[(c >> 1) as usize] == 2), ops: vec![] })
            }
            End::Edge { e, x, y } => {
                if !net.edge_ok(e) {
                    return Err(Issue::NoSuchEdge { edge: e });
                }
                let (mut s, _) = net.project(e, x, y);
                let mut target = e;
                let (nd, _, _) = net.split_plan(e, s)?;
                let heading = geom::pos_at(net.edge_pieces(e), net.project(e, nd.x, nd.y).0).2;
                if let Some((oe, os)) = other_split {
                    if oe == e {
                        // The first split keeps `e` for 0..os; anything beyond is in its new half.
                        let (snd, _, _) = net.split_plan(e, os)?;
                        let os = net.project(e, snd.x, snd.y).0;
                        if s > os {
                            target = u32::MAX; // patched below, once the first split's edge id is known
                            s -= os;
                        }
                    }
                }
                let double = net.edge_tracks[e as usize] == 2;
                let node = self.w.net.alloc_node();
                let new_edge = self.w.net.alloc_edge();
                nodes.push(node);
                edges.push(new_edge);
                if target == u32::MAX {
                    // The first end's split created edges[0] (its new half).
                    target = edges[0];
                }
                Ok(Resolved { node, x: nd.x, y: nd.y, level: nd.level, dirs: vec![heading, heading + PI], new_junction: true, double, ops: vec![Op::Split { edge: target, s, node, new_edge }] })
            }
        }
    }

    /// Track drawn on from a station at a dead end (T-1667): that platform runs back from the node,
    /// a through one is centred on it, so the station would move half a platform. Instead the
    /// station's node moves back to the platform's middle, keeping its id (stops, names), and a new
    /// plain node just past the old end takes the route. The ops, that node and where it is; None
    /// for any other node, or where the edge cannot be split there.
    pub(super) fn end_station_shift(&mut self, n: u32, nodes: &mut Vec<u32>, edges: &mut Vec<u32>) -> Option<(Vec<Op>, u32, f64, f64)> {
        let net = &self.w.net;
        let i = n as usize;
        if !net.node_ok(n) || net.platform_len(i as u32) == 0 || net.node_ports[i].n != 1 {
            return None;
        }
        let c = net.node_ports[i].ends()[0];
        let (e, at_b) = (c >> 1, c & 1 == 1);
        if net.edge_a[e as usize] == net.edge_b[e as usize] {
            return None;
        }
        let (half, len) = (net.platform_len(i as u32) as f64 / 2.0, net.edge_len[e as usize]);
        let (mut nd, mut first, mut second) = net.split_plan(e, if at_b { len - half } else { half }).ok()?;
        let mut old = net.node_data(n)?;
        nd.level = old.level;
        // the stub runs on straight past the old end until the platform clears its far node by
        // the 1 m `check_station` wants (a split snapped toward the end leaves it shorter)
        let stub_len = if at_b { len - net.project(e, nd.x, nd.y).0 } else { net.project(e, nd.x, nd.y).0 };
        let on = (half + 1.5 - stub_len).max(0.0) + 0.5;
        let inner = if at_b { second.pis.last() } else { first.pis.first() }.map_or((nd.x, nd.y), |p| (p.x, p.y));
        let (dx, dy) = (old.x - inner.0, old.y - inner.1);
        let d = dx.hypot(dy);
        if d < 1e-6 {
            return None;
        }
        (old.x, old.y) = (old.x + dx / d * on, old.y + dy / d * on);
        let (m, e2) = (self.w.net.alloc_node(), self.w.net.alloc_edge());
        nodes.push(m);
        edges.push(e2);
        // `e` keeps the part the station's lines run on, ending at `n`; `e2` is the stub past it
        let (keep, stub) = if at_b {
            (first.b, second.a, second.b) = (n, n, m);
            (first, second)
        } else {
            (first.a, first.b, second.a) = (m, n, n);
            (second, first)
        };
        let ops = vec![Op::Node { id: m, data: Some(old.clone()) }, Op::Node { id: n, data: Some(nd) }, Op::Edge { id: e, data: Some(keep) }, Op::Edge { id: e2, data: Some(stub) }];
        Some((ops, m, old.x, old.y))
    }

    /// T-4877: the ops that move station `m`, a node where pieces of different track counts meet, onto piece `w` (the one
    /// with more tracks) as an anchor, clear of the joint: its platforms could not be tied to tracks there. `m` keeps its id
    /// (stops, names, picks, complexes are keyed by it) and stands at the platforms' middle on `w`, half a platform and
    /// 1.5 m from the joint; a new plain node takes the joint (the second value; the caller releases it where the edit does
    /// not go through). Lines over `w` are written in parts at the new cut, those that stop at `m` routed again. No pieces
    /// are joined: a piece too short for the platform is left to `check_anchor` (PlatformJoint and the like).
    pub(super) fn clear_station_ops(&mut self, m: u32, w: u32) -> Result<(Vec<Op>, u32, Remap), Issue> {
        let bad = Issue::PlatformJoint { node: m };
        let net = &self.w.net;
        if !net.node_ok(m) || net.platform_len(m) == 0 || net.anchor_of(m).is_some() || net.node_ports[m as usize].n != 2 {
            return Err(bad);
        }
        let p = net.node_ports[m as usize];
        let Some(kw) = (0..2).find(|&k| p.end[k] >> 1 == w) else { return Err(bad) };
        let v = p.end[1 - kw] >> 1;
        if v == w || net.edge_a[w as usize] == net.edge_b[w as usize] || !net.edge_ok(w) || !net.edge_ok(v) {
            return Err(bad);
        }
        // the pieces beyond `w` that the platform would stand over join it first, as for a station placed there
        let (half, len) = (net.platform_len(m) as f64 / 2.0, net.edge_len[w as usize]);
        let at = if p.end[kw] & 1 == 0 { half + 1.5 } else { len - half - 1.5 };
        let joins = self.unjoin_near(w, at.clamp(0.0, len), half + 2.0).map_or(vec![], |x| x.0);
        // where each piece that goes ran, to say which way its slots and ways turn in the joined one
        let gone: Vec<(u32, [(f64, f64); 2])> = joins
            .iter()
            .filter_map(|o| match o {
                Op::Edge { id, data: None } => Some((*id, [net.edge_a[*id as usize], net.edge_b[*id as usize]].map(|n| (net.node_x[n as usize], net.node_y[n as usize])))),
                _ => None,
            })
            .collect();
        let inv = match joins.as_slice() {
            [] => None,
            _ => Some(self.w.sketch(Op::Batch(joins.clone()), false).map_err(|e| e.into_iter().next().unwrap_or(Issue::PlatformJoint { node: m }))?),
        };
        let net = &self.w.net;
        let remap: Remap = gone.iter().map(|(o, ends)| (*o, w, net.project(w, ends[0].0, ends[0].1).0 > net.project(w, ends[1].0, ends[1].1).0)).collect();
        let j = self.w.net.alloc_node();
        let r = self.clear_on(m, [w, v], kw, j);
        if let Some(inv) = inv {
            self.w.unsketch(inv);
        }
        if r.is_err() {
            self.w.net.release_node(j);
        }
        r.map(|ops| (joins.into_iter().chain(ops).collect(), j, remap))
    }

    fn clear_on(&mut self, m: u32, [w, v]: [u32; 2], kw: usize, j: u32) -> Result<Vec<Op>, Issue> {
        let net = &self.w.net;
        let bad = Issue::PlatformJoint { node: m };
        let (Some(mut sd), Some(old), Some(mut ow), Some(mut ov)) = (net.station_data(m), net.node_data(m), net.edge_data(w), net.edge_data(v)) else { return Err(bad) };
        let p = net.node_ports[m as usize];
        let wend = p.end[kw] & 1;
        let (half, len) = (net.platform_len(m) as f64 / 2.0, net.edge_len[w as usize]);
        let from_joint = |s: f64| if wend == 0 { s } else { len - s };
        // the middle: half a platform and 1.5 m from the joint, on by 2 m where the split's snap fell short of the joint
        let mut s = from_joint(half + 1.5);
        let (nd, mid) = loop {
            let (nd, _, _) = net.split_plan(w, s.clamp(0.0, len)).map_err(|_| Issue::PlatformNotLevel { node: m })?;
            let mid = (net.project(w, nd.x, nd.y).0 * 1000.0).round() / 1000.0;
            if from_joint(mid) >= half + 1.0 || from_joint(s) > half + 6.0 {
                break (nd, mid);
            }
            s += if wend == 0 { 2.0 } else { -2.0 };
        };
        let th = geom::pos_at(net.edge_pieces(w), mid.clamp(0.0, len)).2;
        let flipped = (net.node_heading[m as usize] - th).cos() < 0.0;
        let keys: Vec<u8> = net.edge_recs[w as usize].recs().iter().map(|r| r.key).collect();
        // slot as the node counts it (looking along its axis, from the left) to the piece's
        let as_is = (p.side[kw] == 1) == (wend == 0);
        let by_slot = sd.at.axis.iter().any(|a| a.is_some());
        if by_slot {
            let on = |a: &PlatformAt| match a {
                PlatformAt::Slot(s) => keys.get(if as_is { *s as usize } else { keys.len().wrapping_sub(1 + *s as usize) }).map(|&key| PlatformAt::On { piece: w, key, mid, face: 0 }),
                _ => None,
            };
            let off = Issue::PlatformOffTrack { node: m };
            let mut axis = [None, None];
            for k in 0..2 {
                axis[k] = match &sd.at.axis[k] {
                    Some(a) => Some(on(a).ok_or(off.clone())?),
                    None => None,
                };
            }
            if flipped {
                axis.swap(0, 1);
            }
            let extra: Option<Vec<PlatformAt>> = sd.at.extra.iter().map(on).collect();
            sd.at = PlatformsAt { axis, extra: extra.ok_or(off)? };
        } else {
            sd.at = net.anchor_at(w, mid, sd.one).into();
        }
        for d in [&mut ow, &mut ov] {
            if d.a == m {
                d.a = j;
            }
            if d.b == m {
                d.b = j;
            }
        }
        let mut ops = vec![Op::Node { id: j, data: Some(old) }, Op::Node { id: m, data: Some(nd) }, Op::Edge { id: w, data: Some(ow) }, Op::Edge { id: v, data: Some(ov) }, Op::Station { node: m, data: Some(sd) }];
        let inv = self.w.sketch(Op::Batch(ops.clone()), false).map_err(|e| e.into_iter().next().unwrap_or(Issue::PlatformJoint { node: m }))?;
        let lines = self.clear_lines(m, w, flipped);
        self.w.unsketch(inv);
        ops.extend(lines?);
        if by_slot {
            crate::track::world::plats_renamed(&self.w.net, &mut ops, |a, side, k| {
                if a != m {
                    return (side, k);
                }
                let slot = if as_is { k as usize } else { keys.len().wrapping_sub(1 + k as usize) };
                (side ^ flipped as u8, keys.get(slot).copied().unwrap_or(k))
            });
        }
        Ok(ops)
    }

    /// T-4877: `clear_station_ops`' line ops, on the net with the move made (`m` now an anchor on `w`, the line records
    /// as they were): a line over `w` has its path in parts at the new cut (`cut_path`), with its kept return; a stop at `m`
    /// that the cut path does not reach (a line ending there, or turning back) is routed again, and refused
    /// (`OneWayNoWay`) where no way is left, unless the line was already broken. The one-way stops at `m` turn with its
    /// platforms where the node's heading and the piece's run opposite ways.
    fn clear_lines(&mut self, m: u32, w: u32, flipped: bool) -> Result<Vec<Op>, Issue> {
        let net = &self.w.net;
        let Some((_, k)) = net.cut_at(m) else { return Err(Issue::PlatformJoint { node: m }) };
        let over = |path: &[PathEntry]| path.iter().any(|&p| path_edge(p) == w);
        let mut ops: Vec<Op> = vec![];
        // (line, its return before the cut, whether it stops at m)
        let mut hit: Vec<(u32, Option<crate::track::net::RoutedBack>, bool)> = vec![];
        for l in 0..net.line_count() as u32 {
            if !net.line_ok(l) || net.line_bus.get(l as usize).is_some_and(|b| b.is_some()) || net.line_ferry.get(l as usize).is_some_and(|f| f.is_some()) {
                continue;
            }
            let Some(mut d) = net.line_data(l) else { continue };
            let back = net.line_back.get(l as usize).cloned().flatten();
            let stops = d.stops.contains(&m);
            if !stops && !over(&d.path) && !back.as_ref().is_some_and(|b| over(&b.path)) {
                continue;
            }
            if flipped {
                d.ones_flipped(|n| n == m);
            }
            d.path = net.cut_path(&d.path, w, k);
            ops.push(Op::Line { id: l, data: Some(d) });
            hit.push((l, back, stops));
        }
        // the lines as cut, so the stops at m are checked and routed on them
        let inv = self.w.sketch(Op::Batch(ops.clone()), false).map_err(|e| e.into_iter().next().unwrap_or(Issue::PlatformJoint { node: m }))?;
        let net = &self.w.net;
        let mut out: Vec<Op> = vec![];
        let mut refused = None;
        for (op, (l, back, stops)) in ops.into_iter().zip(hit) {
            let Op::Line { data: Some(mut d), .. } = op else { continue };
            let once = net.line_runs_once(l);
            let mut rerouted = false;
            if stops && net.check_route(l, &d.stops, &d.path, once).is_err() {
                let new = net.route_hops(&d.stops, net.line_rules(l)).ok().filter(|np| net.check_route(l, &d.stops, np, once || net.runs_once(l, &d.stops, np)).is_ok());
                match new {
                    Some(np) => {
                        d.path = np;
                        rerouted = true;
                    }
                    None if net.line_broken.get(l as usize).copied().unwrap_or(false) => {}
                    None => {
                        refused.get_or_insert(l);
                    }
                }
            }
            out.push(Op::Line { id: l, data: Some(d) });
            // a line set again drops its kept return: put back, in parts where it ran over the piece
            if let (Some(b), false) = (back, rerouted) {
                out.push(Op::Back { id: l, back: Some(crate::track::net::RoutedBack { stops: b.stops.clone(), path: net.cut_path(&b.path, w, k) }) });
            }
        }
        self.w.unsketch(inv);
        match refused {
            Some(line) => Err(Issue::OneWayNoWay { line }),
            None => Ok(out),
        }
    }

    /// T-4877: planning (`plan`, given the pieces that joined another, `Remap`) that asks a station to move (`Issue::StationClear`) with the
    /// move made on a sketch, and planned again on it, until it asks no more. The plan's result and the ops of the moves, to go
    /// before the plan's own; the net is as it was. The new nodes are released where it fails; one that goes ahead is the
    /// caller's to release if the edit then fails (`fresh_nodes`).
    pub(super) fn with_clear<R>(&mut self, mut plan: impl FnMut(&mut Self, &Remap) -> Result<R, Issue>) -> Result<(R, Vec<Op>), Issue> {
        let (mut moves, mut invs, mut fresh, mut remap): (Vec<Op>, Vec<Op>, Vec<u32>, Remap) = (vec![], vec![], vec![], vec![]);
        let r = loop {
            match plan(self, &remap) {
                Err(Issue::StationClear { node, piece }) => {
                    if invs.len() >= 8 {
                        break Err(Issue::PlatformJoint { node });
                    }
                    match self.clear_station_ops(node, piece) {
                        Ok((ops, j, gone)) => {
                            fresh.push(j);
                            remap.extend(gone);
                            match self.w.sketch(Op::Batch(ops.clone()), false) {
                                Ok(inv) => {
                                    invs.push(inv);
                                    moves.extend(ops);
                                }
                                Err(e) => break Err(e.into_iter().next().unwrap_or(Issue::PlatformJoint { node })),
                            }
                        }
                        Err(i) => break Err(i),
                    }
                }
                r => break r,
            }
        };
        for inv in invs.into_iter().rev() {
            self.w.unsketch(inv);
        }
        match r {
            Ok(v) => Ok((v, moves)),
            Err(i) => {
                self.release(&fresh, &[]);
                Err(i)
            }
        }
    }

    /// T-4877: the nodes `ops` makes new (`with_clear`'s joints), for the caller to release where the edit does not go through.
    pub(super) fn fresh_nodes(&self, ops: &[Op]) -> Vec<u32> {
        let mut out = vec![];
        for o in ops {
            match o {
                Op::Node { id, data: Some(_) } if !self.w.net.node_ok(*id) => out.push(*id),
                Op::Batch(v) => out.extend(self.fresh_nodes(v)),
                _ => {}
            }
        }
        out
    }

    /// T-656: `shape` as a bridge over any water it crosses at ground level, or None where it needs
    /// none. With no room on land for the ramps it is left as drawn and `bridge_refused` set, so the
    /// edit fails and says why (`bridge_refusal`). `lift`: which ends are new nodes, free to stay
    /// up on the bridge where they are over water (T-1269).
    pub(super) fn bridged(&mut self, shape: &[Pi], lift: [bool; 2]) -> Option<Vec<Pi>> {
        // T-3106: street tram track follows a street, which crosses water on a bridge of its own
        if self.route_kind == TrackKind::StreetTram {
            return None;
        }
        let scaled = self.w.net.frame().scaled();
        let mask = self.w.net.water_mask.as_ref();
        // a snapped real route (T-727d) bridges each river on its own
        let b = bridge::with_min_radius(self.route_kind.spec().min_radius, || if shape.len() > LONG_ROUTE_VERTS { bridge::bridge_long(shape, scaled, mask, lift) } else { bridge::bridge(shape, scaled, mask, lift) });
        match b {
            Ok(b) => b,
            Err(bridge::NoRoom) => {
                self.bridge_refused = true;
                None
            }
        }
    }

    /// T-2414: what a bridge refusal names: the end of `shape` (start first) with water within a
    /// ramp and its shore, where the end cannot move up (a station, a junction, built track); else
    /// `BridgeNoRoom`. `free`: which ends are new nodes; `station`: which are at a station.
    fn short_end(&self, shape: &[Pi], ends: [&Resolved; 2], free: [bool; 2], station: [bool; 2]) -> Issue {
        let net = &self.w.net;
        let f = geom::fit_in(shape, net.frame().scaled());
        let wet = bridge::water(net.water_mask.as_ref())(&f, false);
        let (Some(first), Some(last)) = (wet.first(), wet.last()) else { return Issue::BridgeNoRoom };
        let reach = geom::ramps().per_level + 2.0 * WATER_STEP;
        for k in 0..2 {
            let near = if k == 0 { first[0] < reach } else { f.len - last[1] < reach };
            if !near || free[k] {
                continue;
            }
            let r = ends[k];
            let i = r.node as usize;
            let on_track = net.node_ok(r.node);
            if station[k] {
                return Issue::BridgeNoRoomStation;
            }
            if r.new_junction || on_track && net.node_ports[i].n >= 2 {
                return Issue::BridgeNoRoomJunction;
            }
            if on_track && net.node_ports[i].ends().iter().any(|&c| net.edge_built[(c >> 1) as usize]) {
                return Issue::BridgeNoRoomBuilt;
            }
        }
        Issue::BridgeNoRoom
    }

    /// T-2414: the ops that put `n`, a dead end of blueprint track at ground level (no station), a
    /// level up, its piece of track ramping up to it as near it as the bridge's ramps fit. The
    /// piece's corners are at ground level or one up (a bridge, or a ramp over track); what is up
    /// now stays up, its ramps laid again, so a bridge just before `n` carries on to it. None for
    /// any other node, or where the ramp has no room on that piece.
    pub(super) fn raise_end(&self, n: u32) -> Option<Vec<Op>> {
        if !self.dead_end_on_ground(n) {
            return None;
        }
        let net = &self.w.net;
        let e = net.node_ports[n as usize].ends()[0] >> 1;
        // T-3027: its ramps laid again as its own are
        let _ramps = geom::ramps_scope(net.edge_ramps(e));
        let mut d = net.edge_data(e)?;
        if d.built || !d.thru.is_empty() || d.a == d.b || d.pis.iter().any(|p| !(Lv::GROUND..=Lv::of(1)).contains(&p.level)) {
            return None;
        }
        let at_b = d.b == n;
        let end = |m: u32| net.node_data(m).map(|p| Pi::new(p.x, p.y, 0.0, p.level));
        let mut now: Vec<Pi> = std::iter::once(end(d.a)?).chain(d.pis.iter().copied()).chain(std::iter::once(end(d.b)?)).collect();
        if !at_b {
            now.reverse();
        }
        let scaled = net.frame().scaled();
        // the stretches up now, along the piece from its far end
        let g = geom::fit_in(&now, scaled);
        let mut held: Vec<[f64; 2]> = vec![];
        let mut s = 0.0;
        while s <= g.len {
            if geom::height_at(&g.vert, s) >= LEVEL_H - 0.01 {
                match held.last_mut() {
                    Some(h) if s - h[1] < 2.5 => h[1] = s,
                    _ => held.push([s, s]),
                }
            }
            s += 2.0;
        }
        let last = now.len() - 1;
        let shape: Vec<Pi> = now.iter().enumerate().map(|(i, p)| if i == 0 || i == last { *p } else { Pi { level: Lv::GROUND, ..*p } }).collect();
        let water = bridge::water(net.water_mask.as_ref());
        let street = d.kind == TrackKind::StreetTram;
        let near_end = |f: &geom::Fit, fine: bool| {
            let mut s = if street { vec![] } else { water(f, fine) };
            s.extend(held.iter().copied());
            s.push([f.len - 1e-3, f.len]);
            s.sort_by(|a, b| a[0].total_cmp(&b[0]));
            s
        };
        let up_node = |m: u32| net.node_data(m).map(|p| Op::Node { id: m, data: Some(NodeData { level: Lv::of(1), ..p }) });
        let far = if at_b { d.a } else { d.b };
        let mut ops = vec![up_node(n)?];
        match bridge::ramp_over(&shape, scaled, &near_end, Lv::GROUND, true, [false, true], shape.len() > LONG_ROUTE_VERTS, MAX_LEVEL) {
            Ok(Some(mut up)) => {
                if !at_b {
                    up.reverse();
                }
                d.pis = up[1..up.len() - 1].to_vec();
            }
            // a piece too short for the ramp from another dead end goes up whole, as a new end
            // with no room would have
            _ if self.dead_end_on_ground(far) && now[0].level.is_ground() => {
                for p in &mut d.pis {
                    p.level = Lv::of(1);
                }
                ops.extend(up_node(far));
            }
            _ => return None,
        }
        ops.push(Op::Edge { id: e, data: Some(d) });
        Some(ops)
    }

    /// A plain node at ground level with one track end, no station (T-2414).
    fn dead_end_on_ground(&self, n: u32) -> bool {
        let net = &self.w.net;
        let i = n as usize;
        net.node_ok(n) && net.platform_len(i as u32) == 0 && net.node_ports[i].n == 1 && net.node_level[i].is_ground()
    }

    /// `shape` as `bridged` makes it; with a ramp to try (T-1615) and track crossed at the shape's
    /// own level, ramped over or under that track instead: up first from level 0 or above, down
    /// first from -1 or below. Going up from level 0 clears the water in the same pass. Sets
    /// `ramp_found` where there is such track, and `ramp_failed` where the ramps have no room.
    pub(super) fn shaped(&mut self, shape: &[Pi], lift: [bool; 2]) -> Option<Vec<Pi>> {
        let n = shape.len();
        if self.ramp_try == Ramp::Flat || n < 2 {
            return self.bridged(shape, lift);
        }
        let net = &self.w.net;
        let scaled = net.frame().scaled();
        let f = geom::fit_in(shape, scaled);
        if !f.issues.is_empty() {
            return self.bridged(shape, lift);
        }
        let base = if n > 2 {
            shape[n / 2].level
        } else if shape[0].level == shape[1].level {
            shape[0].level
        } else if (shape[0].level - shape[1].level).fifths().abs() == Lv::STEP {
            if !flat_spans(net, &f, shape[0].level, shape[0].level.m()).is_empty() {
                shape[0].level
            } else if !flat_spans(net, &f, shape[1].level, shape[1].level.m()).is_empty() {
                shape[1].level
            } else {
                return self.bridged(shape, lift);
            }
        } else {
            return self.bridged(shape, lift);
        };
        if (n > 2 || shape[0].level == shape[1].level) && flat_spans(net, &f, base, base.m()).is_empty() {
            return self.bridged(shape, lift);
        }
        self.ramp_found = true;
        let up = (base >= Lv::GROUND) == (self.ramp_try == Ramp::First);
        let wet = up && base.is_ground() && self.route_kind != TrackKind::StreetTram;
        let water = bridge::water(net.water_mask.as_ref());
        // seen from `ramp_over`, the route runs at level 0. T-1708: first with room for a station
        // beside each crossed track's station, then without.
        let mut r = Err(bridge::NoRoom);
        for room in [true, false] {
            let spans = |f: &geom::Fit, fine: bool| {
                let mut s = flat_spans(net, f, base, 0.0);
                if room {
                    for w in &mut s {
                        let (x, y, _) = geom::pos_at(&f.pieces, w[0]);
                        let h = station_room(net, x, y);
                        (w[0], w[1]) = ((w[0] - h).max(0.0), (w[1] + h).min(f.len));
                    }
                }
                if wet {
                    s.extend(water(f, fine));
                    s.sort_by(|a, b| a[0].total_cmp(&b[0]));
                }
                s
            };
            r = bridge::ramp_over(shape, scaled, &spans, base, up, if wet { lift } else { [false; 2] }, n > LONG_ROUTE_VERTS, self.level_reach);
            if r.is_ok() {
                break;
            }
        }
        // a ramp onto a flat crossing at the next level does not fit either
        let to = base.up(if up { 1 } else { -1 });
        match r {
            Ok(Some(v)) if flat_spans(net, &geom::fit_in(&v, scaled), to, to.m()).is_empty() => Some(v),
            _ => {
                self.ramp_failed = true;
                None
            }
        }
    }

    pub(super) fn release(&mut self, nodes: &[u32], edges: &[u32]) {
        for &n in nodes {
            self.w.net.release_node(n);
        }
        for &e in edges {
            self.w.net.release_edge(e);
        }
    }

    /// The drawing preview: what `add_route` with these arguments would do, without doing it.
    /// Returns [ok (1/0), cost US$M, length m, vertex count, then per vertex x, y, radius used,
    /// speed limit km/h, then the polyline as x, y, height (m) triples]. `issue_kinds()` holds
    /// the problems when not ok.
    pub fn preview_route(&mut self, ends: &[f64], pis: &[f64], tracks: u8, flying: bool) -> Vec<f64> {
        self.preview_lanes.clear();
        self.preview_speeds.clear();
        self.preview_marks.clear();
        self.preview_ramps.clear();
        self.preview_dots.clear();
        let (op, verts, nn, ne) = match self.route_op(ends, pis, tracks, flying) {
            Ok(v) => v,
            Err(i) => {
                self.refuse(i);
                return vec![0.0; 5];
            }
        };
        // T-3027: the shape is fitted with the ramps it was laid with
        let kind = self.route_kind_of(tracks);
        let _ramps = geom::ramps_scope(Ramps::of(self.route_ramp_m, kind));
        // T-3103: a junction's flat badge only where two moves through it can cross; on a refused
        // edit, every junction it would make
        let js: Vec<u32> = self.route_junctions.iter().map(|j| j.0).collect();
        let pieces = self.route_pieces.clone();
        // T-4994, T-5128: where the route joined a wider piece (`bundle_ends`), draw the laid pieces (parted singles,
        // shifted ends) from the same plan. Adjacent tracks shifted onto their own line (`route_shift != 0` with one
        // piece) already match `moved_left(&verts, route_shift)` in `preview_out`, so skip the extra draw and fallback sketch.
        let bundle = self.route_bundle && self.route_express.is_empty() && !(self.route_shift != 0.0 && pieces.len() == 1);
        let fallback = bundle.then(|| op.clone());
        let r = self.w.trial_light(op, |w| {
            let crosses = js.iter().map(|&n| crate::track::capacity::junction_crosses(&w.net, n)).collect::<Vec<_>>();
            let ways = pieces.iter().map(|&e| w.net.edge_way(e)).collect::<Vec<u8>>();
            let drawn = bundle.then(|| preview_bundle_pieces(&w.net, &pieces, kind));
            (crosses, ways, drawn)
        });
        let crosses = r.as_ref().map_or_else(|_| vec![true; js.len()], |v| v.1 .0.clone());
        self.route_ways = r.as_ref().map_or_else(|_| vec![], |v| v.1 .1.clone());
        let mut bundle_drawn = r.as_ref().ok().and_then(|v| v.1 .2.clone());
        let r = r.map(|v| v.0);
        if bundle_drawn.is_none() {
            if let Some(op) = fallback {
                if let Ok(inv) = self.w.sketch(op, false) {
                    bundle_drawn = Some(preview_bundle_pieces(&self.w.net, &pieces, kind));
                    self.w.unsketch(inv);
                }
            }
        }
        self.release(&nn, &ne);
        let r = if self.bridge_refused { r.map_err(|i| bridge_refusal(i, &self.bridge_short)) } else { r };
        let shape = std::mem::take(&mut self.route_bridged);
        // T-4727: a single's ghost where its track runs, its base offset left of its centre line
        let (verts, shape) = match self.route_shift {
            0.0 => (verts, shape),
            d => {
                let scaled = self.w.net.frame().scaled();
                let shape = if shape.is_empty() { shape } else { moved_left(&shape, d, scaled).unwrap_or(shape) };
                (moved_left(&verts, d, scaled).unwrap_or(verts), shape)
            }
        };
        let mut out = self.preview_out(r, &verts, &shape, tracks.min(2), kind);
        if out.len() > 5 {
            if let Some((pts, speeds, lanes)) = bundle_drawn.filter(|b| !b.0.is_empty()) {
                let p0 = 5 + 4 * verts.len();
                out.truncate(p0);
                out.extend_from_slice(&pts);
                self.preview_speeds = speeds;
                self.preview_lanes = lanes;
                self.route_join_out = [0; 2];
            }
        }
        for (j, _) in self.route_junctions.iter().zip(&crosses).filter(|c| *c.1) {
            self.preview_marks.extend([j.1[0], j.1[1], 1.0, 0.0]);
        }
        // T-3134: each flyover's plain leg, from its junction to J3, is single track
        if out.len() > 5 {
            let p0 = 5 + 4 * verts.len();
            let pt = |i: usize| (out[p0 + 3 * i], out[p0 + 3 * i + 1]);
            let near = |i: usize, q: &Pi| (pt(i).0 - q.x).hypot(pt(i).1 - q.y);
            let last = (out.len() - p0) / 3 - 1;
            for leg in &self.route_legs {
                let (j, j3) = (&leg[0], &leg[leg.len() - 1]);
                let at3 = (0..=last).min_by(|&a, &b| near(a, j3).total_cmp(&near(b, j3))).unwrap_or(0);
                let range = if near(0, j) <= near(last, j) { 0..at3 } else { at3..last };
                for k in range {
                    self.preview_lanes[k] = 0;
                }
            }
        }
        if !self.route_express.is_empty() && out.len() > 5 {
            // T-711: the multiplier over both pairs' track, as the price is
            let kind = self.route_kind_of(tracks);
            let (fl, tl, _) = self.w.preview(if shape.is_empty() { &verts } else { &shape }, 2, kind);
            let (fe, te, _) = self.w.preview(&self.route_express, 2, kind);
            let base = BASE_COST_PER_KM * (fl.len + fe.len) / 1000.0 * crate::track::cost::price_scale(2, kind);
            out[4] = if base > 0.0 { (tl + te) / base } else { 0.0 };
            // a quad route's express pair, drawn on from the end back to the start (T-255)
            let mut back = self.route_express.clone();
            back.reverse();
            let f = self.w.net.fit(&back);
            let end = verts[verts.len() - 1];
            // -1: no track between the pairs' own ends (T-423), so the ghost draws no step there
            let joint = if (back[0].x - end.x).hypot(back[0].y - end.y) > 0.5 { -1.0 } else { self.preview_speeds.last().copied().unwrap_or((V_TOP * 3.6) as f32) };
            self.preview_speeds.push(joint);
            self.preview_lanes.push(255);
            render_samples(&f.pieces, &f.vert, &mut out);
            self.preview_speeds.extend(render_speeds(&f.pieces, &f.vert, kind.v_cap_on(&f.vert), false));
            self.preview_lanes.resize(self.preview_speeds.len(), 255);
        }
        // T-3092: each flyover's crossing leg, after a step with no track; T-3168: its slowest
        // curve as the route's vertices are, for the map's curve label beside it
        self.preview_leg_rows.clear();
        if out.len() > 5 {
            let cap = self.route_kind_of(tracks).v_cap();
            for leg in &self.route_legs {
                let f = geom::with_ramps(Ramps::exact(RAMP_PER_LEVEL), || self.w.net.fit(leg));
                self.preview_speeds.push(-1.0);
                self.preview_lanes.push(0);
                render_samples(&f.pieces, &f.vert, &mut out);
                self.preview_speeds.extend(render_speeds(&f.pieces, &f.vert, if cap == TrackKind::StreetTram.v_cap() { TrackKind::StreetTram.v_cap_on(&f.vert) } else { cap }, false));
                self.preview_lanes.resize(self.preview_speeds.len(), 0);
                let mut rows = vec![];
                vertex_rows(&f, leg, &mut rows, cap, false);
                if let Some(slow) = rows.chunks_exact(4).filter(|r| r[2] > 0.0).min_by(|a, b| a[3].total_cmp(&b[3])) {
                    self.preview_leg_rows.extend_from_slice(slow);
                }
            }
        }
        self.route_vertices = verts;
        out
    }

    /// T-3168: the last route preview's flyover crossing legs' slowest curves, one per leg: x, y (the
    /// curve's middle), radius, km/h, as `preview_route`'s vertices.
    pub fn preview_leg_curves(&self) -> Vec<f64> {
        self.preview_leg_rows.clone()
    }

    /// T-4994: the tracks of a wider piece the last route preview joined (`bundle_ends`): world x, y and end (0 start,
    /// 1 end) per picked track, for dots on the map.
    pub fn preview_dots(&self) -> Vec<f64> {
        self.preview_dots.clone()
    }

    /// T-3092: how many of the junctions the last route asked about makes fell back to flat ones
    /// for want of room for a flyover (with `flying` set).
    pub fn route_flyovers_flat(&self) -> u32 {
        self.flyover_fell_back
    }

    /// T-418: whether routes after this are drawn through their end (`tangent_arc`): a route with
    /// no PIs from an end with a heading to open ground becomes one tangent arc (quad only from a
    /// loose quad end, T-423).
    pub fn set_route_tangent(&mut self, on: bool) {
        self.route_tangent = on;
    }

    /// T-817: the design speed of routes after this, km/h: their curves are laid out for it, up to
    /// `design_radius(kmh)`, and so are corners a reshape or node drag moves or adds (T-1898).
    /// Clamped to `DESIGN_MIN_KMH`..320 (T-3121: any speed, below 160 too, curves as tight as it
    /// allows); 160 is the drawing tool as before.
    pub fn set_design_speed(&mut self, kmh: f64) {
        let kmh = design_kmh(kmh);
        self.route_cap = design_radius(kmh);
        self.route_kmh = kmh;
    }

    /// T-3169: the flyover target max speed of routes after this, km/h, clamped as the design
    /// speed is: a real flyover's crossing leg takes no curve under its radius where it has the
    /// room, and falls back to a tighter one where it has not (`flyover::lay_flyover`).
    pub fn set_flyover_speed(&mut self, kmh: f64) {
        let kmh = if kmh.is_finite() { kmh.clamp(DESIGN_MIN_KMH, DESIGN_SPEEDS[DESIGN_SPEEDS.len() - 1]) } else { FLYOVER_KMH };
        self.flyover_r = design_radius(kmh);
    }

    /// T-4865: centre-to-centre spacing between parallel tracks of routes laid after this, m (`TRACK_PITCH_M`..=`TRACK_PITCH_MAX_M`).
    pub fn set_track_spacing(&mut self, m: f64) {
        self.route_pitch = if m.is_finite() { m.clamp(TRACK_PITCH_M, TRACK_PITCH_MAX_M) } else { TRACK_PITCH_M };
    }

    /// T-4865: the track spacing currently set for routes, m (`set_track_spacing`).
    pub fn route_pitch(&self) -> f64 {
        self.route_pitch
    }

    /// T-817: whether double track drawn after this (routes and stations on open ground) is
    /// high-speed track. Quad is two high-speed doubles; single track never is.
    pub fn set_route_hsr(&mut self, on: bool) {
        self.route_hsr = on;
    }

    /// T-2926: the track kind the drawing tool lays, by `TrackKind` number: 3 is tram track (always
    /// double; `set_route_hsr` and the track count are ignored while it is set), 2 street tram track
    /// (used from T-2927), anything else the rail kinds `set_route_hsr` picks between.
    pub fn set_route_kind(&mut self, kind: u8) {
        self.route_kind = TrackKind::from_u8(kind).filter(|k| k.spec().family != 0).unwrap_or_default();
    }

    /// T-2927: the street (longitude, latitude pairs, flat) the next street tram routes follow, the line
    /// `trace_kind` fitted them to; empty for none. Where the track lies more than `STREET_HALF_M` from
    /// it, it is tram track.
    pub fn set_route_street(&mut self, lonlat: &[f64]) {
        let f = self.w.net.frame();
        self.route_street = lonlat.chunks_exact(2).map(|p| f.from_lonlat(p[0], p[1])).collect();
    }

    pub(super) fn route_kind_of(&self, _tracks: u8) -> TrackKind {
        if self.route_kind.spec().family != 0 { self.route_kind } else { TrackKind::from_hsr(self.route_hsr) }
    }

    /// T-1615: whether routes after this ramp over or under track they would cross flat.
    pub fn set_route_ramp(&mut self, on: bool) {
        self.route_ramp = on;
    }

    /// T-1685: the next route (preview or add) runs beside track: `to_edge` the piece its end is
    /// beside (u32::MAX for none; `beside_ends`). `from_edge` is unused since T-1721, where a start
    /// anywhere may come in to the line. Used once.
    pub fn set_route_beside(&mut self, _from_edge: u32, to_edge: u32) {
        self.route_beside = (to_edge != u32::MAX).then_some(to_edge);
    }

    /// T-3137: which of double track's two tracks the next single-track route (preview or add)
    /// joins at its start and its end: `p` = start x, y, end x, y, a point on the track to join
    /// (the pointer); NaN for the track beside the route there, which it meets without crossing the
    /// other (`end_joins`). Used once.
    pub fn set_route_join(&mut self, p: &[f64]) {
        self.route_join = (p.len() >= 4).then(|| [p[0], p[1], p[2], p[3]]);
    }

    /// T-3137: the last route's (preview or add) joins at its start and end (`TrackRec::join`, `Join::code`: 0
    /// none, 1 the left track looking out from the node along the route, 2 the right; T-4067: 3 linked by hand to the
    /// track the pointer picked, `link_ends`), then per
    /// piece in the order drawn its way after the edit: 0 both, 1 along the drawing, 2 against.
    pub fn route_joins(&self) -> Vec<u8> {
        self.route_join_out.iter().chain(&self.route_ways).copied().collect()
    }

    /// T-4776: how many tracks each piece of the last route asked about (preview or add) has side by side: 4 for the 4
    /// button's one piece, 2 for double track and each pair of an old quad's, 1 for single track.
    pub fn route_tracks(&self) -> u8 {
        self.route_tracks
    }

    /// The circle of the last route preview's tangent arc (T-418): centre x, y and ground radius,
    /// even when the route was refused; empty when it had none.
    pub fn route_arc(&self) -> Vec<f64> {
        self.route_arc.clone()
    }

    /// A real railway's line as corners for `add_route` (T-727, `trace.rs`): `lonlat` the line as
    /// lon, lat pairs from one end to the other, `tol` how far the track may lie from it (ground
    /// m), quad track (`tracks` 4) keeping its inner track at 100 m, curves laid out for the design
    /// speed (`set_design_speed`, T-1290). Returns [worst, mean distance
    /// (m), corner count, then each corner's x, y, radius (0 auto), level], or empty if it cannot
    /// be fitted.
    pub fn trace_route(&self, lonlat: &[f64], tol: f64, tracks: u8, level: f64) -> Vec<f64> {
        let mut t = self.trace_start(lonlat, tol, tracks, level);
        while !t.step() {}
        t.result()
    }

    /// `trace_route` in steps (T-754): `step` until it says done, then `result`.
    pub fn trace_start(&self, lonlat: &[f64], tol: f64, tracks: u8, level: f64) -> RouteTrace {
        let f = self.w.net.frame();
        let line: Vec<(f64, f64)> = lonlat.chunks_exact(2).map(|p| f.from_lonlat(p[0], p[1])).collect();
        let out = outer_offset_at(tracks as usize, self.route_pitch);
        let r_min = TRACE_MIN_RADIUS + if out > TRACK_PITCH_M / 2.0 + 1e-6 { out } else { 0.0 };
        RouteTrace { t: crate::track::trace::Tracer::new(&line, f.scaled(), tol, r_min, self.route_cap, Lv::of_levels(level)) }
    }

    /// T-2927: `trace_start` for track kind `kind` (`TrackKind` number; a street's line for street
    /// tram track): curves from that kind's smallest radius up to the radius of its top speed; on `tracks` 3 or more, the
    /// inner track's (T-3968, as `add_route` refuses otherwise).
    pub fn trace_kind(&self, lonlat: &[f64], tol: f64, kind: u8, tracks: u8, level: f64) -> RouteTrace {
        let f = self.w.net.frame();
        let line: Vec<(f64, f64)> = lonlat.chunks_exact(2).map(|p| f.from_lonlat(p[0], p[1])).collect();
        let k = TrackKind::from_u8(kind).unwrap_or_default();
        let r_min = route_min_radius(k, tracks, self.route_pitch);
        RouteTrace { t: crate::track::trace::Tracer::new(&line, f.scaled(), tol, r_min, design_radius(k.spec().v_cap_kmh).max(r_min), Lv::of_levels(level)).tight() }
    }

    /// T-3129: a road's line (lon, lat pairs) as rail track: `trace_kind` for the regular or high-speed
    /// kind, but each curve as wide as the design speed's radius (`set_design_speed`) allows while it
    /// passes within `tol` ground m of the road's corner; a piece of `tracks` 3 or more keeps its inner track at the kind's
    /// least radius (T-3968: any count, as `add_route` refuses otherwise).
    pub fn trace_road(&self, lonlat: &[f64], tol: f64, hsr: bool, tracks: u8, level: f64) -> RouteTrace {
        let f = self.w.net.frame();
        let line: Vec<(f64, f64)> = lonlat.chunks_exact(2).map(|p| f.from_lonlat(p[0], p[1])).collect();
        let r_min = route_min_radius(TrackKind::from_hsr(hsr), tracks, self.route_pitch);
        RouteTrace { t: crate::track::trace::Tracer::new(&line, f.scaled(), tol, r_min, self.route_cap.max(r_min), Lv::of_levels(level)).tight_within(tol) }
    }

    /// The node the last `add_route` ended at, so the next segment can start from it (T-418).
    pub fn route_end(&self) -> u32 {
        self.route_end
    }

    /// T-4865: `n` tracks spaced `self.route_pitch` m apart about the centre line (`TrackRec::off` left `None` at `TRACK_PITCH_M`).
    fn tracks_spaced(&self, n: u8) -> Tracks {
        let mut t = Tracks::new(n);
        if n >= 2 && (self.route_pitch - TRACK_PITCH_M).abs() > 1e-3 {
            let half = (n as f64 - 1.0) / 2.0;
            for (slot, r) in t.recs_mut().iter_mut().enumerate() {
                let cm = ((half - slot as f64) * self.route_pitch * 100.0).round() as i16;
                r.off = (cm != 0).then_some(cm);
            }
        }
        t
    }

    /// Edges for the pieces of a stroke (`stroke_pieces`) from node `a` to node `b`, with new
    /// joints between them.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn push_pieces(&mut self, pieces: &[(Vec<Pi>, TrackKind)], a: u32, b: u32, tracks: u8, ops: &mut Vec<Op>, nodes: &mut Vec<u32>, edges: &mut Vec<u32>) {
        let mut from = a;
        let laid = self.tracks_spaced(tracks);
        for (k, (p, kind)) in pieces.iter().enumerate() {
            let kind = *kind;
            let to = if k + 1 == pieces.len() {
                b
            } else {
                let joint = *p.last().unwrap();
                let n = self.w.net.alloc_node();
                nodes.push(n);
                ops.push(Op::Node { id: n, data: Some(NodeData { x: joint.x, y: joint.y, level: joint.level, flying: false }) });
                n
            };
            let edge = self.w.net.alloc_edge();
            edges.push(edge);
            ops.push(Op::Edge { id: edge, data: Some(EdgeData { a: from, b: to, tracks: laid.clone(), pis: p[1..p.len() - 1].to_vec(), built: false, off: false, thru: vec![], kind, sep: false, day: 0, limit: 0, ramp: stored_ramp(self.route_ramp_m, kind), bundle: Default::default() }) });
            from = to;
        }
    }

    /// Draw a route as blueprint (one undoable edit). Same arguments as `preview_route`.
    pub fn add_route(&mut self, ends: &[f64], pis: &[f64], tracks: u8, flying: bool) -> u32 {
        let (op, _, nn, ne) = match self.route_op(ends, pis, tracks, flying) {
            Ok(v) => v,
            Err(i) => return self.refuse(i),
        };
        let r = self.run(op);
        let net = &self.w.net;
        self.route_ways = if r == 0 { self.route_pieces.iter().map(|&e| net.edge_way(e)).collect() } else { vec![] };
        if r != 0 {
            self.release(&nn, &ne);
            if self.bridge_refused && self.money_short.is_none() {
                self.issues = bridge_refusal(std::mem::take(&mut self.issues), &self.bridge_short);
            }
        }
        r
    }

    /// A blueprint station: on an existing node (kind 1, `id`), or inside edge `id` near (x, y) (kind 2, the station
    /// tool's, T-4037; 3 the same) as an anchor, the track left whole (a station within a split's reach of a joint or a
    /// track end still goes on that node). Kind 4 splits the edge there instead, as stations were placed before T-4037
    /// (old saves hold such stations; tests compare the two).
    pub fn add_station(&mut self, kind: u32, id: u32, x: f64, y: f64, platform: u16, name: String) -> u32 {
        self.station_at(kind, id, x, y, platform, name, false, self.old_pick())
    }

    /// T-3963: `add_station` with the station tool's template (`TEMPLATE_SIDE`, `TEMPLATE_ISLAND`, `TEMPLATE_SINGLE`) and
    /// the pointer (px, py), which picks the tracks (`template_at`); `set_station_one` is not read. T-4774: `count`, the
    /// tracks Side platforms and an island cover on a piece of 3 or more (2-16).
    #[allow(clippy::too_many_arguments)]
    pub fn add_station_as(&mut self, kind: u32, id: u32, x: f64, y: f64, platform: u16, name: String, template: u8, count: u8, px: f64, py: f64) -> u32 {
        self.station_at(kind, id, x, y, platform, name, false, Pick { template, count, pt: Some([px, py]), mask: 0, faces: 0, room: true })
    }

    /// T-3963: `preview_station` for `add_station_as`.
    #[allow(clippy::too_many_arguments)]
    pub fn preview_station_as(&mut self, kind: u32, id: u32, x: f64, y: f64, platform: u16, template: u8, count: u8, px: f64, py: f64) -> u32 {
        self.station_at(kind, id, x, y, platform, String::new(), true, Pick { template, count, pt: Some([px, py]), mask: 0, faces: 0, room: true })
    }

    /// T-3963: the station tool's preview of `add_station_as` inside edge `edge` near (x, y): the station it would add a
    /// platform to (-1 for a new one), the piece's track count, then per track from the left looking a to b its
    /// platform's two ends (x0, y0, x1, y1, world frame, T-5090: at the track's current pre-spread drawn position), its way (1 a to b, 2 b to a, 3 both), 0 where it gets no
    /// platform, 1 a new one, 2 one the station has, and its offset left of the hovered piece's centre line (m; T-4991: where its platforms would push it, for the ghost box).
    /// T-4827: where the window covers pieces beside (`across_parts`) the rows are every track side by side, left to right
    /// over all those pieces. Empty where nothing would be placed on the piece (refused, a node).
    #[allow(clippy::too_many_arguments)]
    pub fn station_pick(&self, edge: u32, x: f64, y: f64, platform: u16, template: u8, count: u8, px: f64, py: f64) -> Vec<f64> {
        let net = &self.w.net;
        if !net.edge_ok(edge) {
            return vec![];
        }
        let pick = Pick { template, count, pt: Some([px, py]), mask: 0, faces: 0, room: true };
        let s = net.project(edge, x, y).0;
        if let Some(parts) = self.across_parts(edge, s, platform, pick) {
            return self.station_pick_across(edge, s, platform, &parts, pick);
        }
        if let Some(across::wedge::WedgePick::Parts(parts)) = self.wedge_parts(edge, s, platform, pick) {
            return self.station_pick_wedge(edge, s, platform, &parts, pick);
        }
        let Ok(one) = self.one_for(edge, s, pick) else { return vec![] };
        let recs = net.edge_recs[edge as usize].recs();
        let n = recs.len();
        let (joined, mid, plat, have, new) = match self.anchor_joined(edge, s, platform) {
            Some(m) => {
                let Some((d, mid)) = net.station_data(m).zip(net.anchor_of(m).map(|x| x.1)) else { return vec![] };
                (m as f64, mid, d.platform, d.at.all().copied().collect::<Vec<_>>(), self.template_at(edge, mid, one, pick).all().copied().collect::<Vec<_>>())
            }
            // T-5034: level with a station on the tracks beside, joining it where it can take them
            None => {
                let (into, mid) = match self.beside_level(edge, s, platform) {
                    Some((m, level)) => (self.joins_into(m).then_some(m as f64), level),
                    None => (None, s),
                };
                (into.unwrap_or(-1.0), mid, platform, vec![], self.template_at(edge, mid, one, pick).all().copied().collect())
            }
        };
        let key_of = |p: &PlatformAt| match p { PlatformAt::On { key, .. } => Some(*key), _ => None };
        let has = |v: &[PlatformAt], k: u8| v.iter().any(|p| key_of(p) == Some(k));
        let ways = net.slot_ways(edge);
        let half = plat as f64 / 2.0;
        let len = net.edge_len[edge as usize];
        let at = |c: f64| geom::pos_at(net.edge_pieces(edge), c.clamp(0.0, len));
        let (a, b) = (at(mid - half), at(mid + half));
        let mut out = vec![joined, n as f64];
        // T-4991: the tracks the platforms would push apart (for the ghost box's offset); T-5090: arrow ends stay at each track's current drawn position
        let (pushes, joined_nodes) = self.pick_pushes((joined >= 0.0).then_some(joined as u32), &new, plat);
        let k = net.k_at(a.1);
        for (i, r) in recs.iter().enumerate() {
            // the slot's offset to the left (its own or 4 m apart about the centre line), and where it is pushed
            let base = net.edge_recs[edge as usize].slot_off_m(i);
            let cur = (base + self.pushed_at(edge, r.key, mid)) * k;
            let pushed: f64 = pushes.iter().filter(|p| p.piece == edge && p.key == r.key).map(|p| p.d).sum();
            let post = base + self.pushed_at_excluding(edge, r.key, mid, &joined_nodes) + pushed;
            let w = ways.get(i).copied().unwrap_or(0);
            let way = (w & crate::track::compile::WAY_AB != 0) as u8 + 2 * (w & crate::track::compile::WAY_BA != 0) as u8;
            let state = if has(&have, r.key) { 2.0 } else if has(&new, r.key) { 1.0 } else { 0.0 };
            out.extend([a.0 - cur * a.2.sin(), a.1 + cur * a.2.cos(), b.0 - cur * b.2.sin(), b.1 + cur * b.2.cos(), way as f64, state, post]);
        }
        out
    }

    /// T-4857: the slots (from the left looking a to b, `station_pick`'s order) of the tracks an anchor's platforms are
    /// on, ascending, where its piece has 3 tracks or more, or it is one stop node of a station across pieces with platforms on some of its tracks only
    /// (T-4827), or its platforms push its tracks apart (T-4828); empty for any other node. The map draws its box over them, taking each slot's
    /// offset from the piece's row (map/network.ts `platformSpan`).
    pub fn station_slots(&self, node: u32) -> Vec<u8> {
        let net = &self.w.net;
        let Some((e, _)) = net.anchor_of(node) else { return vec![] };
        let recs = &net.edge_recs[e as usize];
        let mut out: Vec<u8> = net.node_platforms(node).filter_map(|(_, p)| match p.at {
            Some(PlatformAt::On { piece, key, .. }) if piece == e => recs.slot_of(key),
            _ => None,
        }).collect();
        out.sort_unstable();
        out.dedup();
        // (a one-track station on a double keeps its whole-piece box, as before; T-4828: one whose platforms push its tracks
        // apart is drawn over them, as wide as they are)
        let across = net.station_of(node).is_some_and(|s| net.station_nodes(s).len() > 1);
        let spread = || net.station_faced(node) && net.station_spread(node).is_ok_and(|p| !p.is_empty());
        let wide = recs.recs().iter().any(|r| r.off.is_some());
        if recs.n() < 3 && !(across && out.len() < recs.n() as usize) && !spread() && !wide {
            return vec![];
        }
        out
    }

    /// T-5092: each track of anchor `node`'s piece that has a platform of `node`, as `(slot, faces)` pairs sorted by
    /// slot from the left looking a to b: `faces` has `FACE_LEFT` (1) for a laid platform edge left of that track and
    /// `FACE_RIGHT` (2) right of it (0 on legacy single track before faces, so the map uses its drawn side). Empty for
    /// non-anchors, ports, BRT stations and single-track passing loops.
    pub fn station_faces(&self, node: u32) -> Vec<u8> {
        use crate::track::net::{FACE_LEFT, FACE_RIGHT, FACE_SIDES};
        let net = &self.w.net;
        if !net.node_ok(node) || net.platform_len(node) == 0 || net.station_berth(node).is_some() || net.station_road(node).is_some() {
            return vec![];
        }
        let Some((e, _)) = net.anchor_of(node) else { return vec![] };
        let recs = &net.edge_recs[e as usize];
        let n = recs.n() as usize;
        let mut by_slot: Vec<(u8, u8)> = vec![];
        let mut on_single = 0usize;
        for (_, p) in net.node_platforms(node) {
            let Some(PlatformAt::On { piece, key, mid, face }) = p.at else { continue };
            if piece != e {
                continue;
            }
            on_single += 1;
            let Some(slot) = recs.slot_of(key) else { continue };
            let f = if face & FACE_SIDES != 0 {
                net.face_on_piece(piece, mid, face) & FACE_SIDES
            } else if n >= 2 {
                if 2 * (slot as usize) < n { FACE_LEFT } else { FACE_RIGHT }
            } else {
                0
            };
            if let Some(x) = by_slot.iter_mut().find(|x| x.0 == slot) {
                x.1 |= f;
            } else {
                by_slot.push((slot, f));
            }
        }
        if n == 1 && on_single > 1 {
            return vec![];
        }
        by_slot.sort_unstable_by_key(|x| x.0);
        let mut out = Vec::with_capacity(by_slot.len() * 2);
        for (slot, f) in by_slot {
            out.push(slot);
            out.push(f);
        }
        out
    }

    /// Whether `add_station` with these arguments would succeed, without doing it (T-311): the
    /// placement ghost's colour. The same code as `add_station` with the edit tried and rolled
    /// back, so the ghost and the click agree on every check and on the construction price
    /// (T-4249: the services as they are, `attempt`). 0 when it would work; otherwise
    /// `issue_kinds()` says why.
    pub fn preview_station(&mut self, kind: u32, id: u32, x: f64, y: f64, platform: u16) -> u32 {
        self.station_at(kind, id, x, y, platform, String::new(), true, self.old_pick())
    }

    /// An edit, or with `dry` a trial of it: checked as a real edit is, then rolled back. T-4249: the
    /// trial leaves the services as they are (`trial_light`): rebuilding them (every bus line and way
    /// back on a station, the settle, the retiming) made a station's ghost check cost more than the
    /// edit itself (25-80 ms on her Asia save), and a click arriving meanwhile waited behind it.
    /// T-4272: no money check, as the click is never refused for money (`run_answered`).
    pub(super) fn attempt(&mut self, op: Op, dry: bool) -> u32 {
        if !dry {
            return self.run_answered(op);
        }
        match self.w.trial_light(op, |_| ()) {
            Ok((r, ())) => {
                self.station_cost = r.cost_after - r.cost_before;
                self.issues.clear();
                self.money_short = None;
                0
            }
            Err(e) => self.done(Err(e)),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn station_at(&mut self, kind: u32, id: u32, x: f64, y: f64, platform: u16, name: String, dry: bool, pick: Pick) -> u32 {
        let own = self.new_own(&name);
        let mut st = StationData { platform, name, named: false, built: false, off: false, upgrades: 0, berth: None, day: 0, one: 0, fare: 0, own, road: None, at: Default::default(), id: None };
        // On quad track only the pair clicked gets the station (T-1687); one level with it on the
        // pair beside lends its name, so the two read as one station.
        if kind == 1 {
            if !self.w.net.node_ok(id) {
                return self.refuse(Issue::NoSuchNode { node: id });
            }
            if self.w.net.platform_len(id) > 0 {
                return self.refuse(Issue::StationPorts { node: id });
            }
            if let Some(&c) = self.w.net.node_ports[id as usize].ends().first() {
                let (e, which) = (c >> 1, c & 1);
                let s = if which == 0 { 0.0 } else { self.w.net.edge_len[e as usize] };
                if let Some(n) = self.station_beside(e, s) {
                    st.name = self.w.net.station_name(n).to_string();
                    st.named = self.w.net.station_named(n);
                    st.own = self.w.net.station_own(n).to_string();
                }
            }
            return self.station_ops(None, &[(u32::MAX, id as f64)], &[], &st, dry, false, pick);
        }
        if !self.w.net.edge_ok(id) {
            return self.refuse(Issue::NoSuchEdge { edge: id });
        }
        let s = self.w.net.project(id, x, y).0;
        if let Some(n) = self.station_beside(id, s) {
            st.name = self.w.net.station_name(n).to_string();
            st.named = self.w.net.station_named(n);
            st.own = self.w.net.station_own(n).to_string();
        }
        if kind != 4 {
            if let Some(parts) = self.across_parts(id, s, platform, pick) {
                return self.station_across(&parts, &st, dry, pick);
            }
            if let Some(w) = self.wedge_parts(id, s, platform, pick) {
                return match w {
                    across::wedge::WedgePick::Parts(parts) => self.station_across(&parts, &st, dry, pick),
                    across::wedge::WedgePick::TooNarrow => self.refuse(Issue::NoRoomToSpread { node: u32::MAX }),
                };
            }
        }
        self.station_ops(None, &[(id, s)], &[], &st, dry, kind != 4, pick)
    }

    /// The station on the pair beside edge `e` (quad track) whose platform is level with chainage `s`.
    pub(super) fn station_beside(&self, e: u32, s: f64) -> Option<u32> {
        let (f, fs) = self.pair_beside(e, s)?;
        let net = &self.w.net;
        if f == u32::MAX {
            return net.is_station(fs as u32).then_some(fs as u32);
        }
        let (x, y, _) = geom::pos_at(net.edge_pieces(f), fs);
        // the stations at that piece's ends, or on it as anchors (T-4037)
        [net.edge_a[f as usize], net.edge_b[f as usize]]
            .into_iter()
            .filter(|&n| net.is_station(n))
            .chain(net.anchors_on(f))
            .map(|n| (n, crate::track::frame::wrap_dx(net.node_x[n as usize] - x).hypot(net.node_y[n as usize] - y)))
            .filter(|&(n, d)| d <= net.platform_len(n) as f64 / 2.0)
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(n, _)| n)
    }

    /// A station on open ground (T-794): a straight piece of new track between two free `ends` (as
    /// `add_route`'s, both kind 0) and a station at its middle, one undoable edit. The piece's ends
    /// are ordinary loose ends. On quad (`tracks` 4) one piece of 4 tracks with a platform on each (T-4776). 0 when placed;
    /// otherwise `issue_kinds()` says why.
    pub fn add_free_station(&mut self, ends: &[f64], tracks: u8, platform: u16, name: String) -> u32 {
        self.free_station(ends, tracks, platform, name, false)
    }

    /// Whether `add_free_station` would succeed, tried and rolled back (the ghost); `station_cost`
    /// then holds what it would add to the blueprint, US$M.
    pub fn preview_free_station(&mut self, ends: &[f64], tracks: u8, platform: u16) -> u32 {
        self.free_station(ends, tracks, platform, String::new(), true)
    }

    /// What the last station tried (`preview_*station`) or placed adds to the blueprint, US$M.
    pub fn station_cost(&self) -> f64 {
        self.station_cost
    }

    /// T-4214: the station nodes the last `add_station` or `add_free_station` placed (none when refused).
    pub fn last_stations(&self) -> Vec<u32> {
        self.last_stations.clone()
    }

    /// T-4214: name stations placed before their name was known (the page sends a station at its
    /// click and its name when the name lookup ends): each of `nodes` still a station with no name
    /// takes `name`, as it would have at its placing (and as its own name where new stations start
    /// unbound; not a BRT station's or a port's). Outside the undo history: an undo of the placing
    /// takes the station away whatever it is called, and its redo brings it back as it was then.
    /// How many it named.
    pub fn name_new_stations(&mut self, nodes: &[u32], name: String) -> u32 {
        let mut n = 0;
        for &node in nodes {
            let Some(old) = self.w.net.station_data(node) else { continue };
            if !old.name.is_empty() || name.is_empty() {
                continue;
            }
            let own = if old.own.is_empty() && old.road.is_none() && old.berth.is_none() { self.new_own(&name) } else { old.own.clone() };
            if self.w.net.set_station(node, Some(StationData { name: name.clone(), own, ..old })).is_ok() {
                n += 1;
            }
        }
        if n > 0 {
            // (a name moves no track, platform or service: nothing is derived again, and the next state reads the rows)
            let _ = self.w.net.take_touch();
            self.touched.note(&crate::track::world::Dirty { nodes: nodes.to_vec(), ..Default::default() });
            self.kept.note_records(&[], nodes);
        }
        n
    }

    pub(super) fn free_station(&mut self, ends: &[f64], tracks: u8, platform: u16, name: String, dry: bool) -> u32 {
        if ends.len() < 10 || ends[0] != 0.0 || ends[5] != 0.0 {
            return self.refuse(Issue::Geom { edge: u32::MAX, issue: GeomIssue::ZeroLeg(0) });
        }
        // through: two pairs' express pair (`old_quads`) gets its own ends beside the drawn pair's
        // a platform is level, so the piece never ramps over track it crosses
        let keep = (self.route_tangent, self.route_ramp);
        (self.route_tangent, self.route_ramp) = (true, false);
        let r = self.route_op(ends, &[], tracks, false);
        (self.route_tangent, self.route_ramp) = keep;
        let (route, _, nn, ne) = match r {
            Ok(v) => v,
            Err(i) => return self.refuse(i),
        };
        let inv = match self.w.sketch(route.clone(), false) {
            Ok(inv) => inv,
            Err(e) => {
                self.release(&nn, &ne);
                return self.done(Err(e));
            }
        };
        let (mx, my) = ((ends[2] + ends[7]) / 2.0, (ends[3] + ends[8]) / 2.0);
        let mid = ne.iter().filter(|&&e| self.w.net.edge_ok(e)).map(|&e| (e, self.w.net.project(e, mx, my))).min_by(|a, b| a.1 .1.total_cmp(&b.1 .1)).map(|(e, (s, _))| (e, s));
        // a piece this short crossing other track flat would put the crossing at the platform's end
        let flat = self.w.net.crossings.iter().any(|c| matches!(c.kind, CrossKind::Flat(_)) && (ne.contains(&c.e1) || ne.contains(&c.e2)));
        self.w.unsketch(inv);
        if flat {
            self.release(&nn, &ne);
            return self.refuse(Issue::PlatformCrossing { node: u32::MAX });
        }
        let Some((e, s)) = mid else {
            self.release(&nn, &ne);
            return self.refuse(Issue::Geom { edge: u32::MAX, issue: GeomIssue::ZeroLeg(0) });
        };
        let own = self.new_own(&name);
        let st = StationData { platform, name, named: false, built: false, off: false, upgrades: 0, berth: None, day: 0, one: 0, fare: 0, own, road: None, at: Default::default(), id: None };
        // T-4776: on the 4 button's piece, platforms on all its tracks (the window of all of them, centred on its middle)
        let pick = if tracks > 2 && self.station_one.is_none() { Pick { template: TEMPLATE_SIDE, count: tracks, pt: Some([mx, my]), mask: 0, faces: 0, room: false } } else { self.old_pick() };
        let r = self.station_ops(Some(&route), &[(e, s)], &[], &st, dry, true, pick);
        if r != 0 || dry {
            self.release(&nn, &ne);
        }
        r
    }

    /// Stations splitting edges at chainages, one undoable edit (`add_station`). The joints of a
    /// drawn route (T-244, T-418) within a platform's reach go first: the pieces become one edge
    /// again, so the platform has room. `(u32::MAX, node)` puts one on an existing node instead.
    /// `route`: new track laid first in the same edit (`add_free_station`, T-794), sketched while
    /// the stations are planned on it. T-4037: `anchor`, a station inside a piece is an anchor (`anchor_ops`) and
    /// leaves the track whole.
    pub(super) fn station_ops(&mut self, route: Option<&Op>, at: &[(u32, f64)], masks: &[(u32, u32)], st: &StationData, dry: bool, anchor: bool, pick: Pick) -> u32 {
        let mut ops = vec![];
        let sketched = match route {
            Some(r) => match self.w.sketch(r.clone(), false) {
                Ok(inv) => {
                    ops.push(r.clone());
                    Some(inv)
                }
                Err(e) => return self.done(Err(e)),
            },
            None => None,
        };
        // T-4827: an entry across pieces has its own slots (`masks`), and their faces (T-3976)
        let entry = move |k: usize| {
            let (mask, faces) = masks.get(k).copied().unwrap_or((0, 0));
            Pick { mask, faces, ..pick }
        };
        let mut ones = vec![0u8; at.len()];
        for (k, &(e, s)) in at.iter().enumerate() {
            match self.one_for(e, s, entry(k)) {
                Ok(one) => ones[k] = one,
                Err(i) => {
                    if let Some(inv) = sketched {
                        self.w.unsketch(inv);
                    }
                    return self.refuse(i);
                }
            }
        }
        let (mut nodes, mut edges, mut made) = (vec![], vec![], vec![]);
        let mut failed = None;
        for (k, (&(e, s), &one)) in at.iter().zip(&ones).enumerate() {
            let pick = entry(k);
            // T-3740: a new station takes its neighbours' fare zone, in the same edit (one Ctrl+Z)
            let fare = if st.fare != 0 || dry {
                st.fare
            } else if e == u32::MAX {
                let n = s as usize;
                self.neighbour_fare(self.w.net.node_x[n], self.w.net.node_y[n])
            } else {
                let (x, y, _) = geom::pos_at(self.w.net.edge_pieces(e), s);
                self.neighbour_fare(x, y)
            };
            let mut st = StationData { one, fare, ..st.clone() };
            // T-3963: a platform placed over an anchor adds its platforms to that station
            if let Some(m) = (anchor && e != u32::MAX).then(|| self.anchor_joined(e, s, st.platform)).flatten() {
                match self.join_op(m, e, one, pick) {
                    Ok(op) => {
                        ops.push(op);
                        made.push(m);
                        continue;
                    }
                    Err(i) => {
                        failed = Some(i);
                        break;
                    }
                }
            }
            // T-5034: level with a station on the tracks beside, in it where it can take them
            let s = match (anchor && e != u32::MAX).then(|| self.beside_level(e, s, st.platform)).flatten() {
                Some((m, level)) => {
                    st = self.joining(m, &st);
                    level
                }
                None => s,
            };
            let st = &st;
            if e == u32::MAX {
                // an existing node, `s` its id; at a loose end the platform runs its whole length
                // back along the track, so the joints within it go first as they do for a split (T-860)
                let n = s as u32;
                // T-4877: where pieces of two track counts meet it stands on the one with more tracks, clear of the joint
                match self.anchor_clear_of(n, st, pick) {
                    Some(Ok((node, placed))) => {
                        nodes.push(node);
                        made.push(node);
                        ops.extend(placed);
                        continue;
                    }
                    Some(Err(i)) => {
                        failed = Some(i);
                        break;
                    }
                    None => {}
                }
                let p = self.w.net.node_ports[n as usize];
                if p.n == 1 {
                    let (pe, which) = (p.ends()[0] >> 1, p.ends()[0] & 1);
                    let ps = if which == 0 { 0.0 } else { self.w.net.edge_len[pe as usize] };
                    if let Some((more, _)) = self.unjoin_near(pe, ps, st.platform as f64 + 2.0) {
                        ops.extend(more);
                    }
                }
                ops.push(Op::Station { node: n, data: Some(st.clone()) });
                made.push(n);
                continue;
            }
            // T-3412: within a split's reach of a bare end the platform runs back from it, so the joints
            // within the whole platform go first, as for a station placed on that end
            let reach = if self.bare_end_near(e, s) { st.platform as f64 + 2.0 } else { st.platform as f64 / 2.0 + 2.0 };
            let (more, s) = self.unjoin_near(e, s, reach).unwrap_or((vec![], s));
            // within a split's reach of a joint that stays (unlike pieces, T-1964), or of a bare end (T-3412), on it
            if let Some(n) = self.joint_at(e, &more, s) {
                match anchor.then(|| self.anchor_clear_of(n, st, pick)).flatten() {
                    Some(Ok((node, placed))) => {
                        nodes.push(node);
                        made.push(node);
                        ops.extend(placed);
                        continue;
                    }
                    Some(Err(i)) => {
                        failed = Some(i);
                        break;
                    }
                    None => {}
                }
                ops.extend(more);
                ops.push(Op::Station { node: n, data: Some(st.clone()) });
                made.push(n);
                continue;
            }
            if !anchor {
                ops.extend(more);
                let (node, new_edge) = (self.w.net.alloc_node(), self.w.net.alloc_edge());
                nodes.push(node);
                edges.push(new_edge);
                ops.extend([Op::Split { edge: e, s, node, new_edge }, Op::Station { node, data: Some(st.clone()) }]);
                made.push(node);
                continue;
            }
            match self.anchor_ops(e, s, st, &more, &ops, pick) {
                Ok((node, placed)) => {
                    nodes.push(node);
                    made.push(node);
                    ops.extend(more);
                    ops.extend(placed);
                }
                Err(i) => {
                    failed = Some(i);
                    break;
                }
            }
        }
        if let Some(inv) = sketched {
            self.w.unsketch(inv);
        }
        let r = match failed {
            Some(i) => self.done(Err(vec![i])),
            None => {
                let (ops, fresh) = self.with_loops(ops, &made);
                nodes.extend(fresh.0);
                edges.extend(fresh.1);
                self.attempt(Op::Batch(ops), dry)
            }
        };
        if r != 0 || dry {
            self.release(&nodes, &edges);
        }
        if !dry {
            self.last_stations = if r == 0 { made } else { vec![] };
        }
        // a split refused on a ramp is the platform's ramp, said as such (T-1964)
        if r != 0 && self.issues.iter().any(|i| matches!(i, Issue::SplitPoint { .. })) {
            let net = &self.w.net;
            let ramp = at.iter().any(|&(e, s)| e != u32::MAX && net.edge_ok(e) && geom::on_ramp(net.edge_vert(e), s - 3.0, s + 3.0));
            if ramp {
                self.issues.retain(|i| !matches!(i, Issue::SplitPoint { .. } | Issue::PlatformNotLevel { .. }));
                self.issues.push(Issue::PlatformNotLevel { node: u32::MAX });
            }
        }
        // a platform on a ramp is the reason; the shape a join under it gives that ramp is not
        // something the player drew (T-1917)
        if r != 0 && self.issues.iter().any(|i| matches!(i, Issue::PlatformNotLevel { .. })) {
            self.issues.retain(|i| !matches!(i, Issue::Geom { .. } | Issue::NodeHeading { .. }));
        }
        // a station on a busway is refused for the busway; its ramp or length is not what the player must fix
        if r != 0 && self.issues.iter().any(|i| matches!(i, Issue::BuswayStation { .. })) {
            self.issues.retain(|i| !matches!(i, Issue::PlatformNotLevel { .. } | Issue::PlatformTooLong { .. } | Issue::PlatformJoint { .. } | Issue::PlatformJunction { .. } | Issue::PlatformStation { .. } | Issue::PlatformCrossing { .. }));
        }
        r
    }

    /// T-3971: `ops`, an edit leaving stations `made`, with the passing loops it calls for laid in it (`track::loops`):
    /// each of `made` left on two-way single track with a platform each way stands on double track along its platform.
    /// Also the node and edge ids the loops' splits take, for the caller to give back where the edit is not made.
    pub(super) fn with_loops(&mut self, mut ops: Vec<Op>, made: &[u32]) -> (Vec<Op>, (Vec<u32>, Vec<u32>)) {
        let none = (vec![], vec![]);
        let Ok(inv) = self.w.sketch(Op::Batch(ops.clone()), false) else { return (ops, none) };
        let want: Vec<u32> = made.iter().copied().filter(|&n| crate::track::loops::wants_loop(&self.w.net, n)).collect();
        let plans = crate::track::loops::loop_plans(&self.w.net, &want);
        let (mut splits, mut parts, mut fresh) = (vec![], vec![], (vec![], vec![]));
        for p in &plans {
            let (s, q, f) = self.w.loop_splits(p);
            splits.extend(s);
            parts.extend(q);
            fresh.0.extend(f.0);
            fresh.1.extend(f.1);
        }
        let edges = match parts.is_empty() {
            true => vec![],
            false => match self.w.sketch(Op::Batch(splits.clone()), false) {
                Ok(inv2) => {
                    let e = self.w.loop_edges(&parts, &|_, _| false);
                    self.w.unsketch(inv2);
                    e
                }
                Err(_) => vec![],
            },
        };
        self.w.unsketch(inv);
        if edges.is_empty() {
            self.release(&fresh.0, &fresh.1);
            return (ops, none);
        }
        ops.extend(splits);
        ops.extend(edges);
        (ops, fresh)
    }

    /// T-4877, T-5127: a station placed on node `n` stands as an anchor on its piece instead of on the node where:
    /// - two pieces of different track counts meet (on the piece with more tracks, half a platform and 3 m from the joint,
    ///   as a node's platforms there cannot be tied to tracks), or
    /// - `n` is a dead end (`p.n == 1`) of a multi-track piece placed with a template (`pick.room`), so its platforms keep
    ///   their faces and spread the tracks apart (T-5089 keeps the spread open to the dead end).
    /// Pieces its platform stands over are joined first as for any station. The new node and the ops; None for any other node.
    fn anchor_clear_of(&mut self, n: u32, st: &StationData, pick: Pick) -> Option<Result<(u32, Vec<Op>), Issue>> {
        let net = &self.w.net;
        if !net.node_ok(n) || net.platform_len(n) != 0 {
            return None;
        }
        let p = net.node_ports[n as usize];
        let (w, at_b, is_end) = match p.n {
            1 if pick.room => {
                let (w, at_b) = (p.end[0] >> 1, p.end[0] & 1 == 1);
                if net.edge_recs[w as usize].recs().len() < 2 {
                    return None;
                }
                (w, at_b, true)
            }
            2 => {
                let count = |k: usize| net.edge_recs[(p.end[k] >> 1) as usize].recs().len();
                if count(0) == count(1) {
                    return None;
                }
                let k = if count(0) > count(1) { 0 } else { 1 };
                (p.end[k] >> 1, p.end[k] & 1 == 1, false)
            }
            _ => return None,
        };
        if net.edge_a[w as usize] == net.edge_b[w as usize] {
            return None;
        }
        let (half, len) = (st.platform as f64 / 2.0, net.edge_len[w as usize]);
        let (more, s) = if is_end {
            let end_s = if at_b { len } else { 0.0 };
            let (more, end_s) = self.unjoin_near(w, end_s, st.platform as f64 + 4.0).unwrap_or((vec![], end_s));
            let mut new_len = len;
            for op in &more {
                if let Op::Edge { id, data: None } = op {
                    new_len += self.w.net.edge_len[*id as usize];
                }
            }
            let s = if new_len < st.platform as f64 + 2.0 {
                new_len / 2.0
            } else {
                let pad = 3.0f64.min((new_len - st.platform as f64) / 2.0);
                if at_b { end_s - half - pad } else { half + pad }
            };
            (more, s)
        } else {
            let s = if at_b { len - half - 3.0 } else { half + 3.0 }.clamp(0.0, len);
            self.unjoin_near(w, s, half + 2.0).unwrap_or((vec![], s))
        };
        Some(self.anchor_ops(w, s, st, &more, &[], pick).map(|(node, placed)| (node, more.into_iter().chain(placed).collect())))
    }

    /// T-4037: a station placed inside piece `e` at chainage `s` as an anchor (a node of its own with no ports, its
    /// platforms on the piece's tracks there, the track left whole), with every line over the piece written in parts at
    /// the new cut, planned on the track as `joins` (`unjoin_near`'s ops, applied first) leave it. The new node id and
    /// the ops after `joins`.
    fn anchor_ops(&mut self, e: u32, s: f64, st: &StationData, joins: &[Op], prior: &[Op], pick: Pick) -> Result<(u32, Vec<Op>), Issue> {
        let inv = match joins {
            [] => None,
            _ => Some(self.w.sketch(Op::Batch(joins.to_vec()), false).map_err(|v| v.into_iter().next().unwrap_or(Issue::NoSuchEdge { edge: e }))?),
        };
        let plan = self.anchor_plan(e, s, st, prior, pick);
        if let Some(inv) = inv {
            self.w.unsketch(inv);
        }
        let (nd, data, lines) = plan?;
        let node = self.w.net.alloc_node();
        let mut ops = vec![Op::Node { id: node, data: Some(nd) }, Op::Station { node, data: Some(data) }];
        ops.extend(lines.into_iter().map(|(id, d)| Op::Line { id, data: Some(d) }));
        Ok((node, ops))
    }

    /// `anchor_ops`' node, station and lines. The node goes where a split would put its node (`split_plan`: a piece
    /// boundary within 2 m, refused on a ramp), so the figures are a split station's. Its platforms are the template's
    /// (`template_at`).
    fn anchor_plan(&self, e: u32, s: f64, st: &StationData, prior: &[Op], pick: Pick) -> Result<(NodeData, StationData, Vec<(u32, LineData)>), Issue> {
        let net = &self.w.net;
        let (nd, _, _) = net.split_plan(e, s)?;
        let mid = (net.project(e, nd.x, nd.y).0 * 1000.0).round() / 1000.0;
        let data = StationData { at: self.template_at(e, mid, st.one, pick), ..st.clone() };
        let k = net.anchors_on(e).filter(|&a| net.anchor_of(a).is_some_and(|x| x.1 < mid)).count() as u32;
        // T-4827: a line an earlier anchor of the same edit cut (`prior`) is cut again from that
        let over = |p: &[PathEntry]| p.iter().any(|&p| crate::track::net::path_edge(p) == e);
        let lines = (0..net.line_count() as u32)
            .filter(|&l| net.line_ok(l))
            .filter_map(|l| {
                let earlier = prior.iter().rev().find_map(|o| match o {
                    Op::Line { id, data: Some(d) } if *id == l => Some(d.clone()),
                    _ => None,
                });
                let mut d = match earlier {
                    Some(d) => d,
                    None => over(net.line_path(l)).then(|| net.line_data(l)).flatten()?,
                };
                if !over(&d.path) {
                    return None;
                }
                d.path = net.cut_path(&d.path, e, k);
                Some((l, d))
            })
            .collect();
        Ok((nd, data, lines))
    }

    /// T-3332: the next station placed has its platform on one track, the one nearer `p` (x, y) on
    /// double track; empty `p` for platforms on both tracks, as before.
    pub fn set_station_one(&mut self, p: &[f64]) {
        self.station_one = (p.len() >= 2).then(|| [p[0], p[1]]);
    }

    /// `StationData::one` for a one-track station at chainage `s` of edge `e` (`e` MAX: on node `s`)
    /// whose platform is on the track nearer `pt`; None where one cannot go: anywhere but track
    /// running through with the same tracks both sides.
    fn one_at(&self, e: u32, s: f64, pt: [f64; 2]) -> Option<u8> {
        let net = &self.w.net;
        let (x, y, th, tracks) = if e == u32::MAX {
            let n = s as u32;
            if !self.one_fits(n) {
                return None;
            }
            (net.node_x[n as usize], net.node_y[n as usize], net.node_heading[n as usize], net.node_tracks(n))
        } else {
            let t = net.edge_tracks[e as usize];
            let (x, y, th)= geom::pos_at(net.edge_pieces(e), s);
            (x, y, th, t)
        };
        if tracks == 1 {
            return Some(if e == u32::MAX { 1 } else { self.single_one(e, s) });
        }
        if e != u32::MAX {
            if let Some((one, _)) = self.own_way_pick(e, s, pt) {
                return Some(one);
            }
        }
        // the lane left of the heading carries trains against it on right-hand track
        Some(self.lane_one_at(th, pt, x, y))
    }

    /// `one_at` by the running side's lanes: the one nearer `pt` (a point (x, y) of heading `th` on the piece).
    fn lane_one_at(&self, th: f64, pt: [f64; 2], x: f64, y: f64) -> u8 {
        let left = th.cos() * (pt[1] - y) - th.sin() * (pt[0] - x) > 0.0;
        let along = left != self.w.net.right_hand;
        crate::track::net::one_for_travel(if along { th } else { th + std::f64::consts::PI })
    }

    /// T-4691: on a piece with ways of its own, where the pointer picks one platform at chainage `s`: the track under it
    /// (its key) and `StationData::one` for the way that track runs (the running side's lane when it runs both). None
    /// elsewhere. T-4849: a track still in the blueprint is picked like a built one.
    fn own_way_pick(&self, e: u32, s: f64, pt: [f64; 2]) -> Option<(u8, u8)> {
        let net = &self.w.net;
        if !net.edge_ok(e) || !net.edge_recs[e as usize].own_ways() {
            return None;
        }
        let recs = net.edge_recs[e as usize].recs();
        let under = (self.pointer_slot(e, s, pt).round().max(0.0) as usize).min(recs.len() - 1);
        let (x, y, th) = geom::pos_at(net.edge_pieces(e), s.clamp(0.0, net.edge_len[e as usize]));
        let (lane, way) = (self.lane_one_at(th, pt, x, y), net.slot_ways(e)[under]);
        let along = crate::track::net::one_for_travel(th);
        [lane, 3 - lane].into_iter().find(|&c| Network::platform_way(along, c as usize - 1) & way != 0).map(|c| (c, recs[under].key))
    }

    /// The slot of piece `e`'s tracks `pt` is over at chainage `s`, fractional: slots run from the left looking a to b,
    /// TRACK_PITCH_M apart about the centre line. T-5034: as they are drawn there, pushed aside at stations (`pushed_at`),
    /// so the pointer picks the track it is over.
    fn pointer_slot(&self, e: u32, s: f64, pt: [f64; 2]) -> f64 {
        let net = &self.w.net;
        let s = s.clamp(0.0, net.edge_len[e as usize]);
        let (x, y, th) = geom::pos_at(net.edge_pieces(e), s);
        let left = (crate::track::frame::wrap_dx(pt[0] - x) * -th.sin() + (pt[1] - y) * th.cos()) / net.k_at(y);
        let recs = net.edge_recs[e as usize].recs();
        let offs: Vec<f64> = recs.iter().enumerate().map(|(i, r)| net.edge_recs[e as usize].slot_off_m(i) + self.pushed_at(e, r.key, s)).collect();
        across::slot_at(&offs, left, crate::track::params::TRACK_PITCH_M)
    }

    /// T-5034: how far the stations' spreads push track `key` of piece `e` aside at chainage `s` (ground m, left of `e`
    /// looking a to b): the whole move along a station's platforms, none past them (a pointer in an S reads the track
    /// unmoved).
    pub(super) fn pushed_at(&self, e: u32, key: u8, s: f64) -> f64 {
        self.pushed_at_excluding(e, key, s, &[])
    }

    pub(super) fn pushed_at_excluding(&self, e: u32, key: u8, s: f64, exclude: &[u32]) -> f64 {
        let len = self.w.net.edge_len[e as usize];
        self.w.net.spread_all().pushes.iter().filter(|(n, p)| !exclude.contains(n) && p.piece == e && p.key == key && p.s[0] <= s && (s < p.s[1] || (s <= p.s[1] && (p.l[1] > 0.0 || p.s[1] >= len - 1e-6)))).map(|(_, p)| p.d).sum()
    }

    /// The joint a station at chainage `s` of edge `e` goes on (T-1964): one within a split's 5 m
    /// of the edge's end, after `joins` (`unjoin_near`'s ops, which may have made `e` longer), where
    /// two pieces meet that could not be joined, or the track ends (T-3412; a junction stays refused).
    fn joint_at(&self, e: u32, joins: &[Op], s: f64) -> Option<u32> {
        let net = &self.w.net;
        let (mut a, mut b, mut len) = (net.edge_a[e as usize], net.edge_b[e as usize], net.edge_len[e as usize]);
        for op in joins {
            match op {
                Op::Edge { id, data: Some(d) } if *id == e => (a, b) = (d.a, d.b),
                Op::Edge { id, data: None } => len += net.edge_len[*id as usize],
                _ => {}
            }
        }
        let n = if s < 5.0 { a } else if s > len - 5.0 { b } else { return None };
        let p = &net.node_ports[n as usize];
        let bare = p.n == 1 && a != b;
        ((p.n == 2 && p.side[0] != p.side[1]) || bare).then_some(n).filter(|&n| net.platform_len(n) == 0)
    }

    /// T-3412: chainage `s` of edge `e` is within a split's 5 m of a bare end of track (no other piece, no station).
    fn bare_end_near(&self, e: u32, s: f64) -> bool {
        let net = &self.w.net;
        let (a, b, len) = (net.edge_a[e as usize], net.edge_b[e as usize], net.edge_len[e as usize]);
        let n = if s < 5.0 { a } else if s > len - 5.0 { b } else { return false };
        a != b && net.node_ports[n as usize].n == 1 && net.platform_len(n) == 0
    }

    /// The track beside edge `e` at chainage `s` (T-255, T-3949): `piece_beside`, or the node of that piece level with
    /// `s` where it ends there.
    pub(super) fn pair_beside(&self, e: u32, s: f64) -> Option<(u32, f64)> {
        let net = &self.w.net;
        let (f, sf) = piece_beside(net, e, s)?;
        // level with a loose end or a joint of the pair beside (quad drawn through points, T-423):
        // the twin goes on that node, as a split needs room from it
        let len = net.edge_len[f as usize];
        for (which, at) in [(0, 0.0), (1, len)] {
            let n = net.end_node(f, which);
            let ports = net.node_ports[n as usize].n;
            let near = (sf - at).abs();
            if net.platform_len(n) == 0 && ((ports == 1 && near < JOINT_SNAP) || (ports == 2 && near < 1.0)) {
                return Some((u32::MAX, n as f64));
            }
        }
        Some((f, sf))
    }

    /// The pick `add_station` and `preview_station` take: one track where `set_station_one` set a point, else side
    /// platforms with no pointer (on 3 or more tracks the outer two).
    fn old_pick(&self) -> Pick {
        Pick { template: if self.station_one.is_some() { TEMPLATE_SINGLE } else { TEMPLATE_SIDE }, count: 2, pt: self.station_one, mask: 0, faces: 0, room: false }
    }

    /// T-3963: `StationData::one` for a station of `pick` at chainage `s` of edge `e` (`e` MAX: on node `s`): Single
    /// platform on one or two tracks the track nearer the pointer (`one_at`); T-4675: on one-way single track one
    /// platform whatever the template, as the ghost shows it and as removing the passing loop's second leaves it. Island
    /// is refused on single track.
    pub(super) fn one_for(&self, e: u32, s: f64, pick: Pick) -> Result<u8, Issue> {
        if pick.mask != 0 {
            return Ok(self.part_platforms(e, s, &across::slots_of(pick.mask), pick.faces).1);
        }
        let net = &self.w.net;
        let node = if e == u32::MAX { s as u32 } else { u32::MAX };
        let tracks = if e == u32::MAX { net.node_tracks(node) } else { net.edge_tracks[e as usize] };
        if pick.template == TEMPLATE_ISLAND && tracks == 1 {
            return Err(Issue::IslandHere { node });
        }
        if pick.template == TEMPLATE_SINGLE && tracks <= 2 {
            if let Some(pt) = pick.pt {
                return self.one_at(e, s, pt).ok_or(Issue::OneTrackHere { node });
            }
        }
        let one_way = |e: u32| net.edge_tracks[e as usize] == 1 && matches!(net.edge_way(e), 1 | 2);
        Ok(if e != u32::MAX {
            if one_way(e) { self.single_one(e, s) } else { 0 }
        } else {
            let p = &net.node_ports[node as usize];
            let ends = p.ends();
            if !ends.is_empty() && ends.iter().all(|&c| one_way(c >> 1)) { 1 } else { 0 }
        })
    }

    /// `StationData::one` for a one-platform stop at chainage `s` of single track `e`: on one-way track the way its
    /// trains run (so `anchor_followed` finds its platform on a track running its way), else 1.
    fn single_one(&self, e: u32, s: f64) -> u8 {
        let net = &self.w.net;
        let th = geom::pos_at(net.edge_pieces(e), s.clamp(0.0, net.edge_len[e as usize])).2;
        let along = crate::track::net::one_for_travel(th);
        match net.edge_way(e) {
            1 => along,
            2 => 3 - along,
            _ => 1,
        }
    }

    /// T-3963, T-4774: the platforms a station of `pick` lays on piece `e`, their middle at `mid`, for `one` (from
    /// `one_for`). On one or two tracks, or with no pointer, `anchor_at`'s. On 3 or more the pointer picks
    /// (track-and-service.md "Station templates"): the pick's count of tracks side by side (Single platform one) centred on
    /// it and kept inside the piece, a track still in the blueprint counted as a built one (T-4849: its platform waits for
    /// Construct, `anchor_followed`). Count 2 is the track under the pointer and its neighbour nearer it, the two
    /// either side of the gap under it. The axis two are those `anchor_laid_on` would lay inside the window, the rest extras.
    /// T-3976: and each platform's faces, the template's over its window (`template_faces`), the Single template's the
    /// pointer's side of its track; none where the pick takes no room (`Pick::room`).
    pub(super) fn template_at(&self, e: u32, mid: f64, one: u8, pick: Pick) -> PlatformsAt {
        if pick.mask != 0 {
            return self.part_platforms(e, mid, &across::slots_of(pick.mask), pick.faces).0;
        }
        let net = &self.w.net;
        let Some(pt) = pick.pt.filter(|_| net.edge_ok(e)) else { return net.anchor_at(e, mid, one).into() };
        let recs = net.edge_recs[e as usize].recs();
        let n = recs.len();
        // (T-5034: read where the pointer is, not at the platforms' middle, which a join takes from the station)
        let u = self.pointer_slot(e, net.project(e, pt[0], pt[1]).0, pt);
        let faced = |at: PlatformsAt, first: usize, c: usize| {
            if !pick.room {
                return at;
            }
            let f = template_faces(pick.template, c);
            let single = pick.template == TEMPLATE_SINGLE;
            self.with_faces(e, mid, at, |s| match (s as f64) > u {
                _ if !single && !(first..first + c).contains(&s) => 0,
                _ if !single => f[s - first],
                true => crate::track::net::FACE_LEFT,
                false => crate::track::net::FACE_RIGHT,
            })
        };
        // T-4691: one platform on a piece with ways of its own is on the track under the pointer (`one_at` chose `one` so)
        if pick.template == TEMPLATE_SINGLE {
            if let Some((c, key)) = self.own_way_pick(e, mid, pt).filter(|x| x.0 == one) {
                let mut at = [None; 2];
                at[c as usize - 1] = Some(PlatformAt::On { piece: e, key, mid, face: 0 });
                return faced(at.into(), 0, 1);
            }
        }
        if n < 3 {
            return faced(net.anchor_at(e, mid, one).into(), 0, n);
        }
        let c = if pick.template == TEMPLATE_SINGLE { 1 } else { (pick.count as usize).clamp(2, MAX_TRACKS) }.min(n);
        let first = ((u + 1.0 - c as f64 / 2.0).floor().max(0.0) as usize).min(n - c);
        let window: Vec<usize> = (first..first + c).collect();
        let th = geom::pos_at(net.edge_pieces(e), mid.clamp(0.0, net.edge_len[e as usize])).2;
        let axis = window_axis(&window, &net.slot_ways(e), crate::track::net::one_for_travel(th), net.right_hand);
        let on = |s: usize| PlatformAt::On { piece: e, key: recs[s].key, mid, face: 0 };
        faced(PlatformsAt { axis: axis.map(|s| s.map(on)), extra: window.iter().copied().filter(|&s| !axis.contains(&Some(s))).map(on).collect() }, first, c)
    }

    /// T-3976: `at` with each platform on piece `e` given `face(slot)` (its track's slot, the piece's own left and right),
    /// stored against the fixed axis (`FACE_LEFT`).
    pub(super) fn with_faces(&self, e: u32, mid: f64, mut at: PlatformsAt, face: impl Fn(usize) -> u8) -> PlatformsAt {
        let net = &self.w.net;
        let recs = &net.edge_recs[e as usize];
        for p in at.all_mut() {
            if let PlatformAt::On { piece, key, face: f, .. } = p {
                if let Some(s) = recs.slot_of(*key).filter(|_| *piece == e) {
                    *f = net.face_on_piece(e, mid, face(s as usize));
                }
            }
        }
        at
    }

    /// T-3963, T-5067: the anchor on piece `e` aligned within `STATION_MERGE_ALIGN` of platform length of a placement
    /// `platform` m long at `s`, the nearest: the pick's platforms are added to it (`join_op`). T-5034: on any track
    /// count, a double's or a single's too.
    pub(super) fn anchor_joined(&self, e: u32, s: f64, platform: u16) -> Option<u32> {
        let net = &self.w.net;
        net.anchors_on(e)
            .filter_map(|m| net.anchor_of(m).map(|(_, mm)| (m, (mm - s).abs())))
            .filter(|&(m, d)| merge_aligned(d, platform, net.platform_len(m)))
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|x| x.0)
    }

    /// T-5034, T-5067: a station on a piece beside `e`, among the tracks side by side at chainage `s` (`lanes_around`),
    /// aligned within `STATION_MERGE_ALIGN` of platform length of `s`, the nearest: its anchor there and the chainage
    /// of `e` level with its middle, where the pick's platforms go (in that station, `joining`). None where `e` has one
    /// itself (`anchor_joined`).
    pub(super) fn beside_level(&self, e: u32, s: f64, platform: u16) -> Option<(u32, f64)> {
        let net = &self.w.net;
        if !net.edge_ok(e) || self.anchor_joined(e, s, platform).is_some() {
            return None;
        }
        let lanes = net.lanes_around(e, s, platform as f64).0;
        let mut seen: Vec<u32> = vec![];
        let mut best: Option<(u32, f64)> = None;
        for l in lanes.iter().filter(|l| l.piece != e) {
            if seen.contains(&l.piece) {
                continue;
            }
            seen.push(l.piece);
            for m in net.anchors_on(l.piece) {
                let Some((_, mm)) = net.anchor_of(m) else { continue };
                let d = (mm - l.chain).abs();
                if merge_aligned(d, platform, net.platform_len(m)) && best.is_none_or(|b| d < b.1) {
                    best = Some((m, d));
                }
            }
        }
        let (m, _) = best?;
        let i = m as usize;
        Some((m, net.project(e, net.node_x[i], net.node_y[i]).0))
    }

    /// T-3963: anchor `m` on piece `e` with the platforms of `pick` at its middle added, refused where it has a platform on
    /// each of those tracks already. T-4774: an empty axis place takes the one the template lays there where that is new,
    /// else the first new one, and the rest go past the two, so a one-track station becomes a two-way one.
    /// T-5034: `one` is the pick's (`one_for`), as on 1 or 2 tracks the pick's track is read from it.
    fn join_op(&self, m: u32, e: u32, one: u8, pick: Pick) -> Result<Op, Issue> {
        let net = &self.w.net;
        let (Some(old), Some((_, mid))) = (net.station_data(m), net.anchor_of(m)) else { return Err(Issue::NoSuchNode { node: m }) };
        let key_of = |p: &PlatformAt| match p { PlatformAt::On { key, .. } => Some(*key), _ => None };
        let have: Vec<u8> = old.at.all().filter_map(key_of).collect();
        let want = self.template_at(e, mid, one, pick);
        let mut new: Vec<PlatformAt> = want.all().copied().filter(|p| key_of(p).is_some_and(|k| !have.contains(&k))).collect();
        if new.is_empty() {
            return Err(Issue::PlatformsThere { node: m });
        }
        let mut at = old.at.clone();
        for k in 0..2 {
            if at.axis[k].is_none() && !new.is_empty() {
                let i = want.axis[k].and_then(|w| new.iter().position(|p| *p == w)).unwrap_or(0);
                at.axis[k] = Some(new.remove(i));
            }
        }
        at.extra.extend(new);
        Ok(Op::Station { node: m, data: Some(StationData { at, one: 0, ..old }) })
    }

}

/// T-5067: maximum lengthwise offset between station centres (as a share of platform length) that snaps and merges them.
pub(super) const STATION_MERGE_ALIGN: f64 = 0.12;

/// T-5067: whether a placement of length `platform` at distance `d` along the track from a station of length `other`
/// is aligned closely enough to snap and merge with it.
#[inline]
pub(super) fn merge_aligned(d: f64, platform: u16, other: u16) -> bool {
    other > 0 && d <= STATION_MERGE_ALIGN * (platform as f64 + other as f64) / 2.0
}

/// T-4774: the slots of `window` (side by side, ascending; `ways` the piece's per slot) a station's two axis platforms go
/// on, as `anchor_laid_on` lays them on a whole piece: platform k (along the node's axis `along`, then against it) on the
/// track running its way nearest the window's outer track for that way on the running side, else on the nearest. The way
/// fewer of its tracks run picks first, so a track running both ways is not taken by both.
pub(super) fn window_axis(window: &[usize], ways: &[u8], along: u8, right_hand: bool) -> [Option<usize>; 2] {
    let c = window.len();
    let ab = if right_hand { c - 1 } else { 0 };
    let outer = if along == 1 { [ab, c - 1 - ab] } else { [c - 1 - ab, ab] };
    let runs = |j: usize, k: usize| ways.get(window[j]).is_some_and(|&w| w & Network::platform_way(along, k) != 0);
    let serving = |k: usize| (0..c).filter(|&j| runs(j, k)).count();
    let mut at = [None; 2];
    for k in if serving(1) < serving(0) { [1, 0] } else { [0, 1] } {
        let free = (0..c).filter(|&j| !at.contains(&Some(window[j])));
        at[k] = free.min_by_key(|&j| (!runs(j, k), j.abs_diff(outer[k]), j)).map(|j| window[j]);
    }
    at
}

/// Which way `route_op` tries a route that crosses track at its own level (T-1615).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Ramp {
    Flat,
    /// up from level 0 or above, down from -1 or below
    First,
    Second,
}

/// Where alignment `f`, at height `own` there, crosses other track within `LEVEL_H` of level `base`
/// (flat, fractional or on a ramp, T-5118), as spans of no length; none within `SHARED_NODE_CLEAR`
/// of its ends, where it meets the track it leaves.
pub(super) fn flat_spans(net: &Network, f: &geom::Fit, base: Lv, own: f64) -> Vec<[f64; 2]> {
    let z = base.m();
    let (mut out, mut hits) = (vec![], vec![]);
    for e in net.grid.near(&f.pieces) {
        if !net.edge_ok(e) {
            continue;
        }
        hits.clear();
        crate::track::cross::intersect_alignments(&f.pieces, net.edge_pieces(e), false, &mut hits);
        let v = net.edge_vert(e);
        for &(s, t, overlap) in &hits {
            if overlap || s < SHARED_NODE_CLEAR || s > f.len - SHARED_NODE_CLEAR {
                continue;
            }
            if (geom::height_at(&f.vert, s) - own).abs() < 1e-6 && (geom::height_at(v, t) - z).abs() < LEVEL_H - 1e-6 {
                out.push([s, s]);
            }
        }
    }
    out.sort_by(|a, b| a[0].total_cmp(&b[0]));
    out
}

/// How far each way a crossing at (x, y) is padded (T-1708): with a station within
/// `STATION_ROOM_REACH`, half its platform and 10 m, so the bridge over the crossed track keeps a
/// level stretch for a station of the new track beside it; else 0.
fn station_room(net: &Network, x: f64, y: f64) -> f64 {
    let k = net.k_at(y);
    let reach = STATION_ROOM_REACH * k;
    let mut h: f64 = 0.0;
    for m in 0..net.node_count() {
        let p = net.platform_len(m as u32);
        if p == 0 || !net.node_ok(m as u32) || crate::track::frame::wrap_dx(net.node_x[m] - x).abs() > reach || (net.node_y[m] - y).abs() > reach {
            continue;
        }
        if crate::track::frame::wrap_dx(net.node_x[m] - x).hypot(net.node_y[m] - y) <= reach {
            h = h.max((p as f64 / 2.0 + 10.0) * k);
        }
    }
    h
}

/// A station this near a crossing makes the bridge over it room for one (T-1708), ground m.
const STATION_ROOM_REACH: f64 = 400.0;

/// T-1269: a new node the bridge leaves up, at the level its track reaches.
fn lift_end(ops: &mut [Op], r: &mut Resolved, level: Lv) {
    if r.level != level {
        r.level = level;
        set_node_level(ops, r.node, level);
    }
}

/// The level of the node `node` that `ops` create.
fn set_node_level(ops: &mut [Op], node: u32, level: Lv) {
    for op in ops {
        if let Op::Node { id, data: Some(d) } = op {
            if *id == node {
                d.level = level;
            }
        }
    }
}

/// How far past a platform's end track drawn from the station branches off, m (T-1155): beyond
/// the `JOINT_SNAP` a joint snaps within, and short of a quad station's crossover 50 m out.
pub(super) const BRANCH_CLEAR: f64 = 20.0;

/// T-1155: a route end on a station's node or on track within its platform, as the end the route
/// takes instead, with the station's position when the route branches off (so it leaves away
/// from the station). A station node takes no junction, so the route leaves the track
/// `BRANCH_CLEAR` past the platform's end on the side `toward` lies (or a plain joint within
/// `JOINT_SNAP` of that), or carries on from a track end short of it. A station at the end of its
/// track, clicked on its node or with `toward` out past that end, is extended as it is. Any other
/// end is unchanged.
/// T-3137: the joins (`TrackRec::join`, `Join::code`) a route makes at its end `r` (`out` its corners from there)
/// with double track there. Its own, where it is `single`: the track on `at`'s side of double track's
/// centre line, or with `at` NaN the track beside it, which it meets without crossing the other: on
/// its side of the double track it leaves on its side, else of the other single track there. And
/// where it makes a junction of a plain joint, single track's end there takes the track beside it
/// the same way, as (edge end, join). Every lateral position is 200 m out, as `derive_node` ranks ends.
fn end_joins(net: &Network, r: &Resolved, out: &[Pi], at: (f64, f64), single: bool) -> (u8, Vec<(u32, u8)>) {
    // T-3344: a double drawn at a node of single ends joins those with a set way (`ends_before_double`)
    let singles_first = !single && !r.double;
    if !(r.double || singles_first) || r.dirs.is_empty() || r.dirs.len() > 2 || out.len() < 2 {
        return (0, vec![]);
    }
    let (th, mine) = leaving(net, r, out);
    let left_of = |x: f64, y: f64| th.cos() * (y - r.y) - th.sin() * (x - r.x);
    // the ends there already: (edge end, lateral, double, on the route's side); a split's halves
    // run along the centre line
    let split = r.ops.iter().any(|o| matches!(o, Op::Split { .. }));
    let there: Vec<(u32, f64, bool, bool)> = if split {
        vec![(u32::MAX, 0.0, true, true), (u32::MAX, 0.0, true, false)]
    } else {
        net.node_ports[r.node as usize]
            .ends()
            .iter()
            .filter_map(|&c| {
                let (e, which) = (c >> 1, c & 1);
                let (pcs, len) = (net.edge_pieces(e), net.edge_len[e as usize]);
                if pcs.is_empty() {
                    return None;
                }
                let d = len.min(200.0);
                let (h, (x, y, _)) = if which == 0 { (geom::pos_at(pcs, 0.0).2, geom::pos_at(pcs, d)) } else { (geom::pos_at(pcs, len).2 + PI, geom::pos_at(pcs, len - d)) };
                Some((c, left_of(x, y), net.edge_tracks[e as usize] == 2, (h - th).cos() > 0.0))
            })
            .collect()
    };
    let beside = |me: f64, others: &[(f64, bool)]| -> u8 {
        match others.iter().find(|o| o.1) {
            Some(d) => if me > d.0 { 1 } else { 2 },
            None if !others.is_empty() && others.iter().all(|o| me > o.0) => 1,
            None if !others.is_empty() && others.iter().all(|o| me < o.0) => 2,
            None => 0,
        }
    };
    let same: Vec<(f64, bool)> = there.iter().filter(|t| t.3).map(|t| (t.1, t.2)).collect();
    let geometric = beside(mine, &same);
    // T-3609: where double track splits into singles (only singles on the route's side), the single takes
    // the track on its own side whatever the pointer: the far one would cross the other single's leg
    let split_into_singles = !same.is_empty() && same.iter().all(|o| !o.1) && geometric != 0;
    // T-3956: single track carries on one track of the double across, never both (the automatic merge is gone): the
    // pointer's track, else the one on its side, else the one on the side the route bends to. A route dead straight
    // with no point named stays unjoined for the next single there to join by place (T-3609); the tool always names
    // one (`Tools.joinPoint`).
    let side = |l: f64, dead: f64| if l > dead { 1 } else if l < -dead { 2 } else { 0 };
    let own = if !single || !there.iter().any(|t| !t.3 && t.2) {
        0
    } else {
        let picked = if at.0.is_finite() && at.1.is_finite() && !split_into_singles { side(left_of(at.0, at.1), 0.0) } else { geometric };
        if picked != 0 { picked } else { side(mine, STRAIGHT_ON_M) }
    };
    let mut theirs = vec![];
    if !split && !singles_first && r.new_junction && there.iter().any(|t| !t.3 && t.2) {
        for t in there.iter().filter(|t| t.3) {
            let e = (t.0 >> 1) as usize;
            if net.edge_tracks[e] != 1 || net.end_join(t.0) != Join::Auto {
                continue;
            }
            let mut others: Vec<(f64, bool)> = there.iter().filter(|u| u.3 && u.0 != t.0).map(|u| (u.1, u.2)).collect();
            others.push((mine, !single));
            let j = beside(t.1, &others);
            if j != 0 {
                theirs.push((t.0, j));
            }
        }
    }
    if singles_first && !split {
        theirs = ends_before_double(net, &there);
    }
    (own, theirs)
}

/// T-4994: the ghost polylines, per-segment km/h and `Strokes.lane` values of the pieces `pieces` laid by a route plan
/// (`bundle_ends`), read from the trial network `net` (`drawn_tracks`, `s_cap`) with the same end easing as built track
/// (`network.ts` `easedAlong`). Consecutive polylines are separated by a `-1.0` speed entry.
fn preview_bundle_pieces(net: &Network, pieces: &[u32], kind: TrackKind) -> (Vec<f64>, Vec<f32>, Vec<u8>) {
    const EASE_M: f64 = 80.0;
    const TAPER_M: f64 = 40.0;
    const OFFSET_STEP_M: f64 = 5.0;
    let smooth = |x: f64| {
        let t = x.clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    let drawn = net.drawn_tracks_for(pieces);
    let scaled = net.frame().scaled();
    let old = geom::ramps().old;
    let mut pts = vec![];
    let mut speeds = vec![];
    let mut lanes = vec![];
    for &e in pieces {
        if !net.edge_ok(e) {
            continue;
        }
        let ei = e as usize;
        let pcs = net.edge_pieces(e);
        if pcs.is_empty() {
            continue;
        }
        let vert = net.edge_vert(e);
        let len = net.edge_len[ei];
        let n = net.edge_tracks[ei];
        let trs: Vec<(f64, f64, f64)> = net.piece_tracks(e).map(|t| {
            let own = net.track(t).off as f64;
            let end = drawn.get(&t).copied().unwrap_or([own as f32; 2]);
            let ea = if end[0].is_finite() { end[0] as f64 } else { own };
            let eb = if end[1].is_finite() { end[1] as f64 } else { own };
            (own, ea, eb)
        }).collect();
        if trs.is_empty() {
            continue;
        }
        let moves = trs.iter().any(|&(o, a, b)| (a - o).abs() > 1e-6 || (b - o).abs() > 1e-6);
        let reach = if n == 1 { EASE_M.min(len) } else { TAPER_M.min(len / 2.0).max(1.0) };
        let off_at = |t: usize, s: f64| {
            let (own, ea, eb) = trs[t];
            let (da, db) = (ea - own, eb - own);
            if da.abs() <= 1e-6 && db.abs() <= 1e-6 {
                return own;
            }
            if n == 1 {
                let ls = EASE_M.min(len).max(1e-6);
                own + da * (1.0 - smooth(s / ls)) + db * (1.0 - smooth((len - s) / ls))
            } else {
                let lt = TAPER_M.min(len / 2.0).max(1.0);
                own + da * (1.0 - s / lt).max(0.0) + db * (1.0 - (len - s) / lt).max(0.0)
            }
        };
        let mut ss = render_chainages(pcs, vert);
        if moves && len > 0.0 {
            let mut extra = vec![];
            for w in ss.windows(2) {
                let (s0, s1) = (w[0], w[1]);
                if s1 - s0 > OFFSET_STEP_M && (s0 < reach || s1 > len - reach) {
                    let mut d = OFFSET_STEP_M;
                    while d < s1 - s0 - 1e-6 {
                        let s = s0 + d;
                        if s < reach || s > len - reach {
                            extra.push(s);
                        }
                        d += OFFSET_STEP_M;
                    }
                }
            }
            if !extra.is_empty() {
                ss.extend(extra);
                ss.sort_by(f64::total_cmp);
                ss.dedup_by(|a, b| (*a - *b).abs() < 1e-6);
            }
        }
        if ss.len() < 2 {
            continue;
        }
        let cap = kind.v_cap_on(vert).min(net.s_cap(e).unwrap_or(f64::INFINITY));
        let lims = geom::limits(pcs, vert, old, cap);
        let apart = n == 2 && trs.len() >= 2 && (trs[0].0 - trs[1].0).abs() > TRACK_PITCH_M + 1e-3;
        let tracks_out: Vec<Option<usize>> = if n == 1 || (n == 2 && !apart) { vec![None] } else { (0..trs.len()).map(Some).collect() };
        for only in tracks_out {
            if !pts.is_empty() {
                speeds.push(-1.0);
                lanes.push(0);
            }
            for &s in &ss {
                let (x, y, th) = geom::pos_at(pcs, s);
                let shift = match only {
                    Some(t) => off_at(t, s),
                    None if n == 1 => off_at(0, s),
                    None => (off_at(0, s) + off_at(1, s)) / 2.0,
                };
                let k = shift * kk(scaled, y);
                pts.extend([x - th.sin() * k, y + th.cos() * k, geom::height_at(vert, s)]);
            }
            for w in ss.windows(2) {
                let mid = (w[0] + w[1]) * 0.5;
                let i = lims.partition_point(|l| l.s0 <= mid).saturating_sub(1);
                speeds.push((lims[i].v * 3.6) as f32);
                let lane = match only {
                    Some(_) => 0,
                    None if n == 1 => 0,
                    None => (255.0 * ((off_at(0, mid) - off_at(1, mid)).abs() / TRACK_PITCH_M).clamp(0.0, 1.0)).round() as u8,
                };
                lanes.push(lane);
            }
        }
    }
    (pts, speeds, lanes)
}

/// T-4674: `Network::bundle_pick` for a route of `k` tracks leaving its end `r` (`out` its corners from there): aimed at the
/// pointer's join point `at` (m left of the node looking out along the route; none: the middle), leaning to the side the
/// route bends to.
fn end_pick(net: &Network, r: &Resolved, out: &[Pi], at: (f64, f64), k: usize) -> Option<crate::track::net::conns::BundlePick> {
    let (th, mine) = leaving(net, r, out);
    let aim = if at.0.is_finite() && at.1.is_finite() { (th.cos() * (at.1 - r.y) - th.sin() * (at.0 - r.x)) / kk(net.frame().scaled(), r.y) } else { 0.0 };
    let lean = if mine > STRAIGHT_ON_M { 1.0 } else if mine < -STRAIGHT_ON_M { -1.0 } else { 0.0 };
    net.bundle_pick(r.node, th, k, aim, lean)
}

/// T-4993: `Network::bundle_widen` for a route of `k` tracks leaving its end `r` (`out` its corners from there, `drawn_w`
/// its piece end at `r.node`), reading the narrower piece across `at_node` (differs from `r.node` when `end_station_shift`
/// moved a dead-end station's end onto a stub).
fn end_widen(net: &Network, r: &Resolved, out: &[Pi], k: usize, drawn_w: usize, at_node: u32) -> Option<crate::track::net::conns::BundleWiden> {
    let (th, mine) = leaving(net, r, out);
    let lean = if mine > STRAIGHT_ON_M { 1.0 } else if mine < -STRAIGHT_ON_M { -1.0 } else { 0.0 };
    net.bundle_widen(at_node, th, k, drawn_w, lean)
}

/// T-4727: route end `r` (`toward` the route's next point) moved onto the track `e` m left of it looking out along the
/// route, across the way it leaves; an end with no heading (open ground) stays where it was clicked.
fn on_track(r: &Resolved, e: f64, toward: (f64, f64), scaled: bool) -> Resolved {
    match nearer_dir(r, toward) {
        Some(dir) if e != 0.0 => {
            let k = e * kk(scaled, r.y);
            Resolved { x: r.x - dir.sin() * k, y: r.y + dir.cos() * k, ..r.clone() }
        }
        _ => r.clone(),
    }
}

/// T-4727: vertices `v` moved `d` ground m to the left looking from the first to the last: each leg moved parallel, each
/// corner to where its moved legs meet, a radius set on it kept concentric (a left turn's `d` less, a right turn's `d`
/// more), on the millimetre grid. None where a corner turns back on itself or a leg has no length.
pub(super) fn moved_left(v: &[Pi], d: f64, scaled: bool) -> Option<Vec<Pi>> {
    let n = v.len();
    // leg i's left normal, from vertex i to i + 1
    let normal = |i: usize| {
        let (dx, dy) = (v[i + 1].x - v[i].x, v[i + 1].y - v[i].y);
        let l = dx.hypot(dy);
        (l > 1e-9).then(|| (-dy / l, dx / l))
    };
    if n < 2 {
        return None;
    }
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let (m, turn) = if i == 0 || i == n - 1 {
            (normal(if i == 0 { 0 } else { n - 2 })?, 0.0)
        } else {
            let (a, b) = (normal(i - 1)?, normal(i)?);
            let c = 1.0 + a.0 * b.0 + a.1 * b.1;
            if c < 1e-3 {
                return None;
            }
            (((a.0 + b.0) / c, (a.1 + b.1) / c), a.0 * b.1 - a.1 * b.0)
        };
        let k = d * kk(scaled, v[i].y);
        let mut p = Pi { x: v[i].x + m.0 * k, y: v[i].y + m.1 * k, ..v[i] };
        if p.radius > 0.0 && turn != 0.0 {
            p.radius = (p.radius - d * turn.signum()).max(QUANT);
        }
        out.push(p.quantised());
    }
    Some(out)
}

/// T-4826: track end `end` of track `slot` of piece `piece` given id `id` in `ops`: in the piece's last record there, else
/// in one put first, so a piece the route splits is split with its ids (the halves keep their outer ends').
fn set_end_id(ops: &mut Vec<Op>, net: &Network, piece: u32, slot: usize, end: usize, id: u32) {
    if let Some(Op::Edge { data: Some(d), .. }) = ops.iter_mut().rev().find(|o| matches!(o, Op::Edge { id, data: Some(_) } if *id == piece)) {
        d.tracks.recs_mut()[slot].end[end] = id;
    } else if let Some(mut d) = net.edge_data(piece) {
        d.tracks.recs_mut()[slot].end[end] = id;
        ops.insert(0, Op::Edge { id: piece, data: Some(d) });
    }
}

/// T-4674: track `slot` of piece `piece` given join `join` at its end `end` in `ops`, as `set_end_id` gives an id.
fn set_end_join(ops: &mut Vec<Op>, net: &Network, piece: u32, slot: usize, end: usize, join: Join) {
    if let Some(Op::Edge { data: Some(d), .. }) = ops.iter_mut().rev().find(|o| matches!(o, Op::Edge { id, data: Some(_) } if *id == piece)) {
        d.tracks.recs_mut()[slot].join[end] = join;
    } else if let Some(mut d) = net.edge_data(piece) {
        d.tracks.recs_mut()[slot].join[end] = join;
        ops.insert(0, Op::Edge { id: piece, data: Some(d) });
    }
}

/// The heading a route leaves its end `r` by (one of `r.dirs`, which must be 1 or 2; `out` the route's corners from
/// there, 2 or more), and how far left of it the route lies 200 m out (`end_joins`).
fn leaving(net: &Network, r: &Resolved, out: &[Pi]) -> (f64, f64) {
    let (dx, dy) = (out[1].x - r.x, out[1].y - r.y);
    let along = |th: f64| th.cos() * dx + th.sin() * dy;
    // (a loose end has one: the way it carries on, T-3190)
    let th = if r.dirs.len() == 1 || along(r.dirs[0]) >= along(r.dirs[1]) { r.dirs[0] } else { r.dirs[1] };
    let left_of = |x: f64, y: f64| th.cos() * (y - r.y) - th.sin() * (x - r.x);
    let f = geom::fit_in(out, net.frame().scaled());
    let mine = match f.pieces.is_empty() {
        true => out[1..].iter().map(|p| left_of(p.x, p.y)).find(|l| l.abs() > 0.5).unwrap_or(0.0),
        false => {
            let (x, y, _) = geom::pos_at(&f.pieces, f.len.min(200.0));
            left_of(x, y)
        }
    };
    (th, mine)
}

/// T-4067: the track end across the node at route end `r` (an existing node; `out` the route's corners from there)
/// nearest the pointer's join point `at` (none without one), where it connects to nothing (`Join::Loose`) or is
/// linked by hand (`Join::Link`): as (piece end code, slot). Each track end lies at the node's point, its
/// offset off its piece's centre line, as the map draws it. None where the nearest is any other.
fn link_pick(net: &Network, r: &Resolved, out: &[Pi], at: (f64, f64)) -> Option<(u32, usize)> {
    if !(at.0.is_finite() && at.1.is_finite()) || r.dirs.is_empty() || out.len() < 2 || !r.ops.is_empty() || !net.node_ok(r.node) {
        return None;
    }
    let (dx, dy) = (out[1].x - r.x, out[1].y - r.y);
    let along = |th: f64| th.cos() * dx + th.sin() * dy;
    let th = if r.dirs.len() == 1 || along(r.dirs[0]) >= along(r.dirs[1]) { r.dirs[0] } else { r.dirs[1] };
    let k = kk(net.frame().scaled(), r.y);
    let mut best: Option<(f64, u32, usize, Join)> = None;
    for &c in net.node_ports[r.node as usize].ends() {
        let (e, which) = (c >> 1, c & 1);
        let (pcs, len) = (net.edge_pieces(e), net.edge_len[e as usize]);
        if pcs.is_empty() {
            continue;
        }
        // its heading leaving the node, and its a to b heading there
        let h = if which == 0 { geom::pos_at(pcs, 0.0).2 } else { geom::pos_at(pcs, len).2 + PI };
        if (h - th).cos() > 0.0 {
            continue;
        }
            let ab = if which == 0 { h } else { h - PI };
        let recs = net.edge_recs[e as usize].recs();
        for t in net.piece_tracks(e) {
            let tr = net.track(t);
            let Some(slot) = recs.iter().position(|q| q.key == tr.key) else { continue };
            // (metres to the frame's units there)
            let off = tr.off as f64 * k;
            let (x, y) = (r.x - off * ab.sin(), r.y + off * ab.cos());
            let d = (x - at.0).hypot(y - at.1);
            if best.as_ref().map_or(true, |b| d < b.0) {
                best = Some((d, c, slot, recs[slot].join[which as usize]));
            }
        }
    }
    match best? {
        (_, c, slot, Join::Loose | Join::Link) => Some((c, slot)),
        _ => None,
    }
}

/// T-3956: a route this few metres off its start's heading 200 m out runs straight on (`end_joins`).
const STRAIGHT_ON_M: f64 = 1.0;

/// A double drawn out of a node where single ends already are: each single on the far side whose
/// way the player set joins the track that carries it, as `set_edge_oneway` does, so the double
/// does not send trains against the way. An end with no way stays unjoined; the next single drawn
/// there joins it by lateral place (`end_joins`' `theirs`).
fn ends_before_double(net: &Network, there: &[(u32, f64, bool, bool)]) -> Vec<(u32, u8)> {
    there
        .iter()
        .filter(|t| {
            let e = (t.0 >> 1) as usize;
            !t.3 && !t.2 && net.edge_tracks[e] == 1 && net.end_join(t.0) == Join::Auto
        })
        .filter_map(|t| match net.oneway_of(t.0 >> 1) {
            w @ 1..=2 => Some((t.0, crate::track::ways::join_for((w == 1) == (t.0 & 1 == 0), net.right_hand).code())),
            _ => None,
        })
        .collect()
}

fn branch_end(net: &Network, end: End, toward: (f64, f64)) -> Result<(End, Option<(f64, f64)>), Issue> {
    let station = |n: u32| net.node_ok(n) && net.platform_len(n) > 0 && net.node_ports[n as usize].n > 0;
    // T-4037: the anchors on piece `e` whose platform reaches within 1 m of chainage `s`, with how far their middle is
    let anchors_near = |e: u32, s: f64| {
        net.anchors_on(e).filter_map(move |m| net.anchor_of(m).map(|a| (m, (a.1 - s).abs()))).filter(|&(m, d)| d < net.platform_reach(m) + 1.0)
    };
    let n = match end {
        End::Node(n) if station(n) => n,
        End::Node(n) if net.node_ok(n) && net.platform_len(n) > 0 && net.anchor_of(n).is_some() => n,
        End::Edge { e, x, y } if net.edge_ok(e) => {
            let (s, _) = net.project(e, x, y);
            let len = net.edge_len[e as usize];
            let ends = [(0, s), (1, len - s)].into_iter().map(|(w, d)| (net.end_node(e, w), d)).filter(|&(m, d)| station(m) && d < net.platform_reach(m) + 1.0);
            match ends.chain(anchors_near(e, s)).min_by(|a, b| a.1.total_cmp(&b.1)) {
                Some((m, _)) => m,
                None => return Ok((end, None)),
            }
        }
        _ => return Ok((end, None)),
    };
    let i = n as usize;
    let (sx, sy, h) = (net.node_x[i], net.node_y[i], net.node_heading[i]);
    let d = net.platform_reach(n) + BRANCH_CLEAR;
    let (e, s) = match net.anchor_of(n) {
        // an anchor: along its piece from its middle, on the side `toward` lies
        Some((e, mid)) => {
            let th = geom::pos_at(net.edge_pieces(e), mid).2;
            (e, if (toward.0 - sx) * th.cos() + (toward.1 - sy) * th.sin() >= 0.0 { mid + d } else { mid - d })
        }
        None => {
            let p = net.node_ports[i];
            // the port on the side `toward` lies (side 1 leaves along the heading)
            let want = if (toward.0 - sx) * h.cos() + (toward.1 - sy) * h.sin() >= 0.0 { 1 } else { 0 };
            let Some(k) = (0..p.n as usize).find(|&k| p.side[k] == want) else {
                return Ok((End::Node(n), None));
            };
            let (e, which) = (p.end[k] >> 1, p.end[k] & 1);
            (e, if which == 0 { d } else { net.edge_len[e as usize] - d })
        }
    };
    let room = Issue::BranchNoRoom { node: n };
    match locate_or_stop(net, e, s) {
        Ok(Loc::Split(e2, s2)) => {
            // clear of another station's platform reaching in along that piece, or on it
            let len = net.edge_len[e2 as usize];
            for (w, dist) in [(0, s2), (1, len - s2)] {
                let m = net.end_node(e2, w);
                if station(m) && dist < net.platform_reach(m) + 1.0 {
                    return Err(room);
                }
            }
            if anchors_near(e2, s2).any(|(m, _)| m != n) {
                return Err(room);
            }
            let (x, y, _) = geom::pos_at(net.edge_pieces(e2), s2);
            Ok((End::Edge { e: e2, x, y }, Some((sx, sy))))
        }
        Ok(Loc::Node(m)) => Ok((End::Node(m), Some((sx, sy)))),
        Err(m) if m != u32::MAX && net.node_ports[m as usize].n == 1 && net.platform_len(m) == 0 => Ok((End::Node(m), None)),
        Err(_) => Err(room),
    }
}

/// T-3690: a route end on track within a split's `SPLIT_ROOM` of the piece's end, where a click can
/// put it: on a plain joint (it becomes the junction, as a click on the joint makes), on a bare end
/// when the route carries on past it, else the split slid in to `SPLIT_ROOM` (a junction, a
/// station's node, a hairpin, a bare end the route heads back from). A piece too short for that is
/// left to refuse. Any other end is unchanged.
fn split_room(net: &Network, end: End, toward: (f64, f64)) -> End {
    let End::Edge { e, x, y } = end else { return end };
    if !net.edge_ok(e) {
        return end;
    }
    let (s, _) = net.project(e, x, y);
    let len = net.edge_len[e as usize];
    if (SPLIT_ROOM..=len - SPLIT_ROOM).contains(&s) {
        return end;
    }
    let which = if s < len / 2.0 { 0 } else { 1 };
    let n = net.end_node(e, which);
    let i = n as usize;
    let p = &net.node_ports[i];
    if net.platform_len(i as u32) == 0 && net.edge_a[e as usize] != net.edge_b[e as usize] {
        if p.n == 2 && p.side[0] != p.side[1] {
            return End::Node(n);
        }
        if p.n == 1 {
            // into the track from its end, against the way to the route's next point
            let pcs = net.edge_pieces(e);
            let inner = geom::pos_at(pcs, if which == 0 { len.min(1.0) } else { (len - 1.0).max(0.0) });
            let (nx, ny) = (net.node_x[i], net.node_y[i]);
            if (inner.0 - nx) * (toward.0 - nx) + (inner.1 - ny) * (toward.1 - ny) < 0.0 {
                return End::Node(n);
            }
        }
    }
    // a little past the limit, so the chainage the split projects back to is not a hair short
    let room = SPLIT_ROOM + 0.1;
    if len < 2.0 * room {
        return end;
    }
    let (x, y, _) = geom::pos_at(net.edge_pieces(e), if which == 0 { room } else { len - room });
    End::Edge { e, x, y }
}

fn bare_end(net: &Network, n: u32) -> bool {
    net.node_ok(n) && net.node_ports[n as usize].n == 1 && net.platform_len(n) == 0
}

/// T-3713: a bare track end the route reaches from the track's own side (it would turn back on itself
/// there) becomes a spot `SPLIT_ROOM` + 0.1 m in along that track, a branch as one clicked there. A piece
/// under twice that is left as it is.
fn back_on_bare(net: &Network, end: End, toward: (f64, f64)) -> End {
    let End::Node(n) = end else { return end };
    if !bare_end(net, n) {
        return end;
    }
    let i = n as usize;
    let (e, which) = (net.node_ports[i].end[0] >> 1, net.node_ports[i].end[0] & 1);
    if !net.edge_ok(e) || net.edge_a[e as usize] == net.edge_b[e as usize] {
        return end;
    }
    let len = net.edge_len[e as usize];
    let room = SPLIT_ROOM + 0.1;
    if len < 2.0 * room {
        return end;
    }
    let pcs = net.edge_pieces(e);
    let inner = geom::pos_at(pcs, if which == 0 { len.min(1.0) } else { (len - 1.0).max(0.0) });
    let (nx, ny) = (net.node_x[i], net.node_y[i]);
    if (inner.0 - nx) * (toward.0 - nx) + (inner.1 - ny) * (toward.1 - ny) <= 0.0 {
        return end;
    }
    let (x, y, _) = geom::pos_at(pcs, if which == 0 { room } else { len - room });
    End::Edge { e, x, y }
}

/// T-3027: the ramp lengths per level `route_op` tries, m: the target's (up to the kind's top speed),
/// then 200 m and the kind's floor where shorter.
pub(super) fn ramp_tries(kmh: f64, kind: TrackKind) -> Vec<u16> {
    let floor = kind.ramp_floor();
    let want = ramp_for(kmh.min(kind.spec().v_cap_kmh), floor);
    let mut out = vec![want];
    for l in [RAMP_PER_LEVEL as u16, floor as u16] {
        if l < *out.last().unwrap() {
            out.push(l);
        }
    }
    out
}

/// T-3712: a route end on a ramp would split it, and a node has one level: the refusal names the ramp
/// (`split_plan` reads the same +-1 m).
fn on_ramp_end(net: &Network, end: End) -> Result<(), Issue> {
    let End::Edge { e, x, y } = end else { return Ok(()) };
    if !net.edge_ok(e) {
        return Ok(());
    }
    let (s, _) = net.project(e, x, y);
    if geom::on_ramp(net.edge_vert(e), s - 1.0, s + 1.0) {
        return Err(Issue::SplitRamp { edge: e });
    }
    Ok(())
}

/// A branch past a platform (`branch_end`) leaves its junction away from the station at `from`.
fn leave_away(r: &mut Resolved, from: Option<(f64, f64)>) {
    if let Some((sx, sy)) = from {
        r.dirs.retain(|d| d.cos() * (r.x - sx) + d.sin() * (r.y - sy) > 0.0);
    }
}

/// T-3027: what a drawn piece stores for ramps of `m` per level: 0 for 200 m off high-speed track,
/// where old track's 200 m ramps (no limit) and new ones (160 km/h) run alike under the track's
/// cap, so a save with none of the other kinds is as it was.
pub(super) fn stored_ramp(m: u16, kind: TrackKind) -> u16 {
    if m == RAMP_PER_LEVEL as u16 && !kind.is_hsr() { 0 } else { m }

}

/// T-3963: the station tool's templates (03-tools.md "The station tool"), `add_station_as`'s `template`.
/// T-4776, T-4865: the smallest radius on the centre line of a route of `tracks` of `kind` at `pitch`: the kind's least,
/// and where the outer tracks lie beyond a standard double's half-pitch, its inner track's (`tight_for`'s rule).
fn route_min_radius(kind: TrackKind, tracks: u8, pitch: f64) -> f64 {
    let out = outer_offset_at(tracks as usize, pitch);
    kind.spec().min_radius + if out > TRACK_PITCH_M / 2.0 + 1e-6 { out } else { 0.0 }
}

pub const TEMPLATE_SIDE: u8 = 0;
pub const TEMPLATE_ISLAND: u8 = 1;
pub const TEMPLATE_SINGLE: u8 = 2;

/// A station's template and the pointer that picks its tracks (sim x, y; None: the template's default tracks). T-4774:
/// `count`, the tracks Side platforms and an island cover on a piece of 3 or more (2 to `MAX_TRACKS`; 0 is 2).
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Pick {
    pub template: u8,
    pub count: u8,
    pub pt: Option<[f64; 2]>,
    /// T-4827: the slots of the piece (bit i: slot i) the platforms go on, where a window covers tracks of several pieces
    /// (`across_parts`); 0 for the window the pointer and count pick on the piece.
    pub mask: u32,
    /// T-3976: with `mask`, those slots' faces (`Part`'s), the window's faces worked out across all its pieces.
    pub faces: u32,
    /// T-3976: the platforms get the template's faces and so take room: the station tool's; not `add_station`'s (the old
    /// API) or a free station's (its own short new track has no room for an S).
    pub room: bool,
}

/// T-3976 (notes/T-4758.md W1): the faces `template` gives the `c` tracks of its window, left to right (`FACE_LEFT` toward
/// the first): Side the outer two facing out and those between paired into islands from the left, an odd one left over
/// facing right; Island pairs from the left, an odd last one facing out. None on one track; the Single template's one
/// platform faces the pointer's side (`template_at`).
pub(super) fn template_faces(template: u8, c: usize) -> Vec<u8> {
    use crate::track::net::{FACE_LEFT, FACE_RIGHT};
    let island = |j: usize| if j % 2 == 0 { FACE_RIGHT } else { FACE_LEFT };
    match template {
        TEMPLATE_ISLAND if c >= 2 => (0..c).map(island).collect(),
        TEMPLATE_SIDE if c >= 2 => (0..c).map(|j| if j == 0 { FACE_LEFT } else if j == c - 1 { FACE_RIGHT } else { island(j - 1) }).collect(),
        _ => vec![0; c],
    }
}

#[cfg(test)]
#[path = "template_tests.rs"]
mod template_tests;
