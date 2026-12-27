//! Platform span obstacles and shift calculation when resizing a station (E31).

use super::*;

pub(crate) const END_PAD: f64 = 3.0;

#[derive(Clone, Copy)]
pub(super) enum ObstacleKind {
    Ramp,
    Crossing,
    BpCrossover,
    BpBranch,
    Station(u32),
}

#[derive(Clone, Copy)]
pub(super) struct SpanObstacle {
    pub kind: ObstacleKind,
    pub from: f64,
    pub to: f64,
    /// The piece it is, or for a station the piece the span is on.
    pub by: u32,
}

impl Network {
    /// Whether a planned branch at blueprint node `bp_node` on `piece` joins or crosses any track in `keys`.
    fn bp_branch_touches_keys(&self, bp_node: u32, piece: u32, keys: &[u8]) -> bool {
        let p = &self.ports_at(bp_node);
        let has_branch = p.ends().iter().any(|&c| {
            let pe = c >> 1;
            self.edge_ok(pe) && !self.edge_recs[pe as usize].is_crossover()
        });
        if !has_branch {
            return false;
        }
        let nt = self.node_compiled(bp_node);
        let mut mine: Vec<(f64, f64)> = Vec::with_capacity(keys.len());
        let mut branches: Vec<(f64, f64)> = Vec::new();
        for (a, b) in self.junction_moves(bp_node) {
            let (x, y) = (&nt.ends[a], &nt.ends[b]);
            let (ta, tb) = (self.track(x.track), self.track(y.track));
            let a_branch = ta.piece != piece && !self.edge_recs[ta.piece as usize].is_crossover();
            let b_branch = tb.piece != piece && !self.edge_recs[tb.piece as usize].is_crossover();
            if (a_branch && tb.piece == piece && keys.contains(&tb.key))
                || (b_branch && ta.piece == piece && keys.contains(&ta.key))
            {
                return true;
            }
            if !self.node_flying[bp_node as usize] {
                let i = self.end_at(bp_node, x).port as usize;
                let mv = if p.side[i] == 0 { (x.pos as f64, y.pos as f64) } else { (y.pos as f64, x.pos as f64) };
                if a_branch || b_branch {
                    branches.push(mv);
                } else if ta.piece == piece && keys.contains(&ta.key) {
                    mine.push(mv);
                }
            }
        }
        mine.iter().any(|&m| branches.iter().any(|&o| (m.0 - o.0) * (m.1 - o.1) < 0.0))
    }

    /// Every ramp, flat crossing, blueprint crossover/branch and overlapping anchor station on `piece` touching
    /// `[from, to]` on tracks `keys` (excluding `node`), with each obstacle's chainage span `[from, to]` on `piece`.
    pub(super) fn span_obstacles(
        &self,
        node: u32,
        piece: u32,
        from: f64,
        to: f64,
        keys: &[u8],
        idx: Option<&PlatformIndex>,
    ) -> Vec<SpanObstacle> {
        let mut out = vec![];
        for w in self.edge_vert(piece).windows(2) {
            if w[0][1] != w[1][1] && w[1][0] > from + 1e-6 && w[0][0] < to - 1e-6 {
                out.push(SpanObstacle { kind: ObstacleKind::Ramp, from: w[0][0], to: w[1][0], by: piece });
            }
        }
        for (s, by) in self.crossed_at(piece) {
            if crossing_hits_span(s, from, to) {
                out.push(SpanObstacle { kind: ObstacleKind::Crossing, from: s, to: s, by });
            }
        }
        for b in self.edge_recs[piece as usize].blueprint_nodes() {
            let s = b.chainage();
            if s < to + 1.0 && from - 1.0 < s && self.bp_branch_touches_keys(b.node, piece, keys) {
                let by = self.node_ports[b.node as usize].ends()[0] >> 1;
                out.push(SpanObstacle { kind: ObstacleKind::BpBranch, from: s, to: s, by });
            }
            for &port in self.node_ports[b.node as usize].ends() {
                let xo = port >> 1;
                if self.edge_built[xo as usize] || !self.edge_recs[xo as usize].is_crossover() {
                    continue;
                }
                if let Some(run) = self.crossover(xo) {
                    if self.crossover_touches_keys(xo, piece, keys) {
                        for seg in &run.chain {
                            if seg.piece == piece && seg.lo < to + 1.0 && from - 1.0 < seg.hi {
                                out.push(SpanObstacle { kind: ObstacleKind::BpCrossover, from: seg.lo, to: seg.hi, by: xo });
                            }
                        }
                    }
                }
            }
        }
        // T-5067: single track is the only real unit; anchors on disjoint tracks of the same piece may overlap lengthwise.
        if let Some(idx) = idx {
            for &(other, ofrom, oto, ref okeys) in idx.on_piece(piece) {
                if other != node && okeys.iter().any(|k| keys.contains(k)) && from < oto && ofrom < to {
                    out.push(SpanObstacle { kind: ObstacleKind::Station(other), from: ofrom, to: oto, by: piece });
                }
            }
        } else {
            for other in self.platforms_on(piece, 0.0) {
                if other.node == node || !other.keys.iter().any(|k| keys.contains(k)) {
                    continue;
                }
                let oh = self.platform_len(other.node) as f64 / 2.0;
                let (ofrom, oto) = (other.mid - oh, other.mid + oh);
                if from < oto && ofrom < to {
                    out.push(SpanObstacle { kind: ObstacleKind::Station(other.node), from: ofrom, to: oto, by: piece });
                }
            }
        }
        out
    }

    /// What causes station `n`'s problem `i`, one entry each: pieces, any of which being elsewhere would end it.
    pub(in crate::track::net) fn platform_causes(&self, n: u32, i: &Issue) -> Vec<Vec<u32>> {
        let home = self.anchor_of(n).map(|a| a.0);
        let ports = || self.node_ports[n as usize].ends().iter().copied();
        if matches!(i, Issue::PlatformRoom { .. } | Issue::NoRoomToSpread { .. }) {
            let short = ports().filter(|&c| self.platform_reach(n) > self.reach_room(c)).map(|c| c >> 1);
            return home.into_iter().chain(short).map(|e| vec![e]).collect();
        }
        let spans: Vec<(u32, f64, f64, Vec<u8>)> = if home.is_some() {
            self.platform_cover(n).into_iter().map(|c| (c.piece, c.from, c.to, c.keys)).collect()
        } else {
            let span = |c: u32| self.node_platform_span(n, c >> 1, c & 1).map(|(a, b)| (c >> 1, a, b, self.edge_recs[(c >> 1) as usize].recs().iter().map(|r| r.key).collect()));
            ports().filter_map(span).collect()
        };
        let mut out = vec![];
        for (piece, from, to, keys) in &spans {
            for o in self.span_obstacles(n, *piece, *from, *to, keys, None) {
                let ramp = matches!(o.kind, ObstacleKind::Ramp);
                if ramp == matches!(i, Issue::PlatformNotLevel { .. }) && (ramp || matches!(o.kind, ObstacleKind::Crossing | ObstacleKind::BpCrossover)) {
                    out.push(vec![*piece, o.by]);
                }
            }
        }
        if let Some(e) = home.filter(|_| !matches!(i, Issue::PlatformNotLevel { .. })) {
            let over = self.over_crossovers(n);
            out.extend(self.crossovers_across(e, &self.anchor_keys(n, e)).into_iter().filter(|&x| !over || !self.edge_built[x as usize]).map(|x| vec![x]));
        }
        out
    }

    /// Whether lengthening `node` grows a passing loop both ways rather than sliding toward one side.
    /// `ignore_xos`: true when deciding whether to skip keeping crossovers, so a built crossover cutting the loop is
    /// judged the same before and after clearing.
    pub(crate) fn extends_loop(&self, node: u32, ignore_xos: bool) -> bool {
        let on = if ignore_xos {
            crate::track::loops::on_loop_ignoring_xos(self, node)
        } else {
            crate::track::loops::on_loop(self, node, false)
        };
        if !on {
            return false;
        }
        let old = self.platform_len(node);
        !self.anchor_of(node).is_some_and(|(e, mid)| {
            self.loose_end_reached(e, mid, &self.anchor_keys(node, e), Self::platform_clear(old) + END_PAD, self.over_crossovers(node)).is_some()
        })
    }

    /// Shift (m along the anchor's home piece, positive toward b) for resizing anchor `node` to `platform` m (E31).
    /// Returns `(home_piece, mid, shift)`, or `None` if `node` is not an anchor or no shift is needed.
    /// `remove_xos`: when true, a removable crossover gives way only when the platform does not fit without touching it (E32).
    pub(crate) fn platform_shift(&self, node: u32, platform: u16, remove_xos: bool) -> Option<(u32, f64, f64)> {
        let (e, mid) = self.anchor_of(node)?;
        if !self.edge_ok(e) {
            return None;
        }
        let old = self.platform_len(node);
        if platform == old {
            return None;
        }
        let keys = self.anchor_keys(node, e);
        let over = self.over_crossovers(node);
        // Shortening keeps a loose track end within 4 m of the platform, and otherwise shrinks equally.
        if platform < old {
            let reach = Self::platform_clear(old) + END_PAD;
            let (at_b, _, _) = self.loose_end_reached(e, mid, &keys, reach, over)?;
            let change = (platform as f64 - old as f64) / 2.0;
            return Some((e, mid, if at_b { -change } else { change }));
        }
        let old_half = old as f64 / 2.0;
        let new_half = platform as f64 / 2.0;
        let h = new_half - old_half;
        let max_end = new_half + h;
        // Spread curve clearance needed before a junction on each side where today's stored push closes at the platform end.
        let mut spread_need = [0.0f64; 2];
        if let Ok(pushes) = self.station_spread(node) {
            for p in pushes.iter().filter(|p| p.piece == e && p.d.own_line_m().abs() >= 1e-6) {
                for side in 0..2 {
                    let end_s = if side == 0 { mid - old_half } else { mid + old_half };
                    if p.l[side] > 0.0 && (p.s[side] - end_s).abs() < 1e-3 {
                        let need = self.least_curve(p.piece, p.d.own_line_m(), p.l[side]) + SPREAD_CLEAR_M;
                        spread_need[side] = spread_need[side].max(need);
                    }
                }
            }
        }
        let walk_over = over && remove_xos;
        let walk_reach = max_end + spread_need[0].max(spread_need[1]).max(END_PAD);
        let len = self.edge_len[e as usize];
        // Quantization pad kept inside `hard` so 1 mm `anchor_mid` rounding does not step into an obstacle.
        const PAD: f64 = 0.001;
        // (dist, raw, hard, want, is_xo, is_bp_branch) per side, collected once and evaluated with/without crossovers or planned branches.
        let gather = |walk_over: bool| -> Option<([PlatformSide; 2], [Vec<(f64, f64, f64, f64, bool, bool)>; 2], bool)> {
            let sides = self.platform_walk_from(e, mid, &keys, walk_reach, walk_over)?;
            let passed_xo = sides.iter().any(|s| !s.passed_xos.is_empty());
            let mut side_obs: [Vec<(f64, f64, f64, f64, bool, bool)>; 2] = [vec![], vec![]];
            for (side, path) in sides.iter().enumerate() {
                let obs_out = &mut side_obs[side];
                for stop in &path.stops {
                    let at = self.end_node(stop.piece, stop.end);
                    let st_reach = if self.platform_len(at) > 0 { self.platform_reach(at) } else { 0.0 };
                    let dist = stop.covered - st_reach;
                    let is_xo = stop.meets == Meets::Junction
                        && self.ports_at(at).ends().iter().any(|&c| {
                            let xo = c >> 1;
                            self.is_crossover_single(xo) && !(walk_over && self.edge_built[xo as usize])
                        });
                    let is_loose_end = stop.meets == Meets::End && self.port_count(at) < 2;
                    let hard = 1.0 + PAD;
                    let want = if is_loose_end {
                        END_PAD
                    } else if !is_xo && spread_need[side] > 0.0 {
                        spread_need[side].max(1.0) + PAD
                    } else {
                        hard
                    };
                    obs_out.push((dist, 1.0, hard, want, is_xo, false));
                }
                let mut push_span = |obs: SpanObstacle, dist: f64| {
                    match obs.kind {
                        ObstacleKind::Ramp | ObstacleKind::Station(_) => obs_out.push((dist, 0.0, PAD, PAD, false, false)),
                        // `crossing_hits_span` is inclusive (`<= 1.0`), so exact 1.0 still hits.
                        ObstacleKind::Crossing => obs_out.push((dist, 1.0 + PAD, 1.0 + PAD, 1.0 + PAD, false, false)),
                        ObstacleKind::BpCrossover => obs_out.push((dist, 1.0, 1.0 + PAD, 1.0 + PAD, true, false)),
                        ObstacleKind::BpBranch => {
                            let hard = 1.0 + PAD;
                            let want = if spread_need[side] > 0.0 { spread_need[side].max(1.0) + PAD } else { hard };
                            obs_out.push((dist, 1.0, hard, want, false, true));
                        }
                    }
                };
                // Obstacles on the home piece on this side of `mid`.
                if side == 0 {
                    for obs in self.span_obstacles(node, e, (mid - max_end).max(0.0), mid, &keys, None) {
                        if obs.from < mid {
                            push_span(obs, (mid - obs.to).max(0.0));
                        }
                    }
                } else {
                    for obs in self.span_obstacles(node, e, mid, (mid + max_end).min(len), &keys, None) {
                        if obs.to > mid {
                            push_span(obs, (obs.from - mid).max(0.0));
                        }
                    }
                }
                // Obstacles on hop pieces reached on this side.
                for hop in &path.hops {
                    if hop.covered >= max_end + 1.0 {
                        continue;
                    }
                    let hlen = self.edge_len[hop.piece as usize];
                    let reach_on = (max_end - hop.covered).max(0.0).min(hlen);
                    if hop.end == 0 {
                        for obs in self.span_obstacles(node, hop.piece, 0.0, reach_on, &hop.keys, None) {
                            push_span(obs, hop.covered + obs.from.max(0.0));
                        }
                    } else {
                        for obs in self.span_obstacles(node, hop.piece, (hlen - reach_on).max(0.0), hlen, &hop.keys, None) {
                            push_span(obs, hop.covered + (hlen - obs.to).max(0.0));
                        }
                    }
                }
            }
            Some((sides, side_obs, passed_xo))
        };
        let (sides, side_obs, passed_xo) = gather(walk_over)?;
        let compute = |side_obs: &[Vec<(f64, f64, f64, f64, bool, bool)>; 2], with_bp_branches: bool, xos_go: bool, xo_spread: bool| -> (bool, bool, f64) {
            let mut hard_avail = [f64::INFINITY; 2];
            let mut raw_avail = [f64::INFINITY; 2];
            let mut want_avail = [f64::INFINITY; 2];
            for side in 0..2 {
                let mut nearest_hard = f64::INFINITY;
                let mut nearest_raw = f64::INFINITY;
                let mut nearest_xo = false;
                let mut min_want = f64::INFINITY;
                for &(dist, raw, hard, want, is_xo, is_bp_branch) in &side_obs[side] {
                    if is_bp_branch && !with_bp_branches {
                        continue;
                    }
                    let ha = dist - hard;
                    let ra = dist - raw;
                    if ha < nearest_hard - 1e-9 || ((ha - nearest_hard).abs() <= 1e-9 && !is_xo && nearest_xo) {
                        nearest_hard = ha;
                        nearest_xo = is_xo;
                    }
                    nearest_raw = nearest_raw.min(ra);
                    // In the keep-crossovers pass, a crossover can share or hide a branch, so require full spread room.
                    let w = if xo_spread && is_xo && spread_need[side] > 0.0 {
                        want.max(spread_need[side] + PAD)
                    } else {
                        want
                    };
                    min_want = min_want.min(dist - w);
                }
                if !(xos_go && nearest_xo) {
                    hard_avail[side] = nearest_hard;
                    raw_avail[side] = nearest_raw;
                    want_avail[side] = min_want;
                }
            }
            let hard_lo = (new_half - hard_avail[0]).max(-h);
            let hard_hi = (hard_avail[1] - new_half).min(h);
            if hard_lo <= hard_hi {
                let raw_want_lo = (new_half - want_avail[0]).max(hard_lo);
                let raw_want_hi = (want_avail[1] - new_half).min(hard_hi);
                let wanted = raw_want_lo <= raw_want_hi;
                let shift = if wanted {
                    0.0f64.clamp(raw_want_lo, raw_want_hi)
                } else {
                    let want_lo = (new_half - want_avail[0]).clamp(hard_lo, hard_hi);
                    let want_hi = (want_avail[1] - new_half).clamp(hard_lo, hard_hi);
                    if want_lo <= want_hi {
                        0.0f64.clamp(want_lo, want_hi)
                    } else {
                        0.0f64.clamp(hard_lo, hard_hi)
                    }
                };
                return (true, wanted, shift);
            }
            // Fall back to the unpadded limit only where total slack is under 2 mm.
            let raw_lo = (new_half - raw_avail[0]).max(-h);
            let raw_hi = (raw_avail[1] - new_half).min(h);
            if raw_lo <= raw_hi {
                return (true, false, 0.0f64.clamp(raw_lo, raw_hi));
            }
            let shift = if raw_avail[0] < raw_avail[1] { h } else if raw_avail[1] < raw_avail[0] { -h } else { 0.0 };
            (false, false, shift)
        };
        let middle_built = |sides: &[PlatformSide; 2], shift: f64| -> bool {
            if (0.0..=len).contains(&(mid + shift)) {
                return self.edge_built[e as usize];
            }
            let side = usize::from(shift > 0.0);
            let d = shift.abs();
            sides[side].hops.iter().any(|h| d >= h.covered && d <= h.covered + self.edge_len[h.piece as usize] + 1e-6 && self.edge_built[h.piece as usize])
        };
        if remove_xos && !self.extends_loop(node, true) {
            let has_xo = side_obs.iter().flatten().any(|o| o.4);
            if passed_xo || has_xo {
                let keep = if passed_xo { Some(gather(false)?) } else { None };
                let (keep_sides, keep_obs) = match &keep {
                    Some((s, o, _)) => (s, o),
                    None => (&sides, &side_obs),
                };
                let (_, wanted, shift) = compute(keep_obs, true, false, true);
                if wanted && (!self.station_built(node) || middle_built(keep_sides, shift)) {
                    return Some((e, mid, shift));
                }
            }
        }
        let (fits, _, shift) = compute(&side_obs, true, remove_xos, false);
        let shift = if fits { shift } else { compute(&side_obs, false, remove_xos, false).2 };
        Some((e, mid, shift))
    }
}
