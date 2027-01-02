use super::*;
use crate::track::ends::{LaidEnds, LEAD_M, MEET_M};
use crate::track::net::LineChecks;

/// How an op goes onto the network (`TrackWorld::apply_checked`).
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Apply {
    /// a real edit: refused for the problems it adds, the lines it touches routed again, those broken before mended
    Edit,
    /// an edit's inverse made as an edit: checked as one, but mending no line, as its undo and the hover before it. Also
    /// an edit its caller checks (`apply_rerouted`), which mends none either
    PutBack,
    /// an undo, a redo or a rollback: neither checked nor routed
    Restore,
    /// `Edit`, rolled back by the caller (`dry_apply`), mending only where `mend` (T-5417: hover previews skip routing
    /// every broken line)
    Trial { mend: bool },
}

impl Apply {
    pub(super) fn trial(self) -> bool {
        matches!(self, Self::Trial { .. })
    }

    pub(super) fn mends(self) -> bool {
        matches!(self, Self::Edit | Self::Trial { mend: true })
    }
}

impl TrackWorld {
    pub(crate) fn apply_and_derive(&mut self, op: Op) -> Result<(Op, super::net::Touch, super::net::Derived), Vec<Issue>> {
        self.apply_and_derive_inner(op, LineChecks::Watch, true, true)
    }

    /// For a plan read and then taken back with `take_back_plans`: no line is checked or noted, so nothing may read
    /// `line_broken` in between. `split_hosts` as the edit itself splits them.
    pub(crate) fn apply_plan(&mut self, op: Op, split_hosts: bool) -> Result<Op, Vec<Issue>> {
        let (inv, _, _) = self.apply_and_derive_inner(op, LineChecks::Kept, false, split_hosts)?;
        self.plans_on += 1;
        Ok(inv)
    }

    /// Hosts stay whole at their blueprint nodes: a planner writes the records it reads here back onto the whole host,
    /// and one cut short would drop the track past the node.
    pub(crate) fn apply_and_derive_trial(&mut self, op: Op) -> Result<(Op, super::net::Touch, super::net::Derived), Vec<Issue>> {
        self.apply_and_derive_inner(op, LineChecks::Over, false, false)
    }

    pub(crate) fn apply_and_derive_raw(&mut self, op: Op, note: bool) -> Result<(Op, super::net::Touch, super::net::Derived), Vec<Issue>> {
        self.apply_and_derive_inner(op, LineChecks::Watch, note, false)
    }

    /// Applies and derives with hosts split as the edit itself splits them.
    pub(super) fn apply_and_derive_with(&mut self, op: Op, check_back_watch: bool, note: bool) -> Result<(Op, super::net::Touch, super::net::Derived), Vec<Issue>> {
        self.apply_and_derive_inner(op, LineChecks::watching(check_back_watch), note, true)
    }

    /// `apply_and_derive_with`, hosts kept whole.
    pub(super) fn apply_and_derive_whole(&mut self, op: Op, check_back_watch: bool, note: bool) -> Result<(Op, super::net::Touch, super::net::Derived), Vec<Issue>> {
        self.apply_and_derive_inner(op, LineChecks::watching(check_back_watch), note, false)
    }

    fn apply_and_derive_inner(&mut self, op: Op, checks: LineChecks, note: bool, split_hosts: bool) -> Result<(Op, super::net::Touch, super::net::Derived), Vec<Issue>> {
        let res = if split_hosts { self.apply_host_edit(op) } else { self.apply_raw(op) };
        let inv = match res {
            Ok(i) => i,
            Err(e) => {
                let t = self.net.take_touch();
                if note { self.note_lines(&t, &mut Default::default(), true); }
                return Err(vec![e]);
            }
        };
        let t = self.net.take_touch();
        let mut der = self.net.derive_with(&t, checks);
        if note { self.note_lines(&t, &mut der, checks == LineChecks::Watch); }
        Ok((inv, t, der))
    }

    /// `rest` on the network with `carve` applied. The carve only renames track that stays where it is, so what `rest`
    /// reads as before the edit (pushes, paths, faults) is the carved network: nothing there is solved or routed again.
    pub(super) fn apply_carved(&mut self, carve: Vec<Op>, rest: Op, how: Apply) -> Result<(Op, super::net::Touch, super::net::Derived, Vec<LineImpact>), Vec<Issue>> {
        let note = !how.trial();
        let watch = note || how.mends();
        let (inv, mut t, mut der) = self.apply_and_derive_whole(Op::Batch(carve), watch, note)?;
        match self.apply_checked(rest, how) {
            Ok((rest_inv, t2, der2, rows)) => {
                merge_derived(&mut t, &mut der, t2, der2);
                Ok((Op::Batch(vec![rest_inv, inv]), t, der, rows))
            }
            Err(issues) => {
                let _ = self.apply_and_derive_whole(inv, watch, note);
                Err(issues)
            }
        }
    }

    /// A new edit with all its follow-ups, re-deriving only the affected rail lines in one pass (T-5417); lines broken
    /// before it stay broken. Its inverse goes back on with `apply_and_derive_raw`: it already holds the follow-ups'.
    pub(crate) fn apply_rerouted(&mut self, op: Op) -> Result<(Op, super::net::Touch, super::net::Derived), Vec<Issue>> {
        let info = impact::op_info(&self.net, &op);
        self.apply_rerouted_inner(op, Apply::PutBack, &[], info).map(|(inv, t, der, _, _)| (inv, t, der))
    }

    /// What an edit lays after itself, put into the edit's one undo step.
    pub(super) fn follow_up(
        &mut self, ops: Vec<Op>, watch: bool, note: bool,
        inv: &mut Op, t: &mut super::net::Touch, der: &mut super::net::Derived,
    ) -> Result<(), Vec<Issue>> {
        if !ops.is_empty() {
            let (undo, touched, derived) = self.apply_and_derive_with(Op::Batch(ops), watch, note)?;
            merge_derived(t, der, touched, derived);
            *inv = Op::Batch(vec![undo, std::mem::replace(inv, Op::Batch(vec![]))]);
        }
        Ok(())
    }

    /// `apply_rerouted` without a new route search for the lines in `no_route`, left as the edit leaves them. Only where
    /// something later searches for each of them again.
    pub(crate) fn apply_rerouted_except(&mut self, op: Op, no_route: &[u32]) -> Result<Op, Vec<Issue>> {
        let mut info = impact::op_info(&self.net, &op);
        info.no_route = no_route.to_vec();
        self.apply_rerouted_inner(op, Apply::PutBack, &[], info).map(|x| x.0)
    }

    /// Raw doubles already run by Auto. Editing here could bend their curves or drop a pair.
    pub fn store_initial_joins(&mut self) -> Result<(), Vec<Issue>> {
        let nodes: Vec<_> = (0..self.net.node_count() as u32).collect();
        let joins = self.store_joins_ops(&nodes, &[]);
        if !joins.is_empty() {
            // Fresh doubles copy Auto's pairs exactly, so existing lines keep the same routes and service.
            self.apply_and_derive_raw(Op::Batch(joins), false)?;
        }
        Ok(())
    }

    /// T-6551 (R13): ops storing track-end ids and pairs for any un-id'd track ends at `nodes`.
    fn store_joins_ops(&self, nodes: &[u32], added: &[Vec<(u32, bool, u8)>]) -> Vec<Op> {
        let ends = added.iter().flat_map(|run| LaidEnds::added_ends(run)).collect();
        let (edges, conns) = self.net.store_joins(nodes, &ends);
        let mut ops: Vec<Op> = edges
            .into_iter()
            .filter_map(|(id, tracks)| {
                let d = self.net.edge_data(id)?;
                Some(Op::Edge { id, data: Some(EdgeData { tracks, ..d }) })
            })
            .collect();
        ops.extend(conns.into_iter().map(|(node, conns)| Op::Conns { node, conns }));
        ops
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lay_joins(
        &mut self, nodes: &[u32], laid: &LaidEnds, skip_loose: Option<&LaidEnds>, watch: bool, note: bool,
        inv: &mut Op, t: &mut super::net::Touch, der: &mut super::net::Derived,
    ) -> Result<(), Vec<Issue>> {
        // The ramp targets depend on the pairs stored by the first batch.
        self.follow_up(self.store_joins_ops(nodes, &laid.added), watch, note, inv, t, der)?;
        let mut ease = std::borrow::Cow::Borrowed(laid);
        for (_, rails, real) in self.net.unmet_joins(&t.joined, MEET_M) {
            // A split or a new end id touches placed track too. The producer knows which side was laid.
            let covered = |i: usize| real[i] && (laid.ends.contains(&rails[i].0) || laid.tracks.contains(&rails[i]));
            if covered(0) || covered(1) {
                continue;
            }
            let changed = (0..2).find(|&i| real[i] && t.edges.contains(&(rails[i].0 >> 1)));
            ease.to_mut().tracks.extend((0..2).filter(|&i| real[i] && changed.is_none_or(|j| j == i)).map(|i| rails[i]));
        }
        self.follow_up(self.end_ops(&ease), watch, note, inv, t, der)?;
        // One end cannot follow two partners a track apart.
        let mut kept = std::collections::BTreeMap::new();
        for ([node, a, b], _, _) in self.net.unmet_joins(&t.joined, LEAD_M) {
            let pairs = kept.entry(node).or_insert_with(|| self.net.conns_at(node).to_vec());
            pairs.retain(|&p| p != (a, b));
        }
        self.follow_up(kept.into_iter().map(|(node, conns)| Op::Conns { node, conns }).collect(), watch, note, inv, t, der)?;
        if !self.net.conns_old {
            let meet = self.meet_ops(nodes, laid, skip_loose, t, der);
            self.follow_up(meet, watch, note, inv, t, der)?;
        }
        // An added outer track can stay loose until the new stroke meets it.
        let mut by_edge = vec![];
        for run in &laid.runs {
            self.carry_run(run, &mut by_edge);
        }
        let ways = by_edge.into_iter().map(|(id, data)| Op::Edge { id, data: Some(data) }).collect();
        self.follow_up(ways, watch, note, inv, t, der)
    }

    fn meet_ops(
        &self, nodes: &[u32], laid: &LaidEnds, skip_loose: Option<&LaidEnds>,
        t: &super::net::Touch, der: &super::net::Derived,
    ) -> Vec<Op> {
        let check_nodes: Vec<u32> = nodes
            .iter()
            .copied()
            .chain(t.joined.iter().map(|j| j[0]))
            .chain(
                t.edges
                    .iter()
                    .chain(&der.edges)
                    .chain(&t.spread_edges)
                    .copied()
                    .filter(|&e| self.net.edge_ok(e))
                    .flat_map(|e| [self.net.edge_a[e as usize], self.net.edge_b[e as usize]]),
            )
            .collect();
        let met = self.net.meet_pairs_skip(&check_nodes, |e_end, key| {
            laid.ends.contains(&e_end)
                || laid.tracks.contains(&(e_end, key))
                || skip_loose.is_some_and(|s| s.ends.contains(&e_end) || s.tracks.contains(&(e_end, key)))
        });
        let mut ops: Vec<Op> = vec![];
        if !met.clear_loose.is_empty() {
            let mut edges: std::collections::BTreeMap<u32, crate::track::tracks::Tracks> = std::collections::BTreeMap::new();
            for (e, w, slot) in met.clear_loose {
                edges.entry(e).or_insert_with(|| self.net.edge_recs[e as usize].clone()).recs_mut()[slot].join[w] =
                    crate::track::tracks::Join::Auto;
            }
            ops.extend(edges.into_iter().filter_map(|(id, tracks)| {
                let d = self.net.edge_data(id)?;
                Some(Op::Edge { id, data: Some(EdgeData { tracks, ..d }) })
            }));
        }
        let mut add = std::collections::BTreeMap::new();
        for (node, pr) in met.pairs {
            add.entry(node).or_insert_with(|| self.net.conns_at(node).to_vec()).push(pr);
        }
        ops.extend(add.into_iter().map(|(node, conns)| Op::Conns { node, conns }));
        ops
    }

    /// `read` on the network as `op` would leave it, refused or not and with no built piece cut, then taken back.
    #[cfg(feature = "track-api")]
    pub(crate) fn shown_after<T>(&mut self, op: Op, read: impl FnOnce(&mut Network, &super::net::Derived) -> T) -> Result<T, Vec<Issue>> {
        let flags = self.net.line_broken.clone();
        let info = impact::op_info(&self.net, &op);
        self.whole_hosts = true;
        let tried = self.apply_rerouted_inner(op, Apply::Trial { mend: false }, &[], info);
        self.whole_hosts = false;
        let (inv, _, der, ..) = tried?;
        let value = read(&mut self.net, &der);
        self.roll_back([inv], &flags);
        Ok(value)
    }

    pub(super) fn apply_rerouted_inner(&mut self, op: Op, how: Apply, drawn_xos: &[u32], mut info: impact::OpInfo) -> Result<(Op, super::net::Touch, super::net::Derived, Vec<Issue>, Vec<LineImpact>), Vec<Issue>> {
        let (note, mend) = (!how.trial(), how.mends());
        let watch = note || mend;
        let spread_plan = plan_spread_edits(&self.net, &op);
        let mp_snap = if !self.net.move_plan.is_empty() {
            let has_mp = writes_move_plan(&op);
            let off_items = self.net.move_plan.off_items(&self.net);
            let edge_ends: Vec<_> = self.net.move_plan.edges.keys().filter_map(|&e| Some((e, self.net.ends_on(e)?))).collect();
            let anchor_pieces: Vec<(u32, u32, u32, u32, f64)> = self
                .net
                .move_plan
                .anchors
                .keys()
                .copied()
                .filter_map(|m| {
                    let (p, _) = self.net.place_on_piece(m)?;
                    self.net.edge_ok(p).then(|| (m, p, self.net.edge_a[p as usize], self.net.edge_b[p as usize], self.net.edge_len[p as usize]))
                })
                .collect();
            Some((has_mp, off_items, edge_ends, anchor_pieces, self.net.moving(&op)))
        } else {
            None
        };
        let mut frozen = impact::Frozen::capture(&self.net, &info, drawn_xos, |l| self.was_built(l));
        if mend { frozen.ways = self.net.edge_infer.clone(); }
        let (mut inv, mut t, mut der) = self.apply_and_derive_with(op, watch, note)?;
        let op_cuts = std::mem::take(&mut t.op_cuts);
        frozen.follow_cuts(&self.net, &op_cuts);
        let laid = std::mem::take(&mut t.laid);
        let mut issues = vec![];
        // Legacy station cuts use Auto until the batch settles. A new loop needs its ends sooner to turn.
        let mut nodes = vec![];
        if !self.net.conns_old || !laid.ends.is_empty() {
            nodes.extend_from_slice(&der.nodes);
            nodes.extend(der.edges.iter().filter(|&&e| self.net.edge_ok(e)).flat_map(|&e| [self.net.edge_a[e as usize], self.net.edge_b[e as usize]]));
        }
        if let Err(err) = self.lay_joins(&nodes, &laid, None, watch, note, &mut inv, &mut t, &mut der) {
            issues.extend(err);
        }
        // T-5861 (R14, R15, R18, R32): a station on track with no home piece (just placed, its track drawn back, or
        // pasted) takes one, once, and its lines' stops there are named on it, in the same edit; from then on no edit
        // turns it. Undo, redo and rollbacks carry it in their ops.
        let ops = super::remap::home_ops(&self.net, der.nodes.iter().copied());
        let _ = self.follow_up(ops, watch, note, &mut inv, &mut t, &mut der);
        // T-4037: an anchor on a piece the edit laid again (reshaped, joined, levelled) keeps its platforms' middle, by
        // chainage; its node goes to where that is now, in the same edit
        let ops = self.anchor_follow_ops(&der, false);
        let followed_stations: Vec<u32> = ops
            .iter()
            .filter_map(|o| match o {
                Op::Station { node, data: Some(d) } if !only_lost_gone_tracks(&self.net, *node, d) => Some(*node),
                Op::Station { node, data: None } => Some(*node),
                _ => None,
            })
            .collect();
        let _ = self.follow_up(ops, watch, note, &mut inv, &mut t, &mut der);
        // T-5170: station spreads are computed only here, when platforms were placed or edited (or track count changed on
        // a piece already carrying a spread). Undo, redo and rollbacks restore exact stored spreads via recorded
        // `Op::Spread` ops without recalculating.
        issues.extend(self.apply_spread_updates(spread_plan, &followed_stations, Some(&laid), true, note, &mut inv, &mut t, &mut der));
        // T-4033: a line's entries on a piece whose tracks were laid again (single doubled, a double made single, the
        // running side flipped) take the track that now runs their way, in the same edit
        if !t.cuts.is_empty() {
            info.follow_cuts(&t.cuts);
            frozen.follow_cuts(&self.net, &t.cuts);
        }
        let ops = self.rekey_ops(&der, &info.widened);
        let _ = self.follow_up(ops, watch, note, &mut inv, &mut t, &mut der);
        // T-5417: single affected-line pass (identical in trials and real edits), leaving unrelated valid lines frozen.
        let cx = crate::track::complexes::ComplexesOnce::new();
        let (affected, mut pool) = self.affected_lines(&info, &t, &der, &frozen, drawn_xos, mend, &cx);
        frozen.hold(&self.net, &pool);
        let (ops, mut rows) = self.rederive_ops(&affected, &frozen, &cx, &der.checked, &info.no_route);
        let _ = self.follow_up(ops, watch, note, &mut inv, &mut t, &mut der);
        // (once every piece is measured, and before the passing tracks, which are sorted by type too)
        if how == Apply::Edit {
            let _ = self.follow_up(self.auto_type_ops(), watch, note, &mut inv, &mut t, &mut der);
        }
        let mut aff_ids: Vec<u32> = affected.iter().map(|x| x.0).collect();
        let mut was = std::collections::HashMap::new();
        impact::restored_lines(&inv, &mut was);
        let ran = |l: u32| frozen.built.get(l as usize) == Some(&true) && !frozen.broken[l as usize];
        let (outer, before) = self.passing_stations_touched(&t, &inv, &was, &pool, ran, &frozen.lens);
        let oops = self.outer_plat_ops(&outer, &before);
        if !oops.is_empty() {
            let moved = aff_ids.len();
            aff_ids.extend(oops.iter().filter_map(|o| match *o { Op::Line { id, .. } => Some(id), _ => None }));
            frozen.hold(&self.net, &aff_ids[moved..]);
            pool.extend_from_slice(&aff_ids[moved..]);
            pool.sort_unstable();
            pool.dedup();
            let _ = self.follow_up(oops, watch, note, &mut inv, &mut t, &mut der);
        }
        aff_ids.sort_unstable();
        aff_ids.dedup();
        let vops = self.gone_ops(&aff_ids, &pool);
        let _ = self.follow_up(vops, watch, note, &mut inv, &mut t, &mut der);
        self.diff_impact(&pool, &frozen, &inv, &mut rows);
        // T-4048: a pair kept apart that the edit took out of joining range is let go in it, so the two brought
        // near again later join as any two stations do
        if !self.net.apart.is_empty() {
            let moved = |n: u32| t.nodes.contains(&n) || t.stations.contains(&n) || der.nodes.contains(&n);
            let far: Vec<Op> = self.net.apart_live().filter(|&[a, b]| (moved(a) || moved(b)) && !self.net.near_enough(a, b)).map(|pair| Op::Apart { pair, on: false }).collect();
            if !far.is_empty() {
                if let Ok(inv2) = self.apply_raw(Op::Batch(far)) {
                    inv = Op::Batch(vec![inv2, inv]);
                }
            }
        }
        // Reused ids must never inherit stale moves. Keep the plan change in the same undo entry.
        if let Some((has_mp, off_items, edge_ends, anchor_pieces, moving)) = mp_snap {
            let cuts: Vec<(u32, u32, f64)> = op_cuts.iter().chain(&t.cuts).filter_map(|c| match *c {
                super::TrackRemap::Split { edge, new_edge, len1, .. } => Some((edge, new_edge, len1)),
                _ => None,
            }).collect();
            if !self.net.move_plan.is_empty() {
                let mut pruned = self.net.move_plan.clone();
                // An edit that writes the plan itself writes it for the track as it leaves it.
                if !has_mp {
                    let net = &self.net;
                    let carried = match net.carry_moves(&moving, &cuts, &mut pruned) {
                        Ok(carried) => carried,
                        Err(issue) => {
                            issues.push(net.crossover_room_issue(&moving.crossovers).unwrap_or(issue));
                            Default::default()
                        }
                    };
                    for (m, p, a, b, len) in anchor_pieces.into_iter().filter(|x| !carried.from.contains(&x.1)) {
                        let same_piece = net.node_ok(m)
                            && net.place_on_piece(m).map(|x| x.0) == Some(p)
                            && net.edge_ok(p)
                            && (net.edge_a[p as usize], net.edge_b[p as usize]) == (a, b)
                            && (net.edge_len[p as usize] - len).abs() <= 1e-3;
                        if !same_piece { pruned.anchors.remove(&m); }
                    }
                    for (e, ends) in edge_ends.into_iter().filter(|x| !carried.from.contains(&x.0)) {
                        let kept = net.ends_on(e).is_some_and(|now| ends.iter().zip(now).all(|(&(n, p), (m, q))| {
                            // (a joint on track that was cut or joined is on what that is now, or is a real junction of it)
                            n == m && if p.is_some_and(|p| carried.from.contains(&p)) {
                                q.map_or_else(|| carried.ends.contains(&n), |q| carried.parts.contains(&q))
                            } else {
                                p == q && (pruned.nodes.contains_key(&n) || pruned.anchors.contains_key(&n) || !net.move_plan.anchors.contains_key(&n))
                            }
                        }));
                        if !kept {
                            pruned.edges.remove(&e);
                        }
                    }
                }
                pruned.prune(&self.net);
                if !has_mp {
                    pruned.remap_off_from(&self.net, &off_items);
                }
                if pruned != self.net.move_plan {
                    if let Ok(inv2) = self.apply_raw(Op::MovePlan(pruned)) {
                        inv = Op::Batch(vec![inv2, inv]);
                    }
                }
            }
            if self.net.stuck_at_old_place(&moving, &cuts) {
                issues.push(Issue::MoveKeepsTrack);
            }
        }
        t.op_cuts = op_cuts;
        Ok((inv, t, der, issues, rows))
    }

    /// The line being drawn given the type its route asks for: high-speed trains where more than half its km is
    /// high-speed track, else ordinary ones. None while it has no route; any other type is the player's pick or its stops'.
    fn auto_type_ops(&self) -> Vec<Op> {
        let net = &self.net;
        let drawn = self.auto_type.filter(|&l| {
            net.line_ok(l) && !net.is_bus(l) && !net.is_ferry(l) && !net.line_broken[l as usize] && !net.line_path(l).is_empty()
                && matches!(net.line_type(l), TrainType::Train | TrainType::HighSpeed)
        });
        let Some(id) = drawn else { return vec![] };
        let fast = net.line_fast_share(id) > 0.5;
        if fast == (net.line_type(id) == TrainType::HighSpeed) {
            return vec![];
        }
        let pick = if fast { TrainType::HighSpeed } else { TrainType::Train };
        net.line_data(id).map(|d| Op::Line { id, data: Some(LineData { pick, ..d }) }).into_iter().collect()
    }

    /// T-4037: ops moving each anchor on a piece `der` derived again to its platforms' middle on the piece as it is now
    /// (`apply_rerouted`), where it is more than 5 cm off or on another level, and its platforms onto the tracks there
    /// (`anchor_laid`, `planned`: those still in the blueprint too, as Construct will leave them).
    pub(super) fn anchor_follow_ops(&self, der: &super::net::Derived, planned: bool) -> Vec<Op> {
        let net = &self.net;
        let has_anchors = !net.dedges_empty();
        let mut ops = vec![];
        for &e in der.edges.iter().filter(|&&e| net.edge_ok(e)) {
            if has_anchors {
                for m in net.stops_cut_on(e) {
                    let (Some((_, mid)), Some(nd)) = (net.anchor_of(m), net.node_data(m)) else { continue };
                    let s = mid.clamp(0.0, net.edge_len[e as usize]);
                    let (x, y, _) = super::geom::pos_at(net.edge_pieces(e), s);
                    let level = super::cost::level_of(super::geom::height_at(net.edge_vert(e), s));
                    if (x - nd.x).hypot(y - nd.y) > 0.05 || level != nd.level {
                        ops.push(Op::Node { id: m, data: Some(NodeData { x: quant(x), y: quant(y), level, ..nd }) });
                    }
                    // T-4037: its piece laid again with other tracks (single or double, a rebuild, Construct giving a held
                    // track its own way): its platforms go where its way puts them on the tracks there now (T-4520: on the
                    // tracks trains run on, so one in the blueprint gets a platform once built)
                    let Some(d) = net.station_data(m) else { continue };
                    if let Some(at) = net.anchor_followed(e, super::net::Where::Mid(mid), d.one, &d.at, planned) {
                        ops.push(Op::Station { node: m, data: Some(StationData { at, ..d }) });
                    }
                }
            }
            for m in net.homed_ends(e) {
                let (Some((_, w)), Some(d)) = (net.home_of(m), net.station_data(m)) else { continue };
                if let Some(at) = net.anchor_followed(e, w, d.one, &d.at, planned) {
                    ops.push(Op::Station { node: m, data: Some(StationData { at, ..d }) });
                }
            }
        }
        ops
    }

    /// T-4033: ops giving each rail line on a piece `der` laid again its entries' tracks again (`Network::rekeyed`).
    fn rekey_ops(&self, der: &super::net::Derived, widened: &[u32]) -> Vec<Op> {
        self.rekey_edges(&der.edges, widened)
    }

    /// T-4033: `rekey_ops` for an explicit list of pieces (used when doubling single track inside a batch before joining).
    pub(crate) fn rekey_edges(&self, edges: &[u32], widened: &[u32]) -> Vec<Op> {
        let net = &self.net;
        let rekey = |&p: &PathEntry| net.rekeyed_on(p, widened.contains(&path_edge(p))).unwrap_or(p);
        let mut lines: Vec<u32> = edges.iter().flat_map(|&e| net.lines_on_edge(e).iter().copied()).collect();
        let mut sorted = edges.to_vec();
        sorted.sort_unstable();
        lines.extend(net.back_over(&sorted));
        lines.sort_unstable();
        lines.dedup();
        let mut ops = vec![];
        for l in lines.into_iter().filter(|&l| net.line_ok(l)) {
            let Some(mut d) = net.line_data(l) else { continue };
            let new: Vec<PathEntry> = d.path.iter().map(rekey).collect();
            let fwd_changed = new != d.path;
            if fwd_changed {
                d.path = new;
            }
            let mut back_changed = false;
            if let Some(b) = &mut d.back {
                let bnew: Vec<PathEntry> = b.path.iter().map(rekey).collect();
                if bnew != b.path {
                    b.path = bnew;
                    back_changed = true;
                }
            }
            if fwd_changed || back_changed {
                ops.push(Op::Line { id: l, data: Some(d) });
            }
        }
        ops
    }

    /// T-4929, T-7190: one pass over stored line data naming gone track: takes the waypoints whose track is gone off
    /// `aff_ids` (E5) and clears `path` and `back` for any line in `pool` whose stored
    /// path or kept return has a `gone_entry` (keeping stops, runs and waypoints).
    fn gone_ops(&self, aff_ids: &[u32], pool: &[u32]) -> Vec<Op> {
        let net = &self.net;
        let mut lines = Vec::with_capacity(aff_ids.len() + pool.len());
        lines.extend_from_slice(aff_ids);
        lines.extend_from_slice(pool);
        lines.sort_unstable();
        lines.dedup();
        let mut ops = vec![];
        for l in lines {
            if !net.line_ok(l) || net.is_bus(l) || net.is_ferry(l) {
                continue;
            }
            let vias_gone = aff_ids.binary_search(&l).is_ok() && net.circuit(l).all_vias().any(|(_, _, v)| !net.via_live(&v));
            let clear = if pool.binary_search(&l).is_ok() && net.line_broken.get(l as usize).copied().unwrap_or(false) {
                let stored_back: &[PathEntry] = net.line_back.get(l as usize).and_then(Option::as_ref).map_or(&[], |b| &b.path);
                net.gone_entry([net.line_path(l), stored_back]).is_some()
            } else {
                false
            };
            if !vias_gone && !clear {
                continue;
            }
            let Some(mut d) = net.line_data(l) else { continue };
            if vias_gone {
                d.circuit.retain_vias(|_, v| net.via_live(v));
            }
            if clear {
                d.path.clear();
                if let Some(b) = &mut d.back {
                    b.path.clear();
                }
            }
            ops.push(Op::Line { id: l, data: Some(d) });
        }
        ops
    }

    /// Problems on what an edit touched: its edges, their nodes and stations, their crossings,
    /// and lines it set. A line whose path runs over removed track is left broken, not refused
    /// (removing a station it stopped at with that track, T-859).
    pub(super) fn check(&self, t: &super::net::Touch, der: &super::net::Derived, op_lines: Option<&[u32]>, fresh: &[u32]) -> Vec<Issue> {
        let alive: Vec<u32> = der.edges.iter().copied().filter(|&e| self.net.edge_ok(e)).collect();
        let mut issues = self.net.validate(&alive, &der.nodes, &[]);
        let mut lines = match op_lines {
            Some(v) => v.to_vec(),
            None => t.lines.clone(),
        };
        // T-3332: a one-track station set or turned round is checked against the lines stopping there
        if t.stations.iter().any(|&n| self.net.one_track(n)) {
            lines.extend((0..self.net.line_count() as u32).filter(|&l| self.net.line_ok(l) && self.net.line_stops(l).iter().any(|&s| self.net.one_track(s) && t.stations.contains(&s))));
            lines.sort_unstable();
            lines.dedup();
        }
        for &l in &lines {
            // An edit of a rail line with a port or BRT station among its stops is refused; loading such a save
            // (`derive`) keeps the line as it is
            if self.net.line_ok(l) && !self.net.is_bus(l) && !self.net.is_ferry(l) {
                if let Some(&node) = self.net.line_stops(l).iter().find(|&&s| self.net.trackless(s)) {
                    issues.push(Issue::NoTrackStop { line: l, node });
                    continue;
                }
            }
            if self.net.line_ok(l) && !self.net.line_path(l).is_empty() {
                if let Some(i) = self.net.line_issue_in(l, fresh) {
                    issues.push(i);
                }
            }
        }
        let edited = lines.iter().filter(|&&l| self.net.line_ok(l)).filter_map(|&l| self.net.line_path(l).first().map(|&p| super::net::path_edge(p)));
        issues.extend(alive.iter().copied().chain(edited).find(|&e| self.net.ring_shared(e)).map(|edge| Issue::Cable { edge, why: "Shared" }));
        // T-3889: no edit puts a train line on tram track, also a line it only carries (T-5417 leaves those unchecked above)
        let mut on: Vec<u32> = alive.iter().flat_map(|&e| self.net.lines_on_edge(e).iter().copied()).filter(|l| !lines.contains(l)).collect();
        on.sort_unstable();
        on.dedup();
        issues.extend(on.into_iter().filter_map(|l| self.net.line_issue_in(l, fresh)).filter(|i| matches!(i, Issue::TramTrack { .. })));
        // T-4864: moving a station must not stretch an existing passage past PASSAGE_MAX_M.
        if !self.net.links.is_empty() && (!t.nodes.is_empty() || !der.nodes.is_empty() || !t.stations.is_empty()) {
            let moved = |n: u32| t.nodes.contains(&n) || der.nodes.contains(&n) || t.stations.contains(&n);
            for [a, b] in self.net.links_live() {
                if (moved(a) || moved(b)) && self.net.passage_m(a, b) > super::upgrades::PASSAGE_MAX_M + 1e-6 {
                    issues.push(Issue::PassageTooLong { a, b });
                }
            }
        }
        issues
    }
}

impl TrackWorld {
    fn laid_edge(&self, by_edge: &mut Vec<(u32, EdgeData)>, e: u32) -> Option<usize> {
        if let Some(k) = by_edge.iter().position(|x| x.0 == e) {
            return Some(k);
        }
        by_edge.push((e, self.net.edge_data(e)?));
        Some(by_edge.len() - 1)
    }

    pub(crate) fn carry_run(&self, run: &[u32], by_edge: &mut Vec<(u32, EdgeData)>) {
        let net = &self.net;
        let max_n = run.iter().filter(|&&e| net.edge_ok(e)).map(|&e| net.edge_recs[e as usize].n()).max().unwrap_or(0);
        let wide: Vec<u32> = run.iter().copied().filter(|&e| net.edge_ok(e) && net.edge_recs[e as usize].n() == max_n).collect();
        let Some((source, carried)) = net.carried_ways(&wide) else { return };
        let near = net.side_before(source, run);
        for &e in &wide {
            if !net.edge_ok(e) {
                continue;
            }
            let tracks = &net.edge_recs[e as usize];
            let changes = carried.iter().enumerate().any(|(s, &(w, _))| !tracks.recs()[s].set && tracks.way(s, net.right_hand) != w);
            // A copied pair can match the game's default but run opposite to its source.
            if !changes && !tracks.turned(net.right_hand, near) {
                continue;
            }
            if let Some(k) = self.laid_edge(by_edge, e) {
                let tracks = &mut by_edge[k].1.tracks;
                if changes {
                    for (r, &(way, set)) in tracks.recs_mut().iter_mut().zip(&carried) {
                        // Clear partners so `Tracks::repair` re-pairs bracket-style for the copied ways (T-6108).
                        r.partner = None;
                        if !r.set {
                            r.way = way;
                            r.set = set;
                        }
                    }
                }
                tracks.mark_turned(net.right_hand, near);
            }
        }
    }

    pub(super) fn end_ops(&self, laid: &LaidEnds) -> Vec<Op> {
        let net = &self.net;
        let mut by_edge: Vec<(u32, EdgeData)> = vec![];
        for (e, recs) in net.end_eases(laid) {
            if let Some(k) = self.laid_edge(&mut by_edge, e) {
                by_edge[k].1.tracks.set_eases(recs);
            }
        }
        let single_ends: Vec<(u32, usize)> = laid.runs.iter().flat_map(|run| {
            let (Some(&first), Some(&last)) = (run.first(), run.last()) else { return vec![] };
            let mut out = vec![];
            for (e, w) in [(first, 0usize), (last, 1usize)] {
                if net.edge_ok(e) && net.edge_recs[e as usize].n() == 1 {
                    out.push((e, w));
                }
            }
            out
        }).collect();
        for &(e, w) in &single_ends {
            let n = net.end_node(e, w as u32);
            if !net.node_ok(n) || net.port_count(n) < 3 {
                continue;
            }
            // At a plain 2-end joint where one end already carries a branch mark (e.g. main deleted and re-laid),
            // leave existing marks alone and leave the new stroke unmarked so the old branch stays the branch.
            let mark = if net.dedges.bp_hosts.contains_key(&n) {
                true
            } else {
                let c_laid = |c: u32| single_ends.contains(&(c >> 1, (c & 1) as usize));
                let prior: Vec<u32> = net.node_ports[n as usize].ends().iter().copied().filter(|&c| !c_laid(c)).collect();
                prior.len() != 2 || prior.iter().all(|&oc| !net.edge_recs[(oc >> 1) as usize].is_branch_end((oc & 1) as usize))
            };
            if mark && !net.edge_recs[e as usize].is_branch_end(w) {
                if let Some(k) = self.laid_edge(&mut by_edge, e) {
                    by_edge[k].1.tracks.mark_branch(w, true);
                }
            }
        }
        // Asked only as it is laid: a single that gets a crossover's shape from a later edit stays an ordinary one.
        for &e in laid.runs.iter().flatten() {
            if net.edge_ok(e) && !net.edge_recs[e as usize].is_crossover() && net.crossover(e).is_some() {
                if let Some(k) = self.laid_edge(&mut by_edge, e) {
                    by_edge[k].1.tracks.mark_crossover();
                }
            }
        }
        let mut rewritten = vec![];
        for (run, way) in laid.added.iter().zip(self.added_ways(laid)) {
            if way == 0 { continue; }
            for &(e, rev, key) in run {
                let slot = net.edge_recs[e as usize].slot_of(key).unwrap() as usize;
                let w = Network::oriented_way(way, rev);
                if net.edge_recs[e as usize].recs()[slot].way != w {
                    if let Some(k) = self.laid_edge(&mut by_edge, e) {
                        by_edge[k].1.tracks.recs_mut()[slot].way = w;
                        rewritten.push(k);
                    }
                }
            }
        }
        // Two added tracks on one piece can receive their directions in different runs.
        rewritten.sort_unstable();
        rewritten.dedup();
        for k in rewritten {
            let (e, data) = &mut by_edge[k];
            data.tracks.mark_turned(net.right_hand, net.side_near(*e));
        }
        by_edge.into_iter().map(|(id, data)| Op::Edge { id, data: Some(data) }).collect()
    }

    fn added_ways(&self, laid: &LaidEnds) -> Vec<u8> {
        let net = &self.net;
        let ends: Vec<_> = laid.added.iter().map(|run| LaidEnds::added_ends(run)).collect();
        let owner: std::collections::HashMap<_, _> = ends.iter().enumerate()
            .flat_map(|(i, pair)| pair.iter().enumerate().map(move |(end, &rail)| (rail, (i, end)))).collect();
        let mut ways = vec![0; ends.len()];
        let mut links = vec![];
        // Read placed ways first so a pick's order cannot override a direct connection.
        for (i, pair) in ends.iter().enumerate() {
            for (end, &(c, key)) in pair.iter().enumerate() {
                let e = c >> 1;
                let slot = net.edge_recs[e as usize].slot_of(key).unwrap() as usize;
                if let Some(peer @ (p, w, s)) = net.track_partner(e, (c & 1) as usize, slot) {
                    let rail = (p << 1 | w as u32, net.edge_recs[p as usize].recs()[s].key);
                    if let Some(&(j, other)) = owner.get(&rail) {
                        links.push((i, j, end == other));
                    } else {
                        ways[i] = net.partner_way(end, peer);
                        if ways[i] != 0 { break; }
                    }
                }
            }
        }
        loop {
            let mut changed = false;
            for &(i, j, reverse) in &links {
                if ways[i] == 0 && ways[j] != 0 {
                    ways[i] = Network::oriented_way(ways[j], reverse);
                    changed = true;
                }
            }
            if !changed { return ways; }
        }
    }
}

/// T-6554: whether `anchor_follow_ops`'s update to `node` only dropped platforms on tracks no longer on their piece.
fn only_lost_gone_tracks(net: &Network, node: u32, next: &StationData) -> bool {
    let Some(old) = net.station_data(node) else { return false };
    if old.platform != next.platform || old.one != next.one {
        return false;
    }
    let same = |a: &PlatformAt, b: &PlatformAt| a == b;
    let kept_ok = next.at.all().all(|p| old.at.all().any(|o| same(o, p)));
    let lost_gone = old.at.all().all(|o| {
        next.at.all().any(|p| same(o, p))
            || match *o {
                PlatformAt::On { piece, key, .. } => net.edge_ok(piece) && net.edge_recs[piece as usize].slot_of(key).is_none(),
            }
    });
    kept_ok && lost_gone
}

/// Two problems are the same one, ignoring where exactly a moved crossing now is.
/// What a second batch inside one edit touched and derived, put with the first's.
pub(super) fn merge_derived(t: &mut super::net::Touch, der: &mut super::net::Derived, t2: super::net::Touch, der2: super::net::Derived) {
    // (a piece only cut again in one batch but whose rails moved in the other is changed)
    let changed = |d: &super::net::Derived| -> Vec<u32> {
        let mut v: Vec<u32> = d.rails.iter().copied().filter(|e| d.recut_only.binary_search(e).is_err()).collect();
        v.sort_unstable();
        v
    };
    let (c1, c2) = (changed(der), changed(&der2));
    let mut recut: Vec<u32> = der.recut_only.iter().chain(&der2.recut_only).copied().filter(|e| c1.binary_search(e).is_err() && c2.binary_search(e).is_err()).collect();
    recut.sort_unstable();
    recut.dedup();
    der.recut_only = recut;
    der.refresh_delta += der2.refresh_delta;
    der.built_crossings |= der2.built_crossings;
    for (v, w) in [
        (&mut t.built_edges, t2.built_edges), (&mut t.built_nodes, t2.built_nodes), (&mut t.built_lines, t2.built_lines),
        (&mut der.checked, der2.checked),
        (&mut der.built_moved, der2.built_moved), (&mut t.nodes, t2.nodes), (&mut t.edges, t2.edges), (&mut t.stations, t2.stations), (&mut t.lines, t2.lines), (&mut t.route_lines, t2.route_lines), (&mut t.schedules, t2.schedules), (&mut t.weekend, t2.weekend), (&mut t.backs, t2.backs), (&mut t.spread_edges, t2.spread_edges), (&mut der.edges, der2.edges), (&mut der.nodes, der2.nodes), (&mut der.ways, der2.ways), (&mut der.moved, der2.moved), (&mut der.rails, der2.rails), (&mut der.lines, der2.lines)] {
        v.extend(w);
        v.sort_unstable();
        v.dedup();
    }
    t.paths_changed |= t2.paths_changed;
    t.busways |= t2.busways;
    t.keeps.extend(t2.keeps);
    t.joined.extend(t2.joined);
    t.station_places.extend(t2.station_places);
    t.bus_routes.extend(t2.bus_routes);
    t.cuts.extend(t2.cuts);
    t.joins.extend(t2.joins);
    der.crossings.extend(der2.crossings);
}

pub(super) fn writes_move_plan(op: &Op) -> bool {
    match op {
        Op::MovePlan(_) => true,
        Op::Batch(v) => v.iter().any(writes_move_plan),
        _ => false,
    }
}

/// A fault an edit leaves, to compare with what was there before it.
pub(super) struct Fault {
    pub(super) issue: Issue,
    pub(super) on: Vec<Faulty>,
    built: usize,
    /// Where a `Geom` one is on the ground.
    at: Option<[f64; 2]>,
}

/// A piece with a fault after an edit.
pub(super) struct Faulty {
    /// The piece, and those before the edit it was cut from or joined of.
    pub(super) was: Vec<u32>,
    /// Its constructed tracks now.
    built: u8,
}

/// Whether it is a crossing less than a level apart (R11).
fn is_too_close(issue: &Issue) -> bool {
    matches!(issue, Issue::Crossing { overlap: false, .. } | Issue::FlatCrossing { .. })
}

impl super::net::IssueTarget {
    // Pieces can be cut or joined, so their construction is compared through their predecessors.
    fn built(&self, net: &Network) -> usize {
        match *self {
            Self::Joint { node, edge: None } => net.built_ports(node),
            Self::Station(node) => usize::from(net.station_built(node)),
            Self::Passage(nodes) => nodes.iter().filter(|&&n| net.station_built(n)).count(),
            Self::Joint { edge: Some(_), .. } | Self::Piece(_) | Self::Pair(_) | Self::Line(_) | Self::Other => 0,
        }
    }
}

/// How far a `Geom` fault may lie from where it was and still be the same one, ground m: a cut past it leaves it in
/// place, one inside its curve moves it.
const SAME_FAULT_M: f64 = 1.0;

impl TrackWorld {
    /// `issues` of the edit now in place, `t` what it touched. Half a cut piece brings along the faults of the piece it was
    /// cut from, and a joined piece the crossings of those joined; track that is new (a crossover's own) brings none. What
    /// `Op::Carve` made goes by the names there were before.
    pub(super) fn faults(&self, issues: Vec<Issue>, t: &super::net::Touch) -> Vec<Fault> {
        let made_of = |e: u32, joins: &[super::TrackRemap]| {
            let mut was = vec![e];
            let mut i = 0;
            while let Some(&p) = was.get(i) {
                let cut = t.op_cuts.iter().chain(&t.cuts).filter_map(|c| match *c {
                    super::TrackRemap::Split { edge, new_edge, .. } if new_edge == p => Some(edge),
                    _ => None,
                });
                let joined = joins.iter().filter_map(|j| match j {
                    super::TrackRemap::Join { onto, parts } if *onto == p => Some(parts),
                    _ => None,
                }).flatten().map(|part| part.piece);
                for q in cut.chain(joined).chain([t.carved.piece(p)]) {
                    if !was.contains(&q) {
                        was.push(q);
                    }
                }
                i += 1;
            }
            was
        };
        issues.into_iter().map(|mut issue| {
            let joins = if is_too_close(&issue) { &t.joins[..] } else { &[] };
            let named = issue.named();
            let on = named.pieces().iter().map(|&e| Faulty { was: made_of(e, joins), built: self.net.built_tracks(e) }).collect();
            let at = if let Issue::Geom { edge, issue } = issue { Some(self.net.fault_place(edge, issue)) } else { None };
            let built = named.built(&self.net);
            t.carved.rename(&mut issue);
            Fault { issue, on, at, built }
        }).collect()
    }

    /// Those of an edit's `faults` that weren't there `before` it, asked with the edit taken back.
    pub(super) fn new_faults(&self, faults: Vec<Fault>, before: &[Issue]) -> Vec<Issue> {
        faults.into_iter().filter(|f| !before.iter().any(|b| self.same_fault(f, b))).map(|f| f.issue).collect()
    }

    fn same_fault(&self, f: &Fault, b: &Issue) -> bool {
        let net = &self.net;
        let same = match (&f.issue, b) {
            (&Issue::Geom { edge, issue }, &Issue::Geom { edge: on, issue: old }) => {
                let there = || {
                    let (at, p) = (f.at.expect("a Geom fault"), net.fault_place(on, old));
                    (p[0] - at[0]).hypot(p[1] - at[1]) <= SAME_FAULT_M * net.k_at(p[1])
                };
                edge == on && issue == old || issue.same_kind(old) && there()
            }
            (Issue::Crossing { overlap, .. }, Issue::Crossing { overlap: old, .. }) => overlap == old,
            (Issue::Cable { why, .. }, Issue::Cable { why: old, .. }) => why == old,
            (Issue::GroundOverWater { .. }, Issue::GroundOverWater { .. })
            | (Issue::WaterTooLong { .. }, Issue::WaterTooLong { .. })
            | (Issue::Tracks { .. }, Issue::Tracks { .. })
            | (Issue::FlatCrossing { .. }, Issue::FlatCrossing { .. }) => true,
            (Issue::PlatformCrossing { node: a } | Issue::TrackPlatformBlock { node: a }, Issue::PlatformCrossing { node: b } | Issue::TrackPlatformBlock { node: b }) => a == b,
            // Taking track away where a platform is stopped changes what stops it, not its room.
            (Issue::PlatformRoom { node: a, meets, at, room }, Issue::PlatformRoom { node: b, meets: old, at: there, room: was }) if *was >= 0.0 => {
                use super::net::Meets::*;
                let no_worse = meets == old || matches!((old, meets), (Junction, Joint | End) | (Joint, End));
                a == b && at == there && room >= was && no_worse
            }
            (a, b) => a == b,
        };
        let named = b.named();
        if !same || f.built > named.built(net) {
            return false;
        }
        // R108: adding tracks to a constructed piece can change its curves.
        let kept = |now: &Faulty, p: u32| {
            let was = net.built_tracks(p);
            now.was.contains(&p) && match b {
                Issue::Geom { .. } => now.built <= was,
                _ => now.built == 0 || was > 0,
            }
        };
        match (&f.on[..], named.pieces()) {
            ([], []) => true,
            ([a], &[p]) => kept(a, p),
            ([a, c], &[p, q]) => kept(a, p) && kept(c, q) || kept(a, q) && kept(c, p),
            _ => false,
        }
    }
}
