use super::*;

impl TrackWorld {
    pub(crate) fn apply_and_derive(&mut self, op: Op) -> Result<(Op, super::net::Touch, super::net::Derived), Vec<Issue>> {
        self.apply_and_derive_with(op, true)
    }

    pub(crate) fn apply_and_derive_trial(&mut self, op: Op) -> Result<(Op, super::net::Touch, super::net::Derived), Vec<Issue>> {
        self.apply_and_derive_with(op, false)
    }

    fn apply_and_derive_with(&mut self, op: Op, check_back_watch: bool) -> Result<(Op, super::net::Touch, super::net::Derived), Vec<Issue>> {
        let inv = match self.apply_raw(op) {
            Ok(i) => i,
            Err(e) => {
                let t = self.net.take_touch();
                self.note_lines(&t, &Default::default());
                return Err(vec![e]);
            }
        };
        let t = self.net.take_touch();
        let der = if check_back_watch { self.net.derive(&t) } else { self.net.derive_trial(&t) };
        self.note_lines_with(&t, &der, check_back_watch);
        Ok((inv, t, der))
    }

    /// `apply_and_derive`, and where `rerouted` and the edit changes the way single track runs
    /// (T-3137), the lines it left running against that way, which it did not break otherwise,
    /// moved through their same stops in the same edit (`way_reroutes`).
    pub(crate) fn apply_rerouted(&mut self, op: Op, rerouted: bool) -> Result<(Op, super::net::Touch, super::net::Derived), Vec<Issue>> {
        let (inv, t, der, _) = self.apply_rerouted_inner(op, rerouted, false)?;
        Ok((inv, t, der))
    }

    pub(super) fn apply_rerouted_checked(&mut self, op: Op, rerouted: bool) -> Result<(Op, super::net::Touch, super::net::Derived, Vec<Issue>), Vec<Issue>> {
        self.apply_rerouted_inner(op, rerouted, false)
    }

    pub(super) fn apply_rerouted_trial(&mut self, op: Op, rerouted: bool) -> Result<(Op, super::net::Touch, super::net::Derived, Vec<Issue>), Vec<Issue>> {
        self.apply_rerouted_inner(op, rerouted, true)
    }

    fn apply_rerouted_inner(&mut self, op: Op, rerouted: bool, trial: bool) -> Result<(Op, super::net::Touch, super::net::Derived, Vec<Issue>), Vec<Issue>> {
        fn has_move_plan_op(op: &Op) -> bool {
            match op {
                Op::MovePlan(_) => true,
                Op::Batch(v) => v.iter().any(has_move_plan_op),
                _ => false,
            }
        }
        let spread_plan = rerouted.then(|| plan_spread_edits(&self.net, &op));
        let mp_snap = if rerouted && !self.net.move_plan.is_empty() {
            let has_mp = has_move_plan_op(&op);
            let off_items = self.net.move_plan.off_items(&self.net);
            let edge_ends: Vec<(u32, u32, u32)> = if has_mp {
                vec![]
            } else {
                self.net
                    .move_plan
                    .edges
                    .keys()
                    .copied()
                    .filter(|&e| self.net.edge_ok(e))
                    .map(|e| (e, self.net.edge_a[e as usize], self.net.edge_b[e as usize]))
                    .collect()
            };
            let anchor_pieces: Vec<(u32, u32, u32, u32, f64)> = if has_mp {
                vec![]
            } else {
                self.net
                    .move_plan
                    .anchors
                    .keys()
                    .copied()
                    .filter_map(|m| {
                        let (p, _) = self.net.anchor_of(m)?;
                        self.net.edge_ok(p).then(|| (m, p, self.net.edge_a[p as usize], self.net.edge_b[p as usize], self.net.edge_len[p as usize]))
                    })
                    .collect()
            };
            Some((has_mp, off_items, edge_ends, anchor_pieces))
        } else {
            None
        };
        let broken = rerouted.then(|| self.net.line_broken.clone());
        // T-4897, T-5249: snapshot live unbroken exact lines' stored stop points before track edits
        // so track edits refuse (`ExactStopInUse`) instead of silently dropping or moving them;
        // station platform edits adjust or drop affected stops instead of refusing.
        let exact_snap = if rerouted && has_track_op(&op) {
            self.snapshot_exact_stops(&op)
        } else {
            vec![]
        };
        let (mut inv, mut t, mut der) = self.apply_and_derive_with(op, !trial)?;
        // T-4037: an anchor on a piece the edit laid again (reshaped, joined, levelled) keeps its platforms' middle, by
        // chainage; its node goes to where that is now, in the same edit
        let ops = if rerouted { self.anchor_follow_ops(&der, false) } else { vec![] };
        let followed_stations: Vec<u32> = ops
            .iter()
            .filter_map(|o| match o {
                Op::Station { node, .. } => Some(*node),
                _ => None,
            })
            .collect();
        if !ops.is_empty() {
            if let Ok((inv2, t2, der2)) = self.apply_and_derive_with(Op::Batch(ops), !trial) {
                merge_derived(&mut t, &mut der, t2, der2);
                inv = Op::Batch(vec![inv2, inv]);
            }
        }
        // T-5170: compute and store station spreads ONLY on forward edits (`rerouted`) when platforms were placed or
        // edited (or track count changed on a piece already carrying a spread). Undo, redo, and rollbacks (`!rerouted`)
        // restore exact stored spreads via recorded `Op::Spread` ops without recalculating.
        let spread_issues = match spread_plan {
            Some(plan) => self.apply_spread_updates(plan, &followed_stations, true, &mut inv, &mut t, &mut der),
            None => vec![],
        };
        // T-4033: a line's entries on a piece whose tracks were laid again (single doubled, a double made single, the
        // running side flipped) take the track that now runs their way, in the same edit
        let ops = if rerouted { self.rekey_ops(&der) } else { vec![] };
        if !ops.is_empty() {
            if let Ok((inv2, t2, der2)) = self.apply_and_derive_with(Op::Batch(ops), !trial) {
                merge_derived(&mut t, &mut der, t2, der2);
                inv = Op::Batch(vec![inv2, inv]);
            }
        }
        let ops = match &broken {
            Some(b) => self.way_reroutes(&der, b, !trial),
            None => vec![],
        };
        if !ops.is_empty() {
            if let Ok((inv2, t2, der2)) = self.apply_and_derive_with(Op::Batch(ops), !trial) {
                merge_derived(&mut t, &mut der, t2, der2);
                inv = Op::Batch(vec![inv2, inv]);
            }
        }
        // T-4897: refuse a track/station edit that drops or moves an exact line's stored stop point.
        if !exact_snap.is_empty() {
            if let Some(issue) = self.check_exact_stops(&exact_snap, &t, &der) {
                let _ = self.apply_raw(inv);
                let t2 = self.net.take_touch();
                let der2 = if trial { self.net.derive_trial(&t2) } else { self.net.derive(&t2) };
                self.note_lines_with(&t2, &der2, !trial);
                return Err(vec![issue]);
            }
        }
        // Trials skip whole-network line/share maintenance (`pick_ops`, `plat_ops`, `back_ops`, `share_rescale_ops`,
        // `sync_shares`), which affect neither track validation nor cost nor preview geometry; keep direct `via_ops`
        // so station-delete previews still report lost waypoints.
        if trial {
            let ops = if rerouted { self.via_ops(&self.edit_lines_direct(&t, &der)) } else { vec![] };
            if !ops.is_empty() {
                if let Ok((inv2, t2, der2)) = self.apply_and_derive_trial(Op::Batch(ops)) {
                    merge_derived(&mut t, &mut der, t2, der2);
                    inv = Op::Batch(vec![inv2, inv]);
                }
            }
        } else {
            // T-3960: a stored pick the edit took away (its station gone, or no longer serving that way) is picked again
            let ops = if rerouted { self.pick_ops() } else { vec![] };
            if !ops.is_empty() {
                if let Ok((inv2, t2, der2)) = self.apply_and_derive(Op::Batch(ops)) {
                    merge_derived(&mut t, &mut der, t2, der2);
                    inv = Op::Batch(vec![inv2, inv]);
                }
            }
            // T-4772: each line's platform picks follow where its path and return run stop now ("the path wins")
            let changed: Vec<u32> = t.stations.iter().chain(&der.nodes).copied().collect();
            let ops = if rerouted { self.plat_ops(&self.edit_lines(&t, &der), &changed) } else { vec![] };
            if !ops.is_empty() {
                if let Ok((inv2, t2, der2)) = self.apply_and_derive(Op::Batch(ops)) {
                    merge_derived(&mut t, &mut der, t2, der2);
                    inv = Op::Batch(vec![inv2, inv]);
                }
            }
            // T-4929: each line's waypoints follow where its path passes them now, as the platform picks do
            let ops = if rerouted { self.via_ops(&self.edit_lines(&t, &der)) } else { vec![] };
            if !ops.is_empty() {
                if let Ok((inv2, t2, der2)) = self.apply_and_derive(Op::Batch(ops)) {
                    merge_derived(&mut t, &mut der, t2, der2);
                    inv = Op::Batch(vec![inv2, inv]);
                }
            }
            // T-3954: the return runs the edit may have changed, routed again and kept in the same edit, so its undo puts
            // back exactly the ones it took (an undo, a redo or a rollback restores them as they were and routes nothing)
            let ops = if rerouted { self.back_ops(&t, &der) } else { vec![] };
            if !ops.is_empty() {
                if let Ok((inv2, t2, der2)) = self.apply_and_derive(Op::Batch(ops)) {
                    merge_derived(&mut t, &mut der, t2, der2);
                    inv = Op::Batch(vec![inv2, inv]);
                }
            }
            // T-4986: rescale player lines whose share count changed (in undo history),
            // then make/update/remove derived share slots outside undo history (on edits, undo and redo alike)
            if rerouted {
                let ops = self.share_rescale_ops();
                if !ops.is_empty() {
                    if let Ok((inv2, t2, der2)) = self.apply_and_derive(Op::Batch(ops)) {
                        merge_derived(&mut t, &mut der, t2, der2);
                        inv = Op::Batch(vec![inv2, inv]);
                    }
                }
            }
            self.sync_shares(Some((&mut t, &mut der)), false);
        }
        // T-4048: a pair kept apart that the edit took out of joining range is let go in it, so the two brought
        // near again later join as any two stations do
        if rerouted && !self.net.apart.is_empty() {
            let moved = |n: u32| t.nodes.contains(&n) || t.stations.contains(&n) || der.nodes.contains(&n);
            let far: Vec<Op> = self.net.apart_live().filter(|&[a, b]| (moved(a) || moved(b)) && !self.net.near_enough(a, b)).map(|pair| Op::Apart { pair, on: false }).collect();
            if !far.is_empty() {
                if let Ok(inv2) = self.apply_raw(Op::Batch(far)) {
                    inv = Op::Batch(vec![inv2, inv]);
                }
            }
        }
        // T-4864: drop MovePlan entries referencing deleted, split, or merged items (so reused IDs never
        // inherit stale moves) and re-key `off` roots, folded into `inv` so Undo restores them.
        if let Some((has_mp, off_items, edge_ends, anchor_pieces)) = mp_snap {
            if !self.net.move_plan.is_empty() {
                let mut pruned = self.net.move_plan.clone();
                if !has_mp {
                    for (e, a, b) in edge_ends {
                        if !self.net.edge_ok(e) || self.net.edge_a[e as usize] != a || self.net.edge_b[e as usize] != b {
                            pruned.edges.remove(&e);
                        }
                    }
                    for (m, p, a, b, len) in anchor_pieces {
                        let same_piece = self.net.node_ok(m)
                            && self.net.anchor_of(m).map(|x| x.0) == Some(p)
                            && self.net.edge_ok(p)
                            && self.net.edge_a[p as usize] == a
                            && self.net.edge_b[p as usize] == b
                            && (self.net.edge_len[p as usize] - len).abs() <= 1e-3;
                        if !same_piece {
                            pruned.anchors.remove(&m);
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
        }
        Ok((inv, t, der, spread_issues))
    }

    /// T-4037: ops moving each anchor on a piece `der` derived again to its platforms' middle on the piece as it is now
    /// (`apply_rerouted`), where it is more than 5 cm off or on another level, and its platforms onto the tracks there
    /// (`anchor_laid`, `planned`: those still in the blueprint too, as Construct will leave them).
    pub(super) fn anchor_follow_ops(&self, der: &super::net::Derived, planned: bool) -> Vec<Op> {
        let net = &self.net;
        if net.dedges_empty() {
            return vec![];
        }
        let mut ops = vec![];
        for &e in der.edges.iter().filter(|&&e| net.edge_ok(e)) {
            for m in net.anchors_on(e) {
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
                if let Some(at) = net.anchor_followed(e, mid, d.one, &d.at, planned) {
                    ops.push(Op::Station { node: m, data: Some(StationData { at, ..d }) });
                }
            }
        }
        ops
    }

    /// T-4033: ops giving each rail line on a piece `der` laid again its entries' tracks again (`Network::rekeyed`).
    fn rekey_ops(&self, der: &super::net::Derived) -> Vec<Op> {
        self.rekey_edges(&der.edges)
    }

    /// T-4033: `rekey_ops` for an explicit list of pieces (used when doubling single track inside a batch before joining).
    pub(crate) fn rekey_edges(&self, edges: &[u32]) -> Vec<Op> {
        let net = &self.net;
        let mut lines: Vec<u32> = edges.iter().flat_map(|&e| net.lines_on_edge(e).iter().copied()).collect();
        lines.extend(net.back_watch(edges));
        lines.sort_unstable();
        lines.dedup();
        let mut ops = vec![];
        for l in lines.into_iter().filter(|&l| net.line_ok(l) && !net.is_share(l)) {
            let path = net.line_path(l);
            let new: Vec<PathEntry> = path.iter().map(|&p| net.rekeyed(p).unwrap_or(p)).collect();
            let fwd_changed = new != path;
            let back = net.line_back.get(l as usize).and_then(|b| b.as_ref());
            let mut restore_plats = None;
            if fwd_changed {
                if let Some(mut d) = net.line_data(l) {
                    d.path = new;
                    if d.exact && back.is_some() && d.plats.iter().any(|p| !d.stops.contains(&p.0)) {
                        restore_plats = Some(d.clone());
                    }
                    ops.push(Op::Line { id: l, data: Some(d) });
                }
            }
            if let Some(b) = back {
                let bnew: Vec<PathEntry> = b.path.iter().map(|&p| net.rekeyed(p).unwrap_or(p)).collect();
                if bnew != b.path || fwd_changed {
                    ops.push(Op::Back { id: l, back: Some(super::net::RoutedBack { stops: b.stops.clone(), path: bnew }) });
                }
            }
            if let Some(d) = restore_plats {
                ops.push(Op::Line { id: l, data: Some(d) });
            }
        }
        ops
    }

    /// T-3960 / T-5416: ops picking again each rail line's Auto stand-ins that no longer serve (`Network::picks_gone`),
    /// updating `d.runs` (never moving Pinned stops).
    fn pick_ops(&self) -> Vec<Op> {
        let net = &self.net;
        (0..net.line_count() as u32)
            .filter(|&l| net.line_ok(l) && !net.is_share(l) && !net.line_exact[l as usize] && !net.line_picks(l).is_empty())
            .filter_map(|l| {
                let gone = net.picks_gone(l);
                if gone.is_empty() {
                    return None;
                }
                let mut d = net.line_data(l)?;
                let (stops, path, ones) = (net.line_stops(l), net.line_path(l), net.line_ones(l));
                let held: Vec<(u32, u32)> = d.picks.iter().copied().filter(|x| !gone.contains(&x.0)).collect();
                let picks = super::perdir::tidy_picks(&net.smart_picks(stops, path, net.line_rules(l), &held, |s| gone.contains(&s)), stops, ones);
                let mut changed = false;
                for run in &mut d.runs {
                    for rs in run.iter_mut() {
                        if !rs.is_pinned() && gone.contains(&rs.serves) {
                            let new_node = picks.iter().find(|x| x.0 == rs.serves).map_or(rs.serves, |x| x.1);
                            if rs.node != new_node {
                                rs.node = new_node;
                                rs.side = crate::track::runs::EXACT_ONLY;
                                rs.place = None;
                                changed = true;
                            }
                        }
                    }
                }
                changed.then_some(Op::Line { id: l, data: Some(d) })
            })
            .collect()
    }

    /// T-3954 / T-5416 §1.6: ops keeping each return run an edit may have changed.
    fn back_ops(&self, t: &super::net::Touch, der: &super::net::Derived) -> Vec<Op> {
        let net = &self.net;
        self.edit_lines(t, der)
            .into_iter()
            .filter(|&l| net.line_ok(l) && !net.is_share(l))
            .filter_map(|l| {
                // Keep any valid `kept_back` whose stop list already matches `line_runs(l)[1]` on exact or asymmetric lines.
                if net.line_exact[l as usize] || net.exact_asymmetric(l) {
                    if let Some(kb) = net.kept_back(l) {
                        let r1 = &net.line_runs(l)[1];
                        if !r1.is_empty() && kb.stops.len() == r1.len() && kb.stops.iter().zip(r1).all(|(&n, rs)| n == rs.node) {
                            return None;
                        }
                    }
                }
                let back = net.back_to_keep(l);
                if let Some(kept) = &net.line_back[l as usize] {
                    if Self::keep_continuous_back(net, l, kept, back.as_ref()) {
                        return None;
                    }
                }
                (back != net.line_back[l as usize]).then_some(Op::Back { id: l, back })
            })
            .collect()
    }

    /// T-4863 / T-5415: whether `kept` is a live, valid return run for open rail line `l` that connects continuously at
    /// both termini (`steps_on`), so unrelated edits leave it untouched (Rule 2).
    fn keep_continuous_back(net: &Network, l: u32, kept: &super::net::RoutedBack, _cand: Option<&super::net::RoutedBack>) -> bool {
        if net.is_bus(l) || net.is_ferry(l) {
            return false;
        }
        let (stops, path) = (net.line_stops(l), net.line_path(l));
        if stops.len() < 2 || stops[0] == stops[stops.len() - 1] || path.is_empty() || kept.path.is_empty() {
            return false;
        }
        let rules = net.line_rules(l);
        let expected_back: Vec<u32> = if net.line_exact[l as usize] && !net.line_runs(l)[1].is_empty() {
            net.line_runs(l)[1].iter().map(|s| s.node).collect()
        } else {
            net.back_way_stops(stops, path, rules, net.line_picks(l))
        };
        if kept.stops != expected_back {
            return false;
        }
        let (Some(&p0), Some(&plast), Some(&b0), Some(&blast)) = (path.first(), path.last(), kept.path.first(), kept.path.last()) else {
            return false;
        };
        if !net.steps_on(plast, b0) || !net.steps_on(blast, p0) {
            return false;
        }
        if !kept.path.iter().all(|&p| net.entry_track(p).is_some() && net.open_to(p, rules.line))
            || !kept.path.windows(2).all(|w| net.steps_on(w[0], w[1]))
        {
            return false;
        }
        let nodes: Vec<u32> = std::iter::once(net.path_nodes(kept.path[0]).0)
            .chain(kept.path.iter().map(|&p| net.path_nodes(p).1))
            .collect();
        net.match_run(&nodes, &kept.stops, &net.stop_reversals(&kept.path), rules, &kept.path).is_some()
    }

    /// Lines directly touched by `t`/`der` (without the global `back_watch` scan).
    fn edit_lines_direct(&self, t: &super::net::Touch, der: &super::net::Derived) -> Vec<u32> {
        let net = &self.net;
        let mut lines: Vec<u32> = t.lines.clone();
        for &e in &der.edges {
            lines.extend_from_slice(net.lines_on_edge(e));
        }
        if !t.stations.is_empty() {
            lines.extend((0..net.line_count() as u32).filter(|&l| {
                net.line_ok(l)
                    && (net.line_stops(l).iter().any(|s| t.stations.binary_search(s).is_ok())
                        || net.line_back.get(l as usize).and_then(|b| b.as_ref()).is_some_and(|b| b.stops.iter().any(|s| t.stations.binary_search(s).is_ok())))
            }));
        }
        lines.sort_unstable();
        lines.dedup();
        lines
    }

    /// The lines an edit may have changed the runs of: those it set, those on track it touched or stopping at a station
    /// it touched, and `Network::back_watch`'s.
    fn edit_lines(&self, t: &super::net::Touch, der: &super::net::Derived) -> Vec<u32> {
        let mut lines = self.edit_lines_direct(t, der);
        lines.extend(self.net.back_watch(&der.edges));
        lines.sort_unstable();
        lines.dedup();
        lines
    }

    /// T-4897 / T-5416 §1.6 & §6: snapshot live, unbroken rail lines with any `Pin::Pinned` stop before a track/station edit.
    fn snapshot_exact_stops(&self, op: &Op) -> Vec<ExactStopSnap> {
        let net = &self.net;
        let has_pin = |l: u32| net.line_ok(l) && !net.is_share(l) && !net.line_broken[l as usize] && crate::track::runs::any_pinned(net.line_runs(l));
        if !(0..net.line_count() as u32).any(has_pin) {
            return vec![];
        }
        // Scope to lines with Pinned stops touching `op`'s edges/nodes when no single-track or 3+ track piece can propagate ways.
        let (op_edges, op_nodes, way_prop) = exact_op_scope(net, op);
        let mut out = vec![];
        for l in 0..net.line_count() as u32 {
            if !has_pin(l) || net.is_bus(l) || net.is_ferry(l) || net.line_path(l).is_empty() {
                continue;
            }
            if !way_prop
                && op_line_data(op, l).is_none()
                && !net.line_path(l).iter().any(|&p| op_edges.binary_search(&path_edge(p)).is_ok())
                && !net.line_back.get(l as usize).and_then(|b| b.as_ref()).is_some_and(|b| b.path.iter().any(|&p| op_edges.binary_search(&path_edge(p)).is_ok()) || b.stops.iter().any(|n| op_nodes.binary_search(n).is_ok()))
                && !net.line_stops(l).iter().any(|n| op_nodes.binary_search(n).is_ok())
                && !net.line_picks(l).iter().any(|&(a, b)| op_nodes.binary_search(&a).is_ok() || op_nodes.binary_search(&b).is_ok())
                && !net.line_plats(l).iter().any(|&(st, _, _)| op_nodes.binary_search(&st).is_ok())
            {
                continue;
            }
            let (expected_plats, plats_changed) = match op_line_data(op, l) {
                Some(None) => continue,
                Some(Some(d)) => {
                    let Some(old) = net.line_data(l) else { continue };
                    if d.stops != old.stops || d.ones != old.ones || d.picks != old.picks || d.exact != old.exact || d.vias != old.vias {
                        continue;
                    }
                    (d.plats.clone(), d.plats != old.plats || d.runs != old.runs)
                }
                None => (net.line_plats(l).to_vec(), false),
            };
            if let Some(snap) = ExactStopSnap::capture(net, l, expected_plats, plats_changed, true) {
                out.push(snap);
            }
        }
        out
    }

    /// T-4897, T-5202: check whether any affected snapshotted exact line newly lost or moved a stored stop point.
    fn check_exact_stops(&self, snap: &[ExactStopSnap], t: &super::net::Touch, der: &super::net::Derived) -> Option<Issue> {
        let net = &self.net;
        for s in snap {
            let l = s.line;
            if !exact_line_affected(net, s, t, der) {
                continue;
            }
            if !net.line_ok(l)
                || !net.line_path(l).iter().all(|&p| net.edge_ok(path_edge(p)))
                || !net.line_stops(l).iter().all(|&st| net.node_ok(st))
                || net.line_back.get(l as usize).and_then(|b| b.as_ref()).is_some_and(|b| !b.path.iter().all(|&p| net.edge_ok(path_edge(p))))
            {
                continue;
            }
            let now_places = exact_run_places(net, l);
            if let Some(issue) = s.check(net, Some(&now_places), false, Some(&t.stations)) {
                return Some(issue);
            }
        }
        None
    }

    /// T-4772 / T-5416 §1.4: settle Auto stops in `d.runs` to where each line's path and return run stop now
    /// ("the path wins"). Pinned stops are never rewritten. Preserves any valid `line_back` alongside `Op::Line`.
    /// `changed`: the stations and nodes the edit changed.
    fn plat_ops(&self, lines: &[u32], changed: &[u32]) -> Vec<Op> {
        let net = &self.net;
        let mut ops = vec![];
        for &l in lines {
            if !net.line_ok(l) || net.is_share(l) || net.is_bus(l) || net.is_ferry(l) {
                continue;
            }
            let Some(mut d) = net.line_data(l) else { continue };
            let old_runs = d.runs.clone();
            // a simple line's station this edit changed, left out of a run that neither the player nor its track keeps
            // out any more (a platform built, a track made two-way), is served both ways again (notes/T-5416.md §1.2)
            let open = !d.exact && !d.path.is_empty() && !d.runs[1].is_empty() && !crate::track::runs::exact_closed(&d.runs[0]);
            let stale = open && !net.exact_asymmetric(l) && d.stops.iter().any(|&st| changed.contains(&st) && crate::track::runs::split_stale(net, &d.runs, st));
            if stale {
                d.runs = crate::track::runs::autofill_with_path(net, &d.runs, &d.stops, d.one_way, Some(&d.path));
                d.sync_views(net);
            }
            let back_path = net.back_path(l).unwrap_or_default();
            let cy_runs = [d.path.clone(), back_path];
            crate::track::runs::settle_auto(net, &mut d.runs, &cy_runs);
            if d.runs != old_runs {
                let kept = net.line_back[l as usize].clone();
                ops.push(Op::Line { id: l, data: Some(d) });
                if let Some(b) = kept {
                    ops.push(Op::Back { id: l, back: Some(b) });
                }
            }
        }
        ops
    }

    /// T-4929: ops setting each of `lines`' waypoints to the hops its path passes them in (`Network::vias_now`): one the path
    /// no longer passes goes.
    fn via_ops(&self, lines: &[u32]) -> Vec<Op> {
        let net = &self.net;
        lines
            .iter()
            .filter(|&&l| net.line_ok(l) && !net.is_share(l) && !net.line_vias(l).is_empty())
            .filter_map(|&l| {
                let now = net.vias_now(l);
                if now == net.line_vias(l) {
                    return None;
                }
                let mut d = net.line_data(l)?;
                d.vias = now;
                Some(Op::Line { id: l, data: Some(d) })
            })
            .collect()
    }

    /// T-4986: ops rescaling any player line whose share count changed in this edit (in the edit's undo batch
    /// so undo restores the line's counts and `line_share_count` together; share rows themselves are made
    /// outside undo history by `sync_shares`).
    pub(super) fn share_rescale_ops(&self) -> Vec<Op> {
        let net = &self.net;
        let mut ops = vec![];
        for l in 0..net.line_count() as u32 {
            if !net.line_ok(l) || net.is_share(l) {
                continue;
            }
            let old_p = net.line_share_n(l);
            if old_p == 0 {
                continue;
            }
            let Some(mut d) = net.line_data(l) else { continue };
            let plan = net.share_plan(l);
            let new_p = (1 + plan.routes.len()).min(u8::MAX as usize) as u8;
            let stored_count = net.line_share_count.get(l as usize).copied().unwrap_or(0);
            if new_p != old_p {
                super::shares::rescale_shares(&mut d, old_p, new_p);
                ops.push(Op::Line { id: l, data: Some(d) });
                ops.push(Op::LineShares { id: l, shares: new_p });
            } else if stored_count != new_p {
                ops.push(Op::LineShares { id: l, shares: new_p });
            }
        }
        ops
    }

    /// T-3137: ops moving each rail line on track whose way the edit changed (`der.ways`) that it
    /// left broken (`broken`: as they were before) onto a path through its same stops that runs every
    /// track's way, as `TrackApi::set_edge_oneway` does; one with no such path stays broken.
    /// T-3541: so too a line that turned back at a track end the edit built on past (no longer a
    /// track end, T-3595: a station there or not), never with more turns back than it had.
    fn way_reroutes(&self, der: &super::net::Derived, broken: &[bool], check_back_watch: bool) -> Vec<Op> {
        let net = &self.net;
        let mut lines: Vec<u32> = der.ways.iter().flat_map(|&e| net.lines_on_edge(e).iter().copied()).collect();
        if !der.ways.is_empty() {
            if check_back_watch {
                lines.extend(net.back_watch(&der.edges));
            } else {
                lines.extend(net.back_over(&der.edges));
            }
        }
        let turned: Vec<u32> = (0..net.line_count() as u32)
            .filter(|&l| net.line_ok(l) && net.line_broken[l as usize] && {
                let path = net.line_path(l);
                net.path_reversals(path).into_iter().any(|k| {
                    let n = net.path_nodes(path[k]).0;
                    // T-3595: a station there too, when the line does not stop at it
                    der.nodes.contains(&n) && !net.line_stops(l).contains(&n) && !net.turn_end(n)
                })
            })
            .collect();
        lines.extend(&turned);
        lines.sort_unstable();
        lines.dedup();
        let mut ops = vec![];
        for l in lines {
            let li = l as usize;
            if !net.line_ok(l) || net.is_share(l) || !net.line_broken[li] || broken.get(li).copied().unwrap_or(false) || net.is_bus(l) || net.is_ferry(l) || !net.line_path(l).iter().all(|&p| net.edge_ok(path_edge(p))) {
                continue;
            }
            let stops = net.line_stops(l);
            let once = net.line_runs_once(l);
            let turns = net.path_reversals(net.line_path(l)).len();
            let rules = net.line_rules(l);
            let ex0 = &net.line_runs(l)[0];
            let routed = if crate::track::runs::any_pinned(net.line_runs(l)) && !ex0.is_empty() {
                net.route_exact_hops(ex0, rules, net.stops_tram(stops), super::net::Arrived::None).ok()
            } else {
                net.route_hops(stops, rules).ok()
            };
            let Some(path) = routed.filter(|p| (once || net.back_path_of(stops, p, rules).is_some()) && (!turned.contains(&l) || net.path_reversals(p).len() <= turns)) else { continue };
            if let Some(mut d) = net.line_data(l).filter(|d| d.path != path) {
                d.path = path;
                ops.push(Op::Line { id: l, data: Some(d) });
            }
        }
        ops
    }

    /// Problems on what an edit touched: its edges, their nodes and stations, their crossings,
    /// and lines it set. A line whose path runs over removed track is left broken, not refused
    /// (removing a station it stopped at with that track, T-859).
    pub(super) fn check(&self, t: &super::net::Touch, der: &super::net::Derived) -> Vec<Issue> {
        let alive: Vec<u32> = der.edges.iter().copied().filter(|&e| self.net.edge_ok(e)).collect();
        let mut issues = self.net.validate(&alive, &der.nodes, &[]);
        let mut lines = t.lines.clone();
        // T-3332: a one-track station set or turned round is checked against the lines stopping there
        if t.stations.iter().any(|&n| self.net.one_track(n)) {
            lines.extend((0..self.net.line_count() as u32).filter(|&l| self.net.line_ok(l) && self.net.line_stops(l).iter().any(|&s| self.net.one_track(s) && t.stations.contains(&s))));
            lines.sort_unstable();
            lines.dedup();
        }
        for l in lines {
            // T-3911: an edit of a rail line with a port among its stops is refused; loading such a save
            // (`derive`) keeps the line as it is
            if self.net.line_ok(l) && !self.net.is_bus(l) && !self.net.is_ferry(l) && self.net.line_stops(l).iter().any(|&s| self.net.is_port(s)) {
                issues.push(Issue::PortStop { line: l });
            } else if self.net.line_ok(l)
                && !self.net.line_path(l).is_empty()
                && self.net.line_path(l).iter().all(|&p| self.net.edge_ok(path_edge(p)))
            {
                if let Err(i) = self.net.check_line(l) {
                    issues.push(i);
                }
            }
        }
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

/// Two problems are the same one, ignoring where exactly a moved crossing now is.
/// What a second batch inside one edit touched and derived, put with the first's.
pub(super) fn merge_derived(t: &mut super::net::Touch, der: &mut super::net::Derived, t2: super::net::Touch, der2: super::net::Derived) {
    // (a piece only cut again in one batch but changed in the other is changed)
    let changed = |d: &super::net::Derived| -> Vec<u32> {
        let mut v: Vec<u32> = d.edges.iter().copied().filter(|e| d.recut_only.binary_search(e).is_err()).collect();
        v.sort_unstable();
        v
    };
    let (c1, c2) = (changed(der), changed(&der2));
    let mut recut: Vec<u32> = der.recut_only.iter().chain(&der2.recut_only).copied().filter(|e| c1.binary_search(e).is_err() && c2.binary_search(e).is_err()).collect();
    recut.sort_unstable();
    recut.dedup();
    der.recut_only = recut;
    for (v, w) in [(&mut t.nodes, t2.nodes), (&mut t.edges, t2.edges), (&mut t.stations, t2.stations), (&mut t.lines, t2.lines), (&mut t.schedules, t2.schedules), (&mut t.weekend, t2.weekend), (&mut t.backs, t2.backs), (&mut t.spread_edges, t2.spread_edges), (&mut der.edges, der2.edges), (&mut der.nodes, der2.nodes), (&mut der.ways, der2.ways), (&mut der.moved, der2.moved)] {
        v.extend(w);
        v.sort_unstable();
        v.dedup();
    }
    t.paths_changed |= t2.paths_changed;
    t.busways |= t2.busways;
    t.keeps.extend(t2.keeps);
    t.station_places.extend(t2.station_places);
    t.bus_routes.extend(t2.bus_routes);
    der.crossings.extend(der2.crossings);
}

pub(super) fn same_issue(a: &Issue, b: &Issue) -> bool {
    match (a, b) {
        (Issue::Crossing { e1, e2, overlap, .. }, Issue::Crossing { e1: f1, e2: f2, overlap: o2, .. }) => (e1, e2, overlap) == (f1, f2, o2),
        (Issue::GroundOverWater { edge, .. }, Issue::GroundOverWater { edge: f, .. }) => edge == f,        _ => a == b,
    }
}

pub(super) fn lines_using(n: &Network, e: u32) -> Vec<u32> {
    (0..n.line_count() as u32).filter(|&l| n.line_ok(l) && !n.is_share(l) && n.line_path(l).iter().any(|&p| path_edge(p) == e)).collect()
}

/// T-4897, T-5244: pre-edit snapshot of a live exact rail line's stored stop points, shared by `reroute.rs` and `oneway.rs`.
pub(crate) struct ExactStopSnap {
    pub(crate) line: u32,
    picks: Vec<(u32, u32)>,
    was_gone: Vec<u32>,
    expected_plats: Vec<(u32, u8, u8)>,
    places: Vec<(u32, u8, u8)>,
    stopped: Vec<(u8, u32)>,
}

impl ExactStopSnap {
    /// Capture one live rail line's Pinned stop points before an edit (notes/T-5416.md §6: Auto stops may move).
    pub(crate) fn capture(
        net: &Network,
        l: u32,
        mut expected_plats: Vec<(u32, u8, u8)>,
        plats_changed: bool,
        track_non_by_track: bool,
    ) -> Option<Self> {
        let runs = net.line_runs(l);
        let is_pinned_node = |n: u32| runs.iter().any(|r| r.iter().any(|s| s.is_pinned() && (s.node == n || s.serves == n)));
        let is_pinned_plat = |n: u32, side: u8, pl: u8| {
            runs.iter().any(|r| r.iter().any(|s| s.is_pinned() && s.node == n && (s.side == side || s.side >= 2) && s.place.map_or(true, |p| p == pl)))
        };
        let picks: Vec<(u32, u32)> = net.line_picks(l).iter().copied().filter(|x| is_pinned_node(x.0) || is_pinned_node(x.1)).collect();
        let was_gone = if picks.is_empty() { vec![] } else { net.picks_gone(l) };
        let mut places = if plats_changed { vec![] } else { exact_run_places(net, l) };
        places.retain(|&(n, s, pl)| is_pinned_plat(n, s, pl));
        expected_plats.retain(|&(n, s, pl)| is_pinned_plat(n, s, pl));
        if !plats_changed {
            let open = net.line_rules(l).line;
            expected_plats.retain(|&x| net.exact_plat_held(x, open, &places));
        }
        let mut stopped = if plats_changed || !track_non_by_track { vec![] } else { exact_non_by_track_stopped(net, l) };
        stopped.retain(|&(_, n)| is_pinned_node(n));
        if picks.is_empty() && expected_plats.is_empty() && places.is_empty() && stopped.is_empty() {
            return None;
        }
        Some(Self { line: l, picks, was_gone, expected_plats, places, stopped })
    }

    /// Check whether any snapshotted stop point was newly dropped or moved against `now_places`.
    pub(crate) fn check(
        &self,
        net: &Network,
        now_places: Option<&[(u32, u8, u8)]>,
        anchor_only: bool,
        touched_stations: Option<&[u32]>,
    ) -> Option<Issue> {
        let l = self.line;
        if !self.picks.is_empty() {
            if let Some(&gone) = net.picks_gone(l).iter().find(|g| !self.was_gone.contains(g)) {
                return Some(Issue::ExactStopInUse { line: l, node: gone });
            }
        }
        let open = net.line_rules(l).line;
        for &x in &self.expected_plats {
            if anchor_only && net.anchor_of(x.0).is_none() {
                continue;
            }
            // When `now_places` is None (route severed with no reroute), only blame `ExactStopInUse` if the
            // platform itself was altered/dropped; intact platforms let callers report `OneWayNoWay`.
            let held = match now_places {
                Some(places) => net.exact_plat_held(x, open, places),
                None => net.exact_plat_exists(x, open),
            };
            if !held {
                return Some(Issue::ExactStopInUse { line: l, node: x.0 });
            }
        }
        for &(st, side, place) in &self.places {
            if self.expected_plats.iter().any(|x| x.0 == st && x.1 == side) {
                continue;
            }
            let ok = match now_places {
                Some(places) => net.node_ok(st) && net.is_station(st) && places.iter().any(|x| x.0 == st && x.1 == side),
                None => net.exact_plat_exists((st, side, place), open),
            };
            if !ok {
                return Some(Issue::ExactStopInUse { line: l, node: st });
            }
        }
        if !self.stopped.is_empty() {
            if let Some(ts) = touched_stations.filter(|ts| !ts.is_empty()) {
                let now_stopped = exact_non_by_track_stopped(net, l);
                for &(run, st) in &self.stopped {
                    if ts.binary_search(&st).is_ok() && !now_stopped.contains(&(run, st)) {
                        return Some(Issue::ExactStopInUse { line: l, node: st });
                    }
                }
            }
        }
        None
    }
}

/// T-5202: whether an exact line or any of its stops, picks, platforms, or paths was touched by the edit.
fn exact_line_affected(net: &Network, s: &ExactStopSnap, t: &super::net::Touch, der: &super::net::Derived) -> bool {
    let l = s.line;
    if t.lines.binary_search(&l).is_ok() || t.backs.binary_search(&l).is_ok() {
        return true;
    }
    let edge_hit = |e: u32| t.edges.binary_search(&e).is_ok() || der.edges.binary_search(&e).is_ok();
    if net.line_path(l).iter().any(|&p| edge_hit(path_edge(p))) {
        return true;
    }
    if net.line_back.get(l as usize).and_then(|b| b.as_ref()).is_some_and(|b| b.path.iter().any(|&p| edge_hit(path_edge(p)))) {
        return true;
    }
    let node_hit = |n: u32| {
        t.stations.binary_search(&n).is_ok()
            || t.nodes.binary_search(&n).is_ok()
            || der.nodes.binary_search(&n).is_ok()
            || net.anchor_of(n).is_some_and(|(e, _)| edge_hit(e))
    };
    net.line_stops(l).iter().any(|&n| node_hit(n))
        || net.line_back.get(l as usize).and_then(|b| b.as_ref()).is_some_and(|b| b.stops.iter().any(|&n| node_hit(n)))
        || s.picks.iter().any(|&(a, b)| node_hit(a) || node_hit(b))
        || s.expected_plats.iter().any(|&(st, _, _)| node_hit(st))
        || s.places.iter().any(|&(st, _, _)| node_hit(st))
        || s.stopped.iter().any(|&(_, st)| node_hit(st))
}

fn exact_run_places(net: &Network, l: u32) -> Vec<(u32, u8, u8)> {
    let (stops, path, rules, picks) = (net.line_stops(l), net.line_path(l), net.line_rules(l), net.line_picks(l));
    let fwd_stops = (!picks.is_empty()).then(|| net.way_stops(stops, path, rules, picks).map(|(fwd, _)| fwd)).flatten();
    let back = (!net.line_runs_once(l)).then(|| net.back_run(l)).flatten();
    let mut out = net.run_places(fwd_stops.as_deref().unwrap_or(stops), path, rules, back.as_ref().and_then(|b| b.1.last().copied()));
    if let Some((own, bp)) = back {
        out.extend(net.run_places(&own, &bp, rules, path.last().copied()));
    }
    out
}

fn has_track_op(op: &Op) -> bool {
    match op {
        Op::Edge { .. } | Op::DeleteEdge { .. } | Op::Split { .. } | Op::Conns { .. } => true,
        Op::Batch(v) => v.iter().any(has_track_op),
        _ => false,
    }
}

/// Collect edges and nodes potentially touched by `op` before apply, plus whether `derive_ways` could propagate beyond
/// those edges (any touched/created piece with track count != 2 or explicit `Op::Conns`).
fn exact_op_scope(net: &Network, op: &Op) -> (Vec<u32>, Vec<u32>, bool) {
    fn walk(op: &Op, edges: &mut Vec<u32>, nodes: &mut Vec<u32>, way_prop: &mut bool) {
        match op {
            Op::Edge { id, data } => {
                edges.push(*id);
                if let Some(d) = data {
                    nodes.push(d.a);
                    nodes.push(d.b);
                    if d.tracks.n() != 2 {
                        *way_prop = true;
                    }
                }
            }
            Op::DeleteEdge { id } => edges.push(*id),
            Op::Split { edge, node, new_edge, .. } => {
                edges.push(*edge);
                edges.push(*new_edge);
                nodes.push(*node);
            }
            Op::Node { id, .. } => nodes.push(*id),
            Op::Station { node, .. } => nodes.push(*node),
            Op::Conns { node, .. } => {
                nodes.push(*node);
                *way_prop = true;
            }
            Op::Batch(v) => {
                for o in v {
                    walk(o, edges, nodes, way_prop);
                }
            }
            _ => {}
        }
    }
    let (mut edges, mut nodes, mut way_prop) = (vec![], vec![], false);
    walk(op, &mut edges, &mut nodes, &mut way_prop);
    if way_prop {
        return (edges, nodes, true);
    }
    let init_nodes = nodes.clone();
    for n in init_nodes {
        if net.node_ok(n) {
            for &c in net.node_ports[n as usize].ends() {
                edges.push(c >> 1);
            }
            if let Some((e, _)) = net.anchor_of(n) {
                edges.push(e);
            }
            if let Some(st) = net.station_of(n) {
                nodes.extend_from_slice(net.station_nodes(st));
            }
        }
    }
    edges.sort_unstable();
    edges.dedup();
    for &e in &edges {
        if net.edge_ok(e) {
            if net.edge_tracks[e as usize] != 2 {
                way_prop = true;
            }
            nodes.push(net.edge_a[e as usize]);
            nodes.push(net.edge_b[e as usize]);
            nodes.extend(net.anchors_on(e));
        }
    }
    nodes.sort_unstable();
    nodes.dedup();
    (edges, nodes, way_prop)
}

fn op_line_data<'a>(op: &'a Op, line: u32) -> Option<Option<&'a LineData>> {
    match op {
        Op::Line { id, data } if *id == line => Some(data.as_ref()),
        Op::Batch(v) => v.iter().rev().find_map(|o| op_line_data(o, line)),
        _ => None,
    }
}

/// T-4897: for an exact rail line's non-`by_track` stops, each `(run, station)` where that run stops (does not pass).
fn exact_non_by_track_stopped(net: &Network, l: u32) -> Vec<(u8, u32)> {
    let mut out = vec![];
    let (stops, path, rules) = (net.line_stops(l), net.line_path(l), net.line_rules(l));
    if path.is_empty() {
        return out;
    }
    let circle = net.loop_kind(stops, path) == super::net::LoopKind::Circle;
    let check_run = |run: u8, rs: &[u32], rp: &[PathEntry], out: &mut Vec<(u8, u32)>| {
        if rp.is_empty() || !rs.iter().any(|&s| net.node_ok(s) && !net.by_track(s)) {
            return;
        }
        let sn = net.stop_nodes_for(rp, rs);
        let Some((at, stopped)) = net.match_run(&sn.nodes, rs, &net.stop_turns(&sn, rp), rules, &sn.arr) else { return };
        let idx: Vec<u32> = at.iter().map(|&k| k as u32).collect();
        let pass = net.run_passes(&sn.arr, &idx, circle);
        for (j, &s) in rs.iter().enumerate() {
            if net.node_ok(s) && !net.by_track(s) && stopped[j] && !pass.get(j).copied().unwrap_or(false) {
                out.push((run, s));
            }
        }
    };
    let fwd = net.fwd_stops_of(stops, path, rules, net.line_picks(l));
    check_run(0, &fwd, path, &mut out);
    if !net.line_runs_once(l) {
        if let Some((rs, bp)) = net.back_run(l) {
            check_run(1, &rs, &bp, &mut out);
        }
    }
    out
}
