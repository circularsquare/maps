use super::ops::Turned;
use super::*;
use crate::track::ends::LaidEnds;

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

    /// `apply_and_derive`, and where `rerouted`, re-derives only affected rail lines in one pass (T-5417).
    /// Load-time callers (`loops.rs`, `passing.rs`) do not auto-mend pre-existing broken lines.
    pub(crate) fn apply_rerouted(&mut self, op: Op, rerouted: bool) -> Result<(Op, super::net::Touch, super::net::Derived), Vec<Issue>> {
        let (inv, t, der, _, _) = self.apply_rerouted_inner(op, rerouted, false, false, false)?;
        Ok((inv, t, der))
    }

    pub(super) fn apply_rerouted_checked(&mut self, op: Op, rerouted: bool, manual_xo: bool) -> Result<(Op, super::net::Touch, super::net::Derived, Vec<Issue>, Vec<LineImpact>), Vec<Issue>> {
        self.apply_rerouted_inner(op, rerouted, false, manual_xo, true)
    }

    pub(super) fn apply_rerouted_trial(&mut self, op: Op, rerouted: bool, manual_xo: bool, mend: bool) -> Result<(Op, super::net::Touch, super::net::Derived, Vec<Issue>, Vec<LineImpact>), Vec<Issue>> {
        self.apply_rerouted_inner(op, rerouted, true, manual_xo, mend)
    }

    fn apply_rerouted_inner(&mut self, op: Op, rerouted: bool, trial: bool, manual_xo: bool, allow_mend: bool) -> Result<(Op, super::net::Touch, super::net::Derived, Vec<Issue>, Vec<LineImpact>), Vec<Issue>> {
        let watch = !trial || allow_mend;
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
        let mut pre = rerouted.then(|| {
            let info = impact::op_info(&self.net, &op);
            (impact::Frozen::capture(&self.net, &info, manual_xo), info)
        });
        let sent = rerouted.then(|| op.clone());
        let cuts = if rerouted { super::join::cut_nodes(&op) } else { vec![] };
        let (mut inv, mut t, mut der) = self.apply_and_derive_with(op, watch)?;
        // T-5474 (R4): the ends of the track the edit laid are stored where they meet the rails across, in the same edit;
        // undo and redo put back the records as they were
        if let Some(laid) = sent.map(|op| laid_by(&op, &inv)) {
            let ops = self.end_ops(&laid);
            if !ops.is_empty() {
                if let Ok((inv2, t2, der2)) = self.apply_and_derive_with(Op::Batch(ops), watch) {
                    merge_derived(&mut t, &mut der, t2, der2);
                    inv = Op::Batch(vec![inv2, inv]);
                }
            }
        }
        // T-5655 (R22, R15): a station the edit turned round (its track swung across due north-south) keeps its platforms
        // and the stops there on their tracks: what is stored by its axis turns with it, in the same edit. Undo, redo and
        // rollbacks (`!rerouted`, no `pre`) carry it in their ops, so turning it there as well would turn it twice.
        if let Some((frozen, _)) = pre.as_mut() {
            let turned: Vec<Turned> = der.turned.iter().map(|&n| Turned::new(&self.net, n)).collect();
            let ops = super::ops::turned_ops(&self.net, &turned);
            if !ops.is_empty() {
                if let Ok((inv2, t2, der2)) = self.apply_and_derive_with(Op::Batch(ops), watch) {
                    merge_derived(&mut t, &mut der, t2, der2);
                    inv = Op::Batch(vec![inv2, inv]);
                    frozen.turn(&turned);
                }
            }
        }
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
            if let Ok((inv2, t2, der2)) = self.apply_and_derive_with(Op::Batch(ops), watch) {
                merge_derived(&mut t, &mut der, t2, der2);
                inv = Op::Batch(vec![inv2, inv]);
            }
        }
        // the joints left joinable under a platform join in the same edit, each applied before the next is looked for
        // so joins on one piece, or on pieces an earlier join took in, compose; before spreads, which see the joined piece
        if rerouted {
            self.read_pre_join();
        }
        while let Some(ops) = rerouted.then(|| self.platform_join(&t, &der, &cuts)).flatten() {
            let Ok((inv2, t2, der2)) = self.apply_and_derive_with(Op::Batch(ops), watch) else { break };
            merge_derived(&mut t, &mut der, t2, der2);
            inv = Op::Batch(vec![inv2, inv]);
        }
        // T-5170: compute and store station spreads ONLY on forward edits (`rerouted`) when platforms were placed or
        // edited (or track count changed on a piece already carrying a spread). Undo, redo, and rollbacks (`!rerouted`)
        // restore exact stored spreads via recorded `Op::Spread` ops without recalculating.
        let spread_issues = match spread_plan {
            Some(plan) => self.apply_spread_updates(plan, &followed_stations, true, &mut inv, &mut t, &mut der),
            None => vec![],
        };
        if rerouted {
            self.read_after_spreads();
        }
        // T-4033: a line's entries on a piece whose tracks were laid again (single doubled, a double made single, the
        // running side flipped) take the track that now runs their way, in the same edit
        let ops = if rerouted { self.rekey_ops(&der) } else { vec![] };
        if !ops.is_empty() {
            if let Ok((inv2, t2, der2)) = self.apply_and_derive_with(Op::Batch(ops), watch) {
                merge_derived(&mut t, &mut der, t2, der2);
                inv = Op::Batch(vec![inv2, inv]);
            }
        }
        // T-5417: single affected-line pass (identical in trials and real edits), leaving unrelated valid lines frozen.
        let mut rows = vec![];
        if let Some((frozen, info)) = pre {
            let (affected, pool) = self.affected_lines(&info, &t, &der, &frozen, manual_xo, allow_mend);
            let (ops, mut pass_rows) = self.rederive_ops(&affected, &frozen);
            if !ops.is_empty() {
                if let Ok((inv2, t2, der2)) = self.apply_and_derive_with(Op::Batch(ops), watch) {
                    merge_derived(&mut t, &mut der, t2, der2);
                    inv = Op::Batch(vec![inv2, inv]);
                }
            }
            let aff_ids: Vec<u32> = affected.iter().map(|x| x.0).collect();
            let vops = self.via_ops(&aff_ids);
            if !vops.is_empty() {
                if let Ok((inv2, t2, der2)) = self.apply_and_derive_with(Op::Batch(vops), watch) {
                    merge_derived(&mut t, &mut der, t2, der2);
                    inv = Op::Batch(vec![inv2, inv]);
                }
            }
            self.diff_impact(&pool, &frozen, &mut pass_rows);
            rows = pass_rows;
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
        Ok((inv, t, der, spread_issues, rows))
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
        let mut sorted = edges.to_vec();
        sorted.sort_unstable();
        lines.extend(net.back_over(&sorted));
        lines.sort_unstable();
        lines.dedup();
        let mut ops = vec![];
        for l in lines.into_iter().filter(|&l| net.line_ok(l)) {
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

    /// T-4929: ops setting each of `lines`' waypoints to the hops its path passes them in (`Network::vias_now`): one the path
    /// no longer passes goes, preserving any kept `line_back`.
    fn via_ops(&self, lines: &[u32]) -> Vec<Op> {
        let net = &self.net;
        let mut ops = vec![];
        for &l in lines {
            if !net.line_ok(l) || net.line_vias(l).is_empty() {
                continue;
            }
            let now = net.vias_now(l);
            if now == net.line_vias(l) {
                continue;
            }
            let Some(mut d) = net.line_data(l) else { continue };
            let kept = net.line_back[l as usize].clone();
            d.vias = now;
            ops.push(Op::Line { id: l, data: Some(d) });
            if let Some(b) = kept {
                ops.push(Op::Back { id: l, back: Some(b) });
            }
        }
        ops
    }

    /// Problems on what an edit touched: its edges, their nodes and stations, their crossings,
    /// and lines it set. A line whose path runs over removed track is left broken, not refused
    /// (removing a station it stopped at with that track, T-859).
    pub(super) fn check(&self, t: &super::net::Touch, der: &super::net::Derived, op_lines: Option<&[u32]>) -> Vec<Issue> {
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
        // T-3889: no edit puts a train line on tram track, also a line it only carries (T-5417 leaves those unchecked above)
        let mut on: Vec<u32> = alive.iter().flat_map(|&e| self.net.lines_on_edge(e).iter().copied()).filter(|l| !lines.contains(l)).collect();
        on.sort_unstable();
        on.dedup();
        issues.extend(on.into_iter().filter_map(|l| self.net.check_line(l).err()).filter(|i| matches!(i, Issue::TramTrack { .. })));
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
    /// T-5474: `Op::Edge`s storing the ends of `laid` (`Network::end_eases`), each piece otherwise as it is.
    pub(crate) fn end_ops(&self, laid: &LaidEnds) -> Vec<Op> {
        let net = &self.net;
        net.end_eases(laid)
            .into_iter()
            .filter_map(|(e, recs)| {
                let mut data = net.edge_data(e)?;
                data.tracks.set_eases(recs);
                Some(Op::Edge { id: e, data: Some(data) })
            })
            .collect()
    }
}

/// The pieces `op` (applied, its inverse `inv`) lays: new ones, and live ones it rebuilds (ends, curve
/// or tracks). Records it sets itself are stored as given, and a piece it only reconnects, rejoins or turns one-way keeps
/// its rails. Each `Op::Edge` is judged against the piece as it was just before it (the records an earlier op of
/// the batch gave it, such as a split slicing its piece's onto both halves, are the piece's, not set by this one).
/// A piece that takes in pieces the edit laid (`Op::JoinSpread`, as a lengthened loop its newly doubled stretch) keeps
/// its records as given but for its ends that are now theirs, which are laid, and its ramps at the joints with them.
fn laid_by(op: &Op, inv: &Op) -> LaidEnds {
    fn rebuilt(old: Option<&super::net::EdgeData>, d: &super::net::EdgeData) -> bool {
        let Some(old) = old else { return d.tracks.eases().is_empty() };
        let (new, was) = (&d.tracks, &old.tracks);
        let given = new.eases() != was.eases() && !new.eases().is_empty();
        let laid_again = (d.a, d.b) != (old.a, old.b)
            || d.pis != old.pis
            || d.thru != old.thru
            || new.n() != was.n()
            || (0..new.recs().len()).any(|s| new.recs()[s].key != was.recs()[s].key || new.slot_off_m(s) != was.slot_off_m(s));
        laid_again && !given
    }
    // (`apply_raw`: an `Op::Edge`'s inverse is the piece as it was, first in a batch putting back pruned spreads; a
    // batch's is its ops' inverses in reverse)
    fn was(inv: &Op) -> Option<&super::net::EdgeData> {
        match inv {
            Op::Edge { data, .. } => data.as_ref(),
            Op::Batch(v) => v.first().and_then(was),
            _ => None,
        }
    }
    fn walk(op: &Op, inv: &Op, pieces: &mut Vec<u32>, laid: &mut LaidEnds) {
        match (op, inv) {
            (Op::Edge { id, data: Some(d) }, _) if rebuilt(was(inv), d) => pieces.push(*id),
            (Op::JoinSpread { target, parts }, _) => {
                // (`parts`: (piece, flip, its length, where it starts along `target`, keys), in `target`'s order)
                let total = parts.iter().map(|p| p.3 + p.2).fold(0.0, f64::max);
                let own = parts.iter().find(|p| p.0 == *target).map_or(0.0, |p| p.3);
                laid.joints.iter_mut().filter(|j| j.0 == *target).for_each(|j| j.1 += own);
                for &(_, _, len, at, _) in parts.iter().filter(|p| p.0 != *target && pieces.contains(&p.0)) {
                    let t = *target;
                    if at <= 1e-3 { laid.ends.push(t << 1) } else { laid.joints.push((t, at, 1)) }
                    if at + len >= total - 1e-3 { laid.ends.push(t << 1 | 1) } else { laid.joints.push((t, at + len, 0)) }
                }
            }
            (Op::Batch(v), Op::Batch(w)) if v.len() == w.len() => v.iter().zip(w.iter().rev()).for_each(|(o, i)| walk(o, i, pieces, laid)),
            _ => {}
        }
    }
    let (mut pieces, mut laid) = (vec![], LaidEnds::default());
    walk(op, inv, &mut pieces, &mut laid);
    laid.ends.extend(LaidEnds::of(&pieces).ends);
    laid.ends.sort_unstable();
    laid.ends.dedup();
    laid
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
    for (v, w) in [(&mut t.nodes, t2.nodes), (&mut t.edges, t2.edges), (&mut t.stations, t2.stations), (&mut t.lines, t2.lines), (&mut t.schedules, t2.schedules), (&mut t.weekend, t2.weekend), (&mut t.backs, t2.backs), (&mut t.spread_edges, t2.spread_edges), (&mut der.edges, der2.edges), (&mut der.nodes, der2.nodes), (&mut der.ways, der2.ways), (&mut der.moved, der2.moved), (&mut der.turned, der2.turned)] {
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
        (Issue::GroundOverWater { edge, .. }, Issue::GroundOverWater { edge: f, .. }) => edge == f,
        _ => a == b,
    }
}
