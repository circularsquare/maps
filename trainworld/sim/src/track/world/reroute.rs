use super::*;
use crate::track::ends::{EndFrame, LaidEnds};

impl TrackWorld {
    pub(crate) fn apply_and_derive(&mut self, op: Op) -> Result<(Op, super::net::Touch, super::net::Derived), Vec<Issue>> {
        self.apply_and_derive_with(op, true, true)
    }

    pub(crate) fn apply_and_derive_trial(&mut self, op: Op) -> Result<(Op, super::net::Touch, super::net::Derived), Vec<Issue>> {
        self.apply_and_derive_with(op, false, false)
    }

    pub(super) fn apply_and_derive_with(&mut self, op: Op, check_back_watch: bool, note: bool) -> Result<(Op, super::net::Touch, super::net::Derived), Vec<Issue>> {
        let inv = match self.apply_raw(op) {
            Ok(i) => i,
            Err(e) => {
                let t = self.net.take_touch();
                if note { self.note_lines(&t, &Default::default()); }
                return Err(vec![e]);
            }
        };
        let t = self.net.take_touch();
        let der = if check_back_watch { self.net.derive(&t) } else { self.net.derive_trial(&t) };
        if note { self.note_lines_with(&t, &der, check_back_watch); }
        Ok((inv, t, der))
    }

    /// `apply_and_derive`, and where `rerouted`, re-derives only affected rail lines in one pass (T-5417).
    /// Load-time callers (`loops.rs`, `passing.rs`) do not auto-mend pre-existing broken lines.
    pub(crate) fn apply_rerouted(&mut self, op: Op, rerouted: bool) -> Result<(Op, super::net::Touch, super::net::Derived), Vec<Issue>> {
        let (inv, t, der, _, _) = self.apply_rerouted_inner(op, rerouted, false, false, false, None)?;
        Ok((inv, t, der))
    }

    pub(super) fn apply_rerouted_inner(&mut self, op: Op, rerouted: bool, trial: bool, manual_xo: bool, allow_mend: bool, pre_info: Option<impact::OpInfo>) -> Result<(Op, super::net::Touch, super::net::Derived, Vec<Issue>, Vec<LineImpact>), Vec<Issue>> {
        let watch = !trial || allow_mend;
        fn has_move_plan_op(op: &Op) -> bool {
            match op {
                Op::MovePlan(_) => true,
                Op::Batch(v) => v.iter().any(has_move_plan_op),
                _ => false,
            }
        }
        let mut spread_plan = rerouted.then(|| plan_spread_edits(&self.net, &op));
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
            let info = pre_info.unwrap_or_else(|| impact::op_info(&self.net, &op));
            (impact::Frozen::capture(&self.net, &info, manual_xo), info)
        });
        let (laid, outer) = rerouted.then(|| marked(&op)).map_or((None, [vec![], vec![]]), |(l, o)| (Some(l), o));
        let (mut inv, mut t, mut der) = self.apply_and_derive_with(op, watch, !trial)?;
        if let Some((frozen, _)) = pre.as_mut() {
            frozen.carry(&t.handed);
        }
        // T-5474 (R4): the ends of the track the edit laid (T-5724: as the code laying it marked them) are stored where
        // they meet the rails across, in the same edit; undo and redo put back the records as they were
        if let Some(laid) = laid {
            let ops = self.end_ops(&laid, EndFrame::Laid);
            if !ops.is_empty() {
                if let Ok((inv2, t2, der2)) = self.apply_and_derive_with(Op::Batch(ops), watch, !trial) {
                    merge_derived(&mut t, &mut der, t2, der2);
                    inv = Op::Batch(vec![inv2, inv]);
                }
            }
            if let Some(plan) = spread_plan.as_mut() {
                let (mut opened, branched, refused) = self.net.opened_spreads(&laid);
                if !branched.is_empty() && refused.is_empty() {
                    let mut by_owner = std::collections::BTreeMap::<u32, Vec<_>>::new();
                    for b in branched {
                        by_owner.entry(b.owner).or_default().push(b);
                    }
                    let mut branch_ops = vec![];
                    for (owner, mut entries) in by_owner {
                        // A station with a branched end is not also re-laid via `opened`; carry any sibling
                        // one-to-one pushed ends of that station through `carried_pushes` instead.
                        if let Some(extra_pieces) = opened.remove(&owner) {
                            let spreads = self.net.spread_all();
                            for &c in &laid.ends {
                                let (e, w) = (c >> 1, (c & 1) as usize);
                                if !extra_pieces.contains(&e) || !self.net.edge_ok(e) {
                                    continue;
                                }
                                let n = self.net.end_node(e, w as u32);
                                for slot in 0..self.net.edge_recs[e as usize].recs().len() {
                                    let Some((fe, fw, fslot)) = self.net.track_partner(e, w, slot) else { continue };
                                    let flen = self.net.edge_len[fe as usize];
                                    let fs = if fw == 0 { 0.0 } else { flen };
                                    let fkey = self.net.edge_recs[fe as usize].recs()[fslot].key;
                                    if spreads.on(fe).iter().any(|&i| spreads.pushes[i].0 == owner
                                        && spreads.pushes[i].1.key == fkey
                                        && super::net::push_at(&spreads.pushes[i].1, fs, flen).abs() > 1e-6)
                                    {
                                        entries.push(crate::track::ends::BranchedSpread {
                                            node: n,
                                            owner,
                                            from: (fe, fw, fslot),
                                            to: (e, w, slot),
                                        });
                                    }
                                }
                            }
                        }
                        let added = self.net.carried_pushes(owner, &entries, &laid.runs);
                        if !added.is_empty() {
                            let mut pushes = self.net.stored_spread(owner).to_vec();
                            pushes.extend(added);
                            branch_ops.push(Op::Spread { node: owner, pushes });
                        }
                    }
                    if !branch_ops.is_empty() {
                        if let Ok((inv2, t2, der2)) = self.apply_and_derive_with(Op::Batch(branch_ops), watch, !trial) {
                            merge_derived(&mut t, &mut der, t2, der2);
                            inv = Op::Batch(vec![inv2, inv]);
                        }
                    }
                }
                // Internal joints of a continuation are not meetings with existing track.
                for pieces in opened.values_mut() {
                    for run in &laid.runs {
                        if run.len() > 1 && run.iter().any(|e| pieces.contains(e)) { pieces.extend_from_slice(run); }
                    }
                }
                plan.opened = opened.into_iter().collect();
                plan.refused = refused;
            }
        }
        // T-5861 (R14, R15, R18, R22, R32): a station on track with no home piece (just placed, its track drawn back, or
        // pasted) takes one, once, and its lines' stops there are named on it, in the same edit; from then on no edit
        // turns it. Undo, redo and rollbacks (`!rerouted`, no `pre`) carry it in their ops.
        if let Some((frozen, _)) = pre.as_mut() {
            let (ops, homes) = super::remap::home_ops(&self.net, der.nodes.iter().copied());
            if !ops.is_empty() {
                if let Ok((inv2, t2, der2)) = self.apply_and_derive_with(Op::Batch(ops), watch, !trial) {
                    merge_derived(&mut t, &mut der, t2, der2);
                    inv = Op::Batch(vec![inv2, inv]);
                    frozen.carry(&homes);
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
            if let Ok((inv2, t2, der2)) = self.apply_and_derive_with(Op::Batch(ops), watch, !trial) {
                merge_derived(&mut t, &mut der, t2, der2);
                inv = Op::Batch(vec![inv2, inv]);
            }
        }
        // T-5170: compute and store station spreads ONLY on forward edits (`rerouted`) when platforms were placed or
        // edited (or track count changed on a piece already carrying a spread). Undo, redo, and rollbacks (`!rerouted`)
        // restore exact stored spreads via recorded `Op::Spread` ops without recalculating.
        let spread_issues = match spread_plan {
            Some(plan) => self.apply_spread_updates(plan, &followed_stations, true, !trial, &mut inv, &mut t, &mut der),
            None => vec![],
        };
        // T-4033: a line's entries on a piece whose tracks were laid again (single doubled, a double made single, the
        // running side flipped) take the track that now runs their way, in the same edit
        let ops = if rerouted { self.rekey_ops(&der) } else { vec![] };
        if !ops.is_empty() {
            if let Ok((inv2, t2, der2)) = self.apply_and_derive_with(Op::Batch(ops), watch, !trial) {
                merge_derived(&mut t, &mut der, t2, der2);
                inv = Op::Batch(vec![inv2, inv]);
            }
        }
        // T-5417: single affected-line pass (identical in trials and real edits), leaving unrelated valid lines frozen.
        let mut rows = vec![];
        if let Some((frozen, info)) = pre {
            let cx = crate::track::complexes::ComplexesOnce::new();
            let (affected, pool) = self.affected_lines(&info, &t, &der, &frozen, manual_xo, allow_mend, &cx);
            let (ops, mut pass_rows) = self.rederive_ops(&affected, &frozen, &cx);
            if !ops.is_empty() {
                if let Ok((inv2, t2, der2)) = self.apply_and_derive_with(Op::Batch(ops), watch, !trial) {
                    merge_derived(&mut t, &mut der, t2, der2);
                    inv = Op::Batch(vec![inv2, inv]);
                }
            }
            let mut aff_ids: Vec<u32> = affected.iter().map(|x| x.0).collect();
            for (i, stations) in outer.iter().enumerate().filter(|(_, s)| !s.is_empty()) {
                let oops = self.outer_plat_ops(stations, i == 1);
                if !oops.is_empty() {
                    aff_ids.extend(oops.iter().filter_map(|o| match *o { Op::Line { id, .. } => Some(id), _ => None }));
                    if let Ok((inv2, t2, der2)) = self.apply_and_derive_with(Op::Batch(oops), watch, !trial) {
                        merge_derived(&mut t, &mut der, t2, der2);
                        inv = Op::Batch(vec![inv2, inv]);
                    }
                }
            }
            aff_ids.sort_unstable();
            aff_ids.dedup();
            let vops = self.via_ops(&aff_ids);
            if !vops.is_empty() {
                if let Ok((inv2, t2, der2)) = self.apply_and_derive_with(Op::Batch(vops), watch, !trial) {
                    merge_derived(&mut t, &mut der, t2, der2);
                    inv = Op::Batch(vec![inv2, inv]);
                }
            }
            self.diff_impact(&pool, &frozen, &mut pass_rows);
            rows = pass_rows;
        }
        // D5 (T-6119): close any exact-stop opening on a touched corridor that no live line needs anymore.
        if rerouted {
            self.close_ops(watch, !trial, &mut inv, &mut t, &mut der);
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
            let Some(mut d) = net.line_data(l) else { continue };
            let new: Vec<PathEntry> = d.path.iter().map(|&p| net.rekeyed(p).unwrap_or(p)).collect();
            let fwd_changed = new != d.path;
            if fwd_changed {
                d.path = new;
            }
            let mut back_changed = false;
            if let Some(b) = &mut d.back {
                let bnew: Vec<PathEntry> = b.path.iter().map(|&p| net.rekeyed(p).unwrap_or(p)).collect();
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

    /// T-4929: ops setting each of `lines`' waypoints to the hops its path passes them in (`Network::vias_now`): only
    /// those whose track is gone are dropped, preserving any kept `line_back`.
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
            d.vias = now;
            ops.push(Op::Line { id: l, data: Some(d) });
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
    /// T-5474, T-6080: `Op::Edge`s storing the ends (`Network::end_eases`) and lay-time copied ways
    /// (`Network::carried_ways`) of `laid`, each piece otherwise as it is.
    pub(crate) fn end_ops(&self, laid: &LaidEnds, frame: EndFrame) -> Vec<Op> {
        let net = &self.net;
        let mut by_edge: Vec<(u32, EdgeData)> = vec![];
        let get = |by_edge: &mut Vec<(u32, EdgeData)>, e: u32| -> Option<usize> {
            if let Some(k) = by_edge.iter().position(|x| x.0 == e) {
                return Some(k);
            }
            let d = net.edge_data(e)?;
            by_edge.push((e, d));
            Some(by_edge.len() - 1)
        };
        for (e, recs) in net.end_eases(laid, frame) {
            if let Some(k) = get(&mut by_edge, e) {
                by_edge[k].1.tracks.set_eases(recs);
            }
        }
        for run in &laid.runs {
            let carried = net.carried_ways(run);
            if !carried.iter().any(|&w| w != 0) {
                continue;
            }
            for &e in run {
                if !net.edge_ok(e) {
                    continue;
                }
                let cur = net.edge_recs[e as usize].ways(net.right_hand);
                let recs = net.edge_recs[e as usize].recs();
                let changes = carried.iter().enumerate().any(|(s, &w)| w != 0 && s < recs.len() && !recs[s].set && cur[s] != w);
                if !changes {
                    continue;
                }
                if let Some(k) = get(&mut by_edge, e) {
                    let rs = by_edge[k].1.tracks.recs_mut();
                    for (s, r) in rs.iter_mut().enumerate() {
                        // Clear partners so `Tracks::repair` re-pairs bracket-style for the copied ways (T-6108).
                        r.partner = None;
                        if !r.set && carried.get(s).copied().unwrap_or(0) != 0 {
                            r.way = carried[s];
                        }
                    }
                }
            }
        }
        by_edge.into_iter().map(|(id, data)| Op::Edge { id, data: Some(data) }).collect()
    }

    /// D5 (T-6119): clear exact-stop `opened` bits on any corridor touched by `inv` where no pinned exact stop needs
    /// them, apply that batch, check `path_runs` for each previously-running rail run that touched a cleared bit, and
    /// re-open the corridor bits under any run that stops running (covering riders while letting stub turns and shunts
    /// close), both batches recorded in `inv`.
    fn close_ops(&mut self, watch: bool, note: bool, inv: &mut Op, t: &mut super::net::Touch, der: &mut super::net::Derived) {
        use std::collections::{BTreeMap, HashMap, HashSet};
        use crate::track::compile::{WAY_AB, WAY_BA};
        use super::net::{Pin, PlatformAt, path_dir, path_edge, path_key};

        let mut cands: Vec<u32> = vec![];
        let mut nodes: Vec<u32> = vec![];
        fn walk(op: &Op, net: &super::net::Network, cands: &mut Vec<u32>, nodes: &mut Vec<u32>) {
            match op {
                Op::Line { data: Some(d), .. } => {
                    for &pe in &d.path {
                        cands.push(path_edge(pe));
                    }
                    if let Some(b) = &d.back {
                        for &pe in &b.path {
                            cands.push(path_edge(pe));
                        }
                    }
                    for run in &d.runs {
                        for st in run {
                            if st.pin == Pin::Pinned {
                                if let Some(place) = st.place {
                                    if let Some((e, _, _)) = net.place_track(st.node, st.side, place) {
                                        cands.push(e);
                                    }
                                }
                                nodes.push(st.node);
                            }
                        }
                    }
                }
                Op::Edge { id, data } => {
                    cands.push(*id);
                    if let Some(d) = data {
                        nodes.push(d.a);
                        nodes.push(d.b);
                    }
                    if net.edge_ok(*id) {
                        nodes.push(net.edge_a[*id as usize]);
                        nodes.push(net.edge_b[*id as usize]);
                    }
                }
                Op::Station { node, data } => {
                    nodes.push(*node);
                    if let Some(d) = data {
                        for at in d.at.iter() {
                            let PlatformAt::On { piece, .. } = *at;
                            cands.push(piece);
                        }
                    }
                }
                Op::Batch(v) => v.iter().for_each(|o| walk(o, net, cands, nodes)),
                _ => {}
            }
        }
        walk(inv, &self.net, &mut cands, &mut nodes);
        nodes.sort_unstable();
        nodes.dedup();
        for n in nodes {
            if !self.net.node_ok(n) {
                continue;
            }
            for &c in self.net.node_ports[n as usize].ends() {
                let e = c >> 1;
                if self.net.edge_ok(e) && self.net.edge_tracks[e as usize] >= 2 {
                    cands.push(e);
                }
            }
            if let Some((e, _)) = self.net.anchor_of(n) {
                if self.net.edge_ok(e) && self.net.edge_tracks[e as usize] >= 2 {
                    cands.push(e);
                }
            }
        }
        cands.sort_unstable();
        cands.dedup();
        cands.retain(|&e| {
            self.net.edge_ok(e)
                && self.net.edge_tracks[e as usize] >= 2
                && self.net.edge_recs[e as usize].recs().iter().any(|r| r.opened != 0)
        });
        if cands.is_empty() {
            return;
        }
        let mut visited: HashSet<(u32, u8)> = HashSet::new();
        let mut corridors: Vec<Vec<(u32, u8, bool)>> = vec![];
        let mut want: HashSet<(u32, u8, u8)> = HashSet::new();
        for e in cands {
            for (slot, rec) in self.net.edge_recs[e as usize].recs().iter().enumerate() {
                if rec.opened == 0 || !visited.insert((e, slot as u8)) {
                    continue;
                }
                let trace = self.net.corridor_trace(e, slot as u8);
                for &(p, s, _) in &trace {
                    visited.insert((p, s));
                    let r = self.net.edge_recs[p as usize].recs()[s as usize];
                    for bit in [WAY_AB, WAY_BA] {
                        if r.opened & bit != 0 {
                            want.insert((p, r.key, bit));
                        }
                    }
                }
                corridors.push(trace);
            }
        }
        let (pinned, runs) = self.net.used_openings(&want);
        let mut by_edge: BTreeMap<u32, super::net::EdgeData> = BTreeMap::new();
        let mut cleared_corridors: Vec<Vec<(u32, u8, u8)>> = vec![];
        let mut cleared_by_entry: HashMap<(u32, u8, u8), usize> = HashMap::new();
        for trace in corridors {
            for ref_bit in [WAY_AB, WAY_BA] {
                let bit_for = |fwd: bool| if fwd { ref_bit } else { (WAY_AB | WAY_BA) ^ ref_bit };
                let has_open = trace.iter().any(|&(p, s, fwd)| self.net.edge_recs[p as usize].recs()[s as usize].opened & bit_for(fwd) != 0);
                if !has_open {
                    continue;
                }
                let any_pinned = trace.iter().any(|&(p, s, fwd)| {
                    let key = self.net.edge_recs[p as usize].recs()[s as usize].key;
                    pinned.contains(&(p, key, bit_for(fwd)))
                });
                if any_pinned {
                    continue;
                }
                let cid = cleared_corridors.len();
                let mut entries = vec![];
                for &(p, s, fwd) in &trace {
                    let bit_p = bit_for(fwd);
                    let rec = self.net.edge_recs[p as usize].recs()[s as usize];
                    if rec.opened & bit_p == 0 {
                        continue;
                    }
                    let ed = by_edge.entry(p).or_insert_with(|| self.net.edge_data(p).unwrap());
                    ed.tracks.recs_mut()[s as usize].opened &= !bit_p;
                    entries.push((p, s, bit_p));
                    cleared_by_entry.insert((p, rec.key, bit_p), cid);
                }
                cleared_corridors.push(entries);
            }
        }
        if by_edge.is_empty() {
            return;
        }
        let cops: Vec<Op> = by_edge.into_iter().map(|(id, data)| Op::Edge { id, data: Some(data) }).collect();
        let Ok((inv2, t2, der2)) = self.apply_and_derive_with(Op::Batch(cops), watch, note) else { return };
        let changed_edges: HashSet<u32> = der2.edges.iter().copied().collect();
        merge_derived(t, der, t2, der2);
        *inv = Op::Batch(vec![inv2, std::mem::replace(inv, Op::Batch(vec![]))]);

        let entry_of = |pe: PathEntry| (path_edge(pe), path_key(pe), if path_dir(pe) == 0 { WAY_AB } else { WAY_BA });
        let mut reopen = vec![false; cleared_corridors.len()];
        for (l, is_back) in runs {
            let path: &[PathEntry] = if is_back {
                let Some(b) = self.net.line_back.get(l as usize).and_then(|b| b.as_ref()) else { continue };
                &b.path
            } else {
                self.net.line_path(l)
            };
            if !path.iter().any(|&pe| changed_edges.contains(&path_edge(pe))) {
                continue;
            }
            if !self.net.path_runs(path) {
                let mut hit = false;
                for &pe in path {
                    if let Some(&cid) = cleared_by_entry.get(&entry_of(pe)) {
                        reopen[cid] = true;
                        hit = true;
                    }
                }
                if !hit {
                    // Failed on a piece whose derived state changed with the clear (e.g. a linked single): err on keeping.
                    reopen.fill(true);
                }
            }
        }
        let mut reopen_by_edge: BTreeMap<u32, super::net::EdgeData> = BTreeMap::new();
        for (cid, &need) in reopen.iter().enumerate() {
            if !need {
                continue;
            }
            for &(p, s, bit_p) in &cleared_corridors[cid] {
                let ed = reopen_by_edge.entry(p).or_insert_with(|| self.net.edge_data(p).unwrap());
                ed.tracks.recs_mut()[s as usize].opened |= bit_p;
            }
        }
        if !reopen_by_edge.is_empty() {
            let rops: Vec<Op> = reopen_by_edge.into_iter().map(|(id, data)| Op::Edge { id, data: Some(data) }).collect();
            if let Ok((inv2, t2, der2)) = self.apply_and_derive_with(Op::Batch(rops), watch, note) {
                merge_derived(t, der, t2, der2);
                *inv = Op::Batch(vec![inv2, std::mem::replace(inv, Op::Batch(vec![]))]);
            }
        }
    }
}

/// T-5724, T-5871: what `op` marks laid (`Op::Laid`) and outer-platform stations (`Op::Outer`, by `through`), put together.
pub(super) fn marked(op: &Op) -> (LaidEnds, [Vec<u32>; 2]) {
    fn walk(op: &Op, laid: &mut LaidEnds, outer: &mut [Vec<u32>; 2]) {
        match op {
            Op::Laid(l) => { laid.ends.extend(&l.ends); laid.joints.extend(&l.joints); laid.runs.extend(l.runs.iter().cloned()); }
            Op::Outer { stations, through } => outer[usize::from(*through)].extend(stations),
            Op::Batch(v) => v.iter().for_each(|o| walk(o, laid, outer)),
            _ => {}
        }
    }
    let (mut laid, mut outer) = (LaidEnds::default(), [vec![], vec![]]);
    walk(op, &mut laid, &mut outer);
    outer.iter_mut().for_each(|v| { v.sort_unstable(); v.dedup(); });
    (laid, outer)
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
    for (v, w) in [(&mut t.nodes, t2.nodes), (&mut t.edges, t2.edges), (&mut t.stations, t2.stations), (&mut t.lines, t2.lines), (&mut t.schedules, t2.schedules), (&mut t.weekend, t2.weekend), (&mut t.backs, t2.backs), (&mut t.spread_edges, t2.spread_edges), (&mut der.edges, der2.edges), (&mut der.nodes, der2.nodes), (&mut der.ways, der2.ways), (&mut der.moved, der2.moved), (&mut der.rails, der2.rails)] {
        v.extend(w);
        v.sort_unstable();
        v.dedup();
    }
    t.paths_changed |= t2.paths_changed;
    t.busways |= t2.busways;
    t.keeps.extend(t2.keeps);
    t.station_places.extend(t2.station_places);
    t.bus_routes.extend(t2.bus_routes);
    t.handed.extend(t2.handed);
    der.crossings.extend(der2.crossings);
}

pub(super) fn same_issue(a: &Issue, b: &Issue) -> bool {
    match (a, b) {
        (Issue::Crossing { e1, e2, overlap, .. }, Issue::Crossing { e1: f1, e2: f2, overlap: o2, .. }) => (e1, e2, overlap) == (f1, f2, o2),
        (Issue::GroundOverWater { edge, .. }, Issue::GroundOverWater { edge: f, .. }) => edge == f,
        _ => a == b,
    }
}
