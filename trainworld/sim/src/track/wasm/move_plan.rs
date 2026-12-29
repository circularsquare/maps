//! WASM API for pending built-track and station moves (`MovePlan`, T-4864).

use super::*;
use crate::track::lateral::q64;
use crate::track::net::{face_plan, face_planned, MovePlan, PlatformAt};

impl TrackApi {
    /// Refuse an edit with multiple issues (e.g. from `TrackWorld::trial`), keeping `self.issues`
    /// populated for `issues()` / `issue_kinds()`.
    pub(super) fn refuse_all(&mut self, issues: Vec<Issue>) -> u32 {
        self.money_short = None;
        self.issues = issues;
        self.issues.len().max(1) as u32
    }

    /// Run `f` with `self.w` temporarily sketched to the current `MovePlan` (and optionally held
    /// `face_plan` sides), then unsketch back to the live laid network. Zero overhead when empty.
    /// Returns the sketch error rather than silently falling back to the laid view.
    pub(super) fn try_with_planned_view<T>(
        &mut self,
        include_faces: bool,
        f: impl FnOnce(&mut Self) -> Result<T, Issue>,
    ) -> Result<T, Vec<Issue>> {
        let plan = self.w.net.move_plan.clone();
        let has_faces = include_faces
            && (0..self.w.net.node_count() as u32)
                .any(|n| self.w.net.node_ok(n) && self.w.net.station_built(n) && self.w.net.station_planned(n));
        if plan.is_empty() && !has_faces {
            return f(self).map_err(|i| vec![i]);
        }
        let ops = self.w.net.move_plan_ops(&plan, include_faces);
        if ops.is_empty() {
            return f(self).map_err(|i| vec![i]);
        }
        let inv = self.w.sketch_followed(Op::Batch(ops), include_faces)?;
        let out = f(self).map_err(|i| vec![i]);
        self.w.unsketch(inv);
        out
    }

    /// Extract updated `MovePlan` entries from a geometry `Op` produced inside `try_with_planned_view`.
    /// What stands partway along a non-rigid reshaped edge and is not directly slid by `op` (a station, a planned
    /// branch's joint) goes to where its pre-edit planned `(x, y)` projects onto the new polyline, so it stays
    /// visually where the player put it; a joint takes its branch along (`joints_follow`).
    pub(super) fn merge_op_into_plan(&mut self, op: &Op, rigid_edges: &[u32]) -> Result<MovePlan, Issue> {
        let off_items = self.w.net.move_plan.off_items(&self.w.net);
        let mut next = self.w.net.move_plan.clone();
        let mut touched_edges: Vec<u32> = vec![];
        let mut slid_anchors: BTreeSet<u32> = BTreeSet::new();
        let mut joints: BTreeSet<u32> = BTreeSet::new();
        fn collect(net: &Network, op: &Op, next: &mut MovePlan, touched_edges: &mut Vec<u32>, slid_anchors: &mut BTreeSet<u32>, joints: &mut BTreeSet<u32>) {
            match op {
                Op::Batch(v) => v.iter().for_each(|o| collect(net, o, next, touched_edges, slid_anchors, joints)),
                Op::Node { id, data: Some(nd) } => {
                    if net.blueprint_host(*id).is_some() {
                        joints.insert(*id);
                    } else if net.anchor_of(*id).is_none() {
                        next.nodes.insert(*id, (nd.x, nd.y, nd.level));
                    }
                }
                Op::Edge { id, data: Some(ed) } => {
                    next.shape(net, *id, &ed.pis, &ed.ramps, ed.kind);
                    if !touched_edges.contains(id) {
                        touched_edges.push(*id);
                    }
                }
                Op::Station { node, data: Some(sd) } => {
                    if let Some(mid) = sd.at.all().find_map(|p| match p {
                        PlatformAt::On { along: Where::Mid(m), .. } => Some(*m),
                        _ => None,
                    }) {
                        next.anchors.insert(*node, mid);
                        slid_anchors.insert(*node);
                    }
                }
                _ => {}
            }
        }
        collect(&self.w.net, op, &mut next, &mut touched_edges, &mut slid_anchors, &mut joints);

        let net = &self.w.net;
        let reshaped: Vec<u32> = touched_edges.iter().copied().filter(|e| !rigid_edges.contains(e)).collect();
        joints.extend(reshaped.iter().flat_map(|&e| net.joints_on(e)));
        // Each joint, its piece and chainage, and the way that piece runs there before the edit.
        let mut follow: Vec<(u32, u32, f64, f64)> = vec![];
        for j in joints {
            let Some((e, s)) = net.place_on_piece(j) else { continue };
            if rigid_edges.contains(&e) {
                next.nodes.remove(&j);
                next.anchors.insert(j, s);
            } else {
                follow.push((j, e, s, geom::pos_at(net.edge_pieces(e), s).2));
            }
        }
        if !follow.is_empty() || reshaped.iter().any(|&e| net.stops_cut_on(e).next().is_some()) {
            if let Ok(inv) = self.w.sketch(op.clone(), false) {
                let mut undo = vec![inv];
                let branches = self.joints_follow(follow, &mut next, &mut undo);
                let net = &self.w.net;
                // The sketch leaves a station's node and chainage as they were.
                let mut stations: Vec<(u32, u32, f64, f64, f64)> = vec![];
                for e in reshaped.into_iter().chain(branches.iter().flatten().copied()).collect::<BTreeSet<u32>>() {
                    for m in net.stops_cut_on(e).filter(|m| !slid_anchors.contains(m)) {
                        if let Some((_, old_mid)) = net.anchor_of(m) {
                            stations.push((m, e, net.node_x[m as usize], net.node_y[m as usize], old_mid));
                        }
                    }
                }
                for (m, e, ox, oy, old_mid) in stations {
                    let (s, _) = net.project(e, ox, oy);
                    let s = super::edits::clamp_anchor_on_piece(net, m, e, s, net.edge_len[e as usize]);
                    let s = (s * 1000.0).round() / 1000.0;
                    if (s - old_mid).abs() > 0.001 || next.anchors.contains_key(&m) {
                        next.anchors.insert(m, s);
                    }
                }
                for inv in undo.into_iter().rev() {
                    self.w.unsketch(inv);
                }
                branches?;
            }
        }
        next.remap_off_from(&self.w.net, &off_items);
        Ok(next)
    }

    /// Each joint (node, piece, chainage and the piece's way there before the edit) put on its piece as sketched, at
    /// the point nearest where it was and at its height, with its branch moved and turned as the piece did there and
    /// climbing to it. Writes both into `next`, keeps the sketch up to date for the joints after it (`undo`), and returns
    /// the branches reshaped. Err: also where a joint is on a ramp, once every joint has followed (`joints_onto_track`
    /// keeps them all).
    fn joints_follow(&mut self, joints: Vec<(u32, u32, f64, f64)>, next: &mut MovePlan, undo: &mut Vec<Op>) -> Result<Vec<u32>, Issue> {
        let (mut branches, mut on_ramp) = (vec![], Ok(()));
        let ends: BTreeSet<u32> = joints.iter().flat_map(|j| self.w.net.node_ports[j.0 as usize].ends()).map(|&c| c >> 1).collect();
        for (j, e, was, way) in joints {
            let net = &self.w.net;
            let (nx, ny) = (net.node_x[j as usize], net.node_y[j as usize]);
            let len = net.edge_len[e as usize];
            let near = net.project(e, nx, ny).0;
            let near = if len > 2.0 * CUT_ROOM { near.clamp(CUT_ROOM, len - CUT_ROOM) } else { near.clamp(0.0, len) };
            let s = if (near - was).abs() <= 0.001 { was } else { (near * 1000.0).round() / 1000.0 };
            on_ramp = on_ramp.and(Network::off_ramp(net.edge_vert(e), s, e));
            let (x, y, now) = geom::pos_at(net.edge_pieces(e), s);
            let (dx, dy, turn) = (quant(crate::track::frame::near_x(x, nx) - nx), quant(y - ny), geom::wrap(now - way));
            let (level, old) = (crate::track::cost::level_of(geom::height_at(net.edge_vert(e), s)), net.node_level[j as usize]);
            let still = dx == 0.0 && dy == 0.0 && turn.abs() < 1e-6 && level == old;
            if still && s == was && !next.anchors.contains_key(&j) && !next.nodes.contains_key(&j) {
                continue;
            }
            next.nodes.remove(&j);
            next.anchors.insert(j, s);
            if s != was {
                let mut d = net.edge_data(e).ok_or(Issue::NoSuchEdge { edge: e })?;
                let mut on = d.tracks.blueprint_nodes().to_vec();
                on.iter_mut().filter(|b| b.node == j).for_each(|b| b.s = q64(s));
                d.tracks.set_blueprint_nodes(on);
                if let Ok(inv) = self.w.sketch(Op::Edge { id: e, data: Some(d) }, false) {
                    undo.push(inv);
                }
            }
            if still {
                continue;
            }
            let (op, lines, _) = self.moved_by_inner(&[j], dx, dy, Some((way, now)), true)?;
            let net = &self.w.net;
            let mut ops = if let Op::Batch(v) = op { v } else { vec![op] };
            let mut laid = BTreeMap::new();
            if level != old {
                ops.extend(net.node_data(j).map(|d| Op::Node { id: j, data: Some(NodeData { x: quant(d.x + dx), y: quant(d.y + dy), level, ..d }) }));
                for (id, line, _, _, r) in lines {
                    let moved = ops.iter().find_map(|o| match o {
                        Op::Edge { id: f, data: Some(d) } if *f == id => Some(d.clone()),
                        _ => None,
                    });
                    let Some(mut d) = moved.or_else(|| net.edge_data(id)) else { continue };
                    let ends = [d.a, d.b].map(|n| if n == j { level } else { net.node_level[n as usize] });
                    let ramps = heights::between(line.from, &d.ramps, ends, net.fit_line(&line).len, r);
                    laid.insert(id, RampsLaid { old: heights::with_starts(line.from, &std::mem::replace(&mut d.ramps, ramps)), ..Default::default() });
                    ops.push(Op::Edge { id, data: Some(d) });
                }
            }
            for o in &ops {
                if let Op::Edge { id, data: Some(d) } = o {
                    next.shape(net, *id, &d.pis, &d.ramps, d.kind);
                    branches.push(*id);
                }
            }
            let before = if laid.is_empty() { BTreeSet::new() } else { super::bridges::too_close(net, &laid) };
            if let Ok(inv) = self.w.sketch(Op::Batch(ops), false) {
                undo.push(inv);
                for (e, d) in self.clear_laid_ramps(&laid, &before, undo) {
                    next.shape(&self.w.net, e, &d.pis, &d.ramps, d.kind);
                }
            }
        }
        // (a crossover's corners change with its track's even where neither of its joints moves)
        for x in ends {
            let Some(d) = self.crossover_on_host(x).filter(|d| next.edges.contains_key(&x) || self.w.net.edge_data(x).is_some_and(|was| was.pis != d.pis || was.ramps != d.ramps)) else { continue };
            next.shape(&self.w.net, x, &d.pis, &d.ramps, d.kind);
            branches.push(x);
            if let Ok(inv) = self.w.sketch(Op::Edge { id: x, data: Some(d) }, false) {
                undo.push(inv);
            }
        }
        on_ramp.map(|()| branches)
    }

    /// Crossover `x` with the corners its track has between its two joints, as the network has both now: dragging its
    /// ends would bend it off that track. None for other track, and where its ends are not joints of one piece.
    pub(super) fn crossover_on_host(&self, x: u32) -> Option<EdgeData> {
        let net = &self.w.net;
        if !net.edge_ok(x) || !net.edge_recs[x as usize].is_crossover() {
            return None;
        }
        let on = |which: u32| net.blueprint_host(net.end_node(x, which)).map(|(e, _, b)| (e, b.chainage()));
        let ((e, a), (f, b)) = (on(0)?, on(1)?);
        if e != f {
            return None;
        }
        let mut line = net.stretch_plan(e, a.min(b), a.max(b)).ok()?;
        if a > b {
            line = line.flipped((b - a).abs());
        }
        let mut d = net.edge_data(x)?;
        d.pis = line.corners();
        d.ramps = line.ramps;
        d.tracks.rescale_eases(net.edge_len[x as usize], (b - a).abs());
        Some(d)
    }

    /// Whether reshaping `id` should enter `MovePlan` (built edge or already touched by `MovePlan`).
    pub(super) fn edge_uses_move_plan(&self, id: u32) -> bool {
        let net = &self.w.net;
        net.edge_ok(id) && (net.edge_built[id as usize] || net.move_plan.touches_edge(net, id))
    }

    /// Whether moving `nodes` should enter `MovePlan`.
    pub(super) fn nodes_use_move_plan(&self, nodes: &[u32]) -> bool {
        let net = &self.w.net;
        nodes.iter().any(|&n| {
            net.node_ok(n)
                && (net.built_ports(n) > 0
                    || (net.platform_len(n) > 0 && net.station_built(n))
                    || net.move_plan.touches_node(net, n))
        })
    }

    /// Reshape a built or planned edge into `MovePlan`, validated against the planned view.
    pub(super) fn set_edge_pis_plan(&mut self, id: u32, pis: &[f64]) -> u32 {
        let built = self.try_with_planned_view(true, |this| {
            let r = this.reshaped_inner(id, pis, true)?;
            match &r.op {
                Op::Batch(v) if v.is_empty() => Ok(None),
                op => this.merge_op_into_plan(op, &[]).map(Some),
            }
        });
        let next = match built {
            Ok(Some(p)) => p,
            Ok(None) => return self.noop(),
            Err(i) => return self.refuse_all(i),
        };
        let trial_ops = self.w.net.move_plan_ops(&next, true);
        if let Err(issues) = self.w.trial(Op::Batch(trial_ops)) {
            return self.refuse_all(issues);
        }
        self.run(Op::MovePlan(next))
    }

    /// Preview reshaping a built or planned edge into `MovePlan`.
    pub(super) fn preview_edge_plan(&mut self, id: u32, pis: &[f64]) -> Vec<f64> {
        self.preview_speeds.clear();
        self.preview_lanes.clear();
        self.preview_member = false;
        self.preview_marks.clear();
        self.preview_ramps.clear();
        self.preview_corners.clear();
        let _ramps = self.w.net.edge_ok(id).then(|| geom::ramps_scope(self.w.net.edge_ramps(id)));
        let built = self.try_with_planned_view(true, |this| {
            let r = this.reshaped_inner(id, pis, true)?;
            let next = match &r.op {
                Op::Batch(v) if v.is_empty() => this.w.net.move_plan.clone(),
                op => this.merge_op_into_plan(op, &[])?,
            };
            Ok((r, next))
        });
        let (r, next) = match built {
            Ok(v) => v,
            Err(i) => {
                self.refuse_all(i);
                return vec![0.0; 5];
            }
        };
        let trial_ops = self.w.net.move_plan_ops(&next, true);
        let pieces: Vec<u32> = r.before.into_iter().chain([id]).chain(r.after).collect();
        let (t, drawn) = self.trial_drawn(Op::Batch(trial_ops), |_| (), |net| draw::preview_reshaped(net, &pieces, id, &r.line));
        let (drawn, corners) = drawn.unzip();
        self.preview_corners = corners.unwrap_or_default();
        let mut out = self.preview_out(t.map(|v| v.0), &r.line.v, self.w.net.fit_line(&r.line), r.tracks, r.kind);
        self.put_drawn(&mut out, 5 + 4 * r.line.v.len(), drawn);
        out
    }

    /// Move built or planned nodes / slide a built anchor station into `MovePlan`.
    pub(super) fn move_nodes_plan(&mut self, nodes: &[u32], dx: f64, dy: f64, single_to: Option<(u32, f64, f64)>) -> u32 {
        // Trackless built stations (ferry ports, BRT stations) stay excluded.
        for &n in nodes {
            if self.w.net.node_ok(n) && self.w.net.trackless(n) && self.w.net.station_built(n) {
                return self.refuse(Issue::NodeInUse { node: n });
            }
        }
        let built = self.try_with_planned_view(true, |this| {
            let (dx, dy) = if let Some((node, x, y)) = single_to {
                let Some(nd) = this.w.net.node_data(node) else {
                    return Err(Issue::NoSuchNode { node });
                };
                (quant(x) - nd.x, quant(y) - nd.y)
            } else {
                (dx, dy)
            };
            let (op, _, rigid) = this.moved_by_inner(nodes, dx, dy, None, true)?;
            match &op {
                Op::Batch(v) if v.is_empty() => Ok(None),
                op => this.merge_op_into_plan(op, &rigid).map(Some),
            }
        });
        let next = match built {
            Ok(Some(p)) => p,
            Ok(None) => return self.noop(),
            Err(i) => return self.refuse_all(i),
        };
        let trial_ops = self.w.net.move_plan_ops(&next, true);
        if let Err(issues) = self.w.trial(Op::Batch(trial_ops)) {
            return self.refuse_all(issues);
        }
        self.run(Op::MovePlan(next))
    }

    /// Preview moving built or planned nodes / sliding a built anchor station into `MovePlan`.
    pub(super) fn preview_move_nodes_plan(&mut self, nodes: &[u32], dx: f64, dy: f64, single_to: Option<(u32, f64, f64)>) -> Vec<f64> {
        self.preview_speeds.clear();
        self.preview_lanes.clear();
        self.preview_member = false;
        self.preview_marks.clear();
        for &n in nodes {
            if self.w.net.node_ok(n) && self.w.net.trackless(n) && self.w.net.station_built(n) {
                self.refuse(Issue::NodeInUse { node: n });
                return vec![0.0; 3];
            }
        }
        let built = self.try_with_planned_view(true, |this| {
            let (dx, dy) = if let Some((node, x, y)) = single_to {
                let Some(nd) = this.w.net.node_data(node) else {
                    return Err(Issue::NoSuchNode { node });
                };
                (quant(x) - nd.x, quant(y) - nd.y)
            } else {
                (dx, dy)
            };
            let (op, shapes, rigid) = this.moved_by_inner(nodes, dx, dy, None, true)?;
            let next = match &op {
                Op::Batch(v) if v.is_empty() => this.w.net.move_plan.clone(),
                op => this.merge_op_into_plan(op, &rigid)?,
            };
            Ok((shapes, next))
        });
        let (shapes, next) = match built {
            Ok(v) => v,
            Err(i) => {
                self.refuse_all(i);
                return vec![0.0; 3];
            }
        };
        let trial_ops = self.w.net.move_plan_ops(&next, true);
        self.preview_moved(Op::Batch(trial_ops), shapes)
    }

    /// Insert a PI into a built edge that is already in `MovePlan` (instead of splitting the laid
    /// edge, avoiding topology drift between laid and planned states).
    pub(super) fn add_point_move_plan(&mut self, id: u32, x: f64, y: f64) -> u32 {
        let flat = self.try_with_planned_view(true, |this| {
            let net = &this.w.net;
            let Some(mut d) = net.edge_data(id) else {
                return Err(Issue::NoSuchEdge { edge: id });
            };
            let len = net.edge_len[id as usize];
            let s = net.project(id, x, y).0;
            if s <= SPLIT_ROOM || s >= len - SPLIT_ROOM {
                return Err(Issue::SplitPoint { edge: id, what: Placing::Point });
            }
            let (px, py, _) = geom::pos_at(net.edge_pieces(id), s);
            let f = net.fit_shape(&vertices_of(net, &d, &[]));
            let idx = (0..f.vert_s.len().saturating_sub(1))
                .find(|&k| s >= f.vert_s[k] && s <= f.vert_s[k + 1])
                .unwrap_or(d.pis.len());
            d.pis.insert(idx.min(d.pis.len()), Corner::new(quant(px), quant(py), 0.0));
            Ok(d.pis.iter().flat_map(|p| [p.x, p.y, p.radius]).collect::<Vec<_>>())
        });
        match flat {
            Ok(pis) => self.set_edge_pis_plan(id, &pis),
            Err(i) => self.refuse_all(i),
        }
    }

    /// Build the `Op`s to construct the specified `MovePlan` groups (or all active groups when
    /// `only_roots` is `None`), returning `(ops, remaining_plan)`. When `include_group_faces` is
    /// true, also lays any held `face_plan` sides (T-4829) on built stations touched by those
    /// groups (and their joined stop nodes), so `construct_move_group` and `move_plan_group_cost`
    /// build and price the exact same batch.
    pub(super) fn move_plan_construct_ops(&self, only_roots: Option<&[u32]>, include_off: bool, include_group_faces: bool) -> (Vec<Op>, MovePlan) {
        let net = &self.w.net;
        if net.move_plan.is_empty() {
            return (vec![], MovePlan::default());
        }
        let applying = net.move_plan.subset(net, only_roots, include_off);
        if applying.is_empty() {
            return (vec![], net.move_plan.clone());
        }
        let roots: Vec<u32> = applying.groups(net).into_iter().map(|g| g.root).collect();
        let remaining = net.move_plan.without_roots(net, &roots);
        let mut ops = net.move_plan_ops(&applying, false);
        if include_group_faces {
            let mut touched: Vec<u32> = Vec::new();
            for &n in applying.nodes.keys().chain(applying.anchors.keys()) {
                if net.station_built(n) {
                    touched.push(n);
                }
            }
            for &e in applying.edges.keys() {
                for m in net.stops_cut_on(e) {
                    if net.station_built(m) {
                        touched.push(m);
                    }
                }
            }
            for n in self.stop_nodes(&touched) {
                if !net.station_built(n) {
                    continue;
                }
                let mut updated = false;
                for op in &mut ops {
                    if let Op::Station { node, data: Some(sd) } = op {
                        if *node == n {
                            for p in sd.at.all_mut() {
                                let PlatformAt::On { face, .. } = p;
                                *face = face_planned(*face);
                            }
                            updated = true;
                            break;
                        }
                    }
                }
                if !updated {
                    if let Some(mut sd) = net.station_data(n) {
                        let has_plan = sd.at.all().any(|p| matches!(p, PlatformAt::On { face, .. } if face_plan(*face) != 0));
                        if has_plan {
                            for p in sd.at.all_mut() {
                                let PlatformAt::On { face, .. } = p;
                                *face = face_planned(*face);
                            }
                            ops.push(Op::Station { node: n, data: Some(sd) });
                        }
                    }
                }
            }
        }
        ops.push(Op::MovePlan(remaining.clone()));
        (ops, remaining)
    }

    /// A save from before T-7546 can hold a branch's joint that was dragged along by its own place, off its track. Put it
    /// on its piece as the plan lays that, with its branch.
    pub(super) fn joints_onto_track(&mut self) {
        let net = &self.w.net;
        let off: Vec<u32> = net.move_plan.nodes.keys().copied().filter(|&n| net.blueprint_host(n).is_some()).collect();
        if off.is_empty() {
            return;
        }
        let off_items = net.move_plan.off_items(net);
        let mut next = net.move_plan.clone();
        // Where a branch can't follow, its joint is on the track all the same.
        let _ = self.try_with_planned_view(false, |a| {
            let net = &a.w.net;
            let joints = off.iter().filter_map(|&j| {
                let (e, s) = net.place_on_piece(j)?;
                let near = net.project(e, net.node_x[j as usize], net.node_y[j as usize]).0;
                let way = geom::pos_at(net.edge_pieces(e), near).2;
                // The branch's own way there, looking as the piece runs: it may not lie along the piece either.
                let c = *net.node_ports[j as usize].ends().first()?;
                let (f, at) = (c >> 1, if c & 1 == 0 { 0.0 } else { net.edge_len[(c >> 1) as usize] });
                let off = geom::wrap(geom::pos_at(net.edge_pieces(f), at).2 - way);
                Some((j, e, s, way + if off.cos() < 0.0 { geom::wrap(off + std::f64::consts::PI) } else { off }))
            });
            let joints = joints.collect();
            let mut undo = vec![];
            let r = a.joints_follow(joints, &mut next, &mut undo);
            for inv in undo.into_iter().rev() {
                a.w.unsketch(inv);
            }
            r
        });
        next.nodes.retain(|n, _| !off.contains(n));
        next.remap_off_from(&self.w.net, &off_items);
        self.w.net.move_plan = next;
    }
}

#[wasm_bindgen]
impl TrackApi {
    /// Whether any built track or station has a pending geometry move (`MovePlan`).
    pub fn has_move_plan(&self) -> bool {
        !self.w.net.move_plan.is_empty()
    }

    /// Discard all pending geometry moves (`MovePlan`). Undoable. Returns 0 if cleared, 1 if empty.
    pub fn discard_move_plan(&mut self) -> u32 {
        if self.w.net.move_plan.is_empty() {
            return 1;
        }
        self.run(Op::MovePlan(MovePlan::default()))
    }

    /// Discard one connected move group by its `root` id. Undoable. Returns 0 if removed, 1 if not found.
    pub fn discard_move_group(&mut self, root: u32) -> u32 {
        let next = self.w.net.move_plan.without_group(&self.w.net, root);
        if next == self.w.net.move_plan {
            return 1;
        }
        self.run(Op::MovePlan(next))
    }

    /// Switch one connected move group off or on (excluded from Construct all and quotes when off).
    /// Undoable. Returns 0 if changed, 1 if not found or already in that state.
    pub fn set_move_plan_off(&mut self, root: u32, off: bool) -> u32 {
        let exists = self.w.net.move_plan.groups(&self.w.net).iter().any(|g| g.root == root);
        if !exists {
            return 1;
        }
        let mut next = self.w.net.move_plan.clone();
        let changed = if off { next.off.insert(root) } else { next.off.remove(&root) };
        if !changed {
            return 1;
        }
        self.run(Op::MovePlan(next))
    }

    pub(super) fn move_group_ops(&self, root: u32) -> (Vec<Op>, MovePlan) {
        self.move_plan_construct_ops(Some(&[root]), true, true)
    }

    /// Construct one connected move group by its `root` id (even if switched off), together with
    /// any held platform-face changes (`face_plan`) on built stations touched by the group.
    pub fn construct_move_group(&mut self, root: u32) -> u32 {
        let (ops, _) = self.move_group_ops(root);
        if ops.is_empty() {
            return self.refuse(Issue::NothingToConstruct);
        }
        self.commit(Op::Batch(ops), EditMode::charged())
    }

    /// Construct cost (US$M) of all active (non-`off`) pending move groups (excluding held
    /// `face_plan` spreads, which `blueprint_cost_items` already prices separately).
    pub fn move_plan_cost(&mut self) -> f64 {
        let (ops, _) = self.move_plan_construct_ops(None, false, false);
        if ops.is_empty() {
            return 0.0;
        }
        self.w.trial(Op::Batch(ops)).map_or(0.0, |r| r.charge)
    }

    /// Construct cost (US$M) of a single pending move group `root`, matching `construct_move_group`.
    pub fn move_plan_group_cost(&mut self, root: u32) -> f64 {
        self.pay_owed();
        let (ops, _) = self.move_group_ops(root);
        if ops.is_empty() {
            return 0.0;
        }
        self.batch_cost(Op::Batch(ops))
    }

    /// Summary of every pending move group for the Build tab Cost breakdown:
    /// `[group_count, then per group: root, off (1/0), cost US$M, node_count, edge_count, anchor_count,
    /// ...node_ids, ...edge_ids, ...anchor_ids]`.
    pub fn move_plan_groups(&mut self) -> Vec<f64> {
        let groups = self.w.net.move_plan.groups(&self.w.net);
        if groups.is_empty() {
            return vec![];
        }
        let mut out = vec![groups.len() as f64];
        for g in groups {
            let (ops, _) = self.move_plan_construct_ops(Some(&[g.root]), true, false);
            let cost = if ops.is_empty() { 0.0 } else { self.w.trial(Op::Batch(ops)).map_or(0.0, |r| r.charge) };
            out.extend([
                g.root as f64,
                g.off as u8 as f64,
                cost,
                g.nodes.len() as f64,
                g.edges.len() as f64,
                g.anchors.len() as f64,
            ]);
            out.extend(g.nodes.iter().map(|&n| n as f64));
            out.extend(g.edges.iter().map(|&e| e as f64));
            out.extend(g.anchors.iter().map(|&m| m as f64));
        }
        out
    }

    /// Planned geometry overlay for map rendering (M2):
    /// Empty when `MovePlan` is empty. Otherwise:
    /// `[group_count, edge_count, node_count, anchor_count,
    ///   per planned edge: id, group_root, off (1/0), tracks, kind, sample_count, ...samples (x, y, z),
    ///     ...km/h on each stretch between them (`edge_render_speeds`),
    ///   per planned node: id, group_root, off (1/0), x, y, level, heading, platform_len, slot_offs_count, ...slot_offs,
    ///   per planned anchor: id, group_root, off (1/0), piece, mid, x, y, level, heading, platform_len, slot_offs_count,
    ///     ...slot_offs, way_len, ...its platform way (`platform_way`'s layout),
    ///   rails_len, ...the rails (`rail_polylines`' layout) of every planned piece and every piece pushed by a station the
    ///     plan touches (`planned_spreads`)]`,
    /// all as the plan lays them, its stations' spreads included.
    pub fn move_plan_rows(&mut self) -> Vec<f64> {
        let groups = self.w.net.move_plan.groups(&self.w.net);
        if groups.is_empty() {
            return vec![];
        }
        let mut edge_group: BTreeMap<u32, (u32, bool)> = BTreeMap::new();
        let mut node_group: BTreeMap<u32, (u32, bool)> = BTreeMap::new();
        let mut anchor_group: BTreeMap<u32, (u32, bool)> = BTreeMap::new();
        for g in &groups {
            for &e in &g.edges {
                edge_group.insert(e, (g.root, g.off));
            }
            for &n in &g.nodes {
                node_group.insert(n, (g.root, g.off));
            }
            for &m in &g.anchors {
                anchor_group.insert(m, (g.root, g.off));
            }
        }
        // Include anchors standing on planned edges (e.g. shifted rigidly with both ends).
        for (&e, &(root, off)) in &edge_group {
            for m in self.w.net.stops_cut_on(e) {
                anchor_group.entry(m).or_insert((root, off));
            }
            for n in self.w.net.joints_on(e) {
                node_group.insert(n, (root, off));
            }
        }
        // A branch's joint is a plain node of the track to the map, not a station.
        let joints: Vec<u32> = anchor_group.keys().copied().filter(|&m| self.w.net.blueprint_host(m).is_some()).collect();
        node_group.extend(joints.into_iter().filter_map(|n| Some((n, anchor_group.remove(&n)?))));

        self.try_with_planned_view(true, |this| {
            let (ops, mut drawn) = planned_spreads(&this.w.net, edge_group.keys().copied(), anchor_group.keys().chain(node_group.keys()).copied(), false);
            drawn.extend(edge_group.keys().copied());
            // (the plan's spreads stored for these rows alone, so every reader of `spread_all` sees them; nothing between
            // here and the unsketch can return, so the live spreads always come back)
            let inv = if ops.is_empty() { None } else { this.w.sketch(Op::Batch(ops), false).ok() };
            let rows = |net: &Network| -> Vec<f64> {
                let mut out = vec![groups.len() as f64, 0.0, 0.0, 0.0];
                let (mut n_edges, mut n_nodes, mut n_anchors) = (0usize, 0usize, 0usize);
                for (&e, &(root, off)) in &edge_group {
                    if !net.edge_ok(e) {
                        continue;
                    }
                    n_edges += 1;
                    let ei = e as usize;
                    let mut pts = vec![];
                    render_samples(net.edge_pieces(e), net.edge_vert(e), &mut pts);
                    out.extend([
                        e as f64,
                        root as f64,
                        off as u8 as f64,
                        net.edge_tracks[ei] as f64,
                        net.edge_kind[ei] as u8 as f64,
                        (pts.len() / 3) as f64,
                    ]);
                    out.extend(pts);
                    out.extend(render_speeds(net.edge_pieces(e), net.edge_vert(e), net.v_cap(e), net.edge_ramp[ei] == 0).into_iter().map(f64::from));
                }
                for (&n, &(root, off)) in &node_group {
                    if !net.node_ok(n) {
                        continue;
                    }
                    n_nodes += 1;
                    let ni = n as usize;
                    let offs = net.station_slot_offs(n);
                    out.extend([
                        n as f64,
                        root as f64,
                        off as u8 as f64,
                        net.node_x[ni],
                        net.node_y[ni],
                        net.node_level[ni].levels(),
                        net.node_heading[ni],
                        net.platform_len(n) as f64,
                        offs.len() as f64,
                    ]);
                    out.extend(offs);
                }
                for (&m, &(root, off)) in &anchor_group {
                    if !net.node_ok(m) {
                        continue;
                    }
                    let Some((piece, mid)) = net.anchor_of(m) else { continue };
                    n_anchors += 1;
                    let mi = m as usize;
                    let (x, y, heading) = if net.edge_ok(piece) {
                        geom::pos_at(net.edge_pieces(piece), mid.clamp(0.0, net.edge_len[piece as usize]))
                    } else {
                        (net.node_x[mi], net.node_y[mi], net.node_heading[mi])
                    };
                    let offs = net.station_slot_offs(m);
                    out.extend([
                        m as f64,
                        root as f64,
                        off as u8 as f64,
                        piece as f64,
                        mid,
                        x,
                        y,
                        net.node_level[mi].levels(),
                        heading,
                        net.platform_len(m) as f64,
                        offs.len() as f64,
                    ]);
                    out.extend(offs);
                    let way = super::polylines::platform_way_in(net, piece, mid, net.platform_len(m), &net.anchor_keys(m, piece), net.over_crossovers(m));
                    out.push(way.len() as f64);
                    out.extend(way);
                }
                let rails = super::polylines::rail_polylines_in(net, &drawn);
                out.push(rails.len() as f64);
                out.extend(rails);
                out[1] = n_edges as f64;
                out[2] = n_nodes as f64;
                out[3] = n_anchors as f64;
                out
            };
            let out = rows(&this.w.net);
            if let Some(inv) = inv {
                this.w.unsketch(inv);
            }
            Ok(out)
        })
        .unwrap_or_default()
    }

    /// Blueprint rail polylines of held stations (`station_planned`), as Construct lays them.
    /// Empty `(edges, nodes)` does a full pass (at load); otherwise checks held stations on or near `edges` and touched `nodes`.
    /// Layout: empty when nothing to update, else `[full (1/0), per station: node_id, rails_len, ...rail_polylines_in]`.
    /// A station with `rails_len == 0` tells the page's per-station cache to drop it.
    pub fn held_rails_rows(&mut self, edges: &[u32], nodes: &[u32]) -> Vec<f64> {
        let is_held = |net: &Network, sn: u32| net.node_ok(sn) && net.station_planned(sn) && !net.station_off(sn);
        let full = edges.is_empty() && nodes.is_empty();
        let mut held: BTreeSet<u32> = BTreeSet::new();
        let mut drop: BTreeSet<u32> = BTreeSet::new();
        {
            let net = &self.w.net;
            if full {
                for n in 0..net.node_count() as u32 {
                    if is_held(net, n) {
                        held.insert(net.spread_node(n));
                    }
                }
            } else {
                let mut add_if_held = |m: u32| {
                    let sn = net.spread_node(m);
                    if is_held(net, sn) {
                        held.insert(sn);
                    }
                };
                for m in net.anchors_touching(edges) {
                    add_if_held(m);
                }
                for &e in edges {
                    if !net.edge_ok(e) {
                        continue;
                    }
                    let ends = [net.edge_a[e as usize], net.edge_b[e as usize]];
                    for m in net.platforms_on(e, 0.0).into_iter().map(|p| p.node).chain(ends) {
                        add_if_held(m);
                    }
                }
                for m in net.stations_near(edges) {
                    add_if_held(m);
                }
                for m in net.spread_all().owners_on(edges) {
                    add_if_held(m);
                }
                for &n in nodes {
                    if net.node_ok(n) {
                        let sn = net.spread_node(n);
                        if sn != n {
                            drop.insert(n);
                        }
                        if is_held(net, sn) {
                            held.insert(sn);
                        } else {
                            drop.insert(sn);
                        }
                    } else {
                        drop.insert(n);
                    }
                }
                drop.retain(|n| !held.contains(n));
            }
        }
        if !full && held.is_empty() && drop.is_empty() {
            return vec![];
        }
        let mut out = vec![full as u8 as f64];
        for sn in held {
            let (active, off) = self.w.net.held_members(sn, None);
            let Some(pushes) = self.w.net.active_held_pushes(&active, &off, sn, None) else {
                if !full {
                    out.extend([sn as f64, 0.0]);
                }
                continue;
            };
            let stored: Vec<_> = active.iter().flat_map(|&m| self.w.net.stored_spread(m)).copied().collect();
            let drawn: Vec<u32> = pushes.iter().chain(stored.iter()).map(|p| p.piece).collect();
            if !Network::pushes_differ(&stored, &pushes) || drawn.is_empty() {
                if !full {
                    out.extend([sn as f64, 0.0]);
                }
                continue;
            }
            let ops = crate::track::world::cluster_spread_ops(&self.w.net, sn, &active, pushes);
            let inv = if ops.is_empty() { None } else { self.w.sketch(Op::Batch(ops), false).ok() };
            let rails = super::polylines::rail_polylines_in(&self.w.net, &drawn);
            if let Some(inv) = inv {
                self.w.unsketch(inv);
            }
            if !rails.is_empty() || !full {
                out.extend([sn as f64, rails.len() as f64]);
                out.extend(rails);
            }
        }
        for n in drop {
            out.extend([n as f64, 0.0]);
        }
        out
    }
}

/// The `Op::Spread`s that store, on `net` as the plan lays it, the spreads Construct would store for the anchor stations
/// a plan touches (`stations` it moves or anchors on its pieces, and those pushing one of its `pieces`); a cluster with
/// no room keeps its stored spread, as Construct's lenient pass does. Also the pieces of those stations' pushes, stored
/// and new, so a parting the plan takes away is drawn too.
fn planned_spreads(net: &Network, pieces: impl Iterator<Item = u32>, stations: impl Iterator<Item = u32>, planned: bool) -> (Vec<Op>, Vec<u32>) {
    let mut roots: BTreeSet<u32> = stations.collect();
    let mut pieces = pieces.peekable();
    if pieces.peek().is_some() {
        let stored = net.spread_all();
        for e in pieces {
            roots.extend(stored.on(e).iter().map(|&i| stored.pushes[i].0));
        }
    }
    let (mut done, mut ops, mut drawn) = (BTreeSet::new(), vec![], vec![]);
    for n in roots.into_iter().map(|n| net.spread_node(n)) {
        if done.contains(&n) || !net.node_ok(n) || net.anchor_of(n).is_none() {
            continue;
        }
        done.insert(n);
        if !net.station_faced(n) {
            drawn.extend(net.stored_spread(n).iter().map(|p| p.piece));
            if !net.stored_spread(n).is_empty() {
                ops.push(Op::Spread { node: n, pushes: vec![] });
            }
            continue;
        }
        let (cluster, res, _) = if planned {
            net.planned_spread(n)
        } else {
            net.compute_station_spread(n, crate::track::net::SpreadAsk::default())
        };
        done.extend(cluster.iter().copied());
        if let Ok(pushes) = res {
            drawn.extend(pushes.iter().chain(cluster.iter().flat_map(|&m| net.stored_spread(m))).map(|p| p.piece));
            ops.extend(crate::track::world::cluster_spread_ops(net, n, &cluster, pushes));
        }
    }
    (ops, drawn)
}
