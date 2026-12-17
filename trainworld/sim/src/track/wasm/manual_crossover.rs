//! Manual crossover planning along a 1+ piece bundle chain (`TrackApi::plan_manual_crossover`).

use super::*;

/// One host segment along a manual crossover's bundle chain (`TrackApi::plan_manual_crossover`).
#[derive(Clone, Copy, Debug)]
pub(in crate::track::wasm) struct ChainSeg {
    pub edge: u32,
    /// True if traversed `a -> b` along the crossover direction (click 0 -> click 1), false if `b -> a`.
    pub fwd: bool,
    /// Chainage interval `[s0, s1]` used on `edge` (`0.0 <= s0 <= s1 <= len`).
    pub s0: f64,
    pub s1: f64,
    /// The two crossover slots mapped onto `edge` (for per-track platform clearance checks).
    pub slots: [usize; 2],
}

/// One endpoint of a manual crossover: either a mid-piece split or an existing node along the bundle chain.
#[derive(Clone, Debug)]
pub(in crate::track::wasm) enum XoEnd {
    Split { edge: u32, s: f64, slot: usize },
    Node {
        node: u32,
        outer_edge: u32,
        outer_w: u32,
        outer_slot: usize,
        /// For each slot `0..n` of `outer_edge`, the continuing slot on the adjacent host piece at `node`.
        slot_map: Vec<usize>,
    },
}

/// Request describing a manual crossover along a 1+ piece bundle chain (`TrackApi::plan_manual_crossover`).
pub(in crate::track::wasm) struct ManualCrossoverReq {
    pub segs: Vec<ChainSeg>,
    pub ends: [XoEnd; 2],
}

/// Result of planning a manual crossover (`TrackApi::plan_manual_crossover`).
pub(in crate::track::wasm) struct PlannedManualCrossover {
    pub ops: Vec<Op>,
    pub verts: Vec<Pi>,
    pub nodes: Vec<u32>,
    pub edges: Vec<u32>,
    pub single: u32,
    pub ends: [(u32, [f64; 2]); 2],
}

/// Wire one endpoint node of a crossover: ensure every slot of `outer` and `host` at that node has `Join::Link`
/// and a nonzero end id (preserving any existing ids and pairs on scissors/existing nodes), pair each slot of `outer`
/// with its continuing slot in `slot_map` on `host`, and pair `outer[outer_xo_slot]` with `single_end_id`.
#[allow(clippy::too_many_arguments)]
fn wire_crossover_end(
    edges: &mut std::collections::BTreeMap<u32, (EdgeData, bool)>,
    conns: &mut Vec<(u32, u32)>,
    next_id: &mut u32,
    outer_e: u32,
    outer_w: usize,
    host_e: u32,
    host_w: usize,
    slot_map: &[usize],
    outer_xo_slot: usize,
    single_end_id: u32,
) {
    let mut alloc = || {
        let id = *next_id;
        *next_id += 1;
        id
    };
    let mut ensure = |e: u32, w: usize, slot: usize| -> u32 {
        let (d, dirty) = edges.get_mut(&e).expect("crossover endpoint edge loaded");
        let rec = &mut d.tracks.recs_mut()[slot];
        if rec.join[w] != Join::Link {
            rec.join[w] = Join::Link;
            *dirty = true;
        }
        if rec.end[w] == 0 {
            rec.end[w] = alloc();
            *dirty = true;
        }
        rec.end[w]
    };
    let mut add_pair = |x: u32, y: u32| {
        let p = (x.min(y), x.max(y));
        if !conns.contains(&p) {
            conns.push(p);
        }
    };
    for (s, &hs) in slot_map.iter().enumerate() {
        let oid = ensure(outer_e, outer_w, s);
        let hid = ensure(host_e, host_w, hs);
        add_pair(oid, hid);
    }
    let xo_oid = edges[&outer_e].0.tracks.recs()[outer_xo_slot].end[outer_w];
    add_pair(xo_oid, single_end_id);
}

impl TrackApi {
    /// T-5121 Stage 3: plan a manually drawn crossover (adjacent, non-adjacent, multi-piece, existing-node, or scissors)
    /// along `req.segs`. Tightness is bounded only by the track kind's minimum curve radius (`min_radius`), reusing
    /// `NoRoomForCrossover`, and the single is centred at its two linked tracks' midpoint (`TrackRec::off`).
    pub(in crate::track::wasm) fn plan_manual_crossover(&mut self, req: &ManualCrossoverReq) -> Result<PlannedManualCrossover, Issue> {
        let net = &self.w.net;
        if req.segs.is_empty() {
            return Err(Issue::SplitPoint { edge: u32::MAX });
        }
        let e_first = req.segs[0].edge;
        if !req.segs.iter().all(|s| net.edge_ok(s.edge)) {
            return Err(Issue::SplitPoint { edge: e_first });
        }
        let n = net.edge_recs[e_first as usize].n() as usize;
        let family = net.edge_kind[e_first as usize].spec().family;
        if n < 2 || req.segs.iter().any(|s| net.edge_recs[s.edge as usize].n() as usize != n || net.edge_kind[s.edge as usize].spec().family != family) {
            return Err(Issue::NoRoomForCrossover { edge: e_first });
        }

        // Duplicate crossover check when both endpoints are already existing nodes.
        if let (
            XoEnd::Node { node: na, outer_edge: oa_e, outer_w: oa_w, outer_slot: oa_slot, .. },
            XoEnd::Node { node: nb, outer_edge: ob_e, outer_w: ob_w, outer_slot: ob_slot, .. },
        ) = (&req.ends[0], &req.ends[1])
        {
            let target_a = (*oa_e << 1 | *oa_w, *oa_slot);
            let target_b = (*ob_e << 1 | *ob_w, *ob_slot);
            for &c in net.node_ports[*na as usize].ends() {
                let s = c >> 1;
                let sw = c & 1;
                if !net.is_crossover_single(s) || net.end_node(s, 1 - sw) != *nb {
                    continue;
                }
                let at_a = net.linked_ends(s << 1 | sw, 0);
                let at_b = net.linked_ends(s << 1 | (1 - sw), 0);
                if at_a.contains(&target_a) && at_b.contains(&target_b) {
                    let mid_s = net.edge_len[e_first as usize] * 0.5;
                    let (mx, my, _) = geom::pos_at(net.edge_pieces(e_first), mid_s);
                    return Err(Issue::Crossing { e1: s, e2: e_first, x: mx, y: my, overlap: true, ramp: 0 });
                }
            }
        }

        // 1. Pre-snap platform overlap (`CrossoverOnPlatform` takes precedence over `SplitPoint`, T-5156 / T-5173).
        let busy_per: Vec<Vec<(f64, f64)>> = req.segs.iter().map(|s| busy_spans(net, s.edge, Some(s.slots), false)).collect();
        for (seg, busy) in req.segs.iter().zip(&busy_per) {
            if busy.iter().any(|&(a, b)| a < seg.s1 && seg.s0 < b) {
                return Err(Issue::CrossoverOnPlatform { edge: seg.edge });
            }
        }
        for (k, end) in req.ends.iter().enumerate() {
            if let XoEnd::Split { edge, s, .. } = end {
                let seg = if k == 0 { req.segs[0] } else { *req.segs.last().unwrap() };
                if split_blocked_by_other_platform(net, *edge, *s, Some(seg.slots)) {
                    return Err(Issue::CrossoverOnPlatform { edge: *edge });
                }
            }
        }

        // 2. Validate split room + post-snap chainages for any `XoEnd::Split` endpoints.
        let snap_split = |edge: u32, s: f64| -> Result<(f64, Lv), Issue> {
            let len = net.edge_len[edge as usize];
            if s < SPLIT_ROOM || s > len - SPLIT_ROOM {
                return Err(Issue::SplitPoint { edge });
            }
            let (nd, _, _) = net.split_plan(edge, s)?;
            let at = net.project(edge, nd.x, nd.y).0;
            if at < SPLIT_ROOM - 1e-6 || at > len - SPLIT_ROOM + 1e-6 {
                return Err(Issue::SplitPoint { edge });
            }
            Ok((at, nd.level))
        };
        let mut end_at: [f64; 2] = [0.0; 2];
        let mut end_lv: [Lv; 2] = [Lv::default(); 2];
        for k in 0..2 {
            match &req.ends[k] {
                XoEnd::Split { edge, s, .. } => {
                    let (at, lv) = snap_split(*edge, *s)?;
                    let seg = if k == 0 { req.segs[0] } else { *req.segs.last().unwrap() };
                    if split_blocked_by_other_platform(net, *edge, at, Some(seg.slots)) {
                        return Err(Issue::CrossoverOnPlatform { edge: *edge });
                    }
                    end_at[k] = at;
                    end_lv[k] = lv;
                }
                XoEnd::Node { node, .. } => {
                    let seg = if k == 0 { req.segs[0] } else { *req.segs.last().unwrap() };
                    let at_a = (k == 0) == seg.fwd;
                    end_at[k] = if at_a { 0.0 } else { net.edge_len[seg.edge as usize] };
                    end_lv[k] = net.node_level[*node as usize];
                }
            }
        }
        if end_lv[0] != end_lv[1] {
            return Err(Issue::SplitPoint { edge: e_first });
        }
        // Check intermediate node levels, post-snap busy_spans, ramps, and accumulate total post-snap length.
        let m = req.segs.len();
        let mut total_len = 0.0;
        for (i, seg) in req.segs.iter().enumerate() {
            let len = net.edge_len[seg.edge as usize];
            let (s0_at, s1_at) = if m == 1 {
                (end_at[0].min(end_at[1]), end_at[0].max(end_at[1]))
            } else if i == 0 {
                if seg.fwd { (end_at[0], len) } else { (0.0, end_at[0]) }
            } else if i + 1 == m {
                if seg.fwd { (0.0, end_at[1]) } else { (end_at[1], len) }
            } else {
                (0.0, len)
            };
            if busy_per[i].iter().any(|&(a, b)| a < s1_at && s0_at < b) {
                return Err(Issue::CrossoverOnPlatform { edge: seg.edge });
            }
            let (span_lo, span_hi) = (seg.s0.min(s0_at), seg.s1.max(s1_at));
            if net.ramp_spans(seg.edge).into_iter().any(|(a, b)| a - 2.0 < span_hi && span_lo < b + 2.0) {
                return Err(Issue::SplitPoint { edge: seg.edge });
            }
            if i + 1 < m {
                let mid_n = net.end_node(seg.edge, seg.fwd as u32);
                if net.node_level[mid_n as usize] != end_lv[0] {
                    return Err(Issue::SplitPoint { edge: seg.edge });
                }
            }
            total_len += (s1_at - s0_at).max(0.0);
        }

        // 3. Curvature-based length check (reusing `NoRoomForCrossover`, no artificial length floor).
        let end_off_in_s = |k: usize| -> f64 {
            match &req.ends[k] {
                XoEnd::Split { edge, slot, .. } => {
                    let seg = if k == 0 { req.segs[0] } else { *req.segs.last().unwrap() };
                    let key = net.edge_recs[*edge as usize].recs()[*slot].key;
                    let o = net.track_off_at(*edge, key, end_at[k]);
                    if seg.fwd { o } else { -o }
                }
                XoEnd::Node { outer_edge, outer_w, outer_slot, .. } => {
                    let key = net.edge_recs[*outer_edge as usize].recs()[*outer_slot].key;
                    let s_end = if *outer_w == 0 { 0.0 } else { net.edge_len[*outer_edge as usize] };
                    let o = net.track_off_at(*outer_edge, key, s_end);
                    let same_dir = if k == 0 { *outer_w == 1 } else { *outer_w == 0 };
                    if same_dir { o } else { -o }
                }
            }
        };
        let d = (end_off_in_s(1) - end_off_in_s(0)).abs();
        if d <= 0.5 {
            return Err(Issue::NoRoomForCrossover { edge: e_first });
        }
        let r_min = req.segs.iter().map(|s| net.edge_kind[s.edge as usize].spec().min_radius).fold(0.0f64, f64::max);
        let least = min_radius_s_len(d, r_min);
        if total_len < least - 1e-6 {
            return Err(Issue::NoRoomForCrossover { edge: e_first });
        }

        // 4. Allocate nodes/edges and plan 0, 1, or 2 splits.
        let mut nodes: Vec<u32> = vec![];
        let mut edges: Vec<u32> = vec![];
        let mut splits: Vec<Op> = vec![];
        let id_map: Vec<usize> = (0..n).collect();

        // Resolved endpoint descriptors on the post-split network:
        // (node_id, (outer_edge, outer_w, outer_slot), (host_edge, host_w), slot_map)
        type EndInfo = (u32, (u32, usize, usize), (u32, usize), Vec<usize>);
        let (end0_info, end1_info, host_chain): (EndInfo, EndInfo, Vec<(u32, bool)>) = if m == 1 {
            let e = req.segs[0].edge;
            let fwd = req.segs[0].fwd;
            match (&req.ends[0], &req.ends[1]) {
                (XoEnd::Split { s: sa, slot: sl0, .. }, XoEnd::Split { s: sb, slot: sl1, .. }) => {
                    let (lo, hi) = (sa.min(*sb), sa.max(*sb));
                    let lo_at = end_at[0].min(end_at[1]);
                    let (n1, e1, n2, e2) = (self.w.net.alloc_node(), self.w.net.alloc_edge(), self.w.net.alloc_node(), self.w.net.alloc_edge());
                    nodes.extend([n1, n2]);
                    edges.extend([e1, e2]);
                    splits.push(Op::Split { edge: e, s: lo, node: n1, new_edge: e1 });
                    splits.push(Op::Split { edge: e1, s: hi - lo_at, node: n2, new_edge: e2 });
                    if fwd {
                        ((n1, (e, 1, *sl0), (e1, 0), id_map.clone()), (n2, (e2, 0, *sl1), (e1, 1), id_map), vec![(e1, true)])
                    } else {
                        ((n2, (e2, 0, *sl0), (e1, 1), id_map.clone()), (n1, (e, 1, *sl1), (e1, 0), id_map), vec![(e1, false)])
                    }
                }
                (XoEnd::Node { node: na, outer_edge, outer_w, outer_slot, slot_map }, XoEnd::Split { s: sb, slot: sl1, .. }) => {
                    let (n_new, e_after) = (self.w.net.alloc_node(), self.w.net.alloc_edge());
                    nodes.push(n_new);
                    edges.push(e_after);
                    splits.push(Op::Split { edge: e, s: *sb, node: n_new, new_edge: e_after });
                    if fwd {
                        ((*na, (*outer_edge, *outer_w as usize, *outer_slot), (e, 0), slot_map.clone()), (n_new, (e_after, 0, *sl1), (e, 1), id_map), vec![(e, true)])
                    } else {
                        ((*na, (*outer_edge, *outer_w as usize, *outer_slot), (e_after, 1), slot_map.clone()), (n_new, (e, 1, *sl1), (e_after, 0), id_map), vec![(e_after, false)])
                    }
                }
                (XoEnd::Split { s: sa, slot: sl0, .. }, XoEnd::Node { node: nb, outer_edge, outer_w, outer_slot, slot_map }) => {
                    let (n_new, e_after) = (self.w.net.alloc_node(), self.w.net.alloc_edge());
                    nodes.push(n_new);
                    edges.push(e_after);
                    splits.push(Op::Split { edge: e, s: *sa, node: n_new, new_edge: e_after });
                    if fwd {
                        ((n_new, (e, 1, *sl0), (e_after, 0), id_map), (*nb, (*outer_edge, *outer_w as usize, *outer_slot), (e_after, 1), slot_map.clone()), vec![(e_after, true)])
                    } else {
                        ((n_new, (e_after, 0, *sl0), (e, 1), id_map), (*nb, (*outer_edge, *outer_w as usize, *outer_slot), (e, 0), slot_map.clone()), vec![(e, false)])
                    }
                }
                (
                    XoEnd::Node { node: na, outer_edge: oa, outer_w: ow0, outer_slot: os0, slot_map: sm0 },
                    XoEnd::Node { node: nb, outer_edge: ob, outer_w: ow1, outer_slot: os1, slot_map: sm1 },
                ) => {
                    let (hw0, hw1) = if fwd { (0, 1) } else { (1, 0) };
                    ((*na, (*oa, *ow0 as usize, *os0), (e, hw0), sm0.clone()), (*nb, (*ob, *ow1 as usize, *os1), (e, hw1), sm1.clone()), vec![(e, fwd)])
                }
            }
        } else {
            let e0 = req.segs[0].edge;
            let fwd0 = req.segs[0].fwd;
            let end0_info = match &req.ends[0] {
                XoEnd::Split { s, slot, .. } => {
                    let (n_new, e_after) = (self.w.net.alloc_node(), self.w.net.alloc_edge());
                    nodes.push(n_new);
                    edges.push(e_after);
                    splits.push(Op::Split { edge: e0, s: *s, node: n_new, new_edge: e_after });
                    if fwd0 {
                        (n_new, (e0, 1, *slot), (e_after, 0), id_map.clone())
                    } else {
                        (n_new, (e_after, 0, *slot), (e0, 1), id_map.clone())
                    }
                }
                XoEnd::Node { node, outer_edge, outer_w, outer_slot, slot_map } => {
                    (*node, (*outer_edge, *outer_w as usize, *outer_slot), (e0, if fwd0 { 0 } else { 1 }), slot_map.clone())
                }
            };
            let e_last = req.segs[m - 1].edge;
            let fwd_last = req.segs[m - 1].fwd;
            let end1_info = match &req.ends[1] {
                XoEnd::Split { s, slot, .. } => {
                    let (n_new, e_after) = (self.w.net.alloc_node(), self.w.net.alloc_edge());
                    nodes.push(n_new);
                    edges.push(e_after);
                    splits.push(Op::Split { edge: e_last, s: *s, node: n_new, new_edge: e_after });
                    if fwd_last {
                        (n_new, (e_after, 0, *slot), (e_last, 1), id_map)
                    } else {
                        (n_new, (e_last, 1, *slot), (e_after, 0), id_map)
                    }
                }
                XoEnd::Node { node, outer_edge, outer_w, outer_slot, slot_map } => {
                    (*node, (*outer_edge, *outer_w as usize, *outer_slot), (e_last, if fwd_last { 1 } else { 0 }), slot_map.clone())
                }
            };
            let mut chain = Vec::with_capacity(m);
            chain.push((end0_info.2 .0, fwd0));
            for seg in &req.segs[1..m - 1] {
                chain.push((seg.edge, seg.fwd));
            }
            chain.push((end1_info.2 .0, fwd_last));
            (end0_info, end1_info, chain)
        };
        let single = self.w.net.alloc_edge();
        edges.push(single);

        // 5. Sketch any splits, read post-split EdgeData / NodeData / offsets / joined centreline alignment, then unsketch.
        let inv = if splits.is_empty() {
            None
        } else {
            match self.w.sketch_partial(Op::Batch(splits.clone())) {
                Ok(inv) => Some(inv),
                Err(_) => {
                    self.release(&nodes, &edges);
                    return Err(Issue::SplitPoint { edge: e_first });
                }
            }
        };
        let (n_a, outer0, host0, map0) = end0_info;
        let (n_b, outer1, host1, map1) = end1_info;
        let read = {
            let net = &self.w.net;
            let mut need_edges = vec![outer0.0, host0.0, outer1.0, host1.0];
            need_edges.extend(host_chain.iter().map(|&(e, _)| e));
            need_edges.sort_unstable();
            need_edges.dedup();
            let mut emap = std::collections::BTreeMap::new();
            let mut ok = true;
            for q in need_edges {
                match net.edge_data(q) {
                    Some(d) => {
                        emap.insert(q, (d, false));
                    }
                    None => ok = false,
                }
            }
            if let (true, Some(ma), Some(mb)) = (ok, net.node_data(n_a), net.node_data(n_b)) {
                let off_at_end = |outer: (u32, usize, usize), is_start: bool| -> f64 {
                    let key = net.edge_recs[outer.0 as usize].recs()[outer.2].key;
                    let s_end = if outer.1 == 0 { 0.0 } else { net.edge_len[outer.0 as usize] };
                    let o = net.track_off_at(outer.0, key, s_end);
                    let same_dir = if is_start { outer.1 == 1 } else { outer.1 == 0 };
                    if same_dir { o } else { -o }
                };
                let off_a = off_at_end(outer0, true);
                let off_b = off_at_end(outer1, false);
                let conns_a = net.conns_at(n_a).to_vec();
                let conns_b = net.conns_at(n_b).to_vec();
                let parts: Vec<(Vec<Pi>, Vec<f64>)> = host_chain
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
                let single_verts = concat_part_pis(net, parts);
                let single_fit = net.fit(&single_verts);
                let host0_d = &emap[&host0.0].0;
                // the slowest host kind (one family, step 1), so a crossover off mixed HSR/regular track stays regular
                let kinds = host_chain.iter().map(|&(e, _)| emap[&e].0.kind);
                let single_kind = kinds.min_by(|x, y| x.spec().v_cap_kmh.total_cmp(&y.spec().v_cap_kmh)).unwrap_or(host0_d.kind);
                let ramp = host0_d.ramp;
                Some((emap, ma, mb, off_a, off_b, conns_a, conns_b, single_verts, single_fit, single_kind, ramp))
            } else {
                None
            }
        };
        if let Some(inv) = inv {
            self.w.unsketch(inv);
        }
        let Some((mut emap, ma, mb, off_a, off_b, mut conns_a, mut conns_b, single_verts, single_fit, single_kind, ramp)) = read else {
            self.release(&nodes, &edges);
            return Err(Issue::SplitPoint { edge: e_first });
        };

        // 6. Wire both endpoint nodes (preserving existing links/conns on scissors nodes) and build the crossover single.
        let mut next_id = self.w.net.next_end;
        let single_id = next_id;
        next_id += 2;
        wire_crossover_end(&mut emap, &mut conns_a, &mut next_id, outer0.0, outer0.1, host0.0, host0.1, &map0, outer0.2, single_id);
        wire_crossover_end(&mut emap, &mut conns_b, &mut next_id, outer1.0, outer1.1, host1.0, host1.1, &map1, outer1.2, single_id + 1);
        let pis = single_verts[1..single_verts.len() - 1].to_vec();
        let data = crossover_single_data(n_a, n_b, pis, single_id, off_a, off_b, 0, false, single_kind, ramp);
        let verts = self.crossover_s_along(&single_fit.pieces, single_fit.len, [ma.level, mb.level], [off_a, off_b]);

        let mut ops = splits;
        for (id, (d, dirty)) in emap {
            if dirty {
                ops.push(Op::Edge { id, data: Some(d) });
            }
        }
        ops.extend(Op::lay(single, data));
        ops.push(Op::Conns { node: n_a, conns: conns_a });
        ops.push(Op::Conns { node: n_b, conns: conns_b });

        Ok(PlannedManualCrossover {
            ops,
            verts,
            nodes,
            edges,
            single,
            ends: [(n_a, [ma.x, ma.y]), (n_b, [mb.x, mb.y])],
        })
    }
}
