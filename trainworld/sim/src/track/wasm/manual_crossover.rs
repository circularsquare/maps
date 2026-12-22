//! Manual crossover planning along a 1+ piece bundle chain (`TrackApi::plan_manual_crossover`).

use super::*;
use crate::track::throat::min_radius_s_len;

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

/// What a crossover on a bundle needs to end at an existing node: the piece past the node that the bundle carries on
/// as (the bundle's own at a blueprint node), its end there, and which slot of each piece carries on as which.
#[derive(Clone)]
pub(in crate::track::wasm) struct NodeEnd {
    node: u32,
    pub outer_e: u32,
    outer_w: u32,
    to_outer: Vec<usize>,
    pub to_host: Vec<usize>,
}

impl NodeEnd {
    /// For a crossover on piece `e` ending at `node`, `w` the end of `e` there. None where the bundle doesn't carry on.
    pub fn of(net: &Network, node: u32, e: u32, w: u32) -> Option<Self> {
        if net.host_at(node, e).is_some() {
            let id: Vec<usize> = (0..net.edge_recs[e as usize].n() as usize).collect();
            return Some(Self { node, outer_e: e, outer_w: 1 - w, to_outer: id.clone(), to_host: id });
        }
        let (outer_e, outer_w, to_outer) = net.corridor_step(e, w)?;
        let to_host = invert_map(&to_outer);
        Some(Self { node, outer_e, outer_w, to_outer, to_host })
    }

    /// The crossover's end on slot `slot` of its own piece.
    pub fn end(&self, slot: usize) -> XoEnd {
        XoEnd::Node { node: self.node, outer_edge: self.outer_e, outer_w: self.outer_w, outer_slot: self.to_outer[slot], slot_map: self.to_host.clone() }
    }
}

pub(in crate::track::wasm) fn invert_map(m: &[usize]) -> Vec<usize> {
    let mut inv = vec![0usize; m.len()];
    for (i, &j) in m.iter().enumerate() {
        inv[j] = i;
    }
    inv
}

/// Wire one endpoint node of a crossover: at a blueprint node, read the host track's end id from
/// `bp_hosts` / `end_id_at` and write nothing on the host; at a real node, ensure every slot of `outer`
/// and `host` at that node has `Join::Link` and a nonzero end id (preserving any existing ids and pairs
/// on scissors/existing nodes), pair each slot of `outer` with its continuing slot in `slot_map` on `host`,
/// and pair `outer[outer_xo_slot]` with `single_end_id`.
#[allow(clippy::too_many_arguments)]
fn wire_crossover_end(
    net: &Network,
    bp_hosts: &std::collections::BTreeMap<u32, EdgeData>,
    edges: &mut std::collections::BTreeMap<u32, (EdgeData, bool)>,
    conns: &mut Vec<(u32, u32)>,
    next_id: &mut u32,
    node: u32,
    bp: bool,
    outer_e: u32,
    outer_w: usize,
    host_e: u32,
    host_w: usize,
    slot_map: &[usize],
    outer_xo_slot: usize,
    single_end_id: u32,
) {
    let mut add_pair = |x: u32, y: u32| {
        let p = (x.min(y), x.max(y));
        if !conns.contains(&p) {
            conns.push(p);
        }
    };
    if bp {
        let key = net.edge_recs[outer_e as usize].recs()[outer_xo_slot].key;
        let xo_oid = bp_hosts
            .get(&outer_e)
            .and_then(|d| d.tracks.blueprint_nodes().iter().find(|b| b.node == node))
            .map_or_else(|| net.end_id_at(node, outer_e, key, outer_w), |b| b.end_id(key, outer_w));
        add_pair(xo_oid, single_end_id);
        return;
    }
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
    pub(in crate::track::wasm) fn plan_manual_crossover(&mut self, req: &ManualCrossoverReq, built: bool) -> Result<PlannedCrossover, Issue> {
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
        let busy_per: Vec<Vec<(f64, f64)>> = req.segs.iter().map(|s| net.busy_spans(s.edge, Some(s.slots), Fit::Normal, false)).collect();
        for (seg, busy) in req.segs.iter().zip(&busy_per) {
            if busy.iter().any(|&(a, b)| a < seg.s1 && seg.s0 < b) {
                return Err(Issue::CrossoverOnPlatform { edge: seg.edge });
            }
        }
        for (k, end) in req.ends.iter().enumerate() {
            if let XoEnd::Split { edge, s, .. } = end {
                let seg = if k == 0 { req.segs[0] } else { *req.segs.last().unwrap() };
                if net.split_blocked_by_other_platform(*edge, *s, Some(seg.slots)) {
                    return Err(Issue::CrossoverOnPlatform { edge: *edge });
                }
            }
        }

        // 2. Validate split room + post-snap chainages for any `XoEnd::Split` endpoints.
        let snap_split = |edge: u32, s: f64| -> Result<(f64, NodeData), Issue> {
            let len = net.edge_len[edge as usize];
            if s < SPLIT_ROOM || s > len - SPLIT_ROOM {
                return Err(Issue::SplitPoint { edge });
            }
            let (nd, _, _, at) = net.split_plan_at(edge, s)?;
            if at < SPLIT_ROOM - 1e-6 || at > len - SPLIT_ROOM + 1e-6 {
                return Err(Issue::SplitPoint { edge });
            }
            let at_q = crate::track::lateral::q64(at);
            if net.edge_recs[edge as usize].blueprint_nodes().iter().any(|b| b.s != at_q && (b.chainage() - at).abs() < SPLIT_ROOM) {
                return Err(Issue::SplitPoint { edge });
            }
            Ok((at, nd))
        };
        let mut end_at: [f64; 2] = [0.0; 2];
        let mut end_nd: [Option<NodeData>; 2] = [None, None];
        let mut end_lv: [Lv; 2] = [Lv::default(); 2];
        for k in 0..2 {
            match &req.ends[k] {
                XoEnd::Split { edge, s, .. } => {
                    let (at, nd) = snap_split(*edge, *s)?;
                    let seg = if k == 0 { req.segs[0] } else { *req.segs.last().unwrap() };
                    if net.split_blocked_by_other_platform(*edge, at, Some(seg.slots)) {
                        return Err(Issue::CrossoverOnPlatform { edge: *edge });
                    }
                    end_at[k] = at;
                    end_lv[k] = nd.level;
                    end_nd[k] = Some(nd);
                }
                XoEnd::Node { node, .. } => {
                    let seg = if k == 0 { req.segs[0] } else { *req.segs.last().unwrap() };
                    end_at[k] = net.host_at(*node, seg.edge).map_or_else(
                        || if (k == 0) == seg.fwd { 0.0 } else { net.edge_len[seg.edge as usize] },
                        |b| b.chainage(),
                    );
                    end_lv[k] = net.node_level[*node as usize];
                }
            }
        }
        if end_lv[0] != end_lv[1] {
            return Err(Issue::SplitPoint { edge: e_first });
        }
        // Check intermediate node levels, post-snap busy_spans, ramps, and accumulate total post-snap length.
        let m = req.segs.len();
        let mut seg_spans: Vec<(f64, f64)> = Vec::with_capacity(m);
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
            seg_spans.push((s0_at, s1_at));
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
                XoEnd::Node { node, outer_edge, outer_w, outer_slot, .. } => {
                    let key = net.edge_recs[*outer_edge as usize].recs()[*outer_slot].key;
                    let s_end = net.port_s(*node, *outer_edge << 1 | *outer_w);
                    let o = net.track_off_at(*outer_edge, key, s_end);
                    let same_dir = if k == 0 { *outer_w == 1 } else { *outer_w == 0 };
                    if same_dir { o } else { -o }
                }
            }
        };
        let (off_a, off_b) = (end_off_in_s(0), end_off_in_s(1));
        let d = (off_b - off_a).abs();
        if d <= 0.5 {
            return Err(Issue::NoRoomForCrossover { edge: e_first });
        }
        let r_min = req.segs.iter().map(|s| net.edge_kind[s.edge as usize].spec().min_radius).fold(0.0f64, f64::max);
        let least = min_radius_s_len(d, r_min);
        if total_len < least - 1e-6 {
            return Err(Issue::NoRoomForCrossover { edge: e_first });
        }

        // Compute the crossover single's geometry directly from `stretch_plan` (no sketch needed).
        let mut parts: Vec<(Vec<Pi>, Vec<f64>)> = Vec::with_capacity(m);
        for (seg, &(s0_at, s1_at)) in req.segs.iter().zip(&seg_spans) {
            let mut v = net.stretch_plan(seg.edge, s0_at, s1_at)?;
            let mut r = net.fit(&v).radius;
            if !seg.fwd {
                v.reverse();
                r.reverse();
            }
            parts.push((v, r));
        }
        let single_verts = concat_part_pis(net, parts);
        let single_fit = net.fit(&single_verts);
        // the slowest host kind (one family, step 1), so a crossover off mixed HSR/regular track stays regular
        let single_kind = req
            .segs
            .iter()
            .map(|s| net.edge_kind[s.edge as usize])
            .min_by(|x, y| x.spec().v_cap_kmh.total_cmp(&y.spec().v_cap_kmh))
            .unwrap_or(net.edge_kind[e_first as usize]);
        let ramp = net.edge_ramp[e_first as usize];

        // 4. Cut endpoints via `cut_at` (blueprint nodes on built track, real splits on unbuilt or at node cap).
        use super::draw::{Cut, PriorCut};
        let mut nodes: Vec<u32> = vec![];
        let mut edges: Vec<u32> = vec![];
        let mut pre_ops: Vec<Op> = vec![];
        let mut plans: Vec<crate::track::world::TrackRemap> = vec![];
        let mut bp_hosts: std::collections::BTreeMap<u32, EdgeData> = std::collections::BTreeMap::new();
        let mut has_real_split = false;
        let mut next_id = self.w.net.next_end;
        let id_map: Vec<usize> = (0..n).collect();

        struct EndPlan {
            node: u32,
            bp: bool,
            outer: (u32, usize, usize),
            host: (u32, usize),
            slot_map: Vec<usize>,
            nd: NodeData,
        }
        let node_data_of = |net: &Network, n: u32| net.node_data(n).unwrap();
        let (end0, end1): (EndPlan, EndPlan) = if m == 1 {
            let e = req.segs[0].edge;
            let fwd = req.segs[0].fwd;
            match (&req.ends[0], &req.ends[1]) {
                (XoEnd::Split { s: sa, slot: sl0, .. }, XoEnd::Split { s: sb, slot: sl1, .. }) => {
                    let (lo_k, hi_k) = if sa <= sb { (0, 1) } else { (1, 0) };
                    let (lo, hi) = (sa.min(*sb), sa.max(*sb));
                    let (sl_lo, sl_hi) = if sa <= sb { (*sl0, *sl1) } else { (*sl1, *sl0) };
                    let lo_nd = end_nd[lo_k].clone().unwrap();
                    let hi_nd = end_nd[hi_k].clone().unwrap();
                    let c_lo = match self.cut_at(e, lo, lo_nd.clone(), end_at[lo_k], None, &mut next_id, &mut nodes, &mut edges) {
                        Ok(c) => c,
                        Err(err) => {
                            self.release(&nodes, &edges);
                            return Err(err);
                        }
                    };
                    let (lo_end, lo_split_edge, prior_cut) = match c_lo {
                        Cut::Reuse(bn) => (
                            EndPlan { node: bn, bp: true, outer: (e, 1, sl_lo), host: (e, 0), slot_map: id_map.clone(), nd: node_data_of(&self.w.net, bn) },
                            None,
                            None,
                        ),
                        Cut::Plan { node, host, remap, ops } => {
                            pre_ops.extend(ops);
                            plans.push(remap);
                            bp_hosts.insert(e, host);
                            (
                                EndPlan { node, bp: true, outer: (e, 1, sl_lo), host: (e, 0), slot_map: id_map.clone(), nd: lo_nd },
                                None,
                                Some(PriorCut::Plan { edge: e, node, host: bp_hosts.get(&e).unwrap() }),
                            )
                        }
                        Cut::Split { node, new_edge, op } => {
                            has_real_split = true;
                            pre_ops.push(op);
                            (
                                EndPlan { node, bp: false, outer: (e, 1, sl_lo), host: (new_edge, 0), slot_map: id_map.clone(), nd: lo_nd },
                                Some(new_edge),
                                Some(PriorCut::Split { edge: e, s: lo, new_edge }),
                            )
                        }
                    };
                    // Drop borrow of `bp_hosts` before calling `cut_at` again; clone if needed.
                    let prior_host = match prior_cut {
                        Some(PriorCut::Plan { host, .. }) => Some(host.clone()),
                        _ => None,
                    };
                    let prior_for_hi = match prior_cut {
                        Some(PriorCut::Plan { edge, node, .. }) => Some(PriorCut::Plan { edge, node, host: prior_host.as_ref().unwrap() }),
                        Some(PriorCut::Split { edge, s, new_edge }) => Some(PriorCut::Split { edge, s, new_edge }),
                        None => None,
                    };
                    let c_hi = match self.cut_at(e, hi, hi_nd.clone(), end_at[hi_k], prior_for_hi, &mut next_id, &mut nodes, &mut edges) {
                        Ok(c) => c,
                        Err(err) => {
                            self.release(&nodes, &edges);
                            return Err(err);
                        }
                    };
                    let hi_end = match c_hi {
                        Cut::Reuse(bn) => {
                            if bn == lo_end.node {
                                self.release(&nodes, &edges);
                                return Err(Issue::EdgeLoop { edge: e });
                            }
                            EndPlan { node: bn, bp: true, outer: (e, 0, sl_hi), host: (e, 1), slot_map: id_map, nd: node_data_of(&self.w.net, bn) }
                        }
                        Cut::Plan { node, host, remap, ops } => {
                            pre_ops.extend(ops);
                            plans.push(remap);
                            bp_hosts.insert(e, host);
                            EndPlan { node, bp: true, outer: (e, 0, sl_hi), host: (e, 1), slot_map: id_map, nd: hi_nd }
                        }
                        Cut::Split { node, new_edge, op } => {
                            has_real_split = true;
                            pre_ops.push(op);
                            let mid_e = lo_split_edge.unwrap_or(e);
                            EndPlan { node, bp: false, outer: (new_edge, 0, sl_hi), host: (mid_e, 1), slot_map: id_map, nd: hi_nd }
                        }
                    };
                    if fwd { (lo_end, hi_end) } else { (hi_end, lo_end) }
                }
                (XoEnd::Node { node: na, outer_edge, outer_w, outer_slot, slot_map }, XoEnd::Split { s: sb, slot: sl1, .. }) => {
                    let nd1 = end_nd[1].clone().unwrap();
                    let bp0 = self.w.net.host_at(*na, *outer_edge).is_some();
                    let nd0 = node_data_of(&self.w.net, *na);
                    let c1 = match self.cut_at(e, *sb, nd1.clone(), end_at[1], None, &mut next_id, &mut nodes, &mut edges) {
                        Ok(c) => c,
                        Err(err) => {
                            self.release(&nodes, &edges);
                            return Err(err);
                        }
                    };
                    let (end1, host0) = match c1 {
                        Cut::Reuse(bn) => {
                            if bn == *na {
                                self.release(&nodes, &edges);
                                return Err(Issue::EdgeLoop { edge: e });
                            }
                            (
                                EndPlan { node: bn, bp: true, outer: (e, usize::from(!fwd), *sl1), host: (e, usize::from(fwd)), slot_map: id_map, nd: node_data_of(&self.w.net, bn) },
                                (e, usize::from(!fwd)),
                            )
                        }
                        Cut::Plan { node, host, remap, ops } => {
                            pre_ops.extend(ops);
                            plans.push(remap);
                            bp_hosts.insert(e, host);
                            (
                                EndPlan { node, bp: true, outer: (e, usize::from(!fwd), *sl1), host: (e, usize::from(fwd)), slot_map: id_map, nd: nd1 },
                                (e, usize::from(!fwd)),
                            )
                        }
                        Cut::Split { node, new_edge, op } => {
                            has_real_split = true;
                            pre_ops.push(op);
                            if fwd {
                                (EndPlan { node, bp: false, outer: (new_edge, 0, *sl1), host: (e, 1), slot_map: id_map, nd: nd1 }, (e, 0))
                            } else {
                                (EndPlan { node, bp: false, outer: (e, 1, *sl1), host: (new_edge, 0), slot_map: id_map, nd: nd1 }, (new_edge, 1))
                            }
                        }
                    };
                    let end0 = EndPlan { node: *na, bp: bp0, outer: (*outer_edge, *outer_w as usize, *outer_slot), host: host0, slot_map: slot_map.clone(), nd: nd0 };
                    (end0, end1)
                }
                (XoEnd::Split { s: sa, slot: sl0, .. }, XoEnd::Node { node: nb, outer_edge, outer_w, outer_slot, slot_map }) => {
                    let nd0 = end_nd[0].clone().unwrap();
                    let bp1 = self.w.net.host_at(*nb, *outer_edge).is_some();
                    let nd1 = node_data_of(&self.w.net, *nb);
                    let c0 = match self.cut_at(e, *sa, nd0.clone(), end_at[0], None, &mut next_id, &mut nodes, &mut edges) {
                        Ok(c) => c,
                        Err(err) => {
                            self.release(&nodes, &edges);
                            return Err(err);
                        }
                    };
                    let (end0, host1) = match c0 {
                        Cut::Reuse(bn) => {
                            if bn == *nb {
                                self.release(&nodes, &edges);
                                return Err(Issue::EdgeLoop { edge: e });
                            }
                            (
                                EndPlan { node: bn, bp: true, outer: (e, usize::from(fwd), *sl0), host: (e, usize::from(!fwd)), slot_map: id_map, nd: node_data_of(&self.w.net, bn) },
                                (e, usize::from(fwd)),
                            )
                        }
                        Cut::Plan { node, host, remap, ops } => {
                            pre_ops.extend(ops);
                            plans.push(remap);
                            bp_hosts.insert(e, host);
                            (
                                EndPlan { node, bp: true, outer: (e, usize::from(fwd), *sl0), host: (e, usize::from(!fwd)), slot_map: id_map, nd: nd0 },
                                (e, usize::from(fwd)),
                            )
                        }
                        Cut::Split { node, new_edge, op } => {
                            has_real_split = true;
                            pre_ops.push(op);
                            if fwd {
                                (EndPlan { node, bp: false, outer: (e, 1, *sl0), host: (new_edge, 0), slot_map: id_map, nd: nd0 }, (new_edge, 1))
                            } else {
                                (EndPlan { node, bp: false, outer: (new_edge, 0, *sl0), host: (e, 1), slot_map: id_map, nd: nd0 }, (e, 0))
                            }
                        }
                    };
                    let end1 = EndPlan { node: *nb, bp: bp1, outer: (*outer_edge, *outer_w as usize, *outer_slot), host: host1, slot_map: slot_map.clone(), nd: nd1 };
                    (end0, end1)
                }
                (
                    XoEnd::Node { node: na, outer_edge: oa, outer_w: ow0, outer_slot: os0, slot_map: sm0 },
                    XoEnd::Node { node: nb, outer_edge: ob, outer_w: ow1, outer_slot: os1, slot_map: sm1 },
                ) => {
                    let (hw0, hw1) = if fwd { (0, 1) } else { (1, 0) };
                    let bp0 = self.w.net.host_at(*na, *oa).is_some();
                    let bp1 = self.w.net.host_at(*nb, *ob).is_some();
                    (
                        EndPlan { node: *na, bp: bp0, outer: (*oa, *ow0 as usize, *os0), host: (e, hw0), slot_map: sm0.clone(), nd: node_data_of(&self.w.net, *na) },
                        EndPlan { node: *nb, bp: bp1, outer: (*ob, *ow1 as usize, *os1), host: (e, hw1), slot_map: sm1.clone(), nd: node_data_of(&self.w.net, *nb) },
                    )
                }
            }
        } else {
            let e0 = req.segs[0].edge;
            let fwd0 = req.segs[0].fwd;
            let end0 = match &req.ends[0] {
                XoEnd::Split { s, slot, .. } => {
                    let nd0 = end_nd[0].clone().unwrap();
                    let c0 = match self.cut_at(e0, *s, nd0.clone(), end_at[0], None, &mut next_id, &mut nodes, &mut edges) {
                        Ok(c) => c,
                        Err(err) => {
                            self.release(&nodes, &edges);
                            return Err(err);
                        }
                    };
                    match c0 {
                        Cut::Reuse(bn) => EndPlan { node: bn, bp: true, outer: (e0, usize::from(fwd0), *slot), host: (e0, usize::from(!fwd0)), slot_map: id_map.clone(), nd: node_data_of(&self.w.net, bn) },
                        Cut::Plan { node, host, remap, ops } => {
                            pre_ops.extend(ops);
                            plans.push(remap);
                            bp_hosts.insert(e0, host);
                            EndPlan { node, bp: true, outer: (e0, usize::from(fwd0), *slot), host: (e0, usize::from(!fwd0)), slot_map: id_map.clone(), nd: nd0 }
                        }
                        Cut::Split { node, new_edge, op } => {
                            has_real_split = true;
                            pre_ops.push(op);
                            if fwd0 {
                                EndPlan { node, bp: false, outer: (e0, 1, *slot), host: (new_edge, 0), slot_map: id_map.clone(), nd: nd0 }
                            } else {
                                EndPlan { node, bp: false, outer: (new_edge, 0, *slot), host: (e0, 1), slot_map: id_map.clone(), nd: nd0 }
                            }
                        }
                    }
                }
                XoEnd::Node { node, outer_edge, outer_w, outer_slot, slot_map } => {
                    let bp = self.w.net.host_at(*node, *outer_edge).is_some();
                    EndPlan { node: *node, bp, outer: (*outer_edge, *outer_w as usize, *outer_slot), host: (e0, usize::from(!fwd0)), slot_map: slot_map.clone(), nd: node_data_of(&self.w.net, *node) }
                }
            };
            let e_last = req.segs[m - 1].edge;
            let fwd_last = req.segs[m - 1].fwd;
            let end1 = match &req.ends[1] {
                XoEnd::Split { s, slot, .. } => {
                    let nd1 = end_nd[1].clone().unwrap();
                    let c1 = match self.cut_at(e_last, *s, nd1.clone(), end_at[1], None, &mut next_id, &mut nodes, &mut edges) {
                        Ok(c) => c,
                        Err(err) => {
                            self.release(&nodes, &edges);
                            return Err(err);
                        }
                    };
                    match c1 {
                        Cut::Reuse(bn) => EndPlan { node: bn, bp: true, outer: (e_last, usize::from(!fwd_last), *slot), host: (e_last, usize::from(fwd_last)), slot_map: id_map, nd: node_data_of(&self.w.net, bn) },
                        Cut::Plan { node, host, remap, ops } => {
                            pre_ops.extend(ops);
                            plans.push(remap);
                            bp_hosts.insert(e_last, host);
                            EndPlan { node, bp: true, outer: (e_last, usize::from(!fwd_last), *slot), host: (e_last, usize::from(fwd_last)), slot_map: id_map, nd: nd1 }
                        }
                        Cut::Split { node, new_edge, op } => {
                            has_real_split = true;
                            pre_ops.push(op);
                            if fwd_last {
                                EndPlan { node, bp: false, outer: (new_edge, 0, *slot), host: (e_last, 1), slot_map: id_map, nd: nd1 }
                            } else {
                                EndPlan { node, bp: false, outer: (e_last, 1, *slot), host: (new_edge, 0), slot_map: id_map, nd: nd1 }
                            }
                        }
                    }
                }
                XoEnd::Node { node, outer_edge, outer_w, outer_slot, slot_map } => {
                    let bp = self.w.net.host_at(*node, *outer_edge).is_some();
                    EndPlan { node: *node, bp, outer: (*outer_edge, *outer_w as usize, *outer_slot), host: (e_last, usize::from(fwd_last)), slot_map: slot_map.clone(), nd: node_data_of(&self.w.net, *node) }
                }
            };
            (end0, end1)
        };
        let single = self.w.net.alloc_edge();
        edges.push(single);

        // 5. Read pre-wiring EdgeData/conns; sketch only when a real `Op::Split` fell back (never on the blueprint path).
        let inv = if !has_real_split {
            None
        } else {
            match self.w.sketch(Op::Batch(pre_ops.clone()), false) {
                Ok(inv) => Some(inv),
                Err(_) => {
                    self.release(&nodes, &edges);
                    return Err(Issue::SplitPoint { edge: e_first });
                }
            }
        };
        let read = {
            let net = &self.w.net;
            let mut need_edges = vec![];
            for end in [&end0, &end1] {
                if !end.bp {
                    need_edges.extend([end.outer.0, end.host.0]);
                }
            }
            need_edges.sort_unstable();
            need_edges.dedup();
            let mut emap = std::collections::BTreeMap::new();
            let mut ok = true;
            let edge_rec = |q: u32| (!has_real_split).then(|| bp_hosts.get(&q)).flatten().cloned().or_else(|| net.edge_data(q));
            for q in need_edges {
                match edge_rec(q) {
                    Some(d) => {
                        emap.insert(q, (d, false));
                    }
                    None => ok = false,
                }
            }
            if ok {
                let conns_a = if net.node_ok(end0.node) { net.conns_at(end0.node).to_vec() } else { vec![] };
                let conns_b = if net.node_ok(end1.node) { net.conns_at(end1.node).to_vec() } else { vec![] };
                Some((emap, conns_a, conns_b))
            } else {
                None
            }
        };
        if let Some(inv) = inv {
            self.w.unsketch(inv);
        }
        let Some((mut emap, mut conns_a, mut conns_b)) = read else {
            self.release(&nodes, &edges);
            return Err(Issue::SplitPoint { edge: e_first });
        };

        // 6. Wire both endpoint nodes (preserving existing links/conns on scissors nodes) and build the crossover single.
        let single_id = next_id;
        next_id += 2;
        wire_crossover_end(&self.w.net, &bp_hosts, &mut emap, &mut conns_a, &mut next_id, end0.node, end0.bp, end0.outer.0, end0.outer.1, end0.host.0, end0.host.1, &end0.slot_map, end0.outer.2, single_id);
        wire_crossover_end(&self.w.net, &bp_hosts, &mut emap, &mut conns_b, &mut next_id, end1.node, end1.bp, end1.outer.0, end1.outer.1, end1.host.0, end1.host.1, &end1.slot_map, end1.outer.2, single_id + 1);
        let pis = single_verts[1..single_verts.len() - 1].to_vec();
        let data = crossover_single_data(end0.node, end1.node, pis, single_id, off_a, off_b, 0, built, single_kind, ramp);
        let verts = self.crossover_s_along(&single_fit.pieces, single_fit.len, [end0.nd.level, end1.nd.level], [off_a, off_b]);

        let mut ops = super::draw::order_cut_ops(&self.w.net, pre_ops, &plans);
        for (id, (d, dirty)) in emap {
            if dirty {
                ops.push(Op::Edge { id, data: Some(d) });
            }
        }
        ops.extend(Op::lay(single, data));
        ops.push(Op::Conns { node: end0.node, conns: conns_a });
        ops.push(Op::Conns { node: end1.node, conns: conns_b });

        Ok(PlannedCrossover {
            ops,
            verts,
            nodes,
            edges,
            single,
            single_end0: single_id,
            ends: [(end0.node, [end0.nd.x, end0.nd.y]), (end1.node, [end1.nd.x, end1.nd.y])],
            halves: vec![],
            halves_data: vec![],
        })
    }
}
