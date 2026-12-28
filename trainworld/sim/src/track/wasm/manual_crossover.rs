//! How every crossover, drawn or laid by the game, and every drawn tail merge cuts and joins the track it links, and
//! the planning of a crossover along a 1+ piece bundle chain (`TrackApi::plan_manual_crossover`).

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
        /// For each slot `0..n` of `outer_edge`, the continuing slot on the adjacent host piece at `node`; none for a
        /// merge, which leaves the pairs already there.
        slot_map: Vec<usize>,
    },
}

/// Request describing a manual crossover along a 1+ piece bundle chain (`TrackApi::plan_manual_crossover`).
pub(in crate::track::wasm) struct ManualCrossoverReq {
    pub segs: Vec<ChainSeg>,
    pub ends: [XoEnd; 2],
    /// The crossover's own way: 0 (single track's default) where drawn, 3 (set to both) where the game lays it.
    pub way: u8,
    /// How near its own tracks' platforms it may lie.
    pub fit: Fit,
}

impl ManualCrossoverReq {
    /// How far left of the first piece's line, looking along the crossover, the track linked at each end lies. `at`:
    /// where a mid-piece end's cut snaps to, if known.
    pub fn offs(&self, net: &Network, at: [Option<f64>; 2]) -> [f64; 2] {
        let last = self.segs.len() - 1;
        let [a, b] = [0, 1].map(|k| {
            let seg = self.segs[k * last];
            match self.ends[k] {
                XoEnd::Split { edge, s, slot } => {
                    let key = net.edge_recs[edge as usize].recs()[slot].key;
                    net.track_off_at(edge, key, at[k].unwrap_or(s)).on_copy(seg.fwd).own_line_m()
                }
                XoEnd::Node { node, outer_edge, outer_w, outer_slot, .. } => {
                    let (key, outer) = (net.edge_recs[outer_edge as usize].recs()[outer_slot].key, outer_edge << 1 | outer_w);
                    let o = net.track_off_at(outer_edge, key, net.port_s(node, outer));
                    // From the line of the stretch the single is laid along, looking along the single.
                    let w = u32::from((k == 0) != seg.fwd);
                    net.off_across(node, outer, o, seg.edge << 1 | w).on_copy(seg.fwd).own_line_m()
                }
            }
        });
        [a, b + net.line_asides(self.segs.iter().map(|s| (s.edge, s.fwd)))[last]]
    }
}

/// Refuses a single along `len` m of `segs` that has no room to cross between tracks `offs` apart at the kinds' tightest
/// curve, or no gap to cross.
pub(in crate::track::wasm) fn xo_room(net: &Network, segs: &[ChainSeg], offs: [f64; 2], len: f64) -> Result<(), Issue> {
    let d = (offs[1] - offs[0]).abs();
    let r_min = segs.iter().map(|s| net.edge_kind[s.edge as usize].spec().min_radius).fold(0.0f64, f64::max);
    if d <= 0.5 || len < min_radius_s_len(d, r_min) - 1e-6 {
        return Err(Issue::NoRoomForCrossover { edge: segs[0].edge });
    }
    Ok(())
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

/// Where a planned crossover meets the track it links, at one of its two nodes.
pub(super) struct XoMeet {
    pub node: u32,
    /// The node is a planned junction, so its host keeps its own end ids there.
    bp: bool,
    /// The track end beyond the node that the single links to: piece, end, slot.
    outer: (u32, usize, usize),
    /// The piece end the single runs beside.
    host: (u32, usize),
    /// For each slot of `outer`'s piece, the slot carrying it on along `host`'s.
    slot_map: Vec<usize>,
    at: [f64; 2],
}

/// How a crossover cuts the track it links.
#[derive(Clone, Copy)]
pub(in crate::track::wasm) enum XoCut {
    /// Always split.
    Real,
    /// A planned junction on built track, split only where `cut_at` can't add one.
    Planned,
    /// Cut as `Planned`, for a merge onto single track. It leaves the joins it finds: a single linked by hand takes its
    /// way only from doubles it is linked to (`link_vote`).
    Merge,
}

/// The cuts one crossover makes, and what they allocated.
pub(super) struct XoCuts {
    how: XoCut,
    pub nodes: Vec<u32>,
    pub edges: Vec<u32>,
    ops: Vec<Op>,
    plans: Vec<crate::track::world::TrackRemap>,
    /// Built pieces as their new planned junctions leave them.
    hosts: std::collections::BTreeMap<u32, EdgeData>,
    /// The last real split, as `PriorCut::Split`.
    split: Option<(u32, f64, u32)>,
    next_id: u32,
}

impl XoCuts {
    pub fn new(net: &Network, how: XoCut) -> Self {
        Self { how, nodes: vec![], edges: vec![], ops: vec![], plans: vec![], hosts: Default::default(), split: None, next_id: net.next_end }
    }
}

/// The single a planned crossover lays.
pub(super) struct XoSingle {
    pub verts: Vec<Pi>,
    pub line: Line,
    pub offs: [f64; 2],
    pub way: u8,
    pub built: bool,
    pub kind: TrackKind,
    pub ramp: u16,
    /// Its host's at the host's own node, as its line is a copy of the host's.
    pub shift: [EndShift; 2],
}

/// Wire one endpoint of a crossover: at a planned junction, read the host track's end id from
/// `bp_hosts` / `end_id_at` and write nothing on the host; at a real node, ensure every slot of `m.outer`
/// and `m.host` there has `Join::Link` (for a merge, only that none is `Join::Loose`) and a nonzero end id (preserving
/// any existing ids and pairs on scissors/existing nodes), pair each slot of `m.outer` with its continuing slot on `m.host`,
/// and pair the linked track with `single_end_id`.
fn wire_crossover_end(
    net: &Network,
    how: XoCut,
    bp_hosts: &std::collections::BTreeMap<u32, EdgeData>,
    edges: &mut std::collections::BTreeMap<u32, (EdgeData, bool)>,
    conns: &mut Vec<(u32, u32)>,
    next_id: &mut u32,
    m: &XoMeet,
    single_end_id: u32,
) {
    let mut add_pair = |x: u32, y: u32| {
        let p = (x.min(y), x.max(y));
        if !conns.contains(&p) {
            conns.push(p);
        }
    };
    let (outer_e, outer_w, outer_slot) = m.outer;
    if m.bp {
        let key = net.edge_recs[outer_e as usize].recs()[outer_slot].key;
        let xo_oid = bp_hosts
            .get(&outer_e)
            .and_then(|d| d.tracks.blueprint_nodes().iter().find(|b| b.node == m.node))
            .map_or_else(|| net.end_id_at(m.node, outer_e, key, outer_w), |b| b.end_id(key, outer_w));
        add_pair(xo_oid, single_end_id);
        return;
    }
    let mut ensure = |(e, w): (u32, usize), slot: usize| -> u32 {
        let (d, dirty) = edges.get_mut(&e).expect("crossover endpoint edge loaded");
        let rec = &mut d.tracks.recs_mut()[slot];
        let join = match (how, rec.join[w]) {
            (XoCut::Merge, Join::Loose) => Join::Auto,
            (XoCut::Merge, found) => found,
            _ => Join::Link,
        };
        if rec.join[w] != join {
            rec.join[w] = join;
            *dirty = true;
        }
        if rec.end[w] == 0 {
            rec.end[w] = *next_id;
            *next_id += 1;
            *dirty = true;
        }
        rec.end[w]
    };
    for (s, &hs) in m.slot_map.iter().enumerate() {
        let oid = ensure((outer_e, outer_w), s);
        let hid = ensure(m.host, hs);
        add_pair(oid, hid);
    }
    add_pair(ensure((outer_e, outer_w), outer_slot), single_end_id);
}

impl TrackApi {
    /// T-5121 Stage 3: plan a manually drawn crossover (adjacent, non-adjacent, multi-piece, existing-node, or scissors)
    /// along `req.segs`. Tightness is bounded only by the track kind's minimum curve radius (`min_radius`), reusing
    /// `NoRoomForCrossover`, and the single is centred at its two linked tracks' midpoint (`TrackRec::off`).
    pub(in crate::track::wasm) fn plan_manual_crossover(&mut self, req: &ManualCrossoverReq, built: bool) -> Result<PlannedCrossover, Issue> {
        let net = &self.w.net;
        if req.segs.is_empty() {
            return Err(Issue::NoSuchEdge { edge: u32::MAX });
        }
        let e_first = req.segs[0].edge;
        if !req.segs.iter().all(|s| net.edge_ok(s.edge)) {
            return Err(Issue::NoSuchEdge { edge: e_first });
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
                    return Err(Issue::Crossing { e1: s, e2: e_first, x: mx, y: my, overlap: true });
                }
            }
        }

        // 1. Pre-snap platform overlap (`CrossoverOnPlatform` takes precedence over `SplitPoint`, T-5156 / T-5173).
        let busy_per: Vec<Vec<(f64, f64)>> = req.segs.iter().map(|s| net.busy_spans(s.edge, Some(s.slots), req.fit, false)).collect();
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
                return Err(Issue::SplitPoint { edge, what: Placing::Crossover });
            }
            let (nd, at) = net.split_joint(edge, s).map_err(|i| i.placing(Placing::Crossover))?;
            if at < SPLIT_ROOM - 1e-6 || at > len - SPLIT_ROOM + 1e-6 {
                return Err(Issue::SplitPoint { edge, what: Placing::Crossover });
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
            return Err(Issue::SplitRamp { edge: e_first, what: Placing::Crossover });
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
                return Err(Issue::SplitRamp { edge: seg.edge, what: Placing::Crossover });
            }
            if i + 1 < m {
                let mid_n = net.end_node(seg.edge, seg.fwd as u32);
                if net.node_level[mid_n as usize] != end_lv[0] {
                    return Err(Issue::SplitRamp { edge: seg.edge, what: Placing::Crossover });
                }
            }
            seg_spans.push((s0_at, s1_at));
            total_len += (s1_at - s0_at).max(0.0);
        }

        // 3. Curvature-based length check (reusing `NoRoomForCrossover`, no artificial length floor).
        let offs = req.offs(net, end_at.map(Some));
        xo_room(net, &req.segs, offs, total_len)?;

        let snapped = [0, 1].map(|k| end_nd[k].take().map(|nd| (end_at[k], nd)));
        self.lay_along(req, snapped, &seg_spans, offs, built, XoCut::Planned)
    }

    /// Cut the track at both ends of `req` and lay its single between them, along the stretch `spans` gives of each of
    /// its pieces. `snapped`: where each mid-piece end's cut goes, as `split_plan_at` gives it. `offs`: how far left of
    /// the chain (m, looking along the crossover) the track linked at each end lies.
    pub(in crate::track::wasm) fn lay_along(
        &mut self,
        req: &ManualCrossoverReq,
        snapped: [Option<(f64, NodeData)>; 2],
        spans: &[(f64, f64)],
        offs: [f64; 2],
        built: bool,
        how: XoCut,
    ) -> Result<PlannedCrossover, Issue> {
        let what = if matches!(how, XoCut::Merge) { Placing::Branch } else { Placing::Crossover };
        let net = &self.w.net;
        let e_first = req.segs[0].edge;
        let mut parts: Vec<Beside> = Vec::with_capacity(spans.len());
        let asides = net.line_asides(req.segs.iter().map(|s| (s.edge, s.fwd)));
        for ((seg, &(lo, hi)), &aside) in req.segs.iter().zip(spans).zip(&asides) {
            parts.push(Beside::new(net, net.stretch_plan(seg.edge, lo, hi).map_err(|i| i.placing(what))?, !seg.fwd, -aside));
        }
        let line = Beside::joined(net, &parts.iter().collect::<Vec<_>>());
        let fit = net.fit_shape(&line.v);
        let s = XoSingle {
            verts: self.crossover_s_along(&fit.pieces, fit.len, [line.from, line.to()], offs),
            line,
            offs,
            way: req.way,
            built,
            // the slowest host kind (one family, step 1), so a crossover off mixed HSR/regular track stays regular
            kind: req
                .segs
                .iter()
                .map(|s| net.edge_kind[s.edge as usize])
                .min_by(|x, y| x.spec().v_cap_kmh.total_cmp(&y.spec().v_cap_kmh))
                .unwrap_or(net.edge_kind[e_first as usize]),
            ramp: net.edge_ramp[e_first as usize],
            shift: [0, 1].map(|k| {
                let seg = if k == 0 { req.segs[0] } else { *req.segs.last().unwrap() };
                let own = match &req.ends[k] {
                    XoEnd::Node { node, .. } => net.shift_along(*node, seg.edge << 1 | u32::from((k == 0) != seg.fwd), seg.fwd),
                    XoEnd::Split { .. } => EndShift::NONE,
                };
                own.moved(if k == 0 { 0.0 } else { -asides[asides.len() - 1] })
            }),
        };
        let mut cuts = XoCuts::new(net, how);
        let meets = self.cut_ends(&mut cuts, req, snapped).and_then(|m| {
            if m[0].node == m[1].node { Err(Issue::EdgeLoop { edge: e_first }) } else { Ok(m) }
        });
        match meets {
            Ok(meets) => self.join_crossover(cuts, meets, s, e_first).map_err(|i| i.placing(what)),
            Err(err) => {
                self.release(&cuts.nodes, &cuts.edges);
                Err(err.placing(what))
            }
        }
    }

    /// Where each end of `req` meets its bundle, its mid-piece ends cut at `snapped`.
    fn cut_ends(&mut self, cuts: &mut XoCuts, req: &ManualCrossoverReq, mut snapped: [Option<(f64, NodeData)>; 2]) -> Result<[XoMeet; 2], Issue> {
        let last = req.segs.len() - 1;
        let segs = [req.segs[0], req.segs[last]];
        // whether each end is at the high end of the stretch its piece carries
        let high = [!segs[0].fwd, segs[1].fwd];
        let mut meets: [Option<XoMeet>; 2] = [None, None];
        // A cut leaves its piece's id on the low half, so on one piece the lower end is cut first.
        for k in if last == 0 && high[0] { [1, 0] } else { [0, 1] } {
            if let XoEnd::Split { edge, s, slot } = req.ends[k] {
                let snapped = snapped[k].take().expect("a mid-piece end is snapped");
                meets[k] = Some(self.cut_end(cuts, edge, s, snapped, slot, high[k])?);
            }
        }
        let net = &self.w.net;
        for k in 0..2 {
            if let XoEnd::Node { node, outer_edge, outer_w, outer_slot, slot_map } = &req.ends[k] {
                let host = match &meets[1 - k] {
                    Some(m) if last == 0 => (m.host.0, 1 - m.host.1),
                    _ => (segs[k].edge, usize::from(high[k])),
                };
                meets[k] = Some(XoMeet {
                    node: *node,
                    bp: net.host_at(*node, *outer_edge).is_some(),
                    outer: (*outer_edge, *outer_w as usize, *outer_slot),
                    host,
                    slot_map: slot_map.clone(),
                    at: [net.node_x[*node as usize], net.node_y[*node as usize]],
                });
            }
        }
        Ok(meets.map(|m| m.expect("each end is a cut or a node")))
    }

    /// Cut piece `e` at `s` (`snapped` as `split_plan_at` gives it) for a crossover end linked to track `slot` of the
    /// part beyond the cut, the high one where `high`.
    pub(super) fn cut_end(&mut self, cuts: &mut XoCuts, e: u32, s: f64, snapped: (f64, NodeData), slot: usize, high: bool) -> Result<XoMeet, Issue> {
        use super::draw::{Cut, PriorCut};
        let (at, nd) = snapped;
        let slot_map = (0..self.w.net.edge_recs[e as usize].n() as usize).collect();
        let xy = [nd.x, nd.y];
        let prior = match (cuts.hosts.get(&e), cuts.split) {
            (Some(host), _) => cuts.nodes.last().map(|&node| PriorCut::Plan { edge: e, node, host }),
            (None, Some((edge, s, new_edge))) => Some(PriorCut::Split { edge, s, new_edge }),
            (None, None) => None,
        };
        let (outer_w, host_w) = if high { (0, 1) } else { (1, 0) };
        let whole = |node, at| XoMeet { node, bp: true, outer: (e, outer_w, slot), host: (e, host_w), slot_map, at };
        let cut = match cuts.how {
            XoCut::Real => self.split_at(e, s, prior, &mut cuts.nodes, &mut cuts.edges)?,
            XoCut::Planned | XoCut::Merge => self.cut_at(e, s, nd, at, prior, &mut cuts.next_id, &mut cuts.nodes, &mut cuts.edges)?,
        };
        Ok(match cut {
            Cut::Reuse(node) => whole(node, [self.w.net.node_x[node as usize], self.w.net.node_y[node as usize]]),
            Cut::Plan { node, host, remap, ops } => {
                cuts.ops.extend(ops);
                cuts.plans.push(remap);
                cuts.hosts.insert(e, host);
                whole(node, xy)
            }
            Cut::Split { node, new_edge, op } => {
                let Op::Split { edge: low, .. } = op else { unreachable!() };
                cuts.ops.push(op);
                cuts.split = Some((e, s, new_edge));
                let (outer, host) = if high { (new_edge, low) } else { (low, new_edge) };
                XoMeet { bp: false, outer: (outer, outer_w, slot), host: (host, host_w), ..whole(node, xy) }
            }
        })
    }

    /// Lay single `s` between `meets`, already cut: the cuts, the links at both nodes and the single, on piece `e`.
    pub(super) fn join_crossover(&mut self, mut cuts: XoCuts, meets: [XoMeet; 2], s: XoSingle, e: u32) -> Result<PlannedCrossover, Issue> {
        let single = self.w.net.alloc_edge();
        cuts.edges.push(single);
        // Only a real split moves track ends the links read, so only then is anything sketched.
        let inv = match cuts.split.map(|_| self.w.sketch(Op::Batch(cuts.ops.clone()), false)).transpose() {
            Ok(inv) => inv,
            Err(v) => {
                self.release(&cuts.nodes, &cuts.edges);
                return Err(v.into_iter().next().unwrap_or(Issue::SplitPoint { edge: e, what: Placing::Crossover }));
            }
        };
        let net = &self.w.net;
        let split = inv.is_some();
        let pieces: Option<std::collections::BTreeMap<u32, (EdgeData, bool)>> = meets.iter().filter(|m| !m.bp).flat_map(|m| [m.outer.0, m.host.0]).map(|q| {
            let d = cuts.hosts.get(&q).filter(|_| !split).cloned().or_else(|| net.edge_data(q))?;
            Some((q, (d, false)))
        }).collect();
        let mut conns = meets.each_ref().map(|m| if net.node_ok(m.node) { net.conns_at(m.node).to_vec() } else { vec![] });
        // Past the ids the sketch gave out, which the pieces and pairs read from it carry.
        cuts.next_id = cuts.next_id.max(net.next_end);
        if let Some(inv) = inv {
            self.w.unsketch(inv);
        }
        let Some(mut pieces) = pieces else {
            self.release(&cuts.nodes, &cuts.edges);
            return Err(Issue::NoSuchEdge { edge: e });
        };

        let net = &self.w.net;
        let end0 = cuts.next_id;
        cuts.next_id += 2;
        for ((m, conns), end) in meets.iter().zip(&mut conns).zip([end0, end0 + 1]) {
            wire_crossover_end(net, cuts.how, &cuts.hosts, &mut pieces, conns, &mut cuts.next_id, m, end);
        }
        let nodes = meets.each_ref().map(|m| m.node);
        let data = crossover_single_data(nodes[0], nodes[1], s.line, end0, s.offs[0], s.offs[1], s.way, s.built, s.kind, s.ramp, s.shift);
        let mut ops = super::draw::order_cut_ops(net, cuts.ops, &cuts.plans);
        ops.extend(pieces.into_iter().filter(|(_, (_, dirty))| *dirty).map(|(id, (d, _))| Op::Edge { id, data: Some(d) }));
        ops.extend(Op::lay(single, data));
        ops.extend(nodes.into_iter().zip(conns).map(|(node, conns)| Op::Conns { node, conns }));
        Ok(PlannedCrossover {
            ops,
            verts: s.verts,
            nodes: cuts.nodes,
            edges: cuts.edges,
            single,
            single_end0: end0,
            ends: meets.map(|m| (m.node, m.at)),
        })
    }
}
