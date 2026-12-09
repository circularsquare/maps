//! Pending geometry moves for constructed track and stations (T-4864).
//!
//! Moving a constructed curve, node or station holds the new layout in `MovePlan` while the laid
//! network stays live (trains keep running, demand does not re-solve). Construct applies connected
//! move groups atomically in place (same IDs, lines keep their stops and paths) and charges Option A
//! pricing; Discard or Undo cancels cleanly.

use super::*;
use crate::track::world::Op;
use std::collections::{BTreeMap, BTreeSet};

/// Held geometry moves waiting for Construct.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MovePlan {
    /// Built nodes with planned coordinates and level.
    pub nodes: BTreeMap<u32, (f64, f64, Lv)>,
    /// Edges touching a moved node or reshaped built edges: planned PIs and track kind
    /// (e.g. `StreetTram` -> `Tram`).
    pub edges: BTreeMap<u32, (Vec<Pi>, TrackKind)>,
    /// Built anchor stations with planned chainage `mid` on their piece.
    pub anchors: BTreeMap<u32, f64>,
    /// Connected move-group roots switched off (excluded from Construct and quote).
    pub off: BTreeSet<u32>,
}

/// One connected component of `MovePlan`, constructed or discarded atomically.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MoveGroup {
    /// Canonical opaque group id: `node_id << 1` when the group has moved nodes or anchors,
    /// `(edge_id << 1) | 1` for edge-only groups.
    pub root: u32,
    pub nodes: Vec<u32>,
    pub edges: Vec<u32>,
    pub anchors: Vec<u32>,
    pub off: bool,
}

impl MovePlan {
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty() && self.edges.is_empty() && self.anchors.is_empty()
    }

    /// Whether node `n` (or any edge/anchor at it) is part of a pending move.
    pub fn touches_node(&self, net: &Network, n: u32) -> bool {
        if self.is_empty() || !net.node_ok(n) {
            return false;
        }
        if self.nodes.contains_key(&n) || self.anchors.contains_key(&n) {
            return true;
        }
        if let Some((e, _)) = net.anchor_of(n) {
            if self.edges.contains_key(&e) {
                return true;
            }
        }
        net.node_ports[n as usize].ends().iter().any(|&c| self.edges.contains_key(&(c >> 1)))
    }

    /// Whether edge `e` (or its endpoints or any anchor on it) is part of a pending move.
    pub fn touches_edge(&self, net: &Network, e: u32) -> bool {
        if self.is_empty() || !net.edge_ok(e) {
            return false;
        }
        if self.edges.contains_key(&e) {
            return true;
        }
        let ei = e as usize;
        if self.nodes.contains_key(&net.edge_a[ei]) || self.nodes.contains_key(&net.edge_b[ei]) {
            return true;
        }
        net.stops_cut_on(e).any(|m| self.anchors.contains_key(&m))
    }

    /// Connected components of live items in `MovePlan`, sorted by `root`.
    pub fn groups(&self, net: &Network) -> Vec<MoveGroup> {
        if self.is_empty() {
            return vec![];
        }
        let nodes: Vec<u32> = self.nodes.keys().copied().filter(|&n| net.node_ok(n)).collect();
        let edges: Vec<u32> = self.edges.keys().copied().filter(|&e| net.edge_ok(e)).collect();
        let anchors: Vec<u32> = self
            .anchors
            .keys()
            .copied()
            .filter(|&m| net.node_ok(m) && net.anchor_of(m).is_some())
            .collect();
        let total = nodes.len() + edges.len() + anchors.len();
        if total == 0 {
            return vec![];
        }
        let mut parent: Vec<usize> = (0..total).collect();
        fn find(p: &mut [usize], mut x: usize) -> usize {
            while p[x] != x {
                p[x] = p[p[x]];
                x = p[x];
            }
            x
        }
        let union = |p: &mut [usize], a: usize, b: usize| {
            let (ra, rb) = (find(p, a), find(p, b));
            if ra != rb {
                p[ra] = rb;
            }
        };
        let n_off = 0usize;
        let e_off = nodes.len();
        let a_off = nodes.len() + edges.len();

        // Connect each planned edge to any moved endpoint in `nodes`.
        for (ei, &e) in edges.iter().enumerate() {
            let (a, b) = (net.edge_a[e as usize], net.edge_b[e as usize]);
            if let Ok(ni) = nodes.binary_search(&a) {
                union(&mut parent, e_off + ei, n_off + ni);
            }
            if let Ok(ni) = nodes.binary_search(&b) {
                union(&mut parent, e_off + ei, n_off + ni);
            }
        }
        // Connect each planned anchor to its piece if that piece is in `edges`.
        for (ai, &m) in anchors.iter().enumerate() {
            if let Some((e, _)) = net.anchor_of(m) {
                if let Ok(ei) = edges.binary_search(&e) {
                    union(&mut parent, a_off + ai, e_off + ei);
                }
            }
        }

        let mut buckets: BTreeMap<usize, (Vec<u32>, Vec<u32>, Vec<u32>)> = BTreeMap::new();
        for (i, &n) in nodes.iter().enumerate() {
            buckets.entry(find(&mut parent, n_off + i)).or_default().0.push(n);
        }
        for (i, &e) in edges.iter().enumerate() {
            buckets.entry(find(&mut parent, e_off + i)).or_default().1.push(e);
        }
        for (i, &m) in anchors.iter().enumerate() {
            buckets.entry(find(&mut parent, a_off + i)).or_default().2.push(m);
        }

        let mut out: Vec<MoveGroup> = buckets
            .into_values()
            .map(|(mut gn, mut ge, mut ga)| {
                gn.sort_unstable();
                ge.sort_unstable();
                ga.sort_unstable();
                let root = if let Some(&n) = gn.first() {
                    n << 1
                } else if let Some(&m) = ga.first() {
                    m << 1
                } else {
                    (ge[0] << 1) | 1
                };
                MoveGroup { root, off: self.off.contains(&root), nodes: gn, edges: ge, anchors: ga }
            })
            .collect();
        out.sort_by_key(|g| g.root);
        out
    }

    /// Subset of `self` containing only groups that are active (not `off`), or if `only_roots` is
    /// `Some`, only those groups whose `root` is in `only_roots`.
    pub fn subset(&self, net: &Network, only_roots: Option<&[u32]>, include_off: bool) -> MovePlan {
        let mut out = MovePlan::default();
        for g in self.groups(net) {
            if !include_off && g.off {
                continue;
            }
            if let Some(roots) = only_roots {
                if !roots.contains(&g.root) {
                    continue;
                }
            }
            for n in g.nodes {
                if let Some(&v) = self.nodes.get(&n) {
                    out.nodes.insert(n, v);
                }
            }
            for e in g.edges {
                if let Some(v) = self.edges.get(&e) {
                    out.edges.insert(e, v.clone());
                }
            }
            for m in g.anchors {
                if let Some(&v) = self.anchors.get(&m) {
                    out.anchors.insert(m, v);
                }
            }
            if g.off {
                out.off.insert(g.root);
            }
        }
        out
    }

    /// Copy of `self` with every group whose `root` is in `roots` removed.
    pub fn without_roots(&self, net: &Network, roots: &[u32]) -> MovePlan {
        let mut out = MovePlan::default();
        for g in self.groups(net) {
            if roots.contains(&g.root) {
                continue;
            }
            for n in g.nodes {
                if let Some(&v) = self.nodes.get(&n) {
                    out.nodes.insert(n, v);
                }
            }
            for e in g.edges {
                if let Some(v) = self.edges.get(&e) {
                    out.edges.insert(e, v.clone());
                }
            }
            for m in g.anchors {
                if let Some(&v) = self.anchors.get(&m) {
                    out.anchors.insert(m, v);
                }
            }
            if g.off {
                out.off.insert(g.root);
            }
        }
        out
    }

    /// Copy of `self` with group `root` removed.
    pub fn without_group(&self, net: &Network, root: u32) -> MovePlan {
        self.without_roots(net, &[root])
    }

    /// Drop any entries referencing dead nodes/edges or stale `off` roots.
    pub fn prune(&mut self, net: &Network) {
        self.nodes.retain(|&n, _| net.node_ok(n));
        self.edges.retain(|&e, _| net.edge_ok(e));
        self.anchors.retain(|&m, _| net.node_ok(m) && net.anchor_of(m).is_some());
        let live_roots: BTreeSet<u32> = self.groups(net).into_iter().map(|g| g.root).collect();
        self.off.retain(|r| live_roots.contains(r));
    }

    /// Collect the `(nodes, edges, anchors)` belonging to any currently switched-off move group.
    pub fn off_items(&self, net: &Network) -> (BTreeSet<u32>, BTreeSet<u32>, BTreeSet<u32>) {
        let mut out = (BTreeSet::new(), BTreeSet::new(), BTreeSet::new());
        if self.off.is_empty() {
            return out;
        }
        for g in self.groups(net) {
            if g.off {
                out.0.extend(g.nodes);
                out.1.extend(g.edges);
                out.2.extend(g.anchors);
            }
        }
        out
    }

    /// Re-key `self.off` onto the current group roots matching any previously switched-off item,
    /// dropping stale roots when groups merge, split, or gain a lower-id member.
    pub fn remap_off_from(&mut self, net: &Network, off_items: &(BTreeSet<u32>, BTreeSet<u32>, BTreeSet<u32>)) {
        self.off.clear();
        if off_items.0.is_empty() && off_items.1.is_empty() && off_items.2.is_empty() {
            return;
        }
        for g in self.groups(net) {
            if g.nodes.iter().any(|n| off_items.0.contains(n))
                || g.edges.iter().any(|e| off_items.1.contains(e))
                || g.anchors.iter().any(|m| off_items.2.contains(m))
            {
                self.off.insert(g.root);
            }
        }
    }
}

impl Network {
    /// Convert a `MovePlan` into primitive `Op`s (`Op::Node`, `Op::Edge`, `Op::Station`).
    /// When `include_faces` is true, also applies held `face_plan` sides on built stations so
    /// planned-view validation and spread preview see the combined move + island layout.
    pub fn move_plan_ops(&self, plan: &MovePlan, include_faces: bool) -> Vec<Op> {
        let mut ops = Vec::new();
        for (&n, &(x, y, level)) in &plan.nodes {
            if let Some(mut nd) = self.node_data(n) {
                nd.x = x;
                nd.y = y;
                nd.level = level;
                ops.push(Op::Node { id: n, data: Some(nd) });
            }
        }
        for (&e, (pis, kind)) in &plan.edges {
            if let Some(mut ed) = self.edge_data(e) {
                ed.pis = pis.clone();
                // T-5418b: the stored records stretched onto the reshaped piece, as a frame conversion does (`save/frame.rs`),
                // so each end keeps its value; a piece with none is laid again
                let laid = ed.tracks.eases().is_empty();
                if !laid {
                    let at = |n: u32| {
                        let (x, y, lv) = plan.nodes.get(&n).copied().unwrap_or((self.node_x[n as usize], self.node_y[n as usize], self.node_level[n as usize]));
                        Pi::new(x, y, 0.0, lv)
                    };
                    let mut v: Vec<Pi> = [at(ed.a)].into_iter().chain(pis.iter().copied()).chain([at(ed.b)]).collect();
                    for k in 1..v.len() {
                        v[k].x = crate::track::frame::near_x(v[k].x, v[k - 1].x);
                    }
                    let (old, new) = (self.edge_len[e as usize], self.fit_edge(e, &v).len);
                    if old > 1e-9 {
                        let scaled = ed.tracks.eases().iter().filter_map(|te| te.scaled_chainage(new / old, new)).collect();
                        ed.tracks.set_eases(scaled);
                    }
                }
                ed.kind = *kind;
                ed.thru.clear();
                if laid { ops.extend(Op::lay(e, ed)) } else { ops.push(Op::Edge { id: e, data: Some(ed) }) }
            }
        }
        let mut faced_done = BTreeSet::new();
        for (&m, &mid) in &plan.anchors {
            if let Some(mut sd) = self.station_data(m) {
                let piece = self.anchor_of(m).map(|a| a.0);
                for a in sd.at.all_mut() {
                    if let PlatformAt::On { along: Where::Mid(x), face, .. } = a {
                        *x = mid;
                        if include_faces {
                            *face = face_planned(*face);
                        }
                    }
                }
                // When the anchor's piece is unchanged, update its node coordinates directly too
                // (when its piece is in `plan.edges`, `anchor_follow_ops` updates it after derive).
                if let Some(e) = piece {
                    if !plan.edges.contains_key(&e) && self.edge_ok(e) {
                        if let Some(nd) = self.node_data(m) {
                            let s = mid.clamp(0.0, self.edge_len[e as usize]);
                            let (x, y, _) = geom::pos_at(self.edge_pieces(e), s);
                            let level = cost::level_of(geom::height_at(self.edge_vert(e), s));
                            ops.push(Op::Node { id: m, data: Some(NodeData { x: quant(x), y: quant(y), level, ..nd }) });
                        }
                    }
                }
                ops.push(Op::Station { node: m, data: Some(sd) });
                faced_done.insert(m);
            }
        }
        if include_faces {
            for n in 0..self.node_count() as u32 {
                if !self.node_ok(n) || !self.station_built(n) || faced_done.contains(&n) {
                    continue;
                }
                if let Some(mut sd) = self.station_data(n) {
                    let has_plan = sd.at.all().any(|p| matches!(p, PlatformAt::On { face, .. } if face_plan(*face) != 0));
                    if has_plan {
                        for p in sd.at.all_mut() {
                            if let PlatformAt::On { face, .. } = p {
                                *face = face_planned(*face);
                            }
                        }
                        ops.push(Op::Station { node: n, data: Some(sd) });
                    }
                }
            }
        }
        ops
    }
}
