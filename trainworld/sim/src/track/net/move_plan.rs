//! Pending geometry moves for constructed track and stations (T-4864).
//!
//! Moving a constructed curve, node or station holds the new layout in `MovePlan` while the laid
//! network stays live (trains keep running, demand does not re-solve). Construct applies connected
//! move groups atomically in place (same IDs, lines keep their stops and paths) and charges Option A
//! pricing; Discard or Undo cancels cleanly.

use super::*;
use crate::track::lateral::q64;
use crate::track::vias::TrackSpot;
use crate::track::world::Op;
use std::collections::{BTreeMap, BTreeSet};

/// A piece's planned corners and ramps.
#[derive(Clone, Debug, PartialEq)]
pub struct PlannedShape {
    pub pis: Vec<Corner>,
    pub ramps: Vec<LaidRamp>,
    /// Dragged by a corner, street tram track no longer follows its street (T-2927): `Network::planned_kind`.
    pub off_street: bool,
}

/// Held geometry moves waiting for Construct.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MovePlan {
    /// Built nodes with planned coordinates and level.
    pub nodes: BTreeMap<u32, (f64, f64, Lv)>,
    /// Edges touching a moved node or reshaped built edges.
    pub edges: BTreeMap<u32, PlannedShape>,
    /// What stands partway along a piece (`Network::place_on_piece`: an anchor station, or the joint of a branch
    /// planned off built track) and moves: its planned chainage there. Trains keep to the one the network holds.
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
    /// Plan piece `e` with these corners and ramps, as track of type `kind`. `net`: as laid, or as this plan has it.
    pub(crate) fn shape(&mut self, net: &Network, e: u32, pis: &[Corner], ramps: &[LaidRamp], kind: TrackKind) {
        let off_street = self.edges.get(&e).is_some_and(|p| p.off_street) || (kind, net.edge_kind[e as usize]) == (TrackKind::Tram, TrackKind::StreetTram);
        self.edges.insert(e, PlannedShape { pis: pis.to_vec(), ramps: ramps.to_vec(), off_street });
    }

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
        if let Some((e, _)) = net.place_on_piece(n) {
            if self.edges.contains_key(&e) {
                return true;
            }
        }
        net.node_ports[n as usize].ends().iter().any(|&c| self.edges.contains_key(&(c >> 1)))
    }

    /// Whether edge `e` (or its endpoints or anything partway along it) is part of a pending move.
    pub fn touches_edge(&self, net: &Network, e: u32) -> bool {
        if self.is_empty() || !net.edge_ok(e) {
            return false;
        }
        if self.edges.contains_key(&e) {
            return true;
        }
        let ei = e as usize;
        if [net.edge_a[ei], net.edge_b[ei]].iter().any(|n| self.nodes.contains_key(n) || self.anchors.contains_key(n)) {
            return true;
        }
        net.stops_cut_on(e).chain(net.joints_on(e)).any(|m| self.anchors.contains_key(&m))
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
            .filter(|&m| net.node_ok(m) && net.place_on_piece(m).is_some())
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

        // Connect each planned edge to any moved endpoint in `nodes`, or in `anchors` for a branch's joint.
        for (ei, &e) in edges.iter().enumerate() {
            for n in [net.edge_a[e as usize], net.edge_b[e as usize]] {
                if let Ok(ni) = nodes.binary_search(&n) {
                    union(&mut parent, e_off + ei, n_off + ni);
                }
                if let Ok(ai) = anchors.binary_search(&n) {
                    union(&mut parent, e_off + ei, a_off + ai);
                }
            }
        }
        // Connect each planned anchor to its piece if that piece is in `edges`.
        for (ai, &m) in anchors.iter().enumerate() {
            if let Some((e, _)) = net.place_on_piece(m) {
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
        self.groups_where(net, |g| (include_off || !g.off) && only_roots.is_none_or(|roots| roots.contains(&g.root)))
    }

    /// Copy of `self` with every group whose `root` is in `roots` removed.
    pub fn without_roots(&self, net: &Network, roots: &[u32]) -> MovePlan {
        self.groups_where(net, |g| !roots.contains(&g.root))
    }

    fn groups_where(&self, net: &Network, keep: impl Fn(&MoveGroup) -> bool) -> MovePlan {
        let mut out = MovePlan::default();
        for g in self.groups(net).into_iter().filter(keep) {
            out.nodes.extend(g.nodes.iter().map(|n| (*n, self.nodes[n])));
            out.edges.extend(g.edges.iter().map(|e| (*e, self.edges[e].clone())));
            out.anchors.extend(g.anchors.iter().map(|m| (*m, self.anchors[m])));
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
        self.anchors.retain(|&m, _| net.node_ok(m) && net.place_on_piece(m).is_some());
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

/// The planned track waiting to move before an edit (`Network::moving`).
pub(crate) struct Moving {
    pieces: Vec<(u32, EdgePlace)>,
    /// Those the edit cuts.
    cut: Vec<PlannedWhole>,
}

type EdgePlace = Option<([(f64, f64, Lv); 2], Vec<Corner>, Vec<LaidRamp>)>;

/// Whether a piece lies where it did: a cut of the track its joint is on rounds
/// the joint's place again, by a millimetre at most.
fn same_place(a: &EdgePlace, b: &EdgePlace) -> bool {
    let near = |p: (f64, f64, Lv), q: (f64, f64, Lv)| (p.0 - q.0).hypot(p.1 - q.1) < 0.05 && p.2 == q.2;
    match (a, b) {
        (Some((a, x, h)), Some((b, y, i))) => near(a[0], b[0]) && near(a[1], b[1]) && x == y && h == i,
        _ => false,
    }
}

/// Where chainage `s` of piece `e`, `len` long, is after `cuts` (piece, new piece, where): on which part, and that part's length.
pub(crate) fn after_cuts(cuts: &[(u32, u32, f64)], e: u32, s: f64, len: f64) -> (u32, f64, f64) {
    cuts.iter().fold((e, s, len), |(e, s, len), &(cut, new, at)| {
        if cut != e {
            (e, s, len)
        } else if s > at {
            (new, s - at, len - at)
        } else {
            (e, s, at)
        }
    })
}

struct PlannedWhole {
    edge: u32,
    ends: [(u32, Option<u32>); 2],
    line: Line,
    off_street: bool,
    /// Its length as laid and as planned, m.
    len: [f64; 2],
    /// Its stations, in order: node, middle as laid and as planned, half its platform, m.
    stops: Vec<(u32, f64, f64, f64)>,
}

impl PlannedWhole {
    /// Laid chainage `s` on the planned shape: a platform's edges stay as far from its middle.
    fn planned(&self, s: f64) -> f64 {
        let mut lo = (0.0, 0.0);
        let edges = self.stops.iter().flat_map(|&(_, at, to, half)| [(at - half, to - half), (at + half, to + half)]);
        for (at, to) in edges.chain([(self.len[0], self.len[1])]) {
            if at >= s && at > lo.0 {
                return lo.1 + (s - lo.0) * (to - lo.1) / (at - lo.0);
            }
            lo = (at, to);
        }
        self.len[1]
    }
}

impl Network {
    /// Whether constructing piece `e` brings the move `g`: `e` or an end of it moves, or it branches off track that does,
    /// whether or not the joint itself moves.
    fn brings(&self, e: u32, g: &MoveGroup) -> bool {
        let has = |v: &[u32], x: u32| v.binary_search(&x).is_ok();
        self.edge_ok(e)
            && (has(&g.edges, e)
                || [self.edge_a[e as usize], self.edge_b[e as usize]]
                    .into_iter()
                    .any(|n| has(&g.nodes, n) || has(&g.anchors, n) || self.blueprint_host(n).is_some_and(|h| has(&g.edges, h.0))))
    }

    /// The moves that constructing `edges` and the stations at `stops` brings, switched off or not.
    pub(crate) fn moves_brought(&self, edges: impl Iterator<Item = u32> + Clone, stops: &[u32]) -> Vec<MoveGroup> {
        let mut groups = self.move_plan.groups(self);
        groups.retain(|g| {
            edges.clone().any(|e| self.brings(e, g))
                || stops.iter().any(|&n| g.nodes.contains(&n) || g.anchors.contains(&n) || self.anchor_of(n).is_some_and(|(e, _)| g.edges.contains(&e)))
        });
        groups
    }

    /// The planned track that would bring a move of `groups`, and all planned track joined to that.
    pub(crate) fn blueprint_joined<'a>(&self, groups: impl IntoIterator<Item = &'a MoveGroup>) -> BTreeSet<u32> {
        let groups: Vec<&MoveGroup> = groups.into_iter().collect();
        if groups.is_empty() {
            return BTreeSet::new();
        }
        let planned = |e: u32| self.edge_ok(e) && !self.edge_built[e as usize];
        let mut next: Vec<u32> = (0..self.edge_count() as u32).filter(|&e| planned(e) && groups.iter().any(|g| self.brings(e, g))).collect();
        let mut out: BTreeSet<u32> = next.iter().copied().collect();
        while let Some(e) = next.pop() {
            for n in [self.edge_a[e as usize], self.edge_b[e as usize]] {
                if self.built_ports(n) == 0 && self.blueprint_host(n).is_none() {
                    next.extend(self.node_ports[n as usize].ends().iter().map(|&c| c >> 1).filter(|&f| planned(f) && out.insert(f)));
                }
            }
        }
        out
    }

    /// What causes problem `i`, one entry each: pieces, any of which being elsewhere would end it. Empty for a problem
    /// that is not about where track lies.
    pub(crate) fn causes(&self, i: &Issue) -> Vec<Vec<u32>> {
        match *i {
            Issue::Geom { edge, .. } | Issue::GroundOverWater { edge, .. } | Issue::WaterTooLong { edge } => vec![vec![edge]],
            Issue::Crossing { e1, e2, .. } | Issue::FlatCrossing { e1, e2, .. } => vec![vec![e1, e2]],
            // (planned track can be off the way of a node because of the planned track it meets there)
            Issue::NodeHeading { node, edge } if self.edge_ok(edge) && !self.edge_built[edge as usize] => vec![self.node_ports[node as usize].ends().iter().map(|&c| c >> 1).collect()],
            Issue::NodeHeading { edge, .. } => vec![vec![edge]],
            Issue::PlatformRoom { node, .. } | Issue::PlatformNotLevel { node } | Issue::NoRoomToSpread { node, .. } | Issue::TrackPlatformBlock { node } | Issue::PlatformCrossing { node } if self.node_ok(node) => self.platform_causes(node, i),
            _ => vec![],
        }
    }

    /// Whether `e` is planned track that `plan` moves: nobody builds it where the network has it.
    pub(crate) fn waits_to_move(&self, plan: &MovePlan, e: u32) -> bool {
        self.edge_ok(e) && !self.edge_built[e as usize] && plan.touches_edge(self, e)
    }

    /// Whether a crossing of `e1` and `e2` is on planned track the map draws elsewhere, where its move puts it.
    pub(crate) fn crosses_unseen(&self, e1: u32, e2: u32) -> bool {
        !self.move_plan.is_empty() && [e1, e2].iter().any(|&e| self.waits_to_move(&self.move_plan, e))
    }

    /// Whether every cause of problem `i` involves planned track of a planned move.
    pub(crate) fn only_moving_blueprint(&self, i: &Issue) -> bool {
        if self.move_plan.is_empty() {
            return false;
        }
        let causes = self.causes(i);
        !causes.is_empty() && causes.iter().all(|c| c.iter().any(|&e| self.waits_to_move(&self.move_plan, e)))
    }

    /// Piece `e`'s end nodes, each with the piece it is a planned branch's joint on: a planned shape fits those alone.
    pub(crate) fn ends_on(&self, e: u32) -> Option<[(u32, Option<u32>); 2]> {
        self.edge_ok(e).then(|| [self.edge_a[e as usize], self.edge_b[e as usize]].map(|n| (n, self.blueprint_host(n).map(|h| h.0))))
    }

    fn edge_place(&self, e: u32) -> EdgePlace {
        let d = self.edge_data(e)?;
        Some(([d.a, d.b].map(|n| (self.node_x[n as usize], self.node_y[n as usize], self.node_level[n as usize])), d.pis, d.ramps))
    }

    /// The planned track waiting to move, before `op`.
    pub(crate) fn moving(&self, op: &Op) -> Moving {
        fn splits(op: &Op, out: &mut BTreeSet<u32>) {
            match op {
                Op::Batch(v) => v.iter().for_each(|o| splits(o, out)),
                Op::Split { edge, .. } => _ = out.insert(*edge),
                _ => {}
            }
        }
        let plan = &self.move_plan;
        let mut near: BTreeSet<u32> = plan.edges.keys().copied().collect();
        for &n in plan.nodes.keys().chain(plan.anchors.keys()).filter(|&&n| self.node_ok(n)) {
            near.extend(self.node_ports[n as usize].ends().iter().map(|&c| c >> 1));
            near.extend(self.place_on_piece(n).map(|p| p.0));
        }
        near.retain(|&e| self.waits_to_move(plan, e));
        let mut cut = BTreeSet::new();
        splits(op, &mut cut);
        let whole = |&edge: &u32| {
            let i = edge as usize;
            let mut stops: Vec<_> = self.stops_cut_on(edge).filter_map(|m| {
                let at = self.anchor_of(m)?.1;
                Some((m, at, plan.anchors.get(&m).copied().unwrap_or(at), self.platform_len(m) as f64 / 2.0))
            }).collect();
            stops.sort_by(|a, b| a.1.total_cmp(&b.1));
            Some(PlannedWhole {
                edge,
                ends: self.ends_on(edge)?,
                len: [self.edge_len[i], self.planned_fit(plan, edge).len],
                line: self.planned_line(plan, edge),
                off_street: plan.edges.get(&edge).is_some_and(|p| p.off_street),
                stops,
            })
        };
        Moving { cut: near.intersection(&cut).filter_map(whole).collect(), pieces: near.into_iter().map(|e| (e, self.edge_place(e))).collect() }
    }

    /// The track in `was` that an edit cut (`cuts`: piece, new piece, where), cut in `plan` too, its parts where the whole
    /// piece was planned. One that can't be cut there has no planned shape any more.
    pub(crate) fn cut_moving(&self, was: &Moving, cuts: &[(u32, u32, f64)], plan: &mut MovePlan) {
        'pieces: for w in &was.cut {
            let (mut rest, mut to, mut parts) = (w.line.clone(), None, vec![]);
            for &(_, new, s) in cuts.iter().filter(|c| c.0 == w.edge) {
                let cut = self.cut_line(&rest, w.planned(s), None, w.edge);
                let Ok((_, first, second, at)) = cut else { continue 'pieces };
                parts.push((new, second, at, to.replace(at)));
                rest = first;
            }
            parts.push((w.edge, rest, 0.0, to));
            let joined = |&(e, _, from, to): &(u32, Line, f64, Option<f64>)| {
                self.ends_on(e).is_none_or(|n| (from > 0.0 || n[0] == w.ends[0]) && (to.is_some() || n[1] == w.ends[1]))
            };
            if !parts.iter().all(joined) {
                continue;
            }
            for (e, line, from, to) in parts.into_iter().filter(|p| self.edge_ok(p.0)) {
                let ends = [(from > 0.0, self.edge_a[e as usize], line.v[0], line.from), (to.is_some(), self.edge_b[e as usize], line.v[line.v.len() - 1], line.to())];
                plan.nodes.extend(ends.into_iter().filter(|n| n.0).map(|(_, n, p, level)| (n, (p.x, p.y, level))));
                plan.edges.insert(e, PlannedShape { pis: line.corners(), ramps: line.ramps, off_street: w.off_street });
                plan.anchors.extend(w.stops.iter().filter(|m| self.anchor_of(m.0).is_some_and(|a| a.0 == e)).map(|m| (m.0, m.2 - from)));
            }
        }
    }

    /// Whether planned track whose move an edit ended without building it causes a problem where it lies, one it was let off
    /// while it waited to move (`only_moving_blueprint`): once stored, Construct takes it for a problem that was there before.
    pub(crate) fn stuck_at_old_place(&self, was: &Moving, cuts: &[(u32, u32, f64)]) -> bool {
        let mut left = BTreeSet::new();
        for (e, place) in &was.pieces {
            let mut parts = BTreeSet::from([*e]);
            for c in cuts {
                if parts.contains(&c.0) {
                    parts.insert(c.1);
                }
            }
            if parts.len() > 1 || same_place(&self.edge_place(*e), place) {
                left.extend(parts.into_iter().filter(|&p| self.edge_ok(p) && !self.edge_built[p as usize] && !self.waits_to_move(&self.move_plan, p)));
            }
        }
        if left.is_empty() {
            return false;
        }
        let nodes: BTreeSet<u32> = left.iter().flat_map(|&e| [self.edge_a[e as usize], self.edge_b[e as usize]].into_iter().chain(self.stops_cut_on(e))).collect();
        let (edges, nodes): (Vec<u32>, Vec<u32>) = (left.iter().copied().collect(), nodes.into_iter().collect());
        let mut issues = self.validate(&edges, &nodes, &[]);
        issues.extend(nodes.iter().filter(|&&n| self.anchor_of(n).is_some() && self.station_faced(n)).filter_map(|&n| {
            if self.station_planned(n) { self.planned_spread(n).1 } else { self.compute_station_spread(n, Default::default()).1 }.err()
        }));
        let stays = |c: &Vec<u32>| c.iter().any(|e| left.contains(e)) && !c.iter().any(|&e| self.waits_to_move(&self.move_plan, e));
        issues.iter().any(|i| self.causes(i).iter().any(stays))
    }

    /// The piece an anchor station or a planned branch's joint stands partway along, and how far along it, m.
    pub(crate) fn place_on_piece(&self, n: u32) -> Option<(u32, f64)> {
        self.blueprint_host(n).map(|(e, _, b)| (e, b.chainage())).or_else(|| self.anchor_of(n))
    }

    /// The joints of the branches planned off built piece `e`, in chainage order.
    pub(crate) fn joints_on(&self, e: u32) -> impl Iterator<Item = u32> + '_ {
        self.edge_recs[e as usize].blueprint_nodes().iter().map(|b| b.node)
    }

    /// Piece `e` with the joints on it where `plan` has them.
    fn joints_planned(&self, plan: &MovePlan, e: u32, data: &mut EdgeData) {
        if self.joints_on(e).any(|n| plan.anchors.contains_key(&n)) {
            let mut nodes = data.tracks.blueprint_nodes().to_vec();
            for b in &mut nodes {
                if let Some(&s) = plan.anchors.get(&b.node) {
                    b.s = q64(s);
                }
            }
            data.tracks.set_blueprint_nodes(nodes);
        }
    }

    /// Piece `e`'s line as `plan` lays it.
    pub(crate) fn planned_line(&self, plan: &MovePlan, e: u32) -> Line {
        let i = e as usize;
        let (pis, ramps) = plan.edges.get(&e).map_or_else(|| (self.pis.get(self.edge_pis[i]), self.laid_ramps(e)), |p| (&p.pis[..], &p.ramps[..]));
        let a = self.edge_a[i];
        let from = self.planned_at(plan, a).map_or(self.node_level[a as usize], |p| p.2);
        let mut v = self.line_points([a, self.edge_b[i]], self.edge_shift[i], pis, |n| self.planned_at(plan, n).map(|p| (p.0, p.1)));
        for k in 1..v.len() {
            v[k].x = crate::track::frame::near_x(v[k].x, v[k - 1].x);
        }
        Line { v, from, ramps: ramps.to_vec() }
    }

    /// Piece `e`'s type as `plan` lays it: its own, or tram track where the plan takes street tram track off its street.
    /// Nobody picks street tram track, so a type picked while the move waits stands.
    pub(crate) fn planned_kind(&self, plan: &MovePlan, e: u32) -> TrackKind {
        match self.edge_kind[e as usize] {
            TrackKind::StreetTram if plan.edges.get(&e).is_some_and(|p| p.off_street) => TrackKind::Tram,
            own => own,
        }
    }

    /// Piece `e`'s shape as `plan` lays it.
    fn planned_fit(&self, plan: &MovePlan, e: u32) -> geom::Fit {
        self.fit_line(&self.planned_line(plan, e))
    }

    /// Where `plan` puts node `n`, None where it stays: a joint goes to its place along its piece as the plan lays that.
    pub(crate) fn planned_at(&self, plan: &MovePlan, n: u32) -> Option<(f64, f64, Lv)> {
        plan.nodes.get(&n).copied().or_else(|| {
            let (e, _, b) = self.blueprint_host(n)?;
            let at = plan.anchors.get(&n);
            if at.is_none() && !plan.edges.contains_key(&e) {
                return None;
            }
            let f = self.planned_fit(plan, e);
            let s = at.map_or(b.chainage(), |&s| s).clamp(0.0, f.len);
            let (x, y, _) = geom::pos_at(&f.pieces, s);
            Some((quant(x), quant(y), cost::level_of(geom::height_at(&f.vert, s))))
        })
    }

    /// The pieces a rail line has a waypoint on.
    pub(crate) fn waypoint_pieces(&self) -> BTreeSet<u32> {
        let lines = (0..self.line_count() as u32).filter(|&l| self.line_ok(l));
        lines.flat_map(|l| self.circuit(l).all_vias().map(|(_, _, v)| v.piece)).collect()
    }

    /// T-8366: each waypoint on a reshaped piece (`shapes`, with its new fit) goes to the point of the new track nearest
    /// where it stood. It stays on its side of the stations and branch ends on its track, where `ops` puts them, and
    /// behind or ahead of its line's other waypoints there.
    pub(crate) fn waypoints_stay(&self, ops: &[Op], shapes: &[(u32, &geom::Fit)]) -> Vec<Op> {
        fn placed(ops: &[Op], at: &mut BTreeMap<u32, f64>) {
            for op in ops {
                match op {
                    Op::Batch(v) => placed(v, at),
                    Op::Station { node, data: Some(d) } => at.extend(d.at.all().find_map(|PlatformAt::On { along, .. }| along.mid()).map(|s| (*node, s))),
                    Op::Edge { data: Some(d), .. } => at.extend(d.tracks.blueprint_nodes().iter().map(|b| (b.node, b.chainage()))),
                    _ => {}
                }
            }
        }
        let shape = |v: &TrackSpot| shapes.iter().find(|p| p.0 == v.piece).map(|p| p.1);
        let (mut now, mut out) = (BTreeMap::new(), vec![]);
        placed(ops, &mut now);
        for l in (0..self.line_count() as u32).filter(|&l| self.line_ok(l)) {
            let mut spots: Vec<TrackSpot> = self.circuit(l).all_vias().map(|v| v.2).filter(|v| shape(v).is_some()).collect();
            spots.sort_by(|v, w| (v.piece, v.key).cmp(&(w.piece, w.key)).then(v.s.total_cmp(&w.s)));
            let mut to: Vec<(TrackSpot, f32)> = vec![];
            for v in spots {
                let (Some(fit), was) = (shape(&v), v.s as f64) else { continue };
                let stations = self.stops_cut_on(v.piece).filter(|&n| self.anchor_keys(n, v.piece).contains(&v.key));
                let joints = self.edge_recs[v.piece as usize].blueprint_nodes().iter().filter(|b| b.ends.iter().any(|e| e.0 == v.key));
                let beside = stations.filter_map(|n| Some((n, self.anchor_of(n)?.1))).chain(joints.map(|b| (b.node, b.chainage())));
                let (mut lo, mut hi) = (0.0f64, fit.len);
                for (n, old) in beside {
                    // (clear of it, or on its cut the waypoint would count as before it)
                    let (new, room) = (now.get(&n).copied().unwrap_or(old), (was - old).abs().min(CUT_ROOM));
                    if old <= was { lo = lo.max(new + room) }
                    if old >= was { hi = hi.min(new - room) }
                }
                if let Some((_, s)) = to.last().filter(|(w, _)| (w.piece, w.key) == (v.piece, v.key)) {
                    lo = lo.max(*s as f64);
                }
                let (x, y) = self.via_xy(&v);
                let x0 = fit.pieces.first().map_or(0.0, |p| p.x0);
                let s = geom::project(&fit.pieces, crate::track::frame::near_x(x, x0), y).0.min(hi).max(lo).min(fit.len);
                to.push((v, if (s - was).abs() <= 0.001 { v.s } else { s as f32 }));
            }
            if to.iter().any(|(v, s)| v.s != *s) {
                let Some(mut d) = self.line_data(l) else { continue };
                d.circuit.each_spot(|v| if let Some(t) = to.iter().find(|t| t.0 == *v) { v.s = t.1 });
                out.push(Op::CarryLine { id: l, data: Some(d) });
            }
        }
        out
    }

    /// Whether `plan` moves piece `e` whole: its ends and corners all by one step.
    fn rides_whole(&self, plan: &MovePlan, e: u32) -> bool {
        let i = e as usize;
        let (old, new) = (self.pis.get(self.edge_pis[i]), plan.edges.get(&e).map_or(&[][..], |p| &p.pis[..]));
        let mut by = [self.edge_a[i], self.edge_b[i]].into_iter().map(|n| {
            let was = (self.node_x[n as usize], self.node_y[n as usize]);
            let to = self.planned_at(plan, n).map_or(was, |p| (p.0, p.1));
            (crate::track::frame::near_x(to.0, was.0) - was.0, to.1 - was.1)
        }).chain(old.iter().zip(new).map(|(was, to)| (crate::track::frame::near_x(to.x, was.x) - was.x, to.y - was.y)));
        let first = by.next().unwrap_or_default();
        old.len() == new.len() && by.all(|d| (d.0 - first.0).hypot(d.1 - first.1) < 0.01)
    }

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
        for (&e, to) in &plan.edges {
            if let Some(mut ed) = self.edge_data(e) {
                (ed.pis, ed.ramps, ed.kind) = (to.pis.clone(), to.ramps.clone(), self.planned_kind(plan, e));
                self.joints_planned(plan, e, &mut ed);
                // T-5418b: the stored records stretched onto the reshaped piece, as a frame conversion does (`save/frame.rs`),
                // so each end keeps its value; a piece with none is laid again
                let laid = ed.tracks.eases().is_empty();
                if !laid {
                    ed.tracks.rescale_eases(self.edge_len[e as usize], self.planned_fit(plan, e).len);
                }
                if laid { ops.extend(Op::lay(e, ed)) } else { ops.push(Op::Edge { id: e, data: Some(ed) }) }
            }
        }
        // A joint slid along a piece the plan leaves as it is.
        let slid: BTreeSet<u32> = plan.anchors.keys().filter_map(|&n| Some(self.blueprint_host(n)?.0)).filter(|e| !plan.edges.contains_key(e)).collect();
        for &e in &slid {
            if let Some(mut ed) = self.edge_data(e) {
                self.joints_planned(plan, e, &mut ed);
                ops.push(Op::Edge { id: e, data: Some(ed) });
            }
        }
        for n in plan.edges.keys().filter(|&&e| self.edge_ok(e)).chain(&slid).flat_map(|&e| self.joints_on(e)) {
            if let (Some((x, y, level)), Some(nd)) = (self.planned_at(plan, n), self.node_data(n)) {
                ops.push(Op::Node { id: n, data: Some(NodeData { x, y, level, ..nd }) });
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
        if !plan.edges.is_empty() {
            let held = self.waypoint_pieces();
            let fits: Vec<(u32, geom::Fit)> = plan.edges.keys().filter(|&&e| held.contains(&e) && self.edge_ok(e) && !self.rides_whole(plan, e)).map(|&e| (e, self.planned_fit(plan, e))).collect();
            ops.extend(self.waypoints_stay(&ops, &fits.iter().map(|(e, f)| (*e, f)).collect::<Vec<_>>()));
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
                            let PlatformAt::On { face, .. } = p;
                            *face = face_planned(*face);
                        }
                        ops.push(Op::Station { node: n, data: Some(sd) });
                    }
                }
            }
        }
        ops
    }
}
