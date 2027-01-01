//! Pending geometry moves for constructed track and stations (T-4864).
//!
//! Moving a constructed curve, node or station holds the new layout in `MovePlan` while the laid
//! network stays live (trains keep running, demand does not re-solve). Construct applies connected
//! move groups atomically in place (same IDs, lines keep their stops and paths) and charges Option A
//! pricing; Discard or Undo cancels cleanly.

use super::*;
use super::detour::join_box;
use crate::track::frame::wrap_dx;
use crate::track::lateral::q64;
use crate::track::vias::TrackSpot;
use crate::track::world::{join::Beside, JoinPart, Op};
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

/// How far from its rails a waiting move can change what a line draws, m: a platform gives way to the track beside it, and
/// that to the next.
const MOVE_REACH_M: f64 = 300.0;

impl Network {
    /// The groups of the waiting moves within reach of line `l`'s track, by the boxes round its parts and theirs, today and
    /// moved.
    pub(crate) fn moves_near(&self, l: u32) -> Vec<u32> {
        let mine = |e: u32| self.edge_pieces(e).iter().flat_map(part_boxes).map(|b| {
            let m = MOVE_REACH_M * self.k_at(0.5 * (b[1] + b[3]));
            [b[0] - m, b[1] - m, b[2] + m, b[3] + m]
        });
        let path = self.line_path(l).iter().map(|&p| path_edge(p)).chain(self.back_only_edges(l));
        let mine: Vec<[f64; 4]> = path.collect::<BTreeSet<u32>>().into_iter().filter(|&e| self.edge_ok(e)).flat_map(mine).collect();
        let Some(all) = mine.iter().copied().reduce(join_box) else { return vec![] };
        let meet = |a: &[f64; 4], b: &[f64; 4]| {
            wrap_dx(0.5 * (b[0] + b[2] - a[0] - a[2])).abs() <= 0.5 * (b[2] - b[0] + a[2] - a[0]) && b[1] <= a[3] && a[1] <= b[3]
        };
        let hits = |pieces: &[geom::Piece]| pieces.iter().filter(|p| meet(&all, &p.bbox())).flat_map(part_boxes).any(|b| mine.iter().any(|a| meet(a, &b)));
        let near = |e: u32| hits(self.edge_pieces(e)) || hits(&self.planned_fit(&self.move_plan, e).pieces);
        let touched = |g: &MoveGroup| g.edges.iter().any(|&e| near(e)) || g.anchors.iter().filter_map(|&n| self.place_on_piece(n)).any(|(e, _)| near(e));
        self.move_plan.groups(self).into_iter().filter(touched).map(|g| g.root).collect()
    }
}

/// Boxes round the parts of `p`, each 1 km at most: one box round a long diagonal takes in half a city.
fn part_boxes(p: &geom::Piece) -> impl Iterator<Item = [f64; 4]> + '_ {
    let n = (p.plen / 1000.0).ceil().max(1.0);
    (0..n as u32).map(move |i| p.bbox_part(p.plen * f64::from(i) / n, p.plen * f64::from(i + 1) / n))
}

/// Two places or chainages this near are the same one, m: a cut and a join each round to the millimetre.
const SAME_M: f64 = 0.05;

/// The planned track waiting to move, and the track the edit cuts or joins, before it (`Network::moving`).
pub(crate) struct Moving {
    pieces: Vec<(u32, EdgePlace)>,
    wholes: BTreeMap<u32, Whole>,
    /// The edit's cuts (each its joint) and joins in order; a cut's place is known once it is made.
    steps: Vec<Step>,
    pub(crate) crossovers: BTreeSet<u32>,
    /// Whether the edit is a removal, and the pieces it leaves only to hold a platform.
    removal: bool,
    stubs: BTreeSet<u32>,
}

enum Step {
    Cut(u32),
    Join(u32, Vec<JoinPart>),
}

/// What an edit cut or joined (`Network::carry_moves`).
#[derive(Default)]
pub(crate) struct Carried {
    /// The pieces before it.
    pub(crate) from: BTreeSet<u32>,
    /// Those now, and their end nodes, but for track that lost its move.
    pub(crate) parts: BTreeSet<u32>,
    pub(crate) ends: BTreeSet<u32>,
}

type Place = (f64, f64, Lv);
type EdgePlace = Option<([Place; 2], Vec<Corner>, Vec<LaidRamp>)>;

fn near(p: Place, q: Place) -> bool {
    wrap_dx(p.0 - q.0).hypot(p.1 - q.1) < SAME_M && p.2 == q.2
}

/// Whether a piece lies where it did: a cut of the track its joint is on rounds
/// the joint's place again, by a millimetre at most.
fn same_place(a: &EdgePlace, b: &EdgePlace) -> bool {
    match (a, b) {
        (Some((a, x, h)), Some((b, y, i))) => near(a[0], b[0]) && near(a[1], b[1]) && x == y && h == i,
        _ => false,
    }
}

/// A piece as laid and as planned.
#[derive(Clone)]
struct Whole {
    /// Its end nodes, each with its planned place.
    ends: [(u32, Place); 2],
    /// Its planned line.
    line: Line,
    off_street: bool,
    /// Its length as laid, m.
    len: f64,
    /// Whether its own line and its ends stay where they are laid.
    stays: bool,
    /// What stands on it: node, laid and planned chainage, and how near a cut may come (zero for a joint).
    marks: Vec<(u32, f64, f64, f64)>,
}

/// A cut the edit made: piece, new piece, where, and the joint there.
struct Cut {
    e: u32,
    new: u32,
    at: f64,
    node: u32,
}

impl Whole {
    /// Where a cut goes on the planned line, `len` long: the middle of a crossover `2 * half` long, or one cut. A piece that
    /// stays is cut where it is laid, moving only for a moved platform or joint. On one that moves, the gaps between marks stretch.
    fn target(&self, len: f64, s: f64, half: f64, node: u32) -> Option<f64> {
        let mut lo = (0.0, 0.0, SPLIT_ROOM);
        let mut hi = (self.len, len, SPLIT_ROOM);
        for &(m, at, to, radius) in &self.marks {
            if m == node {
                return Some(to);
            }
            let room = if radius == 0.0 { SPLIT_ROOM } else { 0.0 };
            if at > s {
                hi = (at - radius, to - radius, room);
                break;
            }
            lo = (at + radius, to + radius, room);
        }
        let want = if self.stays { s } else if hi.0 > lo.0 { lo.1 + (s - lo.0) * (hi.1 - lo.1) / (hi.0 - lo.0) } else { 0.5 * (lo.1 + hi.1) };
        // (the laid cut was checked on this very line)
        if self.stays && lo.1 + lo.2 - SAME_M <= s - half && s + half <= hi.1 - hi.2 + SAME_M {
            return Some(s);
        }
        let start = lo.1 + lo.2 + half;
        let end = (hi.1 - hi.2).min(len - SPLIT_ROOM) - half;
        let mut best = None;
        let mut left = start;
        let clear = heights::RAMP_CLEAR_M + half;
        let vert = heights::vert(self.line.from, &self.line.ramps, len);
        for (a, b) in geom::ramp_spans(&vert).map(|(a, b, _)| (a - clear, b + clear)).chain([(end, end)]) {
            if left <= a.min(end) {
                let candidate = want.clamp(left, a.min(end));
                if best.is_none_or(|old: f64| (candidate - want).abs() < (old - want).abs()) {
                    best = Some(candidate);
                }
            }
            left = left.max(b);
        }
        best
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

    /// The planned track waiting to move and the track `op` cuts or joins, before it.
    pub(crate) fn moving(&self, op: &Op) -> Moving {
        fn visit(net: &Network, op: &Op, named: &mut BTreeSet<u32>, steps: &mut Vec<Step>, crossovers: &mut BTreeSet<u32>, stubs: &mut Option<BTreeSet<u32>>) {
            match op {
                Op::Batch(v) => v.iter().for_each(|o| visit(net, o, named, steps, crossovers, stubs)),
                Op::Split { edge, node, .. } => {
                    named.insert(*edge);
                    steps.push(Step::Cut(*node));
                }
                Op::JoinSpread { target, parts } => {
                    named.extend(parts.iter().map(|p| p.piece));
                    steps.push(Step::Join(*target, parts.clone()));
                }
                Op::Edge { id, data: Some(d) } if d.tracks.is_crossover() && !net.edge_ok(*id) => _ = crossovers.insert(*id),
                Op::Laid(l) => l.stubs.iter().for_each(|s| stubs.get_or_insert_default().extend(s)),
                _ => {}
            }
        }
        let plan = &self.move_plan;
        let mut close: BTreeSet<u32> = plan.edges.keys().copied().collect();
        for &n in plan.nodes.keys().chain(plan.anchors.keys()).filter(|&&n| self.node_ok(n)) {
            close.extend(self.node_ports[n as usize].ends().iter().map(|&c| c >> 1));
            close.extend(self.place_on_piece(n).map(|p| p.0));
        }
        let (mut named, mut steps, mut crossovers, mut stubs) = Default::default();
        visit(self, op, &mut named, &mut steps, &mut crossovers, &mut stubs);
        if named.is_disjoint(&close) {
            named.clear();
        }
        // (the edit can make any joint a real junction, which cuts its piece: `apply_host_edit`)
        named.extend(close.iter().filter(|&&e| self.edge_ok(e) && self.joints_on(e).next().is_some()));
        let whole = |&e: &u32| {
            if !self.edge_ok(e) {
                return None;
            }
            let i = e as usize;
            let mut marks: Vec<_> = self.stops_cut_on(e).chain(self.joints_on(e)).filter_map(|m| {
                let at = self.place_on_piece(m)?.1;
                let clear = if self.blueprint_host(m).is_some() { 0.0 } else { Self::platform_clear(self.platform_len(m)) + SAME_M };
                Some((m, at, plan.anchors.get(&m).copied().unwrap_or(at), clear))
            }).collect();
            marks.sort_by(|a, b| a.1.total_cmp(&b.1));
            let ends = [self.edge_a[i], self.edge_b[i]].map(|n| (n, self.planned_at(plan, n).unwrap_or_else(|| self.laid_at(n))));
            Some((e, Whole {
                stays: !plan.edges.contains_key(&e) && ends.iter().all(|&(n, to)| near(self.laid_at(n), to)),
                ends,
                line: self.planned_line(plan, e),
                off_street: plan.edges.get(&e).is_some_and(|p| p.off_street),
                len: self.edge_len[i],
                marks,
            }))
        };
        let wholes = named.iter().filter_map(whole).collect();
        let pieces = close.into_iter().filter(|&e| self.waits_to_move(plan, e)).map(|e| (e, self.edge_place(e))).collect();
        Moving { wholes, pieces, steps, crossovers, removal: stubs.is_some(), stubs: stubs.unwrap_or_default() }
    }

    fn laid_at(&self, n: u32) -> Place {
        let i = n as usize;
        (self.node_x[i], self.node_y[i], self.node_level[i])
    }

    /// `w` cut as its laid line was. `far`: the other end of a crossover this is one end of, and where on `w`. The two are cut
    /// as one, so it keeps its length. In a `removal`, a platform slid where the cut has no room goes back to its laid place.
    fn cut_whole(&self, mut w: Whole, c: &Cut, far: Option<(u32, f64)>, removal: bool) -> Result<[Whole; 2], Issue> {
        // (a joint that stood there already has its own planned place)
        let far = far.filter(|f| !w.marks.iter().any(|m| m.0 == f.0 || m.0 == c.node));
        let half = far.map_or(0.0, |f| (f.1 - c.at) / 2.0);
        let len = self.fit_line(&w.line).len;
        let mut mid = w.target(len, c.at + half, half.abs(), c.node);
        if removal && mid.is_none() {
            let i = w.marks.partition_point(|m| m.1 < c.at);
            let end = w.marks.len().min(i + 1);
            for m in w.marks[i.saturating_sub(1)..end].iter_mut().filter(|m| m.3 > 0.0) {
                m.2 = m.1 * len / w.len;
            }
            mid = w.target(len, c.at + half, half.abs(), c.node);
        }
        let mid = mid.ok_or(Issue::CutRoom { edge: c.e })?;
        let to = mid - half;
        let (joint, first, second, _) = self.cut_line(&w.line, to, Some(to), c.e)?;
        let joint = (c.node, (joint.x, joint.y, joint.level));
        w.marks.retain(|m| m.0 != c.node);
        w.marks.extend(far.map(|(n, s)| (n, s, mid + half, 0.0)));
        w.marks.sort_by(|a, b| a.1.total_cmp(&b.1));
        let mut high = w.marks.split_off(w.marks.partition_point(|m| m.1 < c.at));
        for m in &mut high {
            (m.1, m.2) = (m.1 - c.at, m.2 - to);
        }
        let stays = w.stays && (to - c.at).abs() < SAME_M;
        Ok([
            Whole { ends: [w.ends[0], joint], line: first, len: c.at, stays, marks: w.marks, ..w },
            Whole { ends: [joint, w.ends[1]], line: second, len: w.len - c.at, stays, marks: high, ..w },
        ])
    }

    /// `of` joined as their laid lines were (`parts`).
    fn join_wholes(&self, parts: &[JoinPart], of: Vec<Whole>) -> Whole {
        let (mut ends, mut marks, mut on) = (vec![], vec![], vec![]);
        let (mut off, mut len, mut stays, mut off_street) = (0.0, 0.0f64, true, false);
        for (p, mut w) in parts.iter().zip(of) {
            let own = self.fit_line(&w.line).len;
            let part = Beside::new(self, w.line, p.flip, -p.aside);
            marks.extend(w.marks.iter().map(|m| (m.0, p.at(m.1), off + part.at(if p.flip { own - m.2 } else { m.2 }), m.3)));
            if p.flip {
                w.ends.reverse();
            }
            ends.extend(w.ends);
            off += part.len;
            len = len.max(p.at(0.0)).max(p.at(w.len));
            stays &= w.stays;
            off_street |= w.off_street;
            on.push(part);
        }
        marks.sort_by(|a, b| a.1.total_cmp(&b.1));
        let line = Beside::joined(self, &on.iter().collect::<Vec<_>>());
        Whole { ends: [ends[0], ends[ends.len() - 1]], line, off_street, len, stays, marks }
    }

    /// Whether two lines are the same track.
    fn same_line(&self, a: &Line, b: &Line) -> bool {
        let ramps = |a: &LaidRamp, b: &LaidRamp| {
            let (p, q) = (a.span(), b.span());
            a.to == b.to && (p.0 - q.0).abs() < SAME_M && (p.1 - q.1).abs() < SAME_M
        };
        a.v.len() == b.v.len() && a.ramps.len() == b.ramps.len()
            && a.v.iter().zip(&b.v).all(|(p, q)| near((p.x, p.y, a.from), (q.x, q.y, b.from)))
            && a.ramps.iter().zip(&b.ramps).all(|(a, b)| ramps(a, b))
            && self.fit_line(a).radius.iter().zip(&self.fit_line(b).radius).all(|(r, q)| (r - q).abs() < SAME_M)
    }

    /// Plan piece `e` as `line`, or not at all where it is laid there.
    fn plan_line(&self, plan: &mut MovePlan, e: u32, line: Line, off_street: bool) {
        if !off_street && self.same_line(&line, &self.edge_line(e)) {
            plan.edges.remove(&e);
        } else {
            plan.edges.insert(e, PlannedShape { pis: line.corners(), ramps: line.ramps, off_street });
        }
    }

    /// `plan` after an edit that cut or joined track (`cuts`: piece, new piece, where; `was`: before it): each piece's planned
    /// line is cut and joined as its laid line was.
    pub(crate) fn carry_moves(&self, was: &Moving, cuts: &[(u32, u32, f64)], plan: &mut MovePlan) -> Result<Carried, Issue> {
        let mut out = Carried::default();
        let mut wholes = was.wholes.clone();
        // (cuts past the edit's own make planned joints real junctions)
        let mut nodes = was.steps.iter().filter_map(|s| if let Step::Cut(n) = s { Some(*n) } else { None });
        let cuts: Vec<Cut> = cuts.iter().map(|&(e, new, at)| Cut { e, new, at, node: nodes.next().unwrap_or_else(|| self.end_node(new, 0)) }).collect();
        let spans: BTreeSet<(u32, u32)> = was.crossovers.iter().filter(|&&x| self.edge_ok(x))
            .map(|&x| (self.end_node(x, 0), self.end_node(x, 1)))
            .flat_map(|(a, b)| [(a, b), (b, a)])
            .collect();
        let mut left = &cuts[..];
        for step in was.steps.iter().map(Some).chain(cuts.iter().map(|_| None)) {
            if let Some(Step::Join(onto, parts)) = step {
                let of: Vec<Whole> = parts.iter().filter_map(|p| wholes.remove(&p.piece)).collect();
                out.from.extend(parts.iter().map(|p| p.piece));
                // (track the same edit laid has no planned line, so what it is joined into has none)
                if of.len() == parts.len() {
                    wholes.insert(*onto, self.join_wholes(parts, of));
                }
            } else if let Some((c, rest)) = left.split_first() {
                left = rest;
                if let Some(w) = wholes.remove(&c.e) {
                    let far = rest.iter().find(|f| spans.contains(&(c.node, f.node)) && (f.e == c.e || f.e == c.new))
                        .map(|f| (f.node, if f.e == c.new { c.at + f.at } else { f.at }));
                    let [low, high] = self.cut_whole(w, c, far, was.removal)?;
                    wholes.extend([(c.e, low), (c.new, high)]);
                    out.from.extend([c.e, c.new]);
                }
            }
        }
        for p in &out.from {
            plan.edges.remove(p);
            for m in was.wholes.get(p).into_iter().flat_map(|w| &w.marks) {
                plan.anchors.remove(&m.0);
            }
        }
        for (e, w) in wholes.into_iter().filter(|(e, _)| out.from.contains(e) && self.edge_ok(*e)) {
            let nodes = [0, 1].map(|k| self.end_node(e, k));
            // (a piece the edit put on another node is other track)
            if nodes.iter().zip(&w.ends).any(|(&n, end)| end.0 != n && self.node_ok(end.0)) {
                continue;
            }
            for (&n, &(old, to)) in nodes.iter().zip(&w.ends) {
                if (old != n || cuts.iter().any(|c| c.node == n)) && !near(to, self.laid_at(n)) {
                    plan.nodes.insert(n, to);
                }
            }
            self.plan_line(plan, e, w.line, w.off_street);
            for (m, _, to, _) in w.marks {
                if self.place_on_piece(m).is_some_and(|(q, s)| q == e && (plan.edges.contains_key(&e) || (s - to).abs() >= SAME_M)) {
                    plan.anchors.insert(m, to);
                }
            }
            out.parts.insert(e);
            out.ends.extend(nodes);
        }

        // What a deleted track leaves under a platform goes back, unless the platform or the track beyond it moves.
        let moves = |e: u32, plan: &MovePlan| [0, 1].map(|k| self.end_node(e, k)).into_iter().any(|n| {
            self.platform_len(n) > 0 && plan.nodes.contains_key(&n)
                || self.node_ports[n as usize].ends().iter().any(|&c| !was.stubs.contains(&(c >> 1)) && plan.edges.contains_key(&(c >> 1)))
        });
        let back: Vec<u32> = was.stubs.iter().copied().filter(|&e| self.edge_ok(e) && !moves(e, plan)).collect();
        for e in back {
            plan.edges.remove(&e);
            out.parts.remove(&e);
            for n in [0, 1].map(|k| self.end_node(e, k)) {
                plan.nodes.remove(&n);
                out.ends.remove(&n);
            }
            for m in self.stops_cut_on(e).chain(self.joints_on(e)) {
                plan.anchors.remove(&m);
            }
        }

        for &x in was.crossovers.iter().filter(|&&x| self.is_crossover_single(x)) {
            self.plan_crossover_line(plan, x)?;
        }
        Ok(out)
    }

    /// Plan the new crossover `x` between the planned places of its two ends: along the track it lies on, or across to other track.
    fn plan_crossover_line(&self, plan: &mut MovePlan, x: u32) -> Result<(), Issue> {
        let [a, b] = [0, 1].map(|w| self.end_node(x, w));
        let host = self.node_ports[a as usize].ends().iter().copied()
            .find(|&c| self.edge_tracks[(c >> 1) as usize] > 1 && self.end_node(c >> 1, 1 - (c & 1)) == b);
        let moved = [a, b].map(|n| self.planned_at(plan, n));
        if moved.iter().all(Option::is_none) && !host.is_some_and(|c| plan.edges.contains_key(&(c >> 1))) {
            return Ok(());
        }
        let turned = |l: Line, flip: bool| if flip { let len = self.fit_line(&l).len; l.flipped(len) } else { l };
        let joint = |n: u32| self.blueprint_host(n).map(|(h, _, on)| (h, plan.anchors.get(&n).copied().unwrap_or(on.chainage())));
        let line = match (host, joint(a), joint(b)) {
            (Some(c), ..) => turned(self.planned_line(plan, c >> 1), c & 1 == 1),
            (_, Some((h, s)), Some((g, t))) if h == g => {
                let (_, _, rest, from) = self.cut_line(&self.planned_line(plan, h), s.min(t), Some(s.min(t)), x)?;
                let to = s.max(t) - from;
                turned(self.cut_line(&rest, to, Some(to), x)?.1, s > t)
            }
            _ => {
                let points = [(a, moved[0]), (b, moved[1])].map(|(n, to)| {
                    let (x, y, level) = to.unwrap_or_else(|| self.laid_at(n));
                    Pi::new(x, y, 0.0, level)
                });
                let way = |end| {
                    let &(c, _) = self.linked_ends(x << 1 | end, 0).first()?;
                    let f = self.planned_fit(plan, c >> 1);
                    Some(if c & 1 == 0 { geom::pos_at(&f.pieces, 0.0).2 + PI } else { geom::pos_at(&f.pieces, f.len).2 })
                };
                let [Some(da), Some(db)] = [way(0), way(1)] else { return Err(Issue::NoRoomForCrossover { edge: x }) };
                Line { v: geom::corners(&self.across_leads(points, [da, db])), from: points[0].level, ramps: vec![] }
            }
        };
        self.plan_line(plan, x, line, false);
        Ok(())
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

    /// Each waypoint on a reshaped piece (`shapes`: the piece, its new fit, and how far it moved whole) goes to the point of the
    /// new track nearest where it stood, or where the move took that. It stays on its side of the stations and branch ends
    /// on its track, where `ops` puts them, and behind or ahead of its line's other waypoints there.
    pub(crate) fn waypoints_stay(&self, ops: &[Op], shapes: &[(u32, &geom::Fit, (f64, f64))]) -> Vec<Op> {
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
        let shape = |v: &TrackSpot| shapes.iter().find(|p| p.0 == v.piece);
        let (mut now, mut out) = (BTreeMap::new(), vec![]);
        placed(ops, &mut now);
        for l in (0..self.line_count() as u32).filter(|&l| self.line_ok(l)) {
            let mut spots: Vec<TrackSpot> = self.circuit(l).all_vias().map(|v| v.2).filter(|v| shape(v).is_some()).collect();
            spots.sort_by(|v, w| (v.piece, v.key).cmp(&(w.piece, w.key)).then(v.s.total_cmp(&w.s)));
            let mut to: Vec<(TrackSpot, f32)> = vec![];
            for v in spots {
                let (Some(&(_, fit, (dx, dy))), was) = (shape(&v), v.s as f64) else { continue };
                let stations = self.stops_cut_on(v.piece).filter(|&n| self.anchor_keys(n, v.piece).contains(&v.key));
                let joints = self.edge_recs[v.piece as usize].blueprint_nodes().iter().filter(|b| b.ends.iter().any(|e| e.0 == v.key));
                let beside = stations.filter_map(|n| Some((n, self.anchor_of(n)?.1))).chain(joints.map(|b| (b.node, b.chainage())));
                // what stands next to it each way, and how near that it may come
                let (mut before, mut after) = (0.0f64, fit.len);
                let (mut lo, mut hi) = (before, after);
                for (n, old) in beside {
                    // (clear of it: right on its cut the waypoint would count as before it)
                    let (new, room) = (now.get(&n).copied().unwrap_or(old), (was - old).abs().min(CUT_ROOM));
                    if old <= was { (before, lo) = (before.max(new), lo.max(new + room)) }
                    if old >= was { (after, hi) = (after.min(new), hi.min(new - room)) }
                }
                let (x, y) = self.via_xy(&v);
                let near = geom::nearest(&fit.pieces, x + dx, y + dy).0;
                let mut s = if lo <= hi { near.clamp(lo, hi) } else { 0.5 * (before + after) };
                if let Some((_, last)) = to.last().filter(|(w, _)| (w.piece, w.key) == (v.piece, v.key)) {
                    s = s.max(*last as f64);
                }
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

    /// How far `plan` moves piece `e` whole: as far as its two ends go, if both go alike, else not at all.
    fn whole_step(&self, plan: &MovePlan, e: u32) -> (f64, f64) {
        let [a, b] = [self.edge_a[e as usize], self.edge_b[e as usize]].map(|n| {
            let was = self.laid_at(n);
            let to = self.planned_at(plan, n).unwrap_or(was);
            (wrap_dx(to.0 - was.0), to.1 - was.1)
        });
        if (a.0 - b.0).hypot(a.1 - b.1) < SAME_M { a } else { (0.0, 0.0) }
    }

    /// `move_plan_ops` as Construct builds them: the lines' waypoints go with their track. While a move waits they stay
    /// where they are on the laid track, so nothing but Construct may take these.
    pub(crate) fn move_plan_built(&self, plan: &MovePlan) -> Vec<Op> {
        let mut ops = self.move_plan_ops(plan, false);
        if !plan.edges.is_empty() {
            let held = self.waypoint_pieces();
            let fits: Vec<(u32, geom::Fit)> = plan.edges.keys().filter(|&&e| held.contains(&e) && self.edge_ok(e)).map(|&e| (e, self.planned_fit(plan, e))).collect();
            let shapes: Vec<_> = fits.iter().map(|(e, fit)| (*e, fit, self.whole_step(plan, *e))).collect();
            ops.extend(self.waypoints_stay(&ops, &shapes));
        }
        ops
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
