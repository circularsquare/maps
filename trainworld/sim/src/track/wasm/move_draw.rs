//! A blueprint edit beside a planned move (`MovePlan`), whether it draws track or changes a piece's elevation or type:
//! planned where the move puts the track, then kept in both places, the planned shapes in the plan and the ones at the old
//! place in the network trains run on.

use super::*;
use crate::track::{frame::near_x, lateral::q64, tracks::BlueprintNode};
use crate::track::heights::LaidRamp;
use crate::track::net::{PlatformAt, Where};

/// A piece as one of its two places has it.
#[derive(Clone, PartialEq)]
struct Piece {
    ends: [(u32, f64, f64, Lv); 2],
    pis: Vec<Corner>,
    ramps: Vec<LaidRamp>,
    kind: TrackKind,
    len: f64,
    /// Where along it what stands on it is, m, in order: its ends, joints, and platform edges, each by node and which.
    marks: Vec<((u32, u8), f64)>,
}

#[derive(Clone, PartialEq)]
struct Stand {
    at: (f64, f64, Lv),
    /// How far along its piece a joint or an anchor station is.
    on: Option<f64>,
    /// The way of the track there: of the piece it stands partway along (None), or of each piece that ends there.
    ways: Vec<(Option<u32>, f64)>,
}

impl Stand {
    /// The way of the track here in this place and in `other`, both of the same piece and none of `but`: read off
    /// different ones, an end could turn half round.
    fn ways_with(&self, other: &Stand, but: &BTreeSet<u32>) -> Option<(f64, f64)> {
        self.ways.iter().filter(|w| w.0.is_none_or(|e| !but.contains(&e))).find_map(|w| Some((w.1, other.ways.iter().find(|o| o.0 == w.0)?.1)))
    }
}

/// The pieces and nodes an edit names, in one place.
#[derive(Clone, PartialEq)]
struct Place {
    pieces: BTreeMap<u32, Piece>,
    nodes: BTreeMap<u32, Stand>,
}

/// A blueprint edit made in the planned view, with what `TrackApi::laid_drawing` needs of that view.
pub(super) struct Drawing {
    op: Op,
    /// The new pieces, but for the parts of a cut piece.
    fresh: BTreeSet<u32>,
    before: Place,
    after: Option<Place>,
}

fn leaves<'a>(op: &'a Op, out: &mut Vec<&'a Op>) {
    match op {
        Op::Batch(v) => v.iter().for_each(|o| leaves(o, out)),
        o => out.push(o),
    }
}

fn marks_on(net: &Network, e: u32) -> Vec<((u32, u8), f64)> {
    let (i, len) = (e as usize, net.edge_len[e as usize]);
    let [a, b] = [net.edge_a[i], net.edge_b[i]];
    let mut out = vec![((a, 0), 0.0), ((b, 1), len)];
    for (n, which) in [(a, 0), (b, 1)] {
        if net.platform_len(n) > 0 {
            let reach = net.platform_reach(n);
            out.push(((n, 2 + which), if which == 0 { reach } else { len - reach }));
        }
    }
    out.extend(net.joints_on(e).filter_map(|n| Some(((n, 4), net.place_on_piece(n)?.1))));
    for n in net.stops_cut_on(e) {
        if let Some((_, mid)) = net.anchor_of(n) {
            let half = net.platform_len(n) as f64 / 2.0;
            out.extend([((n, 5), mid - half), ((n, 6), mid + half)]);
        }
    }
    out.sort_by(|x, y| x.1.total_cmp(&y.1));
    out
}

/// Chainage `s` of a piece as `from` has it, on the piece as `to` has it: in proportion between the nearest marks, so
/// nothing on the piece changes order.
fn carried(from: &Piece, to: &Piece, s: f64) -> f64 {
    let mut lo = (0.0, 0.0);
    for &(id, at) in &from.marks {
        let Some(&(_, there)) = to.marks.iter().find(|m| m.0 == id) else { continue };
        if at <= lo.0 || there <= lo.1 {
            continue;
        }
        if at >= s {
            return lo.1 + (s - lo.0) * (there - lo.1) / (at - lo.0);
        }
        lo = (at, there);
    }
    to.len
}

fn carried_cut(from: &Piece, to: &Piece, s: f64, extra: impl Iterator<Item = f64>) -> f64 {
    let at = carried(from, to, s);
    let (mut lo, mut hi) = (0.0_f64, to.len);
    for joint in to.marks.iter().filter_map(|&((_, kind), pos)| (kind == 4).then_some(pos)).chain(extra) {
        if joint < at { lo = lo.max(joint); } else { hi = hi.min(joint); }
    }
    super::move_plan::with_cut_room(at, lo, hi)
}

impl Place {
    /// `pieces` and `nodes` as `net` has them, those it lacks left out.
    fn of(net: &Network, pieces: &BTreeSet<u32>, nodes: &BTreeSet<u32>) -> Self {
        let pieces = pieces.iter().filter(|&&e| net.edge_ok(e)).map(|&e| {
            let d = net.edge_data(e).unwrap();
            let ends = [d.a, d.b].map(|n| (n, net.node_x[n as usize], net.node_y[n as usize], net.node_level[n as usize]));
            (e, Piece { ends, pis: d.pis, ramps: d.ramps, kind: d.kind, len: net.edge_len[e as usize], marks: marks_on(net, e) })
        });
        let nodes = nodes.iter().filter(|&&n| net.node_ok(n)).map(|&n| {
            let i = n as usize;
            let on = net.place_on_piece(n);
            let way = |e: u32, s: f64| geom::pos_at(net.edge_pieces(e), s).2;
            let ways = on.map_or_else(
                || {
                    let mut ends = net.node_ports[i].ends().to_vec();
                    ends.sort_unstable();
                    ends.iter().map(|&c| (Some(c >> 1), way(c >> 1, if c & 1 == 0 { 0.0 } else { net.edge_len[(c >> 1) as usize] }))).collect()
                },
                |(e, s)| vec![(None, way(e, s))],
            );
            (n, Stand { at: (net.node_x[i], net.node_y[i], net.node_level[i]), on: on.map(|p| p.1), ways })
        });
        Place { pieces: pieces.collect(), nodes: nodes.collect() }
    }
}

impl Drawing {
    /// `op` as planned on `net`, the planned view, before it is applied.
    pub(super) fn new(net: &Network, op: &Op) -> Self {
        let mut all = vec![];
        leaves(op, &mut all);
        let (mut pieces, mut nodes, mut cut, mut fresh) = (BTreeSet::new(), BTreeSet::new(), BTreeMap::new(), BTreeSet::new());
        for o in all {
            match o {
                Op::Node { id, .. } | Op::Station { node: id, .. } => _ = nodes.insert(*id),
                Op::Edge { id, data: Some(d) } => {
                    pieces.insert(*id);
                    nodes.extend([d.a, d.b]);
                    // (a dead-end station's piece goes on past it: that is track there already)
                    let stub = || [d.a, d.b].into_iter().any(|n| net.node_ok(n) && Self::moves(op, net, n));
                    if !net.edge_ok(*id) && !cut.contains_key(id) && !stub() {
                        fresh.insert(*id);
                    }
                }
                Op::Split { edge, new_edge, node, .. } => {
                    pieces.extend([*edge, *new_edge]);
                    nodes.insert(*node);
                    cut.insert(*new_edge, *edge);
                    if fresh.contains(edge) {
                        fresh.insert(*new_edge);
                    }
                }
                _ => {}
            }
        }
        let before = Place::of(net, &pieces, &nodes);
        Drawing { op: op.clone(), fresh, before, after: None }
    }

    /// Whether the edit puts node `n` elsewhere, as only `end_station_shift` does with one there already.
    fn moves(op: &Op, net: &Network, n: u32) -> bool {
        match op {
            Op::Batch(v) => v.iter().any(|o| Self::moves(o, net, n)),
            Op::Node { id, data: Some(d) } => *id == n && (d.x, d.y) != (net.node_x[n as usize], net.node_y[n as usize]),
            _ => false,
        }
    }

    /// The same once the edit is applied: also the parts of a piece it cut, and all that stands on any of them.
    pub(super) fn read(&self, net: &Network) -> Self {
        let mut all = vec![];
        leaves(&self.op, &mut all);
        let mut pieces: BTreeSet<u32> = self.before.pieces.keys().chain(&self.fresh).copied().collect();
        let mut nodes: BTreeSet<u32> = self.before.nodes.keys().copied().collect();
        nodes.extend(self.before.pieces.values().flat_map(|p| p.marks.iter().map(|m| m.0 .0)));
        for o in all {
            match o {
                Op::Node { id, .. } => _ = nodes.insert(*id),
                Op::Edge { id, .. } => _ = pieces.insert(*id),
                Op::Split { edge, new_edge, node, .. } => {
                    pieces.extend([*edge, *new_edge]);
                    nodes.insert(*node);
                }
                _ => {}
            }
        }
        for &n in nodes.iter().filter(|&&n| net.node_ok(n)) {
            pieces.extend(net.node_ports[n as usize].ends().iter().map(|&c| c >> 1));
        }
        for &e in pieces.iter().filter(|&&e| net.edge_ok(e)) {
            nodes.extend([net.edge_a[e as usize], net.edge_b[e as usize]]);
            nodes.extend(net.joints_on(e).chain(net.stops_cut_on(e)));
        }
        let after = Some(Place::of(net, &pieces, &nodes));
        Drawing { op: self.op.clone(), fresh: self.fresh.clone(), before: self.before.clone(), after }
    }
}

impl TrackApi {
    /// `drawn`, planned in the planned view, as the one edit of the network trains run on: built track keeps its shape,
    /// what is new stands on it where it is now, and the planned shapes go to `MovePlan`. The edit as it is where
    /// it touches nothing that moves.
    pub(super) fn laid_drawing(&mut self, drawn: &Drawing, asked: Option<(&[u32], Option<Lv>)>) -> Result<Op, Vec<Issue>> {
        let Drawing { op, before, after, .. } = drawn;
        let after = after.as_ref().expect("read once applied");
        let keys = |p: &Place| (p.pieces.keys().copied().collect::<BTreeSet<u32>>(), p.nodes.keys().copied().collect::<BTreeSet<u32>>());
        let (pieces, nodes) = keys(before);
        let now = Place::of(&self.w.net, &pieces, &nodes);
        if now == *before {
            return Ok(op.clone());
        }
        let (mut ops, redrawn) = self.laid_ops(drawn, &now).map_err(|i| vec![i])?;
        let bent = self.bent_back(&ops, after, &redrawn)?;
        ops.extend(bent);
        let laid = self.old_place_ramps(&ops, &redrawn, asked);
        self.clear_ramps(&mut ops, &laid);

        let off_items = self.w.net.move_plan.off_items(&self.w.net);
        let mut next = self.w.net.move_plan.clone();
        let (pieces, nodes) = keys(after);
        let inv = self.w.apply_plan(Op::Batch(ops.clone()), true)?;
        let laid = Place::of(&self.w.net, &pieces, &nodes);
        for (&e, p) in &after.pieces {
            let same = laid.pieces.get(&e).is_some_and(|l| l.pis == p.pis && l.ramps == p.ramps && l.kind == p.kind);
            if !same || next.edges.contains_key(&e) {
                next.shape(&self.w.net, e, &p.pis, &p.ramps, p.kind);
            }
        }
        for (&n, p) in &after.nodes {
            let l = laid.nodes.get(&n);
            // (a station's level follows its piece's: at another level alone it stands where it did)
            let moved = l.is_none_or(|l| (l.at.0, l.at.1, l.on) != (p.at.0, p.at.1, p.on) || (l.at.2 != p.at.2 && self.w.net.anchor_of(n).is_none()));
            match p.on {
                Some(s) if moved || next.anchors.contains_key(&n) => _ = next.anchors.insert(n, s),
                None if moved || next.nodes.contains_key(&n) => _ = next.nodes.insert(n, p.at),
                _ => {}
            }
            if p.on.is_some() { next.nodes.remove(&n); } else { next.anchors.remove(&n); }
        }
        next.prune(&self.w.net);
        next.remap_off_from(&self.w.net, &off_items);
        self.w.take_back_plans([inv]);
        ops.push(Op::MovePlan(next));
        Ok(Op::Batch(ops))
    }

    /// The pieces whose ramps `ops` lays anew where they lie now, for `clear_ramps`. A piece keeps one length of ramp for both
    /// its places, so they are only moved.
    fn old_place_ramps(&self, ops: &[Op], redrawn: &BTreeSet<u32>, asked: Option<(&[u32], Option<Lv>)>) -> BTreeMap<u32, RampsLaid> {
        let net = &self.w.net;
        let mut out = BTreeMap::new();
        for op in ops {
            let Op::Edge { id, data: Some(d) } = op else { continue };
            let there = net.edge_ok(*id);
            let (old, kept) = super::bridges::ramps_kept(net, ops, *id, d);
            // (a new piece not drawn here is part of one the edit cut, with its ramps)
            if d.ramps.is_empty() || kept || !there && !redrawn.contains(id) {
                continue;
            }
            let picked = asked.filter(|a| a.0.contains(id));
            let was = picked.filter(|a| there && a.1.is_none()).map(|_| net.edge_vert(*id).to_vec());
            out.insert(*id, RampsLaid { old, level: picked.and_then(|a| a.1), was, ..Default::default() });
        }
        out
    }

    /// The edit's ops with every piece already there in its old place, `now`, and cut there with the same ids. New track
    /// is still where it was drawn: also given, the pieces of it and those of planned track the edit reshaped.
    fn laid_ops(&mut self, drawn: &Drawing, now: &Place) -> Result<(Vec<Op>, BTreeSet<u32>), Issue> {
        let Drawing { op, fresh, before, after } = drawn;
        let mut all = vec![];
        leaves(op, &mut all);
        let moved = |e: u32| before.pieces.get(&e).zip(now.pieces.get(&e)).filter(|(b, n)| b != n);
        let mut ops: Vec<Op> = vec![];
        let mut redrawn = fresh.clone();
        // Pieces this edit has cut, as the network now has them, and for a split's parts where on the whole piece each starts.
        let mut parts: BTreeMap<u32, EdgeData> = BTreeMap::new();
        let mut starts: BTreeMap<u32, (u32, f64, f64)> = BTreeMap::new();
        let mut spread: BTreeSet<u32> = BTreeSet::new();
        for o in &all {
            match o {
                Op::Split { edge, s, node, new_edge, ends } => {
                    let (whole, from, laid_from) = starts.get(edge).copied().unwrap_or((*edge, 0.0, 0.0));
                    let Some((b, n)) = moved(whole) else {
                        ops.push((*o).clone());
                        continue;
                    };
                    let at = from + s;
                    let earlier = starts.values().filter_map(|&(e, _, pos)| (e == whole).then_some(pos));
                    let laid_at = carried_cut(b, n, at, earlier);
                    starts.insert(*new_edge, (whole, at, laid_at));
                    ops.push(Op::Split { edge: *edge, s: laid_at - laid_from, node: *node, new_edge: *new_edge, ends: ends.clone() });
                    let inv = self.w.sketch(Op::Batch(ops.clone()), false).map_err(|v| v[0].clone())?;
                    parts.extend([*edge, *new_edge].into_iter().filter_map(|e| Some((e, self.w.net.edge_data(e)?))));
                    self.w.unsketch(inv);
                }
                Op::Node { id, data: Some(d) } => {
                    let (Some(b), Some(n)) = (before.nodes.get(id), now.nodes.get(id)) else {
                        ops.push((*o).clone());
                        continue;
                    };
                    if (d.x, d.y) == (b.at.0, b.at.1) {
                        let level = if d.level == b.at.2 { n.at.2 } else { d.level };
                        ops.push(Op::Node { id: *id, data: Some(NodeData { x: n.at.0, y: n.at.1, level, ..d.clone() }) });
                        continue;
                    }
                    // A dead-end station moved back along its piece (`end_station_shift`).
                    let Some(e) = self.w.net.node_ports[*id as usize].ends().first().map(|c| c >> 1).filter(|&e| moved(e).is_some()) else {
                        ops.push((*o).clone());
                        continue;
                    };
                    let (past, stub) = all.iter().find_map(|o| match o {
                        Op::Edge { id: stub, data: Some(d) } if *stub != e && !fresh.contains(stub) && (d.a == *id || d.b == *id) => Some((if d.a == *id { d.b } else { d.a }, *stub)),
                        _ => None,
                    }).ok_or(Issue::CutRoom { edge: e })?;
                    let (cut, ..) = self.end_station_cut(*id, past, stub).ok_or(Issue::CutRoom { edge: e })?;
                    for c in &cut {
                        match c {
                            Op::Edge { id, data: Some(d) } => _ = parts.insert(*id, d.clone()),
                            Op::Spread { node, .. } => _ = spread.insert(*node),
                            _ => {}
                        }
                    }
                    ops.extend(cut);
                }
                Op::Spread { node, .. } if spread.contains(node) => {}
                Op::Edge { id, data: Some(d) } => {
                    let laid = parts.get(id).cloned().or_else(|| moved(*id).and_then(|_| self.w.net.edge_data(*id)));
                    let Some(laid) = laid.filter(|_| !fresh.contains(id)) else {
                        ops.push((*o).clone());
                        continue;
                    };
                    let mut d = d.clone();
                    let was = before.pieces.get(id);
                    if parts.contains_key(id) || was.is_some_and(|b| b.pis == d.pis) {
                        d.pis = laid.pis;
                        d.ramps = match was.zip(now.pieces.get(id)).filter(|(b, _)| !parts.contains_key(id) && b.ramps != d.ramps) {
                            Some((b, n)) => {
                                let level = |k: usize| after.as_ref().and_then(|a| a.nodes.get(&b.ends[k].0)).map_or(b.ends[k].3, |p| p.at.2);
                                let ends = [0, 1].map(|k| if level(k) == b.ends[k].3 { n.ends[k].3 } else { level(k) });
                                let ramps: Vec<_> = d.ramps.iter().map(|r| {
                                    let ((a, z), mid) = (r.span(), carried(b, n, r.mid()));
                                    LaidRamp::new(mid - (z - a) / 2.0, mid + (z - a) / 2.0, r.to)
                                }).collect();
                                heights::between(level(0), &ramps, ends, n.len, geom::Ramps::of(d.ramp, d.kind))
                            }
                            None => laid.ramps,
                        };
                        // (a track added here keeps the ramps it was drawn with, at the piece's old length)
                        let mut added = d.tracks.clone();
                        added.set_eases(added.eases().iter().filter(|r| laid.tracks.slot_of(r.key).is_none()).cloned().collect());
                        let whole = starts.get(id).map_or(*id, |s| s.0);
                        if let (Some((b, n)), Some(p)) = (moved(whole), after.as_ref().and_then(|a| a.pieces.get(id))) {
                            added.rescale_eases(p.len, p.len * n.len / b.len);
                        }
                        d.tracks.set_eases(laid.tracks.eases().iter().chain(added.eases()).cloned().collect());
                    } else {
                        redrawn.insert(*id);
                    }
                    if was.is_none_or(|b| b.kind == d.kind) {
                        d.kind = laid.kind;
                    }
                    let mut on: Vec<BlueprintNode> = Vec::new();
                    for b in d.tracks.blueprint_nodes() {
                        let s = laid.tracks.blueprint_nodes().iter().find(|l| l.node == b.node).map(|l| l.s);
                        let s = s.or_else(|| moved(*id).map(|(from, to)| {
                            q64(carried_cut(from, to, b.chainage(), on.iter().map(|p| p.chainage())))
                        }));
                        on.push(BlueprintNode { s: s.unwrap_or(b.s), ..b.clone() });
                    }
                    d.tracks.set_blueprint_nodes(on);
                    ops.push(Op::Edge { id: *id, data: Some(d) });
                }
                Op::Station { node, data: Some(d) } => {
                    let mut d = d.clone();
                    if let (Some(from), Some(to)) = (before.nodes.get(node).and_then(|b| b.on), now.nodes.get(node).and_then(|n| n.on)) {
                        for PlatformAt::On { along, .. } in d.at.all_mut() {
                            if *along == Where::Mid(from) { *along = Where::Mid(to); }
                        }
                    }
                    ops.push(Op::Station { node: *node, data: Some(d) });
                }
                _ => ops.push((*o).clone()),
            }
        }
        Ok((ops, redrawn))
    }

    /// `redrawn`, laid by `ops` at their planned place, with each end on track that moves dragged back to where that
    /// track is now (`moved_by_inner`), and the new nodes there.
    fn bent_back(&mut self, ops: &[Op], planned: &Place, redrawn: &BTreeSet<u32>) -> Result<Vec<Op>, Vec<Issue>> {
        let first = self.w.sketch(Op::Batch(ops.to_vec()), false)?;
        let net = &self.w.net;
        let ends: BTreeSet<u32> = redrawn.iter().filter(|&&e| net.edge_ok(e)).flat_map(|&e| [net.edge_a[e as usize], net.edge_b[e as usize]]).collect();
        struct Drag { node: u32, to: (f64, f64, Lv), by: (f64, f64), ways: Option<(f64, f64)> }
        let mut drags = vec![];
        let mut placed = vec![];
        for (&n, now) in &Place::of(net, &BTreeSet::new(), &ends).nodes {
            let Some(p) = planned.nodes.get(&n) else { continue };
            let host = net.blueprint_host(n).map(|h| h.0);
            let to = match (host, now.on) {
                (Some(e), Some(s)) => {
                    let (x, y, _) = geom::pos_at(net.edge_pieces(e), s);
                    (quant(x), quant(y), crate::track::cost::level_of(geom::height_at(net.edge_vert(e), s)))
                }
                _ => now.at,
            };
            let ways = p.ways_with(now, redrawn);
            let still = |a: f64| a.abs() < 1e-9;
            let by = (quant(near_x(to.0, p.at.0) - p.at.0), quant(to.1 - p.at.1));
            if by == (0.0, 0.0) && to.2 == p.at.2 && ways.is_none_or(|(a, b)| still(geom::wrap(b - a))) {
                continue;
            }
            let Some(d) = net.node_data(n) else { continue };
            placed.push(Op::Node { id: n, data: Some(NodeData { x: p.at.0, y: p.at.1, level: to.2, ..d.clone() }) });
            drags.push((Drag { node: n, to, by, ways }, d));
        }
        // An end at another level than planned: the ramp next to it changes, before the drag, while the track is still where
        // its ramps were planned.
        let mut shapes: BTreeMap<u32, EdgeData> = BTreeMap::new();
        for &e in redrawn {
            let (Some(p), Some(mut d)) = (planned.pieces.get(&e), net.edge_data(e)) else { continue };
            let ends = p.ends.map(|(n, .., level)| drags.iter().find(|(d, _)| d.node == n).map_or(level, |(d, _)| d.to.2));
            if ends == p.ends.map(|x| x.3) {
                continue;
            }
            d.ramps = heights::between(p.ends[0].3, &p.ramps, ends, p.len, net.edge_ramps(e));
            placed.push(Op::Edge { id: e, data: Some(d.clone()) });
            shapes.insert(e, d);
        }
        let mut undo = match self.w.sketch(Op::Batch(placed), false) {
            Ok(second) => vec![first, second],
            Err(issues) => {
                self.w.unsketch(first);
                return Err(issues);
            }
        };
        // Ends that move alike, without turning, take the track between them along whole.
        let alike = drags.iter().all(|(d, _)| d.by == drags[0].0.by && d.ways.is_none_or(|(a, b)| geom::wrap(b - a).abs() < 1e-9));
        let groups: Vec<&[(Drag, NodeData)]> = if alike && drags.len() > 1 { vec![&drags[..]] } else { drags.chunks(1).collect() };
        let mut failed = None;
        for g in groups {
            let ids: Vec<u32> = g.iter().map(|d| d.0.node).collect();
            let ways = if g.len() == 1 { g[0].0.ways } else { None };
            let moved = match self.moved_by_inner(&ids, g[0].0.by.0, g[0].0.by.1, ways, true) {
                Ok((op, ..)) => op,
                Err(i) => {
                    failed = Some(vec![i]);
                    break;
                }
            };
            let mut all = vec![];
            leaves(&moved, &mut all);
            let mut step: Vec<Op> = g.iter().map(|(d, nd)| Op::Node { id: d.node, data: Some(NodeData { x: d.to.0, y: d.to.1, level: d.to.2, ..nd.clone() }) }).collect();
            for o in all {
                if let Op::Edge { id, data: Some(d) } = o {
                    if redrawn.contains(id) {
                        shapes.insert(*id, d.clone());
                        step.push(o.clone());
                    }
                }
            }
            match self.w.sketch(Op::Batch(step), false) {
                Ok(inv) => undo.push(inv),
                Err(v) => {
                    failed = Some(v);
                    break;
                }
            }
        }
        shapes.extend(redrawn.iter().filter_map(|&x| Some((x, self.crossover_on_host(x)?))));
        for inv in undo.into_iter().rev() {
            self.w.unsketch(inv);
        }
        if let Some(v) = failed {
            return Err(v);
        }
        let mut out: Vec<Op> = drags
            .into_iter()
            .filter(|(d, _)| !self.w.net.node_ok(d.node))
            .map(|(d, nd)| Op::Node { id: d.node, data: Some(NodeData { x: d.to.0, y: d.to.1, level: d.to.2, ..nd }) })
            .collect();
        out.extend(shapes.into_iter().map(|(id, d)| Op::Edge { id, data: Some(d) }));
        Ok(out)
    }
}
