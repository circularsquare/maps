//! The drawing tool: route previews, settings, tracing, end resolution and station clearing.
//! Route layout lives in `wasm/route.rs`, bridge/ramp shaping in `wasm/bridges.rs`, and station
//! placement/properties in `wasm/stations.rs`.

use super::*;
use crate::track::net::{PlatformAt, PlatformsAt};

pub(super) use super::bridges::{flat_spans, stored_ramp, Ramp};
pub(super) use super::route::PendingSplit;
pub(super) use super::stations::{
    template_faces, Pick, TEMPLATE_ISLAND, TEMPLATE_SIDE, TEMPLATE_SINGLE,
};

/// T-4877: pieces a station's move joined into another (`clear_station_ops`): the piece that went, the one it joined, and
/// whether it ran against that one (its slots and ways turn).
pub(super) type Remap = Vec<(u32, u32, bool)>;

/// T-4877: piece `e` as it is after the joins of `remap`, and whether the joined piece runs against it.
pub(super) fn remapped(mut e: u32, remap: &Remap) -> (u32, bool) {
    let mut turned = false;
    for &(o, k, flip) in remap {
        if e == o {
            (e, turned) = (k, turned != flip);
        }
    }
    (e, turned)
}

#[wasm_bindgen]
impl TrackApi {
    pub(super) fn resolve(&mut self, end: End, other_split: Option<(u32, f64)>, nodes: &mut Vec<u32>, edges: &mut Vec<u32>) -> Result<Resolved, Issue> {
        let net = &self.w.net;
        match end {
            End::Free { x, y, level } => {
                let node = self.w.net.alloc_node();
                nodes.push(node);
                Ok(Resolved { node, x, y, level, dirs: vec![], new_junction: false, ops: vec![Op::Node { id: node, data: Some(NodeData { x, y, level, flying: false }) }] })
            }
            End::Node(n) => {
                if !net.node_ok(n) {
                    return Err(Issue::NoSuchNode { node: n });
                }
                let i = n as usize;
                let p = &net.node_ports[i];
                let h = net.node_heading[i];
                let dirs = match p.n {
                    0 => vec![],
                    // A track end: carry on away from the track that is there.
                    1 => vec![if p.side[0] == 1 { h + PI } else { h }],
                    _ => vec![h, h + PI],
                };
                Ok(Resolved { node: n, x: net.node_x[i], y: net.node_y[i], level: net.node_level[i], dirs, new_junction: p.n == 2 && net.platform_len(i as u32) == 0, ops: vec![] })
            }
            End::Edge { e, x, y } => {
                if !net.edge_ok(e) {
                    return Err(Issue::NoSuchEdge { edge: e });
                }
                if net.is_crossover_single(e) || net.tail_merge_host_chain(e).is_some() {
                    return Err(Issue::SplitPoint { edge: e });
                }
                let (mut s, _) = net.project(e, x, y);
                let mut target = e;
                let (nd, _, _) = net.split_plan(e, s)?;
                let heading = geom::pos_at(net.edge_pieces(e), net.project(e, nd.x, nd.y).0).2;
                if let Some((oe, os)) = other_split {
                    if oe == e {
                        // The first split keeps `e` for 0..os; anything beyond is in its new half.
                        let (snd, _, _) = net.split_plan(e, os)?;
                        let os = net.project(e, snd.x, snd.y).0;
                        if s > os {
                            target = u32::MAX; // patched below, once the first split's edge id is known
                            s -= os;
                        }
                    }
                }
                let node = self.w.net.alloc_node();
                let new_edge = self.w.net.alloc_edge();
                nodes.push(node);
                edges.push(new_edge);
                if target == u32::MAX {
                    // The first end's split created edges[0] (its new half).
                    target = edges[0];
                }
                Ok(Resolved { node, x: nd.x, y: nd.y, level: nd.level, dirs: vec![heading, heading + PI], new_junction: true, ops: vec![Op::Split { edge: target, s, node, new_edge }] })
            }
        }
    }

    /// Track drawn on from a station at a dead end (T-1667): that platform runs back from the node,
    /// a through one is centred on it, so the station would move half a platform. Instead the
    /// station's node moves back to the platform's middle, keeping its id (stops, names), and a new
    /// plain node just past the old end takes the route. The ops, that node and where it is; None
    /// for any other node, or where the edge cannot be split there.
    pub(super) fn end_station_shift(&mut self, n: u32, nodes: &mut Vec<u32>, edges: &mut Vec<u32>) -> Option<(Vec<Op>, u32, f64, f64)> {
        let net = &self.w.net;
        let i = n as usize;
        if !net.node_ok(n) || net.platform_len(i as u32) == 0 || net.node_ports[i].n != 1 {
            return None;
        }
        let c = net.node_ports[i].ends()[0];
        let (e, at_b) = (c >> 1, c & 1 == 1);
        if net.edge_a[e as usize] == net.edge_b[e as usize] {
            return None;
        }
        let (half, len) = (net.platform_len(i as u32) as f64 / 2.0, net.edge_len[e as usize]);
        let (mut nd, mut first, mut second) = net.split_plan(e, if at_b { len - half } else { half }).ok()?;
        let mut old = net.node_data(n)?;
        nd.level = old.level;
        // the stub runs on straight past the old end until the platform clears its far node by
        // the 1 m `check_station` wants (a split snapped toward the end leaves it shorter)
        let cut = net.project(e, nd.x, nd.y).0;
        let stub_len = if at_b { len - cut } else { cut };
        let on = (half + 1.5 - stub_len).max(0.0) + 0.5;
        let inner = if at_b { second.pis.last() } else { first.pis.first() }.map_or((nd.x, nd.y), |p| (p.x, p.y));
        let (dx, dy) = (old.x - inner.0, old.y - inner.1);
        let d = dx.hypot(dy);
        if d < 1e-6 {
            return None;
        }
        (old.x, old.y) = (old.x + dx / d * on, old.y + dy / d * on);
        let orig_eases = net.effective_eases(e, len);
        let mut spread_ops: Vec<Op> = vec![];
        for st in net.stations.iter().flatten() {
            if !st.spread.iter().any(|p| p.piece == e) {
                continue;
            }
            let Some(&leader) = st.nodes.first() else { continue };
            let mut next = Vec::with_capacity(st.spread.len() + 2);
            for &p in &st.spread {
                if p.piece != e {
                    next.push(p);
                    continue;
                }
                let (lo, hi) = (p.s[0] - p.l[0], p.s[1] + p.l[1]);
                if at_b {
                    if lo < cut - 1e-6 && hi > 1e-6 {
                        next.push(p);
                    }
                    if hi > cut + 1e-6 {
                        let s1 = if p.s[1] >= len - 1e-6 { p.s[1] - cut + on } else { p.s[1] - cut };
                        next.push(crate::track::net::Push { piece: u32::MAX, s: [p.s[0] - cut, s1], ..p });
                    }
                } else {
                    if lo < cut - 1e-6 && hi > 1e-6 {
                        let s0 = if p.s[0] <= 1e-6 { 0.0 } else { p.s[0] + on };
                        next.push(crate::track::net::Push { piece: u32::MAX, s: [s0, p.s[1] + on], ..p });
                    }
                    if hi > cut + 1e-6 {
                        next.push(crate::track::net::Push { piece: e, s: [p.s[0] - cut, p.s[1] - cut], ..p });
                    }
                }
            }
            spread_ops.push(Op::Spread { node: leader, pushes: next });
        }
        let (m, e2) = (self.w.net.alloc_node(), self.w.net.alloc_edge());
        nodes.push(m);
        edges.push(e2);
        for op in &mut spread_ops {
            if let Op::Spread { pushes, .. } = op {
                for p in pushes.iter_mut() {
                    if p.piece == u32::MAX {
                        p.piece = e2;
                    }
                }
            }
        }
        if !orig_eases.is_empty() {
            let (mut f_eases, mut s_eases) = (vec![], vec![]);
            for te in &orig_eases {
                let (a, b) = te.split_at(cut, len);
                if let Some(mut ea) = a {
                    if !at_b {
                        let (dm, pm, lm) = (ea.d_m(), ea.pos_m(), ea.len_m());
                        ea = crate::track::tracks::TrackEase::from_m(ea.key, dm, [pm[0] + on, pm[1] + on], lm);
                    }
                    f_eases.push(ea);
                }
                if let Some(eb) = b {
                    s_eases.push(eb);
                }
            }
            first.tracks.set_eases(f_eases);
            second.tracks.set_eases(s_eases);
        }
        // `e` keeps the part the station's lines run on, ending at `n`; `e2` is the stub past it
        let (keep, stub) = if at_b {
            (first.b, second.a, second.b) = (n, n, m);
            (first, second)
        } else {
            (first.a, first.b, second.a) = (m, n, n);
            (second, first)
        };
        let mut ops = vec![Op::Node { id: m, data: Some(old.clone()) }, Op::Node { id: n, data: Some(nd) }, Op::Edge { id: e, data: Some(keep) }, Op::Edge { id: e2, data: Some(stub) }];
        ops.extend(spread_ops);
        Some((ops, m, old.x, old.y))
    }

    /// T-4877: the ops that move station `m`, a node where pieces of different track counts meet, onto piece `w` (the one
    /// with more tracks) as an anchor, clear of the joint: its platforms could not be tied to tracks there. `m` keeps its id
    /// (stops, names, picks, complexes are keyed by it) and stands at the platforms' middle on `w`, half a platform and
    /// 1.5 m from the joint; a new plain node takes the joint (the second value; the caller releases it where the edit does
    /// not go through). Lines over `w` are written in parts at the new cut, those that stop at `m` routed again. No pieces
    /// are joined: a piece too short for the platform is left to `check_anchor` (PlatformJoint and the like).
    pub(super) fn clear_station_ops(&mut self, m: u32, w: u32) -> Result<(Vec<Op>, u32, Remap), Issue> {
        let bad = Issue::PlatformJoint { node: m };
        let net = &self.w.net;
        if !net.node_ok(m) || net.platform_len(m) == 0 || net.anchor_of(m).is_some() || net.node_ports[m as usize].n != 2 {
            return Err(bad);
        }
        let p = net.node_ports[m as usize];
        let Some(kw) = (0..2).find(|&k| p.end[k] >> 1 == w) else { return Err(bad) };
        let v = p.end[1 - kw] >> 1;
        if v == w || net.edge_a[w as usize] == net.edge_b[w as usize] || !net.edge_ok(w) || !net.edge_ok(v) {
            return Err(bad);
        }
        // the pieces beyond `w` that the platform would stand over join it first, as for a station placed there
        let (half, len) = (net.platform_len(m) as f64 / 2.0, net.edge_len[w as usize]);
        let at = if p.end[kw] & 1 == 0 { half + 1.5 } else { len - half - 1.5 };
        let joins = self.unjoin_near(w, at.clamp(0.0, len), half + 2.0).map_or(vec![], |x| x.0);
        // where each piece that goes ran, to say which way its slots and ways turn in the joined one
        let gone: Vec<(u32, [(f64, f64); 2])> = joins
            .iter()
            .filter_map(|o| match o {
                Op::Edge { id, data: None } => Some((*id, [net.edge_a[*id as usize], net.edge_b[*id as usize]].map(|n| (net.node_x[n as usize], net.node_y[n as usize])))),
                _ => None,
            })
            .collect();
        let inv = match joins.as_slice() {
            [] => None,
            _ => Some(self.w.sketch(Op::Batch(joins.clone()), false).map_err(|e| e.into_iter().next().unwrap_or(Issue::PlatformJoint { node: m }))?),
        };
        let net = &self.w.net;
        let remap: Remap = gone.iter().map(|(o, ends)| (*o, w, net.project(w, ends[0].0, ends[0].1).0 > net.project(w, ends[1].0, ends[1].1).0)).collect();
        let j = self.w.net.alloc_node();
        let r = self.clear_on(m, [w, v], kw, j);
        if let Some(inv) = inv {
            self.w.unsketch(inv);
        }
        if r.is_err() {
            self.w.net.release_node(j);
        }
        r.map(|ops| (joins.into_iter().chain(ops).collect(), j, remap))
    }

    fn clear_on(&mut self, m: u32, [w, v]: [u32; 2], kw: usize, j: u32) -> Result<Vec<Op>, Issue> {
        let net = &self.w.net;
        let bad = Issue::PlatformJoint { node: m };
        let (Some(mut sd), Some(old), Some(mut ow), Some(mut ov)) = (net.station_data(m), net.node_data(m), net.edge_data(w), net.edge_data(v)) else { return Err(bad) };
        let p = net.node_ports[m as usize];
        let wend = p.end[kw] & 1;
        let (half, len) = (net.platform_len(m) as f64 / 2.0, net.edge_len[w as usize]);
        let from_joint = |s: f64| if wend == 0 { s } else { len - s };
        // the middle: half a platform and 1.5 m from the joint, on by 2 m where the split's snap fell short of the joint
        let mut s = from_joint(half + 1.5);
        let (nd, mid) = loop {
            let (nd, _, _) = net.split_plan(w, s.clamp(0.0, len)).map_err(|_| Issue::PlatformNotLevel { node: m })?;
            let mid = (net.project(w, nd.x, nd.y).0 * 1000.0).round() / 1000.0;
            if from_joint(mid) >= half + 1.0 || from_joint(s) > half + 6.0 {
                break (nd, mid);
            }
            s += if wend == 0 { 2.0 } else { -2.0 };
        };
        let th = geom::pos_at(net.edge_pieces(w), mid.clamp(0.0, len)).2;
        let flipped = (net.node_heading[m as usize] - th).cos() < 0.0;
        let keys: Vec<u8> = net.edge_recs[w as usize].recs().iter().map(|r| r.key).collect();
        // slot as the node counts it (looking along its axis, from the left) to the piece's
        let as_is = (p.side[kw] == 1) == (wend == 0);
        let by_slot = !sd.at.is_empty();
        if by_slot {
            let on = |a: &PlatformAt| match a {
                PlatformAt::Slot(s) => keys.get(if as_is { *s as usize } else { keys.len().wrapping_sub(1 + *s as usize) }).map(|&key| PlatformAt::On { piece: w, key, mid, face: 0 }),
                _ => None,
            };
            let off = Issue::PlatformOffTrack { node: m };
            let list: Option<Vec<PlatformAt>> = sd.at.iter().map(on).collect();
            sd.at = PlatformsAt(list.ok_or(off)?);
        } else {
            sd.at = net.anchor_at(w, mid, sd.one);
        }
        for d in [&mut ow, &mut ov] {
            if d.a == m {
                d.a = j;
            }
            if d.b == m {
                d.b = j;
            }
        }
        let mut ops = vec![Op::Node { id: j, data: Some(old) }, Op::Node { id: m, data: Some(nd) }, Op::Edge { id: w, data: Some(ow) }, Op::Edge { id: v, data: Some(ov) }, Op::Station { node: m, data: Some(sd) }];
        let inv = self.w.sketch(Op::Batch(ops.clone()), false).map_err(|e| e.into_iter().next().unwrap_or(Issue::PlatformJoint { node: m }))?;
        let lines = self.clear_lines(m, w, flipped);
        self.w.unsketch(inv);
        ops.extend(lines?);
        if by_slot {
            crate::track::world::plats_renamed(&self.w.net, &mut ops, |a, side, k| {
                if a != m {
                    return (side, k);
                }
                let slot = if as_is { k as usize } else { keys.len().wrapping_sub(1 + k as usize) };
                (side ^ flipped as u8, keys.get(slot).copied().unwrap_or(k))
            });
        }
        Ok(ops)
    }

    /// T-4877: `clear_station_ops`' line ops, on the net with the move made (`m` now an anchor on `w`, the line records
    /// as they were): a line over `w` has its path in parts at the new cut (`cut_path`), with its kept return; a stop at `m`
    /// that the cut path does not reach (a line ending there, or turning back) is routed again, and refused
    /// (`OneWayNoWay`) where no way is left, unless the line was already broken. The one-way stops at `m` turn with its
    /// platforms where the node's heading and the piece's run opposite ways.
    fn clear_lines(&mut self, m: u32, w: u32, flipped: bool) -> Result<Vec<Op>, Issue> {
        let net = &self.w.net;
        let Some((_, k)) = net.cut_at(m) else { return Err(Issue::PlatformJoint { node: m }) };
        let over = |path: &[PathEntry]| path.iter().any(|&p| path_edge(p) == w);
        let mut ops: Vec<Op> = vec![];
        // (line, its return before the cut, whether it stops at m)
        let mut hit: Vec<(u32, Option<crate::track::net::RoutedBack>, bool)> = vec![];
        for l in 0..net.line_count() as u32 {
            if !net.line_ok(l) || net.line_bus.get(l as usize).is_some_and(|b| b.is_some()) || net.line_ferry.get(l as usize).is_some_and(|f| f.is_some()) {
                continue;
            }
            let Some(mut d) = net.line_data(l) else { continue };
            let back = net.line_back.get(l as usize).cloned().flatten();
            let stops = d.stops.contains(&m);
            if !stops && !over(&d.path) && !back.as_ref().is_some_and(|b| over(&b.path)) {
                continue;
            }
            if flipped {
                d.ones_flipped(|n| n == m);
            }
            d.path = net.cut_path(&d.path, w, k);
            ops.push(Op::Line { id: l, data: Some(d) });
            hit.push((l, back, stops));
        }
        // the lines as cut, so the stops at m are checked and routed on them
        let inv = self.w.sketch(Op::Batch(ops.clone()), false).map_err(|e| e.into_iter().next().unwrap_or(Issue::PlatformJoint { node: m }))?;
        let net = &self.w.net;
        let mut out: Vec<Op> = vec![];
        let mut refused = None;
        for (op, (l, back, stops)) in ops.into_iter().zip(hit) {
            let Op::Line { data: Some(mut d), .. } = op else { continue };
            let once = net.line_runs_once(l);
            let mut rerouted = false;
            if stops && net.check_route(l, &d.stops, &d.path, once).is_err() {
                let new = net.route_hops(&d.stops, net.line_rules(l)).ok().filter(|np| net.check_route(l, &d.stops, np, once || net.runs_once(l, &d.stops, np)).is_ok());
                match new {
                    Some(np) => {
                        d.path = np;
                        rerouted = true;
                    }
                    None if net.line_broken.get(l as usize).copied().unwrap_or(false) => {}
                    None => {
                        refused.get_or_insert(l);
                    }
                }
            }
            out.push(Op::Line { id: l, data: Some(d) });
            // a line set again drops its kept return: put back, in parts where it ran over the piece
            if let (Some(b), false) = (back, rerouted) {
                out.push(Op::Back { id: l, back: Some(crate::track::net::RoutedBack { stops: b.stops.clone(), path: net.cut_path(&b.path, w, k) }) });
            }
        }
        self.w.unsketch(inv);
        match refused {
            Some(line) => Err(Issue::OneWayNoWay { line }),
            None => Ok(out),
        }
    }

    /// T-4877: planning (`plan`, given the pieces that joined another, `Remap`) that asks a station to move (`Issue::StationClear`) with the
    /// move made on a sketch, and planned again on it, until it asks no more. The plan's result and the ops of the moves, to go
    /// before the plan's own; the net is as it was. The new nodes are released where it fails; one that goes ahead is the
    /// caller's to release if the edit then fails (`fresh_nodes`).
    pub(super) fn with_clear<R>(&mut self, mut plan: impl FnMut(&mut Self, &Remap) -> Result<R, Issue>) -> Result<(R, Vec<Op>), Issue> {
        let (mut moves, mut invs, mut fresh, mut remap): (Vec<Op>, Vec<Op>, Vec<u32>, Remap) = (vec![], vec![], vec![], vec![]);
        let r = loop {
            match plan(self, &remap) {
                Err(Issue::StationClear { node, piece }) => {
                    if invs.len() >= 8 {
                        break Err(Issue::PlatformJoint { node });
                    }
                    match self.clear_station_ops(node, piece) {
                        Ok((ops, j, gone)) => {
                            fresh.push(j);
                            remap.extend(gone);
                            match self.w.sketch(Op::Batch(ops.clone()), false) {
                                Ok(inv) => {
                                    invs.push(inv);
                                    moves.extend(ops);
                                }
                                Err(e) => break Err(e.into_iter().next().unwrap_or(Issue::PlatformJoint { node })),
                            }
                        }
                        Err(i) => break Err(i),
                    }
                }
                r => break r,
            }
        };
        for inv in invs.into_iter().rev() {
            self.w.unsketch(inv);
        }
        match r {
            Ok(v) => Ok((v, moves)),
            Err(i) => {
                self.release(&fresh, &[]);
                Err(i)
            }
        }
    }

    /// T-4877: the nodes `ops` makes new (`with_clear`'s joints), for the caller to release where the edit does not go through.
    pub(super) fn fresh_nodes(&self, ops: &[Op]) -> Vec<u32> {
        let mut out = vec![];
        for o in ops {
            match o {
                Op::Node { id, data: Some(_) } if !self.w.net.node_ok(*id) => out.push(*id),
                Op::Batch(v) => out.extend(self.fresh_nodes(v)),
                _ => {}
            }
        }
        out
    }

    pub(super) fn release(&mut self, nodes: &[u32], edges: &[u32]) {
        for &n in nodes {
            self.w.net.release_node(n);
        }
        for &e in edges {
            self.w.net.release_edge(e);
        }
    }

    /// The drawing preview: what `add_route` with these arguments would do, without doing it.
    /// Returns [ok (1/0), cost US$M, length m, vertex count, then per vertex x, y, radius used,
    /// speed limit km/h, then the polyline as x, y, height (m) triples]. `issue_kinds()` holds
    /// the problems when not ok.
    pub fn preview_route(&mut self, ends: &[f64], pis: &[f64], tracks: u8, flying: bool) -> Vec<f64> {
        self.preview_lanes.clear();
        self.preview_speeds.clear();
        self.preview_member = false;
        self.preview_marks.clear();
        self.preview_ramps.clear();
        self.preview_dots.clear();
        let (op, verts, nn, ne) = match self.route_op(ends, pis, tracks, flying) {
            Ok(v) => v,
            Err(i) => {
                self.refuse(i);
                return vec![0.0; 5];
            }
        };
        // T-3027: the shape is fitted with the ramps it was laid with
        let kind = self.route_kind_of(tracks);
        let _ramps = geom::ramps_scope(Ramps::of(self.route_ramp_m, kind));
        // T-3103: a junction's flat badge only where two moves through it can cross; on a refused
        // edit, every junction it would make (T-5245: shown while placing track)
        let js: Vec<u32> = self.route_junctions.iter().map(|j| j.0).collect();
        let pieces = self.route_pieces.clone();
        let all_pieces: Vec<u32> = pieces.iter().chain(&self.route_flyover_edges).copied().collect();
        // T-5171 (Slice 3): every route preview reads its laid pieces' polylines from the trial network via the
        // unified evaluator (`preview_route_pieces`), matching built track with zero drift.
        let fallback = (!all_pieces.is_empty()).then(|| op.clone());
        let r = self.w.trial_light(op, |w| {
            let crosses = js.iter().map(|&n| crate::track::capacity::junction_crosses(&w.net, n)).collect::<Vec<_>>();
            let ways = pieces.iter().map(|&e| w.net.edge_way(e)).collect::<Vec<u8>>();
            let drawn = (!all_pieces.is_empty()).then(|| preview_route_pieces(&w.net, &all_pieces));
            (crosses, ways, drawn)
        });
        let crosses = r.as_ref().map_or_else(|_| vec![true; js.len()], |v| v.1 .0.clone());
        self.route_ways = r.as_ref().map_or_else(|_| vec![], |v| v.1 .1.clone());
        let mut route_drawn = r.as_ref().ok().and_then(|v| v.1 .2.clone());
        let r = r.map(|v| v.0);
        if route_drawn.is_none() {
            if let Some(op) = fallback {
                if let Ok(inv) = self.w.sketch(op, false) {
                    route_drawn = Some(preview_route_pieces(&self.w.net, &all_pieces));
                    self.w.unsketch(inv);
                }
            }
        }
        self.release(&nn, &ne);
        let r = if self.bridge_refused { r.map_err(|i| bridge_refusal(i, &self.bridge_short)) } else { r };
        let shape = std::mem::take(&mut self.route_bridged);
        // Keep `verts` (curve labels, bend pivot, end heading) on the shifted track line.
        let (verts, shape) = match self.route_shift {
            0.0 => (verts, shape),
            d => {
                let scaled = self.w.net.frame().scaled();
                let shape = if shape.is_empty() { shape } else { moved_left(&shape, d, scaled).unwrap_or(shape) };
                let verts = moved_left(&verts, d, scaled).unwrap_or(verts);
                (verts, shape)
            }
        };
        let mut out = self.preview_out(r, &verts, &shape, tracks.min(2), kind);
        if out.len() > 5 {
            if let Some((pts, speeds, lanes, member)) = route_drawn.filter(|b| !b.0.is_empty()) {
                let p0 = 5 + 4 * verts.len();
                out.truncate(p0);
                out.extend_from_slice(&pts);
                self.preview_speeds = speeds;
                self.preview_lanes = lanes;
                self.preview_member = member;
            }
        }
        for (j, _) in self.route_junctions.iter().zip(&crosses).filter(|c| *c.1) {
            self.preview_marks.extend([j.1[0], j.1[1], 1.0, 0.0]);
        }
        if !self.route_express.is_empty() && out.len() > 5 {
            // T-711: the multiplier over both pairs' track, as the price is
            let kind = self.route_kind_of(tracks);
            let (fl, tl, _) = self.w.preview(if shape.is_empty() { &verts } else { &shape }, 2, kind);
            let (fe, te, _) = self.w.preview(&self.route_express, 2, kind);
            let base = BASE_COST_PER_KM * (fl.len + fe.len) / 1000.0 * crate::track::cost::price_scale(2, kind);
            out[4] = if base > 0.0 { (tl + te) / base } else { 0.0 };
            // a quad route's express pair, drawn on from the end back to the start (T-255)
            let mut back = self.route_express.clone();
            back.reverse();
            let f = self.w.net.fit(&back);
            let end = verts[verts.len() - 1];
            // -1: no track between the pairs' own ends (T-423), so the ghost draws no step there
            let joint = if (back[0].x - end.x).hypot(back[0].y - end.y) > 0.5 { -1.0 } else { self.preview_speeds.last().copied().unwrap_or((V_TOP * 3.6) as f32) };
            self.preview_speeds.push(joint);
            self.preview_lanes.push(255);
            render_samples(&f.pieces, &f.vert, &mut out);
            self.preview_speeds.extend(render_speeds(&f.pieces, &f.vert, kind.v_cap_on(&f.vert), false));
            self.preview_lanes.resize(self.preview_speeds.len(), 255);
        }
        // T-3168: each flyover crossing leg's slowest curve, for the map's curve label beside it (its polyline is
        // already in `out` via `route_flyover_edges` -> `preview_route_pieces`)
        self.preview_leg_rows.clear();
        if out.len() > 5 {
            let cap = self.route_kind_of(tracks).v_cap();
            for leg in &self.route_legs {
                let f = geom::with_ramps(Ramps::exact(RAMP_PER_LEVEL), || self.w.net.fit(leg));
                let mut rows = vec![];
                vertex_rows(&f, leg, &mut rows, cap, false);
                if let Some(slow) = rows.chunks_exact(4).filter(|r| r[2] > 0.0).min_by(|a, b| a[3].total_cmp(&b[3])) {
                    self.preview_leg_rows.extend_from_slice(slow);
                }
            }
        }
        self.route_vertices = verts;
        out
    }

    /// T-3168: the last route preview's flyover crossing legs' slowest curves, one per leg: x, y (the
    /// curve's middle), radius, km/h, as `preview_route`'s vertices.
    pub fn preview_leg_curves(&self) -> Vec<f64> {
        self.preview_leg_rows.clone()
    }

    /// T-4994: the tracks of a wider piece the last route preview joined (`bundle_ends`): world x, y and end (0 start,
    /// 1 end) per picked track, for dots on the map.
    pub fn preview_dots(&self) -> Vec<f64> {
        self.preview_dots.clone()
    }

    /// T-3092: how many of the junctions the last route asked about makes fell back to flat ones
    /// for want of room for a flyover (with `flying` set).
    pub fn route_flyovers_flat(&self) -> u32 {
        self.flyover_fell_back
    }

    /// T-418: whether routes after this are drawn through their end (`tangent_arc`): a route with
    /// no PIs from an end with a heading to open ground becomes one tangent arc (quad only from a
    /// loose quad end, T-423).
    pub fn set_route_tangent(&mut self, on: bool) {
        self.route_tangent = on;
    }

    /// T-817: the design speed of routes after this, km/h: their curves are laid out for it, up to
    /// `design_radius(kmh)`, and so are corners a reshape or node drag moves or adds (T-1898).
    /// Clamped to `DESIGN_MIN_KMH`..320 (T-3121: any speed, below 160 too, curves as tight as it
    /// allows); 160 is the drawing tool as before.
    pub fn set_design_speed(&mut self, kmh: f64) {
        let kmh = design_kmh(kmh);
        self.route_cap = design_radius(kmh);
        self.route_kmh = kmh;
    }

    /// T-3169: the flyover target max speed of routes after this, km/h, clamped as the design
    /// speed is: a real flyover's crossing leg takes no curve under its radius where it has the
    /// room, and falls back to a tighter one where it has not (`flyover::lay_flyover`).
    pub fn set_flyover_speed(&mut self, kmh: f64) {
        let kmh = if kmh.is_finite() { kmh.clamp(DESIGN_MIN_KMH, DESIGN_SPEEDS[DESIGN_SPEEDS.len() - 1]) } else { FLYOVER_KMH };
        self.flyover_r = design_radius(kmh);
    }

    /// T-4865: centre-to-centre spacing between parallel tracks of routes laid after this, m (`TRACK_PITCH_M`..=`TRACK_PITCH_MAX_M`).
    pub fn set_track_spacing(&mut self, m: f64) {
        self.route_pitch = if m.is_finite() { m.clamp(TRACK_PITCH_M, TRACK_PITCH_MAX_M) } else { TRACK_PITCH_M };
    }

    /// T-4865: the track spacing currently set for routes, m (`set_track_spacing`).
    pub fn route_pitch(&self) -> f64 {
        self.route_pitch
    }

    /// T-817: whether double track drawn after this (routes and stations on open ground) is
    /// high-speed track. Quad is two high-speed doubles; single track never is.
    pub fn set_route_hsr(&mut self, on: bool) {
        self.route_hsr = on;
    }

    /// T-2926: the track kind the drawing tool lays, by `TrackKind` number: 3 is tram track (always
    /// double; `set_route_hsr` and the track count are ignored while it is set), 2 street tram track
    /// (used from T-2927), anything else the rail kinds `set_route_hsr` picks between.
    pub fn set_route_kind(&mut self, kind: u8) {
        self.route_kind = TrackKind::from_u8(kind).filter(|k| k.spec().family != 0).unwrap_or_default();
    }

    /// T-2927: the street (longitude, latitude pairs, flat) the next street tram routes follow, the line
    /// `trace_kind` fitted them to; empty for none. Where the track lies more than `STREET_HALF_M` from
    /// it, it is tram track.
    pub fn set_route_street(&mut self, lonlat: &[f64]) {
        let f = self.w.net.frame();
        self.route_street = lonlat.chunks_exact(2).map(|p| f.from_lonlat(p[0], p[1])).collect();
    }

    pub(super) fn route_kind_of(&self, _tracks: u8) -> TrackKind {
        if self.route_kind.spec().family != 0 { self.route_kind } else { TrackKind::from_hsr(self.route_hsr) }
    }

    /// T-1615: whether routes after this ramp over or under track they would cross flat.
    pub fn set_route_ramp(&mut self, on: bool) {
        self.route_ramp = on;
    }

    /// T-1685: the next route (preview or add) runs beside track: `to_edge` the piece its end is
    /// beside (u32::MAX for none; `beside_ends`). `from_edge` is unused since T-1721, where a start
    /// anywhere may come in to the line. Used once.
    pub fn set_route_beside(&mut self, _from_edge: u32, to_edge: u32) {
        self.route_beside = (to_edge != u32::MAX).then_some(to_edge);
    }

    /// T-5172 (Slice 4): exact track identity picked under the pointer at the start and end of the next
    /// route (preview or add): 8 numbers `[piece0, slot0, chainage0, slot0b, piece1, slot1, chainage1, slot1b]`
    /// (or 6 numbers `[piece0, slot0, chainage0, piece1, slot1, chainage1]` with no `slot_b`).
    /// `piece < 0` or non-finite for none; `slot` in piece a->b slot order, resolved to `TrackRec::key`;
    /// `slot_b >= 0` optional second rail when a multi-track pick sits between two rails; `chainage` in ground m.
    /// Used once.
    pub fn set_route_pick(&mut self, p: &[f64]) {
        let mut out = [None; 2];
        let stride = if p.len() >= 8 { 4 } else if p.len() >= 6 { 3 } else { 0 };
        if stride > 0 {
            let net = &self.w.net;
            for k in 0..2 {
                let (pe, sl, s) = (p[stride * k], p[stride * k + 1], p[stride * k + 2]);
                let sl2 = if stride == 4 { p[stride * k + 3] } else { -1.0 };
                if pe.is_finite() && pe >= 0.0 && sl.is_finite() && sl >= 0.0 {
                    let piece = pe as u32;
                    let slot = sl as usize;
                    if net.edge_ok(piece) {
                        let recs = net.edge_recs[piece as usize].recs();
                        if let Some(rec) = recs.get(slot) {
                            let key2 = (sl2.is_finite() && sl2 >= 0.0)
                                .then(|| recs.get(sl2 as usize).map(|r| r.key))
                                .flatten()
                                .filter(|&k2| k2 != rec.key);
                            let chainage = if s.is_finite() { s.clamp(0.0, net.edge_len[piece as usize]) } else { f64::NAN };
                            out[k] = Some(TrackPick { piece, key: rec.key, key2, chainage });
                        }
                    }
                }
            }
        }
        self.route_pick = Some(out);
    }

    /// T-5255: opt-in gate for non-adjacent outer-pair parting at 3+ track bundle ends (off by default).
    pub fn set_route_outer_parting(&mut self, on: bool) {
        self.route_outer_parting = on;
    }

    /// T-3137 / T-5171: per piece of the last route (preview or add) in the order drawn, its way after the edit:
    /// 0 both, 1 along the drawing, 2 against (for one-way ghost chevrons).
    pub fn route_ways(&self) -> Vec<u8> {
        self.route_ways.clone()
    }

    /// T-4776: how many tracks each piece of the last route asked about (preview or add) has side by side: 4 for the 4
    /// button's one piece, 2 for double track and each pair of an old quad's, 1 for single track.
    pub fn route_tracks(&self) -> u8 {
        self.route_tracks
    }

    /// The circle of the last route preview's tangent arc (T-418): centre x, y and ground radius,
    /// even when the route was refused; empty when it had none.
    pub fn route_arc(&self) -> Vec<f64> {
        self.route_arc.clone()
    }

    /// A real railway's line as corners for `add_route` (T-727, `trace.rs`): `lonlat` the line as
    /// lon, lat pairs from one end to the other, `tol` how far the track may lie from it (ground
    /// m), quad track (`tracks` 4) keeping its inner track at 100 m, curves laid out for the design
    /// speed (`set_design_speed`, T-1290). Returns [worst, mean distance
    /// (m), corner count, then each corner's x, y, radius (0 auto), level], or empty if it cannot
    /// be fitted.
    pub fn trace_route(&self, lonlat: &[f64], tol: f64, tracks: u8, level: f64) -> Vec<f64> {
        let mut t = self.trace_start(lonlat, tol, tracks, level);
        while !t.step() {}
        t.result()
    }

    /// `trace_route` in steps (T-754): `step` until it says done, then `result`.
    pub fn trace_start(&self, lonlat: &[f64], tol: f64, tracks: u8, level: f64) -> RouteTrace {
        let f = self.w.net.frame();
        let line: Vec<(f64, f64)> = lonlat.chunks_exact(2).map(|p| f.from_lonlat(p[0], p[1])).collect();
        let out = outer_offset_at(tracks as usize, self.route_pitch);
        let r_min = TRACE_MIN_RADIUS + if out > TRACK_PITCH_M / 2.0 + 1e-6 { out } else { 0.0 };
        RouteTrace { t: crate::track::trace::Tracer::new(&line, f.scaled(), tol, r_min, self.route_cap, Lv::of_levels(level)) }
    }

    /// T-2927: `trace_start` for track kind `kind` (`TrackKind` number; a street's line for street
    /// tram track): curves from that kind's smallest radius up to the radius of its top speed; on `tracks` 3 or more, the
    /// inner track's (T-3968, as `add_route` refuses otherwise).
    pub fn trace_kind(&self, lonlat: &[f64], tol: f64, kind: u8, tracks: u8, level: f64) -> RouteTrace {
        let f = self.w.net.frame();
        let line: Vec<(f64, f64)> = lonlat.chunks_exact(2).map(|p| f.from_lonlat(p[0], p[1])).collect();
        let k = TrackKind::from_u8(kind).unwrap_or_default();
        let r_min = route_min_radius(k, tracks, self.route_pitch);
        RouteTrace { t: crate::track::trace::Tracer::new(&line, f.scaled(), tol, r_min, design_radius(k.spec().v_cap_kmh).max(r_min), Lv::of_levels(level)).tight() }
    }

    /// T-3129: a road's line (lon, lat pairs) as rail track: `trace_kind` for the regular or high-speed
    /// kind, but each curve as wide as the design speed's radius (`set_design_speed`) allows while it
    /// passes within `tol` ground m of the road's corner; a piece of `tracks` 3 or more keeps its inner track at the kind's
    /// least radius (T-3968: any count, as `add_route` refuses otherwise).
    pub fn trace_road(&self, lonlat: &[f64], tol: f64, hsr: bool, tracks: u8, level: f64) -> RouteTrace {
        let f = self.w.net.frame();
        let line: Vec<(f64, f64)> = lonlat.chunks_exact(2).map(|p| f.from_lonlat(p[0], p[1])).collect();
        let r_min = route_min_radius(TrackKind::from_hsr(hsr), tracks, self.route_pitch);
        RouteTrace { t: crate::track::trace::Tracer::new(&line, f.scaled(), tol, r_min, self.route_cap.max(r_min), Lv::of_levels(level)).tight_within(tol) }
    }

    /// The node the last `add_route` ended at, so the next segment can start from it (T-418).
    pub fn route_end(&self) -> u32 {
        self.route_end
    }

    /// T-4865: `n` tracks spaced `self.route_pitch` m apart about the centre line (`TrackRec::off` left `None` at `TRACK_PITCH_M`).
    fn tracks_spaced(&self, n: u8) -> Tracks {
        let mut t = Tracks::new(n);
        if n >= 2 && (self.route_pitch - TRACK_PITCH_M).abs() > 1e-3 {
            let half = (n as f64 - 1.0) / 2.0;
            for (slot, r) in t.recs_mut().iter_mut().enumerate() {
                let cm = ((half - slot as f64) * self.route_pitch * 100.0).round() as i16;
                r.off = (cm != 0).then_some(cm);
            }
        }
        t
    }

    /// Edges for the pieces of a stroke (`stroke_pieces`) from node `a` to node `b`, with new
    /// joints between them.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn push_pieces(&mut self, pieces: &[(Vec<Pi>, TrackKind)], a: u32, b: u32, tracks: u8, ops: &mut Vec<Op>, nodes: &mut Vec<u32>, edges: &mut Vec<u32>) {
        let mut from = a;
        let laid = self.tracks_spaced(tracks);
        for (k, (p, kind)) in pieces.iter().enumerate() {
            let kind = *kind;
            let to = if k + 1 == pieces.len() {
                b
            } else {
                let joint = *p.last().unwrap();
                let n = self.w.net.alloc_node();
                nodes.push(n);
                ops.push(Op::Node { id: n, data: Some(NodeData { x: joint.x, y: joint.y, level: joint.level, flying: false }) });
                n
            };
            let edge = self.w.net.alloc_edge();
            edges.push(edge);
            ops.push(Op::Edge { id: edge, data: Some(EdgeData { a: from, b: to, tracks: laid.clone(), pis: p[1..p.len() - 1].to_vec(), built: false, off: false, thru: vec![], kind, sep: false, day: 0, limit: 0, ramp: stored_ramp(self.route_ramp_m, kind), bundle: Default::default() }) });
            from = to;
        }
    }

    /// Draw a route as blueprint (one undoable edit). Same arguments as `preview_route`.
    pub fn add_route(&mut self, ends: &[f64], pis: &[f64], tracks: u8, flying: bool) -> u32 {
        let (op, _, nn, ne) = match self.route_op(ends, pis, tracks, flying) {
            Ok(v) => v,
            Err(i) => return self.refuse(i),
        };
        let r = self.run(op);
        let net = &self.w.net;
        self.route_ways = if r == 0 { self.route_pieces.iter().map(|&e| net.edge_way(e)).collect() } else { vec![] };
        if r != 0 {
            self.release(&nn, &ne);
            if self.bridge_refused && self.money_short.is_none() {
                self.issues = bridge_refusal(std::mem::take(&mut self.issues), &self.bridge_short);
            }
        }
        r
    }

}

/// Non-station node/flat-crossing clearance for auto crossovers and `part_route` stub clearance, m.
pub(super) const BRANCH_CLEAR: f64 = 20.0;
/// T-5173: turnout clearance past a track's own platform end (branches and crossovers), m.
pub(super) const PLAT_TURNOUT_CLEAR: f64 = 5.0;

/// T-1155: a route end on a station's node or on track within its platform, as the end the route
/// takes instead, with the station's position when the route branches off (so it leaves away
/// T-4994 / T-5168 / T-5171: the ghost polylines, per-segment km/h, `Strokes.lane` values, and `F_MEMBER` flag of
/// the pieces `pieces` laid by a route plan, read from the trial network `net` via the unified rail position evaluator
/// (`track_off_with_held`: base + end easing/hold + station spread), matching `network.ts::trackPoints`. Consecutive
/// single-stroke pieces that meet at the same point are stitched cleanly; separate tracks or disjoint pieces are
/// separated by a `-1.0` speed entry.
fn preview_route_pieces(net: &Network, pieces: &[u32]) -> (Vec<f64>, Vec<f32>, Vec<u8>, bool) {
    let drawn = net.drawn_tracks_for(pieces);
    let spreads = net.spread_all();
    let scaled = net.frame().scaled();
    let mut pts: Vec<f64> = vec![];
    let mut speeds: Vec<f32> = vec![];
    let mut lanes: Vec<u8> = vec![];
    let mut member = false;
    let mut prev_b: Option<u32> = None;
    for &e in pieces {
        if !net.edge_ok(e) {
            continue;
        }
        let ei = e as usize;
        let pcs = net.edge_pieces(e);
        if pcs.is_empty() {
            continue;
        }
        let vert = net.edge_vert(e);
        let len = net.edge_len[ei];
        let n = net.edge_tracks[ei];
        let kind = net.edge_kind[ei];
        let busway = kind.is_busway();
        let trs: Vec<(crate::track::compile::TrackId, f64, [f32; 2])> = net
            .piece_tracks(e)
            .map(|t| {
                let own = net.track(t).off as f64;
                let end = drawn.get(&t).copied().unwrap_or([own as f32; 2]);
                (t, own, end)
            })
            .collect();
        if trs.is_empty() {
            continue;
        }
        let has_spread = !busway && spreads.pieces.contains(&e);
        let eases = if busway { &[][..] } else { net.edge_recs[ei].eases() };
        let has_ease = !eases.is_empty();
        let moves = !busway
            && (has_ease
                || trs.iter().any(|&(_, o, end)| {
                    let ea = if end[0].is_finite() { end[0] as f64 } else { o };
                    let eb = if end[1].is_finite() { end[1] as f64 } else { o };
                    (ea - o).abs() > 1e-6 || (eb - o).abs() > 1e-6
                }));
        let full_s = !busway
            && n == 1
            && {
                let (_, o, end) = trs[0];
                let ea = if end[0].is_finite() { end[0] as f64 } else { o };
                let eb = if end[1].is_finite() { end[1] as f64 } else { o };
                crate::track::drawn::is_full_s(1, o, ea, eb)
            };
        let held = if !busway && n == 1 { net.held_for(e, trs[0].1, trs[0].2) } else { None };
        let reach = if n == 1 {
            if held.is_some() {
                LEG_REACH_M.min(len)
            } else if full_s {
                len
            } else {
                EASE_M.min(len)
            }
        } else {
            trs.iter()
                .fold(0.0f64, |acc, &(_, o, end)| {
                    let ea = if end[0].is_finite() { end[0] as f64 } else { o };
                    let eb = if end[1].is_finite() { end[1] as f64 } else { o };
                    let rl = crate::track::drawn::taper_lens(n as usize, [ea - o, eb - o], len);
                    acc.max(rl[0]).max(rl[1])
                })
                .max(1.0)
        };
        let mut zones: Vec<f64> = vec![];
        if has_spread {
            for &(_, p) in &spreads.pushes {
                if p.piece == e {
                    zones.extend([p.s[0] - p.l[0], p.s[0], p.s[1], p.s[1] + p.l[1]]);
                }
            }
        }
        let mut ease_spans: Vec<(f64, f64)> = vec![];
        if has_ease {
            for te in eases {
                let (d, p, l) = (te.d_m(), te.pos_m(), te.len_m());
                if d[0].abs() > 1e-9 && l[0] > 0.0 {
                    ease_spans.push((p[0], p[0] + l[0]));
                    zones.extend([p[0], p[0] + l[0]]);
                }
                if d[1].abs() > 1e-9 && l[1] > 0.0 {
                    ease_spans.push((p[1] - l[1], p[1]));
                    zones.extend([p[1] - l[1], p[1]]);
                }
            }
        }
        let in_s = |s: f64| {
            (has_spread
                && spreads
                    .pushes
                    .iter()
                    .any(|&(_, p)| p.piece == e && ((s > p.s[0] - p.l[0] && s < p.s[0]) || (s > p.s[1] && s < p.s[1] + p.l[1]))))
                || ease_spans.iter().any(|&(a, b)| s > a && s < b)
        };
        let varies = |s: f64| (moves && (s < reach || s > len - reach)) || ((has_spread || has_ease) && in_s(s));
        let zone_in = |s0: f64, s1: f64| zones.iter().any(|&z| z > s0 + 1e-6 && z < s1 - 1e-6);
        let off_at = |t: usize, s: f64| net.track_off_with_held(e, trs[t].0, trs[t].2, if t == 0 { held.as_ref() } else { None }, s);
        let mut ss = render_chainages(pcs, vert);
        if (moves || has_spread) && len > 0.0 {
            let mut extra = vec![];
            for w in ss.windows(2) {
                let (s0, s1) = (w[0], w[1]);
                if s1 - s0 > OFFSET_STEP_M && (varies(s0) || varies(s1) || zone_in(s0, s1)) {
                    let mut d = OFFSET_STEP_M;
                    while d < s1 - s0 - 1e-6 {
                        let s = s0 + d;
                        if varies(s) {
                            extra.push(s);
                        }
                        d += OFFSET_STEP_M;
                    }
                    for &z in &zones {
                        if z > s0 + 1e-6 && z < s1 - 1e-6 {
                            extra.push(z);
                        }
                    }
                }
            }
            if !extra.is_empty() {
                ss.extend(extra);
                ss.sort_by(f64::total_cmp);
                ss.dedup_by(|a, b| (*a - *b).abs() < 1e-6);
            }
        }
        if ss.len() < 2 {
            continue;
        }
        let cap = net.v_cap(e);
        let old = net.edge_ramp[ei] == 0;
        let lims = geom::limits(pcs, vert, old, cap);
        let wide_double = n == 2
            && trs.len() >= 2
            && ((trs[0].1 - trs[1].1).abs() > TRACK_PITCH_M + 1e-3
                || (0..2).any(|w| {
                    let a = if trs[0].2[w].is_finite() { trs[0].2[w] as f64 } else { trs[0].1 };
                    let b = if trs[1].2[w].is_finite() { trs[1].2[w] as f64 } else { trs[1].1 };
                    (a - b).abs() > TRACK_PITCH_M + 1e-3
                }));
        let apart = !busway && (has_spread || (n == 2 && has_ease) || wide_double);
        if !busway && (n > 2 || apart) {
            member = true;
        }
        let tracks_out: Vec<Option<usize>> = if busway || n == 1 || (n == 2 && !apart) { vec![None] } else { (0..trs.len()).map(Some).collect() };
        let point_at = |only: Option<usize>, s: f64| {
            let (x, y, th) = geom::pos_at(pcs, s);
            let shift = if busway {
                0.0
            } else {
                match only {
                    Some(t) => off_at(t, s),
                    None if n == 1 => off_at(0, s),
                    None => (off_at(0, s) + off_at(1, s)) / 2.0,
                }
            };
            let (px, py) = if shift == 0.0 {
                (x, y)
            } else {
                let k = shift * kk(scaled, y);
                (x - th.sin() * k, y + th.cos() * k)
            };
            (px, py, geom::height_at(vert, s))
        };
        for only in tracks_out.iter().copied() {
            let (x0, y0, z0) = point_at(only, ss[0]);
            let dist = if pts.len() >= 3 { (pts[pts.len() - 3] - x0).hypot(pts[pts.len() - 2] - y0) } else { f64::INFINITY };
            let dz = if pts.len() >= 3 { (pts[pts.len() - 1] - z0).abs() } else { f64::INFINITY };
            let same_pt = tracks_out.len() == 1 && dist < 1e-3 && dz < 1e-3;
            // T-5171: `render_chainages` can dedup a piece's final sample within 0.5 m of a breakpoint; still stitch
            // continuous pieces sharing the joint node without emitting a `-1.0` break.
            let bridge_joint = !same_pt && tracks_out.len() == 1 && prev_b == Some(net.edge_a[ei]) && dist < 0.6 && dz < 0.2;
            let lane_at = |s: f64| {
                if busway {
                    255
                } else {
                    match only {
                        Some(_) => 0,
                        None if n == 1 => 0,
                        None => (255.0 * ((off_at(0, s) - off_at(1, s)).abs() / TRACK_PITCH_M).clamp(0.0, 1.0)).round() as u8,
                    }
                }
            };
            if bridge_joint {
                speeds.push((lims[0].v * 3.6) as f32);
                lanes.push(lane_at(ss[0]));
            } else if !pts.is_empty() && !same_pt {
                speeds.push(-1.0);
                lanes.push(0);
            }
            if !same_pt {
                pts.extend([x0, y0, z0]);
            }
            for &s in &ss[1..] {
                let (px, py, pz) = point_at(only, s);
                pts.extend([px, py, pz]);
            }
            for w in ss.windows(2) {
                let mid = (w[0] + w[1]) * 0.5;
                let i = lims.partition_point(|l| l.s0 <= mid).saturating_sub(1);
                speeds.push((lims[i].v * 3.6) as f32);
                lanes.push(lane_at(mid));
            }
        }
        prev_b = (tracks_out.len() == 1).then_some(net.edge_b[ei]);
    }
    (pts, speeds, lanes, member)
}

/// T-5121: the track of a 2+ track piece that a single-track route picks at route end `r`.
#[derive(Clone, Copy, Debug)]
pub(super) struct SingleTarget {
    /// Piece across `r.node` (or the original piece being split when `split` is true).
    pub edge: u32,
    /// Piece end at `r.node` (0 a, 1 b); for a split, 1 when the route leaves along a->b (across is the a-half's b end), else 0.
    pub w: usize,
    /// Slot on `edge` (in `edge`'s a->b slot order).
    pub slot: usize,
    /// Track's lateral offset looking out from `r.node` along the route (ground m, left positive).
    pub offset_m: f64,
    /// True when `r` splits `edge` mid-piece (`Op::Split` in `r.ops`).
    pub split: bool,
}

/// T-5172: lateral offset (m left looking along `th`) of picked track `pk` at `node`.
fn pick_aim_at_node(net: &Network, node: u32, th: f64, pk: TrackPick) -> Option<f64> {
    if !net.edge_ok(pk.piece) || !net.node_ok(node) {
        return None;
    }
    let len = net.edge_len[pk.piece as usize];
    let pcs = net.edge_pieces(pk.piece);
    if pcs.is_empty() {
        return None;
    }
    let w = if net.edge_a[pk.piece as usize] == node && net.edge_b[pk.piece as usize] == node {
        if pk.chainage.is_finite() && pk.chainage > len * 0.5 { 1 } else { 0 }
    } else if net.edge_a[pk.piece as usize] == node {
        0
    } else if net.edge_b[pk.piece as usize] == node {
        1
    } else {
        return None;
    };
    let s_end = if w == 0 { 0.0 } else { len };
    let off_m = match pk.key2 {
        Some(k2) => (net.track_off_at(pk.piece, pk.key, s_end) + net.track_off_at(pk.piece, k2, s_end)) * 0.5,
        None => net.track_off_at(pk.piece, pk.key, s_end),
    };
    let h_ab = geom::pos_at(pcs, s_end).2;
    Some(off_m * (th - h_ab).cos().signum())
}

/// T-4674 / T-5172 / T-5255: `Network::bundle_pick` for a route of `k` tracks leaving its end `r` (`out` its corners
/// from there): aimed at the picked track's drawn offset (`pick`: exact `(piece, key, key2, chainage)`), leaning to the
/// side the route bends to.
pub(super) fn end_pick(net: &Network, r: &Resolved, out: &[Pi], pick: Option<TrackPick>, k: usize, allow_outer_parting: bool) -> Option<crate::track::net::conns::BundlePick> {
    let (th, mine) = leaving(net, r, out);
    let aim = pick.and_then(|pk| pick_aim_at_node(net, r.node, th, pk));
    let explicit = pick.and_then(|pk| pk.key2.map(|k2| (pk.piece, pk.key, k2)));
    let lean = if mine > STRAIGHT_ON_M { 1.0 } else if mine < -STRAIGHT_ON_M { -1.0 } else { 0.0 };
    net.bundle_pick(r.node, th, k, aim, lean, explicit, allow_outer_parting)
}

/// T-4993: `Network::bundle_widen` for a route of `k` tracks leaving its end `r` (`out` its corners from there, `drawn_w`
/// its piece end at `r.node`), reading the narrower piece across `at_node` (differs from `r.node` when `end_station_shift`
/// moved a dead-end station's end onto a stub).
pub(super) fn end_widen(net: &Network, r: &Resolved, out: &[Pi], k: usize, drawn_w: usize, at_node: u32) -> Option<crate::track::net::conns::BundleWiden> {
    let (th, mine) = leaving(net, r, out);
    let lean = if mine > STRAIGHT_ON_M { 1.0 } else if mine < -STRAIGHT_ON_M { -1.0 } else { 0.0 };
    net.bundle_widen(at_node, th, k, drawn_w, lean)
}

/// T-4727: route end `r` (`toward` the route's next point) moved onto the track `e` m left of it looking out along the
/// route, across the way it leaves; an end with no heading (open ground) stays where it was clicked.
pub(super) fn on_track(r: &Resolved, e: f64, toward: (f64, f64), scaled: bool) -> Resolved {
    match nearer_dir(r, toward) {
        Some(dir) if e != 0.0 => {
            let k = e * kk(scaled, r.y);
            // Pin dirs to the heading we shifted across so end_leads never picks the opposite way.
            Resolved { x: r.x - dir.sin() * k, y: r.y + dir.cos() * k, dirs: vec![dir], ..r.clone() }
        }
        _ => r.clone(),
    }
}

/// T-4727: vertices `v` moved `d` ground m to the left looking from the first to the last: each leg moved parallel, each
/// corner to where its moved legs meet, a radius set on it kept concentric (a left turn's `d` less, a right turn's `d`
/// more), on the millimetre grid. None where a corner turns back on itself or a leg has no length.
pub(super) fn moved_left(v: &[Pi], d: f64, scaled: bool) -> Option<Vec<Pi>> {
    let n = v.len();
    // leg i's left normal, from vertex i to i + 1
    let normal = |i: usize| {
        let (dx, dy) = (v[i + 1].x - v[i].x, v[i + 1].y - v[i].y);
        let l = dx.hypot(dy);
        (l > 1e-9).then(|| (-dy / l, dx / l))
    };
    if n < 2 {
        return None;
    }
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let (m, turn) = if i == 0 || i == n - 1 {
            (normal(if i == 0 { 0 } else { n - 2 })?, 0.0)
        } else {
            let (a, b) = (normal(i - 1)?, normal(i)?);
            let c = 1.0 + a.0 * b.0 + a.1 * b.1;
            if c < 1e-3 {
                return None;
            }
            (((a.0 + b.0) / c, (a.1 + b.1) / c), a.0 * b.1 - a.1 * b.0)
        };
        let k = d * kk(scaled, v[i].y);
        let mut p = Pi { x: v[i].x + m.0 * k, y: v[i].y + m.1 * k, ..v[i] };
        if p.radius > 0.0 && turn != 0.0 {
            p.radius = (p.radius - d * turn.signum()).max(QUANT);
        }
        out.push(p.quantised());
    }
    Some(out)
}

/// T-4826: track end `end` of track `slot` of piece `piece` given id `id` in `ops`: in the piece's last record there, else
/// in one put first, so a piece the route splits is split with its ids (the halves keep their outer ends').
pub(super) fn set_end_id(ops: &mut Vec<Op>, net: &Network, piece: u32, slot: usize, end: usize, id: u32) {
    if let Some(Op::Edge { data: Some(d), .. }) = ops.iter_mut().rev().find(|o| matches!(o, Op::Edge { id, data: Some(_) } if *id == piece)) {
        d.tracks.recs_mut()[slot].end[end] = id;
    } else if let Some(mut d) = net.edge_data(piece) {
        d.tracks.recs_mut()[slot].end[end] = id;
        ops.insert(0, Op::Edge { id: piece, data: Some(d) });
    }
}

/// T-4674: track `slot` of piece `piece` given join `join` at its end `end` in `ops`, as `set_end_id` gives an id.
pub(super) fn set_end_join(ops: &mut Vec<Op>, net: &Network, piece: u32, slot: usize, end: usize, join: Join) {
    if let Some(Op::Edge { data: Some(d), .. }) = ops.iter_mut().rev().find(|o| matches!(o, Op::Edge { id, data: Some(_) } if *id == piece)) {
        d.tracks.recs_mut()[slot].join[end] = join;
    } else if let Some(mut d) = net.edge_data(piece) {
        d.tracks.recs_mut()[slot].join[end] = join;
        ops.insert(0, Op::Edge { id: piece, data: Some(d) });
    }
}

/// The heading a route leaves its end `r` by (one of `r.dirs`, which must be 1 or 2; `out` the route's corners from
/// there, 2 or more), and how far left of it the route lies 200 m out (`end_joins`).
pub(super) fn leaving(net: &Network, r: &Resolved, out: &[Pi]) -> (f64, f64) {
    let (dx, dy) = (out[1].x - r.x, out[1].y - r.y);
    let along = |th: f64| th.cos() * dx + th.sin() * dy;
    // (a loose end has one: the way it carries on, T-3190)
    let th = if r.dirs.len() == 1 || along(r.dirs[0]) >= along(r.dirs[1]) { r.dirs[0] } else { r.dirs[1] };
    let left_of = |x: f64, y: f64| th.cos() * (y - r.y) - th.sin() * (x - r.x);
    let f = geom::fit_in(out, net.frame().scaled());
    let mine = match f.pieces.is_empty() {
        true => out[1..].iter().map(|p| left_of(p.x, p.y)).find(|l| l.abs() > 0.5).unwrap_or(0.0),
        false => {
            let (x, y, _) = geom::pos_at(&f.pieces, f.len.min(200.0));
            left_of(x, y)
        }
    };
    (th, mine)
}

/// T-4067 / T-5172: the picked track end across the node at route end `r` (an existing node; `out` the route's corners
/// from there), where it connects to nothing (`Join::Loose`) or is linked by hand (`Join::Link`): as (piece end code, slot).
pub(super) fn link_pick(net: &Network, r: &Resolved, out: &[Pi], pick: Option<TrackPick>) -> Option<(u32, usize)> {
    let pk = pick?;
    if r.dirs.is_empty() || out.len() < 2 || !r.ops.is_empty() || !net.node_ok(r.node) || !net.edge_ok(pk.piece) {
        return None;
    }
    let (dx, dy) = (out[1].x - r.x, out[1].y - r.y);
    let along = |th: f64| th.cos() * dx + th.sin() * dy;
    let th = if r.dirs.len() == 1 || along(r.dirs[0]) >= along(r.dirs[1]) { r.dirs[0] } else { r.dirs[1] };
    let p = &net.node_ports[r.node as usize];
    let recs = net.edge_recs[pk.piece as usize].recs();
    let slot = recs.iter().position(|q| q.key == pk.key)?;
    let (pcs, len) = (net.edge_pieces(pk.piece), net.edge_len[pk.piece as usize]);
    if pcs.is_empty() {
        return None;
    }
    let mut best: Option<(f64, u32)> = None;
    for (j, &c) in p.ends().iter().enumerate() {
        if (c >> 1) != pk.piece || net.linked_onto(r.node, p, j).is_some() {
            continue;
        }
        let which = c & 1;
        let h = if which == 0 { geom::pos_at(pcs, 0.0).2 } else { geom::pos_at(pcs, len).2 + PI };
        if (h - th).cos() > 0.0 {
            continue;
        }
        let s_end = if which == 0 { 0.0 } else { len };
        let d = if pk.chainage.is_finite() { (pk.chainage - s_end).abs() } else { 0.0 };
        if best.is_none_or(|b| d < b.0) {
            best = Some((d, c));
        }
    }
    let (_, c) = best?;
    let which = (c & 1) as usize;
    matches!(recs[slot].join[which], Join::Loose | Join::Link).then_some((c, slot))
}

/// T-3956: a route this few metres off its start's heading 200 m out runs straight on.
pub(super) const STRAIGHT_ON_M: f64 = 1.0;

/// T-5172 / T-5173 / T-5232: `branch_end` — a station node takes no junction, so the route leaves the track
/// `PLAT_TURNOUT_CLEAR` (5 m) past the platform's end on the side `toward` lies (or a plain joint within `JOINT_SNAP`
/// of that), or carries on from a track end short of it. When branching fewer tracks than a bundle piece has, anchors
/// with no platform on the branching slot(s) are ignored (their `check_anchor` continues 1-to-1 across the split),
/// while node stations on other slots keep only the 1 m physical node-station margin. A station at the end of its
/// track, clicked on its node or with `toward` out past that end, is extended as it is. Any other end is unchanged.
pub(super) fn branch_end(net: &Network, end: End, toward: (f64, f64), pick: Option<TrackPick>, tracks: u8) -> Result<(End, Option<(f64, f64)>), Issue> {
    let station = |n: u32| net.node_ok(n) && net.platform_len(n) > 0 && net.node_ports[n as usize].n > 0;
    let branch_slots = |e: u32, s: f64| -> Option<Vec<usize>> {
        let n = net.edge_recs[e as usize].n() as usize;
        let k = tracks as usize;
        if k == 0 || k >= n {
            return None;
        }
        if k == 1 {
            if let Some(pk) = pick {
                if pk.piece == e {
                    if let Some(slot) = net.edge_recs[e as usize].slot_of(pk.key) {
                        return Some(vec![slot as usize]);
                    }
                }
            }
            return None;
        }
        let (px, py, th) = geom::pos_at(net.edge_pieces(e), s);
        let cross = (toward.0 - px) * (-th.sin()) + (toward.1 - py) * th.cos();
        let mut slots: Vec<usize> = if cross > 1e-3 {
            (0..k).collect()
        } else if cross < -1e-3 {
            (n - k..n).collect()
        } else if let Some(pk) = pick {
            if pk.piece == e {
                if let Some(slot) = net.edge_recs[e as usize].slot_of(pk.key) {
                    let sl = slot as usize;
                    let lo = if sl + k <= n { sl } else { n - k };
                    (lo..lo + k).collect()
                } else {
                    return None;
                }
            } else {
                return None;
            }
        } else {
            return None;
        };
        // `nearest_pairs` links a 2+ track branch to both directions (`leave` and `arrive`), so if the chosen
        // side's `k` slots are all one-way it also reaches the nearest opposite-way slot on the piece.
        let ways = net.slot_ways(e);
        let have = slots.iter().fold(0u8, |acc, &sl| acc | ways.get(sl).copied().unwrap_or(0));
        if have != 3 {
            let need = 3 & !have;
            let anchor_sl = if cross < -1e-3 { *slots.first().unwrap_or(&0) } else { *slots.last().unwrap_or(&0) };
            if let Some(extra) = (0..n).filter(|&sl| ways.get(sl).copied().unwrap_or(0) & need != 0).min_by_key(|&sl| sl.abs_diff(anchor_sl)) {
                slots.push(extra);
            }
        }
        Some(slots)
    };
    let hits_station = |e: u32, s: f64, m: u32| -> bool {
        match branch_slots(e, s) {
            Some(slots) => slots.iter().any(|&sl| super::crossovers::slot_has_platform(net, m, e, sl, false)),
            None => true,
        }
    };
    let node_margin_for = |e: u32, s: f64, m: u32| -> f64 {
        if hits_station(e, s, m) { PLAT_TURNOUT_CLEAR } else { 1.0 }
    };
    // T-4037 / T-5173 / T-5232: anchors on piece `e` whose platform on the branching slot(s) reaches chainage `s`
    let anchors_near = |e: u32, s: f64| {
        net.anchors_on(e)
            .filter_map(move |m| net.anchor_of(m).map(|a| (m, (a.1 - s).abs())))
            .filter(move |&(m, d)| hits_station(e, s, m) && d < net.platform_reach(m) + PLAT_TURNOUT_CLEAR - 1e-6)
    };
    let n = match end {
        End::Node(n) if station(n) => n,
        End::Node(n) if net.node_ok(n) && net.platform_len(n) > 0 && net.anchor_of(n).is_some() => n,
        End::Edge { e, x, y } if net.edge_ok(e) => {
            let (s, _) = net.project(e, x, y);
            let len = net.edge_len[e as usize];
            let ends = [(0, s), (1, len - s)]
                .into_iter()
                .map(|(w, d)| (net.end_node(e, w), d))
                .filter(|&(m, d)| station(m) && d < net.platform_reach(m) + node_margin_for(e, s, m) - 1e-6);
            match ends.chain(anchors_near(e, s)).min_by(|a, b| a.1.total_cmp(&b.1)) {
                Some((m, _)) => m,
                None => return Ok((end, None)),
            }
        }
        _ => return Ok((end, None)),
    };
    let i = n as usize;
    let (sx, sy, h) = (net.node_x[i], net.node_y[i], net.node_heading[i]);
    let d = net.platform_reach(n) + PLAT_TURNOUT_CLEAR;
    let (e, s) = match net.anchor_of(n) {
        // an anchor: along its piece from its middle, on the side `toward` lies
        Some((e, mid)) => {
            let th = geom::pos_at(net.edge_pieces(e), mid).2;
            (e, if (toward.0 - sx) * th.cos() + (toward.1 - sy) * th.sin() >= 0.0 { mid + d } else { mid - d })
        }
        None => {
            let p = net.node_ports[i];
            // the port on the side `toward` lies (side 1 leaves along the heading)
            let want = if (toward.0 - sx) * h.cos() + (toward.1 - sy) * h.sin() >= 0.0 { 1 } else { 0 };
            let Some(k) = (0..p.n as usize).find(|&k| p.side[k] == want) else {
                return Ok((End::Node(n), None));
            };
            let (e, which) = (p.end[k] >> 1, p.end[k] & 1);
            (e, if which == 0 { d } else { net.edge_len[e as usize] - d })
        }
    };
    let room = Issue::BranchNoRoom { node: n };
    match locate_or_stop(net, e, s) {
        Ok(Loc::Split(e2, s2)) => {
            // clear of another station's platform reaching in along that piece, or on it
            let len = net.edge_len[e2 as usize];
            for (w, dist) in [(0, s2), (1, len - s2)] {
                let m = net.end_node(e2, w);
                if m != n && station(m) && dist < net.platform_reach(m) + node_margin_for(e2, s2, m) - 1e-6 {
                    return Err(room);
                }
            }
            if anchors_near(e2, s2).any(|(m, _)| m != n) {
                return Err(room);
            }
            let (x, y, _) = geom::pos_at(net.edge_pieces(e2), s2);
            Ok((End::Edge { e: e2, x, y }, Some((sx, sy))))
        }
        Ok(Loc::Node(m)) => Ok((End::Node(m), Some((sx, sy)))),
        Err(m) if m != u32::MAX && net.node_ports[m as usize].n == 1 && net.platform_len(m) == 0 => Ok((End::Node(m), None)),
        Err(_) => Err(room),
    }
}

/// T-3690: a route end on track within a split's `SPLIT_ROOM` of the piece's end, where a click can
/// put it: on a plain joint (it becomes the junction, as a click on the joint makes), on a bare end
/// when the route carries on past it, else the split slid in to `SPLIT_ROOM` (a junction, a
/// station's node, a hairpin, a bare end the route heads back from). A piece too short for that is
/// left to refuse. Any other end is unchanged.
pub(super) fn split_room(net: &Network, end: End, toward: (f64, f64)) -> End {
    let End::Edge { e, x, y } = end else { return end };
    if !net.edge_ok(e) {
        return end;
    }
    let (s, _) = net.project(e, x, y);
    let len = net.edge_len[e as usize];
    if (SPLIT_ROOM..=len - SPLIT_ROOM).contains(&s) {
        return end;
    }
    let which = if s < len / 2.0 { 0 } else { 1 };
    let n = net.end_node(e, which);
    let i = n as usize;
    let p = &net.node_ports[i];
    if net.platform_len(i as u32) == 0 && net.edge_a[e as usize] != net.edge_b[e as usize] {
        if p.n == 2 && p.side[0] != p.side[1] {
            return End::Node(n);
        }
        if p.n == 1 {
            // into the track from its end, against the way to the route's next point
            let pcs = net.edge_pieces(e);
            let inner = geom::pos_at(pcs, if which == 0 { len.min(1.0) } else { (len - 1.0).max(0.0) });
            let (nx, ny) = (net.node_x[i], net.node_y[i]);
            if (inner.0 - nx) * (toward.0 - nx) + (inner.1 - ny) * (toward.1 - ny) < 0.0 {
                return End::Node(n);
            }
        }
    }
    // a little past the limit, so the chainage the split projects back to is not a hair short
    let room = SPLIT_ROOM + 0.1;
    if len < 2.0 * room {
        return end;
    }
    let (x, y, _) = geom::pos_at(net.edge_pieces(e), if which == 0 { room } else { len - room });
    End::Edge { e, x, y }
}

pub(super) fn bare_end(net: &Network, n: u32) -> bool {
    net.node_ok(n) && net.node_ports[n as usize].n == 1 && net.platform_len(n) == 0
}

/// T-3713: a bare track end the route reaches from the track's own side (it would turn back on itself
/// there) becomes a spot `SPLIT_ROOM` + 0.1 m in along that track, a branch as one clicked there. A piece
/// under twice that is left as it is.
pub(super) fn back_on_bare(net: &Network, end: End, toward: (f64, f64)) -> End {
    let End::Node(n) = end else { return end };
    if !bare_end(net, n) {
        return end;
    }
    let i = n as usize;
    let (e, which) = (net.node_ports[i].end[0] >> 1, net.node_ports[i].end[0] & 1);
    if !net.edge_ok(e) || net.edge_a[e as usize] == net.edge_b[e as usize] {
        return end;
    }
    let len = net.edge_len[e as usize];
    let room = SPLIT_ROOM + 0.1;
    if len < 2.0 * room {
        return end;
    }
    let pcs = net.edge_pieces(e);
    let inner = geom::pos_at(pcs, if which == 0 { len.min(1.0) } else { (len - 1.0).max(0.0) });
    let (nx, ny) = (net.node_x[i], net.node_y[i]);
    if (inner.0 - nx) * (toward.0 - nx) + (inner.1 - ny) * (toward.1 - ny) <= 0.0 {
        return end;
    }
    let (x, y, _) = geom::pos_at(pcs, if which == 0 { room } else { len - room });
    End::Edge { e, x, y }
}

/// T-3712: a route end on a ramp would split it, and a node has one level: the refusal names the ramp
/// (`split_plan` reads the same +-1 m).
pub(super) fn on_ramp_end(net: &Network, end: End) -> Result<(), Issue> {
    let End::Edge { e, x, y } = end else { return Ok(()) };
    if !net.edge_ok(e) {
        return Ok(());
    }
    let (s, _) = net.project(e, x, y);
    if geom::on_ramp(net.edge_vert(e), s - 1.0, s + 1.0) {
        return Err(Issue::SplitRamp { edge: e });
    }
    Ok(())
}

/// A branch past a platform (`branch_end`) leaves its junction away from the station at `from`.
pub(super) fn leave_away(r: &mut Resolved, from: Option<(f64, f64)>) {
    if let Some((sx, sy)) = from {
        r.dirs.retain(|d| d.cos() * (r.x - sx) + d.sin() * (r.y - sy) > 0.0);
    }
}

/// T-4776, T-4865: the smallest radius on the centre line of a route of `tracks` of `kind` at `pitch`: the kind's least,
/// and where the outer tracks lie beyond a standard double's half-pitch, its inner track's (`tight_for`'s rule).
pub(super) fn route_min_radius(kind: TrackKind, tracks: u8, pitch: f64) -> f64 {
    let out = outer_offset_at(tracks as usize, pitch);
    kind.spec().min_radius + if out > TRACK_PITCH_M / 2.0 + 1e-6 { out } else { 0.0 }
}
