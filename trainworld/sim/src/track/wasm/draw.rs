//! The drawing tool: route previews, settings, tracing, end resolution and station clearing.
//! Route layout lives in `wasm/route.rs`, bridge/ramp shaping in `wasm/bridges.rs`, and station
//! placement/properties in `wasm/stations.rs`.

use super::*;
use crate::track::geom::render_chainages;
use crate::track::lateral::LineOff;
use crate::track::net::rail_end::move_seen;
use crate::track::tracks::{BlueprintNode, CutEnds};

use super::move_draw::Drawing;

pub(super) use super::bridges::{flat_spans, stored_ramp, Ramp};
pub(super) use super::stations::{
    template_faces, Pick, TEMPLATE_ISLAND, TEMPLATE_OUTER, TEMPLATE_SIDE, TEMPLATE_SINGLE,
};

/// Order cuts so blueprint edits and their `carry_lines` run before any real `Op::Split`
/// (`Op::Split` renames lines itself as it applies; `carry_lines` reads the pre-split `net`).
pub(super) fn order_cut_ops(net: &Network, cut_ops: Vec<Op>, plans: &[crate::track::world::TrackRemap]) -> Vec<Op> {
    let (splits, mut ops): (Vec<_>, Vec<_>) = cut_ops.into_iter().partition(|o| matches!(o, Op::Split { .. }));
    if !plans.is_empty() {
        crate::track::world::carry_lines(net, &mut ops, &[], plans);
    }
    ops.extend(splits);
    ops
}

impl Resolved {
    pub(super) fn route_ops(net: &Network, a: &Self, b: &Self) -> Vec<Op> {
        use crate::track::world::TrackRemap;
        let mut cut_ops = a.ops.clone();
        cut_ops.extend(b.ops.clone());
        let plans: Vec<_> = [a, b].into_iter().filter_map(|r| {
            let (edge, d) = r.planned()?;
            let i = d.tracks.blueprint_nodes().iter().position(|b| b.node == r.node).unwrap() as u32 + 1;
            Some(TrackRemap::Plan { edge, i })
        }).collect();
        order_cut_ops(net, cut_ops, &plans)
    }

    pub(super) fn split_orig(&self, net: &Network, other: &Self) -> Option<u32> {
        if let Some((e, _)) = self.planned() {
            return Some(e);
        }
        let e = self.ops.iter().find_map(|o| if let Op::Split { edge, .. } = o { Some(*edge) } else { None })?;
        if net.edge_ok(e) {
            return Some(e);
        }
        // The other end may already have cut this piece in two.
        other.ops.iter().find_map(|o| match o {
            Op::Split { edge, new_edge, .. } if *new_edge == e && net.edge_ok(*edge) => Some(*edge),
            _ => None,
        })
    }

    fn planned(&self) -> Option<(u32, &EdgeData)> {
        self.ops.iter().find_map(|op| match op {
            Op::Edge { id, data: Some(d) } if d.tracks.blueprint_nodes().iter().any(|b| b.node == self.node) => Some((*id, d)),
            _ => None,
        })
    }
}

/// Result of cutting a piece for blueprint track (`TrackApi::cut_at`).
pub(super) enum Cut {
    Reuse(u32),
    Plan { node: u32, host: EdgeData, remap: crate::track::world::TrackRemap, ops: Vec<Op> },
    Split { node: u32, new_edge: u32, op: Op },
}

/// Prior cut in the same edit, so a second cut on the same host extends it.
#[derive(Clone, Copy)]
pub(super) enum PriorCut<'a> {
    Plan { edge: u32, node: u32, host: &'a EdgeData },
    Split { edge: u32, s: f64, new_edge: u32 },
}

fn blueprint_node_ops(e: u32, mut host: EdgeData, s: f64, node: u32, nd: NodeData, ends: CutEnds) -> Vec<Op> {
    use crate::track::lateral::q64;
    let mut cuts = host.tracks.blueprint_nodes().to_vec();
    cuts.push(BlueprintNode { s: q64(s), node, ends });
    host.tracks.set_blueprint_nodes(cuts);
    vec![Op::Node { id: node, data: Some(nd) }, Op::Edge { id: e, data: Some(host) }]
}

#[wasm_bindgen]
impl TrackApi {
    pub fn set_quad_by_direction(&mut self, on: bool) {
        self.quad_by_direction = on;
    }

    /// Cut piece `e` at chainage `s` (snapped to `at` with `nd` from `split_plan_at`) for blueprint track:
    /// reuses an exact blueprint node hit, refuses within `SPLIT_ROOM` of another blueprint node (a drawn end has been
    /// moved clear by `Network::cut_spot`, so this is left for a stroke's own two ends),
    /// adds a blueprint node on a built host under `MAX_BLUEPRINT_NODES`, else falls back to `Op::Split`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn cut_at(
        &mut self,
        e: u32,
        s: f64,
        nd: NodeData,
        at: f64,
        prior: Option<PriorCut<'_>>,
        nodes: &mut Vec<u32>,
        edges: &mut Vec<u32>,
    ) -> Result<Cut, Issue> {
        use crate::track::{lateral::q64, tracks::MAX_BLUEPRINT_NODES, world::TrackRemap};
        let net = &self.w.net;
        let planned = match prior {
            Some(PriorCut::Plan { edge, node, host }) if edge == e => Some((node, host)),
            _ => None,
        };
        let host_tracks = planned.map_or(&net.edge_recs[e as usize], |(_, h)| &h.tracks);
        if let Some(b) = host_tracks.blueprint_nodes().iter().find(|b| b.s == q64(at)) {
            if planned.is_some_and(|(pn, _)| pn == b.node) {
                return Err(Issue::EdgeLoop { edge: u32::MAX });
            }
            return Ok(Cut::Reuse(b.node));
        }
        if host_tracks.blueprint_nodes().iter().any(|b| (b.chainage() - at).abs() < SPLIT_ROOM) {
            return Err(Issue::EdgeLoop { edge: u32::MAX });
        }
        if net.edge_built[e as usize] && host_tracks.blueprint_nodes().len() < MAX_BLUEPRINT_NODES {
            let host = planned.map_or_else(|| net.edge_data(e).unwrap(), |(_, h)| h.clone());
            let node = self.w.net.alloc_node();
            nodes.push(node);
            let ops = blueprint_node_ops(e, host, at, node, nd, self.w.net.cut_ends(e));
            let Some(Op::Edge { data: Some(updated), .. }) = ops.last() else { unreachable!() };
            let i = updated.tracks.blueprint_nodes().iter().position(|b| b.node == node).unwrap() as u32 + 1;
            let host = updated.clone();
            return Ok(Cut::Plan { node, host, remap: TrackRemap::Plan { edge: e, i }, ops });
        }
        self.split_at(e, s, prior, nodes, edges)
    }

    /// Cut piece `e` at chainage `s` by a real split, in the half a prior split in the same edit left it.
    pub(super) fn split_at(&mut self, e: u32, whole_s: f64, prior: Option<PriorCut<'_>>, nodes: &mut Vec<u32>, edges: &mut Vec<u32>) -> Result<Cut, Issue> {
        let (mut target, mut s) = (e, whole_s);
        if let Some(PriorCut::Split { edge: oe, s: os, new_edge }) = prior {
            if oe == e {
                // The first split keeps `e` for 0..os; anything beyond is in its new half, which starts at the node as
                // laid, up to 0.71 mm from the cut.
                let (nd, _) = self.w.net.split_joint(e, os)?;
                let os = self.w.net.project(e, nd.x, nd.y).0;
                if s > os {
                    target = new_edge;
                    s -= os;
                }
            }
        }
        let (node, new_edge, ends) = self.w.net.plan_cut(e, whole_s, nodes, edges);
        Ok(Cut::Split { node, new_edge, op: Op::Split { edge: target, s, node, new_edge, ends } })
    }

    pub(super) fn resolve(&mut self, end: End, pick: Option<TrackPick>, prior: Option<&Resolved>, nodes: &mut Vec<u32>, edges: &mut Vec<u32>) -> Result<Resolved, Issue> {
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
                let p = &net.ports_at(n);
                let dirs = node_dirs(net, n, pick);
                Ok(Resolved { node: n, x: net.node_x[i], y: net.node_y[i], level: net.node_level[i], dirs, new_junction: p.n == 2 && net.platform_len(i as u32) == 0, ops: vec![] })
            }
            End::Edge { e, x, y } => {
                if !net.edge_ok(e) {
                    return Err(Issue::NoSuchEdge { edge: e });
                }
                if net.host_run(e).is_some() {
                    return Err(Issue::PointOnCrossover { edge: e });
                }
                let (s, _) = net.project(e, x, y);
                let (nd, first, second, at) = net.split_plan_at(e, s).map_err(|i| i.placing(Placing::Branch))?;
                // Rounding the split to millimetres can leave the two halves with different tangents.
                let neighbor = |pi: Option<&Corner>, w| pi.map_or_else(|| net.line_end(e, w), |p| (p.x, p.y));
                let (ax, ay) = neighbor(first.pis.last(), 0);
                let (bx, by) = neighbor(second.pis.first(), 1);
                let forward = (nd.y - ay).atan2(nd.x - ax);
                let backward = (by - nd.y).atan2(bx - nd.x) + PI;
                let prior_cut = prior.and_then(|r| {
                    if let Some((edge, host)) = r.planned() {
                        Some(PriorCut::Plan { edge, node: r.node, host })
                    } else if let Some(&Op::Split { edge, s, new_edge, .. }) = r.ops.first() {
                        Some(PriorCut::Split { edge, s, new_edge })
                    } else {
                        None
                    }
                });
                if let Some(PriorCut::Split { edge, s: first_s, .. }) = prior_cut {
                    if edge == e && (net.cut_chainage(e, first_s) - at).abs() < SPLIT_ROOM {
                        return Err(Issue::EdgeLoop { edge: u32::MAX });
                    }
                }
                let (x, y, level) = (nd.x, nd.y, nd.level);
                match self.cut_at(e, s, nd, at, prior_cut, nodes, edges).map_err(|i| i.placing(Placing::Branch))? {
                    Cut::Reuse(b_node) => {
                        if prior.is_some_and(|r| r.node == b_node) {
                            return Err(Issue::EdgeLoop { edge: u32::MAX });
                        }
                        self.resolve(End::Node(b_node), pick, prior, nodes, edges)
                    }
                    Cut::Plan { node, ops, .. } => Ok(Resolved { node, x, y, level, dirs: vec![forward, backward], new_junction: true, ops }),
                    Cut::Split { node, op, .. } => Ok(Resolved { node, x, y, level, dirs: vec![forward, backward], new_junction: true, ops: vec![op] }),
                }
            }
        }
    }

    /// Track drawn on from a station at a dead end (T-1667): that platform runs back from the node,
    /// a through one is centred on it, so the station would move half a platform. Instead the
    /// station's node moves back to the platform's middle, keeping its id (stops, names), and a new
    /// plain node just past the old end takes the route. The ops, that node and where it is; None
    /// for any other node, or where the edge cannot be split there.
    pub(super) fn end_station_shift(&mut self, n: u32, nodes: &mut Vec<u32>, edges: &mut Vec<u32>) -> Option<(Vec<Op>, u32, f64, f64)> {
        let (m, e2) = (self.w.net.alloc_node(), self.w.net.alloc_edge());
        let Some((ops, x, y)) = self.end_station_cut(n, m, e2) else {
            self.release(&[m], &[e2]);
            return None;
        };
        nodes.push(m);
        edges.push(e2);
        Some((ops, m, x, y))
    }

    /// `end_station_shift`'s ops, with new node `m` and new piece `e2`, and where `m` is.
    pub(super) fn end_station_cut(&self, n: u32, m: u32, e2: u32) -> Option<(Vec<Op>, f64, f64)> {
        let net = &self.w.net;
        let i = n as usize;
        if !net.node_ok(n) || net.platform_len(i as u32) == 0 || net.port_count(n) != 1 {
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
        let end = net.line_end(e, usize::from(at_b));
        let (dx, dy) = (end.0 - inner.0, end.1 - inner.1);
        let d = dx.hypot(dy);
        if d < 1e-6 {
            return None;
        }
        (old.x, old.y) = (old.x + dx / d * on, old.y + dy / d * on);
        // the stub, lengthened by `on` at the old end, is `e2`; the station's part keeps `e`
        let (ids, shift) = if at_b { ([e, e2], [0.0, on]) } else { ([e2, e], [on, 0.0]) };
        let ([f_eases, s_eases], spread_ops) = self.w.net.slice_lateral(e, ids, cut, len, shift);
        f_eases.apply(&mut first.tracks);
        s_eases.apply(&mut second.tracks);
        // `e` keeps the part the station's lines run on, ending at `n`; `e2` is the stub past it
        let (keep, stub) = if at_b {
            (first.b, second.a, second.b) = (n, n, m);
            (first, second)
        } else {
            (first.a, first.b, second.a) = (m, n, n);
            first.ramps = heights::concat([(on, &[][..]), (cut, &first.ramps[..])]);
            (second, first)
        };
        let mut ops = vec![Op::Node { id: m, data: Some(old.clone()) }, Op::Node { id: n, data: Some(nd) }, Op::Edge { id: e, data: Some(keep) }, Op::Edge { id: e2, data: Some(stub) }, Op::Laid(LaidEnds::of(&[e2]))];
        ops.extend(spread_ops);
        Some((ops, old.x, old.y))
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
        if self.w.net.move_plan.is_empty() {
            return self.preview_drawn(ends, pis, tracks, flying, None);
        }
        let mut kept = None;
        let mut out = match self.try_with_planned_view(false, |a| Ok(a.preview_drawn(ends, pis, tracks, flying, Some(&mut kept)))) {
            Ok(out) => out,
            Err(i) => {
                self.refuse_all(i);
                return vec![0.0; 5];
            }
        };
        if let Some((drawn, nn, ne)) = kept {
            // The same edit the click makes, on the network trains run on.
            if let Err(i) = self.laid_drawing(&drawn, None).and_then(|op| self.w.trial_check(op, |_| ())) {
                self.refuse_all(i);
                out[0] = 0.0;
            }
            self.release(&nn, &ne);
        }
        out
    }

    /// `preview_route` on the network as it is now; `kept`: in the planned view, the edit where its checks pass, whose
    /// new ids the caller releases.
    fn preview_drawn(&mut self, ends: &[f64], pis: &[f64], tracks: u8, flying: bool, kept: Option<&mut Option<(Drawing, Vec<u32>, Vec<u32>)>>) -> Vec<f64> {
        self.preview_lanes.clear();
        self.preview_speeds.clear();
        self.preview_member = false;
        self.preview_off_line = false;
        self.preview_start_rows.clear();
        self.preview_marks.clear();
        self.preview_ramps.clear();
        self.preview_corners.clear();
        self.preview_dots.clear();
        self.route_slot_ways.clear();
        self.route_express_first = None;
        let (op, verts, nn, ne) = match self.route_op_placed(ends, pis, tracks, flying) {
            Ok(v) => v,
            Err(i) => {
                self.refuse(i);
                return vec![0.0; 5];
            }
        };
        let tracks = self.route_tracks;
        let op = self.finish_single_way(op, tracks);
        // T-3027: the shape is fitted with the ramps it was laid with
        let kind = self.route_kind_of(tracks);
        let _ramps = geom::ramps_scope(Ramps::of(self.route_ramp_m, kind));
        // T-3103: a junction's flat badge only where two moves through it can cross; on a refused
        // edit, every junction it would make (T-5245: shown while placing track)
        let js: Vec<u32> = self.route_junctions.iter().map(|j| j.0).collect();
        let pieces = self.route_pieces.clone();
        // The express pair is drawn separately and has no slots in the first piece's ramps.
        let express = self.route_express.is_some();
        let ex_first = self.route_express_first;
        let all_pieces: Vec<u32> = pieces.iter().chain(&self.route_flyover_edges).copied().collect();
        let drawing = kept.is_some().then(|| Drawing::new(&self.w.net, &op));
        fn cuts_of(op: &Op, out: &mut Vec<(u32, u32, f64)>) {
            match op {
                Op::Batch(v) => v.iter().for_each(|o| cuts_of(o, out)),
                Op::Split { edge, s, new_edge, .. } => out.push((*edge, *new_edge, *s)),
                _ => {}
            }
        }
        let mut cuts = vec![];
        cuts_of(&op, &mut cuts);
        // T-5171 (Slice 3): every route preview reads its laid pieces' polylines from the trial network via the
        // unified evaluator (`preview_route_pieces`), matching built track with zero drift.
        let (r, route_drawn) = self.trial_drawn(
            op,
            |w| {
                let crosses = js.iter().map(|&n| crate::track::capacity::junction_crosses(&w.net, n)).collect::<Vec<_>>();
                let ways = pieces.iter().map(|&e| w.net.edge_way(e)).collect::<Vec<u8>>();
                let mut slot_ways = pieces.first().map_or_else(Vec::new, |&e| w.net.slot_ways(e));
                if let Some((ex_e, ex_left)) = ex_first {
                    let ex_ways = w.net.slot_ways(ex_e);
                    if ex_left {
                        let mut both = ex_ways;
                        both.extend(slot_ways);
                        slot_ways = both;
                    } else {
                        slot_ways.extend(ex_ways);
                    }
                }
                (crosses, ways, slot_ways, drawing.map(|d| d.read(&w.net)))
            },
            |net| net.in_layout_with_new(&all_pieces, &cuts, |net| {
                let drawn = if all_pieces.is_empty() { Drawn::default() } else { preview_route_pieces(net, &all_pieces) };
                if express {
                    return (drawn, true, vec![]);
                }
                let rows = start_rows(net, &pieces);
                let off = drawn_off_line(net, &pieces, &rows);
                (drawn, off, rows)
            }),
        );
        let r = match self.water_refused.clone() {
            Some(issue) => Err(vec![issue]),
            None => r,
        };
        let crosses = r.as_ref().map_or_else(|_| vec![true; js.len()], |v| v.1 .0.clone());
        self.route_ways = r.as_ref().map_or_else(|_| vec![], |v| v.1 .1.clone());
        self.route_slot_ways = r.as_ref().map_or_else(|_| vec![], |v| v.1 .2.clone());
        let (r, drawn) = match r {
            Ok((r, v)) => (Ok(r), v.3),
            Err(i) => (Err(i), None),
        };
        match (kept, drawn) {
            (Some(kept), Some(d)) => *kept = Some((d, nn, ne)),
            _ => self.release(&nn, &ne),
        }
        let fit = self.route_line.take().map_or_else(|| self.w.net.fit(&verts), |l| self.w.net.fit_line(&l));
        let mut out = self.preview_out(r, &verts, fit.clone(), tracks.min(2), kind);
        if let Some((drawn, off_line, rows)) = route_drawn {
            self.preview_off_line = off_line;
            self.preview_start_rows = rows;
            self.put_drawn(&mut out, 5 + 4 * verts.len(), Some(drawn));
        } else {
            self.preview_off_line = express;
        }
        for (j, _) in self.route_junctions.iter().zip(&crosses).filter(|c| *c.1) {
            self.preview_marks.extend([j.1[0], j.1[1], 1.0, 0.0]);
        }
        if let Some(ex) = self.route_express.as_ref().filter(|_| out.len() > 5) {
            // T-711: the multiplier over both pairs' track, as the price is
            let kind = self.route_kind_of(tracks);
            let (fl, tl) = self.w.preview_fit(fit, 2, kind);
            let (fe, te) = self.w.preview_fit(self.w.net.fit_line(ex), 2, kind);
            let base = BASE_COST_PER_KM * (fl.len + fe.len) / 1000.0 * crate::track::cost::price_scale(2, kind);
            out[4] = if base > 0.0 { (tl + te) / base } else { 0.0 };
            // a quad route's express pair, drawn on from the end back to the start (T-255)
            let back = ex.clone().flipped(fe.len);
            let f = self.w.net.fit_line(&back);
            let end = verts[verts.len() - 1];
            // -1: no track between the pairs' own ends (T-423), so the ghost draws no step there
            let joint = if (back.v[0].x - end.x).hypot(back.v[0].y - end.y) > 0.5 { -1.0 } else { self.preview_speeds.last().copied().unwrap_or((V_TOP * 3.6) as f32) };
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
                let f = self.w.net.fit_line(leg);
                let mut rows = vec![];
                vertex_rows(&f, &leg.v, &mut rows, cap, false);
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
    /// Clamped to `DESIGN_MIN_KMH`..`DESIGN_GUARD_KMH` (T-3121: any speed, below 160 too, curves as
    /// tight as it allows); 160 is the drawing tool as before.
    pub fn set_design_speed(&mut self, kmh: f64) {
        let kmh = design_kmh(kmh);
        self.route_cap = design_radius(kmh);
        self.route_kmh = kmh;
    }

    /// T-3169: the flyover target max speed of routes after this, km/h, clamped to
    /// `DESIGN_MIN_KMH`..320:a real flyover's crossing leg takes no curve under its radius where it has the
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

    /// T-6080: per-slot directions for routes laid after this: 0 automatic, 1 forward (a to b), 2 back (b to a),
    /// 3 two-way. Each non-zero slot lays as player-set (`TrackRec::set` on 2+, `way != 0` on single).
    pub fn set_route_ways(&mut self, ways: &[u8]) {
        self.route_laid_ways = ways.iter().map(|&w| if w <= 3 { w } else { 0 }).collect();
    }

    /// T-6080: per-slot effective ways (1 forward, 2 back, 3 two-way, left to right in drawing order) of the last
    /// route preview, for the placing arrows to show copied directions before placing.
    pub fn route_slot_ways(&self) -> Vec<u8> {
        self.route_slot_ways.clone()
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
    /// beside (`beside_ends`), `from_edge` the one its start was placed beside (T-5437: it goes onto the line there,
    /// `beside_start`, wherever the end is); u32::MAX for none. Used once.
    pub fn set_route_beside(&mut self, from_edge: u32, to_edge: u32) {
        self.route_beside = (to_edge != u32::MAX).then_some(to_edge);
        self.beside_from = (from_edge != u32::MAX).then_some(from_edge);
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
                            // (on a piece with a planned move, along its planned shape, which can be longer)
                            let chainage = if s.is_finite() { s.max(0.0) } else { f64::NAN };
                            out[k] = Some(TrackPick { piece, key: rec.key, key2, chainage });
                        }
                    }
                }
            }
        }
        self.route_pick = Some(out);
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
    /// speed (`set_design_speed`, T-1290). Traced in steps (T-754): `step` until it says done, then
    /// `result`.
    pub fn trace_start(&self, lonlat: &[f64], tol: f64, tracks: u8, level: f64) -> RouteTrace {
        let f = self.w.net.frame();
        let line: Vec<(f64, f64)> = lonlat.chunks_exact(2).map(|p| f.from_lonlat(p[0], p[1])).collect();
        let r_min = min_centre_radius(TRACE_MIN_RADIUS, outer_offset_at(tracks as usize, self.route_pitch));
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
        RouteTrace { t: crate::track::trace::Tracer::new(&line, f.scaled(), tol, r_min, k.lay_radius(design_radius(k.spec().v_cap_kmh)).max(r_min), Lv::of_levels(level)).tight() }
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

    /// The node the last `add_route` ended at.
    pub fn route_end(&self) -> u32 {
        self.route_end
    }

    /// The node a run's next segment starts from (T-418): the station the last `add_route` ended on, else `route_end`.
    pub fn route_next(&self) -> u32 {
        self.route_next
    }

    /// Trial `op` with `inspect` and `draw` on the trial network; on a refusal, sketch `op` unchecked so a refused ghost
    /// is drawn where it would lie.
    pub(super) fn trial_drawn<I, D>(
        &mut self,
        op: Op,
        inspect: impl FnOnce(&TrackWorld) -> I,
        mut draw: impl FnMut(&Network) -> D,
    ) -> (Result<(EditResult, I), Vec<Issue>>, Option<D>) {
        let fallback = op.clone();
        match self.priced_trial(op, |w| (inspect(w), draw(&w.net))) {
            Ok((res, (insp, drawn))) => (Ok((res, insp)), Some(drawn)),
            Err(issues) => {
                let drawn = if let Ok(inv) = self.w.sketch_ended(fallback) {
                    let d = draw(&self.w.net);
                    self.w.unsketch(inv);
                    Some(d)
                } else {
                    None
                };
                (Err(issues), drawn)
            }
        }
    }

    /// Replace the polyline in `out` (starting at `p0`) with the sim-drawn `drawn` points, speeds, lanes and `member`.
    pub(super) fn put_drawn(&mut self, out: &mut Vec<f64>, p0: usize, drawn: Option<Drawn>) {
        if out.len() <= 5 {
            return;
        }
        if let Some((pts, speeds, lanes, member)) = drawn.filter(|b| !b.0.is_empty()) {
            out.truncate(p0);
            out.extend_from_slice(&pts);
            self.preview_speeds = speeds;
            self.preview_lanes = lanes;
            self.preview_member = member;
        }
    }

    /// Edges for the pieces of a stroke (`stroke_pieces`) from node `a` to node `b`, with new
    /// joints between them; the stroke's line ends `shift` beside `a` and `b`. `quad_half`: `Some((ex_left, is_express))` for a two-pair quad's half.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn push_pieces(&mut self, pieces: &[(Line, TrackKind)], [a, b]: [u32; 2], shift: [EndShift; 2], tracks: u8, quad_half: Option<(bool, bool)>, use_ways: bool, ops: &mut Vec<Op>, nodes: &mut Vec<u32>, edges: &mut Vec<u32>) {
        let mut from = a;
        let ways: &[u8] = if !use_ways {
            &[]
        } else {
            match quad_half {
                Some((ex_left, is_ex)) if self.route_laid_ways.len() >= 4 => {
                    if ex_left == is_ex { &self.route_laid_ways[0..2] } else { &self.route_laid_ways[2..4] }
                }
                Some(_) => &[],
                None => &self.route_laid_ways,
            }
        };
        let laid = laid_tracks(tracks, self.route_pitch, ways, self.quad_ways(tracks, self.w.net.right_hand));
        let first = edges.len();
        for (k, (p, kind)) in pieces.iter().enumerate() {
            let kind = *kind;
            let to = if k + 1 == pieces.len() {
                b
            } else {
                let joint = *p.v.last().unwrap();
                let n = self.w.net.alloc_node();
                nodes.push(n);
                ops.push(Op::Node { id: n, data: Some(NodeData { x: joint.x, y: joint.y, level: p.to(), flying: false }) });
                n
            };
            let edge = self.w.net.alloc_edge();
            edges.push(edge);
            let shift = [if k == 0 { shift[0] } else { EndShift::NONE }, if k + 1 == pieces.len() { shift[1] } else { EndShift::NONE }];
            let ramp = stored_ramp(self.route_ramp_m, kind);
            ops.push(Op::Edge { id: edge, data: Some(EdgeData { a: from, b: to, tracks: laid.clone(), pis: p.corners(), ramps: p.ramps.clone(), built: false, off: false, kind, sep: false, day: 0, limit: 0, ramp, bundle: Default::default(), shift }) });
            from = to;
        }
        if let Some((ex_left, true)) = quad_half {
            self.route_express_first = edges.get(first).map(|&e| (e, ex_left));
        }
        ops.push(Op::Laid(LaidEnds::run(&edges[first..])));
    }

    /// T-6080 (finding 3): route a single track's picked direction through `oneway::set_way` and `way_conns` so its
    /// ends move onto the double track carrying that way (matching setting One way after laying) and tail-merge singles
    /// honour the picked direction too. An end whose track the player picked stays on it.
    fn finish_single_way(&mut self, op: Op, tracks: u8) -> Op {
        let dir = self.route_laid_ways.first().copied().unwrap_or(0);
        if tracks != 1 || !(1..=3).contains(&dir) || self.route_pieces.is_empty() || self.route_is_crossover {
            return op;
        }
        let Ok(inv) = self.w.sketch(op.clone(), false) else { return op };
        let mut extra: Vec<Op> = vec![];
        for &e in &self.route_pieces {
            if let Some(mut d) = self.w.net.edge_data(e) {
                if d.tracks.n() == 1 {
                    super::oneway::set_way(&self.w.net, e, &mut d, dir);
                    extra.push(Op::Edge { id: e, data: Some(d) });
                }
            }
        }
        let picked: Vec<u32> = self.route_picked.into_iter().flatten().collect();
        let conns = self.way_conns(&extra, &picked);
        self.w.unsketch(inv);
        extra.extend(conns);
        if extra.is_empty() { op } else { Op::Batch(vec![op, Op::Batch(extra)]) }
    }

    /// The edit drawing a route makes on the network as it is now, and its new nodes and pieces.
    fn drawn_op(&mut self, ends: &[f64], pis: &[f64], tracks: u8, flying: bool) -> Result<(Op, Vec<u32>, Vec<u32>), Issue> {
        let (op, _, nn, ne) = self.route_op_placed(ends, pis, tracks, flying)?;
        if let Some(issue) = self.water_refused.clone() {
            self.release(&nn, &ne);
            return Err(issue);
        }
        let tracks = self.route_tracks;
        Ok((self.finish_single_way(op, tracks), nn, ne))
    }

    /// Draw a route as blueprint (one undoable edit). Same arguments as `preview_route`.
    pub fn add_route(&mut self, ends: &[f64], pis: &[f64], tracks: u8, flying: bool) -> u32 {
        self.route_express_first = None;
        let planned = if self.w.net.move_plan.is_empty() {
            self.drawn_op(ends, pis, tracks, flying).map(|(op, nn, ne)| (Ok(op), nn, ne)).map_err(|i| vec![i])
        } else {
            self.try_with_planned_view(false, |a| {
                let (op, nn, ne) = a.drawn_op(ends, pis, tracks, flying)?;
                let d = Drawing::new(&a.w.net, &op);
                Ok((a.w.trial_check(op, |w| d.read(&w.net)), nn, ne))
            })
            .map(|(d, nn, ne)| (d.and_then(|d| self.laid_drawing(&d, None)), nn, ne))
        };
        let (op, nn, ne) = match planned {
            Ok(v) => v,
            Err(i) => {
                self.impact.clear();
                return self.refuse_all(i);
            }
        };
        let drawn_xos = if self.route_is_crossover { self.route_pieces.clone() } else { vec![] };
        let commit = |a: &mut Self, op: Op| {
            a.w.drawn_xos.clone_from(&drawn_xos);
            let r = a.run_answered(op);
            a.w.drawn_xos.clear();
            r
        };
        let r = match op {
            Ok(op) if self.dry.is_none() => {
                let (mut pieces, mut nodes) = (vec![], vec![]);
                ends_on(&self.w.net, &op, &mut pieces, &mut nodes);
                let waiting = self.waiting_lines(&nodes);
                // T-8078: single track can take away the turn of a line whose track it ends on, as a station does
                let mut touched = if tracks == 1 && self.w.net.turnbacks_enabled() { pieces } else { vec![] };
                touched.sort_unstable();
                touched.dedup();
                self.commit_station_relay(vec![op], &touched, &waiting, commit)
            }
            Ok(op) => commit(self, op),
            Err(i) => {
                self.impact.clear();
                self.refuse_all(i)
            }
        };
        let net = &self.w.net;
        self.route_ways = if r == 0 { self.route_pieces.iter().map(|&e| net.edge_way(e)).collect() } else { vec![] };
        if r != 0 {
            self.release(&nn, &ne);
        }
        r
    }

}

impl TrackApi {
    /// `trace_start` stepped to the end: `RouteTrace::result`.
    #[cfg(test)]
    pub fn trace_route(&self, lonlat: &[f64], tol: f64, tracks: u8, level: f64) -> Vec<f64> {
        let mut t = self.trace_start(lonlat, tol, tracks, level);
        while !t.step() {}
        t.result()
    }

    // Stored zero on a quad always means AABB, so only ABAB needs explicit automatic ways.
    pub(super) fn quad_ways(&self, n: u8, right_hand: bool) -> Option<[u8; 4]> {
        (n == 4 && !self.quad_by_direction).then(|| {
            std::array::from_fn(|s| crate::track::compile::default_way(2, s % 2, right_hand))
        })
    }

    /// The broken rail and tram lines that a drawing ending on track with nodes `ends` can give a way: their stops and
    /// waypoints are all in the parts of the track it ends on. With each, whether the game lays the crossovers it lacks: only
    /// where the drawing joins the parts they are in, so no other drawing lays any for a line that broke for want of one.
    fn waiting_lines(&self, ends: &[u32]) -> Vec<(u32, bool)> {
        let net = &self.w.net;
        let broken: Vec<u32> = if ends.is_empty() { vec![] } else { self.w.net.rail_lines().filter(|&l| net.line_broken[l as usize]).collect() };
        if broken.is_empty() {
            return vec![];
        }
        let drawn_on = net.track_part(ends.iter().copied());
        let mut parts: Vec<Vec<u32>> = vec![];
        let mut joined = |l: u32| {
            let Some(first) = net.line_run_stops(l).into_iter().flatten().next() else { return false };
            let i = parts.iter().position(|p| p.binary_search(&first).is_ok()).unwrap_or_else(|| {
                parts.push(net.track_part([first].into_iter()));
                parts.len() - 1
            });
            !self.line_within(l, &parts[i])
        };
        broken.into_iter().filter(|&l| self.line_within(l, &drawn_on)).map(|l| (l, self.w.net.turnbacks_enabled() && joined(l))).collect()
    }

    /// Whether every stop and waypoint of line `l` is in the part of the track with nodes `part` (`Network::track_part`).
    fn line_within(&self, l: u32, part: &[u32]) -> bool {
        let net = &self.w.net;
        let within = |n: u32| part.binary_search(&n).is_ok();
        net.line_run_stops(l).into_iter().flatten().all(within)
            && net.circuit(l).all_vias().all(|(_, _, v)| net.edge_ok(v.piece) && within(net.edge_a[v.piece as usize]))
    }
}

/// Adds the pieces there now that `op`, drawing a route, has its new pieces end on, and a node of each and of the ends.
fn ends_on(net: &Network, op: &Op, pieces: &mut Vec<u32>, nodes: &mut Vec<u32>) {
    match op {
        Op::Batch(v) => v.iter().for_each(|o| ends_on(net, o, pieces, nodes)),
        Op::Edge { id, .. } | Op::Split { edge: id, .. } if net.edge_ok(*id) => {
            pieces.push(*id);
            nodes.push(net.edge_a[*id as usize]);
        }
        Op::Edge { data: Some(d), .. } => {
            for n in [d.a, d.b].into_iter().filter(|&n| net.node_ok(n)) {
                nodes.push(n);
                pieces.extend(net.blueprint_host(n).map(|h| h.0));
                pieces.extend(net.node_ports[n as usize].ends().iter().map(|&c| c >> 1));
            }
        }
        _ => {}
    }
}

/// T-4865, T-6080: `n` tracks spaced `pitch` m apart about the centre line (`TrackRec::off` left `None` at
/// `TRACK_PITCH_M`), with player-set `ways` (1 forward, 2 back, 3 two-way; marked `set` on 2+).
pub(super) fn laid_tracks(n: u8, pitch: f64, ways: &[u8], quad: Option<[u8; 4]>) -> Tracks {
    let mut t = Tracks::new(n);
    // Repair would otherwise keep nested AABB partners that also run opposite ways on ABAB.
    let pair_by_way = n == 4 && (quad.is_some() || ways.iter().take(4).any(|w| (1..=3).contains(w)));
    let spaced = n >= 2 && (pitch - TRACK_PITCH_M).abs() > 1e-3;
    let half = (n as f64 - 1.0) / 2.0;
    for (slot, r) in t.recs_mut().iter_mut().enumerate() {
        if spaced {
            let cm = ((half - slot as f64) * pitch * 100.0).round() as i16;
            r.off = (cm != 0).then(|| LineOff::from_cm(cm));
        }
        let w = ways.get(slot).copied().unwrap_or(0);
        if (1..=3).contains(&w) {
            r.way = w;
            r.set = n >= 2;
        } else if let Some(auto) = quad {
            r.way = auto[slot];
        }
        if pair_by_way {
            r.partner = None;
        }
    }
    t
}

/// T-5173: turnout clearance past a track's own platform end (branches and crossovers), m.
pub(super) use crate::track::throat::PLAT_TURNOUT_CLEAR;

/// A double within one pitch uses one stroke with varying lanes.
pub(super) fn per_track(n: u8, busway: bool, spread: bool, offsets: impl Fn(usize) -> [LineOff; 3]) -> bool {
    !busway && (n > 2 || spread || (n == 2 && offsets(0).into_iter().zip(offsets(1)).any(|(a, b)| a.gap(b).abs() > TRACK_PITCH_M + 1e-3)))
}

pub(super) const START_ROW: usize = 5;

pub(super) fn start_offset(row: &[f64], s: f64) -> LineOff {
    use crate::track::lateral::{ease_value, Shape};
    let shape = Shape::of_code(row[4] as u64).unwrap_or(Shape::Smooth);
    LineOff::left(row[0]) + ease_value(shape, [LineOff::left(row[1]), LineOff::ZERO], [row[2], 0.0], [row[3], 0.0], s)
}

fn start_rows(net: &Network, pieces: &[u32]) -> Vec<f64> {
    let Some(&e) = pieces.first().filter(|&&e| net.edge_ok(e)) else { return vec![] };
    let i = e as usize;
    let laid = net.eases_laid(e);
    let eases = laid.as_deref().unwrap_or_else(|| net.edge_recs[i].eases());
    if !eases.iter().any(|r| r.d_m()[0] != LineOff::ZERO) || net.edge_kind[i].is_busway() {
        return vec![];
    }
    let mut rows = Vec::with_capacity(net.edge_tracks[i] as usize * START_ROW);
    for t in net.piece_tracks(e) {
        let rail = net.track_rail(t);
        rows.push(rail.own.own_line_m());
        let ramp = eases.iter().find(|r| r.key == rail.key && r.d_m()[0] != LineOff::ZERO);
        rows.extend(ramp.map_or([0.0; 4], |r| [r.d_m()[0].own_line_m(), r.pos_m()[0], r.len_m()[0], r.shape.code() as f64]));
    }
    rows
}

pub(super) fn start_per_track(n: u8, rows: &[f64]) -> bool {
    per_track(n, false, false, |i| {
        let row = &rows[i * START_ROW..];
        [LineOff::left(row[0]), start_offset(row, 0.0), LineOff::left(row[0])]
    })
}

fn drawn_off_line(net: &Network, pieces: &[u32], rows: &[f64]) -> bool {
    use crate::track::ends::MEET_M;
    if !rows.is_empty() && (!start_per_track((rows.len() / START_ROW) as u8, rows)
        || rows.chunks_exact(START_ROW).any(|r| r[2] + r[3] >= net.edge_len[pieces[0] as usize] - MEET_M)) {
        return true;
    }
    pieces.iter().enumerate().any(|(i, &e)| {
        net.edge_ok(e) && !net.edge_kind[e as usize].is_busway() && net.piece_tracks(e).enumerate().any(|(slot, t)| {
            let rail = net.track_rail(t);
            let start = if i == 0 && !rows.is_empty() { start_offset(&rows[slot * START_ROW..], 0.0) } else { rail.own };
            rail.off_at(0.0).gap(start).abs() > MEET_M || rail.off_at(net.edge_len[e as usize]).gap(rail.own).abs() > MEET_M
        })
    })
}

/// Ghost polylines, per-segment speeds, per-segment lanes and `F_MEMBER` flag drawn by `preview_route_pieces`.
pub(super) type Drawn = (Vec<f64>, Vec<f32>, Vec<u8>, bool);

/// A reshape's ghost (`preview_route_pieces` of `pieces`) on the trial network `net`, with the reshape squares of
/// piece `id`, whose control polygon is now `verts` (I-6028: `corner_spots`, as `edge_pis` will send them).
pub(super) fn preview_reshaped(net: &Network, pieces: &[u32], id: u32, line: &Line) -> (Drawn, Vec<f64>) {
    (preview_route_pieces(net, pieces), net.corner_spots(id, &line.v, &net.fit_shape(&line.v)))
}

/// T-1155: a route end on a station's node or on track within its platform, as the end the route
/// takes instead, with the station's position when the route branches off (so it leaves away
/// T-4994 / T-5168 / T-5171: the ghost polylines, per-segment km/h, `Strokes.lane` values, and `F_MEMBER` flag of
/// the pieces `pieces` laid by a route plan, read from the trial network `net` via `Rail` (`drawn.rs`), at the same
/// chainages and points as `rail_polylines`. Consecutive single-stroke pieces that meet at the same point are stitched
/// cleanly; separate tracks or disjoint pieces are separated by a `-1.0` speed entry.
pub(super) fn preview_route_pieces(net: &Network, pieces: &[u32]) -> Drawn {
    let spreads = net.spread_all();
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
        let trs: Vec<(crate::track::drawn::Rail<'_>, [LineOff; 2])> = net
            .piece_tracks(e)
            .map(|t| (net.track_rail(t), net.track_end_offs(t).unwrap_or_default()))
            .collect();
        if trs.is_empty() {
            continue;
        }
        let has_spread = !busway && spreads.pieces.contains(&e);
        let recs = &net.edge_recs[ei];
        let own = net.edge_limits(e, net.v_cap(e));
        let ordinary = recs.any_ordinary().then(|| net.edge_limits(e, net.v_cap_on(e, TrackKind::Regular, vert)));
        let apart = ordinary.is_some() || per_track(n, busway, has_spread, |i| [trs[i].0.own, trs[i].1[0], trs[i].1[1]]);
        member |= apart;
        let tracks_out: Vec<Option<usize>> = if n > 1 && apart { (0..trs.len()).map(Some).collect() } else { vec![None] };
        let point_at = |only: Option<usize>, s: f64| -> [f64; 3] {
            if busway {
                let (x, y, _) = geom::pos_at(pcs, s);
                [x, y, geom::height_at(vert, s)]
            } else {
                match only {
                    Some(t) => trs[t].0.point(s),
                    None if n == 1 => trs[0].0.point(s),
                    None => {
                        let (x, y, th) = geom::pos_at(pcs, s);
                        let o = trs[0].0.off_at(s).mid(trs[1].0.off_at(s)).own_line_m() * net.k_at(y);
                        [x - th.sin() * o, y + th.cos() * o, geom::height_at(vert, s)]
                    }
                }
            }
        };
        for only in tracks_out.iter().copied() {
            let lims = ordinary.as_ref().filter(|_| only.is_some_and(|t| net.track_kind(e, trs[t].0.key) != kind)).unwrap_or(&own);
            let ss = if busway {
                render_chainages(pcs, vert)
            } else {
                match only {
                    Some(t) => trs[t].0.chainages(0.0, len),
                    None if n == 1 => trs[0].0.chainages(0.0, len),
                    None => super::polylines::mid_chainages(&trs[0].0, &trs[1].0, 0.0, len),
                }
            };
            if ss.len() < 2 {
                continue;
            }
            let [x0, y0, z0] = point_at(only, ss[0]);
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
                        None => (255.0 * (trs[0].0.off_at(s).gap(trs[1].0.off_at(s)).abs() / TRACK_PITCH_M).clamp(0.0, 1.0)).round() as u8,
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
                pts.extend(point_at(only, s));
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

pub(super) fn stroke_lean(mine: f64) -> f64 {
    if mine > STRAIGHT_ON_M { 1.0 } else if mine < -STRAIGHT_ON_M { -1.0 } else { 0.0 }
}

pub(super) fn carry_on(net: &Network, r: &Resolved, th: f64, pick: Option<TrackPick>) -> Option<crate::track::net::conns::BundlePick> {
    if pick.is_some() || !r.ops.is_empty() || !net.node_ok(r.node) || net.port_count(r.node) != 1 {
        return None;
    }
    let edge = net.ports_at(r.node).ends()[0] >> 1;
    let n = net.edge_recs[edge as usize].n() as usize;
    if bundle_end_beside(net, r.node).is_some() || net.end_places(r.node).len() >= n {
        return None;
    }
    let mut all = net.bundle_pick(r.node, th, n, 0.0, true)?;
    all.slots.sort_by(|a, b| b.place.total_cmp(&a.place));
    Some(all)
}

/// Width (number of distinct end places) of a one-piece loose end with no clicked track; None otherwise.
pub(super) fn end_width(net: &Network, r: &Resolved, pick: Option<TrackPick>) -> Option<u8> {
    if pick.is_some() || !r.ops.is_empty() || !net.node_ok(r.node) || net.port_count(r.node) != 1 || bundle_end_beside(net, r.node).is_some() {
        return None;
    }
    let n = net.end_places(r.node).len();
    (n > 0).then_some(n as u8)
}

/// `LaidEnds.moves` easing each track at `piece`'s end `w` onto its `fan_pairs` target in `targets`
/// (ordered left to right in the `looking_ab` frame, where `looking_ab` is along a->b).
pub(super) fn narrow_moves(piece: u32, d: &EdgeData, w: usize, len: f64, targets: &[f64], looking_ab: bool, prefer: f64) -> Vec<(u32, u8, LineOff)> {
    let recs = d.tracks.recs();
    if targets.is_empty() || recs.len() < targets.len() {
        return vec![];
    }
    let mut wide: Vec<(usize, u8, f64)> = recs.iter().enumerate().map(|(slot, rec)| (slot, rec.key, d.end_place_seen(slot, w, len, looking_ab))).collect();
    wide.sort_by(|a, b| b.2.total_cmp(&a.2));
    let places: Vec<f64> = wide.iter().map(|t| t.2).collect();
    let c = piece << 1 | w as u32;
    crate::track::net::conns::fan_pairs(&places, targets, prefer)
        .into_iter()
        .filter_map(|(wi, ti)| {
            let by = targets[ti] - wide[wi].2;
            (by.abs() > 1e-6).then(|| (c, wide[wi].1, move_seen(by, looking_ab)))
        })
        .collect()
}

/// Push `Op::Laid` moves narrowing each open-ground end (`lift`) of a carried stroke to `drawn` places.
#[allow(clippy::too_many_arguments)]
pub(super) fn narrow_open_ends(
    net: &Network, ops: &mut Vec<Op>, route_pieces: &[u32], end_lens: [f64; 2],
    ends: [(&Resolved, &[Pi]); 2], lift: [bool; 2], drawn: u8, pitch: f64,
) {
    let mut moves = vec![];
    for (end_k, w) in [(0usize, 0usize), (1, 1)] {
        if !lift[end_k] { continue; }
        let Some(&piece) = (if w == 0 { route_pieces.first() } else { route_pieces.last() }) else { continue };
        let Some(d) = ops.iter().rev().find_map(|o| match o {
            Op::Edge { id, data: Some(d) } if *id == piece => Some(d),
            _ => None,
        }) else { continue };
        let (other_r, other_out) = ends[1 - end_k];
        let lean = if !other_r.dirs.is_empty() && other_out.len() >= 2 {
            stroke_lean(leaving(net, other_r, other_out).1)
        } else {
            0.0
        };
        let prefer = crate::track::net::conns::preferred_side(lean, d.tracks.laid_side(net.right_hand).unwrap_or(net.right_hand));
        let len = end_lens[w];
        let looking_ab = w == 1;
        let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
        for slot in 0..d.tracks.recs().len() {
            let p = d.end_place_seen(slot, w, len, looking_ab);
            lo = lo.min(p);
            hi = hi.max(p);
        }
        let mid = (lo + hi) / 2.0;
        let targets: Vec<f64> = (0..drawn as usize)
            .map(|i| mid + ((drawn as f64 - 1.0) / 2.0 - i as f64) * pitch)
            .collect();
        moves.extend(narrow_moves(piece, d, w, len, &targets, looking_ab, prefer));
    }
    if !moves.is_empty() {
        ops.push(Op::Laid(LaidEnds { moves, ..Default::default() }));
    }
}

/// A plain extension needs no explicit pairs, but clearance still needs to know it is loose.
pub(super) fn end_pick(net: &Network, node: u32, (th, mine): (f64, f64), pick: Option<TrackPick>, k: usize, include_whole: bool) -> Option<crate::track::net::conns::BundlePick> {
    let lean = stroke_lean(mine);
    if let Some(pk) = pick {
        let ends = net.clicked_ends(node, th, k, pk, lean)?;
        if !include_whole && net.port_count(node) == 1 && net.edge_recs[pk.piece as usize].n() as usize <= k {
            return None;
        }
        return Some(ends);
    }
    net.bundle_pick(node, th, k, lean, include_whole)
}

/// Track `slot` of `piece` in its last `Op::Edge` in `ops`, else in a fresh one put first
/// so a piece the route splits keeps its ids on its halves' outer ends.
pub(super) fn end_rec<'a>(ops: &'a mut Vec<Op>, net: &Network, piece: u32, slot: usize) -> Option<&'a mut crate::track::tracks::TrackRec> {
    let idx = if let Some(i) = ops.iter().rposition(|o| matches!(o, Op::Edge { id, data: Some(_) } if *id == piece)) {
        i
    } else {
        ops.insert(0, Op::Edge { id: piece, data: Some(net.edge_data(piece)?) });
        0
    };
    match &mut ops[idx] {
        Op::Edge { data: Some(d), .. } => Some(&mut d.tracks.recs_mut()[slot]),
        _ => unreachable!(),
    }
}

/// The end id track `slot` of `piece` holds at `end` in `ops`, else in `net` (0 if absent).
pub(super) fn end_id_now(ops: &[Op], net: &Network, piece: u32, slot: usize, end: usize) -> u32 {
    ops.iter().rev().find_map(|o| match o {
        Op::Edge { id, data: Some(d) } if *id == piece => Some(d.tracks.recs()[slot].end[end]),
        _ => None,
    }).unwrap_or_else(|| net.edge_recs.get(piece as usize).and_then(|t| t.recs().get(slot)).map_or(0, |r| r.end[end]))
}

/// T-4826: track end `end` of track `slot` of piece `piece` given id `id` in `ops`.
pub(super) fn set_end_id(ops: &mut Vec<Op>, net: &Network, piece: u32, slot: usize, end: usize, id: u32) {
    if let Some(rec) = end_rec(ops, net, piece, slot) { rec.end[end] = id; }
}

/// T-4674: track `slot` of piece `piece` given join `join` at its end `end` in `ops`.
pub(super) fn set_end_join(ops: &mut Vec<Op>, net: &Network, piece: u32, slot: usize, end: usize, join: Join) {
    if let Some(rec) = end_rec(ops, net, piece, slot) { rec.join[end] = join; }
}

/// The heading a route leaves its end `r` by (one of `r.dirs`, which must be 1 or 2; `out` the route's corners from
/// there, 2 or more), and how far left of it the route lies 200 m out (`end_joins`).
pub(super) fn leaving(net: &Network, r: &Resolved, out: &[Pi]) -> (f64, f64) {
    let (dx, dy) = (out[1].x - r.x, out[1].y - r.y);
    let th = stroke_view(dx, dy, &r.dirs).0;
    let left_of = |x: f64, y: f64| th.cos() * (y - r.y) - th.sin() * (x - r.x);
    let f = geom::fit_in(out, net.frame().scaled());
    let mine = match f.pieces.is_empty() {
        true => out[1..].iter().map(|p| left_of(p.x, p.y)).find(|l| l.abs() > 0.5).unwrap_or(0.0),
        false => {
            let (x, y, _) = geom::pos_at(&f.pieces, f.len.min(crate::track::net::RANK_D));
            left_of(x, y)
        }
    };
    (th, mine)
}

/// T-6186: resolve both non-free ends of a corner-free single stroke through `branch_end`, `back_on_bare` and `split_room`.
pub(super) fn resolve_plain_ends(net: &Network, ends: &[f64], picks: [Option<TrackPick>; 2], tracks: u8) -> Option<([End; 2], [Option<TrackPick>; 2])> {
    let (ea0, eb0) = (end_from(&ends[0..5]), end_from(&ends[5..10]));
    if matches!(ea0, End::Free { .. }) || matches!(eb0, End::Free { .. }) {
        return None;
    }
    let end_pt = |end: End| -> Option<(f64, f64)> {
        match end {
            End::Free { x, y, .. } | End::Edge { x, y, .. } => Some((x, y)),
            End::Node(n) if net.node_ok(n) => Some((net.node_x[n as usize], net.node_y[n as usize])),
            End::Node(_) => None,
        }
    };
    let (pt_a, pt_b) = (end_pt(ea0)?, end_pt(eb0)?);
    let resolve = |e, pt, pick| {
        let (end, _, pk, _) = branch_end(net, e, pt, pick, tracks).ok()?;
        Some((split_room(net, back_on_bare(net, end, pt), pt), pk))
    };
    let (ea, a) = resolve(ea0, pt_b, picks[0])?;
    let (eb, b) = resolve(eb0, pt_a, picks[1])?;
    Some(([ea, eb], [a, b]))
}

pub(super) fn link_pick(net: &Network, r: &Resolved, th: f64, pick: Option<TrackPick>) -> Option<(u32, usize)> {
    let pk = pick?;
    if !r.ops.is_empty() || !net.node_ok(r.node) || !net.edge_ok(pk.piece) {
        return None;
    }
    let (edge, which, slot) = net.clicked_end(r.node, th, pk)?;
    if edge != pk.piece {
        return None;
    }
    let c = (edge << 1) | which as u32;
    let p = &net.node_ports[r.node as usize];
    let j = p.ends().iter().position(|&ec| ec == c)?;
    if net.linked_onto(r.node, p, j).is_some() {
        return None;
    }
    matches!(net.edge_recs[edge as usize].recs()[slot].join[which], Join::Loose | Join::Link).then_some((c, slot))
}

/// T-3956: a route this few metres off its start's heading 200 m out runs straight on.
pub(super) const STRAIGHT_ON_M: f64 = 1.0;

fn node_dirs(net: &Network, n: u32, pick: Option<TrackPick>) -> Vec<f64> {
    let i = n as usize;
    let p = &net.ports_at(n);
    let h = net.node_heading[i];
    // At a kink, the average axis offsets the branch along a different normal from the rail it joins.
    let continuation = |side: u8| {
        let mut ends = p.ends().iter().enumerate()
            .filter(|&(j, _)| p.side[j] == side && !net.is_crossover_port(n, p, j))
            .map(|(_, &c)| c);
        let picked = pick.and_then(|pk| ends.clone().find(|&c| c >> 1 == pk.piece));
        let joined = picked.or_else(|| {
            let c = ends.next()?;
            ends.next().is_none().then_some(c)
        });
        joined.and_then(|c| net.bearing_at(n, c)).map_or(if side == 1 { h + PI } else { h }, |th| th + PI)
    };
    match p.n {
        0 => vec![],
        1 => vec![continuation(p.side[0])],
        _ => vec![continuation(0), continuation(1)],
    }
}

fn joins_only_loose_tracks(net: &Network, bp: &crate::track::net::conns::BundlePick) -> bool {
    !bp.slots.is_empty() && bp.slots.iter().all(|s| !net.has_track_partner(s.edge, s.w, s.slot))
}

pub(super) fn stroke_view(dx: f64, dy: f64, dirs: &[f64]) -> (f64, f64) {
    let along = |th: f64| th.cos() * dx + th.sin() * dy;
    let th = if dirs.len() == 1 || along(dirs[0]) >= along(dirs[1]) { dirs[0] } else { dirs[1] };
    let fraction = crate::track::net::RANK_D / dx.hypot(dy).max(crate::track::net::RANK_D);
    (th, (th.cos() * dy - th.sin() * dx) * fraction)
}

pub(super) fn pick_window(net: &Network, pk: TrackPick, e: u32, k: usize, s: f64, toward: (f64, f64)) -> Option<Vec<usize>> {
    if pk.piece != e || !net.edge_ok(e) {
        return None;
    }
    let recs = &net.edge_recs[e as usize];
    let n = recs.n() as usize;
    if k == 0 || k > n {
        return None;
    }
    let (x, y, h) = geom::pos_at(net.edge_pieces(e), s);
    let (th, mine) = stroke_view(toward.0 - x, toward.1 - y, &[h, h + PI]);
    let index = |i: usize| if th == h { i } else { n - 1 - i };
    let at = index(recs.slot_of(pk.key)? as usize);
    let second = pk.key2.and_then(|key| recs.slot_of(key)).map(|i| index(i as usize));
    Some(net.clicked_window(e, n, k, at, Network::adjacent_pick(at, second), stroke_lean(mine)).map(index).collect())
}

/// Junctions must clear platforms by `PLAT_TURNOUT_CLEAR` and station nodes by 1 m even on
/// tracks without a platform. A station curve can carry a branch at the click (R59).
/// The end, the point a branch leaves away from, the track picked there, and the station the click was on.
#[allow(clippy::type_complexity)]
pub(super) fn branch_end(net: &Network, end: End, toward: (f64, f64), pick: Option<TrackPick>, tracks: u8) -> Result<(End, Option<(f64, f64)>, Option<TrackPick>, Option<u32>), Issue> {
    let station = |n: u32| net.node_ok(n) && net.platform_len(n) > 0 && net.port_count(n) > 0;
    let joint = match split_room(net, end, toward) {
        End::Node(j) if net.node_ok(j) => {
            let p = &net.ports_at(j);
            let (dx, dy) = (toward.0 - net.node_x[j as usize], toward.1 - net.node_y[j as usize]);
            let selected = if p.n == 0 || tracks == 0 || dx.hypot(dy) <= 1e-9 || station(j) && p.n >= 2 {
                None
            } else {
                let view = if pick.is_some() { stroke_view(dx, dy, &node_dirs(net, j, pick)) } else { (dy.atan2(dx), 0.0) };
                end_pick(net, j, view, pick, tracks as usize, true)
            };
            if selected.as_ref().is_some_and(|bp| joins_only_loose_tracks(net, bp)) {
                return Ok((end, None, pick, station(j).then_some(j)));
            }
            // (a planned junction's host runs on through it, so none of its tracks is loose there)
            let loose = pick.filter(|pk| p.n > 1 && selected.is_none() && !station(j) && net.host_at(j, pk.piece).is_none()).and_then(|pk| {
                let &c = p.ends().iter().find(|&&c| c >> 1 == pk.piece)?;
                let slot = net.edge_recs[pk.piece as usize].slot_of(pk.key)?;
                (!net.has_track_partner(pk.piece, (c & 1) as usize, slot as usize)).then_some(c)
            });
            if let Some(c) = loose {
                if let moved @ End::Edge { .. } = back_on_piece(net, End::Node(j), j, c, toward) {
                    return branch_end(net, moved, toward, pick, tracks);
                }
            }
            (net.platform_len(j) == 0 && p.n == 2 && p.side[0] != p.side[1]).then_some((j, pick.and(selected)))
        }
        _ => None,
    };
    let branch_slots = |e: u32, s: f64, pick: Option<TrackPick>| -> Option<Vec<usize>> {
        let n = net.edge_recs[e as usize].n() as usize;
        let k = tracks as usize;
        if k == 0 || k >= n {
            return None;
        }
        if let Some(w) = pick.and_then(|pk| pick_window(net, pk, e, k, s, toward)) {
            return Some(w);
        }
        if k == 1 {
            return None;
        }
        let (px, py, th) = geom::pos_at(net.edge_pieces(e), s);
        let cross = (toward.0 - px) * (-th.sin()) + (toward.1 - py) * th.cos();
        if cross > 1e-3 {
            Some((0..k).collect())
        } else if cross < -1e-3 {
            Some((n - k..n).collect())
        } else {
            None
        }
    };
    // One reach for trigger window, slide target, and other-station clearance on piece `e` at chainage `s_ref`:
    // every station reaching `e` contributes `(node, owner, lo, hi, dist)` in `e`'s chainage.
    let edge_reaches = |e: u32, s_ref: f64, exclude_owner: Option<u32>, slots: Option<Vec<usize>>| -> Vec<(u32, u32, f64, f64, f64)> {
        let len = net.edge_len[e as usize];
        let ok_owner = |owner: u32| exclude_owner != Some(owner);
        let mut out = vec![];
        for w in [0u32, 1] {
            let m = net.end_node(e, w);
            if station(m) {
                let owner = net.spread_node(m);
                if ok_owner(owner) {
                    let hits = slots.as_ref().is_none_or(|sl| sl.iter().any(|&i| net.slot_has_platform(m, e, i, false)));
                    let r = net.platform_reach(m) + if hits { PLAT_TURNOUT_CLEAR } else { 1.0 };
                    let (lo, hi, dist) = if w == 0 { (-r, r, s_ref) } else { (len - r, len + r, len - s_ref) };
                    out.push((m, owner, lo, hi, dist));
                }
            }
        }
        for p in net.platforms_on(e, PLAT_TURNOUT_CLEAR) {
            let owner = net.spread_node(p.node);
            if !ok_owner(owner) {
                continue;
            }
            let hits = slots.as_ref().is_none_or(|sl| sl.iter().any(|&i| p.has_slot(net, e, i)));
            if hits {
                let r = net.platform_reach(p.node) + PLAT_TURNOUT_CLEAR;
                out.push((p.node, owner, p.mid - r, p.mid + r, (p.mid - s_ref).abs()));
            }
        }
        out
    };
    let hit_on_edge = |e: u32, s: f64, exclude_owner: Option<u32>, slots: Option<Vec<usize>>| -> Option<(u32, u32, f64, f64, f64)> {
        let reaches = edge_reaches(e, s, exclude_owner, slots);
        let &(hit_node, owner, _, _, dist) = reaches
            .iter()
            .filter(|&&(_, _, lo, hi, _)| s > lo + 1e-6 && s < hi - 1e-6)
            .min_by(|a, b| a.4.total_cmp(&b.4))?;
        let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
        for &(_, o, r_lo, r_hi, _) in &reaches {
            if o == owner {
                lo = lo.min(r_lo);
                hi = hi.max(r_hi);
            }
        }
        Some((hit_node, owner, lo, hi, dist))
    };
    let owner_reach_on = |e: u32, s_ref: f64, owner: u32, pick: Option<TrackPick>| -> Option<(f64, f64)> {
        let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
        for (_, o, r_lo, r_hi, _) in edge_reaches(e, s_ref, None, branch_slots(e, s_ref, pick)) {
            if o == owner {
                lo = lo.min(r_lo);
                hi = hi.max(r_hi);
            }
        }
        (lo <= hi).then_some((lo, hi))
    };
    let from_node_station = |n: u32, pick: Option<TrackPick>| -> Option<(u32, u32, (f64, f64), u32, f64, bool)> {
        let owner = net.spread_node(n);
        let i = n as usize;
        let (sx, sy, h) = (net.node_x[i], net.node_y[i], net.node_heading[i]);
        let p = net.ports_at(n);
        // the port on the side `toward` lies (side 1 leaves along the heading)
        let want = if (toward.0 - sx) * h.cos() + (toward.1 - sy) * h.sin() >= 0.0 { 1 } else { 0 };
        let k = (0..p.n as usize).find(|&k| p.side[k] == want && pick.is_none_or(|pk| pk.piece == p.end[k] >> 1))?;
        let (e, which) = (p.end[k] >> 1, p.end[k] & 1);
        let len = net.edge_len[e as usize];
        let dir_fwd = which == 0;
        let s0 = net.port_s(n, p.end[k]);
        let d_plat = net.platform_reach(n) + PLAT_TURNOUT_CLEAR;
        let (lo, hi) = owner_reach_on(e, s0, owner, pick).unwrap_or((len - d_plat, d_plat));
        let target = if dir_fwd { hi.max(d_plat) } else { lo.min(len - d_plat) };
        Some((n, owner, (sx, sy), e, target, dir_fwd))
    };
    // `mid` and `keys`: anchor `n`'s middle in `e`'s chainage (may lie off `e`) and its tracks there, on any piece its
    // platform reaches.
    let anchor_walk = |n: u32, e: u32, mid: f64, keys: &[u8], dir_fwd: bool, target: f64| -> (u32, f64, bool) {
        // Platform walks may take a different rail at the next joint.
        if pick.is_some() { return (e, target, dir_fwd); }
        let d = (target - mid).abs();
        let side_idx = usize::from(dir_fwd);
        if let Some(h) = net.platform_walk_from(e, mid, keys, d, net.over_crossovers(n)).and_then(|sides| sides.into_iter().nth(side_idx)?.together(keys.len()).hops.pop()) {
            let left = d - h.covered;
            (h.piece, if h.end == 0 { left } else { net.edge_len[h.piece as usize] - left }, h.end == 0)
        } else {
            (e, target, dir_fwd)
        }
    };
    let slide_from_edge = |e: u32, s: f64, hit_node: u32, owner: u32, lo: f64, hi: f64| {
        let (px, py, th) = geom::pos_at(net.edge_pieces(e), s);
        let dir_fwd = (toward.0 - px) * th.cos() + (toward.1 - py) * th.sin() >= 0.0;
        let (ux, uy) = if dir_fwd { (th.cos(), th.sin()) } else { (-th.cos(), -th.sin()) };
        let ref_pt = (px - ux, py - uy);
        let target = if dir_fwd { hi } else { lo };
        let (e_out, s_out, fwd_out) = match net.platforms_on(e, PLAT_TURNOUT_CLEAR).iter().find(|p| p.node == hit_node) {
            Some(p) => anchor_walk(hit_node, e, p.mid, &p.keys, dir_fwd, target),
            None => (e, target, dir_fwd),
        };
        (hit_node, owner, ref_pt, e_out, s_out, fwd_out)
    };

    let mut moved = pick;
    let ahead = |j: u32, pk: TrackPick| {
        let h = net.node_heading[j as usize];
        let dot = (toward.0 - net.node_x[j as usize]) * h.cos() + (toward.1 - net.node_y[j as usize]) * h.sin();
        pk.ahead(net, j, if dot >= 0.0 { h } else { h + PI })
    };
    let (n, owner, ref_pt, e, s, dir_fwd) = match joint.as_ref().map_or(end, |&(j, _)| End::Node(j)) {
        End::Node(n) if station(n) => {
            moved = pick.and_then(|pk| ahead(n, pk).map(|v| v.0));
            if pick.is_some() && moved.is_none() { return Ok((End::Node(n), None, pick, Some(n))); }
            match from_node_station(n, moved) {
                Some(v) => v,
                None => return Ok((End::Node(n), None, pick, Some(n))),
            }
        },
        End::Node(n) if net.node_ok(n) && net.platform_len(n) > 0 && net.anchor_of(n).is_some() => {
            let (e, mid) = net.anchor_of(n).unwrap();
            let owner = net.spread_node(n);
            let (sx, sy) = (net.node_x[n as usize], net.node_y[n as usize]);
            let th = geom::pos_at(net.edge_pieces(e), mid).2;
            // A cable takes no branch, so it goes on from its one loose end wherever the next point lies.
            let loose = [0, 1].map(|w| net.port_count(net.end_node(e, w)) == 1);
            let dir_fwd = if net.edge_kind[e as usize] == TrackKind::Cable && loose[0] != loose[1] {
                loose[1]
            } else {
                (toward.0 - sx) * th.cos() + (toward.1 - sy) * th.sin() >= 0.0
            };
            let d_plat = net.platform_reach(n) + PLAT_TURNOUT_CLEAR;
            let (lo, hi) = owner_reach_on(e, mid, owner, pick).unwrap_or((mid - d_plat, mid + d_plat));
            let target = if dir_fwd { hi.max(mid + d_plat) } else { lo.min(mid - d_plat) };
            let (e_out, s_out, fwd_out) = anchor_walk(n, e, mid, &net.anchor_keys(n, e), dir_fwd, target);
            (n, owner, (sx, sy), e_out, s_out, fwd_out)
        }
        End::Node(j) if joint.is_some() => {
            let ends = net.node_ports[j as usize].ends();
            let picked = joint.and_then(|(_, selected)| selected);
            let hit = ends.iter().filter_map(|&c| {
                let (e, w) = (c >> 1, (c & 1) as usize);
                let s = if w == 0 { 0.0 } else { net.edge_len[e as usize] };
                let slots = if let Some(bp) = &picked {
                    let mut slots = vec![];
                    for t in &bp.slots {
                        if (t.edge, t.w) == (e, w) {
                            slots.push(t.slot);
                        } else {
                            slots.extend(net.joined_ends(t.edge, t.w, t.slot).into_iter()
                                .filter_map(|(p, end, slot)| (p == e && end == w).then_some(slot)));
                        }
                    }
                    if slots.is_empty() { return None; }
                    Some(slots)
                } else {
                    branch_slots(e, s, pick)
                };
                hit_on_edge(e, s, None, slots).map(|h| (e, s, h))
            }).min_by(|a, b| a.2 .4.total_cmp(&b.2 .4));
            let Some((je, js, (m, owner, lo, hi, _))) = hit else { return Ok((end, None, pick, None)) };
            if let Some(pk) = pick {
                let Some((out, w)) = ahead(j, pk) else { return Ok((End::Node(j), None, pick, Some(m))) };
                moved = Some(out);
                let distance = if (je == out.piece) == (js == 0.0) { hi - js } else { js - lo };
                let target = if w == 0 { distance } else { net.edge_len[out.piece as usize] - distance };
                (m, owner, (net.node_x[j as usize], net.node_y[j as usize]), out.piece, target, w == 0)
            } else {
                slide_from_edge(je, js, m, owner, lo, hi)
            }
        }
        End::Edge { e, x, y } if net.edge_ok(e) => {
            let (s, _) = net.project(e, x, y);
            let Some((m, owner, lo, hi, _)) = hit_on_edge(e, s, None, branch_slots(e, s, pick)) else { return Ok((end, None, pick, None)) };
            slide_from_edge(e, s, m, owner, lo, hi)
        }
        _ => return Ok((end, None, pick, None)),
    };
    // A slide through the station's own node continues on its far side.
    let end_n = net.end_node(e, u32::from(dir_fwd));
    let crosses_end = if dir_fwd { s > net.edge_len[e as usize] - 1e-6 } else { s < 1e-6 };
    if crosses_end && station(end_n) && net.spread_node(end_n) == owner {
        return branch_end(net, End::Node(end_n), toward, moved, tracks);
    }
    match locate_or_stop(net, e, s, dir_fwd, &mut moved) {
        Ok(Loc::Loose(m)) => Ok((End::Node(m), None, moved, Some(n))),
        Ok(Loc::Split(e2, s2)) => {
            if let Some((node, ..)) = hit_on_edge(e2, s2, Some(owner), branch_slots(e2, s2, moved)) {
                return Err(Issue::TrackPlatformBlock { node });
            }
            let (x, y, _) = geom::pos_at(net.edge_pieces(e2), s2);
            Ok((End::Edge { e: e2, x, y }, Some(ref_pt), moved, Some(n)))
        }
        Ok(Loc::Node(m)) => {
            for &c in net.ports_at(m).ends() {
                let (me, ms) = (c >> 1, net.port_s(m, c));
                if let Some((node, ..)) = hit_on_edge(me, ms, Some(owner), branch_slots(me, ms, moved)) {
                    return Err(Issue::TrackPlatformBlock { node });
                }
            }
            Ok((End::Node(m), Some(ref_pt), moved, Some(n)))
        }
        Err(m) => Err(Issue::TrackPlatformBlock { node: m.unwrap_or(n) }),
    }
}

/// T-3690: a route end on track, where a click can put it: within `SPLIT_ROOM` of the piece's end, on a plain joint
/// (it becomes the junction, as a click on the joint makes) or on a bare end when the route carries on past it; else
/// `Network::cut_spot`. Any other end is unchanged.
pub(super) fn split_room(net: &Network, end: End, toward: (f64, f64)) -> End {
    let End::Edge { e, x, y } = end else { return end };
    if !net.edge_ok(e) {
        return end;
    }
    let (s, _) = net.project(e, x, y);
    match split_room_at(net, e, s, Some(toward)) {
        Ok(at) if at == s => end,
        Ok(at) => {
            let (x, y, _) = geom::pos_at(net.edge_pieces(e), at);
            End::Edge { e, x, y }
        }
        Err(n) => End::Node(n),
    }
}

/// A crossover needs the same tracks beyond the joint. Only a branch can carry on past a loose end.
pub(super) fn split_room_at(net: &Network, e: u32, s: f64, toward: Option<(f64, f64)>) -> Result<f64, u32> {
    let len = net.edge_len[e as usize];
    let which = if s < len / 2.0 { 0 } else { 1 };
    let n = net.end_node(e, which);
    let i = n as usize;
    let p = &net.ports_at(n);
    let at_end = !(SPLIT_ROOM..=len - SPLIT_ROOM).contains(&s);
    if at_end && net.platform_len(i as u32) == 0 && net.edge_a[e as usize] != net.edge_b[e as usize] {
        if p.n == 2 && p.side[0] != p.side[1] && (toward.is_some() || net.corridor_step(e, which).is_some()) {
            return Err(n);
        }
        if let Some(toward) = toward.filter(|_| p.n == 1) {
            // into the track from its end, against the way to the route's next point
            let pcs = net.edge_pieces(e);
            let inner = geom::pos_at(pcs, if which == 0 { len.min(1.0) } else { (len - 1.0).max(0.0) });
            let (nx, ny) = net.line_end(e, which as usize);
            if (inner.0 - nx) * (toward.0 - nx) + (inner.1 - ny) * (toward.1 - ny) < 0.0 {
                return Err(n);
            }
        }
    }
    net.cut_spot(e, s)
}

pub(super) fn bare_end(net: &Network, n: u32) -> bool {
    net.node_ok(n) && net.port_count(n) == 1 && net.platform_len(n) == 0
}

/// T-3713: a bare track end the route reaches from the track's own side (it would turn back on itself
/// there) becomes the first spot in along that track a cut can go (`Network::cut_spot`), a branch as one clicked there.
/// An end with none before the next junction, or on a ramp, is left as it is.
pub(super) fn back_on_bare(net: &Network, end: End, toward: (f64, f64)) -> End {
    let End::Node(n) = end else { return end };
    if !bare_end(net, n) {
        return end;
    }
    let i = n as usize;
    back_on_piece(net, end, n, net.node_ports[i].end[0], toward)
}

fn back_on_piece(net: &Network, end: End, n: u32, c: u32, toward: (f64, f64)) -> End {
    let (e, which) = (c >> 1, c & 1);
    if !net.edge_ok(e) || net.edge_a[e as usize] == net.edge_b[e as usize] {
        return end;
    }
    let len = net.edge_len[e as usize];
    let pcs = net.edge_pieces(e);
    let inner = geom::pos_at(pcs, if which == 0 { len.min(1.0) } else { (len - 1.0).max(0.0) });
    let s = net.port_s(n, c);
    let (nx, ny, _) = geom::pos_at(pcs, s);
    if (inner.0 - nx) * (toward.0 - nx) + (inner.1 - ny) * (toward.1 - ny) <= 0.0 {
        return end;
    }
    match net.cut_spot(e, s) {
        // (`s` itself: the end is on a ramp, and an end put on the piece there resolves to this node again)
        Ok(at) if at != s => {
            let (x, y, _) = geom::pos_at(pcs, at);
            End::Edge { e, x, y }
        }
        _ => end,
    }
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
        return Err(Issue::SplitRamp { edge: e, what: Placing::Branch });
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
    min_centre_radius(kind.spec().min_radius, outer_offset_at(tracks as usize, pitch))
}
