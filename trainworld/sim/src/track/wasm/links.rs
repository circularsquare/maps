//! Station links, deleting, constructing and what removing track costs.

use super::*;
use crate::track::net::{face_plan, face_planned, PlatformAt};
use crate::track::upgrades;

#[wasm_bindgen]
impl TrackApi {
    // ---- station links (T-197): stations the player joins into one complex by a passage (T-1281)
    /// Join two stations by a passage, into one complex. Between two constructed stations it is
    /// paid at once, else it is built with the second of them (`Network::passages`). Not undoable
    /// (a setting, like fares). 0 done (or already linked); otherwise one of them is not a
    /// station, they are the same or further apart than a passage reaches, or cash is short.
    pub fn link_stations(&mut self, a: u32, b: u32) -> u32 {
        self.link_charge = 0.0;
        let net = &self.w.net;
        if a == b || !net.is_station(a) || !net.is_station(b) || net.passage_m(a, b) > upgrades::PASSAGE_MAX_M + 1e-6 {
            return self.refuse(Issue::NoSuchNode { node: if net.is_station(a) { b } else { a } });
        }
        if net.links.contains(&[a.min(b), a.max(b)]) {
            return 0;
        }
        let price = if net.station_built(a) && net.station_built(b) { upgrades::passage_price(net.passage_m(a, b)) } else { 0.0 };
        let cash = self.spendable();
        if price > cash + 1e-6 {
            self.issues.clear();
            self.money_short = Some((price, cash));
            return 1;
        }
        self.w.net.link(a, b);
        self.kept.note_extras();
        self.cash -= price;
        self.link_charge = price;
        self.money_short = None;
        self.issues.clear();
        0
    }
    /// What the last `link_stations` paid, US$M.
    pub fn link_charge(&self) -> f64 {
        self.link_charge
    }
    /// Undo a link between two stations. 0 done; 1 if they were not linked.
    pub fn unlink_stations(&mut self, a: u32, b: u32) -> u32 {
        if !self.w.net.unlink(a, b) {
            return 1;
        }
        self.kept.note_extras();
        0
    }
    /// The links whose two ends are stations now: node pairs, flat.
    pub fn station_links(&self) -> Vec<u32> {
        self.w.net.links_live().flatten().collect()
    }
    /// T-4048: the pairs the player separated whose two ends are stations now: node pairs, flat, in order (the
    /// demand caches' keys take them as they come).
    pub fn station_apart(&self) -> Vec<u32> {
        let mut v: Vec<[u32; 2]> = self.w.net.apart_live().collect();
        v.sort_unstable();
        v.into_iter().flatten().collect()
    }
    /// T-4048: remove a connection, free, as one undoable edit: the passage between `a` and `b` if
    /// there is one, and the distance rule kept from joining each pair of `apart` (node pairs, flat).
    /// 0 done; 1 if it changes nothing.
    pub fn separate(&mut self, a: u32, b: u32, apart: &[u32]) -> u32 {
        let net = &self.w.net;
        let mut ops = vec![];
        if net.links.contains(&[a.min(b), a.max(b)]) {
            ops.push(Op::Link { pair: [a, b], on: false });
        }
        for p in apart.chunks_exact(2) {
            // T-3964: two stop nodes of one station are one complex whatever is kept apart
            if p[0] != p[1] && net.station_of(p[0]) != net.station_of(p[1]) && net.is_station(p[0]) && net.is_station(p[1]) && !net.is_apart(p[0], p[1]) && !ops.contains(&Op::Apart { pair: [p[0], p[1]], on: true }) {
                ops.push(Op::Apart { pair: [p[0], p[1]], on: true });
            }
        }
        if ops.is_empty() {
            return 1;
        }
        self.run(Op::Batch(ops))
    }

    /// Remove an edge, and nodes left with no track and no station. Lines using it reroute or
    /// break. Constructed: no refund, and undoable, the undo free (T-1649).
    pub fn delete_edge(&mut self, id: u32) -> u32 {
        match self.edge_plan(id) {
            Err(i) => self.refuse(i),
            Ok(EdgePlan::Parts) => self.delete_pieces(&[id], &[]),
            // where the trimmed removal is refused, the whole edge goes as before
            Ok(EdgePlan::Trim(ops, nodes, edges)) => {
                let r = self.run_answered(Op::Batch(ops));
                if r == 0 {
                    return 0;
                }
                self.release(&nodes, &edges);
                let (ops, plain, nn, ne) = self.whole_edge_ops(id);
                self.run_whole(ops, plain, &nn, &ne)
            }
            Ok(EdgePlan::Whole(ops, plain, nn, ne)) => self.run_whole(ops, plain, &nn, &ne),
        }
    }

    /// T-4870: what `delete_edge` runs first, which `removal_spans` shows: refused; a piece holding anchors goes as
    /// `delete_parts` cuts it past their platforms (T-4037); a station the removal would leave at a bare end keeps its
    /// place, the piece trimmed past its platform (T-1161), with the ids the trim claims; else the whole piece.
    fn edge_plan(&mut self, id: u32) -> Result<EdgePlan, Issue> {
        if !self.w.net.edge_ok(id) {
            return Err(Issue::NoSuchEdge { edge: id });
        }
        if self.holds_station(id) {
            return Err(Issue::StationTrack { edge: id });
        }
        // T-5049: refuse deleting a crossover still needed by a line (naming it)
        if let Some(line) = self.crossover_line_needing(id) {
            return Err(Issue::CrossoverInUse { line });
        }
        if !self.w.net.anchors_by_record(id).is_empty() {
            return Ok(EdgePlan::Parts);
        }
        if let Some((ops, nodes, edges)) = self.station_trim_ops(id) {
            return Ok(EdgePlan::Trim(ops, nodes, edges));
        }
        let (ops, plain, nn, ne) = self.whole_edge_ops(id);
        Ok(EdgePlan::Whole(ops, plain, nn, ne))
    }

    /// `delete_edge` taking the whole piece: the ops, the same without the track kept under stations (T-1699), and
    /// the node and edge ids that track claims.
    fn whole_edge_ops(&mut self, id: u32) -> (Vec<Op>, Vec<Op>, Vec<u32>, Vec<u32>) {
        let net = &self.w.net;
        let mut ops = vec![Op::DeleteEdge { id }];
        let (a, b) = (net.edge_a[id as usize], net.edge_b[id as usize]);
        for n in [a, b] {
            if net.node_ports[n as usize].n == 1 && net.platform_len(n) == 0 {
                ops.push(Op::Node { id: n, data: None });
            }
        }
        let gone = [id];
        ops.extend(self.unlink_ops(&gone));
        let (keep, nn, ne) = self.keep_under_stations(&gone, &[]);
        let plain = ops.clone();
        ops.extend(keep);
        (ops, plain, nn, ne)
    }

    /// A whole piece's removal (`whole_edge_ops`) run; T-1895: never refused for the track kept under a station, it
    /// goes without.
    fn run_whole(&mut self, ops: Vec<Op>, plain: Vec<Op>, nn: &[u32], ne: &[u32]) -> u32 {
        let kept = ops.len() > plain.len();
        let r = self.run_answered(Op::Batch(ops));
        if r != 0 {
            self.release(nn, ne);
            if kept {
                return self.run_answered(Op::Batch(plain));
            }
        }
        r
    }

    /// T-4870: the track the delete tool's click would remove, for its ghost: the plan `delete_edge` (`one`, one
    /// piece) or `delete_parts` runs first, as flat (piece, from, to) triples, the stretches that go in metres along
    /// each piece named from its a end; empty when refused (`issue_kinds` says why). What a station keeps is left
    /// out: the track past its platform a trim leaves (T-1161, T-4037) and the piece laid back under it (T-1699). Only
    /// where that plan is itself refused does the removal fall back to taking the pieces whole (T-1895), which the
    /// ghost does not show.
    pub fn removal_spans(&mut self, edges: &[u32], parts: &[u32], stations: &[u32], one: bool) -> Vec<f64> {
        self.issues.clear();
        self.under_kept.clear();
        let plan = match (one && parts.is_empty(), edges) {
            (true, &[id]) => match self.edge_plan(id) {
                Ok(EdgePlan::Parts) => self.parts_plan(&[id], &[], &[]),
                Ok(EdgePlan::Trim(ops, nn, ne)) => Ok((ops, nn, ne)),
                Ok(EdgePlan::Whole(ops, _, nn, ne)) => Ok((ops, nn, ne)),
                Err(i) => Err(i),
            },
            _ => self.parts_plan(edges, parts, stations),
        };
        let (ops, nn, ne) = match plan {
            Ok(p) => p,
            Err(i) => {
                self.refuse(i);
                return vec![];
            }
        };
        let out = gone_spans(&self.w.net, &ops, edges, &self.under_kept);
        self.release(&nn, &ne);
        out
    }

    /// T-3974: removing `gone` (a drawn crossover, `crossover_ops`) leaves a node where one of them was linked
    /// (`Join::Link`) a plain joint of two pieces of one track count whose tracks are each linked onto its own across:
    /// those links go, since the i-th onto i-th rule (`compile_node`) gives the same moves, so the two pieces can be
    /// joined into one again (`unjoin_near`). The ops setting those ends back to `Join::Auto`.
    pub(super) fn unlink_ops(&self, gone: &[u32]) -> Vec<Op> {
        let net = &self.w.net;
        let mut out: Vec<(u32, EdgeData)> = vec![];
        for &g in gone {
            for which in 0..2u32 {
                if !net.edge_recs[g as usize].recs().iter().any(|r| r.join[which as usize].is_link()) {
                    continue;
                }
                let p = &net.node_ports[net.end_node(g, which) as usize];
                let left: Vec<usize> = (0..p.n as usize).filter(|&j| !gone.contains(&(p.end[j] >> 1))).collect();
                let &[i, j] = &left[..] else { continue };
                let (ci, cj) = (p.end[i], p.end[j]);
                let (ri, rj) = (net.edge_recs[(ci >> 1) as usize].recs(), net.edge_recs[(cj >> 1) as usize].recs());
                if p.side[i] == p.side[j] || ci >> 1 == cj >> 1 || ri.len() != rj.len() {
                    continue;
                }
                // slot s carries on as slot s where both pieces run on the same way across, else as the mirror slot
                let along = |q: usize| (p.end[q] & 1 == 0) == (p.side[q] == 1);
                let flip = along(i) != along(j);
                let (wi, wj) = ((ci & 1) as usize, (cj & 1) as usize);
                let n = ri.len();
                let node = net.end_node(ci >> 1, wi as u32);
                let paired = |x: u32, y: u32| x != 0 && y != 0 && net.conns_at(node).contains(&(x.min(y), x.max(y)));
                if !(0..n).all(|s| {
                    let o = &rj[if flip { n - 1 - s } else { s }];
                    ri[s].join[wi].is_link() && o.join[wj].is_link() && paired(ri[s].end[wi], o.end[wj])
                }) {
                    continue;
                }
                for (e, w) in [(ci >> 1, wi), (cj >> 1, wj)] {
                    let k = match out.iter().position(|x| x.0 == e) {
                        Some(k) => k,
                        None => match net.edge_data(e) {
                            Some(d) => {
                                out.push((e, d));
                                out.len() - 1
                            }
                            None => continue,
                        },
                    };
                    for r in out[k].1.tracks.recs_mut() {
                        r.join[w] = Join::Auto;
                    }
                }
            }
        }
        out.into_iter().map(|(id, d)| Op::Edge { id, data: Some(d) }).collect()
    }

    /// T-1699: a station that removing `gone` takes an end from keeps a straight piece under it for
    /// that end, along its old direction, the platform's reach plus `STATION_TRIM_MARGIN_M` long (the same a trimmed removal leaves, T-3648; as a station on open
    /// ground has; less where the removed piece was shorter), with the removed piece's kind and
    /// state. So the station stays on track in its old orientation, its platform where it was.
    /// `removed`: stations going too (sorted).
    fn keep_under_stations(&mut self, gone: &[u32], removed: &[u32]) -> (Vec<Op>, Vec<u32>, Vec<u32>) {
        let (mut ops, mut nn, mut ne) = (vec![], vec![], vec![]);
        self.under_kept.clear();
        let mut nodes: Vec<u32> = gone.iter().flat_map(|&e| [self.w.net.edge_a[e as usize], self.w.net.edge_b[e as usize]]).collect();
        nodes.sort_unstable();
        nodes.dedup();
        for n in nodes {
            let net = &self.w.net;
            let i = n as usize;
            let p = net.node_ports[i];
            if net.platform_len(i as u32) == 0 || removed.binary_search(&n).is_ok() {
                continue;
            }
            let reach = net.platform_reach(n);
            let (x, y, h, level) = (net.node_x[i], net.node_y[i], net.node_heading[i], net.node_level[i]);
            let ends: Vec<(u32, f64)> = p.ends().iter().enumerate().filter(|&(_, &c)| gone.contains(&(c >> 1))).map(|(k, &c)| (c >> 1, if p.side[k] == 1 { h } else { h + std::f64::consts::PI })).collect();
            for (e, th) in ends {
                let net = &self.w.net;
                let ei = e as usize;
                let far = if net.edge_a[ei] == n { net.edge_b[ei] } else { net.edge_a[ei] };
                // short of a far end that stays, so the kept piece never meets it
                let fi = far as usize;
                let room = if net.platform_len(fi as u32) > 0 {
                    net.edge_len[ei] / 2.0 - 2.0 // that station may keep a piece too
                } else if net.node_ports[fi].n > 1 {
                    net.edge_len[ei] - 5.0
                } else {
                    net.edge_len[ei]
                };
                let len = (reach + STATION_TRIM_MARGIN_M).min(room).max(reach + 1.0);
                self.under_kept.push((e, net.edge_a[ei] == n, len));
                let d = EdgeData { a: n, b: 0, tracks: net.edge_recs[ei].cleared_at(0).cleared_at(1), pis: vec![], built: net.edge_built[ei], off: net.edge_off[ei], thru: vec![], kind: net.edge_kind[ei], sep: net.edge_sep[ei], day: net.edge_day[ei], limit: net.edge_limit[ei], ramp: net.edge_ramp[ei], bundle: net.edge_bundle[ei] };
                let k = len * kk(net.frame().scaled(), y);
                let (m, id) = (self.w.net.alloc_node(), self.w.net.alloc_edge());
                nn.push(m);
                ne.push(id);
                ops.push(Op::Node { id: m, data: Some(NodeData { x: quant(x + k * th.cos()), y: quant(y + k * th.sin()), level, flying: false }) });
                ops.push(Op::Edge { id, data: Some(EdgeData { b: m, ..d }) });
            }
        }
        (ops, nn, ne)
    }

    /// Flat or flying junction. On a constructed junction the flyover is paid at once (final).
    pub fn set_flying(&mut self, node: u32, flying: bool) -> u32 {
        let Some(mut d) = self.w.net.node_data(node) else { return self.refuse(Issue::NoSuchNode { node }) };
        d.flying = flying;
        let op = Op::Node { id: node, data: Some(d) };
        if self.w.net.built_ports(node) >= 3 {
            self.run_charged(op)
        } else {
            self.run(op)
        }
    }

    /// Construct blueprint edges and stations: pay and build (final). Already constructed ones
    /// are skipped. Refused if there is nothing to build or not enough cash.
    pub fn construct(&mut self, edges: &[u32], stations: &[u32]) -> u32 {
        self.construct_with_buses(edges, stations, &[])
    }

    /// `construct`, with bus routes (T-1464) and ferry routes (T-2193) too: `buses` are the lines.
    pub fn construct_with_buses(&mut self, edges: &[u32], stations: &[u32], buses: &[u32]) -> u32 {
        let ops = self.construct_ops(edges, stations, buses);
        self.construct_run_ops(ops)
    }

    fn construct_run_ops(&mut self, mut ops: Vec<Op>) -> u32 {
        if ops.is_empty() {
            return self.refuse(Issue::NothingToConstruct);
        }
        // T-4520: a track held running both ways takes its own way as its partner is built: the lines on it move as a
        // way change moves them, or Construct is refused naming one left with no way
        let net = &self.w.net;
        let held: Vec<u32> = ops.iter().filter_map(|o| match o { Op::Edge { id, .. } if net.edge_recs[*id as usize].any_held() => Some(*id), _ => None }).collect();
        // T-3972: stations whose planned passing tracks are being built now move unpicked stopping lines onto their
        // outer platforms when a through line passes them (respecting T-4772 platform picks and leaving Add-a-track
        // stations without through lines untouched)
        let mut pass_st: Vec<u32> = vec![];
        for o in &ops {
            if let Op::Edge { id, .. } = *o {
                if net.edge_recs[id as usize].any_planned() {
                    pass_st.extend(net.anchors_on(id).filter(|&n| net.station_passing_state(n) == 1));
                    pass_st.extend([net.edge_a[id as usize], net.edge_b[id as usize]].into_iter().filter(|&n| net.is_station(n) && net.station_passing_state(n) == 1));
                }
            }
        }
        pass_st.sort_unstable();
        pass_st.dedup();
        if !held.is_empty() {
            match self.way_lines(ops, held, false, false).and_then(|p| self.plan_ops(p)) {
                Ok((o, _)) => ops = o,
                Err(i) => return self.refuse(i),
            }
        }
        if !pass_st.is_empty() {
            if let Ok((inv, _, _)) = self.w.apply_and_derive(Op::Batch(ops.clone())) {
                let moved = self.w.outer_plat_ops(&pass_st, true);
                let _ = self.w.apply_and_derive(inv);
                ops.extend(moved);
            }
        }
        self.run_charged(Op::Batch(ops))
    }

    /// What a line still needs constructed costs, US$M.
    pub fn line_build_cost(&mut self, line: u32) -> f64 {
        let Some((edges, stops, buses)) = self.line_parts(line) else { return 0.0 };
        self.construct_cost(&edges, &stops, &buses)
    }

    /// What a line needs constructed to run: its path's edges, its stations, and itself when it is a
    /// bus line (its route; its stations are those its planned route stops at).
    fn line_parts(&self, line: u32) -> Option<(Vec<u32>, Vec<u32>, Vec<u32>)> {
        let net = &self.w.net;
        if !net.line_ok(line) {
            return None;
        }
        if net.is_bus(line) {
            let r = net.line_bus[line as usize].as_ref().unwrap();
            // T-3944: a constructed route's Construct is its BRT lanes alone, not stations built beside it since
            let stops = if r.built { vec![] } else { crate::track::bus::plan_route(net, line, r, false).stops.iter().filter_map(|s| s.station).collect() };
            return Some((vec![], stops, vec![line]));
        }
        // a ferry line: its route (free) and its ports (T-2193)
        if net.is_ferry(line) {
            // a loop names its first port twice (T-2899)
            let mut ports = net.line_stops(line).to_vec();
            ports.sort_unstable();
            ports.dedup();
            return Some((vec![], ports, vec![line]));
        }
        let mut edges: Vec<u32> = net.line_path(line).iter().map(|&p| crate::track::net::path_edge(p)).collect();
        edges.extend(net.back_only_edges(line));
        edges.extend(self.line_turnback_crossovers(line));
        Some((edges, net.line_stops(line).to_vec(), vec![]))
    }

    pub(super) fn construct_ops(&self, edges: &[u32], stations: &[u32], buses: &[u32]) -> Vec<Op> {
        self.construct_ops_with_plan(edges, stations, buses, false)
    }

    pub(super) fn construct_all_ops(&self) -> Vec<Op> {
        let net = &self.w.net;
        let (edges, stations) = (net.blueprint_edges(), net.blueprint_stations());
        let mut buses = net.bus_lines();
        buses.extend(net.ferry_lines());
        self.construct_ops_with_plan(&edges, &stations, &buses, true)
    }

    fn construct_ops_with_plan(&self, edges: &[u32], stations: &[u32], buses: &[u32], all_active_plan: bool) -> Vec<Op> {
        let net = &self.w.net;
        let mut ops = vec![];
        let stops = self.stop_nodes(stations);
        // T-4864: include active (non-`off`) connected `MovePlan` groups atomically: all active
        // groups for Construct all, or active groups touched by `edges`/`stations` otherwise.
        let (applying, remaining) = if net.move_plan.is_empty() {
            (crate::track::net::MovePlan::default(), crate::track::net::MovePlan::default())
        } else {
            let roots: Vec<u32> = net
                .move_plan
                .groups(net)
                .into_iter()
                .filter(|g| {
                    !g.off
                        && (all_active_plan
                            || g.edges.iter().any(|e| edges.contains(e))
                            || g.nodes.iter().any(|n| {
                                stops.contains(n)
                                    || edges.iter().any(|&e| net.edge_ok(e) && (net.edge_a[e as usize] == *n || net.edge_b[e as usize] == *n))
                            })
                            || g.anchors.iter().any(|m| stops.contains(m))
                            || stops.iter().any(|&m| net.anchor_of(m).is_some_and(|(e, _)| g.edges.contains(&e))))
                })
                .map(|g| g.root)
                .collect();
            if roots.is_empty() {
                (crate::track::net::MovePlan::default(), net.move_plan.clone())
            } else {
                (net.move_plan.subset(net, Some(&roots), false), net.move_plan.without_roots(net, &roots))
            }
        };
        for (&n, &(x, y, level)) in &applying.nodes {
            if let Some(mut nd) = net.node_data(n) {
                nd.x = x;
                nd.y = y;
                nd.level = level;
                ops.push(Op::Node { id: n, data: Some(nd) });
            }
        }
        let mut all_edges: Vec<u32> = edges.to_vec();
        all_edges.extend(applying.edges.keys().copied());
        all_edges.sort_unstable();
        all_edges.dedup();
        for e in all_edges {
            if let Some(mut d) = net.edge_data(e) {
                let mut changed = false;
                if let Some((pis, kind)) = applying.edges.get(&e) {
                    d.pis = pis.clone();
                    d.kind = *kind;
                    d.thru.clear();
                    changed = true;
                }
                // T-4085: and the tracks still in the blueprint on constructed track
                if edges.contains(&e) && (!d.built || d.tracks.any_planned()) {
                    d.built = true;
                    d.tracks = d.tracks.all_built();
                    changed = true;
                }
                if changed {
                    ops.push(Op::Edge { id: e, data: Some(d) });
                }
            }
        }
        let mut all_stops = stops.clone();
        all_stops.extend(applying.anchors.keys().copied());
        all_stops.sort_unstable();
        all_stops.dedup();
        for n in all_stops {
            if let Some(mut d) = net.station_data(n) {
                let mut changed = false;
                if let Some(&mid) = applying.anchors.get(&n) {
                    for p in d.at.all_mut() {
                        if let PlatformAt::On { mid: m, .. } = p {
                            *m = mid;
                        }
                    }
                    if let Some((piece, _)) = net.anchor_of(n) {
                        if !applying.edges.contains_key(&piece) && net.edge_ok(piece) {
                            if let Some(nd) = net.node_data(n) {
                                let s = mid.clamp(0.0, net.edge_len[piece as usize]);
                                let (x, y, _) = crate::track::geom::pos_at(net.edge_pieces(piece), s);
                                let level = crate::track::cost::level_of(crate::track::geom::height_at(net.edge_vert(piece), s));
                                ops.push(Op::Node { id: n, data: Some(NodeData { x: quant(x), y: quant(y), level, ..nd }) });
                            }
                        }
                    }
                    changed = true;
                }
                // T-4829: and the platform sides held until Construct on a constructed one, laid now
                let planned = d.at.all().any(|p| matches!(p, PlatformAt::On { face, .. } if face_plan(*face) != 0));
                if stops.contains(&n) && (!d.built || planned) {
                    d.built = true;
                    for p in d.at.all_mut() {
                        if let PlatformAt::On { face, .. } = p {
                            *face = face_planned(*face);
                        }
                    }
                    changed = true;
                }
                if changed {
                    ops.push(Op::Station { node: n, data: Some(d) });
                }
            }
        }
        for &l in buses {
            if let Some(mut d) = net.line_data(l) {
                // T-3944: a constructed route's BRT lanes in the blueprint are built here too
                if let Some(r) = d.bus.as_mut().filter(|r| !r.built || r.brt_bp) {
                    r.built = true;
                    (r.brt, r.brt_bp) = (r.brt_any(), false);
                    ops.push(Op::Line { id: l, data: Some(d) });
                } else if let Some(r) = d.ferry.as_mut().filter(|r| !r.built) {
                    r.built = true;
                    ops.push(Op::Line { id: l, data: Some(d) });
                }
            }
        }
        if !applying.is_empty() {
            ops.push(Op::MovePlan(remaining));
        }
        ops
    }

    /// The blueprint edges and stations switched off (T-333), as two lists of ids.
    pub fn off_edges(&self) -> Vec<u32> {
        let net = &self.w.net;
        (0..net.edge_count() as u32).filter(|&e| net.edge_ok(e) && net.edge_off[e as usize]).collect()
    }
    pub fn off_stations(&self) -> Vec<u32> {
        let net = &self.w.net;
        (0..net.node_count() as u32).filter(|&n| net.node_ok(n) && net.platform_len(n) > 0 && net.station_off(n)).collect()
    }

    /// Construct the whole blueprint except what is switched off (T-333), and active `MovePlan` groups (T-4864).
    pub fn construct_all(&mut self) -> u32 {
        let ops = self.construct_all_ops();
        self.construct_run_ops(ops)
    }

    /// Switch blueprint edges and stations off or on (T-333): Construct and the blueprint quote
    /// skip what is off. One undoable edit; constructed pieces and ones already in that state are
    /// left alone. Returns 1 when nothing changed.
    pub fn set_blueprint_off(&mut self, edges: &[u32], stations: &[u32], off: bool) -> u32 {
        let net = &self.w.net;
        let mut ops = vec![];
        for &e in edges {
            if let Some(mut d) = net.edge_data(e) {
                if !d.built && d.off != off {
                    d.off = off;
                    ops.push(Op::Edge { id: e, data: Some(d) });
                }
            }
        }
        for n in self.stop_nodes(stations) {
            if let Some(mut d) = net.station_data(n) {
                if !d.built && d.off != off {
                    d.off = off;
                    ops.push(Op::Station { node: n, data: Some(d) });
                }
            }
        }
        if ops.is_empty() {
            self.money_short = None;
            self.issues = vec![];
            return 1;
        }
        self.run(Op::Batch(ops))
    }

    /// Make blueprint edges track type `kind` (1 regular, 2 high speed, 3 tram; T-1898, T-3108), shape
    /// and level unchanged, by the rules of rebuilding built track (`rebuild_pieces`): a change of
    /// family (rail to tram and back) fits stations and lines (T-3889: any part of a stretch). One
    /// undoable edit, free. Constructed track, single track, crossovers and pieces the track model
    /// refuses stay and are counted in `last_skipped`; pieces already that kind are not. Returns 1 when
    /// nothing changed (the issues of the last refusal, if any).
    pub fn set_edges_kind(&mut self, ids: &[u32], kind: i32) -> u32 {
        self.set_parts_kind(ids, &[], kind)
    }

    /// T-4518: `set_edges_kind` with parts of pieces picked between stations: `parts[k]` the part of `ids[k]`
    /// (`Network::part_nodes`), `u32::MAX` or none the whole piece. Each part is cut out of its piece in the same edit
    /// (`windows`).
    pub fn set_parts_kind(&mut self, ids: &[u32], parts: &[u32], kind: i32) -> u32 {
        let kind = match kind {
            1 => TrackKind::Regular,
            2 => TrackKind::HighSpeed,
            3 => TrackKind::Tram,
            _ => {
                self.issues = vec![];
                return 1;
            }
        };
        let plan = self.plan_pick(ids, parts, None, Some(kind), None, false, &[]);
        self.run_plan(plan, false)
    }

    /// Make blueprint track `tracks` 2 (single made double, T-3296; or 3+ tracks reduced to 2, T-5009) or 1 (2+
    /// tracks made single, T-3321, T-5009), shape and level unchanged, by the rules of rebuilding built track
    /// (`rebuild_pieces`). Pieces that cannot (single track that runs one way; track `single_refusal` keeps wider;
    /// a reduction that would leave a line with no way), constructed track and pieces the track model refuses stay
    /// and are counted in `last_skipped`; pieces that have the count already are not. One undoable edit, free.
    /// Returns 1 when nothing changed. Either way the issues say why pieces stayed, if any did.
    pub fn set_edges_tracks(&mut self, ids: &[u32], tracks: u8) -> u32 {
        self.set_parts_tracks(ids, &[], tracks)
    }

    /// T-4518: `set_edges_tracks` with parts of pieces picked between stations, as `set_parts_kind`.
    pub fn set_parts_tracks(&mut self, ids: &[u32], parts: &[u32], tracks: u8) -> u32 {
        if tracks != 1 && tracks != 2 {
            self.issues = vec![];
            return 1;
        }
        let plan = self.plan_pick(ids, parts, None, None, Some(tracks), false, &[]);
        self.run_plan(plan, true)
    }

    /// Put several blueprint edges on one level (T-815), one undoable edit. Each piece's corners go
    /// to the level as `set_edge_level` does for one, and so does every node all of whose track is
    /// among them (a joint, a loose end, a junction, a blueprint station), so a picked run has no
    /// ramp at its joints; a node with other track keeps its level and the piece ramps to it, but a
    /// blueprint station goes with the pick and ramps on the track beyond (T-3241, `plan_edges`).
    /// Pieces that cannot change are left out and counted in `last_skipped`: constructed track, a
    /// crossover's diagonal, a piece with no corners whose ends cannot both move, and pieces the
    /// track model refuses on that level or that would make a flat crossing not there now. Those
    /// leave the pick (the rest still move whole, ramping to them: T-3087), and those with corners are
    /// tried last one by one with their ends kept. Pieces already on the level are not counted. 1 when
    /// nothing changed (the issues of the last refusal, if any).
    pub fn set_edges_level(&mut self, ids: &[u32], level: f64) -> u32 {
        self.set_parts_level(ids, &[], level)
    }

    /// T-4518: `set_edges_level` with parts of pieces picked between stations, as `set_parts_kind`: a station at an
    /// end of a part goes to the level with it and ramps beyond.
    pub fn set_parts_level(&mut self, ids: &[u32], parts: &[u32], level: f64) -> u32 {
        let plan = self.plan_pick(ids, parts, Some(Lv::of_levels(level)), None, None, false, &[]);
        self.run_plan(plan, false)
    }

    /// A blueprint plan applied as one undoable edit, free; the pieces it left out counted in `last_skipped`, and the
    /// ids it did not take given back (`release` skips live ones). 1 when nothing changed, with the plan's problems;
    /// `say`: with them after a change too.
    fn run_plan(&mut self, plan: super::rebuild::Plan, say: bool) -> u32 {
        self.skipped = plan.refused.len() as u32;
        if plan.take.is_empty() {
            self.release(&plan.fresh.0, &plan.fresh.1);
            self.money_short = None;
            self.issues = plan.issues;
            return 1;
        }
        let r = self.run(Op::Batch(plan.take));
        self.release(&plan.fresh.0, &plan.fresh.1);
        self.skipped = plan.refused.len() as u32;
        if r == 0 && say {
            self.issues = plan.issues;
        }
        r
    }

    /// How many pieces the last `set_edges_level` left out (T-815).
    pub fn last_skipped(&self) -> u32 {
        self.skipped
    }

    /// Remove several edges and stations at once (T-829): one edit, undoable when all of it is
    /// blueprint, else final with no refund, as `delete_edge` and `remove_station` are for one. A
    /// crossover goes whole; nodes left with no track and no station go too. A line that stops at
    /// a removed station loses that stop and is routed again through the rest (T-859), else left
    /// broken, as removed track leaves it.
    pub fn delete_pieces(&mut self, edges: &[u32], stations: &[u32]) -> u32 {
        self.delete_parts(edges, &[], stations)
    }

    /// T-4627: `delete_pieces` with parts of pieces picked between stations (`parts[k]` the part of `edges[k]`,
    /// `Network::part_nodes`; `u32::MAX` or none the whole piece): only the track of those parts goes, in the same
    /// edit, and the stations at their ends keep their platforms and the track beside them (`anchor_keep`). A removal
    /// of parts is never done as whole pieces: where the trimmed removal cannot be made it is refused.
    pub fn delete_parts(&mut self, edges: &[u32], parts: &[u32], stations: &[u32]) -> u32 {
        let partial = (0..edges.len()).any(|k| self.is_partial(edges, parts, k));
        if let Some(i) = self.parts_refusal(edges, parts, stations) {
            return self.refuse(i);
        }
        for &(trim, plain) in removal_passes(partial) {
            let Some((ops, (nn, ne), st)) = self.removal_ops(edges, parts, stations, plain, trim) else {
                let first = edges.first().copied().unwrap_or(u32::MAX);
                let issue = if !edges.is_empty() && edges.iter().all(|&e| self.w.net.edge_ok(e)) {
                    Issue::StationTrack { edge: first }
                } else {
                    Issue::NoSuchEdge { edge: first }
                };
                return self.refuse(issue);
            };
            // T-4272: as a delete clicked on the map, answered from what it touches; a removal builds nothing, so the
            // re-pricing of the track a removed station joins back into one piece is no purchase
            let r = self.run_answered(Op::Batch(ops));
            if r == 0 {
                self.w.net.links.retain(|&[a, b]| st.binary_search(&a).is_err() && st.binary_search(&b).is_err());
                self.kept.note_extras();
                return 0;
            }
            self.release(&nn, &ne);
            if !trim || (partial && plain) {
                return r;
            }
        }
        unreachable!()
    }

    /// `delete_parts` refused: every piece named is whole and only track a station needs (T-2797).
    fn parts_refusal(&self, edges: &[u32], parts: &[u32], stations: &[u32]) -> Option<Issue> {
        let needed = stations.is_empty() && !edges.is_empty() && edges.iter().enumerate().all(|(k, &e)| self.w.net.edge_ok(e) && !self.is_partial(edges, parts, k) && self.holds_station(e));
        needed.then(|| Issue::StationTrack { edge: edges[0] })
    }

    /// T-4870: what `delete_parts` runs first (its first pass), with the node and edge ids it claims, or its refusal.
    fn parts_plan(&mut self, edges: &[u32], parts: &[u32], stations: &[u32]) -> Result<(Vec<Op>, Vec<u32>, Vec<u32>), Issue> {
        if let Some(i) = self.parts_refusal(edges, parts, stations) {
            return Err(i);
        }
        // T-5049: refuse deleting a crossover still needed by a line (naming it)
        for &e in edges {
            if let Some(line) = self.crossover_line_needing(e) {
                return Err(Issue::CrossoverInUse { line });
            }
        }
        let partial = (0..edges.len()).any(|k| self.is_partial(edges, parts, k));
        let (trim, plain) = removal_passes(partial)[0];
        let first = edges.first().copied().unwrap_or(u32::MAX);
        let none = if !edges.is_empty() && edges.iter().all(|&e| self.w.net.edge_ok(e)) {
            Issue::StationTrack { edge: first }
        } else {
            Issue::NoSuchEdge { edge: first }
        };
        self.removal_ops(edges, parts, stations, plain, trim).map(|(ops, (nn, ne), _)| (ops, nn, ne)).ok_or(none)
    }

    /// T-4627: whether `edges[k]` is picked as some of its parts rather than whole (`parts_picked`).
    fn is_partial(&self, edges: &[u32], parts: &[u32], k: usize) -> bool {
        self.parts_picked(edges, parts, edges[k]).is_some()
    }

    /// T-4627: the parts of piece `e` the pick names, sorted; None when it names the whole piece (a whole entry,
    /// every part, or a piece without anchors).
    fn parts_picked(&self, edges: &[u32], parts: &[u32], e: u32) -> Option<Vec<u32>> {
        let n = self.w.net.anchors_by_record(e).len() as u32;
        let mut ks = vec![];
        for (k, _) in edges.iter().enumerate().filter(|x| *x.1 == e) {
            match parts.get(k).copied() {
                None | Some(super::rebuild::WHOLE) => return None,
                Some(p) if p <= n => ks.push(p),
                _ => {}
            }
        }
        ks.sort_unstable();
        ks.dedup();
        (ks.len() as u32 <= n).then_some(ks)
    }

    /// `pieces_ops`, with each piece named that holds anchors (stations in `stations` aside) cut first just past
    /// their platforms (`anchor_keep`), so only the track between goes and every anchor keeps its platform on track,
    /// as a trimmed removal keeps a node station's (T-1161, T-1699). `trim` false: the pieces go whole.
    fn removal_ops(&mut self, edges: &[u32], parts: &[u32], stations: &[u32], plain: bool, trim: bool) -> Option<(Vec<Op>, (Vec<u32>, Vec<u32>), Vec<u32>)> {
        let cut = if trim { self.anchor_trims(edges, parts, stations) } else { None };
        let Some((splits, gaps, mut nn, mut ne)) = cut else { return self.pieces_ops(edges, stations, plain) };
        let inv = match self.w.sketch(Op::Batch(splits.clone()), false) {
            Ok(inv) => inv,
            Err(_) => {
                self.release(&nn, &ne);
                // a pick of parts is never removed whole
                return if parts.iter().any(|&p| p != super::rebuild::WHOLE) { None } else { self.pieces_ops(edges, stations, plain) };
            }
        };
        let r = if gaps.is_empty() && stations.is_empty() { None } else { self.pieces_ops(&gaps, stations, plain) };
        self.w.unsketch(inv);
        let Some((ops, (n2, e2), st)) = r else {
            self.release(&nn, &ne);
            return None;
        };
        nn.extend(n2);
        ne.extend(e2);
        Some(([splits, ops].concat(), (nn, ne), st))
    }

    /// T-4037: the splits cutting each piece of `edges` that holds anchors (those in `removed` aside) at the ends of
    /// what it keeps (`anchor_keep`; T-4627: for a piece picked as parts, only the parts, every anchor kept and no cut
    /// where nothing goes), and the pieces to remove in place of `edges` (ids after the splits), with the
    /// node and edge ids the splits claim. None where no piece named holds such an anchor or none can be cut.
    fn anchor_trims(&mut self, edges: &[u32], parts: &[u32], removed: &[u32]) -> Option<(Vec<Op>, Vec<u32>, Vec<u32>, Vec<u32>)> {
        let (mut splits, mut gaps, mut nn, mut ne) = (vec![], vec![], vec![], vec![]);
        let mut any = false;
        let mut done: Vec<u32> = vec![];
        for &e in edges {
            if done.contains(&e) {
                continue;
            }
            done.push(e);
            let sel = self.parts_picked(edges, parts, e);
            let Some(keep) = self.anchor_keep(e, if sel.is_some() { &[] } else { removed }) else {
                gaps.push(e);
                continue;
            };
            any = true;
            let len = self.w.net.edge_len[e as usize];
            let mids: Vec<f64> = self.w.net.anchors_by_record(e).iter().map(|a| a.1).collect();
            let goes = |a: f64, b: f64| {
                let m = (a + b) / 2.0;
                !keep.iter().any(|&(x, y)| m > x && m < y) && sel.as_ref().map_or(true, |s| s.contains(&(mids.iter().filter(|&&d| d < m).count() as u32)))
            };
            let mut cuts: Vec<f64> = keep.iter().flat_map(|&(a, b)| [a, b]).filter(|&s| s > 0.0 && s < len).collect();
            cuts.dedup();
            if sel.is_some() {
                let bounds: Vec<f64> = [vec![0.0], cuts.clone(), vec![len]].concat();
                let flags: Vec<bool> = bounds.windows(2).map(|b| goes(b[0], b[1])).collect();
                cuts = cuts.iter().enumerate().filter(|&(j, _)| flags[j] || flags[j + 1]).map(|x| *x.1).collect();
            }
            // from the far end, so each split's chainage is still the piece's own
            let mut pieces = vec![];
            for &s in cuts.iter().rev() {
                let (node, new_edge) = (self.w.net.alloc_node(), self.w.net.alloc_edge());
                nn.push(node);
                ne.push(new_edge);
                splits.push(Op::Split { edge: e, s, node, new_edge });
                pieces.push((s, new_edge));
            }
            pieces.push((0.0, e));
            for (i, &(s, p)) in pieces.iter().enumerate() {
                let end = if i == 0 { len } else { pieces[i - 1].0 };
                if goes(s, end) {
                    gaps.push(p);
                }
            }
        }
        if !any {
            return None;
        }
        Some((splits, gaps, nn, ne))
    }

    /// T-4037: the stretches of piece `e` a removal keeps for the anchors on it (those in `removed` aside): each
    /// platform plus `STATION_TRIM_MARGIN_M` either side, run together where they meet, out to the piece's end where
    /// less than a split's room is left there. None where it holds no anchor.
    fn anchor_keep(&self, e: u32, removed: &[u32]) -> Option<Vec<(f64, f64)>> {
        let net = &self.w.net;
        if !net.edge_ok(e) {
            return None;
        }
        let len = net.edge_len[e as usize];
        let mut keep: Vec<(f64, f64)> = vec![];
        for (m, mid) in net.anchors_by_record(e) {
            if removed.contains(&m) {
                continue;
            }
            let r = net.platform_len(m) as f64 / 2.0 + STATION_TRIM_MARGIN_M;
            // split_plan keeps 5 m from either end of what it splits, plus a snap of 2 m
            let (a, b) = (mid - r, mid + r);
            let (a, b) = (if a < 7.0 { 0.0 } else { a }, if b > len - 7.0 { len } else { b });
            match keep.last_mut() {
                Some(k) if a <= k.1 + 7.0 => k.1 = k.1.max(b),
                _ => keep.push((a, b)),
            }
        }
        (!keep.is_empty()).then_some(keep)
    }

    /// What `delete_pieces` would do to lines (T-859, T-4984), tried and rolled back: per line that stops
    /// at a removed station, would be left broken (and was not), or loses a waypoint, four numbers: the line,
    /// 1 if it loses a stop, 1 if it would be broken, and how many waypoints it loses.
    pub fn removal_lines(&mut self, edges: &[u32], stations: &[u32]) -> Vec<f64> {
        self.removal_parts_lines(edges, &[], stations)
    }

    /// T-4627: `removal_lines` for `delete_parts`.
    pub fn removal_parts_lines(&mut self, edges: &[u32], parts: &[u32], stations: &[u32]) -> Vec<f64> {
        let Some((ops, (nn, ne), st)) = self.removal_ops(edges, parts, stations, false, true) else { return vec![] };
        let net = &self.w.net;
        let lines: Vec<u32> = (0..net.line_count() as u32).filter(|&l| net.line_ok(l)).collect();
        let was: Vec<bool> = lines.iter().map(|&l| net.line_broken[l as usize]).collect();
        let stopping: Vec<bool> = lines.iter().map(|&l| net.line_stops(l).iter().any(|s| st.binary_search(s).is_ok())).collect();
        let vias_before: Vec<usize> = lines.iter().map(|&l| net.line_vias(l).len()).collect();
        // T-4214: the broken flags are the net's (`Network::derive`): the services are left as they are, which on her Asia
        // save took 0.1-0.3 s before a station's delete was sent
        let tried = self.w.trial_light(Op::Batch(ops), |w| {
            lines.iter().map(|&l| (w.net.line_broken[l as usize], w.net.line_vias(l).len())).collect::<Vec<_>>()
        });
        self.release(&nn, &ne);
        let Ok((_, after)) = tried else { return vec![] };
        let mut out = vec![];
        for (i, &l) in lines.iter().enumerate() {
            let lost_vias = vias_before[i].saturating_sub(after[i].1);
            if stopping[i] || (after[i].0 && !was[i]) || lost_vias > 0 {
                out.extend([l as f64, stopping[i] as u8 as f64, after[i].0 as u8 as f64, lost_vias as f64]);
            }
        }
        out
    }

    /// The ops of `delete_pieces`, the node and edge ids they claim (track kept under stations,
    /// T-1699), and the stations removed (sorted); None when nothing named is there. `plain`: no
    /// track kept or joined.
    pub(super) fn pieces_ops(&mut self, edges: &[u32], stations: &[u32], plain: bool) -> Option<(Vec<Op>, (Vec<u32>, Vec<u32>), Vec<u32>)> {
        let net = &self.w.net;
        let mut gone: Vec<u32> = edges.iter().copied().filter(|&e| net.edge_ok(e)).collect();
        gone.sort_unstable();
        gone.dedup();
        let mut st: Vec<u32> = stations.iter().copied().filter(|&n| net.station_data(n).is_some()).collect();
        st.sort_unstable();
        st.dedup();
        if gone.is_empty() && st.is_empty() {
            return None;
        }
        let mut ops: Vec<Op> = gone.iter().map(|&id| Op::DeleteEdge { id }).collect();
        ops.extend(self.unlink_ops(&gone));
        // T-4037 (her 11-23: removing track never removes a station): an anchor whose piece goes untrimmed
        // (`removal_ops` cuts the piece past its platform first where it can) waits for new track as a station on its
        // node, its platforms by the node's axis, so it never names a piece id a later edit may reuse
        for &e in &gone {
            for (m, _) in net.anchors_by_record(e) {
                if st.binary_search(&m).is_err() {
                    if let Some(d) = net.station_data(m) {
                        ops.push(Op::Station { node: m, data: Some(StationData { at: Default::default(), ..d }) });
                    }
                }
            }
        }
        let mut tail = vec![];
        let mut nodes: Vec<u32> = gone.iter().flat_map(|&e| [net.edge_a[e as usize], net.edge_b[e as usize]]).chain(st.iter().copied()).collect();
        nodes.sort_unstable();
        nodes.dedup();
        for n in nodes {
            let left = net.node_ports[n as usize].ends().iter().any(|&c| gone.binary_search(&(c >> 1)).is_err());
            let station = net.platform_len(n) > 0 && st.binary_search(&n).is_err();
            if !left && !station {
                tail.push(Op::Node { id: n, data: None });
            }
        }
        // lines stopping at a removed station: routed on the track as it will be, the stop left out as
        // a stop edit takes it out (`edited_stops`; T-3050: a loop that loses its first stop closes
        // again on its new first stop), never with a reversal the old path did not make (as DeleteEdge
        // reroutes, T-797)
        let users: Vec<_> = (0..net.line_count() as u32)
            .filter(|&l| net.line_ok(l) && net.line_stops(l).iter().any(|s| st.binary_search(s).is_ok()))
            .filter_map(|l| net.line_data(l).filter(|d| d.ferry.is_none() && d.bus.is_none()).map(|d| (l, net.turn_count(&d.stops, &d.path), d)))
            .collect();
        if !users.is_empty() {
            let inv = self.w.sketch(Op::Batch(ops.clone()), false).ok();
            for (l, turns, mut d) in users {
                let net = &self.w.net;
                let mut kept: Vec<u32> = d.stops.iter().copied().filter(|s| st.binary_search(s).is_err()).collect();
                kept.dedup();
                let mut again = kept.clone();
                if closed(&d.stops) && again.len() >= 2 && again[0] != again[again.len() - 1] {
                    again.push(again[0]);
                }
                let rerouted = super::lines::edited_stops(net, &again, d.keeps_order(), d.rules(net.rule_line(l))).filter(|(s, p)| net.turn_count(s, p) <= turns && net.route_runs(l, s, p));
                match rerouted {
                    Some((s, p)) => (d.stops, d.path) = (s, p),
                    // the old path kept where it still runs the rest, or runs over removed track (the line
                    // is then left broken, as removed track leaves it)
                    None if d.path.iter().any(|&p| !net.edge_ok(crate::track::net::path_edge(p))) || net.route_runs(l, &kept, &d.path) => d.stops = kept,
                    // T-4374: else the line keeps its stop, and the station's removal is refused as in use
                    // (`StationInUse`) rather than for the old path not fitting the stops left
                    None => continue,
                }
                ops.push(Op::Line { id: l, data: Some(d) });
            }
            if let Some(inv) = inv {
                self.w.unsketch(inv);
            }
        }
        // T-4037: an anchor removed from a piece that stays takes its cut away: every line over the piece has the parts
        // either side of it as one again (the lines just routed too, planned while the cut was there)
        let net = &self.w.net;
        let mut cuts: Vec<(u32, u32)> = st.iter().filter_map(|&n| net.cut_at(n)).filter(|c| gone.binary_search(&c.0).is_err()).collect();
        cuts.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(b.1.cmp(&a.1)));
        for l in (0..net.line_count() as u32).filter(|&l| !cuts.is_empty() && net.line_ok(l)) {
            let i = ops.iter().rposition(|o| matches!(o, Op::Line { id, data: Some(_) } if *id == l));
            let Some(mut d) = (match i.map(|i| &ops[i]) {
                Some(Op::Line { data, .. }) => data.clone(),
                _ => net.line_data(l),
            }) else { continue };
            let path = cuts.iter().fold(d.path.clone(), |p, &(e, k)| net.uncut_path(&p, e, k));
            if path != d.path {
                d.path = path;
                let op = Op::Line { id: l, data: Some(d) };
                match i {
                    Some(i) => ops[i] = op,
                    None => ops.push(op),
                }
            }
        }
        ops.extend(st.iter().map(|&node| Op::Station { node, data: None }));
        ops.extend(tail);
        if plain {
            return Some((ops, (vec![], vec![]), st));
        }
        let (keep, nn, ne) = self.keep_under_stations(&gone, &st);
        ops.extend(keep);
        let joins = self.station_joins(&ops, &st);
        ops.extend(joins);
        Some((ops, (nn, ne), st))
    }

    /// T-1299: the ops joining the two pieces left at each removed station's node into one where
    /// they simply join (`unjoin_near`'s rules: a plain joint, alike in kind and state), planned
    /// on the track as `ops` leave it. A piece already joined at another station is left as it is.
    fn station_joins(&mut self, ops: &[Op], st: &[u32]) -> Vec<Op> {
        let Ok(inv) = self.w.sketch(Op::Batch(ops.to_vec()), false) else { return vec![] };
        let mut out = vec![];
        let mut used: Vec<u32> = vec![];
        for &n in st {
            let net = &self.w.net;
            if !net.node_ok(n) || net.node_ports[n as usize].n != 2 || net.platform_len(n) > 0 {
                continue;
            }
            let ends: Vec<u32> = net.node_ports[n as usize].ends().iter().map(|&c| c >> 1).collect();
            let e = ends[0];
            if ends.iter().any(|x| used.contains(x)) || net.edge_a[e as usize] == net.edge_b[e as usize] {
                continue;
            }
            let s = if net.edge_a[e as usize] == n { 0.0 } else { net.edge_len[e as usize] };
            if let Some((j, _)) = self.unjoin_near(e, s, 1e-6) {
                used.extend(ends);
                out.extend(j);
            }
        }
        self.w.unsketch(inv);
        out
    }

    /// Construct what a line needs to run: its path's edges and its stops.
    pub fn construct_line(&mut self, line: u32) -> u32 {
        let Some((edges, stops, buses)) = self.line_parts(line) else { return self.refuse(Issue::NoSuchLine { line }) };
        self.construct_with_buses(&edges, &stops, &buses)
    }

}

/// Track kept past a trimmed station's platform end (T-1161): `split_plan` may snap a split up to
/// 2 m toward a piece boundary, and `check_station` wants 1 m clear of the platform.
pub(super) const STATION_TRIM_MARGIN_M: f64 = 4.0;
/// The longest piece past a platform's end that a removal only lays back: the trim's margin plus
/// the 7 m `station_trim_ops` needs to split.
const STATION_STUB_M: f64 = STATION_TRIM_MARGIN_M + 7.0;

impl TrackApi {
    /// A passage's price between two stations, US$M (T-1281), paid at once when both are
    /// constructed; 0 when they cannot be joined.
    pub fn passage_cost(&self, a: u32, b: u32) -> f64 {
        let net = &self.w.net;
        if a == b || !net.is_station(a) || !net.is_station(b) { 0.0 } else { upgrades::passage_price(net.passage_m(a, b)) }
    }

    /// T-2797: the edge runs from a station to a bare end and is no longer than what removing it
    /// would keep there (`STATION_STUB_M` past the platform), so a removal would change nothing.
    /// The app's `stationStub` is the same rule.
    fn holds_station(&self, id: u32) -> bool {
        if let Some(keep) = self.anchor_keep(id, &[]) {
            return keep == [(0.0, self.w.net.edge_len[id as usize])];
        }
        let net = &self.w.net;
        let i = id as usize;
        let bare = |n: u32| net.node_ports[n as usize].n == 1 && net.platform_len(n) == 0;
        let (a, b) = (net.edge_a[i], net.edge_b[i]);
        let st = if bare(b) { a } else if bare(a) { b } else { return false };
        net.platform_len(st) > 0 && net.edge_len[i] <= net.platform_reach(st) + STATION_STUB_M
    }

    /// `delete_edge` for an edge with a station at an end that has track on both sides (T-1161):
    /// removing the edge would leave that station at a bare end, its platform running back from the
    /// node, so it would move half a platform. The edge is split just past the platform instead and
    /// only the rest removed. The ops with the node and edge ids they claim; None when no end is
    /// such a station or the edge is too short to split.
    fn station_trim_ops(&mut self, id: u32) -> Option<(Vec<Op>, Vec<u32>, Vec<u32>)> {
        let net = &self.w.net;
        let i = id as usize;
        let (a, b, len) = (net.edge_a[i], net.edge_b[i], net.edge_len[i]);
        if a == b {
            return None;
        }
        let keep = |n: u32| (net.platform_len(n) > 0 && net.node_ports[n as usize].n == 2).then(|| net.platform_reach(n) + STATION_TRIM_MARGIN_M);
        let (ka, kb) = (keep(a), keep(b));
        // split_plan keeps 5 m from either end of what it splits, plus a snap of 2 m
        if (ka.is_none() && kb.is_none()) || ka.unwrap_or(0.0) + kb.unwrap_or(0.0) + 7.0 > len {
            return None;
        }
        let lone = |n: u32| net.node_ports[n as usize].n == 1 && net.platform_len(n) == 0;
        let (lone_a, lone_b) = (lone(a), lone(b));
        let (n1, e1) = (self.w.net.alloc_node(), self.w.net.alloc_edge());
        Some(match (ka, kb) {
            (Some(sa), None) => {
                let mut ops = vec![Op::Split { edge: id, s: sa, node: n1, new_edge: e1 }, Op::DeleteEdge { id: e1 }];
                if lone_b { ops.push(Op::Node { id: b, data: None }); }
                (ops, vec![n1], vec![e1])
            }
            (None, Some(sb)) => {
                let mut ops = vec![Op::Split { edge: id, s: len - sb, node: n1, new_edge: e1 }, Op::DeleteEdge { id }];
                if lone_a { ops.push(Op::Node { id: a, data: None }); }
                (ops, vec![n1], vec![e1])
            }
            (Some(sa), Some(sb)) => {
                // the b end first, so the a end's chainage is the same on what is left
                let (n2, e2) = (self.w.net.alloc_node(), self.w.net.alloc_edge());
                let ops = vec![
                    Op::Split { edge: id, s: len - sb, node: n2, new_edge: e2 },
                    Op::Split { edge: id, s: sa, node: n1, new_edge: e1 },
                    Op::DeleteEdge { id: e1 },
                ];
                (ops, vec![n1, n2], vec![e1, e2])
            }
            (None, None) => unreachable!(),
        })
    }
}

/// T-4870: `delete_edge`'s first plan (`TrackApi::edge_plan`): the piece handed to `delete_parts`, trimmed past a
/// station (the ops and the node and edge ids they claim), or taken whole (the ops, the same without the track kept
/// under stations, and the ids that track claims).
enum EdgePlan {
    Parts,
    Trim(Vec<Op>, Vec<u32>, Vec<u32>),
    Whole(Vec<Op>, Vec<Op>, Vec<u32>, Vec<u32>),
}

/// T-1895: a removal is never refused for what the track it keeps or joins would be (a curve, a crossing): refused that
/// way, it goes without them; T-4037: last, without the cuts past anchors. `delete_parts`' passes, (trim, plain), in
/// order; a pick of parts never goes whole.
fn removal_passes(partial: bool) -> &'static [(bool, bool)] {
    if partial { &[(true, false), (true, true)] } else { &[(true, false), (true, true), (false, true)] }
}

/// T-4870: the stretches of the pieces `named` that `ops` delete, flat (piece, from, to), metres along the piece as
/// it is now: a split's two halves are followed back to the piece they were cut from, and the end a station keeps laid
/// back under it (`kept`: the deleted piece, whether at its a end, how long) stays out.
fn gone_spans(net: &Network, ops: &[Op], named: &[u32], kept: &[(u32, bool, f64)]) -> Vec<f64> {
    fn walk(ops: &[Op], at: &mut HashMap<u32, (u32, f64, f64)>, gone: &mut Vec<u32>) {
        for op in ops {
            match op {
                Op::Batch(v) => walk(v, at, gone),
                Op::Split { edge, s, new_edge, .. } => {
                    if let Some(&(e, a, b)) = at.get(edge) {
                        at.insert(*edge, (e, a, a + s));
                        at.insert(*new_edge, (e, a + s, b));
                    }
                }
                Op::DeleteEdge { id } => gone.push(*id),
                _ => {}
            }
        }
    }
    let mut at: HashMap<u32, (u32, f64, f64)> = named.iter().filter(|&&e| net.edge_ok(e)).map(|&e| (e, (e, 0.0, net.edge_len[e as usize]))).collect();
    let mut gone = vec![];
    walk(ops, &mut at, &mut gone);
    let mut out = vec![];
    for id in gone {
        let Some(&(e, mut a, mut b)) = at.get(&id) else { continue };
        for &(_, at_a, len) in kept.iter().filter(|k| k.0 == id) {
            if at_a { a += len } else { b -= len }
        }
        if b > a {
            out.extend([e as f64, a, b]);
        }
    }
    out
}
