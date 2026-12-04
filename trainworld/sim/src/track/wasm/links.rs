//! Station links, deleting, constructing and what removing track costs.

use super::*;
use crate::track::compile::{WAY_AB, WAY_BA};
use crate::track::net::{face_plan, face_planned, path_key, path_part, PlatformAt, StationData};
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
        self.delete_parts(&[id], &[], &[])
    }

    /// T-4870, T-5164: the track the delete tool's click would remove, for its ghost: flat (piece, from, to) triples
    /// in metres along each piece from its a end; empty when refused (`issue_kinds` says why).
    pub fn removal_spans(&mut self, edges: &[u32], parts: &[u32], stations: &[u32], _one: bool) -> Vec<f64> {
        self.issues.clear();
        let targets = match self.whole_remove_targets(edges, parts, stations) {
            Ok(t) => t,
            Err(i) => {
                self.refuse(i);
                return vec![];
            }
        };
        match self.plan_removal(&targets, stations, true, false) {
            Ok(plan) => {
                self.release(&plan.fresh.0, &plan.fresh.1);
                plan.spans
            }
            Err(i) => {
                self.refuse(i);
                vec![]
            }
        }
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

    fn construct_run_ops(&mut self, ops: Vec<Op>) -> u32 {
        if ops.is_empty() {
            return self.refuse(Issue::NothingToConstruct);
        }
        match self.construct_batch(ops) {
            Ok(op) => self.run_charged(op),
            Err(i) => self.refuse(i),
        }
    }

    /// The one edit Construct makes of `ops`, or the issue refusing it. T-5441: the blueprint quote trials this same
    /// edit, so it prices every op Construct adds here.
    pub(super) fn construct_batch(&mut self, mut ops: Vec<Op>) -> Result<Op, Issue> {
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
            ops = self.way_lines(ops, held, false, false).and_then(|p| self.plan_ops(p))?.0;
        }
        if !pass_st.is_empty() {
            if let Ok((inv, _, _)) = self.w.apply_and_derive(Op::Batch(ops.clone())) {
                let moved = self.w.outer_plat_ops(&pass_st, true);
                let _ = self.w.apply_and_derive(inv);
                ops.extend(moved);
            }
        }
        Ok(Op::Batch(ops))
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
        edges.extend(self.line_crossovers(line));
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
        self.run_plan(plan)
    }

    /// Make blueprint track `tracks` 2 (single made double, T-3296; or 3+ tracks reduced to 2, T-5009) or 1 (2+
    /// tracks made single, T-3321, T-5009), shape and level unchanged, by the rules of rebuilding built track
    /// (`rebuild_pieces`). Pieces that cannot (a one-way flyover leg or lane beside double track, T-5439: other one-way
    /// single track goes plain double; track `single_refusal` or a station's passing tracks keep wider;
    /// a reduction that would leave a line with no way), constructed track and pieces the track model refuses stay
    /// and are counted in `last_skipped`; pieces that have the count already are not. One undoable edit, free.
    /// Returns 1 when nothing changed. Either way the issues say why pieces stayed, if any did.
    pub fn set_edges_tracks(&mut self, ids: &[u32], tracks: u8) -> u32 {
        self.set_parts_tracks(ids, &[], tracks)
    }

    /// T-4518, T-5220: `set_edges_tracks` with parts of pieces picked between stations, as `set_parts_kind`.
    pub fn set_parts_tracks(&mut self, ids: &[u32], parts: &[u32], tracks: u8) -> u32 {
        if !(1..=crate::track::tracks::MAX_TRACKS as u8).contains(&tracks) {
            self.issues = vec![];
            return 1;
        }
        let plan = self.plan_pick(ids, parts, None, None, Some(tracks), false, &[]);
        self.run_plan(plan)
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
        self.run_plan(plan)
    }

    /// A blueprint plan applied as one undoable edit, free; the pieces it left out counted in `last_skipped`, and the
    /// ids it did not take given back (`release` skips live ones). 1 when nothing changed; either way with the plan's
    /// problems (T-5439: why pieces stayed, for the notice).
    fn run_plan(&mut self, plan: super::rebuild::Plan) -> u32 {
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
        if r == 0 {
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

    /// T-4627, T-5164: `delete_pieces` with parts of pieces picked between stations (`parts[k]` the part of `edges[k]`,
    /// `u32::MAX` or none the whole piece). Uses the unified per-track removal rule: tracks with a platform keep the
    /// platform plus 4 m; tracks without one go straight through; refuses only when nothing would be removed.
    pub fn delete_parts(&mut self, edges: &[u32], parts: &[u32], stations: &[u32]) -> u32 {
        let targets = match self.whole_remove_targets(edges, parts, stations) {
            Ok(t) => t,
            Err(i) => return self.refuse(i),
        };
        for &plain in &[false, true] {
            let plan = match self.plan_removal(&targets, stations, true, plain) {
                Ok(p) => p,
                Err(i) => return self.refuse(i),
            };
            let st = plan.stations;
            let r = self.run_answered(Op::Batch(plan.ops));
            if r == 0 {
                self.w.net.links.retain(|&[a, b]| st.binary_search(&a).is_err() && st.binary_search(&b).is_err());
                self.kept.note_extras();
                return 0;
            }
            self.release(&plan.fresh.0, &plan.fresh.1);
            if plain || st.is_empty() {
                return r;
            }
        }
        unreachable!()
    }

    /// What `delete_pieces` would do to lines (T-859, T-4984), tried and rolled back: per line that stops
    /// at a removed station, would be left broken (and was not), loses a waypoint, uses the removed track
    /// and reroutes, or needs a removed turnback crossover, four numbers: the line, 1 if it loses a stop,
    /// 1 if broken / 2 if reroutes / 3 if needs crossover / 0 else, and how many waypoints it loses.
    pub fn removal_lines(&mut self, edges: &[u32], stations: &[u32]) -> Vec<f64> {
        self.removal_parts_lines(edges, &[], stations)
    }

    /// T-4627: `removal_lines` for `delete_parts`.
    pub fn removal_parts_lines(&mut self, edges: &[u32], parts: &[u32], stations: &[u32]) -> Vec<f64> {
        let Ok(targets) = self.whole_remove_targets(edges, parts, stations) else { return vec![] };
        self.removal_lines_for(&targets, stations, true)
    }

    /// `removal_lines` for `delete_track_parts` (removing specific track slots).
    pub fn track_removal_lines(&mut self, edges: &[u32], slots: &[u8], parts: &[u32]) -> Vec<f64> {
        let Ok(targets) = self.track_remove_targets(edges, slots, parts) else { return vec![] };
        self.removal_lines_for(&targets, &[], false)
    }

    /// Construct what a line needs to run: its path's edges and its stops.
    pub fn construct_line(&mut self, line: u32) -> u32 {
        let Some((edges, stops, buses)) = self.line_parts(line) else { return self.refuse(Issue::NoSuchLine { line }) };
        self.construct_with_buses(&edges, &stops, &buses)
    }
}

impl TrackApi {
    /// Unified line-impact check for whole-piece, part-scoped, and single-track removals.
    fn removal_lines_for(&mut self, targets: &[RemoveTarget], stations: &[u32], allow_station_trim: bool) -> Vec<f64> {
        let plan = match self.plan_removal(targets, stations, allow_station_trim, false) {
            Ok(p) => p,
            Err(Issue::CrossoverInUse { .. }) => {
                // Report every line needing any targeted turnback crossover so the confirm dialog warns before Remove.
                let mut needed: Vec<u32> = vec![];
                for t in targets {
                    let n = self.w.net.edge_recs[t.edge as usize].n() as usize;
                    if t.slots.len() == n {
                        for l in self.crossover_lines_needing(t.edge) {
                            let parent = self.w.net.line_parent(l);
                            if !needed.contains(&parent) {
                                needed.push(parent);
                            }
                        }
                    }
                }
                return needed.into_iter().flat_map(|l| [l as f64, 0.0, 3.0, 0.0]).collect();
            }
            Err(_) => return vec![],
        };
        let st = plan.stations;
        let net = &self.w.net;
        let lines: Vec<u32> = (0..net.line_count() as u32).filter(|&l| net.line_ok(l)).collect();
        let was: Vec<bool> = lines.iter().map(|&l| net.line_broken[l as usize]).collect();
        let stopping: Vec<bool> = lines.iter().map(|&l| net.line_stops(l).iter().any(|s| st.binary_search(s).is_ok())).collect();
        let vias_before: Vec<usize> = lines.iter().map(|&l| net.line_vias(l).len()).collect();
        let hit_keys: Vec<(u32, Vec<u8>, Option<&[u32]>)> = targets
            .iter()
            .map(|t| {
                let recs = net.edge_recs[t.edge as usize].recs();
                let keys = t.slots.iter().filter_map(|&s| recs.get(s as usize).map(|r| r.key)).collect();
                (t.edge, keys, t.parts.as_deref())
            })
            .collect();
        let path_hits = |path: &[PathEntry]| {
            path.iter().any(|&p| {
                let e = path_edge(p);
                let k = path_key(p);
                let part = path_part(p);
                hit_keys.iter().any(|&(te, ref ks, parts)| te == e && ks.contains(&k) && parts.map_or(true, |ps| ps.contains(&part)))
            })
        };
        let uses_target: Vec<bool> = lines
            .iter()
            .map(|&l| {
                !net.is_bus(l)
                    && !net.is_ferry(l)
                    && (path_hits(net.line_path(l)) || net.back_run(l).is_some_and(|(_, back)| path_hits(&back)))
            })
            .collect();
        // T-4214: the broken flags are the net's (`Network::derive`): the services are left as they are, which on her Asia
        // save took 0.1-0.3 s before a station's delete was sent
        let tried = self.w.trial_light(Op::Batch(plan.ops), |w| {
            lines.iter().map(|&l| (w.net.line_broken[l as usize], w.net.line_vias(l).len())).collect::<Vec<_>>()
        });
        self.release(&plan.fresh.0, &plan.fresh.1);
        let Ok((_, after)) = tried else { return vec![] };
        let mut out = vec![];
        for (i, &l) in lines.iter().enumerate() {
            let lost_vias = vias_before[i].saturating_sub(after[i].1);
            let breaks = after[i].0 && !was[i];
            let reroutes = !stopping[i] && !breaks && lost_vias == 0 && !was[i] && !after[i].0 && uses_target[i];
            if stopping[i] || breaks || lost_vias > 0 || reroutes {
                let route_effect = if after[i].0 { 1.0 } else if reroutes { 2.0 } else { 0.0 };
                out.extend([l as f64, stopping[i] as u8 as f64, route_effect, lost_vias as f64]);
            }
        }
        out
    }
}

/// Track kept past a trimmed station's platform end (T-1161, T-5164): `split_plan` may snap a split up to
/// 2 m toward a piece boundary, and `check_station` wants 1 m clear of the platform.
pub(super) const STATION_TRIM_MARGIN_M: f64 = 4.0;
/// Minimum distance from a piece end or between two cuts: `SPLIT_ROOM` (5 m) + `split_plan`'s 2 m boundary snap.
const CUT_MARGIN_M: f64 = 7.0;

/// One piece targeted by the unified removal planner: its live edge id, the track slots to remove (sorted, deduped,
/// non-empty), and `parts` (`None` = whole piece, `Some(ks)` = only those part indices between anchor stations).
pub(super) struct RemoveTarget {
    pub edge: u32,
    pub slots: Vec<u8>,
    pub parts: Option<Vec<u32>>,
}

/// Result of `TrackApi::plan_removal`.
pub(super) struct RemovalPlan {
    pub ops: Vec<Op>,
    pub spans: Vec<f64>,
    pub fresh: (Vec<u32>, Vec<u32>),
    pub stations: Vec<u32>,
}

/// One sub-piece produced by partitioning a targeted piece at station stub cuts.
struct SubPiece {
    s0: f64,
    s1: f64,
    drop: Vec<u8>,
}

impl TrackApi {
    /// A passage's price between two stations, US$M (T-1281), paid at once when both are
    /// constructed; 0 when they cannot be joined.
    pub fn passage_cost(&self, a: u32, b: u32) -> f64 {
        let net = &self.w.net;
        if a == b || !net.is_station(a) || !net.is_station(b) { 0.0 } else { upgrades::passage_price(net.passage_m(a, b)) }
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

    /// Build `RemoveTarget`s for whole-piece/part removal (`delete_edge`, `delete_pieces`, `delete_parts`, `removal_spans`).
    pub(super) fn whole_remove_targets(&self, edges: &[u32], parts: &[u32], stations: &[u32]) -> Result<Vec<RemoveTarget>, Issue> {
        let net = &self.w.net;
        let mut targets: Vec<RemoveTarget> = vec![];
        for (k, &e) in edges.iter().enumerate() {
            if !net.edge_ok(e) {
                continue;
            }
            let p = parts.get(k).copied().unwrap_or(super::rebuild::WHOLE);
            let n_anc = net.anchors_by_record(e).len() as u32;
            match targets.iter_mut().find(|t| t.edge == e) {
                Some(t) => {
                    if p == super::rebuild::WHOLE {
                        t.parts = None;
                    } else if p <= n_anc {
                        if let Some(ks) = &mut t.parts {
                            if !ks.contains(&p) {
                                ks.push(p);
                            }
                        }
                    }
                }
                None => {
                    let n = net.edge_recs[e as usize].n();
                    let tp = if p == super::rebuild::WHOLE {
                        None
                    } else if p <= n_anc {
                        Some(vec![p])
                    } else {
                        Some(vec![])
                    };
                    targets.push(RemoveTarget { edge: e, slots: (0..n).collect(), parts: tp });
                }
            }
        }
        for t in &mut targets {
            if let Some(ks) = &mut t.parts {
                ks.sort_unstable();
                ks.dedup();
                let n_anc = net.anchors_by_record(t.edge).len() as u32;
                if ks.len() as u32 > n_anc {
                    t.parts = None;
                }
            }
        }
        targets.retain(|t| t.parts.as_ref().map_or(true, |ks| !ks.is_empty()));
        if targets.is_empty() && !stations.iter().any(|&n| net.station_data(n).is_some()) {
            return Err(Issue::NoSuchEdge { edge: edges.first().copied().unwrap_or(u32::MAX) });
        }
        Ok(targets)
    }

    /// Build `RemoveTarget`s for partial-track removal (`delete_track`, `delete_tracks`, `delete_track_parts`,
    /// `track_removal_spans`), validating slot bounds, non-duplicate `(edge, slot, part)`, and keeping at least one track.
    pub(super) fn track_remove_targets(&self, edges: &[u32], slots: &[u8], parts: &[u32]) -> Result<Vec<RemoveTarget>, Issue> {
        let net = &self.w.net;
        if edges.is_empty() || slots.is_empty() {
            return Err(Issue::NoSuchEdge { edge: edges.first().copied().unwrap_or(u32::MAX) });
        }
        let mut seen: Vec<(u32, u8, u32)> = vec![];
        let mut targets: Vec<RemoveTarget> = vec![];
        for (k, (&e, &slot)) in edges.iter().zip(slots.iter()).enumerate() {
            if !net.edge_ok(e) {
                return Err(Issue::NoSuchEdge { edge: e });
            }
            let n = net.edge_recs[e as usize].n();
            if n < 2 || slot >= n {
                return Err(Issue::Tracks { edge: e });
            }
            let p = parts.get(k).copied().unwrap_or(super::rebuild::WHOLE);
            if seen.contains(&(e, slot, p)) {
                return Err(Issue::Tracks { edge: e });
            }
            seen.push((e, slot, p));
            let n_anc = net.anchors_by_record(e).len() as u32;
            match targets.iter_mut().find(|t| t.edge == e) {
                Some(t) => {
                    if !t.slots.contains(&slot) {
                        t.slots.push(slot);
                    }
                    if p == super::rebuild::WHOLE {
                        t.parts = None;
                    } else if p <= n_anc {
                        if let Some(ks) = &mut t.parts {
                            if !ks.contains(&p) {
                                ks.push(p);
                            }
                        }
                    }
                }
                None => {
                    let tp = if p == super::rebuild::WHOLE {
                        None
                    } else if p <= n_anc {
                        Some(vec![p])
                    } else {
                        Some(vec![])
                    };
                    targets.push(RemoveTarget { edge: e, slots: vec![slot], parts: tp });
                }
            }
        }
        for t in &mut targets {
            t.slots.sort_unstable();
            let n = net.edge_recs[t.edge as usize].n() as usize;
            if t.slots.len() >= n {
                return Err(Issue::Tracks { edge: t.edge });
            }
            if let Some(ks) = &mut t.parts {
                ks.sort_unstable();
                ks.dedup();
                let n_anc = net.anchors_by_record(t.edge).len() as u32;
                if ks.len() as u32 > n_anc {
                    t.parts = None;
                }
            }
        }
        targets.retain(|t| t.parts.as_ref().map_or(true, |ks| !ks.is_empty()));
        if targets.is_empty() {
            return Err(Issue::NoSuchEdge { edge: edges[0] });
        }
        Ok(targets)
    }

    /// T-5164: one unified per-track removal planner for all track and piece removals.
    ///
    /// For each targeted piece and each requested track slot `s`:
    /// - A track with a platform keeps the platform plus `STATION_TRIM_MARGIN_M` (4 m) as a stub.
    /// - A track without a platform goes straight through (matching cross-node count when a staying `by_track`
    ///   node station sits at an end).
    /// - Same rule for node stations and mid-piece (anchor) stations, and for one track or all tracks.
    /// - Refuses with `StationTrack` only when nothing would be removed.
    pub(super) fn plan_removal(&mut self, targets: &[RemoveTarget], stations: &[u32], break_ok: bool, plain: bool) -> Result<RemovalPlan, Issue> {
        let net = &self.w.net;
        let mut st: Vec<u32> = stations.iter().copied().filter(|&n| net.station_data(n).is_some()).collect();
        st.sort_unstable();
        st.dedup();
        if targets.is_empty() && st.is_empty() {
            return Err(Issue::NoSuchEdge { edge: u32::MAX });
        }
        if st.is_empty() {
            for t in targets {
                let n = net.edge_recs[t.edge as usize].n() as usize;
                if t.slots.len() == n {
                    if let Some(line) = self.crossover_line_needing(t.edge) {
                        return Err(Issue::CrossoverInUse { line });
                    }
                }
            }
        }

        // Step 1: per-target forbidden cut zones and initial per-slot keep intervals.
        let mut no_cuts: Vec<Vec<(f64, f64)>> = Vec::with_capacity(targets.len());
        let mut keeps: Vec<Vec<Vec<(f64, f64)>>> = Vec::with_capacity(targets.len());
        for t in targets {
            let e = t.edge;
            let len = net.edge_len[e as usize];
            let anchors = net.anchors_by_record(e);
            let req = requested_intervals(net, e, len, &anchors, t.parts.as_deref());
            let base_keep = complement_intervals(&req, len);

            // T-5232: staying anchor stations are scoped per slot (`check_anchor` continues 1-to-1 across cuts on other
            // tracks), so only staying node stations are piece-wide forbidden cut zones.
            let mut nc: Vec<(f64, f64)> = vec![];
            for w in 0..2u32 {
                let m = net.end_node(e, w);
                if is_staying_node_station(net, m, &st) {
                    nc.push(node_station_span(net, m, len, w));
                }
            }
            normalize_intervals(&mut nc, len);

            let mut slot_keeps = Vec::with_capacity(t.slots.len());
            for &slot in &t.slots {
                let mut k = base_keep.clone();
                for w in 0..2u32 {
                    let m = net.end_node(e, w);
                    if is_staying_node_station(net, m, &st) && node_station_has_slot(net, m, e, w, slot) {
                        k.push(node_station_span(net, m, len, w));
                    }
                }
                for &(m, mid) in &anchors {
                    if st.binary_search(&m).is_err() && anchor_has_slot(net, m, e, slot) {
                        k.push(anchor_station_span(net, m, mid, len));
                    }
                }
                normalize_against(&mut k, &nc, len);
                slot_keeps.push(k);
            }
            no_cuts.push(nc);
            keeps.push(slot_keeps);
        }

        // Step 2: fixed-point check for staying `by_track` 2-port node stations (`validate.rs` requires equal track
        // counts across a `by_track` node station). A bare slot drops at the node only if the opposite piece also
        // drops the matching axis-slot at that node; otherwise keep the 4 m stub on this piece.
        loop {
            let mut changed = false;
            for (ti, t) in targets.iter().enumerate() {
                let e = t.edge;
                let len = net.edge_len[e as usize];
                let n = net.edge_recs[e as usize].recs().len();
                for w in 0..2u32 {
                    let m = net.end_node(e, w);
                    if !is_staying_node_station(net, m, &st) || !net.by_track(m) {
                        continue;
                    }
                    let p = &net.node_ports[m as usize];
                    if p.n != 2 {
                        continue;
                    }
                    let Some(k_me) = p.find(e, w) else { continue };
                    let k_other = 1 - k_me;
                    let (e_other, w_other) = (p.end[k_other] >> 1, p.end[k_other] & 1);
                    let n_other = net.edge_recs[e_other as usize].recs().len();
                    let as_is_me = (p.side[k_me] == 1) == (w == 0);
                    let as_is_other = (p.side[k_other] == 1) == (w_other == 0);
                    for (si, &slot) in t.slots.iter().enumerate() {
                        if kept_at_end(&keeps[ti][si], len, w) {
                            continue;
                        }
                        let axis_s = if as_is_me { slot } else { (n - 1) as u8 - slot };
                        let slot_other = if as_is_other { axis_s } else { (n_other - 1) as u8 - axis_s };
                        let peer_drops = targets.iter().enumerate().find(|(_, x)| x.edge == e_other).is_some_and(|(tj, x)| {
                            x.slots.iter().position(|&s| s == slot_other).is_some_and(|sj| {
                                !kept_at_end(&keeps[tj][sj], net.edge_len[e_other as usize], w_other)
                            })
                        });
                        if !peer_drops {
                            keeps[ti][si].push(node_station_span(net, m, len, w));
                            normalize_against(&mut keeps[ti][si], &no_cuts[ti], len);
                            changed = true;
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }

        // Step 3: partition each target piece into sub-pieces with exact `drop` slot lists and valid split points.
        let mut sub_plans: Vec<Vec<SubPiece>> = Vec::with_capacity(targets.len());
        let mut any_change = false;
        for (ti, t) in targets.iter().enumerate() {
            let e = t.edge;
            let len = net.edge_len[e as usize];
            let rems: Vec<Vec<(f64, f64)>> = keeps[ti].iter().map(|k| complement_intervals(k, len)).collect();
            let mut cuts: Vec<f64> = rems.iter().flat_map(|r| r.iter().flat_map(|&(a, b)| [a, b])).filter(|&s| s > 1e-6 && s < len - 1e-6).collect();
            cuts.sort_by(f64::total_cmp);
            cuts.dedup_by(|a, b| (*a - *b).abs() < 1e-6);
            // Snap/shift any cut that falls on a ramp right past a platform slightly closer to the platform (staying >= 1.5 m clear)
            let mut valid_cuts: Vec<f64> = vec![];
            for c in cuts {
                if let Some(&prev) = valid_cuts.last() {
                    if c - prev < CUT_MARGIN_M {
                        continue;
                    }
                }
                if c < CUT_MARGIN_M || c > len - CUT_MARGIN_M {
                    continue;
                }
                let picked = adjust_cut(net, e, c, &no_cuts[ti]);
                if let Some(s) = picked {
                    valid_cuts.push(s);
                }
            }
            let mut bounds = Vec::with_capacity(valid_cuts.len() + 2);
            bounds.push(0.0);
            bounds.extend(&valid_cuts);
            bounds.push(len);
            let mut subs: Vec<SubPiece> = vec![];
            for w in bounds.windows(2) {
                let mid = (w[0] + w[1]) / 2.0;
                let mut drop: Vec<u8> = vec![];
                for (si, &slot) in t.slots.iter().enumerate() {
                    if rems[si].iter().any(|&(a, b)| mid > a && mid < b) {
                        drop.push(slot);
                    }
                }
                if let Some(last) = subs.last_mut() {
                    if last.drop == drop {
                        last.s1 = w[1];
                        continue;
                    }
                }
                if !drop.is_empty() {
                    any_change = true;
                }
                subs.push(SubPiece { s0: w[0], s1: w[1], drop });
            }
            sub_plans.push(subs);
        }

        if !any_change && st.is_empty() {
            return Err(Issue::StationTrack { edge: targets[0].edge });
        }

        // Step 4: compute ghost spans on original pieces and emit splits.
        let mut spans: Vec<f64> = vec![];
        let mut splits: Vec<Op> = vec![];
        let (mut nn, mut ne) = (vec![], vec![]);
        // Per target: list of `(sub_edge_id, drop, orig_n)` and `(split_node, left_id, right_id)` for surviving joins.
        let mut sub_ids_all: Vec<Vec<(u32, Vec<u8>, usize)>> = Vec::with_capacity(targets.len());
        let mut split_conns: Vec<(u32, u32, u32)> = vec![];

        for (ti, t) in targets.iter().enumerate() {
            let e = t.edge;
            let n = self.w.net.edge_recs[e as usize].n() as usize;
            let subs = &sub_plans[ti];
            let full_any = subs.iter().any(|sp| sp.drop.len() == n);
            let want_all = t.slots.len() == n && full_any;
            for sp in subs {
                let show = if want_all { sp.drop.len() == n } else { !sp.drop.is_empty() };
                if show {
                    if spans.len() >= 3 && spans[spans.len() - 3] == e as f64 && (spans[spans.len() - 1] - sp.s0).abs() < 1e-6 {
                        let last = spans.len() - 1;
                        spans[last] = sp.s1;
                    } else {
                        spans.extend([e as f64, sp.s0, sp.s1]);
                    }
                }
            }
            let k = subs.len();
            let mut ids = vec![e; k];
            let mut cut_nodes = vec![0u32; k.saturating_sub(1)];
            // Split from far end so every cut chainage stays on `e`
            for i in (1..k).rev() {
                let (node, new_edge) = (self.w.net.alloc_node(), self.w.net.alloc_edge());
                nn.push(node);
                ne.push(new_edge);
                splits.push(Op::Split { edge: e, s: subs[i].s0, node, new_edge });
                ids[i] = new_edge;
                cut_nodes[i - 1] = node;
            }
            for i in 0..k.saturating_sub(1) {
                if subs[i].drop.len() < n && subs[i + 1].drop.len() < n && subs[i].drop != subs[i + 1].drop {
                    split_conns.push((cut_nodes[i], ids[i], ids[i + 1]));
                }
            }
            sub_ids_all.push(ids.into_iter().zip(subs.iter()).map(|(id, sp)| (id, sp.drop.clone(), n)).collect());
        }

        // Step 5: sketch splits so all post-split ops see live sub-pieces and updated line paths.
        let split_inv = if splits.is_empty() {
            None
        } else {
            match self.w.sketch(Op::Batch(splits.clone()), false) {
                Ok(inv) => Some(inv),
                Err(mut v) => {
                    self.release(&nn, &ne);
                    return Err(v.swap_remove(0));
                }
            }
        };

        let built = self.post_split_removal_ops(&sub_ids_all, &split_conns, &st, break_ok, plain);
        if let Some(inv) = split_inv {
            self.w.unsketch(inv);
        }
        match built {
            Ok(post_ops) => {
                let ops = if splits.is_empty() { post_ops } else { [splits, post_ops].concat() };
                Ok(RemovalPlan { ops, spans, fresh: (nn, ne), stations: st })
            }
            Err(i) => {
                self.release(&nn, &ne);
                Err(i)
            }
        }
    }

    /// Build all ops after `splits` are sketched: whole sub-piece deletions, partial-track reductions,
    /// split-node `Op::Conns` pairing surviving tracks by key, station/node cleanup, line reroutes, and joins.
    fn post_split_removal_ops(&mut self, sub_ids_all: &[Vec<(u32, Vec<u8>, usize)>], split_conns: &[(u32, u32, u32)], st: &[u32], break_ok: bool, plain: bool) -> Result<Vec<Op>, Issue> {
        let mut gone: Vec<u32> = vec![];
        let mut reduced: Vec<(u32, Vec<u8>)> = vec![];
        for list in sub_ids_all {
            for (id, drop, n) in list {
                if drop.is_empty() {
                    continue;
                }
                if drop.len() == *n {
                    gone.push(*id);
                } else {
                    reduced.push((*id, drop.clone()));
                }
            }
        }
        gone.sort_unstable();
        gone.dedup();

        let mut ops: Vec<Op> = gone.iter().map(|&id| Op::DeleteEdge { id }).collect();
        ops.extend(self.unlink_ops(&gone));

        // Partial-track reductions (`0 < drop < n`) and split-node explicit `Conns`
        let net = &self.w.net;
        let rh = net.right_hand;
        let mut edge_edits: Vec<(u32, EdgeData)> = vec![];
        let mut singled_ends: Vec<u32> = vec![];
        let mut kept_multi: Vec<(u32, Vec<u8>)> = vec![];
        let mut reduced_edges: Vec<u32> = vec![];
        for (edge, drop) in &reduced {
            let mut d = net.edge_data(*edge).ok_or(Issue::NoSuchEdge { edge: *edge })?;
            let n = d.tracks.n() as usize;
            if n - drop.len() == 1 {
                let other = (0..n).find(|&s| !drop.contains(&(s as u8))).unwrap_or(0);
                let key = d.tracks.recs()[other].key;
                let way = match net.slot_ways(*edge)[other] {
                    WAY_AB => 1,
                    WAY_BA => 2,
                    _ => 3,
                };
                d.tracks = d.tracks.keep_one(key, way).ok_or(Issue::Tracks { edge: *edge })?;
                super::oneway::set_way(net, *edge, &mut d, way);
                singled_ends.extend([d.a, d.b]);
            } else {
                d.tracks = d.tracks.without(drop, rh);
                kept_multi.push((*edge, drop.clone()));
            }
            edge_edits.push((*edge, d));
            reduced_edges.push(*edge);
        }

        // At every split node where track count changes across the cut, pair only surviving tracks by key so the
        // dropped stub track is a true loose end (`is_loose_end`) and continuing tracks stay 1-to-1 (`track_on`).
        let mut next_end = net.next_end;
        let mut conn_ops: Vec<Op> = vec![];
        for &(node, left_e, right_e) in split_conns {
            for &pe in &[left_e, right_e] {
                if !edge_edits.iter().any(|x| x.0 == pe) {
                    if let Some(d) = net.edge_data(pe) {
                        edge_edits.push((pe, d));
                    }
                }
            }
            let li = edge_edits.iter().position(|x| x.0 == left_e);
            let ri = edge_edits.iter().position(|x| x.0 == right_e);
            let (Some(li), Some(ri)) = (li, ri) else { continue };
            let mut left_ids: Vec<(u8, u32)> = vec![];
            for r in edge_edits[li].1.tracks.recs_mut() {
                if r.end[1] == 0 {
                    r.end[1] = next_end;
                    next_end += 1;
                }
                left_ids.push((r.key, r.end[1]));
            }
            let mut right_ids: Vec<(u8, u32)> = vec![];
            for r in edge_edits[ri].1.tracks.recs_mut() {
                if r.end[0] == 0 {
                    r.end[0] = next_end;
                    next_end += 1;
                }
                right_ids.push((r.key, r.end[0]));
            }
            let mut conns: Vec<(u32, u32)> = vec![];
            for &(lk, lid) in &left_ids {
                if let Some(&(_, rid)) = right_ids.iter().find(|&&(rk, _)| rk == lk) {
                    conns.push((lid.min(rid), lid.max(rid)));
                }
            }
            conns.sort_unstable();
            conns.dedup();
            conn_ops.push(Op::Conns { node, conns });
        }

        ops.extend(edge_edits.into_iter().map(|(id, d)| Op::Edge { id, data: Some(d) }));
        ops.extend(conn_ops);

        // Node stations where a bare track went straight through: relay to axis if singled, or shift surviving slots down.
        super::oneway::axis_relay_ops(net, singled_ends.clone(), &mut ops);
        let shifts = shift_slot_stations(net, &kept_multi, &singled_ends, st, &mut ops);

        // Bare nodes left with no edges and no staying station go too.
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

        // Lines stopping at (or picking / returning through) a removed station: reroute on the remaining track
        // (never adding reversals, T-797), dropping removed picks/return stops cleanly (T-5249).
        let users: Vec<_> = (0..net.line_count() as u32)
            .filter(|&l| {
                net.line_ok(l)
                    && !net.is_share(l)
                    && (net.line_stops(l).iter().any(|s| st.binary_search(s).is_ok())
                        || net.line_picks(l).iter().any(|x| st.binary_search(&x.0).is_ok() || st.binary_search(&x.1).is_ok())
                        || net.line_exact_stops(l).iter().any(|r| r.iter().any(|s| st.binary_search(&s.node).is_ok()))
                        || net.line_back.get(l as usize).and_then(|b| b.as_ref()).is_some_and(|b| b.stops.iter().any(|s| st.binary_search(s).is_ok())))
            })
            .filter_map(|l| {
                net.line_data(l)
                    .filter(|d| d.ferry.is_none() && d.bus.is_none())
                    .map(|d| (l, net.turn_count(&d.stops, &d.path), net.exact_asymmetric(l), net.line_back.get(l as usize).and_then(|b| b.as_ref()).cloned(), d))
            })
            .collect();
        if !users.is_empty() {
            let inv = self.w.sketch(Op::Batch(ops.clone()), false).ok();
            for (l, turns, was_asym, had_back, mut d) in users {
                let net = &self.w.net;
                let orig_d = d.clone();
                if d.exact && (!d.exact_stops[0].is_empty() || !d.exact_stops[1].is_empty()) {
                    let was_closed = crate::track::net::exact_closed(&d.exact_stops[0]);
                    for run in &mut d.exact_stops {
                        run.retain(|es| st.binary_search(&es.node).is_err());
                        run.dedup();
                    }
                    crate::track::net::reclose_exact_loop(&mut d.exact_stops[0], was_closed);
                    d.stops = d.exact_stops[0].iter().map(|s| s.node).collect();
                    d.picks.retain(|x| st.binary_search(&x.0).is_err() && st.binary_search(&x.1).is_err());
                    d.ones.retain(|x| st.binary_search(&x.0).is_err());
                    d.plats.retain(|x| st.binary_search(&x.0).is_err());
                    d.only.retain(|x| st.binary_search(&x.0).is_err());
                    let back_nodes: Vec<u32> = d.exact_stops[1].iter().map(|s| s.node).collect();
                    let tram = net.stops_tram(&d.stops) || net.stops_tram(&back_nodes) || net.path_tram(&d.path);
                    let rules = d.rules(net.rule_line(l));
                    let fwd = (d.exact_stops[0].len() >= 2)
                        .then(|| net.route_exact_hops(&d.exact_stops[0], rules.for_run(0), tram, crate::track::net::Arrived::None).ok())
                        .flatten()
                        .filter(|p| net.turn_count(&d.stops, p) <= turns);
                    let back = (d.exact_stops[1].len() >= 2)
                        .then(|| {
                            net.route_exact_hops(&d.exact_stops[1], rules.for_run(1), tram, crate::track::net::Arrived::None)
                                .ok()
                                .map(|bp| crate::track::net::RoutedBack { stops: back_nodes.clone(), path: bp })
                        })
                        .flatten();
                    match fwd {
                        Some(fp) => {
                            net.fill_first_exact_stop(&mut d.exact_stops[0], &fp);
                            d.path = fp;
                        }
                        None if d.path.iter().any(|&p| !net.edge_ok(crate::track::net::path_edge(p))) || net.route_runs(l, &d.stops, &d.path) => {}
                        None => d.path = vec![],
                    }
                    if d != orig_d {
                        ops.push(Op::Line { id: l, data: Some(d) });
                    }
                    if had_back.is_some() || back.is_some() {
                        ops.push(Op::Back { id: l, back });
                    }
                    continue;
                }
                let had_stop = d.stops.iter().any(|s| st.binary_search(s).is_ok());
                d.picks.retain(|x| st.binary_search(&x.0).is_err() && st.binary_search(&x.1).is_err());
                d.ones.retain(|x| st.binary_search(&x.0).is_err());
                d.plats.retain(|x| st.binary_search(&x.0).is_err());
                d.only.retain(|x| st.binary_search(&x.0).is_err());
                if had_stop {
                    let old_stops = d.stops.clone();
                    let mut kept: Vec<u32> = d.stops.iter().copied().filter(|s| st.binary_search(s).is_err()).collect();
                    kept.dedup();
                    let mut again = kept.clone();
                    if closed(&d.stops) && again.len() >= 2 && again[0] != again[again.len() - 1] {
                        again.push(again[0]);
                    }
                    super::lines::drop_promoted_end_ones(&old_stops, &again, &mut d.ones);
                    let rerouted = super::lines::edited_stops(net, &again, d.keeps_order(), d.rules(net.rule_line(l)))
                        .filter(|(s, p)| net.turn_count(s, p) <= turns && net.route_runs(l, s, p));
                    match rerouted {
                        Some((s, p)) => (d.stops, d.path) = (s, p),
                        None if d.path.iter().any(|&p| !net.edge_ok(crate::track::net::path_edge(p))) || net.route_runs(l, &kept, &d.path) => d.stops = kept,
                        None => {
                            d.stops = kept;
                            d.path = vec![];
                        }
                    }
                }
                if d != orig_d {
                    ops.push(Op::Line { id: l, data: Some(d.clone()) });
                }
                if let Some(b) = had_back {
                    if b.stops.iter().any(|s| st.binary_search(s).is_ok()) {
                        if was_asym {
                            let mut b_kept: Vec<u32> = b.stops.iter().copied().filter(|s| st.binary_search(s).is_err()).collect();
                            b_kept.dedup();
                            let tram = net.stops_tram(&d.stops) || net.stops_tram(&b_kept) || net.path_tram(&d.path);
                            let next_back = (b_kept.len() >= 2)
                                .then(|| net.route_hops_t(&b_kept, d.rules(net.rule_line(l)).for_run(1), tram).ok().map(|bp| crate::track::net::RoutedBack { stops: b_kept, path: bp }))
                                .flatten();
                            ops.push(Op::Back { id: l, back: next_back });
                        } else {
                            ops.push(Op::Back { id: l, back: None });
                        }
                    }
                }
            }
            if let Some(inv) = inv {
                self.w.unsketch(inv);
            }
        }

        // Removed anchors on surviving pieces uncut line paths.
        let net = &self.w.net;
        let mut cuts: Vec<(u32, u32)> = st.iter().filter_map(|&n| net.cut_at(n)).filter(|c| gone.binary_search(&c.0).is_err()).collect();
        cuts.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(b.1.cmp(&a.1)));
        for l in (0..net.line_count() as u32).filter(|&l| !cuts.is_empty() && net.line_ok(l) && !net.is_share(l)) {
            let i = ops.iter().rposition(|o| matches!(o, Op::Line { id, data: Some(_) } if *id == l));
            let Some(mut d) = (match i.map(|i| &ops[i]) {
                Some(Op::Line { data, .. }) => data.clone(),
                _ => net.line_data(l),
            }) else { continue };
            let path = cuts.iter().fold(d.path.clone(), |p, &(e, k)| net.uncut_path(&p, e, k));
            let fwd_changed = path != d.path;
            let back = net.line_back.get(l as usize).and_then(|b| b.as_ref());
            let keep_back = back.filter(|b| {
                !b.stops.iter().any(|s| st.binary_search(s).is_ok()) && (d.stops == net.line_stops(l) || net.exact_asymmetric(l))
            });
            let mut restore_plats = None;
            if fwd_changed {
                d.path = path;
                if d.exact && keep_back.is_some() && d.plats.iter().any(|p| !d.stops.contains(&p.0)) {
                    restore_plats = Some(d.clone());
                }
                let op = Op::Line { id: l, data: Some(d) };
                match i {
                    Some(i) => ops[i] = op,
                    None => ops.push(op),
                }
            }
            if let Some(b) = keep_back {
                let bpath = cuts.iter().fold(b.path.clone(), |p, &(e, k)| net.uncut_path(&p, e, k));
                if bpath != b.path || fwd_changed {
                    ops.push(Op::Back { id: l, back: Some(crate::track::net::RoutedBack { stops: b.stops.clone(), path: bpath }) });
                }
            }
            if let Some(d) = restore_plats {
                ops.push(Op::Line { id: l, data: Some(d) });
            }
        }
        ops.extend(st.iter().map(|&node| Op::Station { node, data: None }));
        ops.extend(tail);

        // Reroute lines affected by partial-track reductions (refusing `OneWayNoWay` only when `!break_ok`).
        if !reduced_edges.is_empty() {
            let wp = self.way_lines(ops, reduced_edges, false, false)?;
            ops = if break_ok {
                let (op, rows, _) = wp;
                let mut out = vec![op];
                for (l, path) in rows {
                    if let Some(path) = path {
                        let set = crate::track::world::last_line_mut(&mut out, l).and_then(|d| d.clone());
                        if let Some(mut ld) = set.or_else(|| self.w.net.line_data(l)) {
                            if ld.path != path {
                                ld.path = path;
                                out.push(Op::Line { id: l, data: Some(ld) });
                            }
                        }
                    }
                }
                out
            } else {
                self.plan_ops(wp)?.0
            };
            if !shifts.is_empty() {
                if !break_ok {
                    let net = &self.w.net;
                    for l in 0..net.line_count() as u32 {
                        if !net.line_ok(l) || !net.line_exact[l as usize] || net.line_broken[l as usize] {
                            continue;
                        }
                        for &(m, _, place) in net.line_plats(l) {
                            if shifts.iter().any(|x| x.0 == m && x.1.contains(&place)) {
                                return Err(Issue::ExactStopInUse { line: l, node: m });
                            }
                        }
                    }
                }
                crate::track::world::plats_renamed(&self.w.net, &mut ops, |m, side, place| match shifts.iter().find(|x| x.0 == m) {
                    Some((_, went)) if went.contains(&place) => (2, place),
                    Some((_, went)) => (side, place - went.iter().filter(|&&r| r < place).count() as u8),
                    None => (side, place),
                });
            }
        }

        if !plain && !st.is_empty() {
            let joins = self.station_joins(&ops, st);
            ops.extend(joins);
        }
        Ok(ops)
    }
}

fn is_staying_node_station(net: &Network, m: u32, removed: &[u32]) -> bool {
    net.node_ok(m) && net.platform_len(m) > 0 && net.anchor_of(m).is_none() && removed.binary_search(&m).is_err()
}

fn node_station_span(net: &Network, m: u32, len: f64, which: u32) -> (f64, f64) {
    let keep = (net.platform_reach(m) + STATION_TRIM_MARGIN_M).min(len);
    if which == 0 { (0.0, keep) } else { ((len - keep).max(0.0), len) }
}

fn anchor_station_span(net: &Network, m: u32, mid: f64, len: f64) -> (f64, f64) {
    let r = net.platform_len(m) as f64 / 2.0 + STATION_TRIM_MARGIN_M;
    ((mid - r).max(0.0), (mid + r).min(len))
}

fn anchor_has_slot(net: &Network, m: u32, e: u32, slot: u8) -> bool {
    let Some(key) = net.edge_recs.get(e as usize).and_then(|t| t.recs().get(slot as usize)).map(|r| r.key) else {
        return false;
    };
    net.node_platforms(m).any(|(_, p)| matches!(p.at(), Some(PlatformAt::On { piece, key: k, .. }) if piece == e && k == key))
}

fn node_station_has_slot(net: &Network, m: u32, e: u32, which: u32, slot: u8) -> bool {
    let n = net.edge_recs[e as usize].recs().len();
    if (slot as usize) >= n {
        return false;
    }
    let p = &net.node_ports[m as usize];
    let Some(k) = p.find(e, which) else { return true };
    if net.by_track(m) {
        let as_is = (p.side[k] == 1) == (which == 0);
        let axis_s = if as_is { slot } else { (n - 1) as u8 - slot };
        return net.node_platforms(m).any(|(_, q)| matches!(q.at(), Some(PlatformAt::Slot(s)) if s == axis_s));
    }
    let one = net.station_one(m);
    if one == 0 || n == 1 {
        return true;
    }
    let named = if (one == 1) == net.axis_along_heading(m) { 0 } else { 1 };
    let want = if p.side[k] == named {
        if which == 0 { WAY_BA } else { WAY_AB }
    } else if which == 0 {
        WAY_AB
    } else {
        WAY_BA
    };
    let ways = net.slot_ways(e);
    let matches = |s: usize| ways.get(s).is_some_and(|&w| w & want != 0);
    if matches(slot as usize) { true } else { !(0..n).any(matches) }
}

fn requested_intervals(net: &Network, _e: u32, len: f64, anchors: &[(u32, f64)], parts: Option<&[u32]>) -> Vec<(f64, f64)> {
    let Some(ks) = parts else { return vec![(0.0, len)] };
    let n = anchors.len() as u32;
    let mut out = vec![];
    for run in ks.chunk_by(|a, b| *b == *a + 1) {
        let (k0, k1) = (run[0], run[run.len() - 1]);
        let a = if k0 == 0 {
            0.0
        } else {
            let (m, mid) = anchors[k0 as usize - 1];
            (mid + net.platform_len(m) as f64 / 2.0 + STATION_TRIM_MARGIN_M).min(len)
        };
        let b = if k1 >= n {
            len
        } else {
            let (m, mid) = anchors[k1 as usize];
            (mid - net.platform_len(m) as f64 / 2.0 - STATION_TRIM_MARGIN_M).max(0.0)
        };
        if a < b {
            out.push((a, b));
        }
    }
    out
}

fn complement_intervals(intervals: &[(f64, f64)], len: f64) -> Vec<(f64, f64)> {
    let mut out = vec![];
    let mut cur = 0.0;
    for &(a, b) in intervals {
        if a > cur + 1e-6 {
            out.push((cur, a));
        }
        cur = cur.max(b);
    }
    if cur < len - 1e-6 {
        out.push((cur, len));
    }
    out
}

fn normalize_intervals(v: &mut Vec<(f64, f64)>, len: f64) {
    v.retain(|&(a, b)| b > a + 1e-6);
    for (a, b) in v.iter_mut() {
        *a = a.clamp(0.0, len);
        *b = b.clamp(0.0, len);
        if *a < CUT_MARGIN_M {
            *a = 0.0;
        }
        if *b > len - CUT_MARGIN_M {
            *b = len;
        }
    }
    v.sort_by(|x, y| x.0.total_cmp(&y.0));
    let mut merged: Vec<(f64, f64)> = vec![];
    for (a, b) in v.drain(..) {
        match merged.last_mut() {
            Some(last) if a <= last.1 + CUT_MARGIN_M => last.1 = last.1.max(b),
            _ => merged.push((a, b)),
        }
    }
    *v = merged;
}

fn normalize_against(keep: &mut Vec<(f64, f64)>, no_cut: &[(f64, f64)], len: f64) {
    normalize_intervals(keep, len);
    loop {
        let mut expanded = false;
        let mut add = vec![];
        for &(a, b) in keep.iter() {
            for &x in &[a, b] {
                if x <= 1e-6 || x >= len - 1e-6 {
                    continue;
                }
                for &(na, nb) in no_cut {
                    if x > na + 1e-6 && x < nb - 1e-6 {
                        add.push((na, nb));
                        expanded = true;
                    }
                }
            }
        }
        if !expanded {
            break;
        }
        keep.extend(add);
        normalize_intervals(keep, len);
    }
}

fn kept_at_end(keep: &[(f64, f64)], len: f64, which: u32) -> bool {
    if which == 0 {
        keep.first().is_some_and(|&(a, _)| a <= 1e-6)
    } else {
        keep.last().is_some_and(|&(_, b)| b >= len - 1e-6)
    }
}

fn adjust_cut(net: &Network, e: u32, s: f64, no_cut: &[(f64, f64)]) -> Option<f64> {
    if net.split_plan(e, s).is_ok() {
        return Some(s);
    }
    // If a ramp begins just past the 4 m stub, try pulling up to 2.5 m toward the platform while staying > 1 m clear.
    for delta in [1.0, 2.0, 2.5] {
        for cand in [s - delta, s + delta] {
            if cand < 5.0 || cand > net.edge_len[e as usize] - 5.0 {
                continue;
            }
            if no_cut.iter().any(|&(na, nb)| cand > na + 2.5 && cand < nb - 2.5) {
                continue;
            }
            if net.split_plan(e, cand).is_ok() {
                return Some(cand);
            }
        }
    }
    Some(s)
}

/// Shift surviving `PlatformAt::Slot` indices down at a `by_track` node station when bare tracks (without platforms)
/// were removed straight through it. Never deletes a platform.
fn shift_slot_stations(net: &Network, kept: &[(u32, Vec<u8>)], single: &[u32], removed_st: &[u32], ops: &mut Vec<Op>) -> Vec<(u32, Vec<u8>)> {
    let mut nodes: Vec<u32> = kept.iter().filter_map(|(e, _)| net.edge_data(*e).map(|d| [d.a, d.b])).flatten().collect();
    nodes.sort_unstable();
    nodes.dedup();
    let mut shifts = vec![];
    for m in nodes.into_iter().filter(|m| !single.contains(m) && removed_st.binary_search(m).is_err() && net.platform_len(*m) > 0 && net.by_track(*m) && net.anchor_of(*m).is_none()) {
        let Some(sd) = net.station_data(m) else { continue };
        let p = &net.node_ports[m as usize];
        let Some(k) = (0..p.n as usize).find(|&k| kept.iter().any(|x| x.0 == p.end[k] >> 1)) else { continue };
        let Some((edge, gone)) = kept.iter().find(|x| x.0 == p.end[k] >> 1).map(|x| (x.0, &x.1)) else { continue };
        let n = net.edge_recs[edge as usize].recs().len();
        let as_is = (p.side[k] == 1) == (p.end[k] & 1 == 0);
        let mut went: Vec<u8> = gone.iter().map(|&s| if as_is { s } else { (n - 1) as u8 - s }).collect();
        went.sort_unstable();
        let moved = |s: u8| s - went.iter().filter(|&&r| r < s).count() as u8;
        let was = sd.at.clone();
        let mut at = was.clone();
        at.slots_moved(moved);
        if at != was {
            ops.push(Op::Station { node: m, data: Some(StationData { at, ..sd }) });
        }
        shifts.push((m, went));
    }
    shifts
}
