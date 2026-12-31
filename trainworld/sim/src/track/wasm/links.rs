//! Station links, deleting, constructing and what removing track costs.

use super::*;
use super::move_draw::Drawing;
use crate::track::compile::{WAY_AB, WAY_BA};
use crate::track::net::{face_blueprint, face_plan, face_planned, MovePlan, PlatformAt, View};
use crate::track::stubturn::Passed;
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
        self.note_model_change(kept::ModelChange::Extras);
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
        self.note_model_change(kept::ModelChange::Extras);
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
                let p = &net.ports_at(net.end_node(g, which));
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
            self.commit(op, EditMode::charged())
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
        let r = self.construct_with(ops, |a, op, laid, moved| {
            let r = a.commit(op, EditMode::charged_with(moved.value));
            if r == 0 {
                a.placed_turnbacks.extend(laid.placed);
            } else {
                a.release(&laid.nodes, &laid.edges);
            }
            r
        });
        r.unwrap_or_else(|i| self.refuse(i))
    }

    /// `construct_batch`'s edit of `ops`, given to `run`: the act and its quote, so running lines take the drawn
    /// crossovers it constructs in both (T-7337; automatic ones move no line, T-5417), those it brings along included.
    pub(super) fn construct_with<T>(&mut self, ops: Vec<Op>, run: impl FnOnce(&mut Self, Op, super::crossovers::Laid, super::crossovers::MovedCrossovers) -> T) -> Result<T, Issue> {
        let (op, laid, moved) = self.construct_batch(ops)?;
        let net = &self.w.net;
        let all = match &op {
            Op::Batch(v) => v.as_slice(),
            o => std::slice::from_ref(o),
        };
        // (a crossover the batch lays anew is no edge yet)
        let drawn_xos = all.iter().filter_map(|o| match o {
            Op::Edge { id, data: Some(d) } if d.built && net.edge_ok(*id) && !net.edge_built[*id as usize] && d.tracks.is_crossover() && !self.is_auto_turnback(*id) => Some(*id),
            _ => None,
        }).collect();
        self.w.drawn_xos = drawn_xos;
        let out = run(self, op, laid, moved);
        self.w.drawn_xos.clear();
        Ok(out)
    }

    /// The pieces that the ends of single track `e` stand on.
    pub(super) fn single_hosts(&self, e: u32) -> impl Iterator<Item = u32> + '_ {
        let net = &self.w.net;
        [net.edge_a[e as usize], net.edge_b[e as usize]].into_iter()
            .flat_map(|n| net.blueprint_host(n).map(|h| h.0).into_iter().chain(net.node_ports[n as usize].ends().iter().map(|&c| c >> 1)))
            .filter(move |&o| o != e)
    }

    /// The lines whose turn passes a station or single track `ops` builds, each with the stations it turns at there
    /// (`waited_ends`).
    pub(super) fn turned_past(&self, ops: &[Op]) -> Vec<(u32, Vec<u32>)> {
        let net = &self.w.net;
        let built: Vec<Passed> = ops.iter().filter_map(|o| match o {
            Op::Station { node, data: Some(d) } if d.built && net.is_station(*node) => {
                let lays = !net.station_built(*node) || net.node_platforms(*node).filter_map(|(_, p)| p.at()).any(|at| {
                    let PlatformAt::On { piece, key, face, .. } = at;
                    face_blueprint(face) && d.at.all().any(|&new| {
                        let PlatformAt::On { piece: e, key: k, face: f, .. } = new;
                        (piece, key) == (e, k) && !face_blueprint(f)
                    })
                });
                lays.then_some(Passed::Station(*node))
            }
            Op::Edge { id, data: Some(d) } if d.built && net.edge_ok(*id) && !net.edge_built[*id as usize] && net.edge_tracks[*id as usize] == 1 => Some(Passed::Single(*id)),
            _ => None,
        }).collect();
        let mut touched: Vec<u32> = vec![];
        for &p in &built {
            match p {
                Passed::Single(e) => touched.extend(self.single_hosts(e)),
                Passed::Station(n) => match net.anchor_of(n) {
                    Some((e, _)) => touched.push(e),
                    None => touched.extend(net.node_ports[n as usize].ends().iter().map(|&c| c >> 1)),
                },
            }
        }
        touched.sort_unstable();
        touched.dedup();
        let mut lines = net.lines_over(&touched);
        lines.sort_unstable();
        lines.dedup();
        lines.into_iter().filter_map(|l| Some((l, self.waited_ends(l, Some(&built))?))).collect()
    }

    /// Sketch the act `ops` onto `laid`, and with it the blueprint crossovers it brings, added to `ops`: those that the
    /// lines `turned_past` found need on the network the act leaves. On an issue nothing stays sketched.
    pub(super) fn sketch_act(&mut self, ops: &mut Vec<Op>, turned: Vec<(u32, Vec<u32>)>, laid: &mut super::crossovers::Laid) -> Result<(), Issue> {
        let first_issue = |v: Vec<Issue>| v.into_iter().next().unwrap_or(Issue::NothingToConstruct);
        let mut needed = vec![];
        if !turned.is_empty() {
            let mut plans = vec![];
            let found = self.crossovers_brought(ops, turned, &mut plans);
            self.w.take_back_plans(plans.into_iter().rev());
            needed = found.map_err(first_issue)?;
        }
        let whole = Op::Batch(ops.clone());
        laid.sketched.push(self.w.sketch(whole, false).map_err(first_issue)?);
        if !needed.is_empty() {
            let more = self.construct_ops(&needed, &[], &[]);
            match self.w.sketch(Op::Batch(more.clone()), false) {
                Ok(inv) => laid.sketched.push(inv),
                Err(v) => {
                    self.unsketch_laid(laid);
                    return Err(first_issue(v));
                }
            }
            ops.extend(more);
        }
        Ok(())
    }

    /// The blueprint crossovers `sketch_act` brings, found on plans of the act with the pieces cut at the junctions it
    /// builds, as the edit cuts them: single track takes a turn away only there. The plans go in `plans`, to be taken back.
    fn crossovers_brought(&mut self, ops: &[Op], turned: Vec<(u32, Vec<u32>)>, plans: &mut Vec<Op>) -> Result<Vec<u32>, Vec<Issue>> {
        plans.push(self.w.apply_plan(Op::Batch(ops.to_vec()), true)?);
        let mut brought = vec![];
        for (l, ends) in turned {
            let at_terminal = || self.line_ends(l).iter().any(|(_, n)| n.terminal && ends.contains(&n.station));
            if !self.w.net.line_constructed(l) || (self.runs_join(l) && !at_terminal()) {
                continue;
            }
            // What this act builds is built on the plan, and the rest is in nobody's way yet.
            let needed = self.needed_crossovers(l, &ends, View { planned_stations: false, crossovers_in_way: false, ..View::Waiting });
            // The line needs them all, so where one would bring a move that is switched off they all wait, and the line too.
            if needed.is_empty() || self.w.net.moves_brought(needed.iter().copied(), &[]).iter().any(|g| g.off) {
                continue;
            }
            let more = self.construct_ops(&needed, &[], &[]);
            plans.push(self.w.apply_plan(Op::Batch(more), true)?);
            brought.extend(needed);
        }
        Ok(brought)
    }

    /// The one edit Construct makes of `ops`, or the issue refusing it: with them, the blueprint crossovers running lines
    /// have no built way round without, and the built ones a platform takes the place of laid again. T-5441: the
    /// blueprint quote trials this same edit, so it prices every op Construct adds here.
    pub(super) fn construct_batch(&mut self, mut ops: Vec<Op>) -> Result<(Op, super::crossovers::Laid, super::crossovers::MovedCrossovers), Issue> {
        if ops.is_empty() {
            return Err(Issue::NothingToConstruct);
        }
        let net = &self.w.net;
        let clear_st: Vec<u32> = ops.iter().filter_map(|op| match op {
            Op::Station { node, data: Some(d) } if d.built && !net.station_built(*node)
                && !net.crossovers_in_way(*node).is_empty() => Some(*node),
            _ => None,
        }).collect();
        let turned = self.turned_past(&ops);
        if clear_st.is_empty() && turned.is_empty() {
            return Ok((Op::Batch(ops), Default::default(), Default::default()));
        }
        let users = std::cell::OnceCell::new();
        if !clear_st.is_empty() {
            users.get_or_init(|| self.crossover_users());
        }
        let pre_built = self.w.net.edge_built.clone();
        let mut laid = super::crossovers::Laid::default();
        self.sketch_act(&mut ops, turned, &mut laid)?;
        let b0 = self.w.net.total_and_built_cost().1;
        let mut lines = std::collections::BTreeMap::new();
        let mut moved = super::crossovers::MovedCrossovers::default();
        let mut station_dropped: Vec<(u32, f64)> = vec![];
        for n in clear_st {
            let platform = self.w.net.platform_len(n);
            let m = self.clear_crossovers(n, platform, &users, &mut laid, &mut lines, &|_, xo| {
                pre_built.get(xo as usize).copied().unwrap_or(false)
            });
            if m.value > 0.0 {
                station_dropped.push((n, m.value));
            }
            moved.extend(m);
        }
        if !lines.is_empty() {
            self.relay_broken(lines, &mut laid);
        }
        if moved.value > 0.0 {
            let rep_total = (self.w.net.total_and_built_cost().1 - b0 + moved.value).max(0.0);
            if rep_total > 1e-9 {
                for (n, dropped) in station_dropped {
                    moved.by_station.push((n, rep_total * (dropped / moved.value)));
                }
            }
        }
        self.unsketch_laid(&mut laid);
        ops.extend(std::mem::take(&mut laid.ops));
        Ok((Op::Batch(ops), laid, moved))
    }

    /// What a line needs constructed to run: its path's edges, its stations, and itself when it is a
    /// bus line (its route; its stations are those its planned route stops at).
    pub(super) fn line_parts(&self, line: u32) -> Option<(Vec<u32>, Vec<u32>, Vec<u32>)> {
        let net = &self.w.net;
        if !net.line_ok(line) {
            return None;
        }
        if net.is_bus(line) {
            let r = net.line_bus[line as usize].as_ref().unwrap();
            // A built route can still need BRT lanes or busways, but never stations added beside it.
            let stops = if r.built { vec![] } else { crate::track::bus::plan_route(net, line, r, false).stops.iter().filter_map(|s| s.station).collect() };
            return Some((net.bus_busways(line, || net.busways()).edges, stops, vec![line]));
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
        let mut stops = net.line_stops(line).to_vec();
        stops.extend(net.line_runs(line).iter().flatten().map(|s| s.node));
        for &n in &stops {
            if net.anchor_of(n).is_some() {
                edges.extend(net.platform_cover(n).into_iter().map(|c| c.piece));
            } else if net.platform_len(n) > 0 {
                edges.extend(net.node_ports[n as usize].ends().iter().map(|&end| end >> 1));
            }
        }
        Some((edges, stops, vec![]))
    }

    pub(super) fn construct_ops(&self, edges: &[u32], stations: &[u32], buses: &[u32]) -> Vec<Op> {
        self.construct_ops_with_plan(edges, stations, buses, false)
    }

    pub(super) fn construct_all_ops(&self) -> Vec<Op> {
        let net = &self.w.net;
        let mut buses = net.bus_lines();
        buses.extend(net.ferry_lines());
        self.construct_blueprint_ops(&buses)
    }

    pub(super) fn construct_blueprint_ops(&self, buses: &[u32]) -> Vec<Op> {
        let net = &self.w.net;
        self.construct_ops_with_plan(&net.blueprint_edges(), &net.blueprint_stations(), buses, true)
    }

    fn construct_ops_with_plan(&self, edges: &[u32], stations: &[u32], buses: &[u32], all: bool) -> Vec<Op> {
        let net = &self.w.net;
        let mut stops = self.stop_nodes(stations);
        let mut edges: HashSet<u32> = edges.iter().copied().collect();
        // T-4864: `MovePlan` groups go whole: for Construct all the active (non-`off`) ones, what is joined to the
        // others waiting with them; otherwise the ones `edges`/`stations` touch, switched off or not.
        let (applying, remaining) = if net.move_plan.is_empty() {
            (MovePlan::default(), MovePlan::default())
        } else {
            let groups = if all { net.move_plan.groups(net) } else { vec![] };
            if all {
                let waits = net.blueprint_joined(groups.iter().filter(|g| g.off));
                edges.retain(|e| !waits.contains(e));
                stops.retain(|&n| net.station_built(n) || match net.anchor_of(n) {
                    Some((e, _)) => !waits.contains(&e),
                    None => !net.node_ports[n as usize].ends().iter().any(|&c| waits.contains(&(c >> 1))),
                });
            }
            let brought = if all { groups.into_iter().filter(|g| !g.off).collect() } else { net.moves_brought(edges.iter().copied(), &stops) };
            let roots: Vec<u32> = brought.into_iter().map(|g| g.root).collect();
            if roots.is_empty() {
                (MovePlan::default(), net.move_plan.clone())
            } else {
                (net.move_plan.subset(net, Some(&roots), true), net.move_plan.without_roots(net, &roots))
            }
        };
        self.construct_ops_with_moves(edges, stops, buses, applying, remaining)
    }

    /// The ops that build `edges`, the stop nodes `stops` and the routes `buses` with the moves `applying`, leaving
    /// `remaining` to wait.
    pub(super) fn construct_ops_with_moves(&self, edges: HashSet<u32>, stops: Vec<u32>, buses: &[u32], applying: MovePlan, remaining: MovePlan) -> Vec<Op> {
        let net = &self.w.net;
        // What the move changes, then what is built on top of it: one record per piece and station.
        let mut ops = net.move_plan_ops(&applying, false);
        let mut moved_edges: std::collections::BTreeMap<u32, usize> = Default::default();
        let mut moved_stops: std::collections::BTreeMap<u32, usize> = Default::default();
        for (i, op) in ops.iter().enumerate() {
            match op {
                Op::Edge { id, .. } => _ = moved_edges.insert(*id, i),
                Op::Station { node, .. } => _ = moved_stops.insert(*node, i),
                _ => {}
            }
        }
        let mut picked: Vec<u32> = edges.iter().copied().collect();
        picked.sort_unstable();
        for e in picked {
            let at = moved_edges.get(&e).copied();
            let data = match at.map(|i| &ops[i]) {
                Some(Op::Edge { data, .. }) => data.clone(),
                _ => net.edge_data(e),
            };
            // T-4085: and the tracks still in the blueprint on constructed track
            let Some(mut d) = data.filter(|d| !d.built || d.tracks.any_planned()) else { continue };
            d.built = true;
            d.tracks = d.tracks.all_built();
            let op = Op::Edge { id: e, data: Some(d) };
            match at {
                Some(i) => ops[i] = op,
                None => ops.push(op),
            }
        }
        for &n in &stops {
            let at = moved_stops.get(&n).copied();
            let data = match at.map(|i| &ops[i]) {
                Some(Op::Station { data, .. }) => data.clone(),
                _ => net.station_data(n),
            };
            // T-4829: and the platform sides held until Construct on a constructed one, laid now
            let planned = |d: &StationData| d.at.all().any(|p| matches!(p, PlatformAt::On { face, .. } if face_plan(*face) != 0));
            let Some(mut d) = data.filter(|d| !d.built || planned(d)) else { continue };
            d.built = true;
            for p in d.at.all_mut() {
                let PlatformAt::On { face, .. } = p;
                *face = face_planned(*face);
            }
            let op = Op::Station { node: n, data: Some(d) };
            match at {
                Some(i) => ops[i] = op,
                None => ops.push(op),
            }
        }
        for &l in buses {
            if !net.line_ok(l) || (net.route_built(l) && !net.brt_bp(l)) {
                continue;
            }
            if let Some(mut d) = net.line_data(l) {
                // T-3944: a constructed route's BRT lanes in the blueprint are built here too
                if let Some(r) = d.bus.as_mut() {
                    r.built = true;
                    (r.brt, r.brt_bp) = (r.brt_any(), false);
                    ops.push(Op::Line { id: l, data: Some(d) });
                } else if let Some(r) = d.ferry.as_mut().filter(|_| d.stops.len() >= 2) {
                    // (under two ports there is no route to construct yet)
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

    fn switch_ops(&self, edges: &HashSet<u32>, stations: &HashSet<u32>, off: bool) -> Vec<Op> {
        let net = &self.w.net;
        let mut edges: Vec<_> = edges.iter().copied().filter(|&e| net.edge_off[e as usize] != off).collect();
        let mut stations: Vec<_> = stations.iter().copied().filter(|&n| net.station_off(n) != off).collect();
        edges.sort_unstable();
        stations.sort_unstable();
        let mut ops = vec![];
        for e in edges {
            if let Some(mut d) = net.edge_data(e) {
                d.off = off;
                ops.push(Op::Edge { id: e, data: Some(d) });
            }
        }
        for n in stations {
            if let Some(mut d) = net.station_data(n) {
                d.off = off;
                ops.push(Op::Station { node: n, data: Some(d) });
            }
        }
        ops
    }

    /// One undoable switch for each picked blueprint station and piece.
    pub fn set_blueprint_off(&mut self, edges: &[u32], stations: &[u32], off: bool) -> u32 {
        let net = &self.w.net;
        let pieces: HashSet<u32> = edges.iter().copied().filter(|&e| net.edge_ok(e) && !net.edge_built[e as usize]).collect();
        let stops: HashSet<u32> = self.stop_nodes(stations).into_iter().filter(|&n| net.is_station(n) && !net.station_built(n)).collect();
        let ops = self.switch_ops(&pieces, &stops, off);
        if ops.is_empty() {
            self.money_short = None;
            self.issues = vec![];
            return 1;
        }
        self.run(Op::Batch(ops))
    }

    /// Make blueprint edges (`tracks` as for `rebuild_quote`) track type `kind` (TrackKind + 1), shape
    /// and level unchanged, by the rules of rebuilding built track (`rebuild_pieces`): a change of
    /// family fits stations and lines. One
    /// undoable edit, free. Only refused blueprint pieces count in `last_skipped`. Returns 1 when
    /// nothing changed.
    pub fn set_edges_kind(&mut self, ids: &[u32], kind: i32, tracks: &[u32]) -> u32 {
        let Some(kind) = super::rebuild::rebuild_kind(kind) else {
            self.issues = vec![];
            return 1;
        };
        self.change_blueprint(ids, None, Some(kind), tracks)
    }

    /// Put several blueprint edges on one level (T-815), one undoable edit. Each piece's corners go
    /// to the level (shape unchanged, ramping to any staying end), and so does every node all of whose track is
    /// among them (a joint, a loose end, a junction, a blueprint station), so a picked run has no
    /// ramp at its joints; a node with other track keeps its level and the piece ramps to it, but a
    /// blueprint station goes with the pick and ramps on the track beyond (T-3241, `plan_edges`).
    /// Blueprint pieces that cannot change are left out and counted in `last_skipped`: a
    /// crossover's diagonal, a piece with no room for its ramps to staying ends, and pieces the
    /// track model refuses on that level. Those
    /// leave the pick (the rest still move whole, ramping to them: T-3087), and are
    /// tried last one by one with their ends kept. Pieces already on the level are not counted. 1 when
    /// nothing changed.
    pub fn set_edges_level(&mut self, ids: &[u32], level: f64) -> u32 {
        self.change_blueprint(ids, Some(Lv::of_levels(level)), None, &[])
    }

    fn change_blueprint(&mut self, ids: &[u32], level: Option<Lv>, kind: Option<TrackKind>, tracks: &[u32]) -> u32 {
        let net = &self.w.net;
        let tracks = super::rebuild::TrackPicks::of(net, ids, tracks);
        let edges: Vec<_> = ids.iter().copied().filter(|&e| super::rebuild::selectable(net, e, false)).collect();
        if net.move_plan.is_empty() {
            let plan = self.plan_edges(&edges, level, kind, &tracks, false, &[]);
            return self.run_plan(plan);
        }
        let planned = self.try_with_planned_view(false, |a| {
            // With the plan in place the checks let blueprint track off what is wrong where it lies (`only_moving_blueprint`).
            let moves = std::mem::take(&mut a.w.net.move_plan);
            let plan = a.plan_edges(&edges, level, kind, &tracks, false, &[]);
            let op = Op::Batch(plan.take.clone());
            let drawn = Drawing::new(&a.w.net, &op);
            let read = if plan.take.is_empty() { Ok(None) } else { a.w.trial_check(op, |w| Some(drawn.read(&w.net))) };
            a.w.net.move_plan = moves;
            Ok((plan, read))
        });
        let laid = planned.and_then(|(mut plan, drawn)| {
            if let Some(d) = drawn? {
                plan.take = vec![self.laid_drawing(&d, Some((&edges, level)))?];
            }
            Ok(plan)
        });
        match laid {
            Ok(plan) => self.run_plan(plan),
            Err(i) => {
                self.skipped = 0;
                self.refuse_all(i)
            }
        }
    }

    /// A blueprint plan applied as one undoable edit, free; the pieces it left out counted in `last_skipped`. 1 when
    /// nothing changed; either way with the plan's problems (T-5439: why pieces stayed, for the notice).
    fn run_plan(&mut self, plan: super::rebuild::Plan) -> u32 {
        self.skipped = plan.refused.len() as u32;
        if plan.take.is_empty() {
            self.money_short = None;
            self.issues = plan.issues;
            return 1;
        }
        let r = self.run(Op::Batch(plan.take));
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
    ///
    /// T-4627, T-5164: `parts[k]` is the part of `edges[k]` picked between stations
    /// (`u32::MAX` or none the whole piece). Uses the unified per-track removal rule: tracks with a platform keep the
    /// platform plus 4 m; tracks without one go straight through; refuses only when nothing would be removed.
    pub fn delete_parts(&mut self, edges: &[u32], parts: &[u32], stations: &[u32]) -> u32 {
        self.removal_done.clear();
        let targets = match self.whole_remove_targets(edges, parts, stations) {
            Ok(t) => t,
            Err(i) => return self.refuse(i),
        };
        self.apply_removal(vec![], &targets, stations)
    }

    /// T-6441: remove selected whole pieces (or specific `slots` of them) and `stations`, also removing every platform
    /// standing on the removed track (and any station left with no platform, plus BRT stops on selected busways).
    pub fn delete_pick(&mut self, edges: &[u32], slots: &[u8], stations: &[u32]) -> u32 {
        self.removal_done.clear();
        let targets = match self.pick_targets(edges, slots, stations) {
            Ok(t) => t,
            Err(i) => return self.refuse(i),
        };
        self.remove_targets(&targets, stations, false)
    }

    pub fn remove_outer_track(&mut self, edges: &[u32], side: i32) -> u32 {
        self.removal_done.clear();
        match self.outer_targets(edges, side) {
            Ok(targets) => self.remove_targets(&targets, &[], true),
            Err(i) => self.refuse(i),
        }
    }

    fn remove_targets(&mut self, targets: &[RemoveTarget], stations: &[u32], narrow: bool) -> u32 {
        let taken = self.taken_by(targets, stations, narrow);
        self.apply_removal(taken.drops, targets, &taken.gone)
    }

    /// T-6441: removal preview report for `delete_pick`, in the same format as `removal_report`.
    pub fn pick_removal_report(&mut self, edges: &[u32], slots: &[u8], stations: &[u32]) -> Vec<f64> {
        let Ok(targets) = self.pick_targets(edges, slots, stations) else { return vec![1.0] };
        self.pick_report(&targets, stations, false)
    }

    pub fn outer_track_report(&mut self, edges: &[u32], side: i32) -> Vec<f64> {
        match self.outer_targets(edges, side) {
            Ok(targets) => self.pick_report(&targets, &[], true),
            Err(i) => outer_refusal(&issue_kind(&self.w.net, &i)),
        }
    }

    fn pick_report(&mut self, targets: &[RemoveTarget], stations: &[u32], narrow: bool) -> Vec<f64> {
        let Taken { gone, drops } = self.taken_by(targets, stations, narrow);
        let mut why = String::new();
        let rows = self.removal_rows(&gone, |a| {
            let result = a.apply_removal(drops, targets, &gone);
            if narrow && result != 0 {
                why = a.issue_kinds();
            }
            result
        });
        if !narrow {
            return format_removal_report(rows);
        }
        if rows.is_none() {
            return outer_refusal(&why);
        }
        // The confirmation needs the exact slots to distinguish planned from built track.
        let mut out = vec![gone.len() as f64, targets.len() as f64];
        out.extend(gone.into_iter().map(f64::from));
        out.extend(targets.iter().flat_map(|t| [t.edge as f64, t.slots[0] as f64]));
        out.extend(format_removal_report(rows));
        out
    }

    /// T-6441: stations that `delete_pick` on `(edges, slots)` would remove whole; empty when the targets are refused.
    pub fn pick_stations(&self, edges: &[u32], slots: &[u8]) -> Vec<u32> {
        let Ok(targets) = self.pick_targets(edges, slots, &[]) else { return vec![] };
        self.taken_by(&targets, &[], false).gone
    }

    /// T-6441: stations that `delete_pick` on `(edges, slots)` would drop some (not all) platforms from.
    pub fn pick_partial_stations(&self, edges: &[u32], slots: &[u8]) -> Vec<u32> {
        let Ok(targets) = self.pick_targets(edges, slots, &[]) else { return vec![] };
        self.taken_by(&targets, &[], false)
            .drops
            .into_iter()
            .filter_map(|op| match op {
                Op::Station { node, .. } => Some(node),
                _ => None,
            })
            .collect()
    }

    /// Removal preview report (T-859, T-4984), tried and rolled back: `[1.0]` when the edit would be refused, else
    /// `[0.0]` followed per line that stops at a removed station, would be left broken (and was not), loses a
    /// waypoint, or uses the removed track and reroutes, by `[line, loses, eff, vias, n, lost_0, ..., lost_{n-1}]`:
    /// `loses` 1 if it loses a stop, `eff` 1 if broken / 2 if reroutes / 0 else, `vias` how many waypoints it loses.
    /// Runs `delete_station_track` when `slots` is non-empty.
    pub fn removal_report(&mut self, edges: &[u32], slots: &[u8], parts: &[u32], stations: &[u32], at: u32) -> Vec<f64> {
        let rows = if slots.is_empty() {
            self.removal_rows(stations, |a| a.delete_parts(edges, parts, stations))
        } else {
            self.removal_rows(&[], |a| a.delete_station_track(edges, slots, parts, at))
        };
        format_removal_report(rows)
    }

    /// Construct what a line needs to run: its path's edges and its stops.
    pub fn construct_line(&mut self, line: u32) -> u32 {
        let Some(ops) = self.construct_line_ops(line) else { return self.refuse(Issue::NoSuchLine { line }) };
        self.construct_run_ops(ops)
    }

    pub(super) fn construct_line_ops(&self, line: u32) -> Option<Vec<Op>> {
        let (edges, stops, buses) = self.line_parts(line)?;
        Some(self.construct_ops(&edges, &stops, &buses))
    }
}

impl TrackApi {
    /// `delete_parts` of whole pieces.
    pub fn delete_pieces(&mut self, edges: &[u32], stations: &[u32]) -> u32 {
        self.delete_parts(edges, &[], stations)
    }

    /// What a line still needs constructed costs, US$M.
    #[cfg(test)]
    pub fn line_build_cost(&mut self, line: u32) -> f64 {
        self.line_costs(line)[0]
    }

    /// `removal_report` of whole pieces, four numbers a line: the line, `loses`, `eff`, `vias`.
    #[cfg(test)]
    pub fn removal_lines(&mut self, edges: &[u32], stations: &[u32]) -> Vec<f64> {
        self.removal_parts_lines(edges, &[], stations)
    }

    /// `removal_lines` for `delete_parts`.
    #[cfg(test)]
    pub fn removal_parts_lines(&mut self, edges: &[u32], parts: &[u32], stations: &[u32]) -> Vec<f64> {
        flat_rows(self.removal_rows(stations, |a| a.delete_parts(edges, parts, stations)))
    }

    /// Run `edit` in dry mode and collect `RemovalRow`s; `None` if refused.
    pub(super) fn removal_rows(&mut self, stations: &[u32], edit: impl FnOnce(&mut Self) -> u32) -> Option<Vec<RemovalRow>> {
        let mut st = stations.to_vec();
        st.sort_unstable();
        st.dedup();
        // (`Impact` rows are rail lines' alone)
        let net = &self.w.net;
        let others: Vec<(u32, Vec<u32>)> = (0..net.line_count() as u32)
            .filter(|&l| net.line_ok(l) && (net.is_bus(l) || net.is_ferry(l)))
            .filter_map(|l| {
                let lost: Vec<u32> = net.line_stops(l).iter().copied().filter(|s| st.binary_search(s).is_ok()).collect();
                (!lost.is_empty()).then_some((l, lost))
            })
            .collect();
        let out = self.dry(true, |a| {
            let r = edit(a);
            let broken: Vec<bool> = others.iter().map(|(l, _)| a.w.net.line_broken.get(*l as usize).copied().unwrap_or(false)).collect();
            (r, broken)
        });
        if out.value.0 != 0 {
            return None;
        }
        let (rows, others_broken) = (out.rows, out.value.1);
        use crate::track::world::Impact;
        let mut lines: Vec<u32> = rows.iter().map(|r| r.line).chain(others.iter().map(|(l, _)| *l)).collect();
        lines.sort_unstable();
        lines.dedup();
        let mut out = vec![];
        for l in lines {
            if let Some(k) = others.iter().position(|(o, _)| *o == l) {
                out.push(RemovalRow { line: l, loses: true, eff: others_broken[k] as u8, vias: 0, lost: others[k].1.clone() });
                continue;
            }
            let (mut loses, mut breaks, mut reroutes, mut vias, mut lost) = (false, false, false, 0u32, vec![]);
            for r in rows.iter().filter(|r| r.line == l) {
                match r.kind {
                    Impact::LostStop => {
                        loses = true;
                        lost.push(r.at);
                    }
                    Impact::Broken => breaks = true,
                    Impact::Rerouted | Impact::Bridged | Impact::StopMoved => reroutes = true,
                    Impact::LostVias => vias += r.at,
                    Impact::Mended => {}
                }
            }
            if loses || breaks || reroutes || vias > 0 {
                let eff = if breaks { 1 } else if !loses && vias == 0 && reroutes { 2 } else { 0 };
                out.push(RemovalRow { line: l, loses, eff, vias, lost });
            }
        }
        Some(out)
    }
}

/// Minimum distance from a piece end or between two cuts: `SPLIT_ROOM` (5 m) + `split_plan`'s 2 m boundary snap.
use crate::track::loops::CUT_ROOM_M as CUT_MARGIN_M;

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
    /// T-5816: every stretch losing track, flat `(piece, from, to, tracks left)` in metres along the piece as planned
    pub took: Vec<f64>,
    pub fresh: (Vec<u32>, Vec<u32>),
    pub stations: Vec<u32>,
}

/// One line's removal preview row: whether it loses a stop, effect code (0 none, 1 broken, 2 reroutes),
/// lost waypoint count, and the station IDs it loses.
pub(super) struct RemovalRow {
    pub line: u32,
    pub loses: bool,
    pub eff: u8,
    pub vias: u32,
    pub lost: Vec<u32>,
}

/// Legacy 4-number-per-row adapter for `removal_parts_lines`.
#[cfg(test)]
fn flat_rows(rows: Option<Vec<RemovalRow>>) -> Vec<f64> {
    rows.map_or_else(Vec::new, |v| v.into_iter().flat_map(|r| [r.line as f64, r.loses as u8 as f64, r.eff as f64, r.vias as f64]).collect())
}

/// One sub-piece produced by partitioning a targeted piece at station stub cuts.
pub(super) struct SubPiece {
    pub(super) s0: f64,
    pub(super) s1: f64,
    pub(super) drop: Vec<u8>,
    /// Whether all of it was to go, and what is left of it only holds a platform.
    pub(super) stub: bool,
}

#[cfg(test)]
pub(super) fn spans_from_took(took: &[f64], all_slots: bool) -> Vec<f64> {
    let mut out: Vec<f64> = vec![];
    for ch in took.chunks_exact(4) {
        let (e, s0, s1, left) = (ch[0], ch[1], ch[2], ch[3]);
        let full_any = all_slots && took.chunks_exact(4).any(|x| x[0] == e && x[3] == 0.0);
        if full_any && left != 0.0 {
            continue;
        }
        if out.len() >= 3 && out[out.len() - 3] == e && (out[out.len() - 1] - s0).abs() < 1e-6 {
            let last = out.len() - 1;
            out[last] = s1;
        } else {
            out.extend([e, s0, s1]);
        }
    }
    out
}

#[cfg(test)]
impl TrackApi {
    /// T-4870, T-5164: the track the delete tool's click would remove, for tests comparing against `delete_stretches`:
    /// flat (piece, from, to) triples in metres along each piece from its a end; empty when refused (`issue_kinds` says why).
    pub fn removal_spans(&mut self, edges: &[u32], parts: &[u32], stations: &[u32], _one: bool) -> Vec<f64> {
        self.issues.clear();
        let targets = match self.whole_remove_targets(edges, parts, stations) {
            Ok(t) => t,
            Err(i) => {
                self.refuse(i);
                return vec![];
            }
        };
        match self.plan_removal(&targets, stations, false) {
            Ok(plan) => {
                self.release(&plan.fresh.0, &plan.fresh.1);
                spans_from_took(&plan.took, true)
            }
            Err(i) => {
                self.refuse(i);
                vec![]
            }
        }
    }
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
            if !net.node_ok(n) || net.port_count(n) != 2 || net.platform_len(n) > 0 {
                continue;
            }
            let ends: Vec<u32> = net.node_ports[n as usize].ends().iter().map(|&c| c >> 1).collect();
            let e = ends[0];
            if ends.iter().any(|x| used.contains(x)) || net.edge_a[e as usize] == net.edge_b[e as usize] {
                continue;
            }
            let s = if net.edge_a[e as usize] == n { 0.0 } else { net.edge_len[e as usize] };
            if let Some((j, _)) = self.w.unjoin_near(e, s, 1e-6) {
                used.extend(ends);
                out.extend(j);
            }
        }
        self.w.unsketch(inv);
        out
    }

    fn pick_targets(&self, edges: &[u32], slots: &[u8], stations: &[u32]) -> Result<Vec<RemoveTarget>, Issue> {
        if slots.is_empty() {
            return self.whole_remove_targets(edges, &[], stations);
        }
        // T-8494: a piece with every one of its tracks asked for is removed as a piece.
        let mut asked = std::collections::BTreeSet::new();
        if edges.is_empty() {
            return Err(Issue::NoSuchEdge { edge: u32::MAX });
        }
        for (&e, &slot) in edges.iter().zip(slots.iter()) {
            if !asked.insert((e, slot)) {
                return Err(Issue::Tracks { edge: e });
            }
        }
        let full = |e: u32| {
            let n = if self.w.net.edge_ok(e) { self.w.net.edge_recs[e as usize].n() } else { return false };
            let of = asked.range((e, 0)..=(e, u8::MAX));
            of.clone().count() == n as usize && of.last().is_some_and(|&(_, s)| s < n)
        };
        let mut whole: Vec<u32> = asked.iter().map(|&(e, _)| e).filter(|&e| full(e)).collect();
        whole.dedup();
        let (some, some_slots): (Vec<u32>, Vec<u8>) =
            edges.iter().copied().zip(slots.iter().copied()).filter(|&(e, _)| !whole.contains(&e)).unzip();
        let mut targets = if some.is_empty() { vec![] } else { self.track_remove_targets(&some, &some_slots, &[])? };
        if !whole.is_empty() {
            targets.extend(self.whole_remove_targets(&whole, &[], stations)?);
        }
        Ok(targets)
    }

    /// Sketch `pre` (when non-empty), run `plan_removal`, and unsketch.
    pub(super) fn plan_with_pre(&mut self, pre: &[Op], targets: &[RemoveTarget], stations: &[u32], plain: bool) -> Result<RemovalPlan, Issue> {
        if pre.is_empty() {
            return self.plan_removal(targets, stations, plain);
        }
        let mut moved = vec![];
        for op in pre {
            let Op::Station { node, data: Some(d) } = op else { continue };
            for (i, &at) in d.at.all().enumerate() {
                let PlatformAt::On { face, .. } = at;
                if face_blueprint(face) && !self.w.net.node_platforms(*node).any(|(_, p)| p.at() == Some(at)) {
                    moved.push((*node, i));
                }
            }
        }
        let inv = self.w.sketch(Op::Batch(pre.to_vec()), false).map_err(|mut v| v.swap_remove(0))?;
        let plan = self.plan_removal(targets, stations, plain).and_then(|mut plan| {
            // The old outer track would make the new outside face look like an island.
            // Sketch once for all moved platforms, including any splits under them.
            if !moved.is_empty() {
                let after = self.w.sketch(Op::Batch(plan.ops.clone()), false).map_err(|mut v| {
                    self.release(&plan.fresh.0, &plan.fresh.1);
                    v.swap_remove(0)
                })?;
                for (node, i) in moved {
                    let mut data = self.w.net.station_data(node).unwrap();
                    let before = data.at[i];
                    self.w.net.lay_blueprint_platforms(node, &mut data.at, i..i + 1);
                    if data.at[i] != before {
                        plan.ops.push(Op::Station { node, data: Some(data) });
                    }
                }
                self.w.unsketch(after);
            }
            Ok(plan)
        });
        self.w.unsketch(inv);
        plan
    }

    /// Run `plan_removal` (with `pre` sketched around each pass and prepended to the batch), falling back to `plain`
    /// when station joins fail. Sets `removal_done` on success.
    pub(super) fn apply_removal(&mut self, pre: Vec<Op>, targets: &[RemoveTarget], stations: &[u32]) -> u32 {
        self.removal_done.clear();
        for &plain in &[false, true] {
            let plan = match self.plan_with_pre(&pre, targets, stations, plain) {
                Ok(p) => p,
                Err(i) => return self.refuse(i),
            };
            let st = plan.stations;
            let mut waited = vec![];
            let net = &self.w.net;
            if self.turnbacks_enabled() {
                let lines = if st.iter().any(|&s| net.node_ok(s) && (!net.station_built(s) || net.has_blueprint_platforms(s))) {
                    self.rail_lines().collect()
                } else {
                    let planned_single = |&e: &u32| net.edge_ok(e) && !net.edge_built[e as usize] && net.edge_tracks[e as usize] == 1;
                    let mut hosts: Vec<u32> = targets.iter().map(|t| t.edge).filter(planned_single).flat_map(|e| self.single_hosts(e)).collect();
                    hosts.sort_unstable();
                    net.lines_over(&hosts)
                };
                waited = self.waited_crossovers(lines);
            }
            let ops = if pre.is_empty() { plan.ops } else { [pre.clone(), plan.ops].concat() };
            let r = self.run_and_clean(Op::Batch(ops), &waited);
            if r == 0 {
                self.removal_done = plan.took;
                return 0;
            }
            self.release(&plan.fresh.0, &plan.fresh.1);
            if plain || st.is_empty() {
                return r;
            }
        }
        unreachable!()
    }

    // A platform can straddle a joint. Only its own piece decides where it moves
    // when narrowing, even when the other piece runs the opposite way.
    fn taken_by(&self, targets: &[RemoveTarget], stations: &[u32], narrow: bool) -> Taken {
        let net = &self.w.net;
        let mut by_station: std::collections::BTreeMap<u32, Vec<PlatformAt>> = std::collections::BTreeMap::new();
        let mut whole: std::collections::BTreeSet<u32> = std::collections::BTreeSet::new();
        for t in targets {
            let e = t.edge;
            let recs = net.edge_recs[e as usize].recs();
            for p in net.platforms_on(e, 0.0) {
                let Some(old) = net.station_data(p.node).filter(|d| d.berth.is_none() && d.road.is_none()) else { continue };
                let pe = net.anchor_of(p.node).map(|x| x.0);
                let mut hit = false;
                for (&k_on_e, &k_own) in p.keys.iter().zip(p.own.iter()) {
                    let Some(slot) = recs.iter().position(|r| r.key == k_on_e) else { continue };
                    if !t.slots.contains(&(slot as u8)) {
                        continue;
                    }
                    hit = true;
                    for &q in old.at.iter() {
                        let PlatformAt::On { piece, key, .. } = q;
                        if pe == Some(piece) && key == k_own && (!narrow || piece == e) {
                            let v = by_station.entry(p.node).or_default();
                            if !v.contains(&q) {
                                v.push(q);
                            }
                        }
                    }
                }
                if hit && old.at.is_empty() {
                    whole.insert(p.node);
                }
            }
            for w in 0..2u32 {
                let m = net.end_node(e, w);
                if !net.node_ok(m) || net.platform_len(m) == 0 || net.anchor_of(m).is_some() {
                    continue;
                }
                if !net.station_data(m).is_some_and(|d| d.berth.is_none() && d.road.is_none()) {
                    continue;
                }
                if net.by_track(m) {
                    for &slot in &t.slots {
                        let Some(key) = recs.get(slot as usize).map(|r| r.key) else { continue };
                        let Some(tr) = net.piece_tracks(e).find(|&tr| net.track(tr).key == key) else { continue };
                        let Some(pid) = net.platform_on(m, tr) else { continue };
                        if let Some(pa) = net.platform(pid).and_then(|p| p.at()) {
                            let PlatformAt::On { piece, .. } = pa;
                            if narrow && piece != e {
                                continue;
                            }
                            let v = by_station.entry(m).or_default();
                            if !v.contains(&pa) {
                                v.push(pa);
                            }
                        }
                    }
                } else if t.slots.iter().any(|&slot| node_station_has_slot(net, m, e, w, slot)) {
                    whole.insert(m);
                }
            }
        }
        // Selected busways also take BRT stops whose nearest busway is one of the picked pieces.
        let busways: HashSet<u32> = targets.iter().map(|t| t.edge).filter(|&e| net.edge_kind[e as usize].is_busway()).collect();
        if !busways.is_empty() {
            let ways = crate::track::bus::busway::Busways::build_within(net, BRT_BUSWAY_MATCH_M);
            for st in net.stations.iter().flatten() {
                let Some(heading) = st.road else { continue };
                let (dx, dy) = (heading.cos(), heading.sin());
                for &n in &st.nodes {
                    if !net.node_ok(n) {
                        continue;
                    }
                    let (x, y) = (net.node_x[n as usize], net.node_y[n as usize]);
                    if ways.nearest(x, y, dx, dy, net.k_at(y)).is_some_and(|e| busways.contains(&e)) {
                        whole.insert(n);
                    }
                }
            }
        }
        let mut gone: Vec<u32> = whole.iter().copied().collect();
        let mut drops: Vec<Op> = vec![];
        for (m, taken) in by_station {
            if whole.contains(&m) {
                continue;
            }
            let Some(old) = net.station_data(m) else { continue };
            if narrow {
                drops.push(narrow_platforms(net, m, old, &taken));
            } else if old.at.iter().all(|x| taken.contains(x)) {
                gone.push(m);
            } else if !taken.is_empty() {
                drops.push(without_platforms(m, old, &taken));
            }
        }
        gone.extend_from_slice(stations);
        gone.sort_unstable();
        gone.dedup();
        Taken { gone, drops }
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
            let n_anc = net.pick_cuts(e).len() as u32;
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
                let n_anc = net.pick_cuts(t.edge).len() as u32;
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

    /// Partial-track removal requires valid slots, distinct (edge, slot, part) picks and at least one remaining track.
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
            let n_anc = net.pick_cuts(e).len() as u32;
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
                let n_anc = net.pick_cuts(t.edge).len() as u32;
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
    /// - A track with a platform keeps the platform plus `STATION_TRIM_MARGIN_M` (4 m) as a stub, and nothing past a joint
    ///   `PLATFORM_CLEAR_M` or more from the platform.
    /// - A ramp at a cut goes with the track removed, where that is every track (`ramps_off_cuts`).
    /// - A track without a platform goes straight through (matching cross-node count when a staying `by_track`
    ///   node station sits at an end).
    /// - Same rule for node stations and mid-piece (anchor) stations, and for one track or all tracks.
    /// - Refuses with `StationTrack` only when nothing would be removed.
    pub(super) fn plan_removal(&mut self, targets: &[RemoveTarget], stations: &[u32], plain: bool) -> Result<RemovalPlan, Issue> {
        let net = &self.w.net;
        let mut st: Vec<u32> = stations.iter().copied().filter(|&n| net.station_data(n).is_some()).collect();
        st.sort_unstable();
        st.dedup();
        if targets.is_empty() && st.is_empty() {
            return Err(Issue::NoSuchEdge { edge: u32::MAX });
        }

        // Step 1: per-target forbidden cut zones and initial per-slot keep intervals.
        let mut sub_plans: Vec<Vec<SubPiece>> = Vec::with_capacity(targets.len());
        let mut any_change = false;
        for t in targets {
            let e = t.edge;
            let anchors = net.pick_cuts(e);
            let plats = net.platforms_on(e, Network::PLATFORM_CLEAR_M);
            let subs = plan_piece_removal(net, e, &t.slots, t.parts.as_deref(), &st, &anchors, &plats, None);
            if subs.iter().any(|sp| !sp.drop.is_empty()) {
                any_change = true;
            }
            sub_plans.push(subs);
        }

        if !any_change && st.is_empty() {
            return Err(Issue::StationTrack { edge: targets[0].edge });
        }

        // Step 4: record removed stretches and emit splits.
        let mut took: Vec<f64> = vec![];
        let mut splits: Vec<Op> = vec![];
        let (mut nn, mut ne) = (vec![], vec![]);
        // Per target: list of `(sub_edge_id, drop, orig_n)` and `(split_node, left_id, right_id)` for surviving joins.
        let mut sub_ids_all: Vec<Vec<(u32, Vec<u8>, usize)>> = Vec::with_capacity(targets.len());
        let mut split_conns: Vec<(u32, u32, u32)> = vec![];
        let mut stubs: Vec<u32> = vec![];

        for (ti, t) in targets.iter().enumerate() {
            let e = t.edge;
            let n = self.w.net.edge_recs[e as usize].n() as usize;
            let subs = &sub_plans[ti];
            for sp in subs {
                if !sp.drop.is_empty() {
                    took.extend([e as f64, sp.s0, sp.s1, (n - sp.drop.len()) as f64]);
                }
            }
            let k = subs.len();
            if let Some(ramps) = ramps_off_cuts(&self.w.net, e, subs) {
                splits.push(Op::Edge { id: e, data: self.w.net.edge_data(e).map(|d| EdgeData { ramps, ..d }) });
            }
            let mut ids = vec![e; k];
            let mut cut_nodes = vec![0u32; k.saturating_sub(1)];
            // Split from far end so every cut chainage stays on `e`
            for i in (1..k).rev() {
                let (node, new_edge, ends) = self.w.net.plan_cut(e, subs[i].s0, &mut nn, &mut ne);
                splits.push(Op::Split { edge: e, s: subs[i].s0, node, new_edge, ends });
                ids[i] = new_edge;
                cut_nodes[i - 1] = node;
            }
            for i in 0..k.saturating_sub(1) {
                if subs[i].drop.len() < n && subs[i + 1].drop.len() < n && subs[i].drop != subs[i + 1].drop {
                    split_conns.push((cut_nodes[i], ids[i], ids[i + 1]));
                }
            }
            stubs.extend(ids.iter().zip(subs).filter(|x| x.1.stub).map(|x| *x.0));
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

        let built = self.post_split_removal_ops(&sub_ids_all, &split_conns, &st, plain);
        if let Some(inv) = split_inv {
            self.w.unsketch(inv);
        }
        match built {
            Ok(post_ops) => {
                let left = Op::Laid(crate::track::ends::LaidEnds { stubs: Some(stubs), ..Default::default() });
                let ops = if splits.is_empty() { post_ops } else { [splits, post_ops, vec![left]].concat() };
                Ok(RemovalPlan { ops, took, fresh: (nn, ne), stations: st })
            }
            Err(i) => {
                self.release(&nn, &ne);
                Err(i)
            }
        }
    }

    /// Build all ops after `splits` are sketched: whole sub-piece deletions, partial-track reductions,
    /// split-node `Op::Conns` pairing surviving tracks by key, station/node cleanup, line reroutes, and joins.
    fn post_split_removal_ops(&mut self, sub_ids_all: &[Vec<(u32, Vec<u8>, usize)>], split_conns: &[(u32, u32, u32)], st: &[u32], plain: bool) -> Result<Vec<Op>, Issue> {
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
            } else {
                d.tracks = d.tracks.without(drop, rh, net.side_near(*edge));
            }
            edge_edits.push((*edge, d));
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
            let [left, right] = edge_edits.get_disjoint_mut([li, ri]).unwrap();
            conn_ops.push(net.pick_pairs(node, [left_e, right_e], [&mut left.1.tracks, &mut right.1.tracks], &mut next_end));
        }

        let start = ops.len();
        ops.extend(edge_edits.into_iter().map(|(id, d)| Op::Edge { id, data: Some(d) }));
        ops.extend(conn_ops);
        let narrowed = self.way_conns(&ops[start..], &[]);
        ops.extend(narrowed);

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

        // Lines stopping at (or picking / returning through) a removed station: a ferry line keeps its route; a rail
        // line reroutes on the remaining track (never adding reversals, T-797), dropping removed picks/return stops
        // cleanly (T-5249).
        let users: Vec<_> = (0..net.line_count() as u32)
            .filter(|&l| {
                net.line_ok(l)
                    && (net.line_stops(l).iter().any(|s| st.binary_search(s).is_ok())
                        || net.line_runs(l).iter().any(|r| r.iter().any(|s| st.binary_search(&s.node).is_ok() || st.binary_search(&s.serves).is_ok())))
            })
            .filter_map(|l| {
                net.line_data(l)
                    .filter(|d| d.bus.is_none())
                    .map(|d| (l, d, net.line_constructed(l), net.edit_from(l)))
            })
            .collect();
        let (ferries, rail): (Vec<_>, Vec<_>) = users.into_iter().partition(|u| u.1.ferry.is_some());
        for (l, mut d, ..) in ferries {
            let Some(r) = d.ferry.take() else { continue };
            let (stops, r) = crate::track::ferry::without_ports(net, &d.stops, &r, st);
            (d.stops, d.ferry) = (stops, Some(r));
            ops.push(Op::Line { id: l, data: Some(d) });
        }
        if !rail.is_empty() {
            let mut sketched: Vec<Sketch> = self.w.sketch(Op::Batch(ops.clone()), false).ok().into_iter().collect();
            for (l, mut d, running, from) in rail {
                d = super::lines::line_without(&self.w.net, l, &d, |rs| {
                    st.binary_search(&rs.node).is_err() && st.binary_search(&rs.serves).is_err()
                });
                d.only.retain(|x| st.binary_search(&x.0).is_err());
                ops.extend(self.plan_lost_stop(l, d, from, crate::track::net::View::of_built(running), &mut sketched));
            }
            for inv in sketched.into_iter().rev() {
                self.w.unsketch(inv);
            }
        }

        // Removed anchors on surviving pieces uncut line paths.
        let net = &self.w.net;
        let mut cuts: Vec<(u32, u32)> = st.iter().filter_map(|&n| net.cut_at(n)).filter(|c| gone.binary_search(&c.0).is_err()).collect();
        cuts.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(b.1.cmp(&a.1)));
        let remaps: Vec<_> = cuts.into_iter().map(|(edge, k)| crate::track::world::TrackRemap::Uncut { edge, k }).collect();
        let mut uncut = vec![];
        crate::track::world::carry_lines(net, &mut uncut, &ops, &remaps);
        ops.extend(uncut);
        ops.extend(st.iter().map(|&node| Op::Station { node, data: None }));
        ops.extend(tail);

        if !plain && !st.is_empty() {
            let joins = self.station_joins(&ops, st);
            ops.extend(joins);
        }
        Ok(ops)
    }
}

/// Ground metres from a busway centreline within which a BRT station is considered on it
/// (`stationTool.ts` places BRT stations 10 m beside the busway; 15 m covers placement offset and curvature).
const BRT_BUSWAY_MATCH_M: f64 = 15.0;

pub(super) struct Taken {
    pub(super) gone: Vec<u32>,
    pub(super) drops: Vec<Op>,
}

fn narrow_platforms(net: &Network, node: u32, mut data: StationData, taken: &[PlatformAt]) -> Op {
    use crate::track::net::{face_laid, face_only, with_face_plan, with_face_use, FACE_BLUEPRINT, FACE_LEFT, FACE_RIGHT};

    for &at in taken {
        let PlatformAt::On { piece, key, along, face } = at;
        let tracks = &net.edge_recs[piece as usize];
        let right = tracks.recs()[0].key != key;
        let next = tracks.recs()[if right { tracks.recs().len() - 2 } else { 1 }].key;
        let side = if right { FACE_RIGHT } else { FACE_LEFT };
        let i = data.at.all().position(|p| *p == at).unwrap();
        let there = data.at.all().position(|p| matches!(p, PlatformAt::On { piece: e, key: k, .. } if *e == piece && *k == next));
        if let Some(j) = there {
            let PlatformAt::On { face: existing, .. } = &mut data.at.0[j];
            if (*existing | face_plan(*existing)) & side == 0 {
                if face_laid(face) {
                    *existing |= side;
                }
                if face_plan(face) != 0 || face_plan(*existing) != 0 {
                    *existing = with_face_plan(*existing, face_planned(*existing) | side);
                }
                *existing = with_face_use(*existing, right, face_only(face));
            }
            data.at.0.remove(i);
        } else {
            let laid = if face_laid(face) && !face_blueprint(face) { side } else { 0 };
            let plan = if face_plan(face) != 0 { side } else { 0 };
            let moved = with_face_use(with_face_plan(laid | (face & FACE_BLUEPRINT), plan), right, face_only(face));
            data.at.0[i] = PlatformAt::On { piece, key: next, along, face: moved };
        }
    }
    Op::Station { node, data: Some(data) }
}

pub(super) fn without_platforms(node: u32, old: StationData, gone: &[PlatformAt]) -> Op {
    let mut left = old.at.clone();
    left.retain(|x| !gone.contains(x));
    Op::Station { node, data: Some(StationData { at: left, one: 0, ..old }) }
}

fn outer_refusal(why: &str) -> Vec<f64> {
    std::iter::once(-1.0).chain(why.encode_utf16().map(f64::from)).collect()
}

fn format_removal_report(rows: Option<Vec<RemovalRow>>) -> Vec<f64> {
    let Some(rows) = rows else { return vec![1.0] };
    let mut out = vec![0.0];
    for r in rows {
        out.extend([r.line as f64, r.loses as u8 as f64, r.eff as f64, r.vias as f64, r.lost.len() as f64]);
        out.extend(r.lost.into_iter().map(|s| s as f64));
    }
    out
}

/// Read-only per-piece cut step shared by `plan_removal` and `delete_stretches`: computes kept spans,
/// `removal_bounds`, and merged `SubPiece`s. `dropped_platform` is `(station, slot)` when `through_station`
/// would drop that platform before `plan_removal` runs, so `delete_stretches` needs no sketch.
pub(super) fn plan_piece_removal(
    net: &Network,
    e: u32,
    slots: &[u8],
    parts: Option<&[u32]>,
    removed_stations: &[u32],
    anchors: &[(u32, f64)],
    plats: &[crate::track::net::PlatformOn],
    dropped_platform: Option<(u32, u8)>,
) -> Vec<SubPiece> {
    let len = net.edge_len[e as usize];
    let req = requested_intervals(net, e, len, anchors, parts);
    let base_keep = complement_intervals(&req, len);

    // T-5232: staying anchor stations are scoped per slot (`check_anchor` continues 1-to-1 across cuts on other
    // tracks), so only staying node stations are piece-wide forbidden cut zones.
    let mut nc: Vec<(f64, f64)> = vec![];
    for w in 0..2u32 {
        let m = net.end_node(e, w);
        if is_staying_node_station(net, m, removed_stations) {
            nc.push(node_station_span(net, m, len, w));
        }
    }
    normalize_intervals(&mut nc, len);

    let mut rems = Vec::with_capacity(slots.len());
    for &slot in slots {
        let mut k = base_keep.clone();
        for w in 0..2u32 {
            let m = net.end_node(e, w);
            if is_staying_node_station(net, m, removed_stations)
                && Some((m, slot)) != dropped_platform
                && node_station_has_slot(net, m, e, w, slot)
            {
                k.push(node_station_span(net, m, len, w));
            }
        }
        for p in plats {
            if removed_stations.binary_search(&p.node).is_err()
                && Some((p.node, slot)) != dropped_platform
                && p.has_slot(net, e, slot as usize)
            {
                k.push(anchor_station_span(net, p.node, p.mid, len));
            }
        }
        normalize_against(&mut k, &nc, len);
        rems.push(complement_intervals(&k, len));
    }

    let bounds = removal_bounds(net, e, &rems, &nc, len);
    let mut subs: Vec<SubPiece> = vec![];
    for w in bounds.windows(2) {
        let mut drop: Vec<u8> = vec![];
        for (si, &slot) in slots.iter().enumerate() {
            if rems[si].iter().any(|&(a, b)| a <= w[0] && w[1] <= b) {
                drop.push(slot);
            }
        }
        if let Some(last) = subs.last_mut() {
            if last.drop == drop {
                last.s1 = w[1];
                continue;
            }
        }
        subs.push(SubPiece { s0: w[0], s1: w[1], drop, stub: false });
    }
    let n = net.edge_recs[e as usize].n() as usize;
    for sp in &mut subs {
        sp.stub = slots.len() == n && sp.drop.len() < n && req.iter().any(|&(a, b)| a <= sp.s0 && sp.s1 <= b);
    }
    subs
}

/// The ramps piece `e` has while it is cut into `subs`: one at a cut moves onto the track beside it that goes, where that is
/// every track (`heights::off_cuts`). None where they stay as they are.
pub(super) fn ramps_off_cuts(net: &Network, e: u32, subs: &[SubPiece]) -> Option<Vec<LaidRamp>> {
    let (n, len, ramps) = (net.edge_recs[e as usize].n() as usize, net.edge_len[e as usize], net.laid_ramps(e));
    if ramps.is_empty() || subs.len() < 2 {
        return None;
    }
    let cut = |s: f64| if s > 0.0 && s < len { net.cut_chainage(e, s) } else { s };
    let gone: Vec<_> = subs.iter().filter(|sp| sp.drop.len() == n).map(|sp| (cut(sp.s0), cut(sp.s1))).collect();
    crate::track::heights::off_cuts(ramps, &gone, len)
}

/// Which sub-pieces of a removal are drawn red (merged when adjacent).
pub(super) fn shown_spans(subs: &[SubPiece], track_count: usize, slot_count: usize) -> Vec<(f64, f64)> {
    let full_any = subs.iter().any(|sp| sp.drop.len() == track_count);
    let want_all = slot_count == track_count && full_any;
    let mut out: Vec<(f64, f64)> = vec![];
    for sp in subs {
        let show = if want_all { sp.drop.len() == track_count } else { !sp.drop.is_empty() };
        if show {
            if let Some(last) = out.last_mut().filter(|last| (last.1 - sp.s0).abs() < 1e-6) {
                last.1 = sp.s1;
            } else {
                out.push((sp.s0, sp.s1));
            }
        }
    }
    out
}

pub(super) fn is_staying_node_station(net: &Network, m: u32, removed: &[u32]) -> bool {
    net.node_ok(m) && net.platform_len(m) > 0 && net.anchor_of(m).is_none() && removed.binary_search(&m).is_err()
}

pub(super) fn node_station_span(net: &Network, m: u32, len: f64, which: u32) -> (f64, f64) {
    let keep = net.station_box_reach(m).min(len);
    if which == 0 { (0.0, keep) } else { ((len - keep).max(0.0), len) }
}

pub(super) fn anchor_station_span(net: &Network, m: u32, mid: f64, len: f64) -> (f64, f64) {
    let r = net.station_box_reach(m);
    ((mid - r).max(0.0), (mid + r).min(len))
}

pub(super) fn node_station_has_slot(net: &Network, m: u32, e: u32, which: u32, slot: u8) -> bool {
    let n = net.edge_recs[e as usize].recs().len();
    if (slot as usize) >= n {
        return false;
    }
    let p = &net.node_ports[m as usize];
    let Some(k) = p.find(e, which) else { return true };
    if net.by_track(m) {
        let key = net.edge_recs[e as usize].recs()[slot as usize].key;
        return net.piece_tracks(e).find(|&t| net.track(t).key == key).is_some_and(|t| net.platform_on(m, t).is_some());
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

fn requested_intervals(net: &Network, e: u32, len: f64, anchors: &[(u32, f64)], parts: Option<&[u32]>) -> Vec<(f64, f64)> {
    let margin = |m| if net.host_at(m, e).is_some() { 0.0 } else { net.station_box_reach(m) };
    let Some(ks) = parts else { return vec![(0.0, len)] };
    let n = anchors.len() as u32;
    let mut out = vec![];
    for run in ks.chunk_by(|a, b| *b == *a + 1) {
        let (k0, k1) = (run[0], run[run.len() - 1]);
        let a = if k0 == 0 {
            0.0
        } else {
            let (m, mid) = anchors[k0 as usize - 1];
            (mid + margin(m)).min(len)
        };
        let b = if k1 >= n {
            len
        } else {
            let (m, mid) = anchors[k1 as usize];
            (mid - margin(m)).max(0.0)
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

/// All slots share splits. Close removal starts can move right together, ends left together.
/// A sub-piece goes only where the whole of it fits the slot's requested removal.
pub(super) fn removal_bounds(net: &Network, e: u32, rems: &[Vec<(f64, f64)>], no_cut: &[(f64, f64)], len: f64) -> Vec<f64> {
    let mut cuts: Vec<_> = rems.iter().flatten().flat_map(|&(a, b)| [(a, true), (b, false)])
        .filter(|&(c, _)| c > 0.0 && c < len).collect();
    cuts.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    cuts.dedup();
    let mut bounds = vec![0.0];
    let mut last_start = false;
    for (mut c, start) in cuts {
        let prev = *bounds.last().unwrap();
        if c - prev < CUT_MARGIN_M {
            if !start {
                last_start = false;
                continue;
            }
            if c <= prev {
                continue;
            }
            if last_start {
                bounds.pop();
            } else {
                c = prev + CUT_MARGIN_M;
                // Spacing the slots' cuts can push this start into another station's protected span.
                for &(a, b) in no_cut {
                    if c > a && c < b {
                        c = b;
                    }
                }
            }
        }
        if c > len - CUT_MARGIN_M {
            break;
        }
        let min = *bounds.last().unwrap() + CUT_MARGIN_M;
        let picked = crate::track::addtrack::adjust_cut(net, e, c, |x| {
            (if start { x > c } else { x < c }) && x >= min && x <= len - CUT_MARGIN_M
                && !no_cut.iter().any(|&(a, b)| x > a && x < b)
        }).unwrap_or(c);
        bounds.push(picked);
        last_start = start;
    }
    bounds.push(len);
    bounds
}

fn normalize_intervals(v: &mut Vec<(f64, f64)>, len: f64) {
    v.retain(|&(a, b)| b > a + 1e-6);
    for (a, b) in v.iter_mut() {
        // A short keep across a joint needs a legal cut just as much as a short gap beside it.
        *a = a.clamp(0.0, (len - CUT_MARGIN_M).max(0.0));
        *b = b.clamp(CUT_MARGIN_M.min(len), len);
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
