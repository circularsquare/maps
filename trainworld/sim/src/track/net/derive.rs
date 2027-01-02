//! Derived data and crossings.

use super::*;
use crate::track::compile::NodeTracks;

/// Distance out from a node at which `derive_node` samples each port's lateral offset to rank ends on a side, m.
pub(crate) const RANK_D: f64 = 200.0;

/// Which lines a derive checks again (`line_broken`).
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum LineChecks {
    /// Those on the touched pieces and those whose return `back_watch` may move.
    Watch,
    /// Those on the touched pieces, their stored returns included (`derive_trial`).
    Over,
    /// None: every flag stays as it is. Only where the network goes back to the state the flags describe (a plan read
    /// and taken back, a rollback).
    Kept,
}

impl LineChecks {
    pub(crate) fn watching(watch: bool) -> LineChecks {
        if watch { LineChecks::Watch } else { LineChecks::Over }
    }
}

impl Touch {
    pub(crate) fn is_empty(&self) -> bool {
        let Touch {
            built_edges, built_nodes, built_lines, nodes, edges, stations, lines, route_lines, schedules, weekend, backs, paths_changed, busways,
            keeps, station_places, bus_routes, ports_before, spread_edges, joined, laid, cuts, op_cuts, joins, carved,
        } = self;
        built_edges.is_empty() && built_nodes.is_empty() && built_lines.is_empty()
            && nodes.is_empty() && edges.is_empty() && stations.is_empty() && lines.is_empty() && route_lines.is_empty()
            && schedules.is_empty() && weekend.is_empty() && backs.is_empty() && !paths_changed
            && !busways && keeps.is_empty() && station_places.is_empty() && bus_routes.is_empty()
            && ports_before.is_empty() && spread_edges.is_empty() && joined.is_empty()
            && laid.is_empty() && cuts.is_empty() && op_cuts.is_empty() && joins.is_empty() && *carved == Default::default()
    }
}

impl Network {
    pub(crate) fn touch_lines(&mut self, lines: &[u32]) {
        self.touch.lines.extend_from_slice(lines);
    }

    /// What a fitted shape's price reads along it: the spans over water, the terrain's, and (`on_roads`, track that
    /// crosses roads at ground level) the roads it crosses.
    pub(super) fn ground_along(&self, f: &geom::Fit, on_roads: bool) -> (Vec<[f64; 2]>, Vec<[f64; 3]>, Vec<[f64; 2]>) {
        let mut wet = vec![];
        cost::water_spans(f.len, |s| { let (x, y, _) = geom::pos_at(&f.pieces, s); (x, y) }, self.water_mask.as_ref(), &mut wet);
        let mut ground = vec![];
        let frame = self.frame;
        cost::terrain_spans(f.len, |s| { let (x, y, _) = geom::pos_at(&f.pieces, s); frame.to_lonlat(x, y) }, &self.terrain, &mut ground);
        let mut cross = vec![];
        if on_roads && !roads::off_ground(&f.vert) {
            roads::crossings(f.len, |s| { let (x, y, _) = geom::pos_at(&f.pieces, s); frame.to_lonlat(x, y) }, &self.roads, &mut cross);
        }
        (wet, ground, cross)
    }

    pub fn take_touch(&mut self) -> Touch {
        let mut t = std::mem::take(&mut self.touch);
        for v in [&mut t.built_edges, &mut t.built_nodes, &mut t.built_lines, &mut t.nodes, &mut t.edges, &mut t.stations, &mut t.lines, &mut t.route_lines, &mut t.schedules, &mut t.weekend, &mut t.backs, &mut t.spread_edges] {
            v.sort_unstable();
            v.dedup();
        }
        t
    }

    /// Mark everything touched (after a bulk load).
    pub fn touch_all(&mut self) {
        self.track_changes = None;
        self.touch.nodes = (0..self.node_count() as u32).filter(|&n| self.node_ok(n)).collect();
        self.touch.edges = (0..self.edge_count() as u32).filter(|&e| self.edge_ok(e)).collect();
        self.touch.lines = (0..self.line_count() as u32).filter(|&l| self.line_ok(l)).collect();
        self.touch.stations = self.touch.nodes.iter().copied().filter(|&n| self.platform_len(n) > 0).collect();
        self.touch.paths_changed = true;
    }

    // ---------------------------------------------------------------- derive

    /// Rebuild what the touched inputs feed: edge geometry and grid, node ports, crossings, the
    /// edge-to-lines index and broken flags. `t` is the touch record (from `take_touch`).
    pub fn derive(&mut self, t: &Touch) -> Derived {
        self.derive_with(t, LineChecks::Watch)
    }

    /// `derive` for temporary trials, sketches, and rollbacks: skips the global `any_one_way` scan in `back_watch`
    /// while still updating `line_broken` for lines whose forward or kept return path touches `edges`.
    pub fn derive_trial(&mut self, t: &Touch) -> Derived {
        self.derive_with(t, LineChecks::Over)
    }

    pub(crate) fn derive_with(&mut self, t: &Touch, checks: LineChecks) -> Derived {
        let mut d = Derived::default();
        let mut edges = t.edges.clone();
        for &n in &t.nodes {
            if (n as usize) < self.node_count() {
                for &c in self.node_ports[n as usize].ends() {
                    edges.push(c >> 1);
                }
            }
        }
        edges.sort_unstable();
        edges.dedup();
        // Keep the cached flat spread index across edits/trials that touch no station, spread edge, or spread piece.
        let drop_spread = !t.stations.is_empty()
            || !t.spread_edges.is_empty()
            || t.nodes.iter().any(|&n| !self.node_ok(n))
            || self.spread_index.get_mut().as_ref().is_some_and(|s| edges.iter().any(|e| s.pieces.contains(e)));
        if drop_spread {
            *self.spread_index.get_mut() = None;
        }
        let mut fresh = vec![];
        // T-4249: the re-fitted edges whose shape or time came out otherwise
        let mut refit = vec![];
        for &e in &edges {
            let i = e as usize;
            let old = self.edge_pieces[i];
            let mut was = None;
            if old.len > 0 {
                let p = self.pieces.get(old).to_vec();
                self.grid.remove(e, &p);
                was = Some((p, self.verts.get(self.edge_vert[i]).to_vec(), self.edge_len[i], self.edge_time[i]));
            }
            if !self.edge_alive[i] {
                self.pieces.free(old);
                self.verts.free(self.edge_vert[i]);
                self.water.free(self.edge_water[i]);
                self.terrain_spans.free(self.edge_terrain[i]);
                self.road_spans.free(self.edge_roads[i]);
                self.edge_pieces[i] = Span::default();
                self.edge_vert[i] = Span::default();
                self.edge_water[i] = Span::default();
                self.edge_terrain[i] = Span::default();
                self.edge_roads[i] = Span::default();
                self.edge_len[i] = 0.0;
                self.edge_cost[i] = 0.0;
                self.edge_time[i] = 0.0;
                self.ordinary_time.remove(&e);
                continue;
            }
            let f = self.fit_line(&self.edge_line(e));
            let (wet, ground, cross) = self.ground_along(&f, !self.edge_kind[i].spec().on_sight);
            self.edge_len[i] = f.len;
            self.edge_cost[i] = self.edge_price(i, &f.vert, &wet, &ground, &cross);
            self.edge_terrain[i] = self.terrain_spans.replace(self.edge_terrain[i], &ground);
            self.edge_roads[i] = self.road_spans.replace(self.edge_roads[i], &cross);
            let time = |kind| geom::run_time(&f.pieces, &f.vert, self.edge_ramp[i] == 0, self.v_cap_on(e, kind, &f.vert)).max(1e-3);
            let ordinary = self.edge_recs[i].any_ordinary().then(|| time(TrackKind::Regular));
            self.edge_time[i] = time(self.edge_kind[i]);
            match ordinary {
                Some(t) => self.ordinary_time.insert(e, t),
                None => self.ordinary_time.remove(&e),
            };
            if was.is_none_or(|(p, v, len, time)| p != f.pieces || v != f.vert || len != f.len || time != self.edge_time[i]) {
                refit.push(e);
            }
            self.edge_pieces[i] = self.pieces.replace(old, &f.pieces);
            self.edge_vert[i] = self.verts.replace(self.edge_vert[i], &f.vert);
            self.edge_water[i] = self.water.replace(self.edge_water[i], &wet);
            self.grid.insert(e, &f.pieces);
            fresh.push(e);
        }
        // T-4035: the touched stations' cuts from their records; a piece cut anew is derived again with no new
        // geometry (only its parts)
        let recut = self.recut(&t.stations);
        // Nodes: the touched ones and every node at a re-derived edge's ends, and the anchors on it.
        let mut nodes = t.nodes.clone();
        for &e in &fresh {
            nodes.extend(self.piece_nodes(e));
            nodes.extend(self.stops_cut_on(e));
        }
        for &e in &recut {
            nodes.extend(self.stops_cut_on(e));
        }
        nodes.sort_unstable();
        nodes.dedup();
        // T-4249: each node's ends as lines read them before this derive
        let mut seen: std::collections::HashMap<u32, (Vec<EndSeen>, usize, Vec<EndSeen>)> = Default::default();
        let mut see = |net: &Self, n: u32| {
            if net.node_ok(n) && !seen.contains_key(&n) {
                let (p, built) = match t.ports_before.get(&n) {
                    Some((p, built)) => (std::borrow::Cow::Borrowed(p), *built),
                    None => (net.ports_at(n), net.built_ports(n)),
                };
                let ends = ends_seen(&p, net.node_compiled(n));
                let laid = built_ends(net, n, &ends);
                seen.insert(n, (ends, built, laid));
            }
        };
        for &n in &nodes {
            see(self, n);
        }
        for &n in &nodes {
            if self.node_ok(n) {
                self.derive_node(n);
            }
        }
        if std::mem::take(&mut self.unmarked_branches) {
            self.mark_old_branches();
        }
        // T-3137: single track's ways, then the compile: the touched pieces' tracks and their nodes' moves
        let mut seeds = nodes.clone();
        seeds.extend_from_slice(&t.stations);
        // (a piece whose anchors changed too: its run may have gained or lost a station)
        let mut runs = edges.clone();
        runs.extend(recut.iter().filter(|e| edges.binary_search(e).is_err()));
        d.ways = self.derive_ways(&runs, &seeds);
        for &e in &d.ways {
            for n in self.piece_nodes(e) {
                see(self, n);
                nodes.push(n);
            }
        }
        nodes.sort_unstable();
        nodes.dedup();
        let mut pieces = edges.clone();
        pieces.extend_from_slice(&d.ways);
        pieces.sort_unstable();
        pieces.dedup();
        // Line-only sketches leave the whole network's stub turns unchanged. Clear them before
        // compile_piece can free TrackIds so nothing in the compile window reads dead ids (I0).
        let recompile_stubs = !nodes.is_empty() || !pieces.is_empty() || !recut.is_empty() || !t.stations.is_empty();
        let saved = recompile_stubs.then(|| std::mem::take(&mut self.stubs));
        for &e in &pieces {
            self.compile_piece(e);
            self.derive_parts(e);
        }
        for &e in recut.iter().filter(|e| pieces.binary_search(e).is_err()) {
            self.derive_parts(e);
        }
        d.recut_only = recut.iter().copied().filter(|e| pieces.binary_search(e).is_err()).collect();
        for &n in &nodes {
            if (n as usize) < self.node_count() {
                self.compile_node(n);
            }
        }
        // T-3974: a drawn crossover's speed reads its nodes' sides and its tracks' places (`s_cap`), worked out just above
        let mut linked: Vec<u32> = nodes
            .iter()
            .filter(|&&n| self.node_ok(n))
            .flat_map(|&n| self.node_ports[n as usize].ends().iter().map(|&c| c >> 1))
            .filter(|&e| matches!(self.edge_recs[e as usize].recs(), [r] if r.join.iter().all(|j| j.is_link())))
            .collect();
        linked.sort_unstable();
        linked.dedup();
        for e in linked {
            let i = e as usize;
            let time = geom::run_time(self.edge_pieces(e), self.edge_vert(e), self.edge_ramp[i] == 0, self.v_cap(e)).max(1e-3);
            if time != self.edge_time[i] {
                self.edge_time[i] = time;
                refit.push(e);
            }
        }
        let mut turned = vec![];
        let reached = if let Some(saved) = saved {
            // A removed anchor no longer leads to its former host.
            let hosts = recut.iter().filter(|&&e| self.edge_ok(e)).flat_map(|&e| self.piece_nodes(e));
            let starts: Vec<u32> = nodes.iter().chain(&t.stations).copied().chain(hosts).collect();
            turned = self.update_stub_turns(saved, &self.stub_reach(&starts), &edges);
            self.track_part(starts.into_iter())
        } else {
            vec![]
        };
        // (an anchor's piece is recut when it is touched: its parts and the moves at its cuts are new)
        let mut moved: Vec<u32> = t.edges.iter().chain(&refit).chain(&d.ways).chain(&recut).copied().collect();
        d.built_moved.extend(refit.iter().chain(&d.ways).chain(&recut).chain(&t.built_edges).copied().filter(|&e| self.edge_built[e as usize]));
        for (&n, (before, built, laid)) in &seen {
            if !self.node_ok(n) {
                continue;
            }
            let after = ends_seen(&self.ports_at(n), self.node_compiled(n));
            // a stop reads how many ends its node has (`build_line`), and a station touched every one
            let whole = before.len() != after.len() || *built != self.built_ports(n) || t.stations.binary_search(&n).is_ok();
            changed_ends(before, &after, whole, &mut moved);
            let whole = *built != self.built_ports(n) || t.built_nodes.binary_search(&n).is_ok();
            changed_ends(laid, &built_ends(self, n, &after), whole, &mut d.built_moved);
        }
        moved.sort_unstable();
        moved.dedup();
        d.moved = moved;
        // Spreads can move rails without changing their centre lines.
        for &e in &t.spread_edges {
            if self.edge_ok(e) {
                fresh.push(e);
            }
        }
        fresh.sort_unstable();
        fresh.dedup();
        // A recut piece whose rails were pushed is not recut-only.
        d.recut_only.retain(|e| fresh.binary_search(e).is_err());
        let before = self.crossings.len();
        let mut kept = Vec::with_capacity(before);
        for c in std::mem::take(&mut self.crossings) {
            let is_touched = |e: u32| fresh.binary_search(&e).is_ok() || !self.edge_ok(e);
            if is_touched(c.e1) || is_touched(c.e2) {
                if let Some(ids) = &mut self.track_changes {
                    ids.extend([c.e1, c.e2]);
                }
                d.built_crossings |= self.edge_built[c.e1 as usize] && self.edge_built[c.e2 as usize];
                d.crossings.push([c.x, c.y, self.crossing_trams(c.e1, c.e2) as f64]);
            } else {
                kept.push(c);
            }
        }
        self.crossings = kept;
        let first_new = self.crossings.len();
        for &e in &fresh {
            let near = self.grid.near(self.edge_pieces(e));
            for f in near {
                // Pairs of two touched edges are tested once, from the smaller id.
                if f < e && fresh.binary_search(&f).is_ok() {
                    continue;
                }
                self.find_crossings(e, f, &mut d.crossings);
            }
        }
        if let Some(ids) = &mut self.track_changes {
            ids.extend(self.crossings[first_new..].iter().flat_map(|c| [c.e1, c.e2]));
        }
        d.built_crossings |= self.crossings[first_new..].iter().any(|c| self.edge_built[c.e1 as usize] && self.edge_built[c.e2 as usize]);
        d.built_moved.sort_unstable();
        d.built_moved.dedup();
        self.crossings.sort_by(|a, b| (a.e1, a.e2).cmp(&(b.e1, b.e2)).then(a.s1.total_cmp(&b.s1)));
        if t.paths_changed || edges.iter().any(|&e| !self.edge_alive[e as usize] && !self.lines_on_edge(e).is_empty()) {
            self.rebuild_edge_lines();
        }
        edges.extend_from_slice(&d.ways);
        edges.extend_from_slice(&recut);
        edges.sort_unstable();
        edges.dedup();
        // T-5729: an older save below BALLOON_LEVEL has no LBL1 block; fill line_kind once from lap_kind before check_line.
        let infer = std::mem::take(&mut self.balloons_old);
        let single = std::mem::take(&mut self.single_balloons_old);
        if infer || single {
            for l in 0..self.line_count() as u32 {
                if self.line_ok(l)
                    && self.line_bus[l as usize].is_none()
                    && self.line_ferry[l as usize].is_none()
                    && stops_closed(self.line_stops(l))
                {
                    let i = l as usize;
                    if infer {
                        self.line_kind[i] = self.lap_kind(self.line_stops(l), self.line_path(l));
                    }
                    if single && self.line_balloon(l) {
                        self.line_one_way[i] = true;
                        self.update_line_runs(i as u32, |runs| runs[1].clear());
                        self.line_back[i] = None;
                    }
                }
            }
        }
        self.update_line_views(&t.lines, &reached, &t.stations);
        if checks != LineChecks::Kept {
            let mut lines: Vec<u32> = t.lines.clone();
            lines.extend_from_slice(&t.backs);
            for &e in &edges {
                lines.extend_from_slice(self.lines_on_edge(e));
            }
            for &n in &t.stations {
                for l in 0..self.line_count() as u32 {
                    if self.line_ok(l) && self.line_stops(l).contains(&n) {
                        lines.push(l);
                    }
                }
            }
            if checks == LineChecks::Watch {
                lines.extend(self.back_watch(&edges));
            } else {
                lines.extend(self.back_over(&edges));
            }
            lines.sort_unstable();
            lines.dedup();
            lines.retain(|&l| self.line_ok(l));
            for &l in &lines {
                self.line_broken[l as usize] = self.check_line(l).is_err();
            }
            d.checked = lines;
        }
        self.maybe_compact();
        // T-5170: pieces whose stored station spreads changed need lines on them rebuilt.
        if !t.spread_edges.is_empty() {
            d.moved.extend_from_slice(&t.spread_edges);
            d.moved.sort_unstable();
            d.moved.dedup();
        }
        // T-6480: every piece whose rail or lead ramp may have moved: `edges` + `fresh`, plus every piece at the end
        // nodes of non-recut-only pieces (a plain recut moves no rail or lead).
        let mut rails: Vec<u32> = edges.iter().chain(&fresh).copied().collect();
        let mut rail_nodes: Vec<u32> = rails
            .iter()
            .filter(|&&e| (e as usize) < self.edge_count() && d.recut_only.binary_search(&e).is_err())
            .flat_map(|&e| self.piece_nodes(e))
            .collect();
        rail_nodes.sort_unstable();
        rail_nodes.dedup();
        for n in rail_nodes {
            if self.node_ok(n) {
                for &c in self.ports_at(n).ends() {
                    rails.push(c >> 1);
                }
            }
        }
        rails.sort_unstable();
        rails.dedup();
        if let Some(mut ids) = self.track_changes.take() {
            ids.extend(&rails);
            // A station at an otherwise unchanged joint can stop platform continuation.
            for &n in t.nodes.iter().chain(&t.stations) {
                if let Some(ports) = self.node_ports.get(n as usize) {
                    ids.extend(ports.ends().iter().map(|c| c >> 1));
                }
            }
            // Construction changes the built flag on every push, even when its geometry stays put.
            for &n in &t.stations {
                ids.extend(self.stored_spread(n).iter().map(|p| p.piece));
            }
            self.track_changes = Some(ids);
        }
        d.rails = rails;
        d.edges = edges;
        if !turned.is_empty() {
            nodes.extend(turned);
            nodes.sort_unstable();
            nodes.dedup();
        }
        d.nodes = nodes;
        #[cfg(test)]
        {
            assert_eq!(self.stubs, self.compile_stub_turns());
            self.check_line_views();
            self.check_blueprint_nodes();
        }
        d
    }

    pub(super) fn derive_node(&mut self, n: u32) {
        let i = n as usize;
        if self.port_count(n) == 0 {
            // T-3378: a BRT station's platform lies along its road; T-4035: an anchor's along its piece a to b
            self.node_heading[i] = match self.anchor_of(n).filter(|a| self.edge_ok(a.0)) {
                Some((e, mid)) => geom::pos_at(self.edge_pieces(e), mid.clamp(0.0, self.edge_len[e as usize])).2,
                None => self.station_road(i as u32).unwrap_or(0.0),
            };
            return;
        }
        let mut p = self.ports_at(n).into_owned();
        // Only the suffix samples the host at its interior chainage.
        let real = self.node_ports[i].n;
        let host = self.blueprint_host(n);
        let pn = p.n as usize;
        let (nx, ny) = (self.node_x[i], self.node_y[i]);
        let mut out = vec![None; pn];
        for k in 0..pn {
            let mid = host.filter(|_| k >= real as usize).map(|(_, _, b)| b.chainage());
            out[k] = self.port_bearing(p.end[k], mid);
        }
        let mut h = node_axis(out.iter().flatten().copied());
        if let Some(d) = self.home_end_heading(n) {
            if (h - d).cos() < 0.0 {
                h = geom::wrap(h + PI);
            }
        }
        let mut lat = vec![0.0f64; pn];
        let (hc, hs) = (h.cos(), h.sin());
        for k in 0..pn {
            let c = p.end[k];
            let (e, which) = (c >> 1, c & 1);
            let pcs = self.edge_pieces(e);
            let len = self.edge_len[e as usize];
            p.side[k] = end_side(out[k].unwrap_or(0.0), h);
            if pcs.is_empty() {
                continue;
            }
            let d = len.min(RANK_D);
            let s = if k < real as usize {
                if which == 0 { d } else { len - d }
            } else {
                let mid = host.unwrap().2.chainage();
                if which == 0 { (mid + d).min(len) } else { (mid - d).max(0.0) }
            };
            let (px, py, _) = geom::pos_at(pcs, s);
            lat[k] = hc * (py - ny) - hs * frame::wrap_dx(px - nx);
        }
        for side in 0..2u8 {
            let mut idx: Vec<usize> = (0..pn).filter(|&k| p.side[k] == side).collect();
            idx.sort_by(|&a, &b| lat[a].total_cmp(&lat[b]).then(p.end[a].cmp(&p.end[b])));
            for (r, &k) in idx.iter().enumerate() {
                p.rank[k] = r as u16;
            }
        }
        // Edits insert and remove only physical ends.
        p.n = real;
        self.node_heading[i] = h;
        self.node_ports[i] = p;
    }

    /// Heading of `n`'s home piece at its `Where::End` if live and fitted.
    fn home_end_heading(&self, n: u32) -> Option<f64> {
        let (e, w @ Where::End(_)) = self.home_of(n)? else { return None };
        if !self.edge_ok(e) {
            return None;
        }
        let pcs = self.edge_pieces(e);
        if pcs.is_empty() {
            return None;
        }
        Some(geom::pos_at(pcs, w.s(self.edge_len[e as usize])).2)
    }

    /// The bearing leaving its node along node-side end `c` (`edge << 1 | end`), None while its piece has no shape.
    pub(crate) fn end_bearing(&self, c: u32) -> Option<f64> {
        self.port_bearing(c, None)
    }

    pub(crate) fn piece_nodes(&self, e: u32) -> impl Iterator<Item = u32> + '_ {
        [self.edge_a[e as usize], self.edge_b[e as usize]].into_iter()
            .chain(self.edge_recs[e as usize].blueprint_nodes().iter().map(|b| b.node))
    }

    /// Reachability walks can start on the host partway along it.
    pub(crate) fn nodes_ahead(&self, from: u32, c: u32) -> impl Iterator<Item = u32> + '_ {
        let e = c >> 1;
        let start = self.host_at(from, e).map(|b| b.chainage())
            .or_else(|| self.anchor_of(from).filter(|&(piece, _)| piece == e).map(|(_, s)| s));
        let cuts = self.edge_recs[e as usize].blueprint_nodes().iter()
            .filter(move |cut| start.is_none_or(|s| if c & 1 == 0 { cut.chainage() > s } else { cut.chainage() < s }));
        std::iter::once(self.end_node(e, 1 - (c & 1))).chain(cuts.map(|cut| cut.node))
    }

    pub(crate) fn bearing_at(&self, n: u32, c: u32) -> Option<f64> {
        self.port_bearing(c, Some(self.port_s(n, c)))
    }

    fn port_bearing(&self, c: u32, mid: Option<f64>) -> Option<f64> {
        let (e, which) = (c >> 1, c & 1);
        let pcs = self.edge_pieces(e);
        if pcs.is_empty() {
            return None;
        }
        let s = mid.unwrap_or(if which == 0 { 0.0 } else { self.edge_len[e as usize] });
        Some(geom::pos_at(pcs, s).2 + which as f64 * PI)
    }

    /// T-5121 / T-5261: true when `(e, f)` is a crossover or tail-merge single against one of its host pieces,
    /// or two such singles sharing a host piece, so centreline overlaps between them are skipped. T-7641: also when both
    /// lie on imported track (`edge_sep`), read from the hosts.
    fn crossover_pair_exempt(&self, e: u32, f: u32) -> bool {
        let ce = self.host_run(e);
        if ce.as_ref().is_some_and(|r| r.chain.iter().any(|h| h.piece == f)) {
            return true;
        }
        let cf = self.host_run(f);
        // A crossover lies between its host's tracks, so what passes over an imported host passes over it too.
        let apart = |p: u32, run: &Option<crate::track::compile::HostRun>| self.edge_sep[p as usize]
            || run.as_ref().is_some_and(|r| !r.chain.is_empty() && r.chain.iter().all(|h| self.edge_sep[h.piece as usize]));
        if apart(e, &ce) && apart(f, &cf) {
            return true;
        }
        if cf.as_ref().is_some_and(|r| r.chain.iter().any(|h| h.piece == e)) {
            return true;
        }
        match (ce, cf) {
            (Some(re), Some(rf)) => re.chain.iter().any(|x| rf.chain.iter().any(|y| x.piece == y.piece)),
            _ => false,
        }
    }

    /// Whether two pieces between the same two nodes are drawn on top of each other: one rail of each, the same two at
    /// every eighth of the middle half (near the ends a track eases to its own place), under three quarters of a track
    /// spacing apart (a single down the middle of a double is half a spacing from both, and no train could pass it) and
    /// less than a level apart. Rails whose distance aside changes by seven sixteenths of a spacing or more across
    /// that half are changing track (a crossover, a leg of a scissors), however close they run. All their hits are at the
    /// shared nodes, where `find_crossings` passes them by.
    fn lies_on(&self, e: u32, f: u32) -> bool {
        let nodes = |p: u32| {
            let (a, b) = (self.edge_a[p as usize], self.edge_b[p as usize]);
            (a.min(b), a.max(b))
        };
        if e == f || nodes(e) != nodes(f) {
            return false;
        }
        let rails = |p: u32| self.edge_recs[p as usize].recs().iter().map(move |r| self.rail(p, r.key));
        rails(e).any(|r| rails(f).any(|q| {
            // `r`'s distance left of `q` at each of the five points, unscaled
            let mut aside = [0.0; 5];
            let near = (2..=6).zip(&mut aside).all(|(i, left)| {
                let [x, y, z] = r.point(i as f64 / 8.0 * self.edge_len[e as usize]);
                let (o, _) = self.project(f, x, y);
                let [qx, qy, qz] = q.point(o);
                let (dx, dy, th) = (frame::wrap_dx(x - qx), y - qy, geom::pos_at(self.edge_pieces(f), o).2);
                *left = (dy * th.cos() - dx * th.sin()) / self.k_at(y);
                dx.hypot(dy) < 0.75 * TRACK_PITCH_M * self.k_at(y) && (qz - z).abs() < LEVEL_H - 1e-6
            });
            near && (aside[4] - aside[0]).abs() < 0.4375 * TRACK_PITCH_M
        }))
    }

    pub(super) fn find_crossings(&mut self, e: u32, f: u32, changed: &mut Vec<[f64; 3]>) {
        // The matching axis and exact mark position must be independent of which side was edited.
        let (e, f) = (e.min(f), e.max(f));
        let (ie, i_f) = (e as usize, f as usize);
        if self.edge_sep[ie] && self.edge_sep[i_f] {
            return;
        }
        // Before `lies_on`: some crossovers, as their joins name them, run a constant half spacing beside their host.
        if e != f && self.crossover_pair_exempt(e, f) {
            return;
        }
        if self.lies_on(e, f) {
            let s1 = self.edge_len[ie] / 2.0;
            let (x, y, _) = geom::pos_at(self.edge_pieces(e), s1);
            let (s2, _) = self.project(f, x, y);
            let x = if self.frame.scaled() { frame::canon_x(x) } else { x };
            changed.push([x, y, self.crossing_trams(e, f) as f64]);
            self.crossings.push(Crossing { e1: e, s1, e2: f, s2, x, y, kind: CrossKind::Overlap });
            return;
        }
        let mut hits = vec![];
        let moved = cross::same_copy(self.edge_pieces(e), self.edge_pieces(f));
        cross::intersect_alignments(self.edge_pieces(e), moved.as_deref().unwrap_or(self.edge_pieces(f)), e == f, &mut hits);
        if hits.is_empty() {
            return;
        }
        let shared: Vec<u32> = self.piece_nodes(e)
            .filter(|&n| e != f && (n == self.edge_a[i_f] || n == self.edge_b[i_f] || self.dedges.bp_hosts.get(&n) == Some(&f)))
            .collect();
        // The piece ends at those nodes, each with where its line ends.
        let ends: Vec<(u32, usize, f64, f64)> = [(e, 0), (e, 1), (f, 0), (f, 1)].into_iter()
            .filter(|&(p, w)| shared.contains(&self.end_node(p, w as u32)))
            .map(|(p, w)| { let (x, y, _) = geom::pos_at(self.edge_pieces(p), if w == 0 { 0.0 } else { self.edge_len[p as usize] }); (p, w, x, y) })
            .collect();
        let (v1, v2) = (self.edge_vert(e), self.edge_vert(f));
        let may_be_flat = self.edge_kind[ie].crosses_flat(self.edge_kind[i_f]);
        let eligible = |s1, s2, x: f64, y: f64| {
            if ends.iter().any(|&(_, _, nx, ny)| frame::wrap_dx(nx - x).hypot(ny - y) < SHARED_NODE_CLEAR * self.k_at(y)) {
                return None;
            }
            CrossKind::at(v1, s1, v2, s2)
        };
        let mut candidates = vec![];
        for (s1, s2, overlap) in hits {
            let (x, y, _) = geom::pos_at(self.edge_pieces(e), s1);
            let Some(kind) = eligible(s1, s2, x, y) else { continue };
            let own = |&(p, w, ..): &(u32, usize, f64, f64)| {
                let (s, o) = if p == e { (s1, f) } else { (s2, e) };
                junctions_own(kind, self.edge_pieces(p), w, s, self.edge_pieces(o))
            };
            let own = ends.iter().any(own);
            let kind = if overlap {
                CrossKind::Overlap
            } else if may_be_flat {
                kind
            } else {
                CrossKind::Bad
            };
            let x = if self.frame.scaled() { frame::canon_x(x) } else { x };
            candidates.push((Crossing { e1: e, s1, e2: f, s2, x, y, kind }, false, own));
        }
        if candidates.is_empty() {
            return;
        }
        // Several rails can confirm the same crossing, but one rail hit cannot confirm two.
        for (s, t, _, x, y) in self.rail_hits(e, f) {
            if let Some(kind) = eligible(s, t, x, y) {
                let distance = |c: &Crossing| (c.s1 - s).abs();
                let (c, confirmed, own) = candidates.iter_mut().min_by(|a, b| distance(&a.0).total_cmp(&distance(&b.0))).unwrap();
                *confirmed = true;
                // A junction's own crossing is on one level at each rail too, which lie further out than the center lines.
                if *own && !matches!(kind, CrossKind::Flat(_)) {
                    (c.kind, *own) = (CrossKind::Bad, false);
                }
            }
        }
        for (c, confirmed, own) in candidates {
            if confirmed && !own {
                changed.push([c.x, c.y, self.crossing_trams(e, f) as f64]);
                self.crossings.push(c);
            }
        }
    }

    /// The chainages on `e` where other track crosses it (no platform may stand there), each with that track. An overlap crosses
    /// nothing: new track may not lie on other track, but an old save can hold some.
    pub(super) fn crossed_at(&self, e: u32) -> impl Iterator<Item = (f64, u32)> + '_ {
        self.crossings.iter().filter(|x| x.kind != CrossKind::Overlap)
            .filter_map(move |x| if x.e1 == e { Some((x.s1, x.e2)) } else if x.e2 == e { Some((x.s2, x.e1)) } else { None })
    }

    /// The map breaks the stroke of tracks that give way (trams and busways).
    pub fn crossing_trams(&self, e1: u32, e2: u32) -> u8 {
        [e1, e2].into_iter().filter(|&e| self.edge_kind[e as usize].spec().on_sight).count() as u8
    }

    pub(super) fn rebuild_edge_lines(&mut self) {
        let mut pairs: Vec<(u32, u32)> = vec![];
        for l in 0..self.line_count() as u32 {
            if !self.line_ok(l) {
                continue;
            }
            for &p in self.line_path(l) {
                pairs.push((path_edge(p), l));
            }
        }
        pairs.sort_unstable();
        pairs.dedup();
        let ne = self.edge_count();
        let mut off = vec![0u32; ne + 1];
        for &(e, _) in &pairs {
            if (e as usize) < ne {
                off[e as usize + 1] += 1;
            }
        }
        for i in 0..ne {
            off[i + 1] += off[i];
        }
        self.edge_lines = pairs.iter().filter(|p| (p.0 as usize) < ne).map(|p| p.1).collect();
        self.edge_lines_off = off;
    }

    pub(super) fn maybe_compact(&mut self) {
        if self.pis.needs_compact() {
            self.pis.compact(&mut self.edge_pis);
        }
        if self.laid_ramps.needs_compact() {
            self.laid_ramps.compact(&mut self.edge_laid_ramps);
        }
        if self.pieces.needs_compact() {
            self.pieces.compact(&mut self.edge_pieces);
        }
        if self.verts.needs_compact() {
            self.verts.compact(&mut self.edge_vert);
        }
        if self.water.needs_compact() {
            self.water.compact(&mut self.edge_water);
        }
        if self.terrain_spans.needs_compact() {
            self.terrain_spans.compact(&mut self.edge_terrain);
        }
        if self.road_spans.needs_compact() {
            self.road_spans.compact(&mut self.edge_roads);
        }
        if self.stops.needs_compact() {
            self.stops.compact(&mut self.line_stops);
        }
        if self.paths.needs_compact() {
            self.paths.compact(&mut self.line_path);
        }
    }

    // ---------------------------------------------------------------- validity
}

/// A move or turn from a track end, as the piece end code and track id it leaves on.
type MoveSeen = (u32, u32);

/// One track end at a piece end: its track id, whether trains arrive and leave on it, its place across the node, its
/// moves and turns, and the other pieces' ends on its side that lie left and right of it (its own piece's go by place, and
/// a node of two pieces orders none).
type TrackSeen = (u32, bool, bool, f32, [Vec<MoveSeen>; 4]);

/// T-4249: what a line through a node reads of one piece end there (the compile's `NodeTracks`): its end code, side
/// and rank, and its track ends.
type EndSeen = (u32, u8, u16, Vec<TrackSeen>);

/// `p` the ports `nt` was compiled with.
fn ends_seen(p: &Ports, nt: &NodeTracks) -> Vec<EndSeen> {
    let to = |list: &[(u16, u16)], a: usize| -> Vec<MoveSeen> {
        list.iter().filter(|m| m.0 as usize == a).filter_map(|m| nt.ends.get(m.1 as usize)).filter_map(|y| Some((p.end[y.port.real(p)?], y.track.0))).collect()
    };
    let lie = |a: usize, side: i8| -> Vec<MoveSeen> {
        nt.ends.iter().enumerate().filter(|&(b, y)| y.port != nt.ends[a].port && nt.beside(b, a) == side).filter_map(|(_, y)| Some((p.end[y.port.real(p)?], y.track.0))).collect()
    };
    (0..p.n as usize)
        .map(|j| {
            let tracks = nt.ends.iter().enumerate().filter(|(_, x)| x.port.real(p) == Some(j))
                .map(|(a, x)| (x.track.0, x.arrive, x.leave, x.pos, [to(&nt.moves, a), to(&nt.turns, a), lie(a, 1), lie(a, -1)])).collect();
            (p.end[j], p.side[j], p.rank[j], tracks)
        })
        .collect()
}

fn changed_ends(before: &[EndSeen], after: &[EndSeen], whole: bool, moved: &mut Vec<u32>) {
    for a in after {
        if whole || !before.iter().any(|b| same_end(b, a, before, after)) {
            moved.push(a.0 >> 1);
        }
    }
}

fn built_ends(net: &Network, n: u32, ends: &[EndSeen]) -> Vec<EndSeen> {
    // A virtual end never splits a running path, even when its host is built.
    let built = |c: u32| net.edge_built[(c >> 1) as usize] && net.end_node(c >> 1, c & 1) == n;
    let laid = |c: u32, t: u32| {
        let e = c >> 1;
        built(c) && net.entry_built(entry(e, net.track(crate::track::compile::TrackId(t)).key, 0))
    };
    ends.iter().filter(|a| built(a.0)).map(|a| {
        let rank = ends.iter().filter(|b| b.1 == a.1 && b.2 < a.2 && built(b.0)).count();
        let tracks = a.3.iter().filter(|x| laid(a.0, x.0)).cloned().map(|mut x| {
            x.4.iter_mut().for_each(|v| v.retain(|&(c, t)| laid(c, t)));
            x
        }).collect();
        (a.0, a.1, rank as u16, tracks)
    }).collect()
}

/// The same end before and after, its moves compared over the ends there both times: an end added or removed is
/// track set (`Touch::edges`), and moves into it are no line's yet.
fn same_end(b: &EndSeen, a: &EndSeen, before: &[EndSeen], after: &[EndSeen]) -> bool {
    let kept = |c: u32| before.iter().any(|x| x.0 == c) && after.iter().any(|x| x.0 == c);
    let both = |v: &[MoveSeen]| v.iter().filter(|m| kept(m.0)).copied().collect::<Vec<MoveSeen>>();
    let same_track = |x: &TrackSeen, y: &TrackSeen| (x.0, x.1, x.2, x.3) == (y.0, y.1, y.2, y.3) && x.4.iter().zip(&y.4).all(|(v, w)| both(v) == both(w));
    b.0 == a.0 && (b.1, b.2) == (a.1, a.2) && b.3.len() == a.3.len() && b.3.iter().zip(&a.3).all(|(x, y)| same_track(x, y))
}

/// T-5600: a node's axis, from where all its track ends run and nothing else, so renumbering its pieces cannot turn it:
/// the mean line of their bearings (doubled angles averaged, then halved), pointed the way `one_for_travel` calls along.
/// Ends with no common line (at right angles) take the most east-west line among their own, by bearing too.
fn node_axis(bearings: impl Iterator<Item = f64> + Clone) -> f64 {
    let along = |th: f64| if one_for_travel(th) == 1 { th } else { th + PI };
    let (sx, sy) = bearings.clone().fold((0.0, 0.0), |(x, y), th| (x + (2.0 * th).cos(), y + (2.0 * th).sin()));
    if sx.hypot(sy) > 1e-9 {
        return along(0.5 * sy.atan2(sx));
    }
    bearings.map(along).max_by(|a, b| a.cos().total_cmp(&b.cos()).then(a.sin().total_cmp(&b.sin()))).unwrap_or(0.0)
}

/// The side of a node with axis `h` that an end leaving it along `th` is on: 1 along the axis, else 0.
pub(crate) fn end_side(th: f64, h: f64) -> u8 {
    if (th - h).cos() > 0.0 { 1 } else { 0 }
}
