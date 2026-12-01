//! Derived data and crossings.

use super::*;
use crate::track::compile::NodeTracks;

impl Network {
    /// What a fitted shape's price reads along it: the spans over water, the terrain's, and (`on_roads`, track that
    /// crosses roads at ground level) the roads it crosses (T-4542: also for Double up's price, `pair_price`).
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
        for v in [&mut t.nodes, &mut t.edges, &mut t.stations, &mut t.lines, &mut t.schedules, &mut t.weekend, &mut t.backs] {
            v.sort_unstable();
            v.dedup();
        }
        t
    }

    /// Mark everything touched (after a bulk load).
    pub fn touch_all(&mut self) {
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
        self.derive_with(t, true)
    }

    /// T-5124: `derive`, with `eager_spread` false skipping `spread_all()` (for temporary sketches and rollbacks
    /// whose callers discard `Derived::moved` and restore the previous `spread_cache`).
    pub fn derive_with(&mut self, t: &Touch, eager_spread: bool) -> Derived {
        let mut d = Derived::default();
        // (T-4828: any edit can move a station's spread: its platforms, its pieces or those beside them)
        let spread_was = self.spread_cache.get_mut().take();
        let track_box = eager_spread && spread_was.is_some();
        let (mut bx0, mut by0, mut bx1, mut by1, mut k_max) = (f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY, 1.0f64);
        let mut add_box = |b: [f64; 4], k: f64| {
            bx0 = bx0.min(b[0]);
            by0 = by0.min(b[1]);
            bx1 = bx1.max(b[2]);
            by1 = by1.max(b[3]);
            k_max = k_max.max(k);
        };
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
        let mut fresh = vec![];
        // T-4249: the re-fitted edges whose shape or time came out otherwise
        let mut refit = vec![];
        for &e in &edges {
            let i = e as usize;
            let old = self.edge_pieces[i];
            let mut was = None;
            if old.len > 0 {
                let p = self.pieces.get(old).to_vec();
                if track_box {
                    for pc in &p {
                        let b = pc.bbox_part(0.0, pc.plen);
                        add_box(b, self.k_at((b[1] + b[3]) * 0.5));
                    }
                }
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
                continue;
            }
            let f = self.fit_edge(e, &self.edge_vertices(e));
            if track_box {
                for pc in &f.pieces {
                    let b = pc.bbox_part(0.0, pc.plen);
                    add_box(b, self.k_at((b[1] + b[3]) * 0.5));
                }
            }
            let (wet, ground, cross) = self.ground_along(&f, self.edge_kind[i].spec().road_crossings);
            self.edge_len[i] = f.len;
            self.edge_cost[i] = self.edge_price(i, &f.vert, &wet, &ground, &cross);
            self.edge_terrain[i] = self.terrain_spans.replace(self.edge_terrain[i], &ground);
            self.edge_roads[i] = self.road_spans.replace(self.edge_roads[i], &cross);
            let cap = self.v_cap_on(e, &f.vert);
            self.edge_time[i] = geom::run_time(&f.pieces, &f.vert, self.edge_ramp[i] == 0, cap).max(1e-3);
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
            nodes.push(self.edge_a[e as usize]);
            nodes.push(self.edge_b[e as usize]);
            nodes.extend(self.anchors_on(e));
        }
        for &e in &recut {
            nodes.extend(self.anchors_on(e));
        }
        nodes.sort_unstable();
        nodes.dedup();
        // T-4249: each node's ends as lines read them before this derive
        let mut seen: std::collections::HashMap<u32, (Vec<EndSeen>, usize)> = Default::default();
        let mut see = |net: &Self, n: u32| {
            if net.node_ok(n) && !seen.contains_key(&n) {
                let (p, built) = t.ports_before.get(&n).copied().unwrap_or_else(|| (net.node_ports[n as usize], net.built_ports(n)));
                seen.insert(n, (ends_seen(&p, net.node_compiled(n)), built));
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
        // T-3137: single track's ways, then the compile: the touched pieces' tracks and their nodes' moves
        let mut seeds = nodes.clone();
        seeds.extend_from_slice(&t.stations);
        // (a piece whose anchors changed too: its run may have gained or lost a station)
        let mut runs = edges.clone();
        runs.extend(recut.iter().filter(|e| edges.binary_search(e).is_err()));
        d.ways = self.derive_ways(&runs, &seeds);
        // T-4775: then the ways 3+ tracks take from what they connect to, which read single track's just worked out
        let bundles = self.derive_bundle_ways(&runs, &seeds, &d.ways);
        // T-5121: Pass 3 — single tracks left two-way by Pass 1 inherit direction from linked unpinned 3+ tracks
        let linked = self.derive_linked_ways(&runs, &seeds, &bundles);
        if !bundles.is_empty() || !linked.is_empty() {
            d.ways.extend(bundles);
            d.ways.extend(linked);
            d.ways.sort_unstable();
            d.ways.dedup();
        }
        let mut pieces = edges.clone();
        pieces.extend_from_slice(&d.ways);
        pieces.sort_unstable();
        pieces.dedup();
        for &e in &pieces {
            self.compile_piece(e);
            self.derive_parts(e);
        }
        for &e in recut.iter().filter(|e| pieces.binary_search(e).is_err()) {
            self.derive_parts(e);
        }
        d.recut_only = recut.iter().copied().filter(|e| pieces.binary_search(e).is_err()).collect();
        for &e in &d.ways {
            nodes.push(self.edge_a[e as usize]);
            nodes.push(self.edge_b[e as usize]);
        }
        nodes.sort_unstable();
        nodes.dedup();
        for &n in &nodes {
            see(self, n);
        }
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
        // (an anchor's piece is recut when it is touched: its parts and the moves at its cuts are new)
        let mut moved: Vec<u32> = t.edges.iter().chain(&refit).chain(&d.ways).chain(&recut).copied().collect();
        for (&n, (before, built)) in &seen {
            if !self.node_ok(n) {
                continue;
            }
            let after = ends_seen(&self.node_ports[n as usize], self.node_compiled(n));
            // a stop reads how many ends its node has (`build_line`), and a station touched every one
            let whole = before.len() != after.len() || *built != self.built_ports(n) || t.stations.binary_search(&n).is_ok();
            for a in &after {
                if whole || !before.iter().any(|b| same_end(b, a, before, &after)) {
                    moved.push(a.0 >> 1);
                }
            }
        }
        moved.sort_unstable();
        moved.dedup();
        d.moved = moved;
        // Crossings of touched edges.
        let before = self.crossings.len();
        let is_touched = |e: u32| edges.binary_search(&e).is_ok();
        let mut kept = Vec::with_capacity(before);
        for c in std::mem::take(&mut self.crossings) {
            if is_touched(c.e1) || is_touched(c.e2) {
                d.crossings.push([c.x, c.y, self.crossing_trams(c.e1, c.e2) as f64]);
            } else {
                kept.push(c);
            }
        }
        self.crossings = kept;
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
        self.crossings.sort_by(|a, b| (a.e1, a.e2).cmp(&(b.e1, b.e2)).then(a.s1.total_cmp(&b.s1)));
        if t.paths_changed || edges.iter().any(|&e| !self.edge_alive[e as usize]) {
            self.rebuild_edge_lines();
        }
        edges.extend_from_slice(&d.ways);
        edges.extend_from_slice(&recut);
        edges.sort_unstable();
        edges.dedup();
        // Broken flags of lines through touched edges and of touched lines.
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
        lines.extend(self.back_watch(&edges));
        lines.sort_unstable();
        lines.dedup();
        for l in lines {
            if self.line_ok(l) {
                self.line_broken[l as usize] = self.check_line(l).is_err();
            }
        }
        self.maybe_compact();
        // T-4940: a line on a track whose S moved runs other times. The spread is worked out now wherever one may have
        // changed, so the next edit has the one before it (none was ever asked for: every spread counts as new).
        // T-5124: update incrementally from `spread_was` so untouched stations keep their cached spreads; skip entirely
        // when `!eager_spread` (temporary sketches and rollbacks).
        if eager_spread {
            let any_new = t.stations.iter().chain(&nodes).any(|&n| self.node_ok(n) && self.station_faced(n));
            if let Some(prev) = spread_was {
                if !prev.by_node.is_empty() || any_new {
                    if track_box {
                        for &e in &recut {
                            if self.edge_ok(e) {
                                for pc in self.edge_pieces(e) {
                                    let b = pc.bbox_part(0.0, pc.plen);
                                    add_box(b, self.k_at((b[1] + b[3]) * 0.5));
                                }
                            }
                        }
                        for &n in nodes.iter().chain(&t.stations) {
                            if (n as usize) < self.node_count() {
                                let (x, y) = (self.node_x[n as usize], self.node_y[n as usize]);
                                add_box([x, y, x, y], self.k_at(y));
                            }
                        }
                    }
                    let region = bx0.is_finite().then(|| {
                        let pad = 1500.0 * k_max;
                        ((bx0 + bx1) * 0.5, (by0 + by1) * 0.5, (bx1 - bx0) * 0.5 + pad, (by1 - by0) * 0.5 + pad)
                    });
                    let mut touched_nodes = nodes.clone();
                    touched_nodes.extend_from_slice(&t.stations);
                    touched_nodes.sort_unstable();
                    touched_nodes.dedup();
                    let now = self.spread_update(prev.clone(), &edges, &touched_nodes, region);
                    if !std::sync::Arc::ptr_eq(&prev, &now) {
                        d.moved.extend(spread::changed_pieces(&prev, &now));
                        d.moved.sort_unstable();
                        d.moved.dedup();
                    }
                } else {
                    self.restore_spread_cache(Some(prev));
                }
            } else {
                let now = self.spread_all();
                d.moved.extend(spread::changed_pieces(&Default::default(), &now));
                d.moved.sort_unstable();
                d.moved.dedup();
            }
        }
        d.edges = edges;
        d.nodes = nodes;
        d
    }

    pub(super) fn derive_node(&mut self, n: u32) {
        let i = n as usize;
        let ports = self.node_ports[i];
        if ports.n == 0 {
            // T-3378: a BRT station's platform lies along its road; T-4035: an anchor's along its piece a to b
            self.node_heading[i] = match self.anchor_of(n).filter(|a| self.edge_ok(a.0)) {
                Some((e, mid)) => geom::pos_at(self.edge_pieces(e), mid.clamp(0.0, self.edge_len[e as usize])).2,
                None => self.station_road(i as u32).unwrap_or(0.0),
            };
            return;
        }
        let (nx, ny) = (self.node_x[i], self.node_y[i]);
        // Outward heading of each end; the lowest end defines the node's heading (its side B).
        let mut out_th = [0.0f64; MAX_PORTS];
        let mut lat = [0.0f64; MAX_PORTS];
        for (k, &c) in ports.ends().iter().enumerate() {
            let (e, which) = (c >> 1, c & 1);
            let pcs = self.edge_pieces(e);
            if pcs.is_empty() {
                continue;
            }
            out_th[k] = if which == 0 { geom::pos_at(pcs, 0.0).2 } else { geom::pos_at(pcs, self.edge_len[e as usize]).2 + PI };
        }
        let h = out_th[0];
        self.node_heading[i] = h;
        let (hc, hs) = (h.cos(), h.sin());
        let mut p = ports;
        for (k, &c) in ports.ends().iter().enumerate() {
            let (e, which) = (c >> 1, c & 1);
            let pcs = self.edge_pieces(e);
            let len = self.edge_len[e as usize];
            p.side[k] = if (out_th[k] - h).cos() > 0.0 { 1 } else { 0 };
            if pcs.is_empty() {
                continue;
            }
            let d = len.min(200.0);
            let (px, py, _) = if which == 0 { geom::pos_at(pcs, d) } else { geom::pos_at(pcs, len - d) };
            lat[k] = hc * (py - ny) - hs * frame::wrap_dx(px - nx);
        }
        for side in 0..2u8 {
            let mut idx: Vec<usize> = (0..ports.n as usize).filter(|&k| p.side[k] == side).collect();
            idx.sort_by(|&a, &b| lat[a].total_cmp(&lat[b]).then(ports.end[a].cmp(&ports.end[b])));
            for (r, &k) in idx.iter().enumerate() {
                p.rank[k] = r as u8;
            }
        }
        self.node_ports[i] = p;
    }

    pub(super) fn find_crossings(&mut self, e: u32, f: u32, changed: &mut Vec<[f64; 3]>) {
        let (ie, i_f) = (e as usize, f as usize);
        if self.edge_sep[ie] && self.edge_sep[i_f] {
            return;
        }
        let mut hits = vec![];
        let moved = cross::same_copy(self.edge_pieces(e), self.edge_pieces(f));
        cross::intersect_alignments(self.edge_pieces(e), moved.as_deref().unwrap_or(self.edge_pieces(f)), e == f, &mut hits);
        if hits.is_empty() {
            return;
        }
        let shared: Vec<u32> = [self.edge_a[ie], self.edge_b[ie]]
            .into_iter()
            .filter(|&n| e != f && (n == self.edge_a[i_f] || n == self.edge_b[i_f]))
            .collect();
        for (s1, s2, overlap) in hits {
            let (x, y, _) = geom::pos_at(self.edge_pieces(e), s1);
            if shared.iter().any(|&n| frame::wrap_dx(self.node_x[n as usize] - x).hypot(self.node_y[n as usize] - y) < SHARED_NODE_CLEAR * self.k_at(y)) {
                continue;
            }
            let (v1, v2) = (self.edge_vert(e), self.edge_vert(f));
            let (z1, z2) = (geom::height_at(v1, s1), geom::height_at(v2, s2));
            let dz = (z1 - z2).abs();
            if dz >= LEVEL_H - 1e-6 {
                continue;
            }
            let kind = if overlap {
                CrossKind::Overlap
            } else if dz < 1e-6 && !geom::on_ramp(v1, s1 - 1.0, s1 + 1.0) && !geom::on_ramp(v2, s2 - 1.0, s2 + 1.0) {
                CrossKind::Flat(cost::level_of(z1))
            } else {
                CrossKind::Bad
            };
            let (e1, s1, e2, s2) = if e <= f { (e, s1, f, s2) } else { (f, s2, e, s1) };
            let x = if self.frame.scaled() { frame::canon_x(x) } else { x };
            self.crossings.push(Crossing { e1, s1, e2, s2, x, y, kind });
            changed.push([x, y, self.crossing_trams(e1, e2) as f64]);
        }
    }

    /// T-3062: the tram tracks (0 to 2) of a crossing of edges `e1` and `e2`. At a flat crossing a tram
    /// gives way to a train, and the map draws its stroke of the mark broken (a busway's as a tram's, T-3378).
    pub fn crossing_trams(&self, e1: u32, e2: u32) -> u8 {
        [e1, e2].into_iter().filter(|&e| self.edge_kind[e as usize].spec().family != 0).count() as u8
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

/// One track end at a piece end: its track id, whether trains arrive and leave on it, its place across the node, and
/// its moves and turns.
type TrackSeen = (u32, bool, bool, f32, Vec<MoveSeen>, Vec<MoveSeen>);

/// T-4249: what a line through a node reads of one piece end there (the compile's `NodeTracks`): its end code, side
/// and rank, and its track ends.
type EndSeen = (u32, u8, u8, Vec<TrackSeen>);

/// `p` the ports `nt` was compiled with.
fn ends_seen(p: &Ports, nt: &NodeTracks) -> Vec<EndSeen> {
    let to = |list: &[(u8, u8)], a: usize| -> Vec<MoveSeen> {
        list.iter().filter(|m| m.0 as usize == a).filter_map(|m| nt.ends.get(m.1 as usize)).filter(|y| (y.port as usize) < p.n as usize).map(|y| (p.end[y.port as usize], y.track.0)).collect()
    };
    (0..p.n as usize)
        .map(|j| {
            let tracks = nt.ends.iter().enumerate().filter(|(_, x)| x.port as usize == j).map(|(a, x)| (x.track.0, x.arrive, x.leave, x.pos, to(&nt.moves, a), to(&nt.turns, a))).collect();
            (p.end[j], p.side[j], p.rank[j], tracks)
        })
        .collect()
}

/// The same end before and after, its moves compared over the ends there both times: an end added or removed is
/// track set (`Touch::edges`), and moves into it are no line's yet.
fn same_end(b: &EndSeen, a: &EndSeen, before: &[EndSeen], after: &[EndSeen]) -> bool {
    let kept = |c: u32| before.iter().any(|x| x.0 == c) && after.iter().any(|x| x.0 == c);
    let both = |v: &[MoveSeen]| v.iter().filter(|m| kept(m.0)).copied().collect::<Vec<MoveSeen>>();
    let same_track = |x: &TrackSeen, y: &TrackSeen| (x.0, x.1, x.2, x.3) == (y.0, y.1, y.2, y.3) && both(&x.4) == both(&y.4) && both(&x.5) == both(&y.5);
    b.0 == a.0 && (b.1, b.2) == (a.1, a.2) && b.3.len() == a.3.len() && b.3.iter().zip(&a.3).all(|(x, y)| same_track(x, y))
}
