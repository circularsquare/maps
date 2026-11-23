//! Validation of edges, nodes, stations and routes, and turns.

use super::*;

impl Network {
    /// Problems with the given edges, nodes (with their stations) and lines, and the crossings of
    /// those edges. Empty = valid.
    pub fn validate(&self, edges: &[u32], nodes: &[u32], lines: &[u32]) -> Vec<Issue> {
        let mut out = vec![];
        for &e in edges {
            if self.edge_ok(e) {
                self.check_edge(e, &mut out);
            }
        }
        for c in &self.crossings {
            if !matches!(c.kind, CrossKind::Flat(_)) && (edges.binary_search(&c.e1).is_ok() || edges.binary_search(&c.e2).is_ok()) {
                out.push(Issue::Crossing { e1: c.e1, e2: c.e2, x: c.x, y: c.y, overlap: c.kind == CrossKind::Overlap });
            }
        }
        for &n in nodes {
            if self.node_ok(n) {
                self.check_node(n, &mut out);
            }
        }
        // T-4035: an anchor whose piece an edit changed or removed
        for &e in edges {
            for n in self.anchors_on(e) {
                if self.node_ok(n) && !nodes.contains(&n) {
                    self.check_node(n, &mut out);
                }
            }
        }
        for &l in lines {
            if self.line_ok(l) && !self.line_broken[l as usize] {
                if let Err(i) = self.check_line(l) {
                    out.push(i);
                }
            }
        }
        out
    }

    pub(super) fn check_edge(&self, e: u32, out: &mut Vec<Issue>) {
        let verts = self.edge_vertices(e);
        if let Some(p) = verts.iter().find(|p| !self.inside_world(p.x, p.y)) {
            out.push(Issue::OutsideWorld { x: p.x, y: p.y });
        }
        let f = geom::with_ramps(self.edge_ramps(e), || geom::fit_min(&verts, self.frame.scaled(), R_CAP, self.edge_kind[e as usize].spec().min_radius));
        for issue in f.issues {
            out.push(Issue::Geom { edge: e, issue });
        }
        let vert = self.edge_vert(e);
        // T-3106: street tram track runs at ground level over the bridge its street has
        let street = self.edge_kind[e as usize] == TrackKind::StreetTram;
        for w in self.edge_water(e).iter().filter(|_| !street) {
            // Ground level over water: anything nearer the ground than half a level.
            let mut s = w[0];
            while s <= w[1] {
                if geom::height_at(vert, s).abs() < LEVEL_H / 2.0 {
                    out.push(Issue::GroundOverWater { edge: e, s });
                    break;
                }
                s += WATER_STEP / 2.0;
            }
        }
        if !self.edge_water(e).is_empty() && !self.edge_crossover[e as usize] && self.bridged_water_through(e) > WATER_SPAN_MAX {
            out.push(Issue::WaterTooLong { edge: e });
        }
    }

    /// The parts of an edge's water spans that are not bored tunnel (level -1 or above), as
    /// chainage intervals sampled every `BRIDGED_STEP` (T-1930).
    pub(super) fn bridged_water(&self, e: u32) -> Vec<[f64; 2]> {
        const BRIDGED_STEP: f64 = 25.0;
        let vert = self.edge_vert(e);
        let mut out: Vec<[f64; 2]> = vec![];
        for w in self.edge_water(e) {
            let n = ((w[1] - w[0]) / BRIDGED_STEP).ceil().max(1.0) as usize;
            let step = (w[1] - w[0]) / n as f64;
            let mut open: Option<f64> = None;
            for j in 0..n {
                let bridged = cost::level_of(geom::height_at(vert, w[0] + (j as f64 + 0.5) * step)) >= -1;
                match (bridged, open) {
                    (true, None) => open = Some(w[0] + j as f64 * step),
                    (false, Some(s0)) => {
                        out.push([s0, w[0] + j as f64 * step]);
                        open = None;
                    }
                    _ => {}
                }
            }
            if let Some(s0) = open {
                out.push([s0, w[1]]);
            }
        }
        out
    }

    /// The longest stretch of viaduct or cut and cover over unbroken water that runs through edge
    /// `e`, m, counting the same stretch on the edges meeting it at a node in the water (T-1930).
    /// Stops adding past `WATER_SPAN_MAX`.
    pub(super) fn bridged_water_through(&self, e: u32) -> f64 {
        const TOL: f64 = 1.0;
        let len = self.edge_len[e as usize];
        let mut best = 0.0f64;
        for r in self.bridged_water(e) {
            let mut total = r[1] - r[0];
            for (which, touches) in [(0u32, r[0] <= TOL), (1, r[1] >= len - TOL)] {
                if touches && total <= WATER_SPAN_MAX {
                    total += self.bridged_water_beyond(e, which, &mut vec![e], WATER_SPAN_MAX - total);
                }
            }
            best = best.max(total);
        }
        best
    }

    /// The most water run an end of edge `e` can add, m: of the other edges at that end's node, the
    /// one whose run from the node is longest, through its far end in turn where it spans the edge.
    /// `room` is how much more matters.
    pub(super) fn bridged_water_beyond(&self, e: u32, which: u32, seen: &mut Vec<u32>, room: f64) -> f64 {
        const TOL: f64 = 1.0;
        let node = self.end_node(e, which) as usize;
        let mut best = 0.0f64;
        for &c in self.node_ports[node].ends() {
            let (o, ow) = (c >> 1, c & 1);
            if o == e || seen.contains(&o) || self.edge_crossover[o as usize] || !self.edge_ok(o) {
                continue;
            }
            let olen = self.edge_len[o as usize];
            let Some(r) = self.bridged_water(o).into_iter().find(|r| if ow == 0 { r[0] <= TOL } else { r[1] >= olen - TOL }) else { continue };
            let mut total = r[1] - r[0];
            if total < room && r[0] <= TOL && r[1] >= olen - TOL {
                seen.push(o);
                total += self.bridged_water_beyond(o, 1 - ow, seen, room - total);
                seen.pop();
            }
            best = best.max(total);
            if best >= room {
                break;
            }
        }
        best
    }

    pub(super) fn check_node(&self, n: u32, out: &mut Vec<Issue>) {
        let i = n as usize;
        if !self.inside_world(self.node_x[i], self.node_y[i]) {
            out.push(Issue::OutsideWorld { x: self.node_x[i], y: self.node_y[i] });
        }
        let p = &self.node_ports[i];
        let h = self.node_heading[i];
        for (k, &c) in p.ends().iter().enumerate() {
            let (e, which) = (c >> 1, c & 1);
            let pcs = self.edge_pieces(e);
            if pcs.is_empty() {
                continue;
            }
            let th = if which == 0 { geom::pos_at(pcs, 0.0).2 } else { geom::pos_at(pcs, self.edge_len[e as usize]).2 + PI };
            let d = geom::wrap(th - h);
            let off = if p.side[k] == 1 { d.abs() } else { PI - d.abs() };
            if off > HEADING_TOL {
                out.push(Issue::NodeHeading { node: n, edge: e });
            }
        }
        // T-3378: a busway joins only busways, and holds no station (a BRT station stands beside it)
        let busways = p.ends().iter().filter(|&&c| self.edge_busway(c >> 1)).count();
        if busways > 0 && busways < p.n as usize {
            out.push(Issue::BuswayJoin { node: n });
        }
        if busways > 0 && self.platform_len(i as u32) > 0 && self.station_berth(i as u32).is_none() && self.station_road(i as u32).is_none() {
            out.push(Issue::BuswayStation { node: n });
        }
        // T-3889: tram track joins rail, but not at a station, whose kind (tram stop or rail station) is
        // its track's: drawing on from one, or deleting one kind beside it, would change a line's kind
        if self.platform_len(i as u32) > 0 && self.station_berth(i as u32).is_none() {
            let mut fam = p.ends().iter().map(|&c| self.edge_tram(c >> 1));
            if let Some(f0) = fam.next() {
                if fam.any(|f| f != f0) {
                    out.push(Issue::StationFamily { node: n });
                }
            }
        }
        // Two ends leaving the same way with nothing behind is a harmless fork (e.g. a junction
        // whose stem was removed); a station must have its platform track run through.
        if p.n >= 2 && self.platform_len(i as u32) > 0 {
            let b = p.side[..p.n as usize].iter().filter(|&&s| s == 1).count();
            if b == 0 || b == p.n as usize {
                out.push(Issue::NodeOneSided { node: n });
            }
        }
        if self.platform_len(i as u32) > 0 {
            self.check_station(n, out);
            // T-4033, T-4035: where platforms go by the node's axis (`stop_point` by the side a train comes from) no
            // piece there runs two tracks one way; where they name their tracks by slot, the pieces there have the
            // same tracks, each slot carried on as itself, and the slot is there
            let by_slot = self.by_track(n);
            let counts: Vec<usize> = p.ends().iter().map(|&c| self.edge_recs[(c >> 1) as usize].recs().len()).collect();
            let slots_ok = counts.windows(2).all(|w| w[0] == w[1])
                && self.station_platforms(n).iter().flatten().all(|q| matches!(q.at, Some(PlatformAt::Slot(s)) if counts.first().is_some_and(|&c| (s as usize) < c)));
            if let Some(&c) = p.ends().iter().find(|&&c| (!by_slot && self.edge_recs[(c >> 1) as usize].shares_a_way(self.right_hand)) || (by_slot && !slots_ok)) {
                out.push(Issue::Tracks { edge: c >> 1 });
            }
        }
    }

    /// The node sequence of a line's path, or the first problem with it.
    pub fn check_line(&self, l: u32) -> Result<Vec<u32>, Issue> {
        if let Some(r) = self.line_bus.get(l as usize).and_then(|b| b.as_ref()) {
            return if super::bus::route_ok(self, &r.points, &r.kinds) { Ok(vec![]) } else { Err(Issue::LinePath { line: l }) };
        }
        if let Some(r) = self.line_ferry.get(l as usize).and_then(|f| f.as_ref()) {
            return super::ferry::check(self, l, self.line_stops(l), r).map(|_| vec![]);
        }
        self.check_route_back(l, self.line_stops(l), self.line_path(l), self.line_runs_once(l), self.kept_back(l))
    }

    /// T-3954: the return run line `l` keeps (`line_back`), while it still runs: one an edit broke counts for nothing
    /// (the line's return is then worked out, as before it was kept) until `TrackWorld::back_ops` replaces it.
    pub fn kept_back(&self, l: u32) -> Option<&RoutedBack> {
        self.line_back.get(l as usize).and_then(|b| b.as_ref()).filter(|b| self.kept_back_runs(b))
    }

    /// T-3954: a kept return run (`line_back`) still runs: every entry on live track its way, each into the next by a
    /// move or turn its node holds.
    fn kept_back_runs(&self, b: &RoutedBack) -> bool {
        !b.path.is_empty()
            && b.path.iter().all(|&p| self.edge_ok(path_edge(p)) && self.dir_ok(p))
            && b.path.windows(2).all(|w| self.path_nodes(w[0]).1 == self.path_nodes(w[1]).0 && (self.move_ok(w[0], w[1]) || self.turn_ok(w[0], w[1])))
    }

    /// `check_line` for a rail line's stops and path not yet on a line (`once`: it runs its path once
    /// round, one way); `l` names the line in the issue (T-3333: a twin is checked before it is made).
    pub fn check_route(&self, l: u32, stops: &[u32], path: &[PathEntry], once: bool) -> Result<Vec<u32>, Issue> {
        self.check_route_back(l, stops, path, once, None)
    }

    /// `check_route` with the return run the line keeps (`kept`), checked as it is rather than worked out.
    fn check_route_back(&self, l: u32, stops: &[u32], path: &[PathEntry], once: bool, kept: Option<&RoutedBack>) -> Result<Vec<u32>, Issue> {
        if stops.len() < 2 && path.is_empty() {
            if stops.iter().all(|&s| self.node_ok(s) && self.platform_len(s) > 0) { return Ok(stops.to_vec()); }
            return Err(Issue::LineStops { line: l });
        }
        if path.is_empty() {
            return Err(Issue::LinePath { line: l });
        }
        if stops.len() < 2 || stops.windows(2).any(|w| w[0] == w[1]) {
            return Err(Issue::LineStops { line: l });
        }
        for &p in path {
            if !self.edge_ok(path_edge(p)) || !self.dir_ok(p) || self.edge_busway(path_edge(p)) {
                return Err(Issue::LinePath { line: l });
            }
        }
        if self.path_tram(path) && !self.stops_tram(stops) {
            return Err(Issue::TramTrack { line: l });
        }
        let mut nodes = Vec::with_capacity(path.len() + 1);
        nodes.push(self.path_nodes(path[0]).0);
        for k in 0..path.len() {
            let (from, to) = self.path_nodes(path[k]);
            if k > 0 {
                let prev = path[k - 1];
                if self.path_nodes(prev).1 != from {
                    return Err(Issue::LinePath { line: l });
                }
                // Through a node: a move or turn move its table holds (turns only at a station or a
                // bare track end, T-797; that a turn falls on a stop is checked below).
                if self.port_side(path_edge(prev), 1 - path_dir(prev)).is_none() || !(self.turn_ok(prev, path[k]) || self.move_ok(prev, path[k])) {
                    return Err(Issue::LinePath { line: l });
                }
            }
            nodes.push(to);
        }
        if self.stops_at_anchors(stops) {
            // (a terminus may be an anchor on the path's first or last piece)
            let sn = self.stop_nodes_for(path, stops);
            if stops[0] != sn.nodes[0] || *stops.last().unwrap() != *sn.nodes.last().unwrap() || stops.iter().any(|&s| !self.node_ok(s) || self.platform_len(s) == 0) {
                return Err(Issue::LineStops { line: l });
            }
            return self.check_anchor_stops(l, stops, path, once, kept).map(|_| nodes);
        }
        if stops[0] != nodes[0] || *stops.last().unwrap() != *nodes.last().unwrap() {
            return Err(Issue::LineStops { line: l });
        }
        if stops.iter().any(|&s| !self.node_ok(s) || self.platform_len(s) == 0) {
            return Err(Issue::LineStops { line: l });
        }
        let turns = self.stop_reversals(path);
        let ones = self.line_ones(l);
        let Some((at, _)) = self.match_run(&nodes, stops, &turns, ones, path) else {
            return Err(if turns.is_empty() { Issue::LineStops { line: l } } else { Issue::LinePath { line: l } });
        };
        // the return run goes round one-way track when the path back is against it (T-3094), and each
        // run stops at the platform on its own track (T-3348)
        let back = if once { None } else {
            let b = match kept {
                Some(k) => Some((k.stops.clone(), k.path.clone())),
                None => self.back_run_with(stops, path, ones, self.line_picks(l)),
            };
            match b {
                Some(b) => Some(b),
                None => return Err(Issue::NoWayBack { line: l }),
            }
        };
        let fwd = self.fwd_stops_of(stops, path, ones, self.line_picks(l));
        let one = |s: &[u32]| s.iter().any(|&s| self.one_side(s).is_some() || self.by_track(s));
        if one(stops) || one(&fwd) || back.as_ref().is_some_and(|b| one(&b.0)) {
            let at = if fwd == stops { at } else { self.match_run(&nodes, &fwd, &turns, ones, path).map(|m| m.0).ok_or(Issue::LinePath { line: l })? };
            self.check_one_track(l, stops, path, &at, back.as_ref().map(|b| (&b.0[..], &b.1[..])))?;
        }
        Ok(nodes)
    }

    /// T-4035: `check_route_back`'s matching where a stop is an anchor (a station off the track, between its piece's
    /// nodes): on each run's `stop_nodes_for` (a terminus may be one), and each stop stopped at by at least one run, its
    /// ends by both (as `check_one_track`, on any station whose platforms name their tracks or a one-track station).
    fn check_anchor_stops(&self, l: u32, stops: &[u32], path: &[PathEntry], once: bool, kept: Option<&RoutedBack>) -> Result<(), Issue> {
        let ones = self.line_ones(l);
        let passes = |stops: &[u32], path: &[PathEntry]| -> Option<Vec<bool>> {
            let sn = self.stop_nodes_for(path, stops);
            let must = self.stop_turns(&sn, path);
            let (at, _) = self.match_run(&sn.nodes, stops, &must, ones, &sn.arr)?;
            Some(at.iter().map(|&k| {
                let n = sn.nodes[k];
                if self.one_side(n).is_none() && !self.by_track(n) {
                    return false;
                }
                let x = if k > 0 { sn.arr[k - 1] } else { path[0] };
                let side = if self.anchor_of(n).is_some() { Some(0) } else if k > 0 { self.arrive_side(x) } else { self.port_side(path_edge(x), path_dir(x)) };
                let t = self.track_of(x).unwrap_or(crate::track::compile::TrackId(u32::MAX));
                side.and_then(|s| self.stop_point(n, s, t)).is_none()
            }).collect())
        };
        let fwd = passes(stops, path).ok_or(Issue::LineStops { line: l })?;
        let rev = if once { None } else {
            let (rs, b) = match kept {
                Some(k) => (k.stops.clone(), k.path.clone()),
                None => self.back_run_with(stops, path, ones, self.line_picks(l)).ok_or(Issue::NoWayBack { line: l })?,
            };
            let mut r = passes(&rs, &b).ok_or(Issue::NoWayBack { line: l })?;
            r.reverse();
            Some(r)
        };
        let n = stops.len();
        for j in 0..n {
            let end = j == 0 || j + 1 == n;
            let passed = fwd[j] && rev.as_ref().map_or(true, |r| r[j]);
            if passed || (end && (fwd[j] || rev.as_ref().is_some_and(|r| r[j]))) {
                return Err(Issue::OneTrackStop { line: l, node: stops[j] });
            }
        }
        Ok(())
    }

    /// T-3332: a line's stops at one-track stations on double track: each stopped at by at least one of
    /// its runs, and its ends (a loop's first stop too) arrived at on the platform's track. `at`
    /// places run 0's stop nodes on `path`; `back` is run 1's stop nodes in its order and its path
    /// (T-3348).
    pub(super) fn check_one_track(&self, l: u32, stops: &[u32], path: &[PathEntry], at: &[usize], back: Option<(&[u32], &[PathEntry])>) -> Result<(), Issue> {
        let circle = self.loop_kind(stops, path) == LoopKind::Circle;
        let idx: Vec<u32> = at.iter().map(|&k| k as u32).collect();
        let fwd = self.run_passes(path, &idx, circle);
        let rev = match back {
            Some((rs, b)) => {
                let nodes: Vec<u32> = std::iter::once(self.path_nodes(b[0]).0).chain(b.iter().map(|&p| self.path_nodes(p).1)).collect();
                let ra = self.match_run(&nodes, rs, &self.stop_reversals(b), self.line_ones(l), b).map(|m| m.0).ok_or(Issue::LinePath { line: l })?;
                let mut r = self.run_passes(b, &ra.into_iter().map(|k| k as u32).collect::<Vec<_>>(), circle);
                r.reverse();
                Some(r)
            }
            None => None,
        };
        let n = stops.len();
        let turns = self.path_reversals(path);
        for j in 0..n {
            // a turn back partway arrives on the same track both ways
            let end = j == 0 || j + 1 == n || turns.contains(&at[j]);
            let passed = fwd[j] && rev.as_ref().map_or(true, |r| r[j]);
            if passed || (end && (fwd[j] || rev.as_ref().is_some_and(|r| r[j]))) {
                return Err(Issue::OneTrackStop { line: l, node: stops[j] });
            }
        }
        Ok(())
    }

    /// Whether a path turns back between entries `a` and `b`: it arrives at their node and leaves
    /// on the same side (T-797).
    pub fn turns_back(&self, a: PathEntry, b: PathEntry) -> bool {
        let arr = self.port_side(path_edge(a), 1 - path_dir(a));
        arr.is_some() && arr == self.port_side(path_edge(b), path_dir(b))
    }

    /// The indices into a path's node list (`path.len() + 1` nodes) where it turns back.
    pub fn path_reversals(&self, path: &[PathEntry]) -> Vec<usize> {
        (1..path.len()).filter(|&k| self.turns_back(path[k - 1], path[k])).collect()
    }

    /// A track end with no station (T-797 B3): a train may reverse there without stopping for
    /// riders, as in a headshunt. T-3541: an end of constructed track with only blueprint beyond
    /// it is still one, so blueprint drawn on from it never moves a running line's turn there.
    pub fn bare_end(&self, n: u32) -> bool {
        self.platform_len(n) == 0 && self.turn_end(n)
    }

    /// T-3595: a track end, station or not (one constructed end, as `bare_end`): a train may turn back
    /// there without stopping. A station there that is no stop of the line is run into and out of;
    /// building on from a loose end to a station so never leaves a line with nowhere to turn.
    pub fn turn_end(&self, n: u32) -> bool {
        let p = &self.node_ports[n as usize];
        p.n == 1 || (p.n > 1 && self.built_ports(n) == 1)
    }

    /// `path_reversals` that must fall on a stop: all but those at a track end (`turn_end`), where a
    /// train turns back whether the line stops there or not.
    pub fn stop_reversals(&self, path: &[PathEntry]) -> Vec<usize> {
        self.path_reversals(path).into_iter().filter(|&k| !self.turn_end(self.path_nodes(path[k]).0)).collect()
    }

    /// What kind of loop stops and a path make (T-798).
    pub fn loop_kind(&self, stops: &[u32], path: &[PathEntry]) -> LoopKind {
        match (stops.first(), stops.last(), path.first(), path.last()) {
            (Some(a), Some(b), Some(&p0), Some(&p1)) if stops.len() >= 3 && a == b => {
                if self.turns_back(p1, p0) { LoopKind::Balloon } else { LoopKind::Circle }
            }
            _ => LoopKind::None,
        }
    }

    pub fn line_loop(&self, l: u32) -> LoopKind {
        self.loop_kind(self.line_stops(l), self.line_path(l))
    }

    /// Where a line's trains reverse: partway, and where a balloon loop closes.
    pub fn turn_count(&self, stops: &[u32], path: &[PathEntry]) -> usize {
        self.path_reversals(path).len() + (self.loop_kind(stops, path) == LoopKind::Balloon) as usize
    }

    // ---------------------------------------------------------------- cost
}
