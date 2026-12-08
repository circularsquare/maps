//! Validation of edges, nodes, stations and routes, and turns.

use super::*;
use crate::track::derived::DEntry;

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
        // T-4035 / T-5722: build one platform-cover index for anchors in reach so `check_anchor` checks overlaps from
        // the map (1 Dijkstra + A walks) and skips anchors whose walk misses `scope`.
        let mut scope: Vec<u32> = edges.to_vec();
        for &n in nodes {
            if self.node_ok(n) {
                scope.extend(self.node_ports[n as usize].ends().iter().map(|&c| c >> 1));
                if let Some((pe, _)) = self.anchor_of(n) {
                    scope.push(pe);
                }
            }
        }
        let near = self.anchors_near(&scope);
        let idx = self.platform_index(&near);
        for &n in nodes {
            if self.node_ok(n) {
                self.check_node_with(n, Some(&idx), &mut out);
            }
        }
        if !near.is_empty() {
            let scope_set: std::collections::HashSet<u32> = scope.into_iter().collect();
            for &n in &near {
                if self.node_ok(n) && !nodes.contains(&n) && idx.touches(self, n, &scope_set) {
                    self.check_node_with(n, Some(&idx), &mut out);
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

    /// Validate only the named edges, nodes and lines, without `anchors_near` fan-out (for checking whether a refused
    /// sketch's specific issues were already present).
    #[cfg(feature = "track-api")]
    pub(crate) fn validate_only(&self, edges: &[u32], nodes: &[u32], lines: &[u32]) -> Vec<Issue> {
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
                self.check_node_with(n, None, &mut out);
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
                if geom::low_over_water(vert, s) {
                    out.push(Issue::GroundOverWater { edge: e, s });
                    break;
                }
                s += WATER_STEP / 2.0;
            }
        }
        if !self.edge_water(e).is_empty() && self.bridged_water_through(e) > WATER_SPAN_MAX {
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
                let bridged = cost::level_of(geom::height_at(vert, w[0] + (j as f64 + 0.5) * step)).whole() >= -1;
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
            if o == e || seen.contains(&o) || !self.edge_ok(o) {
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

    /// The longest unbroken stretch of water along a run's derived edges at any level (bridge or
    /// tunnel, bored tunnels included), m (T-2150). Reversing mid-run breaks the stretch.
    pub fn run_water_m(&self, segs: &[DEntry]) -> f64 {
        const TOL: f64 = 1.0;
        let mut best = 0.0f64;
        let mut cur = 0.0f64;
        let mut prev: Option<DEntry> = None;
        for &seg in segs {
            if prev.is_some_and(|p| self.d_turns_back(p, seg)) {
                cur = 0.0;
            }
            prev = Some(seg);
            let d = seg.edge();
            if !self.d_live(d) {
                cur = 0.0;
                continue;
            }
            let e = self.d_piece(d);
            let (w0, w1, _) = self.d_window(d);
            let seg_len = w1 - w0;
            if seg_len <= 0.0 {
                continue;
            }
            let water = self.edge_water(e);
            if water.is_empty() {
                cur = 0.0;
                continue;
            }
            let rev = seg.dir() != 0;
            let mut touched_end = false;
            let mut first = true;
            let mut step = |raw: [f64; 2]| {
                if raw[1] <= w0 || raw[0] >= w1 {
                    return;
                }
                let a = raw[0].max(w0);
                let b = raw[1].min(w1);
                let (u0, u1) = if rev { (w1 - b, w1 - a) } else { (a - w0, b - w0) };
                if first && u0 <= TOL {
                    cur += u1 - u0;
                } else {
                    cur = u1 - u0;
                }
                first = false;
                best = best.max(cur);
                touched_end = u1 >= seg_len - TOL;
            };
            if rev {
                for &w in water.iter().rev() {
                    step(w);
                }
            } else {
                for &w in water.iter() {
                    step(w);
                }
            }
            if !touched_end {
                cur = 0.0;
            }
        }
        best
    }

    pub(super) fn check_node_with(&self, n: u32, idx: Option<&stations::PlatformIndex>, out: &mut Vec<Issue>) {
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
            self.check_station(n, idx, out);
            // T-4033, T-4035: where platforms go by the node's axis (`stop_point` by the side a train comes from) no
            // piece there runs two tracks one way; where they name their tracks by slot, the pieces there have the
            // same tracks, each slot carried on as itself, and the slot is there
            let by_slot = self.by_track(n);
            let counts: Vec<usize> = p.ends().iter().map(|&c| self.edge_recs[(c >> 1) as usize].recs().len()).collect();
            let slots_ok = counts.windows(2).all(|w| w[0] == w[1])
                && self.node_platforms(n).all(|(_, q)| matches!(q.at(), Some(PlatformAt::Slot(s)) if counts.first().is_some_and(|&c| (s as usize) < c)));
            if let Some(&c) = p.ends().iter().find(|&&c| (!by_slot && self.piece_shares_a_way(c >> 1)) || (by_slot && !slots_ok)) {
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
        let res = self.check_route_with(l, self.line_stops(l), self.line_path(l), self.line_runs_once(l), self.line_back.get(l as usize).and_then(|b| b.as_ref()), self.line_rules(l), self.line_picks(l))?;
        if !self.line_path(l).is_empty() && !self.pinned_open(l) {            return Err(Issue::LinePath { line: l });
        }
        Ok(res)
    }

    /// T-5416 / T-5417: whether every Pinned stop of line `l` still has its platform. A Pinned stop is never moved: one
    /// whose platform is gone (but not deleted, which drops the stop) leaves the line broken.
    pub(crate) fn pinned_open(&self, l: u32) -> bool {
        // a run's first stop is where it leaves from, which on a one-way track no train arrives at from that side
        let ok = |k: usize, rs: &crate::track::runs::RunStop, pl: u8| {
            if k == 0 {
                self.station_places(rs.node).contains(&pl) && self.is_station(rs.node)
            } else {
                self.exact_plat_exists((rs.node, rs.side, pl))
            }
        };
        self.line_runs(l).iter().all(|run| {
            run.iter().enumerate().all(|(k, rs)| !(rs.is_pinned() && rs.side < 2) || rs.place.map_or(true, |pl| ok(k, rs, pl)))
        })
    }

    /// Whether a train runs from path entry `a` into `b` at the node between them: a move or turn move its table
    /// holds (turns only at a station or a bare track end, T-797), or a stub turn's (T-5415). Every step of a line's
    /// cycle is one.
    pub fn steps_on(&self, a: PathEntry, b: PathEntry) -> bool {
        self.path_nodes(a).1 == self.path_nodes(b).0 && self.arrive_side(a).is_some() && (self.move_ok(a, b) || self.turn_ok(a, b) || self.stub_move_ok(a, b))
    }

    /// `check_route_with` for a route not yet laid (a share, a via or platform candidate), where runs that
    /// only fail to join into a cycle pass: the turnback pass (`run_line_turnbacks`) closes it, and the line's own
    /// strict check stays the guard. A return run that exists is the only way past the earlier `NoWayBack`.
    pub fn check_route_mendable(&self, l: u32, stops: &[u32], path: &[PathEntry], once: bool, rules: StopRules, picks: &[(u32, u32)]) -> Result<(), Issue> {
        match self.check_route_with(l, stops, path, once, None, rules, picks) {
            Err(Issue::NoWayBack { .. }) if !once && self.back_run_with(stops, path, rules, picks).is_some() => Ok(()),
            r => r.map(|_| ()),
        }
    }

    /// Check one run (forward or stored return): stops are stations with no adjacent duplicate, path entries are live
    /// non-busway tracks open to the line (`tram`: line has a tram stop), consecutive entries step on, ends match, and
    /// stops match the path under `rules`.
    fn check_run(&self, l: u32, stops: &[u32], path: &[PathEntry], rules: StopRules, tram: bool) -> Result<(Vec<u32>, Vec<usize>, Vec<usize>), Issue> {
        // T-4374: each problem with the stops is its own issue, so a refusal says which
        if let Some(&s) = stops.iter().find(|&&s| !self.node_ok(s) || self.platform_len(s) == 0) {
            return Err(Issue::StopNotStation { line: l, node: s });
        }
        if let Some(w) = stops.windows(2).find(|w| w[0] == w[1]) {
            return Err(Issue::StopTwice { line: l, node: w[0] });
        }
        if path.is_empty() {
            return Err(Issue::LinePath { line: l });
        }
        if stops.len() < 2 {
            return Err(Issue::LineStops { line: l });
        }
        for &p in path {
            // (a track of its piece running its way, and the part it names there)
            if !self.edge_ok(path_edge(p)) || self.entry_d(p).is_none() || self.edge_busway(path_edge(p)) {
                return Err(Issue::LinePath { line: l });
            }
        }
        if self.path_tram(path) && !tram {
            return Err(Issue::TramTrack { line: l });
        }
        if path.windows(2).any(|w| !self.steps_on(w[0], w[1])) {
            return Err(Issue::LinePath { line: l });
        }
        let mut nodes = Vec::with_capacity(path.len() + 1);
        nodes.push(self.path_nodes(path[0]).0);
        nodes.extend(path.iter().map(|&p| self.path_nodes(p).1));
        if stops[0] != nodes[0] || *stops.last().unwrap() != *nodes.last().unwrap() {
            return Err(Issue::StopsOffPath { line: l });
        }
        let turns = self.stop_reversals(path);
        let Some((at, _)) = self.match_run(&nodes, stops, &turns, rules, path) else {
            return Err(if turns.is_empty() { Issue::StopsOffPath { line: l } } else { Issue::LinePath { line: l } });
        };
        Ok((nodes, at, turns))
    }

    /// `check_line` for a rail line's stops and path, with `back` checked as stored when `Some` and worked out when
    /// `None` (`once`: it runs its path once round, one way; `l` names the line in the issue).
    #[allow(clippy::too_many_arguments)]
    pub fn check_route_with(&self, l: u32, stops: &[u32], path: &[PathEntry], once: bool, back: Option<&RoutedBack>, rules: StopRules, picks: &[(u32, u32)]) -> Result<Vec<u32>, Issue> {
        if stops.len() < 2 && path.is_empty() {
            if let Some(&s) = stops.iter().find(|&&s| !self.node_ok(s) || self.platform_len(s) == 0) {
                return Err(Issue::StopNotStation { line: l, node: s });
            }
            return Ok(stops.to_vec());
        }
        let tram = self.stops_tram(stops) || back.is_some_and(|k| self.stops_tram(&k.stops));
        let (nodes, at, turns) = self.check_run(l, stops, path, rules, tram)?;
        // T-4772 (b4): a loop arrives at its first stop on the platform it leaves from, where two or more serve that way
        if stops_loop_kind(stops, self.line_balloon(l)) == LoopKind::Circle && !self.closes_on_track(path[0], path[path.len() - 1]) {
            return Err(Issue::LinePath { line: l });
        }
        // the return run goes round one-way track when the path back is against it (T-3094), and each
        // run stops at the platform on its own track (T-3348)
        let back = if once { None } else {
            let b = match back {
                Some(k) => {
                    self.check_run(l, &k.stops, &k.path, rules, tram)?;
                    Some((k.stops.clone(), k.path.clone()))
                }
                None => self.back_run_with(stops, path, rules, picks),
            };
            match b {
                Some(b) => Some(b),
                None => return Err(Issue::NoWayBack { line: l }),
            }
        };
        let fwd = self.fwd_stops_of(stops, path, rules, picks);
        let one = |s: &[u32]| s.iter().any(|&s| self.one_side(s).is_some() || self.by_track(s));
        if one(stops) || one(&fwd) || back.as_ref().is_some_and(|b| one(&b.0)) {
            let at = if fwd == stops { at } else { self.match_run(&nodes, &fwd, &turns, rules, path).map(|m| m.0).ok_or(Issue::LinePath { line: l })? };
            self.check_one_track(l, stops, path, &at, back.as_ref().map(|b| (&b.0[..], &b.1[..])), rules)?;
        }
        // an open line is one cycle, each run stepping on into the other at both ends (after the one-track
        // check, whose issue says more)
        if let Some(b) = back.as_ref().filter(|_| !self.cycle_lenient && !stops_closed(stops)) {
            if !self.runs_join(path, &b.1) {
                return Err(Issue::NoWayBack { line: l });
            }
        }
        Ok(nodes)
    }

    /// Run 0 `path` and run 1 `back` close into one cycle: each run's last entry steps on into the other's first.
    pub fn runs_join(&self, path: &[PathEntry], back: &[PathEntry]) -> bool {
        match (path.first(), path.last(), back.first(), back.last()) {
            (Some(&p0), Some(&p1), Some(&b0), Some(&b1)) => self.steps_on(p1, b0) && self.steps_on(b1, p0),
            _ => false,
        }
    }

    /// T-3332: a line's stops at one-track stations on double track: each stopped at by at least one of
    /// its runs, and its ends (a loop's first stop too) arrived at on the platform's track. `at`
    /// places run 0's stop nodes on `path`; `back` is run 1's stop nodes in its order and its path
    /// (T-3348).
    pub(super) fn check_one_track(&self, l: u32, stops: &[u32], path: &[PathEntry], at: &[usize], back: Option<(&[u32], &[PathEntry])>, rules: StopRules) -> Result<(), Issue> {
        let circle = stops_loop_kind(stops, self.line_balloon(l)) == LoopKind::Circle;
        let idx: Vec<u32> = at.iter().map(|&k| k as u32).collect();
        let fwd = self.run_passes(path, &idx, circle);
        let rev_raw = match back {
            Some((rs, b)) => {
                let nodes: Vec<u32> = std::iter::once(self.path_nodes(b[0]).0).chain(b.iter().map(|&p| self.path_nodes(p).1)).collect();
                let ra = self.match_run(&nodes, rs, &self.stop_reversals(b), rules, b).map(|m| m.0).ok_or(Issue::LinePath { line: l })?;
                Some((rs, self.run_passes(b, &ra.into_iter().map(|k| k as u32).collect::<Vec<_>>(), circle)))
            }
            None => None,
        };
        let n = stops.len();
        let turns = self.path_reversals(path);
        if rev_raw.as_ref().is_some_and(|(rs, _)| rs.len() != n) || self.exact_asymmetric(l) {
            for j in 0..n {
                let end = j == 0 || j + 1 == n || turns.contains(&at[j]);
                let back_stops_here = rev_raw.as_ref().is_some_and(|(rs, r)| rs.iter().zip(r).any(|(&s, &p)| s == stops[j] && !p));
                if (fwd[j] && !back_stops_here) || (end && fwd[j]) {
                    return Err(Issue::OneTrackStop { line: l, node: stops[j] });
                }
            }
            if let Some((rs, r)) = &rev_raw {
                let rn = rs.len();
                for k in 0..rn {
                    let end = k == 0 || k + 1 == rn;
                    let fwd_stops_here = stops.iter().zip(&fwd).any(|(&s, &p)| s == rs[k] && !p);
                    if (r[k] && !fwd_stops_here) || (end && r[k]) {
                        return Err(Issue::OneTrackStop { line: l, node: rs[k] });
                    }
                }
            }
            return Ok(());
        }
        let rev = rev_raw.map(|(_, mut r)| {
            r.reverse();
            r
        });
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
    /// on the same side (T-797); at a cut (an anchor), onto its piece the other way.
    pub fn turns_back(&self, a: PathEntry, b: PathEntry) -> bool {
        let arr = self.arrive_side(a);
        arr.is_some() && arr == self.leave_side(b)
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

    /// T-5426: entry `p` arrives where a train may turn back: a track end (`turn_end`), or a station whose platform
    /// serves the track it arrives on from that side.
    pub fn turn_point(&self, p: PathEntry) -> bool {
        let n = self.path_nodes(p).1;
        self.turn_end(n) || self.arrive_side(p).zip(self.entry_track(p)).is_some_and(|(side, t)| self.stop_point(n, side, t).is_some())
    }

    /// T-5426 (notes/T-5424-T-5426.md section 3.3): station `n` cannot turn a train: no train arriving at one of its
    /// platforms has a turn move, a stub turn back, or a piece of 2+ tracks a crossover could be laid on (in practice
    /// a station on one-way single track). Such a run end lends its turnaround to one turn point next to it.
    pub fn turnless(&self, n: u32) -> bool {
        if !self.is_station(n) || self.turn_end(n) {
            return false;
        }
        let ends: Vec<(u32, u32)> = match self.cut_at(n) {
            Some((e, k)) => vec![(e, k), (e, k + 1)],
            None => self.node_ports[n as usize].ends().iter().map(|&c| (c >> 1, self.enter_part(c >> 1, c & 1))).collect(),
        };
        let mut arrive = ends.into_iter().flat_map(|(e, k)| self.piece_tracks(e).flat_map(move |t| (0..2).map(move |dir| with_part(self.track_entry(t, dir), k))));
        arrive.all(|p| {
            let on = self.path_nodes(p).1 == n && self.entry_d(p).is_some() && self.turn_point(p);
            !on || (self.edge_tracks[path_edge(p) as usize] < 2 && self.turns_from(p).next().is_none() && !self.stub_from(p).any(|q| self.turns_back(p, q)))
        })
    }

    /// `path_reversals` that must fall on a stop: all but those at a track end (`turn_end`), where a
    /// train turns back whether the line stops there or not.
    pub fn stop_reversals(&self, path: &[PathEntry]) -> Vec<usize> {
        self.path_reversals(path)
            .into_iter()
            .filter(|&k| !self.turn_end(self.path_nodes(path[k]).0) && !self.stub_move_ok(path[k - 1], path[k]))
            .collect()
    }

    /// L2: a lap over loop stops `stops` is a balloon lap when it turns back from its last
    /// entry into its first, or reverses on a stretch touching its first stop (before its first arrival at the second
    /// stop, or after its last departure from the last stop but one) anywhere but at a stop: a train turning on track
    /// behind its first stop is ending its run there. Any other lap is a circle. Used only to fill older saves once on
    /// load, to label a newly closed stop list (F11), and inside `LapMode::Either` / balloon search.
    pub fn lap_kind(&self, stops: &[u32], lap: &[PathEntry]) -> LoopKind {
        let (Some(&p0), Some(&p1)) = (lap.first(), lap.last()) else { return LoopKind::None };
        if !stops_closed(stops) {
            return LoopKind::None;
        }
        if self.turns_back(p1, p0) {
            return LoopKind::Balloon;
        }
        let first = stops[0];
        let first_seen = |r: std::ops::Range<usize>| r.into_iter().any(|j| self.path_nodes(lap[j]).1 == first);
        let by_first = self.by_first_stop(stops, lap);
        let touching = |k: usize| {
            by_first(k)
                && !stops.contains(&self.path_nodes(lap[k]).0)
                && (first_seen(0..k) || first_seen(k..lap.len() - 1))
        };
        if self.path_reversals(lap).into_iter().any(touching) { LoopKind::Balloon } else { LoopKind::Circle }
    }

    /// `(first_in, last_out)` in `path`: the first entry arriving at `stops[1]` and the last leaving `stops[n - 2]`,
    /// bounding the stretches touching `stops[0]` (`k <= first_in`) and `stops[n - 1]` (`k > last_out`).
    fn end_bounds(&self, stops: &[u32], path: &[PathEntry]) -> (usize, usize) {
        let (second, penult) = (stops[1], stops[stops.len() - 2]);
        let first_in = path.iter().position(|&p| self.path_nodes(p).1 == second).unwrap_or(path.len());
        let last_out = path.iter().rposition(|&p| self.path_nodes(p).0 == penult).unwrap_or(0);
        (first_in, last_out)
    }

    /// Whether node `k` of `lap` over loop stops `stops` (the node `lap[k]` leaves) lies on a stretch touching its first
    /// stop: before the lap first arrives at the second stop, or after it last leaves the last stop but one.
    pub fn by_first_stop(&self, stops: &[u32], lap: &[PathEntry]) -> impl Fn(usize) -> bool + use<> {
        let (first_in, last_out) = self.end_bounds(stops, lap);
        move |k| k <= first_in || k > last_out
    }

    /// T-5729: whether line `l` is stored as a balloon loop.
    pub fn line_balloon(&self, l: u32) -> bool {
        self.line_kind.get(l as usize).copied() == Some(LoopKind::Balloon)
    }

    pub fn line_loop(&self, l: u32) -> LoopKind {
        if !self.line_ok(l) || self.is_bus(l) || self.is_ferry(l) {
            return LoopKind::None;
        }
        stops_loop_kind(self.line_stops(l), self.line_balloon(l))
    }

    /// Internal reversals of a run (`1..path.len()`, matching `path_reversals`) that are a run end's own turn,
    /// priced as `route_cycle` prices them: a fresh tail turn leaving `stops[0]` without reversing there (`came_in`
    /// does not turn back into `path[0]`), or a turnaround lent by a `turnless` run end to a `turn_point` on a
    /// touching stretch. Empty for a circle lap. Note: where a cycle reverses at stop 0 and also on a tail,
    /// `route_cycle` frees the tail and charges the close +60 s whereas `end_turns` frees the close and leaves the
    /// tail partway; the totals match (pinned by `t5695_run_end_turnaround_counted_once`).
    pub fn end_turns(&self, stops: &[u32], path: &[PathEntry], kind: LoopKind, came_in: Option<PathEntry>) -> Vec<usize> {
        self.end_turns_on(stops, path, kind, came_in, &mut [false, false])
    }

    /// `end_turns` with `lent` (`[start_lent, end_lent]`) tracking which ends already lent their turnaround on the
    /// other run of an open cycle (`LENT0`/`LENT_K0` in `route_cycle`).
    pub fn end_turns_on(&self, stops: &[u32], path: &[PathEntry], kind: LoopKind, came_in: Option<PathEntry>, lent: &mut [bool; 2]) -> Vec<usize> {
        if kind == LoopKind::Circle || stops.len() < 2 || path.len() < 2 {
            return vec![];
        }
        let balloon = kind == LoopKind::Balloon;
        let came_in = if balloon { came_in.or_else(|| path.last().copied()) } else { came_in };
        let mut fresh = came_in.map_or(!self.turn_end(stops[0]), |p| !self.turns_back(p, path[0]));
        let mut lend_start = !lent[0] && self.turnless(stops[0]);
        let mut lend_end = !balloon && !lent[1] && self.turnless(stops[stops.len() - 1]);
        let (first_in, last_out) = self.end_bounds(stops, path);
        let mut out = vec![];
        for k in 1..path.len() {
            let (p, q) = (path[k - 1], path[k]);
            let node = self.path_nodes(p).1;
            if !self.turns_back(p, q) {
                fresh &= !stops.contains(&node);
                continue;
            }
            let off_stop = !stops.contains(&node);
            if fresh && off_stop && (self.turn_end(node) || self.platform_len(node) > 0) {
                out.push(k);
                fresh = false;
                lend_start = false;
                continue;
            }
            fresh = false;
            if !off_stop || !self.turn_point(p) {
                continue;
            }
            if balloon {
                if lend_start && (k <= first_in || k > last_out) {
                    out.push(k);
                    lend_start = false;
                    lent[0] = true;
                }
            } else if k <= first_in && k > last_out {
                if lend_start || lend_end {
                    out.push(k);
                    if lend_start { lent[0] = true; } else { lent[1] = true; }
                    lend_start = false;
                    lend_end = false;
                }
            } else if k <= first_in && lend_start {
                out.push(k);
                lend_start = false;
                lent[0] = true;
            } else if k > last_out && lend_end {
                out.push(k);
                lend_end = false;
                lent[1] = true;
            }
        }
        out
    }

    /// `end_turns_on` for both runs of an open line, sharing `lent` across the two runs.
    pub fn open_end_turns(&self, stops: [&[u32]; 2], paths: [&[PathEntry]; 2]) -> [Vec<usize>; 2] {
        let mut lent = [false, false];
        let et0 = self.end_turns_on(stops[0], paths[0], LoopKind::None, paths[1].last().copied(), &mut lent);
        lent.swap(0, 1);
        [et0, self.end_turns_on(stops[1], paths[1], LoopKind::None, paths[0].last().copied(), &mut lent)]
    }

    /// How many times `path` reverses partway: every internal reversal other than its run-end turns (`end_turns`),
    /// plus a wrap reversal on a circle lap.
    pub fn partway_reversals(&self, stops: &[u32], path: &[PathEntry], kind: LoopKind, came_in: Option<PathEntry>) -> usize {
        let wrap = usize::from(kind == LoopKind::Circle && path.first().zip(path.last()).is_some_and(|(&a, &b)| self.turns_back(b, a)));
        self.path_reversals(path).len().saturating_sub(self.end_turns(stops, path, kind, came_in).len()) + wrap
    }

    /// Total partway reversals across a line's two runs `[r0, r1]` (sharing `lent` across an open line's runs, or per
    /// lap for a loop).
    pub fn runs_partway_reversals(&self, runs: &crate::track::runs::Runs, paths: [&[PathEntry]; 2], balloon: bool) -> usize {
        let stops = [0, 1].map(|r| runs[r].iter().map(|s| s.node).collect::<Vec<u32>>());
        if crate::track::runs::exact_closed(&runs[0]) {
            let kind = if balloon { LoopKind::Balloon } else { LoopKind::Circle };
            (0..2).map(|r| self.partway_reversals(&stops[r], paths[r], kind, paths[r].last().copied())).sum()
        } else {
            let et = self.open_end_turns([&stops[0], &stops[1]], paths);
            self.path_reversals(paths[0]).len().saturating_sub(et[0].len())
                + self.path_reversals(paths[1]).len().saturating_sub(et[1].len())
        }
    }

    /// Where a line's trains reverse: partway, and where a balloon loop closes (each run end's turn counted once).
    pub fn turn_count(&self, l: u32, stops: &[u32], path: &[PathEntry]) -> usize {
        let kind = stops_loop_kind(stops, self.line_balloon(l));
        let came_in = match kind {
            LoopKind::Balloon => path.last().copied(),
            LoopKind::None if path == self.line_path(l) => self.back_run(l).and_then(|b| b.1.last().copied()),
            _ => None,
        };
        self.partway_reversals(stops, path, kind, came_in) + usize::from(kind == LoopKind::Balloon)
    }

    // ---------------------------------------------------------------- cost
}
