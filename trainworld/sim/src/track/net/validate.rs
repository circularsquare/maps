//! Validation of edges, nodes, stations and routes, and turns.

use super::*;
use crate::track::derived::DEntry;
use crate::track::runs::{both_stands, hop_targets, run_visits, serve_walk, stand_list, Stand, Visits};
use crate::track::shunt::Reversal;
use crate::track::tracks::LineOff;
use crate::track::vias::HopVia;
use std::borrow::Cow;
use std::collections::HashMap;

type WaterSpans = fn(&Network, u32) -> Cow<'_, [[f64; 2]]>;

struct WaterWalk<'a> {
    read: WaterSpans,
    root: (u32, Cow<'a, [[f64; 2]]>),
    spans: HashMap<u32, Cow<'a, [[f64; 2]]>>,
    path: Vec<(u32, u32)>,
    least_room: HashMap<(u32, u32), f64>,
    #[cfg(test)]
    steps: usize,
}

impl<'a> WaterWalk<'a> {
    fn new(e: u32, spans: Cow<'a, [[f64; 2]]>, read: WaterSpans) -> Self {
        Self {
            read, root: (e, spans), spans: HashMap::new(), path: vec![], least_room: HashMap::new(),
            #[cfg(test)]
            steps: 0,
        }
    }
}

/// `match_rows`' answer for a run: each row's place among its path's nodes, and whether the run stops there.
pub(super) type Placed = (Vec<usize>, Vec<bool>);
/// One way of a line for `missed_stops`.
pub(super) type Way<'a> = (&'a [u32], &'a [PathEntry], &'a Placed);

/// An end of an open line whose trains turn beyond its last stop: the way up to the stop, on from it to the turn, and back.
pub(crate) struct FarEnd<'a> {
    /// Empty where a turn before the stop would not do: trains go on past it before they stop, or have a waypoint to pass.
    pub approach: &'a [PathEntry],
    pub past: &'a [PathEntry],
    pub returning: &'a [PathEntry],
    /// The turn itself: the last of `past`, a shunt's legs, the first of `returning`.
    pub turn: &'a [PathEntry],
    pub reach: f64,
    /// Trains turn before they stop, not after.
    pub passed: bool,
    /// How far along `past` the last waypoint lies that they have to pass there, m; 0 without one.
    pub from: f64,
    past_m: f64,
}

impl FarEnd<'_> {
    /// Whether they turn over 450 m past the last thing they have to pass.
    pub fn is_far(&self) -> bool {
        self.past_m - self.from.max(self.reach) > crate::track::throat::THROAT_MAX_M
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Turn {
    RunEnd,
    Lent,
    AtStop,
    Bare,
}

impl Turn {
    pub(super) fn at_stop(end: bool) -> Self {
        if end { Self::RunEnd } else { Self::AtStop }
    }

    pub(super) fn covered(self) -> bool {
        matches!(self, Self::RunEnd | Self::Lent)
    }
}

/// The reversals of `turns` that stand no turnaround of their own.
fn covered_turns(turns: &[(usize, Turn)]) -> Vec<usize> {
    turns.iter().filter(|x| x.1.covered()).map(|x| x.0).collect()
}

const FRESH: u8 = 1;
const FRESH_USED0: u8 = 2;
const START: u8 = 4;
const END: u8 = 8;
const SEG: u8 = 16;

/// The two ends are relative to this run. A balloon has just one turnaround to lend.
pub(super) struct Lends {
    first: u8,
    last: u8,
    stops: usize,
}

impl Lends {
    pub(super) fn new(net: &Network, stops: &[u32], kind: LoopKind) -> Self {
        let first = if kind != LoopKind::Circle && stops.first().is_some_and(|&s| net.turnless(s)) { START } else { 0 };
        let last = match kind {
            LoopKind::Balloon => first,
            LoopKind::None if stops.last().is_some_and(|&s| net.turnless(s)) => END,
            _ => 0,
        };
        Self { first, last, stops: stops.len() }
    }

    pub(super) fn stretch(&self, next: usize) -> u8 {
        (if next == 1 { self.first } else { 0 }) | (if next + 1 == self.stops { self.last } else { 0 })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(super) struct TurnState(u8);

impl TurnState {
    /// Router start: the close decides stop 0's turnaround, except at a one-port node where every close reverses.
    pub(super) fn open(net: &Network, start: u32, can_start: bool) -> Self {
        Self(u8::from(can_start && net.port_count(start) != 1) * FRESH)
    }

    pub(super) fn depart(net: &Network, start: u32, first: PathEntry, can_start: bool, came_in: Option<PathEntry>, lent: [bool; 2]) -> Self {
        // Without a return path (`None`), only a track end is known to force a reversing arrival.
        let fresh = can_start && came_in.map_or_else(|| !net.turn_end(start), |p| !net.turns_back(p, first));
        Self((u8::from(fresh) * FRESH) | (u8::from(lent[0]) * START) | (u8::from(lent[1]) * END))
    }

    fn lent(self) -> [bool; 2] {
        [self.0 & START != 0, self.0 & END != 0]
    }

    pub(super) fn stopped(self, end: bool, rev: bool) -> Self {
        let mut bits = self.0 & (START | END | FRESH_USED0);
        if end {
            // The departing run sees the arriving run's ends in reverse order.
            bits = (bits & FRESH_USED0) | ((bits & START) << 1) | ((bits & END) >> 1);
            if !rev { bits |= FRESH; }
        }
        Self(bits)
    }

    pub(super) fn passed(self, own: bool) -> Self {
        if own { Self(self.0 & !FRESH) } else { self }
    }

    pub(super) fn can_lend(self, ends: u8) -> bool {
        self.0 & SEG == 0 && ends & !self.0 != 0
    }

    pub(super) fn needs_stop(self, ends: u8) -> bool {
        self.0 & FRESH != 0 || self.can_lend(ends)
    }

    pub(super) fn reverse(self, net: &Network, p: PathEntry, own: bool, shunt: bool, ends: u8, first: bool) -> (Turn, Self) {
        let mut bits = self.0 & !FRESH;
        if !own {
            if self.0 & FRESH != 0 && (shunt || net.turn_end(net.path_nodes(p).1) || (net.platform_len(net.path_nodes(p).1) > 0 && !net.unbuilt_ahead(p))) {
                bits |= ends & START;
                if first { bits |= FRESH_USED0; }
                return (Turn::RunEnd, Self(bits));
            }
            if self.can_lend(ends) && (shunt || net.turn_point(p)) {
                let free = ends & !self.0;
                return (Turn::Lent, Self(bits | SEG | (free & free.wrapping_neg())));
            }
        }
        (Turn::Bare, Self(bits))
    }

    /// If the first departure used stop 0's turnaround, a reversing close is a second turn.
    pub(super) fn close(self, rev: bool) -> Turn {
        if rev && self.0 & FRESH_USED0 != 0 { Turn::Bare } else { Turn::RunEnd }
    }
}

/// Whether a track `inward` m inside a curve of radius `r` is over half a standard pitch in and tighter than `min_r`.
fn inside_tight(r: f64, inward: f64, min_r: f64) -> bool {
    inward > TRACK_PITCH_M / 2.0 + 1e-6 && r - inward < min_r - 1e-6
}

impl Network {
    fn crossing_issue(&self, c: &Crossing) -> Issue {
        let overlap = c.kind == CrossKind::Overlap;
        if !overlap && !self.edge_kind[c.e1 as usize].crosses_flat(self.edge_kind[c.e2 as usize]) {
            return Issue::FlatCrossing { e1: c.e1, e2: c.e2 };
        }
        Issue::Crossing { e1: c.e1, e2: c.e2, x: c.x, y: c.y, overlap }
    }

    /// Problems with the given edges, nodes (with their stations) and lines, and the crossings of
    /// those edges. Empty = valid.
    pub fn validate(&self, edges: &[u32], nodes: &[u32], lines: &[u32]) -> Vec<Issue> {
        let mut out = vec![];
        for &e in edges {
            if self.edge_ok(e) {
                self.check_edge(e, &mut out);
            }
        }
        let mut flat_other: Vec<(u32, f64)> = vec![];
        for c in &self.crossings {
            let e1_in = edges.binary_search(&c.e1).is_ok();
            let e2_in = edges.binary_search(&c.e2).is_ok();
            if !e1_in && !e2_in {
                continue;
            }
            if !matches!(c.kind, CrossKind::Flat(_)) {
                out.push(self.crossing_issue(c));
            } else if e1_in != e2_in {
                // Both sides edited means the platform's own piece is in scope, so `check_anchor`/`check_station` covers it.
                flat_other.push(if e1_in { (c.e2, c.s2) } else { (c.e1, c.s1) });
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
        // Keep `scope` free of crossed unedited pieces so `check_node_with` does not re-check their stations' old crossings.
        let near = if flat_other.is_empty() {
            self.anchors_near(&scope)
        } else {
            let mut query = scope.clone();
            query.extend(flat_other.iter().map(|&(e, _)| e));
            self.anchors_near(&query)
        };
        let idx = self.platform_index(&near);
        for &(other, s) in &flat_other {
            for &(node, from, to, _) in idx.on_piece(other) {
                if stations::crossing_hits_span(s, from, to) {
                    out.push(Issue::TrackPlatformBlock { node });
                }
            }
            if self.edge_ok(other) {
                for (which, n) in [(0u32, self.edge_a[other as usize]), (1, self.edge_b[other as usize])] {
                    if let Some((a, b)) = self.node_platform_span(n, other, which) {
                        if stations::crossing_hits_span(s, a, b) {
                            out.push(Issue::TrackPlatformBlock { node: n });
                        }
                    }
                }
            }
        }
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

    /// Where on piece `edge` its fault `issue` is, plane metres: its corner, or the end of its ramp that is at fault.
    pub(crate) fn fault_place(&self, edge: u32, issue: GeomIssue) -> [f64; 2] {
        let ramp = |i: usize, end: usize| {
            let (x, y, _) = geom::pos_at(self.edge_pieces(edge), <[f64; 2]>::from(self.laid_ramps(edge)[i].span())[end]);
            [x, y]
        };
        let corner = |i: usize| {
            let c = self.edge_vertices(edge)[i];
            [c.x, c.y]
        };
        match issue {
            GeomIssue::ZeroLeg(i) | GeomIssue::Reversal(i) | GeomIssue::RadiusTooSmall(i) => corner(i),
            GeomIssue::LevelRange(0) => corner(0),
            GeomIssue::LevelRange(i) => ramp(i - 1, 1),
            GeomIssue::RampTooShort(i, _) => ramp(i, 0),
        }
    }

    /// Validate only the named edges, nodes and lines, without `anchors_near` fan-out (for checking whether a refused
    /// sketch's specific issues were already present).
    pub(crate) fn validate_only(&self, edges: &[u32], nodes: &[u32], lines: &[u32]) -> Vec<Issue> {
        let mut out = vec![];
        for &e in edges {
            if self.edge_ok(e) {
                self.check_edge(e, &mut out);
            }
        }
        for c in &self.crossings {
            if !matches!(c.kind, CrossKind::Flat(_)) && (edges.binary_search(&c.e1).is_ok() || edges.binary_search(&c.e2).is_ok()) {
                out.push(self.crossing_issue(c));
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
        let line = self.edge_line(e);
        let verts = &line.v;
        if let Some(p) = verts.iter().find(|p| !self.inside_world(p.x, p.y)) {
            out.push(Issue::OutsideWorld { x: p.x, y: p.y });
        }
        let spec = self.edge_kind[e as usize].spec();
        let f = geom::at_least(self.fit_shape(verts), spec.min_radius);
        for issue in f.issues.iter().copied().chain(heights::issues(line.from, &line.ramps, self.edge_ramps(e).floor, spec.lowest_level)) {
            out.push(Issue::Geom { edge: e, issue });
        }
        self.tight_track(e, &f, spec.min_radius, out);
        let vert = self.edge_vert(e);
        // T-3106: street tram track runs at ground level over the bridge its street has
        let street = self.edge_kind[e as usize] == TrackKind::StreetTram;
        // Each bank can shift half a sample in both the drawing and its cut pieces.
        let limit = SMALL_WATER_M + 2.0 * WATER_STEP;
        let wet = self.edge_water(e);
        if !street && !wet.is_empty() {
            let mut all = WaterWalk::new(e, wet.into(), |net, o| net.edge_water(o).into());
            for &w in wet {
                if let Some(s) = geom::low_wet(vert, &[w]).filter(|_| self.water_through(e, w, limit, &mut all) > limit) {
                    out.push(Issue::GroundOverWater { edge: e, s });
                }
            }
        }
        if !wet.is_empty() && self.bridge_too_long(e, &mut WaterWalk::new(e, self.bridged_water(e), Self::bridged_water)) {
            out.push(Issue::WaterTooLong { edge: e });
        }
        if spec.ring {
            if !self.edge_recs[e as usize].blueprint_nodes().is_empty() {
                out.push(Issue::Cable { edge: e, why: "Branch" });
            } else if !self.one_each_way(e) {
                out.push(Issue::Cable { edge: e, why: "Pair" });
            }
        }
    }

    /// T-8132: whether the crossover's own track, laid as a copy of `lo` to `hi` m of piece `e` with its track `off` m left
    /// of the centre line, would have a curve `check_edge` refuses.
    pub(crate) fn single_tight(&self, e: u32, [lo, hi]: [f64; 2], off: LineOff) -> bool {
        let min_r = self.edge_kind[e as usize].spec().min_radius;
        // (stored in cm, as the single will have it)
        let off = LineOff::from_cm(off.cm()).own_line_m();
        let tight = |p: &geom::Piece, r: f64| {
            p.k != 0.0 && p.turn() >= MIN_TURN && (r < min_r - 1e-6 || inside_tight(r, off * p.k.signum(), min_r))
        };
        // (cut only where the piece has such a curve there: legal track mostly has none; laid pieces keep no fitted
        // radius, so this first look takes their mean, some 0.01 mm off it)
        self.edge_pieces(e).iter().any(|p| p.s0 < hi && p.s0 + p.len > lo && tight(p, p.ground_radius()))
            && self.stretch_plan(e, lo, hi).is_ok_and(|line| {
                let f = geom::at_least(self.fit_shape(&line.v), min_r);
                f.issues.iter().any(|i| matches!(i, GeomIssue::RadiusTooSmall(_)))
                    || f.pieces.iter().enumerate().any(|(i, p)| tight(p, f.radius[f.piece_at_vertex[i] as usize]))
            })
    }

    /// Whether laying the ends `laid` again would bend a track tighter than `check_edge` allows, where it isn't yet.
    pub(crate) fn laid_tight(&self, laid: &crate::track::ends::LaidEnds) -> bool {
        let tight = |net: &Network, e: u32| {
            let min_r = net.edge_kind[e as usize].spec().min_radius;
            let mut out = vec![];
            net.tight_track(e, &geom::at_least(net.fit_shape(&net.edge_line(e).v), min_r), min_r, &mut out);
            out
        };
        let mut layout = self.spread_all();
        self.ease_over(&mut layout, laid);
        let pieces: std::collections::BTreeSet<u32> = laid.tracks.iter().map(|t| t.0 >> 1).collect();
        pieces.into_iter().any(|e| {
            let was = tight(self, e);
            self.in_layout(layout.clone(), |net| tight(net, e)).iter().any(|i| !was.contains(i))
        })
    }

    /// Any track more than half a standard pitch inside its piece's centre line must keep `min_r` itself.
    fn tight_track(&self, e: u32, f: &geom::Fit, min_r: f64, out: &mut Vec<Issue>) {
        let recs = self.edge_recs[e as usize].recs();
        let has_eases = !self.eases_laid(e).as_deref().unwrap_or_else(|| self.edge_recs[e as usize].eases()).is_empty();
        let mut s0 = 0.0;
        for (i, p) in f.pieces.iter().enumerate() {
            let s1 = s0 + p.len;
            if p.k != 0.0 && p.turn() >= MIN_TURN {
                let j = f.piece_at_vertex[i] as usize;
                if !f.issues.contains(&GeomIssue::RadiusTooSmall(j)) {
                    let (sign, r) = (p.k.signum(), f.radius[j]);
                    let tight = recs.iter().any(|rec| {
                        let mut inward = self.track_laid_at(e, rec.key, s0).own_line_m() * sign;
                        if has_eases {
                            inward = inward
                                .max(self.track_laid_at(e, rec.key, 0.5 * (s0 + s1)).own_line_m() * sign)
                                .max(self.track_laid_at(e, rec.key, s1).own_line_m() * sign);
                            let mut s = s0 + OFFSET_STEP_M;
                            while s < s1 {
                                inward = inward.max(self.track_laid_at(e, rec.key, s).own_line_m() * sign);
                                s += OFFSET_STEP_M;
                            }
                        }
                        inside_tight(r, inward, min_r)
                    });
                    if tight {
                        out.push(Issue::Geom { edge: e, issue: GeomIssue::RadiusTooSmall(j) });
                    }
                }
            }
            s0 = s1;
        }
    }

    /// The parts of an edge's water spans that are not bored tunnel (level -1 or above), as
    /// chainage intervals sampled every `BRIDGED_STEP` (T-1930).
    fn bridged_water(&self, e: u32) -> Cow<'_, [[f64; 2]]> {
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
        out.into()
    }

    fn bridge_too_long<'a>(&'a self, e: u32, walk: &mut WaterWalk<'a>) -> bool {
        (0..walk.root.1.len()).any(|i| self.water_through(e, walk.root.1[i], WATER_SPAN_MAX, walk) > WATER_SPAN_MAX)
    }

    #[cfg(test)]
    pub(crate) fn bridge_walk_steps(&self, e: u32) -> usize {
        let mut walk = WaterWalk::new(e, self.bridged_water(e), Self::bridged_water);
        assert!(!self.bridge_too_long(e, &mut walk));
        walk.steps
    }

    /// A joint in the water does not break a stretch. Only the long crossing limit excludes bored tunnels.
    fn water_through<'a>(&'a self, e: u32, r: [f64; 2], limit: f64, walk: &mut WaterWalk<'a>) -> f64 {
        const TOL: f64 = 1.0;
        let len = self.edge_len[e as usize];
        let mut total = r[1] - r[0];
        for (which, touches) in [(0u32, r[0] <= TOL), (1, r[1] >= len - TOL)] {
            if touches && total <= limit {
                let node = self.end_node(e, which);
                walk.least_room.clear();
                walk.path.push((e, self.end_node(e, 0)));
                total += self.water_beyond(node, e << 1 | which, limit - total, walk);
                walk.path.pop();
            }
        }
        total
    }

    /// A planned junction splits a host for this walk just as Construct will. Identify each
    /// part by its piece and the node at its lower chainage, whichever way we reach it.
    fn water_beyond<'a>(&'a self, node: u32, incoming: u32, room: f64, walk: &mut WaterWalk<'a>) -> f64 {
        const TOL: f64 = 1.0;
        #[cfg(test)]
        { walk.steps += 1; }
        let p = self.ports_at(node);
        let side = p.side[p.find(incoming >> 1, incoming & 1).unwrap()];
        let mut best = 0.0f64;
        for (i, &c) in p.ends().iter().enumerate() {
            let (o, forward) = (c >> 1, c & 1 == 0);
            if p.side[i] == side || !self.edge_ok(o) {
                continue;
            }
            let from = self.port_s(node, c);
            let (next, to) = self.next_blueprint_node(o, from, forward)
                .unwrap_or_else(|| (self.end_node(o, u32::from(forward)), if forward { self.edge_len[o as usize] } else { 0.0 }));
            let part = (o, if forward { node } else { next });
            if walk.path.contains(&part) {
                continue;
            }
            // At a merge only a longer approach can increase the distance through this outgoing port.
            let least = walk.least_room.entry((node, c)).or_insert(f64::INFINITY);
            if room >= *least {
                continue;
            }
            *least = room;
            let (lo, hi) = (from.min(to), from.max(to));
            let spans = if o == walk.root.0 {
                &walk.root.1
            } else {
                walk.spans.entry(o).or_insert_with(|| (walk.read)(self, o))
            };
            let Some([a, b]) = spans.iter().copied().find(|r| {
                r[1] > lo && r[0] < hi && if forward { r[0] <= from + TOL } else { r[1] >= from - TOL }
            }) else { continue };
            let mut total = hi.min(b) - lo.max(a);
            if total <= room && a <= lo + TOL && b >= hi - TOL {
                walk.path.push(part);
                total += self.water_beyond(next, c ^ 1, room - total, walk);
                walk.path.pop();
            }
            best = best.max(total);
            if best > room {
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
        let mut lowest = u8::MAX;
        let mut highest = TrackKind::Regular;
        let mut busway = false;
        for &c in self.ports_at(n).ends() {
            let kind = self.edge_kind[(c >> 1) as usize];
            let group = kind.spec().join_group;
            lowest = lowest.min(group);
            if group > highest.spec().join_group {
                highest = kind;
            }
            busway |= kind.is_busway();
        }
        if lowest < highest.spec().join_group {
            out.push(Issue::JoinsOwnOnly { node: n, kind: highest });
        }
        if p.ends().len() > 1 && self.edge_kind[(p.ends()[0] >> 1) as usize].spec().ring && (p.ends().len() > 2 || self.one_sided(n)) {
            out.push(Issue::Cable { edge: p.ends()[0] >> 1, why: "Branch" });
        }
        let on_busway = busway || self.anchor_of(n).is_some_and(|(e, _)| self.edge_busway(e));
        if on_busway && self.platform_len(i as u32) > 0 && self.station_berth(i as u32).is_none() && self.station_road(i as u32).is_none() {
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
        if self.port_count(n) >= 2 && self.platform_len(i as u32) > 0 && self.one_sided(n) {
            out.push(Issue::NodeOneSided { node: n });
        }
        if self.platform_len(i as u32) > 0 {
            self.check_station(n, idx, out);
            // T-4033, T-5862: where platforms go by the node's axis (`stop_point` by the side a train comes from) no
            // piece there runs two tracks one way; a by-track station is on its home piece.
            let by_track = self.by_track(n);
            let home_ok = self.home_end(n).is_some_and(|(h, _)| {
                p.ends().iter().any(|&c| (c >> 1) == h)
                    && self.node_platforms(n).all(|(_, q)| {
                        matches!(q.at(), Some(PlatformAt::On { key, .. }) if self.edge_recs[h as usize].slot_of(key).is_some())
                    })
            });
            if let Some(&c) = p.ends().iter().find(|&&c| (!by_track && self.piece_shares_a_way(c >> 1)) || (by_track && !home_ok)) {
                out.push(Issue::Tracks { edge: c >> 1 });
            }
        }
    }

    /// Whether the cable piece `e` is part of carries more than one line: it is one rope, however many pieces it is drawn
    /// in. Not in `check_line`, by which a second line would break the one already there.
    pub(crate) fn ring_shared(&self, e: u32) -> bool {
        let rope = self.cable_rope(e);
        let mut lines = rope.iter().flat_map(|&p| self.lines_on_edge(p));
        let first = lines.next();
        lines.any(|l| Some(l) != first)
    }

    pub(crate) fn cable_rope(&self, e: u32) -> std::collections::HashSet<u32> {
        let ring = |o: u32| self.edge_ok(o) && self.edge_kind[o as usize].spec().ring;
        let mut rope = std::collections::HashSet::new();
        if !ring(e) { return rope; }
        let mut pending = vec![e];
        rope.insert(e);
        while let Some(p) = pending.pop() {
            for n in [self.edge_a[p as usize], self.edge_b[p as usize]] {
                for &c in self.node_ports[n as usize].ends() {
                    let o = c >> 1;
                    if ring(o) && rope.insert(o) { pending.push(o); }
                }
            }
        }
        rope
    }

    /// The node sequence of a line's path, or the first problem with it.
    pub fn check_line(&self, l: u32) -> Result<Vec<u32>, Issue> {
        #[cfg(test)]
        crate::track::scans::count("check_line", 1);
        self.check_line_inner(l)
    }

    pub(crate) fn line_issue_in(&self, l: u32, fresh: &[u32]) -> Option<Issue> {
        if fresh.binary_search(&l).is_ok() && !self.line_broken[l as usize] {
            #[cfg(test)]
            self.assert_line_flag(l);
            None
        } else {
            self.check_line(l).err()
        }
    }

    #[cfg(test)]
    pub(crate) fn assert_line_flag(&self, l: u32) {
        let issue = self.check_line_inner(l).err();
        assert_eq!(self.line_broken[l as usize], issue.is_some(), "line {l} flag stale, fresh issue {issue:?}");
    }

    fn check_line_inner(&self, l: u32) -> Result<Vec<u32>, Issue> {
        if let Some(r) = self.line_bus.get(l as usize).and_then(|b| b.as_ref()) {
            return if super::bus::route_ok(self, &r.points, &r.kinds) { Ok(vec![]) } else { Err(Issue::LinePath { line: l }) };
        }
        if let Some(r) = self.line_ferry.get(l as usize).and_then(|f| f.as_ref()) {
            return super::ferry::check(self, l, self.line_stops(l), r).map(|_| vec![]);
        }
        let res = self.check_route_with(l, self.line_stops(l), self.line_path(l), self.line_runs_once(l), self.line_back.get(l as usize).and_then(|b| b.as_ref()), self.line_rules(l), self.line_runs(l))?;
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
            run.iter().enumerate().all(|(k, rs)| !(rs.picked() && rs.side < 2) || rs.place.map_or(true, |pl| ok(k, rs, pl)))
        })
    }

    /// Whether a train runs from path entry `a` into `b` at the node between them: a move or turn move its table
    /// holds (turns only at a station or a bare track end, T-797), or a stub turn's (T-5415). Every step of a line's
    /// cycle is one but a shunt's reversal partway along its piece (`shunt.rs`).
    pub fn steps_on(&self, a: PathEntry, b: PathEntry) -> bool {
        self.path_nodes(a).1 == self.path_nodes(b).0 && self.arrive_side(a).is_some() && (self.move_ok(a, b) || self.turn_ok(a, b) || self.stub_move_ok(a, b))
    }

    /// Whether a train runs `path` on the track as it is: each entry a live non-busway track of its piece running its
    /// way (and the part it names there), each step on one it may take (`steps_on_at`). `stops`: the ones its line makes.
    pub fn path_runs(&self, path: &[PathEntry], stops: &[Vec<u32>; 2]) -> bool {
        path.iter().all(|&p| self.edge_ok(path_edge(p)) && self.entry_d(p).is_some() && !self.edge_busway(path_edge(p)))
            && (1..path.len()).all(|k| self.steps_on_at(path, k))
            && self.ways_hold(path, stops.each_ref().map(|run| &run[..]))
    }

    /// Check one run (forward or stored return): stops are stations with no adjacent duplicate, path entries are live
    /// non-busway tracks open to the line (`tram`: line has a tram stop), consecutive entries step on or reverse in a
    /// shunt `shunt_m` in, ends match, and the stops it makes match the path under `rules`. `stops` are the line's rows for this run,
    /// `stands` the ones each run makes (`both_stands`); it may pass the rest by. Returns the path's nodes and `match_rows`' answer.
    #[allow(clippy::too_many_arguments)]
    fn check_run(&self, l: u32, stops: &[u32], stands: &[Vec<Stand>; 2], path: &[PathEntry], rules: StopRules, tram: bool, shunt_m: f64) -> Result<(Vec<u32>, Placed), Issue> {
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
        let own = stands.each_ref().map(|run| run.iter().map(|s| s.node).collect::<Vec<u32>>());
        if !self.path_runs(path, &own) {
            return Err(Issue::LinePath { line: l });
        }
        if self.path_tram(path) && !tram {
            return Err(Issue::TramTrack { line: l });
        }
        let own = &own[usize::from(rules.run)];
        let mut nodes = Vec::with_capacity(path.len() + 1);
        nodes.push(self.path_nodes(path[0]).0);
        nodes.extend(path.iter().map(|&p| self.path_nodes(p).1));
        if stops[0] != nodes[0] || *stops.last().unwrap() != *nodes.last().unwrap() {
            return Err(Issue::StopsOffPath { line: l });
        }
        let turns = self.stop_reversals(shunt_m, own, path);
        let Some(at) = self.match_rows(&nodes, stops, stands, &turns, rules, path) else {
            return Err(if turns.is_empty() { Issue::StopsOffPath { line: l } } else { Issue::LinePath { line: l } });
        };
        Ok((nodes, at))
    }

    /// `check_line` for a rail line's stops and path, with `back` checked as stored (`once`: it runs
    /// its path once round, one way; `l` names the line in the issue).
    #[allow(clippy::too_many_arguments)]
    pub fn check_route_with(&self, l: u32, stops: &[u32], path: &[PathEntry], once: bool, back: Option<&RoutedBack>, rules: StopRules, runs: &crate::track::runs::Runs) -> Result<Vec<u32>, Issue> {
        if stops.len() < 2 && path.is_empty() {
            if let Some(&s) = stops.iter().find(|&&s| !self.node_ok(s) || self.platform_len(s) == 0) {
                return Err(Issue::StopNotStation { line: l, node: s });
            }
            return Ok(stops.to_vec());
        }
        let [fwd, ret] = [0, 1].map(|r| crate::track::runs::way_rows(runs, stops, r));
        let pick = self.line_pick[l as usize];
        let tram = self.run_type([stops, &[]], pick) == TrainType::Tram
            || self.run_type([&fwd.nodes, &[]], pick) == TrainType::Tram
            || !once && self.run_type([&ret.nodes, &[]], pick) == TrainType::Tram;
        let own = super::cycle::stop_nodes_of(runs, once);
        let stands = both_stands(runs, once);
        let e = self.shunt_m(&own);
        let (nodes, at) = self.check_run(l, &fwd.nodes, &stands, path, rules, tram, e)?;
        // T-4772 (b4): a loop arrives at its first stop on the platform it leaves from, where two or more serve that way
        let circle = stops_loop_kind(stops, self.line_balloon(l)) == LoopKind::Circle;
        if circle && !self.closes_on_track(path[0], path[path.len() - 1]) {
            return Err(Issue::LinePath { line: l });
        }
        // the return run goes round one-way track when the path back is against it (T-3094), and each
        // run stops at the platform on its own track (T-3348)
        let closed = stops_closed(stops);
        let back = if once { None } else {
            let Some(k) = back else {
                return Err(if closed { Issue::NoLapBack { line: l } } else { Issue::NoWayBack { line: l } });
            };
            let back_at = match self.check_run(l, &ret.nodes, &stands, &k.path, rules.for_run(1), tram, e) {
                Ok((_, back_at)) => back_at,
                Err(err) => return Err(if closed { Issue::NoLapBack { line: l } } else { err }),
            };
            if crate::track::runs::has_unserved(runs, stops) {
                return Err(Issue::StopsOffPath { line: l });
            }
            // (the line's one list has no row for the first stop of a lap that starts at another station)
            let starts = runs.each_ref().map(|run| run.first().map(|s| s.serves));
            if closed && !runs[1].is_empty() && starts[0] != starts[1] && !crate::track::runs::asymmetric(runs, self.line_exact.get(l as usize) == Some(&true), stops, once) {
                return Err(Issue::NoLapBack { line: l });
            }
            Some((k, back_at))
        };
        let one = |s: &[u32]| s.iter().any(|&s| self.one_side(s).is_some() || self.by_track(s));
        if one(stops) || one(&fwd.nodes) || back.is_some() && one(&ret.nodes) {
            let back = back.as_ref().map(|(k, at)| (&ret.stations[..], &k.path[..], at));
            if let Some(&node) = self.missed_stops(l, stops, (&fwd.stations, path, &at), back, false).first() {
                return Err(Issue::OneTrackStop { line: l, node });
            }
        }
        // The one-track issue says more. Load also checks an open line's outward run alone.
        if !self.cycle_lenient && (closed || !once) {
            let return_path = back.as_ref().map_or(&[][..], |(k, _)| k.path.as_slice());
            if let Some((run, _)) = self.line_gap(runs, path, return_path) {
                return Err(if closed && run == 1 { Issue::NoLapBack { line: l } } else { Issue::NoWayBack { line: l } });
            }
        }
        Ok(nodes)
    }

    /// T-3332: the stations where a way of the line stops on a track with no platform (none built yet, with `built_only`)
    /// and that is no help: at its ends (a loop's first stop too) and where it turns back, or where the other way stops at
    /// no platform of the station either. Each way is the stations its stops serve in its order, its path, and their
    /// places on it.
    pub(super) fn missed_stops(&self, l: u32, stops: &[u32], out: Way, back: Option<Way>, built_only: bool) -> Vec<u32> {
        let circle = stops_loop_kind(stops, self.line_balloon(l)) == LoopKind::Circle;
        let ways: Vec<Way> = std::iter::once(out).chain(back).collect();
        let platforms: Vec<_> = ways.iter().map(|&(_, path, at)| self.row_platforms(path, at, circle, built_only)).collect();
        let mut missed = vec![];
        for (r, &(stations, path, at)) in ways.iter().enumerate() {
            let mut turns = self.path_reversals(path);
            // (a way back with stops of its own may turn at a platform still to be built where the way out has one: a line
            // that runs so runs on, and passes that stop on the way back)
            if r == 1 && !turns.is_empty() && self.exact_asymmetric(l) {
                turns.clear();
            }
            for (j, &s) in stations.iter().enumerate() {
                // (a turn back partway arrives on the same track both ways)
                let end = j == 0 || j + 1 == stations.len() || turns.contains(&at.0[j]);
                let other = || ways.get(1 - r).is_some_and(|x| x.0.iter().zip(&platforms[1 - r]).any(|(&x, &p)| x == s && p == Some(true)));
                if platforms[r][j] == Some(false) && (end || !other()) {
                    missed.push(s);
                }
            }
        }
        missed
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
        let ports = self.port_count(n);
        ports == 1 || (ports > 1 && self.built_ports(n) == 1)
    }

    /// Entry `p` arrives at an unbuilt station on built track: no platform is built there yet for running trains.
    fn unbuilt_ahead(&self, p: PathEntry) -> bool {
        let n = self.path_nodes(p).1;
        self.platform_len(n) > 0 && !self.station_built(n) && self.entry_built(p)
    }

    /// Entry `p` arrives at a track end (`turn_end`) or a station whose platform serves the track it arrives on
    /// from that side, regardless of whether the station is built.
    pub fn platform_turn(&self, p: PathEntry) -> bool {
        let n = self.path_nodes(p).1;
        self.turn_end(n) || self.arrive_side(p).zip(self.entry_track(p)).is_some_and(|(side, t)| self.stop_point(n, side, t).is_some())
    }

    /// T-5426: entry `p` arrives where a train may turn back: a track end (`turn_end`), or a station whose platform
    /// serves the track it arrives on from that side (except an unbuilt station on built track).
    pub fn turn_point(&self, p: PathEntry) -> bool {
        self.turn_end(self.path_nodes(p).1) || (!self.unbuilt_ahead(p) && self.platform_turn(p))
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
        let mut arrive = ends.into_iter().flat_map(|(e, k)| self.piece_tracks(e).flat_map(move |t| (0..2).map(move |dir| with_part(self.track_entry(t, dir), k)))).flat_map(|p| self.windows_into(p));
        arrive.all(|p| {
            let on = self.path_nodes(p).1 == n && self.entry_d(p).is_some() && self.platform_turn(p);
            !on || (self.edge_tracks[path_edge(p) as usize] < 2 && self.turns_from(p).next().is_none() && !self.stub_from(p).any(|q| self.turns_back(p, q)))
        })
    }

    /// `path_reversals` of a run over `stops` that must fall on a stop: all but `free_turn` reversals (at a track end, by a stub move, or a
    /// shunt right past a switch on two-way track).
    pub fn stop_reversals(&self, e: f64, stops: &[u32], path: &[PathEntry]) -> Vec<usize> {
        self.path_reversals(path).into_iter().filter(|&k| !self.free_turn(e, stops, path, k)).collect()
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

    /// Internal turns covered by the terminus stands, without platform or waypoint constraints.
    pub fn end_turns(&self, e: f64, stops: &[u32], path: &[PathEntry], kind: LoopKind, came_in: Option<PathEntry>) -> Vec<usize> {
        let visits = serve_walk(self, &stand_list(stops, &[]), &[], 0.0, path);
        self.end_turns_on(e, stops, path, &visits, kind, came_in)
    }

    /// The sim stands no extra turnaround for a reversal covered by `TurnState`.
    pub(crate) fn end_turns_on(&self, e: f64, stops: &[u32], path: &[PathEntry], visits: &Visits, kind: LoopKind, came_in: Option<PathEntry>) -> Vec<usize> {
        covered_turns(&self.run_turns(e, stops, path, visits, kind, came_in, &mut [false; 2]))
    }

    /// Only stops this run serves bound a stretch or end a fresh departure.
    pub(super) fn run_turns(&self, e: f64, stops: &[u32], path: &[PathEntry], visits: &Visits, kind: LoopKind, came_in: Option<PathEntry>, lent: &mut [bool; 2]) -> Vec<(usize, Turn)> {
        if stops.len() < 2 || path.len() < 2 {
            return vec![];
        }
        let indices: Vec<_> = visits.entries().collect();
        let listed: Vec<_> = stops.iter().zip(&visits.served).filter_map(|(&s, &ok)| ok.then_some(s)).collect();
        let stops = listed.as_slice();
        let ends = Lends::new(self, stops, kind);
        let came_in = if kind == LoopKind::Balloon { came_in.or_else(|| path.last().copied()) } else { came_in };
        let mut state = TurnState::depart(self, stops[0], path[0], kind != LoopKind::Circle, came_in, *lent);
        let mut next = 1;
        let mut out = vec![];
        for k in 1..path.len() {
            let p = path[k - 1];
            let rev = self.turns_back(p, path[k]);
            let at = indices.get(next).is_some_and(|&i| i as usize == k);
            let stretch = ends.stretch(next);
            let own = state.needs_stop(stretch) && stops.contains(&self.path_nodes(p).1);
            if at {
                if rev { out.push((k, Turn::AtStop)); }
                state = state.stopped(false, rev);
                next += 1;
            } else if rev {
                let (turn, after) = state.reverse(self, p, own, self.shunt_at(e, stops, path, k), stretch, false);
                out.push((k, turn));
                state = after;
            } else {
                state = state.passed(own);
            }
        }
        *lent = state.lent();
        out
    }

    /// T-5200: the index into `path`'s nodes where a run that turns past its first stop comes back through it, on a
    /// track with a platform, before the next stop it serves: its trains stand there again. An exact line stands only
    /// where its player picked, and a circle's first stop is where its lap ends.
    pub(crate) fn own_platform_again(&self, path: &[PathEntry], visits: &Visits, exact: bool, kind: LoopKind, built_only: bool) -> Option<usize> {
        if exact || kind == LoopKind::Circle {
            return None;
        }
        let home = self.home_side(*path.first()?)?;
        let next = visits.entries().nth(1).map_or(path.len(), |k| k as usize);
        (1..next).find(|&k| !self.turns_back(path[k - 1], path[k]) && self.back_home(home, path[k - 1], built_only))
    }

    /// The stop a run leaving on `out` starts at, and the side it leaves by.
    pub(super) fn home_side(&self, out: PathEntry) -> Option<(u32, u8)> {
        Some((self.path_nodes(out).0, self.leave_side(out)?))
    }

    /// Whether a train on `p` comes back to `home` (`home_side`) by the side it left by, on a track with a platform.
    pub(super) fn back_home(&self, home: (u32, u8), p: PathEntry, built_only: bool) -> bool {
        self.path_nodes(p).1 == home.0
            && self.arrive_side(p) == Some(home.1)
            && !self.no_platform_on(home.0, Some(home.1), p, built_only)
    }

    pub(super) fn open_end_turns(&self, c: &CycleRuns, paths: [&[PathEntry]; 2], visits: [&Visits; 2]) -> [Vec<(usize, Turn)>; 2] {
        self.open_turns(c, paths, visits).0
    }

    /// `open_end_turns`, and per run whether the end it arrives at has lent its turnaround.
    fn open_turns(&self, c: &CycleRuns, paths: [&[PathEntry]; 2], visits: [&Visits; 2]) -> ([Vec<(usize, Turn)>; 2], [bool; 2]) {
        let mut lent = [false; 2];
        let e = self.shunt_m(&c.runs);
        let turns = std::array::from_fn(|r| {
            let turns = self.run_turns(e, c.runs[r], paths[r], visits[r], LoopKind::None, paths[1 - r].last().copied(), &mut lent);
            lent.swap(0, 1);
            turns
        });
        // (in the order of a run 2, whose first stop is where run 1 arrives)
        (turns, [lent[1], lent[0]])
    }

    /// Whether trains on `leg`, from leaving a station to next coming into it, go out by one side and come back in by it
    /// with none of `stops` between: what they reverse at on it lies beyond the station.
    fn turn_beyond(&self, stops: &[u32], leg: &[PathEntry]) -> bool {
        let (Some(&out), Some(&back)) = (leg.first(), leg.last()) else { return false };
        let side = self.leave_side(out);
        side.is_some() && side == self.arrive_side(back) && !leg[1..].iter().any(|&p| stops.contains(&self.path_nodes(p).0))
    }

    /// An open line's turns as its trains stand them: each run's as `end_turns_on` gives them, and per run whether the
    /// end it arrives at has a turn of its own. A reversal on track beyond the last stop is that end's own turn, whether
    /// trains stop there before or after it (R28). An end has one, so where it comes before the stop, the first reversal
    /// after the stop is a turn partway. Route choice charges a turn before the stop all the same (`open_end_turns`):
    /// free, it would make passing the platform on the way in the cheaper route.
    pub(crate) fn own_turns(&self, c: &CycleRuns, paths: [&[PathEntry]; 2], visits: [&Visits; 2]) -> ([Vec<usize>; 2], [bool; 2]) {
        let (mut turns, mut turned) = self.open_turns(c, paths, visits);
        let first = turns.each_ref().map(|t| t.iter().position(|x| x.1 == Turn::RunEnd));
        for r in 0..2 {
            let d = 1 - r;
            turned[r] |= first[d].is_some();
            let Some((end, _, own)) = self.turn_before_stop(c, paths, &turns, first[d], r) else { continue };
            // (a `turnless` end lends its turnaround by its own rule)
            if self.turnless(end) { continue }
            turns[r][own].1 = Turn::RunEnd;
            if let Some(i) = first[d] { turns[d][i].1 = Turn::Bare; }
            turned[r] = true;
        }
        (turns.each_ref().map(|t| covered_turns(t)), turned)
    }

    /// Where the end run `r` arrives at has its turn before the stop: the end's station, the entry `r` last leaves it on, and
    /// the turn's index in `turns[r]`. `first`: the index of the other run's `RunEnd` turn.
    fn turn_before_stop(&self, c: &CycleRuns, paths: [&[PathEntry]; 2], turns: &[Vec<(usize, Turn)>; 2], first: Option<usize>, r: usize) -> Option<(u32, usize, usize)> {
        let d = 1 - r;
        let end = self.path_nodes(*paths[r].last()?).1;
        let after = first.is_some_and(|i| {
            let back = paths[d].iter().position(|&p| self.path_nodes(p).1 == end);
            back.is_some_and(|b| turns[d][i].0 <= b && self.turn_beyond(c.runs[d], &paths[d][..=b]))
        });
        let out = paths[r].iter().rposition(|&p| self.path_nodes(p).0 == end)?;
        if after || !self.turn_beyond(c.runs[r], &paths[r][out..]) {
            return None;
        }
        turns[r].iter().rposition(|&(k, turn)| k > out && turn == Turn::Bare).map(|i| (end, out, i))
    }

    /// The ends of an open line whose trains turn beyond the last stop. Only an edit of the line (`edit`) asks for turns before
    /// the stop and for waypoints: a line nobody edits keeps the way it has.
    pub(crate) fn far_end_turns<'a>(&self, c: &CycleRuns, paths: [&'a [PathEntry]; 2], edit: bool) -> Vec<FarEnd<'a>> {
        use crate::track::runs::stops_closed;

        if c.one_way || stops_closed(c.runs[0]) {
            return vec![];
        }
        let visits = [0, 1].map(|r| run_visits(self, c, r, paths[r]));
        let turns = self.open_end_turns(c, paths, [&visits[0], &visits[1]]);
        let first = turns.each_ref().map(|t| t.iter().position(|x| x.1 == Turn::RunEnd));
        let mut ends = Vec::new();
        for (r, path) in paths.into_iter().enumerate() {
            let next = visits[r].entries().nth(1).map_or(path.len(), |i| i as usize);
            let after = first[r].map(|i| (c.runs[r][0], 0, i, next));
            let before = if edit { self.turn_before_stop(c, paths, &turns, first[1 - r], r) } else { None };
            for (passed, (end, out, turn, back)) in [(false, after), (true, before.map(|(end, out, i)| (end, out, i, path.len())))].into_iter().filter_map(|(b, x)| Some((b, x?))) {
                let k = turns[r][turn].0;
                // Shunt legs retrace one track. Only the distance to the switch counts.
                let span = match self.reversal(self.shunt_m(&c.runs), c.runs[r], path, k) {
                    Reversal::Shunt { span, .. } => span,
                    _ => 0,
                };
                if k <= out + span { continue }
                let (past, returning) = (&path[out..k - span], &path[(k + span).min(back)..back]);
                let hop = if passed { c.runs[r].len() - 2 } else { 0 };
                let from = if edit { self.last_via_along(c.vias[r], hop, past, returning) } else { 0.0 };
                let previous = visits[1 - r].entries().map(|i| i as usize)
                    .take_while(|&i| i < paths[1 - r].len()).last().unwrap_or(0);
                ends.push(FarEnd {
                    approach: if passed || from > 0.0 { &[] } else { &paths[1 - r][previous..] },
                    past, returning, passed, from,
                    turn: &path[k - span - 1..(k + span + 1).min(path.len())],
                    reach: self.platform_reach(end),
                    past_m: past.iter().map(|&p| self.entry_len(p)).sum(),
                });
            }
        }
        ends
    }

    /// How far along `past` the last waypoint of hop `hop` lies, m, on the track of `past` there or the one `returning` takes; 0
    /// without one.
    fn last_via_along(&self, vias: &[(usize, HopVia)], hop: usize, past: &[PathEntry], returning: &[PathEntry]) -> f64 {
        let (mut at, mut last) = (0.0, 0.0f64);
        for &p in past {
            for (piece, key, dm) in hop_targets(self, vias, hop).filter(|v| v.0 == path_edge(p)) {
                let s = (dm as f64 / 10.0).min(self.edge_len[piece as usize]);
                let over = |x: PathEntry| self.path_window(x).filter(|&(a, b)| a <= s && s <= b);
                let mut there = std::iter::once(&p).chain(returning).filter(|&&x| path_edge(x) == piece && path_key(x) == key);
                if let Some((a, b)) = over(p).filter(|_| there.any(|&x| over(x).is_some())) {
                    last = last.max(at + if path_dir(p) == 0 { s - a } else { b - s });
                }
            }
            at += self.entry_len(p);
        }
        last
    }

    /// Changes of ends in the closed cycle formed by the non-empty `laps` in order, beyond `ends`
    /// (open line 2, balloon lap 1, circle 0).
    pub fn partway(&self, laps: &[&[PathEntry]], ends: usize) -> usize {
        let mut first: Option<PathEntry> = None;
        let mut prev: Option<PathEntry> = None;
        let mut turns = 0;
        for &lap in laps {
            let (Some(&a), Some(&b)) = (lap.first(), lap.last()) else { continue };
            turns += self.path_reversals(lap).len();
            if let Some(p) = prev {
                turns += usize::from(self.turns_back(p, a));
            } else {
                first = Some(a);
            }
            prev = Some(b);
        }
        if let (Some(p), Some(f)) = (prev, first) {
            turns += usize::from(self.turns_back(p, f));
        }
        turns.saturating_sub(ends)
    }

    /// Total partway reversals across a line's two runs `[r0, r1]` (per lap for a loop, per round trip for an open
    /// line).
    pub fn runs_partway_reversals(&self, runs: &crate::track::runs::Runs, paths: [&[PathEntry]; 2], balloon: bool) -> usize {
        if crate::track::runs::exact_closed(&runs[0]) {
            let ends = usize::from(balloon);
            (0..2).map(|r| self.partway(&[paths[r]], ends)).sum()
        } else if paths[1].is_empty() {
            let back = self.return_path(&[], paths[0], None);
            self.partway(&[paths[0], &back], 2)
        } else {
            self.partway(&[paths[0], paths[1]], 2)
        }
    }

    /// Where a line's trains reverse: partway per round trip, and where a balloon loop closes.
    pub fn turn_count(&self, l: u32, stops: &[u32], path: &[PathEntry]) -> usize {
        match stops_loop_kind(stops, self.line_balloon(l)) {
            LoopKind::None => {
                let stored = (path == self.line_path(l)).then(|| self.back_path(l)).flatten();
                let back = self.return_path(stops, path, stored.as_deref());
                self.partway(&[path, &back], 2)
            }
            LoopKind::Balloon => {
                let turns = |lap: &[PathEntry]| self.partway(&[lap], 1) + 1;
                turns(path) + self.back_path(l).map_or(0, |back| turns(&back))
            }
            LoopKind::Circle => self.partway(&[path], 0),
        }
    }

    // ---------------------------------------------------------------- cost
}
