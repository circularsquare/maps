//! T-4248: where the network's plane is cut open (`frame::seam_open` has the rule).

use super::*;
use crate::track::world::Op;
use std::collections::BTreeMap;

/// How near each other two things of the network may be with the seam between them, plane m: over the longest the tools
/// measure (a passage, a flyover, under 3 km of ground) up to 60 degrees north or south.
pub const SEAM_REACH: f64 = 6000.0;
/// The least a gap may be to take the seam while a game runs, plane m.
pub const SEAM_GAP: f64 = 6000.0;

/// The copy of a stored `x` the short way from `from`.
fn beside(x: f64, from: f64) -> f64 {
    frame::home(x, from - frame::WORLD_W / 2.0)
}

/// Points that run on: the first in the network's range, each other one the short way from the one before.
fn run_on(pts: &mut [[f64; 2]], seam: f64) {
    let mut last: Option<f64> = None;
    for p in pts {
        p[0] = last.map_or_else(|| frame::home(p[0], seam), |l| beside(p[0], l));
        last = Some(p[0]);
    }
}

impl Network {
    /// The copy of a stored `x` in this network's range (`frame::home`).
    #[inline]
    pub fn home(&self, x: f64) -> f64 {
        if self.frame.scaled() { frame::home(x, self.seam) } else { x }
    }

    /// Whether the seam may move: under `frame::seam_open`, and in a network with something over 180 already, however it
    /// was opened, as it has to be cut elsewhere.
    #[inline]
    pub fn seam_moves(&self) -> bool {
        (frame::seam_open() || self.seam != frame::SEAM_180) && self.frame.scaled()
    }

    /// An `x` handed in, as the network takes it: any copy, homed, while the seam can move; until then as given, so that
    /// one past 180 is refused.
    #[inline]
    pub fn take(&self, x: f64) -> f64 {
        if self.seam_moves() { self.home(x) } else { x }
    }

    /// The same for each of `pts`.
    pub fn take_all(&self, pts: &mut [[f64; 2]]) {
        for p in pts {
            p[0] = self.take(p[0]);
        }
    }

    /// The east-west plane step from `a` to `b` the short way round, with the same bits wherever the seam is.
    #[inline]
    pub fn step_x(&self, a: f64, b: f64) -> f64 {
        if self.frame.scaled() { frame::wrap_dx(frame::fold(b) - frame::fold(a)) } else { b - a }
    }

    /// Whether the short way between `a` and `b` lies over the network's seam.
    pub fn crosses(&self, a: f64, b: f64) -> bool {
        self.seam_moves() && (self.home(a) - self.home(b)).abs() > frame::WORLD_W / 2.0
    }

    /// The berth of a port at node `n` as the network stores it: beside its landing, over the seam if it must.
    pub(super) fn home_berth(&self, n: u32, b: [f64; 2]) -> [f64; 2] {
        if self.frame.scaled() { [beside(b[0], self.node_x[n as usize]), b[1]] } else { b }
    }

    /// A line's own points as the network stores them. A ferry's run on, so it may cross the seam.
    pub(super) fn home_line(&self, d: &mut LineData) {
        if !self.frame.scaled() {
            return;
        }
        if let Some(r) = &mut d.bus {
            self.home_bus(r);
        }
        if let Some(r) = &mut d.ferry {
            run_on(&mut r.points, self.seam);
        }
        self.take_all(&mut d.xo_drops);
    }

    fn home_bus(&self, r: &mut crate::track::bus::BusRoute) {
        self.take_all(&mut r.points);
        for h in r.placed_mut() {
            h.p[0] = self.take(h.p[0]);
        }
        for (p, ..) in &mut r.only {
            p[0] = self.take(p[0]);
        }
    }

    /// A move plan as the network stores it.
    pub(crate) fn home_plan(&self, plan: &mut MovePlan) {
        for (x, _, _) in plan.nodes.values_mut() {
            *x = self.take(*x);
        }
        for p in plan.edges.values_mut().flat_map(|to| &mut to.pis) {
            p.x = self.take(p.x);
        }
    }

    /// Every stored point.
    pub(crate) fn each_xy(&mut self, mut f: impl FnMut(&mut f64, &mut f64)) {
        for n in 0..self.node_count() {
            if self.node_alive[n] {
                f(&mut self.node_x[n], &mut self.node_y[n]);
            }
        }
        for [x, y] in self.stations.iter_mut().flatten().filter_map(|s| s.berth.as_mut()) {
            f(x, y);
        }
        for e in 0..self.edge_count() {
            if self.edge_alive[e] {
                let s = self.edge_pis[e];
                for p in &mut self.pis.data[s.off as usize..(s.off + s.len) as usize] {
                    f(&mut p.x, &mut p.y);
                }
            }
        }
        for bus in self.line_bus.iter_mut().flatten() {
            for [x, y] in &mut bus.points {
                f(x, y);
            }
            for h in bus.placed_mut() {
                let [x, y] = &mut h.p;
                f(x, y);
            }
            for ([x, y], ..) in &mut bus.only {
                f(x, y);
            }
        }
        let ferries = self.line_ferry.iter_mut().flatten().flat_map(|r| &mut r.points);
        let drops = self.line_xo_drops.iter_mut().flatten();
        let corners = self.buildings.iter_mut().flatten().flat_map(|b| &mut b.corners);
        for [x, y] in ferries.chain(drops).chain(corners) {
            f(x, y);
        }
        for k in self.keeps.iter_mut().flatten() {
            f(&mut k.x, &mut k.y);
        }
        for (x, y, _) in self.move_plan.nodes.values_mut() {
            f(x, y);
        }
        for p in self.move_plan.edges.values_mut().flat_map(|to| &mut to.pis) {
            f(&mut p.x, &mut p.y);
        }
    }

    /// Cut the plane at `seam` (-180 to 180) and store every point in the range from there, a ferry's running on and a berth
    /// beside its landing (a save has them folded). What is derived is stale until it is derived again
    /// (`TrackWorld::move_seam`).
    pub(crate) fn set_seam(&mut self, seam: f64) {
        if !self.frame.scaled() {
            return;
        }
        if seam != self.seam {
            self.seam = seam;
            self.each_xy(|x, _| *x = frame::home(*x, seam));
        }
        for r in self.line_ferry.iter_mut().flatten() {
            run_on(&mut r.points, seam);
        }
        for s in self.stations.iter_mut().flatten() {
            if let (Some(b), Some(&n)) = (&mut s.berth, s.nodes.first()) {
                b[0] = beside(b[0], self.node_x[n as usize]);
            }
        }
    }

    /// How far east and west everything that may not cross the seam reaches: whole pieces, bus legs, buildings, kept stops and both ends of a move plan, each [from, to] the short way, so past 180 where it
    /// crosses it.
    pub(crate) fn spans(&self) -> Vec<[f64; 2]> {
        let mut out = vec![];
        let mut add = |xs: &mut dyn Iterator<Item = f64>| out.extend(frame::span(xs));
        for n in 0..self.node_count() as u32 {
            if self.node_ok(n) {
                add(&mut std::iter::once(self.node_x[n as usize]));
            }
        }
        for e in 0..self.edge_count() as u32 {
            if self.edge_ok(e) {
                add(&mut self.edge_vertices(e).iter().map(|v| v.x));
            }
        }
        for r in self.line_bus.iter().flatten() {
            for w in r.points.windows(2) {
                add(&mut w.iter().map(|p| p[0]));
            }
        }
        for b in self.buildings.iter().flatten() {
            add(&mut b.corners.iter().map(|c| c[0]));
        }
        for k in self.keeps.iter().flatten() {
            add(&mut std::iter::once(k.x));
        }
        out.extend(self.plan_spans(&self.move_plan));
        out
    }

    /// `spans` of what `op` puts down: each piece it lays or whose end it moves, and what else it holds at a place.
    pub(crate) fn op_spans(&self, op: &Op) -> Vec<[f64; 2]> {
        let mut flat = vec![op];
        let mut k = 0;
        while k < flat.len() {
            if let Op::Batch(ops) = flat[k] {
                flat.extend(ops);
            }
            k += 1;
        }
        let nodes: BTreeMap<u32, f64> = flat.iter().filter_map(|op| match op { Op::Node { id, data: Some(d) } => Some((*id, d.x)), _ => None }).collect();
        let at = |n: u32| nodes.get(&n).copied().or_else(|| self.node_ok(n).then(|| self.node_x[n as usize]));
        let mut out: Vec<[f64; 2]> = nodes.values().filter_map(|&x| frame::span([x])).collect();
        let piece = |a: u32, b: u32, pis: &mut dyn Iterator<Item = f64>| frame::span(at(a).into_iter().chain(pis).chain(at(b)));
        let ends: Vec<u32> = nodes.keys().copied().filter(|&n| self.node_ok(n)).flat_map(|n| self.node_ports[n as usize].ends().to_vec()).map(|c| c >> 1).collect();
        for e in ends {
            let i = e as usize;
            out.extend(piece(self.edge_a[i], self.edge_b[i], &mut self.pis.get(self.edge_pis[i]).iter().map(|p| p.x)));
        }
        for op in flat {
            match op {
                Op::Edge { data: Some(d), .. } => out.extend(piece(d.a, d.b, &mut d.pis.iter().map(|p| p.x))),
                Op::Line { data: Some(d), .. } | Op::RestoreLine { data: Some(d), .. } | Op::CarryLine { data: Some(d), .. } => {
                    let points = d.bus.as_ref().map_or(&[][..], |r| &r.points);
                    out.extend(points.windows(2).filter_map(|w| frame::span(w.iter().map(|p| p[0]))));
                }
                Op::Keep { data: Some(d), .. } => out.extend(frame::span([d.x])),
                Op::MovePlan(plan) => out.extend(self.plan_spans(plan)),
                // (nodes are above, a ferry's points and berths may cross the seam, and the rest hold no place)
                Op::Batch(_) | Op::Node { .. } | Op::Edge { .. } | Op::Station { .. } | Op::Line { .. } | Op::RestoreLine { .. } | Op::CarryLine { .. } | Op::Keep { .. }
                | Op::TrainCounts { .. } | Op::AutoTrains { .. } | Op::Weekend { .. } | Op::Rows { .. } | Op::Extra { .. } | Op::Hours { .. } | Op::Split { .. }
                | Op::DeleteEdge { .. } | Op::Link { .. } | Op::Apart { .. } | Op::Conns { .. } | Op::Nudge(_) | Op::MoveTrain { .. } | Op::AutoSpace { .. }
                | Op::DailySchedule { .. } | Op::Spread { .. } | Op::JoinSpread { .. } | Op::Laid(_) | Op::Outer { .. } => {}
            }
        }
        out
    }

    /// The pieces `plan` moves, as it lays them (from its own points: a load asks before anything is derived).
    fn plan_spans(&self, plan: &MovePlan) -> Vec<[f64; 2]> {
        let end = |n: u32| plan.nodes.get(&n).map_or(self.node_x[n as usize], |p| p.0);
        let moved = plan.edges.iter().filter(|(&e, _)| self.edge_ok(e));
        moved.filter_map(|(&e, to)| frame::span([end(self.edge_a[e as usize])].into_iter().chain(to.pis.iter().map(|p| p.x)).chain([end(self.edge_b[e as usize])]))).collect()
    }

    /// The middle of the widest stretch of the world's round none of `spans` lies in, and its width; None where they
    /// go all the way round.
    pub(crate) fn widest_gap(spans: &[[f64; 2]]) -> Option<(f64, f64)> {
        use frame::{SEAM_180, WORLD_W};
        // (one over 180 in its two parts, as its far one can cover what lies between those east of 180)
        let mut v: Vec<[f64; 2]> = vec![];
        for b in spans {
            let (from, to) = (frame::home(b[0], SEAM_180), frame::home(b[0], SEAM_180) + (b[1] - b[0]));
            v.push([from, to.min(-SEAM_180)]);
            if to > -SEAM_180 {
                v.push([SEAM_180, to - WORLD_W]);
            }
        }
        v.sort_by(|p, q| p[0].total_cmp(&q[0]));
        let Some(first) = v.first().map(|b| b[0]) else { return Some((0.0, WORLD_W)) };
        let mut to = first;
        let mut best = (0.0, 0.0);
        for b in v.iter().copied().chain([[first + WORLD_W; 2]]) {
            if b[0] - to > best.1 {
                best = (0.5 * (b[0] + to), b[0] - to);
            }
            to = to.max(b[1]);
        }
        (best.1 > 0.0).then(|| (frame::fold(quant(best.0)), best.1))
    }

    /// Where a loaded network is cut: at `first_seam` unless something crosses it, else in the widest gap there is, with or
    /// without the flag. There is one, since nothing crossed the seam it was saved with.
    pub(crate) fn pick_seam(&self) -> f64 {
        use frame::{SEAM_180, WORLD_W};
        if !self.frame.scaled() {
            return SEAM_180;
        }
        let first = frame::first_seam();
        let spans = self.spans();
        if spans.iter().all(|b| frame::home(b[0], first) + (b[1] - b[0]) < first + WORLD_W) {
            return first;
        }
        Self::widest_gap(&spans).map_or(SEAM_180, |g| g.0)
    }

    /// Box `b` of plane points as it lies in the network's range: moved there by its west side, with the copy a world
    /// over where it reaches past the seam.
    pub(crate) fn home_boxes(&self, b: [f64; 4]) -> Vec<[f64; 4]> {
        use frame::WORLD_W;
        if !self.frame.scaled() || !(b[2] - b[0] < WORLD_W) {
            return vec![b];
        }
        let by = frame::home(b[0], self.seam) - b[0];
        let at = |by: f64| [b[0] + by, b[1], b[2] + by, b[3]];
        let mut out = vec![if by.abs() < WORLD_W / 2.0 { b } else { at(by) }];
        if out[0][2] >= self.seam + WORLD_W {
            out.push([out[0][0] - WORLD_W, b[1], out[0][2] - WORLD_W, b[3]]);
        }
        out
    }

    /// Piece `e`'s line in -180 to 180, and how far east of that the network has it: fitted there, its lengths are the
    /// same to the bit wherever the seam is.
    pub(super) fn folded_line(&self, e: u32) -> (Line, f64) {
        let i = e as usize;
        let x = self.node_x[self.edge_a[i] as usize];
        let by = if self.frame.scaled() { ((x - frame::fold(x)) / frame::WORLD_W).round() * frame::WORLD_W } else { 0.0 };
        if by == 0.0 {
            return (self.edge_line(e), 0.0);
        }
        let corners: Vec<Corner> = self.pis.get(self.edge_pis[i]).iter().map(|p| Corner { x: frame::fold(p.x), ..*p }).collect();
        let v = self.line_points([self.edge_a[i], self.edge_b[i]], self.edge_shift[i], &corners, |n| Some((frame::fold(self.node_x[n as usize]), self.node_y[n as usize])));
        (Line { v: Self::unwrapped(v), ..self.edge_line(e) }, by)
    }

    /// `folded_line`'s fit moved to where the network has it.
    pub(super) fn moved_fit(mut f: geom::Fit, by: f64) -> geom::Fit {
        if by != 0.0 {
            f.pieces.iter_mut().for_each(|p| p.x0 += by);
        }
        f
    }
}
