//! What a detour is (docs/track-and-service.md, "Long detours"): the line view, old saves and edits all measure it here.

use super::*;
use crate::track::frame::{merc_k, wrap_dx};
use crate::track::runs::{run_visits, stops_closed, Visits};
use crate::track::vias::HopVia;

const HOP_RATIO: f64 = 1.5;
pub(in crate::track) const HOP_EXTRA_M: f64 = 2000.0;

/// How short another way must be for a hop of `real` m to be a detour.
pub(in crate::track) fn detour_limit(real: f64) -> f64 {
    (real / HOP_RATIO).min(real - HOP_EXTRA_M)
}

/// A hop between two stops in a row of one run, with no waypoint on it. `at` is its first stop's place in the
/// run, `start` and `end` index its entries in `run_path`.
pub(in crate::track) struct Hop<'a> {
    pub run: usize,
    pub at: usize,
    pub start: usize,
    pub end: usize,
    pub from: u32,
    pub to: u32,
    pub arrival: Option<PathEntry>,
    pub run_path: &'a [PathEntry],
    pub visits: &'a Visits,
    pub onward: &'a [PathEntry],
}

impl Hop<'_> {
    /// Its length by whole pieces, which needs no service.
    pub fn whole_m(&self, net: &Network) -> f64 {
        self.run_path[self.start..self.end].iter().map(|&p| net.entry_len(p)).sum()
    }
}

pub(in crate::track) fn visit_s(run: &crate::track::service::Run, k: usize) -> Option<f64> {
    run.visits()
        .find(|v| v.idx as usize == k && !run.passes(v.row))
        .or_else(|| run.visits().find(|v| v.idx as usize == k))
        .map(|v| v.s)
}

/// The two runs `d` stores, the second empty where it stores no return.
pub(in crate::track) fn stored_runs(d: &LineData) -> [&[PathEntry]; 2] {
    [&d.path, d.back.as_ref().map_or(&[], |b| &b.path)]
}

// A pass can precede the visit to the same station. Use the service walk's entry and waypoint indices.
pub(in crate::track) fn active_hops<'a>(served: &[bool], vias: &'a [(usize, HopVia)]) -> impl Iterator<Item = (usize, usize, Option<usize>)> + 'a {
    let active: Vec<_> = (0..served.len()).filter(|&k| served[k]).collect();
    (1..active.len()).filter_map(move |i| {
        let (a, b) = (active[i - 1], active[i]);
        (!vias.iter().any(|v| (a..b).contains(&v.0))).then(|| (a, b, active.get(i + 1).copied()))
    })
}

/// The box round two boxes.
pub(in crate::track) fn join_box(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [a[0].min(b[0]), a[1].min(b[1]), a[2].max(b[2]), a[3].max(b[3])]
}

impl Network {
    /// Calls `visit` with each hop of line `d`, whose cycle is `cycle`, running `paths`.
    pub(in crate::track) fn line_hops(&self, d: &LineData, cycle: &CycleRuns, paths: [&[PathEntry]; 2], mut visit: impl FnMut(Hop)) {
        for (run, path) in paths.into_iter().enumerate() {
            let stops = cycle.runs[run];
            let visits = run_visits(self, cycle, run, path);
            let prior = if stops_closed(&d.stops) { path } else { paths[1 - run] };
            for (i, j, k) in active_hops(&visits.served, cycle.vias[run]) {
                let (start, end) = (visits.at[i] as usize, visits.at[j] as usize);
                let next = k.map_or(end, |k| visits.at[k] as usize);
                visit(Hop {
                    run, at: i, start, end,
                    from: stops[i], to: stops[j],
                    arrival: path[..start].last().or_else(|| prior.last()).copied(),
                    run_path: path,
                    visits: &visits,
                    onward: &path[end..next],
                });
            }
        }
    }

    /// Calls `found` with each hop of rail line `id` (`d`, running `paths`) that is past the detour limit, its length by
    /// `real_m` (None leaves the hop out), and the shortest way on the track in `view` with its length. A shorter way that
    /// is no quicker is no detour.
    pub(in crate::track) fn each_detour(&self, id: u32, d: &LineData, paths: [&[PathEntry]; 2], view: LineView, real_m: impl Fn(&Hop) -> Option<f64>, mut found: impl FnMut(&Hop, f64, f64, Vec<PathEntry>)) {
        let tram = self.line_tram(id);
        let Some(input) = CycleInput::of(self, id, d, view) else { return };
        let cycle = input.runs();
        let shunt_m = self.shunt_m(&cycle.runs);
        self.line_hops(d, &cycle, paths, |h| {
            let Some(real) = real_m(&h) else { return };
            let Some((least, short)) = self.least_hop_m(h.from, h.to, tram, view, detour_limit(real)) else { return };
            let short_s: f64 = short.iter().map(|&p| self.entry_time(p)).sum();
            let served = h.visits.nodes(self, h.run_path);
            let real_s: f64 = self.entry_runs(shunt_m, &served, h.run_path)[h.start..h.end].iter().map(|x| x.1).sum();
            if real_s > short_s {
                found(&h, real, least, short);
            }
        });
    }

    /// Whether running rail line `id` has a detour, by whole pieces: a load asks before the service is built.
    pub(in crate::track) fn has_detour(&self, id: u32) -> bool {
        let Some(d) = self.line_data(id) else { return false };
        let edit = self.edit_from(id);
        let mut any = false;
        self.each_detour(id, &d, stored_runs(&d), edit.see(self, &d), |h| Some(h.whole_m(self)), |_, _, _, _| any = true);
        any
    }

    /// The box round piece `e`, None where it has no shape.
    pub(in crate::track) fn edge_box(&self, e: u32) -> Option<[f64; 4]> {
        self.edge_pieces(e).iter().map(|p| p.bbox()).reduce(join_box)
    }

    /// No way from node `a` to node `b` through box `q` is shorter than this, m.
    pub(in crate::track) fn past_box_m(&self, a: u32, q: [f64; 4], b: u32) -> f64 {
        let to_box = |n: u32| {
            let (x, y) = (self.node_x[n as usize], self.node_y[n as usize]);
            let (mid, half) = (wrap_dx(0.5 * (q[0] + q[2]) - x), 0.5 * (q[2] - q[0]));
            let near_y = y.clamp(q[1], q[3]);
            let d = 0f64.clamp(mid - half, mid + half).hypot(near_y - y);
            if self.frame().scaled() { d / merc_k(0.5 * (y + near_y)) } else { d }
        };
        to_box(a) + to_box(b)
    }
}
