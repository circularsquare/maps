//! T-5415b (notes/T-5415.md sections 1, 3 and 4.4): where a rail line's crossovers come from.
//!
//! **The rule.** A line runs its cheapest full cycle (`Network::route_cycle`), and the crossovers laid for it are
//! exactly the candidates that cycle uses, each where the placer finds room nearest the spot the search priced; a
//! candidate the placer refuses is disabled and the cycle searched again. No track's way changes: a train turns on
//! one-way double track through a stub turn (`stubturn.rs`). The one obligation outside that ranking is Rule 1: at a
//! Terminal terminus both legs of the arrival-side scissors, whether or not the cycle crosses them. A line keeps its own
//! routed runs where they already join into one cycle, and otherwise takes the cycle's, so no run jumps tracks.

use super::*;
use crate::track::net::{Candidate, Candidates, Cycle, CycleRuns, RoutedBack, RunStop, Through, TurnCosts, exact_closed};
use crate::track::vias::HopVia;

/// A line's cycle to search, owned (`CycleRuns` borrows it).
pub(in crate::track::wasm) struct CycleInput {
    pub runs: [Vec<u32>; 2],
    vias: [Vec<(usize, HopVia)>; 2],
    exact: [Vec<RunStop>; 2],
    one_way: bool,
    tram: bool,
    line: u32,
    turn_s: TurnCosts,
}

impl CycleInput {
    /// Line `id` running `d`: each run's stops as its routed `path` serves them (`routed`; `way_stops` gives run 1 in
    /// run 0's order), or as the stops are written (out along them and back the reverse way) for an edit not yet
    /// routed. Bus and ferry lines have no cycle.
    pub fn of(net: &Network, id: u32, d: &LineData, _routed: bool) -> Option<CycleInput> {
        if d.bus.is_some() || d.ferry.is_some() || d.runs[0].len() < 2 {
            return None;
        }
        let is_loop = exact_closed(&d.runs[0]);
        let one_way = d.one_way && is_loop;
        let nodes = |r: &[RunStop]| r.iter().map(|s| s.node).collect::<Vec<u32>>();
        let rev = |s: &[u32]| s.iter().rev().copied().collect::<Vec<u32>>();
        let r0 = nodes(&d.runs[0]);
        let (r1, ex1) = if one_way {
            (vec![], vec![])
        } else if is_loop && d.runs[1].is_empty() {
            (rev(&r0), vec![])
        } else if d.runs[1].len() < 2 {
            return None;
        } else {
            let r1_nodes = nodes(&d.runs[1]);
            if !is_loop && (r0.last() != r1_nodes.first() || r0.first() != r1_nodes.last()) {
                return None;
            }
            (r1_nodes, d.runs[1].clone())
        };
        let runs = [r0, r1];
        let vias = [0, 1].map(|r| net.hop_vias(&runs[r], &d.vias, r as u8).iter().map(|v| (v.hop_idx as usize, v.hop_via())).collect());
        let tram = net.stops_tram(&runs[0]) || net.stops_tram(&runs[1]) || net.path_tram(&d.path);
        Some(CycleInput {
            vias,
            exact: [d.runs[0].clone(), ex1],
            one_way,
            tram,
            line: id,
            turn_s: TurnCosts { terminus_s: d.turnaround_s as f64, dwell_s: d.dwell_s as f64 },
            runs,
        })
    }

    /// Live line `l` as it stands.
    pub fn line(net: &Network, l: u32) -> Option<CycleInput> {
        Self::of(net, l, &net.line_data(l)?, true)
    }

    pub fn runs(&self) -> CycleRuns<'_> {
        CycleRuns {
            runs: [&self.runs[0], &self.runs[1]],
            vias: [&self.vias[0], &self.vias[1]],
            one_way: self.one_way,
            tram: self.tram,
            line: Some(self.line),
            turn_s: self.turn_s,
            exact: [&self.exact[0], &self.exact[1]],
            fresh: &[],
        }
    }

    /// Edit `d` of line `id`, not yet routed, as its cheapest cycle on existing track: run 0's path, and its return
    /// named by the stops `way_stops` gives that path (as the return a later edit keeps is, `keep_continuous_back`).
    pub fn route_edit(net: &Network, id: u32, d: &LineData) -> Option<(Vec<PathEntry>, Option<RoutedBack>)> {
        let inp = Self::of(net, id, d, false)?;
        let [r0, r1] = net.route_cycle(&inp.runs(), None)?.runs;
        let mut ld = d.clone();
        ld.path = r0.clone();
        ld.sync_views(net);
        let back = (!r1.is_empty()).then(|| RoutedBack { stops: ld.routed_back_stops(net, id), path: r1 });
        Some((r0, back))
    }

    /// Without the line's Auto platform preferences (a waypoint edit, whose own picks may be what it moves off).
    pub fn without_plats(mut self) -> CycleInput {
        for run in &mut self.exact {
            for s in run {
                if !s.is_pinned() {
                    s.side = crate::track::runs::EXACT_ONLY;
                    s.place = None;
                }
            }
        }
        self
    }
}

/// Crossovers sketched for one edit and not yet committed: the ops, their inverses, what they allocated, each one's
/// record, single, preview and spec.
#[derive(Default)]
pub(in crate::track::wasm) struct Laid {
    pub ops: Vec<Op>,
    pub sketched: Vec<Op>,
    pub nodes: Vec<u32>,
    pub edges: Vec<u32>,
    pub placed: Vec<((u32, u32), TurnbackRecord)>,
    pub singles: Vec<u32>,
    pub previews: Vec<Vec<Pi>>,
    pub specs: Vec<CrossoverSpec>,
}

impl Laid {
    fn mark(&self) -> [usize; 8] {
        [self.ops.len(), self.sketched.len(), self.nodes.len(), self.edges.len(), self.placed.len(), self.singles.len(), self.previews.len(), self.specs.len()]
    }
}

/// The most times one line's cycle is searched again while laying its crossovers or after a refusal (T-5462: short
/// auto-crossovers split a throat into more pieces, each a candidate the search may try and refuse, t5228 Way B).
const LAY_ROUNDS: usize = 32;

/// Which mid-run lane-change crossovers `lay_input` may lay.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum MidRun {
    Lay,
    /// Only until a cycle closes without them (the rest are a detour offer's).
    UntilClosed,
    /// Turnbacks only.
    Never,
}

impl TrackApi {
    /// Unsketch and release everything `laid` gained since `mark`.
    fn unlay_to(&mut self, laid: &mut Laid, mark: [usize; 8]) {
        for inv in laid.sketched.drain(mark[1]..).rev().collect::<Vec<_>>() {
            self.w.unsketch(inv);
        }
        let (nodes, edges) = (laid.nodes.split_off(mark[2]), laid.edges.split_off(mark[3]));
        self.release(&nodes, &edges);
        laid.ops.truncate(mark[0]);
        laid.placed.truncate(mark[4]);
        laid.singles.truncate(mark[5]);
        laid.previews.truncate(mark[6]);
        laid.specs.truncate(mark[7]);
    }

    /// Unsketch all of `laid`, keeping its ops and allocations for the commit.
    pub(super) fn unsketch_laid(&mut self, laid: &mut Laid) {
        for inv in std::mem::take(&mut laid.sketched).into_iter().rev() {
            self.w.unsketch(inv);
        }
    }

    /// Sketch crossover `plan` (joining track `keys`, a turnback where `turn`) into `out`; false where it does not fit.
    pub(super) fn lay_plan(&mut self, plan: PlannedCrossover, keys: [u8; 2], turn: bool, out: &mut Laid) -> bool {
        match self.w.sketch(Op::Batch(plan.ops.clone()), false) {
            Ok(inv) => {
                out.sketched.push(inv);
                out.ops.extend(plan.ops);
                out.nodes.extend(plan.nodes);
                out.edges.extend(plan.edges);
                out.placed.push(((plan.single, plan.single_end0), TurnbackRecord::default()));
                out.singles.push(plan.single);
                out.previews.push(plan.verts);
                out.specs.push(CrossoverSpec { ends: [plan.ends[0].1, plan.ends[1].1], keys, way: 3, turn });
                true
            }
            Err(_) => {
                self.release(&plan.nodes, &plan.edges);
                false
            }
        }
    }

    /// Lay candidate `c` of cycle `cy`: a turnback behind where the train arrives at its stop, or a crossover from the
    /// start of the part it is crossed in; Err with the stops either side where the placer finds no room, Ok laying
    /// nothing where `cy`'s path does not cross `c`, else Ok with the stop a turnback was laid for.
    pub(super) fn lay_candidate(&mut self, c: Candidate, cy: &Cycle, built: bool, out: &mut Laid) -> Result<Option<u32>, (u32, u32)> {
        let all: Vec<PathEntry> = cy.runs.iter().flatten().copied().collect();
        let keys = |p: PathEntry, q: PathEntry| [path_key(p), path_key(q)];
        let at = (0..all.len()).find(|&i| {
            let (p, q) = (all[i], all[(i + 1) % all.len()]);
            if let Some(n) = c.far {
                return path_edge(p) == path_edge(q) && path_dir(p) != path_dir(q) && self.w.net.path_nodes(p).1 == n;
            }
            path_edge(p) == c.piece && path_edge(q) == c.piece && path_part(p) == c.part && path_part(q) == c.part && {
                let k = keys(p, q);
                k == [c.a_key, c.b_key] || k == [c.b_key, c.a_key]
            }
        });
        let Some(i) = at else { return Ok(None) };
        let (p, q) = (all[i], all[(i + 1) % all.len()]);
        let net = &self.w.net;
        let station = net.path_nodes(p).1;
        let recs = &net.edge_recs[c.piece as usize];
        let (Some(sp), Some(sq)) = (recs.slot_of(path_key(p)), recs.slot_of(path_key(q))) else { return Err((station, station)) };
        let (sp, sq) = (sp as usize, sq as usize);
        if path_dir(p) != path_dir(q) {
            let need = TurnNeed::at(net, station, c.piece, path_dir(p), sp, sq);
            // (another of the cycle's crossovers in the same part shares its room: each gets half)
            let shared = cy.laid.iter().any(|o| *o != c && o.piece == c.piece && o.part == c.part);
            let half = shared.then(|| net.entry_d(p).map(|d| net.d_window(d))).flatten().map(|(w0, w1, _)| (w1 - w0 - BRANCH_CLEAR - 2.0) * 0.5);
            let cap = if c.far.is_some() { None } else { half };
            let start = if c.far.is_some() { self.far_start(&need) } else { self.arrival_start(&need) };
            // (a turn's diagonal leads from the arrival track to the leaving one away from the stop; the other way round
            // it is the facing leg a train crosses before running in to a platform on the leaving track only)
            let k = keys(p, q);
            let facing = c.far.is_none() && [c.a_key, c.b_key] != if path_dir(p) == 1 { k } else { [k[1], k[0]] };
            return if self.lay_turn(&need, start, facing, built, cap, out) { Ok(Some(station)) } else { Err((station, station)) };
        }
        let stops: Vec<u32> = all.iter().map(|&x| net.path_nodes(x).1).filter(|&n| net.platform_len(n) > 0).collect();
        let near = |i: usize, back: bool| {
            let mut k = i;
            for _ in 0..all.len() {
                k = if back { (k + all.len() - 1) % all.len() } else { (k + 1) % all.len() };
                let n = net.path_nodes(all[k]).1;
                if stops.contains(&n) {
                    return n;
                }
            }
            station
        };
        let (from, to) = (near(i + 1, true), near(i, false));
        let Some((w0, w1, _)) = net.entry_d(p).map(|d| net.d_window(d)) else { return Err((from, to)) };
        let dir = path_dir(p);
        let spot = [false, true].into_iter().find_map(|agg| self.spot_on_piece_ex(c.piece, (w0, w1), [sp, sq], dir == 1, None, None, agg).map(|s| (s, agg)));
        let Some(([lo, hi], agg)) = spot else { return Err((from, to)) };
        let clicks = if dir == 0 { [lo, hi] } else { [hi, lo] };
        let Ok(plan) = self.plan_crossover_ex(c.piece, clicks, [sp, sq], 3, built && self.w.net.edge_built[c.piece as usize], agg) else { return Err((from, to)) };
        if self.lay_plan(plan, keys(p, q), false, out) { Ok(None) } else { Err((from, to)) }
    }

    /// Where a far-flavour turn for `need` starts past the platform: `(edge, start_s, fwd, slots)` as `arrival_start`.
    fn far_start(&self, need: &TurnNeed) -> Option<(u32, f64, bool, [usize; 2])> {
        let net = &self.w.net;
        let (e, dir, reach) = (need.edge, need.dir_in, net.platform_reach(need.station));
        if let Some((ae, mid)) = net.anchor_of(need.station).filter(|a| a.0 == e) {
            return Some((ae, if dir == 0 { mid + reach } else { mid - reach }, dir == 0, [need.slot_in, need.slot_out]));
        }
        let end = 1 - dir as usize;
        let (o, which, a) = net.track_step(e, end, need.slot_in, Through::Plain)?;
        let (_, _, b) = net.track_step(e, end, need.slot_out, Through::Plain)?;
        let len = net.edge_len[o as usize];
        Some((o, if which == 0 { reach.min(len) } else { (len - reach).max(0.0) }, which == 0, [a, b]))
    }

    /// Lay a turnback for `need` walking out from `start` (`arrival_start`, or `far_start` past the platform; the facing
    /// leg of a scissors where `facing`), nearest the platform within the terminal throat; false where none fits. T-5462:
    /// where the other leg is there already, on its two nodes as an X scissors when it takes one.
    pub(super) fn lay_turn(&mut self, need: &TurnNeed, start: Option<(u32, f64, bool, [usize; 2])>, facing: bool, built: bool, cap: Option<f64>, out: &mut Laid) -> bool {
        let Some((e, s, fwd, slots)) = start else { return false };
        let net = &self.w.net;
        let mate = crossover_on_side_info_net(net, need.station, e, s, fwd, slots, Some(!facing));
        let x_host = mate.filter(|&(x, mid_e, _, _)| {
            let ends = |q: u32| [net.edge_a[q as usize], net.edge_b[q as usize]];
            let [p, q] = ends(x);
            ends(mid_e) == [p, q] || ends(mid_e) == [q, p]
        });
        if let Some((_, mid_e, mid_far_w, mid_slots)) = x_host {
            // (as tight as its mate, which may have been fitted down to `min_radius`)
            if self.lay_alongside(mid_e, mid_slots, facing == (mid_far_w == 1), built, true, out) {
                return true;
            }
        }
        let Some(spot) = [false, true].into_iter().find_map(|agg| self.spot_on_side_ex(need.station, e, s, fwd, slots, cap, agg)) else { return false };
        if spot.parallel_host {
            return self.lay_alongside(spot.edge, spot.slots, facing != spot.toward_hi, built, spot.aggressive, out);
        }
        let keys = spot.slots.map(|x| self.w.net.edge_recs[spot.edge as usize].recs()[x].key);
        let xo_built = built && self.w.net.edge_built[spot.edge as usize];
        let [lo, hi] = spot.span;
        let clicks = if facing == spot.toward_hi { [lo, hi] } else { [hi, lo] };
        let Ok(plan) = self.plan_crossover_ex(spot.edge, clicks, spot.slots, 3, xo_built, spot.aggressive) else { return false };
        self.lay_plan(plan, keys, true, out)
    }

    /// Lay a two-way crossover single between `slots` of existing crossover host `mid_e` on its two nodes
    /// (`plan_parallel_crossover`); false where it does not fit.
    fn lay_alongside(&mut self, mid_e: u32, slots: [usize; 2], from_hi: bool, built: bool, aggressive: bool, out: &mut Laid) -> bool {
        let xo_built = built && self.w.net.edge_built[mid_e as usize];
        let Some((ops, edges, key)) = self.plan_parallel_crossover(mid_e, slots, from_hi, 3, xo_built, aggressive) else { return false };
        match self.w.sketch(Op::Batch(ops.clone()), false) {
            Ok(inv) => {
                out.sketched.push(inv);
                out.ops.extend(ops);
                out.edges.extend(edges);
                out.placed.push((key, TurnbackRecord::default()));
                out.singles.push(key.0);
                true
            }
            Err(_) => {
                self.release(&[], &edges);
                false
            }
        }
    }

    /// Lay the crossovers cycle `inp` needs, one per round so each subsequent candidate sees fresh piece ids after
    /// earlier splits; on a refusal disable that candidate and search again. Mid-run lane-change candidates as `mid`
    /// allows. Err with the stops either side of a candidate no room was found for when no cycle closes without it.
    pub(super) fn lay_input(&mut self, inp: &CycleInput, built: bool, mid: MidRun, out: &mut Laid) -> Result<(), (u32, u32)> {
        let mut cands = Candidates { turns_only: mid == MidRun::Never, ..Candidates::default() };
        let mut refused = None;
        let mut best_closed = f64::INFINITY;
        let mut mark_closed = out.mark();
        // (each turnback this call lays and the stop it was laid for; the plan's other singles turn no stop of theirs)
        let mut turned_at: Vec<(u32, u32)> = vec![];
        // (each candidate laid, with the index in `out.singles` and the id of the first single laid for it)
        let mut laid_for: Vec<(Candidate, usize, u32)> = vec![];
        for _ in 0..LAY_ROUNDS {
            let fresh: Vec<(u32, Option<u32>)> = out.singles.iter().map(|&s| (s, turned_at.iter().find(|x| x.0 == s).map(|x| x.1))).collect();
            let runs = CycleRuns { fresh: &fresh, ..inp.runs() };
            if let Some(ex) = self.w.net.route_cycle(&runs, None) {
                if ex.cost_s < best_closed - 1e-3 {
                    best_closed = ex.cost_s;
                    mark_closed = out.mark();
                }
                if mid == MidRun::UntilClosed {
                    cands.turns_only = true;
                }
            }
            let Some(cy) = self.w.net.route_cycle(&runs, Some(&mut cands)) else {
                if best_closed.is_finite() && out.singles.len() > mark_closed[5] {
                    self.unlay_to(out, mark_closed);
                }
                return refused.map_or(Ok(()), Err);
            };
            let Some(&c) = cy.laid.first() else {
                if best_closed.is_finite() && out.singles.len() > mark_closed[5] {
                    self.unlay_to(out, mark_closed);
                }
                return Ok(());
            };
            // (offered again while what was laid for it stands: the cycle does not run that, so another copy along the
            // throat would not serve it either)
            if laid_for.iter().any(|&(x, i, s)| x == c && out.singles.get(i) == Some(&s)) {
                cands.disabled.push(c);
                continue;
            }
            let mark = out.mark();
            match self.lay_candidate(c, &cy, built, out) {
                // (not found on the cycle's path: searching again would offer it again every round)
                Ok(_) if out.mark() == mark => cands.disabled.push(c),
                Ok(stop) => {
                    laid_for.extend(out.singles.get(mark[5]).map(|&s| (c, mark[5], s)));
                    let new = &out.singles[mark[5]..];
                    turned_at.retain(|x| !new.contains(&x.0));
                    turned_at.extend(stop.into_iter().flat_map(|n| new.iter().map(move |&s| (s, n))));
                }
                Err(stops) => {
                    // Unlay speculative crossovers laid since the last closed cycle when `c` was on a piece predating
                    // them, so a crossover laid for a later-refused candidate is not left behind as an orphan.
                    if !out.edges[mark_closed[3]..mark[3]].contains(&c.piece) {
                        self.unlay_to(out, mark_closed);
                    } else {
                        self.unlay_to(out, mark);
                    }
                    cands.disabled.push(c);
                    refused = Some(stops);
                }
            }
        }
        if best_closed.is_finite() && out.singles.len() > mark_closed[5] {
            self.unlay_to(out, mark_closed);
        }
        refused.map_or(Ok(()), Err)
    }

    /// Sketch `cycle_run_ops` for line `l` into `out` when its stored runs do not already join (or `force` after
    /// laying new crossovers).
    pub(super) fn sketch_cycle_runs(&mut self, l: u32, force: bool, out: &mut Laid) {
        let ops = self.cycle_run_ops(l, force);
        if !ops.is_empty() {
            if let Ok(inv) = self.w.sketch(Op::Batch(ops.clone()), false) {
                out.sketched.push(inv);
                out.ops.extend(ops);
            }
        }
    }

    /// Whether existing cycle `cy` already has both arrival-side scissors legs at every Terminal terminus on the track
    /// pair `cy` uses there (so Rule 1 needs nothing new, and a 4-track line reusing an existing pair's scissors does
    /// not lay orphan scissors on another pair first).
    fn cycle_has_terminal_scissors(&self, cy: &Cycle) -> bool {
        let net = &self.w.net;
        [cy.runs[0].last().copied(), cy.runs[1].last().copied()].into_iter().flatten().all(|a| {
            let station = net.path_nodes(a).1;
            if net.station_upgrades(station) & crate::track::upgrades::TERMINAL == 0 {
                return true;
            }
            let e = net.anchor_of(station).map_or(path_edge(a), |x| x.0);
            if !net.edge_ok(e) || net.edge_tracks[e as usize] < 2 || path_edge(a) != e {
                return true;
            }
            let recs = &net.edge_recs[e as usize];
            let Some(s_in) = recs.slot_of(path_key(a)).map(|s| s as usize) else { return true };
            let other = (0..recs.n() as usize).filter(|&s| s != s_in && slot_has_platform(net, station, e, s, false)).min_by_key(|&s| s.abs_diff(s_in));
            let Some(s_out) = other.or_else(|| recs.recs()[s_in].partner.and_then(|k| recs.slot_of(k)).map(|s| s as usize)) else { return true };
            let need = TurnNeed::at(net, station, e, path_dir(a), s_in, s_out);
            [false, true].into_iter().all(|f| self.throat_crossover(&need, Some(f)).is_some())
        })
    }

    /// Lay Rule 1's Terminal scissors (before the cost search), then line `l`'s cycle crossovers (mid-run ones as `mid`
    /// allows, the rest left to `check_detour_offer`), then write its runs as one cycle where they do not already join.
    /// Err as `lay_input`, only where `refuse`.
    pub(super) fn lay_line(&mut self, l: u32, built: bool, mid: MidRun, refuse: bool, out: &mut Laid) -> Result<(), (u32, u32)> {
        let existing = CycleInput::line(&self.w.net, l).and_then(|inp| self.w.net.route_cycle(&inp.runs(), None));
        if !existing.as_ref().is_some_and(|cy| self.cycle_has_terminal_scissors(cy)) {
            self.ensure_terminal_scissors(l, built, out);
        }
        let Some(inp) = CycleInput::line(&self.w.net, l) else { return Ok(()) };
        let before = out.singles.len();
        let res = self.lay_input(&inp, built, mid, out);
        self.sketch_cycle_runs(l, out.singles.len() > before, out);
        if refuse { res } else { Ok(()) }
    }

    /// Whether live line `l` closes a cycle on existing track now.
    pub(super) fn line_cycle_closes(&self, l: u32) -> bool {
        CycleInput::line(&self.w.net, l).is_some_and(|inp| self.w.net.route_cycle(&inp.runs(), None).is_some())
    }

    /// Line `l`'s stored runs joined as one cycle (each step a move, turn or stub turn, closing onto the first entry).
    fn runs_join(&self, l: u32) -> bool {
        let net = &self.w.net;
        let path = net.line_path(l);
        let Some((_, back)) = net.back_run(l) else { return false };
        let all: Vec<PathEntry> = path.iter().chain(back.iter()).copied().collect();
        !path.is_empty() && !back.is_empty() && all.windows(2).chain([[*all.last().unwrap(), all[0]].as_slice()]).all(|w| path_edge(w[0]) == path_edge(w[1]) && path_dir(w[0]) == path_dir(w[1]) || net.steps_on(w[0], w[1]))
    }

    /// The ops writing open line `l`'s cheapest existing cycle as its runs, where its stored runs do not join (or `force`).
    pub(in crate::track::wasm) fn cycle_run_ops(&self, l: u32, force: bool) -> Vec<Op> {
        let net = &self.w.net;
        let Some(mut d) = net.line_data(l) else { return vec![] };
        if closed(&d.stops) || d.path.is_empty() || net.is_share(l) || (!force && self.runs_join(l)) {
            return vec![];
        }
        let Some(inp) = CycleInput::line(net, l) else { return vec![] };
        let Some(cy) = net.route_cycle(&inp.runs(), None).filter(|cy| !cy.runs[0].is_empty() && !cy.runs[1].is_empty()) else { return vec![] };
        crate::track::runs::settle_auto(net, &mut d.runs, &cy.runs);
        d.path = cy.runs[0].clone();
        d.sync_views(net);
        let back_stops = d.routed_back_stops(net, l);
        let back = RoutedBack { stops: back_stops, path: cy.runs[1].clone() };
        vec![Op::Line { id: l, data: Some(d) }, Op::Back { id: l, back: Some(back) }]
    }

    /// The turns at each end of open line `l`'s runs on a piece of 2+ tracks: the track it arrives on and the nearest
    /// other track with a platform there.
    pub(super) fn line_turns(&self, l: u32) -> Vec<TurnNeed> {
        let net = &self.w.net;
        let path = net.line_path(l);
        if closed(net.line_stops(l)) || path.is_empty() || net.is_bus(l) || net.is_ferry(l) {
            return vec![];
        }
        let Some(back) = net.back_path(l).filter(|b| !b.is_empty()) else { return vec![] };
        let mut out: Vec<TurnNeed> = vec![];
        for a in [*path.last().unwrap(), *back.last().unwrap()] {
            let station = net.path_nodes(a).1;
            let e = net.anchor_of(station).map_or(path_edge(a), |x| x.0);
            if !net.edge_ok(e) || net.edge_tracks[e as usize] < 2 || path_edge(a) != e {
                continue;
            }
            let recs = &net.edge_recs[e as usize];
            let Some(s_in) = recs.slot_of(path_key(a)).map(|s| s as usize) else { continue };
            let other = (0..recs.n() as usize).filter(|&s| s != s_in && slot_has_platform(net, station, e, s, false)).min_by_key(|&s| s.abs_diff(s_in));
            if let Some(s_out) = other.or_else(|| recs.recs()[s_in].partner.and_then(|k| recs.slot_of(k)).map(|s| s as usize)) {
                if !out.iter().any(|n| n.station == station) {
                    out.push(TurnNeed::at(net, station, e, path_dir(a), s_in, s_out));
                }
            }
        }
        out
    }

    /// Rule 1: at each Terminal terminus of line `l`, both legs of the arrival-side scissors, the trailing one first
    /// (T-5462: the facing one across its two nodes as an X where it fits there, `lay_turn`).
    pub(super) fn ensure_terminal_scissors(&mut self, l: u32, built: bool, out: &mut Laid) {
        for need in self.line_turns(l).into_iter().filter(|n| n.is_terminal) {
            for facing in [false, true] {
                let need = self.line_turns(l).into_iter().find(|n| n.station == need.station).unwrap_or(need);
                if self.throat_crossover(&need, Some(facing)).is_none() {
                    let start = self.arrival_start(&need);
                    self.lay_turn(&need, start, facing, built, None, out);
                }
            }
        }
    }

    /// The crossover of `need`'s two tracks nearest its platform on the arrival side, within the terminal throat
    /// (trailing or facing as `facing` asks, either where None).
    pub(super) fn throat_crossover(&self, need: &TurnNeed, facing: Option<bool>) -> Option<u32> {
        let (e, s, fwd, slots) = self.arrival_start(need)?;
        crossover_on_side_info_net(&self.w.net, need.station, e, s, fwd, slots, facing).map(|x| x.0)
    }

    /// T-5415 section 4.4: the crossovers line `l` uses: those its runs cross, and both legs of each Terminal terminus's
    /// arrival-side scissors.
    pub(in crate::track::wasm) fn line_crossovers(&self, l: u32) -> Vec<u32> {
        let net = &self.w.net;
        let mut out: Vec<u32> = vec![];
        let back = net.back_path(l).unwrap_or_default();
        for e in net.line_path(l).iter().chain(back.iter()).map(|&p| path_edge(p)) {
            if net.is_crossover_single(e) && !out.contains(&e) {
                out.push(e);
            }
        }
        for need in self.line_turns(l).into_iter().filter(|n| n.is_terminal) {
            for facing in [false, true] {
                if let Some(x) = self.throat_crossover(&need, Some(facing)).filter(|x| !out.contains(x)) {
                    out.push(x);
                }
            }
        }
        out
    }
}

#[cfg(test)]
#[path = "turns_tests.rs"]
mod turns_tests;
