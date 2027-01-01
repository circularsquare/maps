//! A save's track bytes do not record which lines ran. On an old save, every strict failure gets one free
//! mend off the undo history. After repairs, the edit's writer
//! retries running lines whose returns failed the fill or whose routes changed, except those already mended.

use std::collections::BTreeSet;

use super::*;
use super::crossovers::{detour::cycle_len_m, Laid, MidRun};
use crate::track::net::{CycleInput, RouteCost, View};
use crate::track::runs::RunStop;

/// What the last load's mend did.
#[derive(Default)]
pub(crate) struct MendOut {
    /// Every line as saved, for `load_changes`.
    pub was: Vec<crate::track::world::LineNote>,
    /// The lines mended, in id order.
    pub mended: Vec<u32>,
    pub laid: BTreeSet<u32>,
    /// The lines a repair or a one-time move gave another round trip or other tracks, so perhaps other end platforms.
    pub relaid: BTreeSet<u32>,
    /// The loops set One way (`one_way_old_loops`).
    pub one_way: BTreeSet<u32>,
    pub no_passing: Vec<u32>,
}

/// A line's data and kept return as they stood, and whether it passed the strict check then.
pub(super) type LineWas = (LineData, bool);

/// The stops of `d` the player pinned, as pinned.
fn pins(d: &LineData) -> Vec<RunStop> {
    d.circuit.runs().iter().flatten().filter(|s| s.picked()).cloned().collect()
}

impl TrackApi {
    pub(super) fn no_return(&self, l: u32) -> bool {
        matches!(self.w.net.check_line(l), Err(Issue::NoWayBack { .. } | Issue::NoLapBack { .. }))
    }

    /// Close the lenient window first so a missing cycle counts as a failure too. `retry` are lines an earlier call
    /// could not mend: this last try may lay crossovers anywhere, bare track ends too. Returns the lines it could not mend, in id order.
    pub(super) fn mend_old_cycles(&mut self, mend_loops: bool, link_broken: &[u32], retry: &[u32]) -> Vec<u32> {
        let net = &mut self.w.net;
        let lenient = std::mem::replace(&mut net.cycle_lenient, false);
        let net = &self.w.net;
        let open_lap = |l: u32| mend_loops && crate::track::net::stops_closed(net.line_stops(l))
            && self.no_return(l) && !self.runs_join(l);
        let mut m = Vec::new();
        let mut mids = Vec::new();
        for l in self.w.net.rail_lines() {
            let fails = lenient && net.check_line(l).is_err();
            let dropped = link_broken.binary_search(&l).is_ok();
            let again = retry.binary_search(&l).is_ok();
            if fails || open_lap(l) || dropped || again {
                m.push(l);
                mids.push(if again {
                    MidRun::LastTry
                } else if dropped || !self.stored_paths_run(l) {
                    MidRun::OwnTrack
                } else {
                    MidRun::Never
                });
            }
        }
        if m.is_empty() {
            return m;
        }
        let mended = self.mend_cycles(&m, &mids);
        // A line that loses a join after its first mend keeps only the final result.
        self.mend.mended.retain(|l| m.binary_search(l).is_err());
        self.mend.mended.extend(&mended);
        self.mend.mended.sort_unstable();
        // A lenient load settles its lines under the strict check only here, in the first call; any other load did so when
        // it opened. After that, a running line keeps its route past the crossovers laid for others.
        let only = (!self.w.net.conns_old).then_some(&m[..]);
        self.settle_mended(&m, only);
        m.retain(|l| mended.binary_search(l).is_err());
        m
    }

    /// 0.4 ran a loop set Both ways one lap where its track goes around only one way, so an old save's loop still without
    /// its return lap after the mends is set One way, on its saved lap where that runs. Call it once the load has stored
    /// every join: one stored since the mends can give the loop its return lap, so it looks for both laps first.
    pub(super) fn one_way_old_loops(&mut self) {
        let mut set = vec![];
        for l in self.w.net.rail_lines() {
            let net = &self.w.net;
            if !matches!(net.check_line(l), Err(Issue::NoLapBack { .. })) {
                continue;
            }
            let Some(saved) = net.line_data(l) else { continue };
            let view = View::of_built(self.w.was_built(l));
            let mut d = saved.clone();
            // The load leaves a loop it can't route without stops on its second lap.
            if d.circuit.runs()[1].is_empty() {
                let lap = crate::track::runs::return_lap(net, &d.circuit.runs()[0], &[], &d.path);
                d.circuit.update_runs(net, |runs| runs[1] = lap);
            }
            if d.circuit.runs()[1].is_empty() || !CycleInput::on_track(net, l, &mut d, view) {
                d = saved;
                super::lines::single_lap(net, &mut d);
                let saved_lap_runs = {
                    let rr = d.run_rules(net);
                    net.check_route_with(l, &d.stops, &d.path, true, None, d.rules(&rr, l), d.circuit.runs()).is_ok()
                };
                if !saved_lap_runs && !CycleInput::on_track(net, l, &mut d, view) {
                    continue;
                }
            }
            set.push((l, d));
        }
        if set.is_empty() {
            return;
        }
        let mut lines = vec![];
        for (l, d) in set {
            let one_way = d.one_way;
            // One way is a change of service, so storing it sets the rates from the rows, which can't hold rates that
            // differ by slot.
            let rates = self.w.net.line_tph[l as usize];
            if self.w.net.set_line(l, Some(d)).is_ok() {
                self.w.net.line_tph[l as usize] = rates;
                lines.push(l);
                if one_way {
                    self.mend.one_way.insert(l);
                }
            }
        }
        self.settle_mended(&lines, Some(&lines));
    }

    /// 0.4 ran a line without asking whether its way back was built, so an old save's line can load with it on planned
    /// track. That track is built free only where the line then runs and no other line breaks. Track in a planned move
    /// stays: building it makes the move.
    pub(super) fn build_old_returns(&mut self) {
        let net = &self.w.net;
        let ran: Vec<u32> = self.w.net.rail_lines().filter(|&l| net.check_line(l).is_ok()).collect();
        let waiting: Vec<u32> = ran.iter().copied().filter(|&l| self.w.was_built(l) && !net.line_constructed(l)).collect();
        if waiting.is_empty() {
            return;
        }
        for l in waiting {
            let net = &self.w.net;
            let mut edges: Vec<u32> = self.w.net.stored_paths(l).into_iter().flatten().filter(|&&p| !net.entry_built(p)).map(|&p| path_edge(p)).collect();
            edges.sort_unstable();
            edges.dedup();
            if edges.is_empty() || edges.iter().any(|&e| net.move_plan.touches_edge(net, e)) {
                continue;
            }
            let ops = self.construct_ops(&edges, &[], &[]);
            let Ok((inv, _, _)) = self.w.apply_rerouted(Op::Batch(ops)) else { continue };
            let net = &self.w.net;
            if !net.line_constructed(l) || ran.iter().any(|&x| net.check_line(x).is_err()) {
                let _ = self.w.apply_and_derive_raw(inv, true);
            }
        }
    }

    fn settle_mended(&mut self, lines: &[u32], only: Option<&[u32]>) {
        // Closing the lenient window can stop even a line whose mend made no edit.
        self.w.net.touch_lines(lines);
        self.w.settle_net_of(only);
    }

    /// Mend `lines` in id order (a crossover laid for one is existing track for the next): each line's cycle crossovers
    /// laid built like their hosts (mid-run ones as its entry in `mids` allows) and its runs written as its cheapest
    /// cycle, kept where the line then passes the strict check and every line on a piece it split passes as before,
    /// else rolled back. The lines mended.
    fn mend_cycles(&mut self, lines: &[u32], mids: &[MidRun]) -> Vec<u32> {
        let n = self.w.net.line_count() as u32;
        // (the lines that pass the strict check now: none of `lines` until it is mended)
        let mut ok: Vec<bool> = (0..n).map(|l| self.w.net.line_ok(l) && !self.w.net.line_broken[l as usize] && lines.binary_search(&l).is_err()).collect();
        lines
            .iter()
            .copied()
            .enumerate()
            .filter(|&(k, l)| {
                crate::progress::step_of("mending old lines", crate::progress::Unit::Lines, k, lines.len());
                let added = self.mend_one(l, &ok, mids[k], None);
                if added.is_some_and(|n| n > 0) {
                    self.mend.laid.insert(l);
                }
                ok[l as usize] = added.is_some();
                added.is_some()
            })
            .map(|(_, l)| l)
            .collect()
    }

    pub(super) fn far_end_lines(&self) -> Vec<u32> {
        let net = &self.w.net;
        self.w.net.rail_lines().filter(|&l| {
            !net.line_broken[l as usize] && CycleInput::line(net, l, View::of_built(net.line_constructed(l)))
                .is_some_and(|inp| net.far_end_turns(&inp.runs(), self.w.net.stored_paths(l), false).iter().any(|end| end.is_far()))
        }).collect()
    }

    /// A mend keeps the first repair that runs, found before the save's joins were all stored. Call it once every join and
    /// track step is done: each mended line left with a detour gets a last try.
    /// A save from 0.5 (`saved_since_04`) doesn't say which detours an earlier load's mend stored, so its other lines with
    /// one are routed again too, on existing track.
    pub(super) fn relay_detours(&mut self, saved_since_04: bool) {
        let lines = self.mend.mended.iter().copied().filter(|&l| self.w.net.has_detour(l)).collect();
        let laid = self.relay_load_lines(lines, Some(MidRun::LastTry));
        self.mend.laid.extend(laid);
        if saved_since_04 {
            let lines = self.w.net.rail_lines()
                .filter(|&l| self.mend.mended.binary_search(&l).is_err() && self.routed_by_game(l) && self.w.net.has_detour(l))
                .collect();
            self.relay_load_lines(lines, None);
        }
    }

    /// Lay the lines repaired so far once more, as an edit does, where a Terminal end lacks the way to the platform paired with
    /// its own; an end the player set needs none. A line the load mended gets its crossovers whatever the setting for automatic
    /// ones, as in its first mend. Call it once every join is stored, since until then the ways to a platform can't be read and
    /// `lit_turns` lays none, and before the steps that only move lines that run.
    pub(super) fn relay_old_ends(&mut self) {
        let (ok, auto) = (self.lines_running(), self.w.net.turnbacks_enabled());
        let mut kept = vec![];
        for l in self.mend.relaid.clone() {
            let net = &self.w.net;
            let short = |(end, run): (&crate::track::net::EndTurn, &Vec<RunStop>)| end.why.is_some()
                && end.station.is_some_and(|n| net.station_upgrades(n) & crate::track::upgrades::TERMINAL != 0)
                && !run.last().is_some_and(|s| s.stand().fixed());
            if !ok[l as usize] || !auto && self.mend.mended.binary_search(&l).is_err()
                || !crate::track::service::build_line(net, l).ends.iter().zip(net.line_runs(l)).any(short) {
                continue;
            }
            let Some(added) = self.mend_one(l, &ok, MidRun::Never, None) else { continue };
            kept.push(l);
            if added > 0 {
                self.mend.laid.insert(l);
            }
        }
        if !kept.is_empty() {
            // (every other line keeps its route past the crossovers laid for these)
            self.settle_mended(&kept, Some(&kept));
        }
    }

    /// Whether line `l` runs on built track by a route the player chose no part of but its stops.
    fn routed_by_game(&self, l: u32) -> bool {
        !self.line_broken(l) && self.w.was_built(l) && self.w.net.line_data(l).is_some_and(|d| {
            !d.exact && !d.circuit.has_vias() && d.xo_drops.is_empty() && !d.circuit.runs().iter().flatten().any(|s| s.is_pinned() || s.one)
        })
    }

    /// What line `l`'s stored round trip costs, and its length, m.
    fn stored_trip(&self, l: u32) -> (RouteCost, f64) {
        let net = &self.w.net;
        let paths = self.w.net.stored_paths(l).map(|p| p.to_vec());
        CycleInput::line(net, l, View::of_built(self.w.was_built(l)))
            .and_then(|inp| Some((net.cycle_rank(&inp.runs(), &paths)?, cycle_len_m(net, &inp.runs(), &paths))))
            .unwrap_or((RouteCost::INF, f64::INFINITY))
    }

    /// Lay each running line of `lines` again, with crossovers as `mid` allows, on existing track only where it is None.
    /// Both that and a last try are kept only onto a quicker and shorter round trip. Returns the lines given crossovers,
    /// in id order.
    pub(super) fn relay_load_lines(&mut self, mut lines: Vec<u32>, mid: Option<MidRun>) -> Vec<u32> {
        let mut laid = vec![];
        lines.sort_unstable();
        lines.dedup();
        if !lines.is_empty() {
            let ok = self.lines_running();
            lines.retain(|&l| ok[l as usize]);
            let lay = mid.filter(|_| self.w.net.turnbacks_enabled());
            let only_better = mid.is_none_or(|mid| mid == MidRun::LastTry);
            // Even a rejected relay leaves a running line to protect from later splits.
            let kept: Vec<_> = lines.iter().enumerate().filter_map(|(k, &l)| {
                crate::progress::step_of("line repairs", crate::progress::Unit::Lines, k, lines.len());
                let was = only_better.then(|| self.stored_trip(l));
                let added = if let Some(mid) = lay {
                    self.mend_one(l, &ok, mid, was)
                } else {
                    self.mend_on_track(l, &ok, was).then_some(0)
                };
                if added.is_some_and(|n| n > 0) {
                    laid.push(l);
                }
                added.map(|_| l)
            }).collect();
            if !kept.is_empty() {
                // (the other lines keep their routes past the crossovers a last try laid for these)
                self.settle_mended(&kept, only_better.then_some(&kept[..]));
            }
        }
        laid
    }

    fn mend_on_track(&mut self, l: u32, ok: &[bool], was: Option<(RouteCost, f64)>) -> bool {
        let mut laid = Laid::default();
        let kept = self.try_turns(l, None, &mut laid, |api, plan| api.keeps_mend(l, plan, ok, was));
        self.w.keep(laid.sketched);
        if kept {
            self.mend.relaid.insert(l);
        }
        kept
    }

    /// For each line, whether it runs and passes its check.
    fn lines_running(&self) -> Vec<bool> {
        let net = &self.w.net;
        (0..net.line_count() as u32).map(|l| net.line_ok(l) && !net.line_broken[l as usize] && net.check_line(l).is_ok()).collect()
    }

    /// Each rail line that fails its check takes a way on the track that is there, laying none. One with no way stays
    /// as it was.
    pub(super) fn route_broken_lines(&mut self) {
        let lines: Vec<u32> = self.w.net.rail_lines().filter(|&l| self.w.net.check_line(l).is_err()).collect();
        for l in lines {
            self.mend_on_track(l, &[], None);
        }
        self.w.derive_pending();
    }

    /// Whether line `l` runs as `laid` leaves it, on a round trip quicker and shorter (m) than `was` where given, and
    /// every line of `ok` on a piece it split still runs.
    pub(super) fn keeps_mend(&self, l: u32, laid: &Laid, ok: &[bool], was: Option<(RouteCost, f64)>) -> bool {
        let net = &self.w.net;
        let on_new = |x| self.w.net.stored_paths(x).into_iter().flatten().any(|&p| laid.edges.contains(&path_edge(p)));
        !laid.sketched.is_empty()
            && net.check_line(l).is_ok()
            && was.is_none_or(|(was, was_m)| {
                let (cost, m) = self.stored_trip(l);
                cost.better_than(was, 1e-3) && m < was_m
            })
            && (laid.edges.is_empty() || self.w.net.rail_lines().filter(|&x| x != l && ok[x as usize] && on_new(x)).all(|x| net.check_line(x).is_ok()))
    }

    /// A kept mend can add zero pieces when a new route works on existing track.
    fn mend_one(&mut self, l: u32, ok: &[bool], mid: MidRun, was: Option<(RouteCost, f64)>) -> Option<usize> {
        let mut laid = Laid::default();
        let mark = laid.mark();
        let mut sketched = false;
        let mut keep = self.try_turns(l, Some((true, mid)), &mut laid, |api, plan| {
            sketched |= !plan.sketched.is_empty();
            api.keeps_mend(l, plan, ok, was)
        });
        if keep {
            let laid_ends = crate::track::ends::LaidEnds::of(&laid.edges);
            // The first mend must leave Auto ends alone until all lines have placed their turns.
            let mut nodes = vec![];
            if !self.w.net.conns_old {
                nodes.extend(laid.edges.iter().filter(|&&e| self.w.net.edge_ok(e)).flat_map(|&e| [self.w.net.edge_a[e as usize], self.w.net.edge_b[e as usize]]));
            }
            let mut inv = Op::Batch(vec![]);
            let joined = self.w.lay_joins(&nodes, &laid_ends, None, false, false, &mut inv, &mut Default::default(), &mut Default::default()).is_ok();
            // Storing the joins can drop one of a laid piece's, never one between two other pieces: those are stored
            // already, and only a pair added here can be dropped.
            if !joined || !self.keeps_mend(l, &laid, ok, was) {
                let _ = self.w.apply_and_derive_trial(inv);
                keep = false;
            }
        }
        if keep {
            self.mend.relaid.insert(l);
            self.w.keep(laid.sketched);
            for &x in &laid.singles {
                if self.w.net.edge_ok(x) {
                    self.w.net.placed_turnbacks.insert((x, 0));
                }
            }
        } else {
            self.unlay_to(&mut laid, mark);
            // A crossover can break a neighbour even when this cycle needs no new track.
            if sketched {
                keep = self.mend_on_track(l, ok, was);
            }
        }
        keep.then_some(laid.edges.len())
    }

    /// Each line's data and strict standing before the load's repairs (`reroute_against_ways`,
    /// `reroute_off_passing_sides`, `move_off_through_tracks`), for `undo_worse`.
    pub(super) fn lines_before_repairs(&self) -> Vec<Option<LineWas>> {
        let net = &self.w.net;
        (0..net.line_count() as u32).map(|l| net.line_data(l).map(|d| (d, !net.line_broken[l as usize]))).collect()
    }

    /// A repair keeps a line only where it is no more broken than before and its pinned stops are
    /// where they were. Return the lines put back in the order of `changed`.
    pub(super) fn undo_worse(&mut self, was: &[Option<LineWas>], changed: &[u32]) -> Vec<u32> {
        let mut restored = vec![];
        for &l in changed {
            let Some(Some((d, ran))) = was.get(l as usize) else { continue };
            let net = &self.w.net;
            let worse = (*ran && net.line_broken[l as usize]) || net.line_data(l).is_some_and(|now| pins(&now) != pins(d));
            if worse && self.w.net.set_line(l, Some(d.clone())).is_ok() {
                restored.push(l);
            }
        }
        restored
    }
}

#[cfg(any(test, not(target_arch = "wasm32")))]
impl TrackApi {
    pub fn reroute_on_track(&mut self) {
        self.relay_load_lines(self.w.net.rail_lines().collect(), None);
    }
}

impl TrackApi {
    /// Line `id` as `d`, with the crossovers its cycle needs laid as the game's line-add lays them (built like their hosts)
    /// and its runs written as that cycle: one op, so one undo. A crossover that makes a fault gives way to the next place
    /// for it; also given, why the line was left without a way back. `from`: the line as it was.
    pub(super) fn cycle_line(&mut self, id: u32, mut d: LineData, from: crate::track::net::EditFrom) -> (Op, Option<Issue>) {
        let net = &self.w.net;
        if !d.exact && !d.stops.is_empty() && (d.circuit.runs()[0].is_empty() || d.circuit.runs()[0].len() != d.stops.len() || d.circuit.runs()[0].iter().zip(&d.stops).any(|(r, &s)| r.serves != s)) {
            use crate::track::runs::PathHint;
            let hint = if d.path.is_empty() { PathHint::Search(View::Planned.with_pick(d.pick)) } else { PathHint::Run0(&d.path, None) };
            d.circuit.set_runs(net, crate::track::runs::autofill(net, d.circuit.runs(), &d.stops, d.one_way, hint));
            d.back = None;
        }
        if !d.one_way && d.back.as_ref().is_none_or(|b| b.path.is_empty()) {
            let _ = CycleInput::on_track(net, id, &mut d, View::Planned);
        }
        let line = Op::Line { id, data: Some(d) };
        let (mut ops, mut why) = (vec![line.clone()], None);
        if let Ok(inv) = self.w.sketch(line, false) {
            let mut laid = Laid { checked: true, from, ..Laid::default() };
            self.pick_before_laying(id, Some(true), &mut laid);
            let res = self.lay_line(id, true, MidRun::Never, true, false, View::Planned, &mut laid, None);
            if !self.runs_join(id) {
                why = laid.fault.take().or(Some(match res {
                    Err(e) => {
                        let (from, to) = e.stops();
                        Issue::NoRoomForCrossovers { line: id, from, to }
                    }
                    Ok(()) => Issue::NoWayBack { line: id },
                }));
            }
            self.unsketch_laid(&mut laid);
            self.w.unsketch(inv);
            ops.extend(laid.ops);
        }
        (if ops.len() == 1 { ops.pop().unwrap() } else { Op::Batch(ops) }, why)
    }
}

/// `TrackApi::cycle_line` for test fixtures and the synthetic network (`bench::synth`).
#[cfg(any(test, not(target_arch = "wasm32")))]
pub fn cycle_line(w: &mut TrackWorld, id: u32, d: LineData) -> (Op, Option<Issue>) {
    let from = w.net.edit_from(id);
    cycle_line_from(w, id, d, from)
}

/// `cycle_line` for a line of `realsave`, which stores them all before it lays the first: each is laid as new, also where
/// crossovers laid for another gave it a way round.
#[cfg(any(test, not(target_arch = "wasm32")))]
pub fn cycle_new_line(w: &mut TrackWorld, id: u32, d: LineData) -> (Op, Option<Issue>) {
    cycle_line_from(w, id, d, crate::track::net::EditFrom::new_line())
}

#[cfg(any(test, not(target_arch = "wasm32")))]
fn cycle_line_from(w: &mut TrackWorld, id: u32, d: LineData, from: crate::track::net::EditFrom) -> (Op, Option<Issue>) {
    let mut api = TrackApi::of_world(std::mem::replace(w, TrackWorld::new(Network::new(0.0, 0.0, true))));
    let out = api.cycle_line(id, d, from);
    *w = api.into_world();
    out
}

#[cfg(test)]
#[path = "mend_tests.rs"]
pub(crate) mod mend_tests;
