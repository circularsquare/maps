//! A save's track bytes do not record which lines ran. On an old save, every strict failure gets one free
//! mend off the undo history. After repairs, the edit's writer
//! retries running lines whose returns failed the fill or whose routes changed, except those already mended.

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
    pub laid: Vec<u32>,
    /// The loops set One way, in id order (`one_way_old_loops`).
    pub one_way: Vec<u32>,
    pub no_passing: Vec<u32>,
}

/// Every line's trains, rates and departures as loaded, put back after the mend so each line runs what it was saved
/// with (a stopped one keeps them for when it is fixed).
struct SavedFleet {
    tph: Vec<[f32; SLOTS]>,
    tph_rest: Vec<[f32; SLOTS]>,
    trains: Vec<Option<[u32; 3]>>,
    auto: Vec<Option<[u32; 3]>>,
    phase: [Vec<[f32; SLOTS]>; 2],
    split: [Vec<[f32; SLOTS]>; 2],
    end_k: Vec<[Option<[u32; 2]>; SLOTS]>,
}

impl SavedFleet {
    fn of(n: &Network) -> SavedFleet {
        SavedFleet {
            tph: n.line_tph.clone(),
            tph_rest: n.line_tph_rest.clone(),
            trains: n.line_trains.clone(),
            auto: n.line_auto.clone(),
            phase: [n.line_phase.clone(), n.line_phase_rest.clone()],
            split: [n.line_split.clone(), n.line_split_rest.clone()],
            end_k: n.line_end_k.clone(),
        }
    }

    fn restore(self, n: &mut Network) {
        let [phase, phase_rest] = self.phase;
        let [split, split_rest] = self.split;
        (n.line_tph, n.line_tph_rest, n.line_trains, n.line_auto) = (self.tph, self.tph_rest, self.trains, self.auto);
        (n.line_phase, n.line_phase_rest, n.line_split, n.line_split_rest) = (phase, phase_rest, split, split_rest);
        n.line_end_k = self.end_k;
    }
}

/// A line's data and kept return as they stood, and whether it passed the strict check then.
pub(super) type LineWas = (LineData, bool);

/// The stops of `d` the player pinned, as pinned.
fn pins(d: &LineData) -> Vec<RunStop> {
    d.runs.iter().flatten().filter(|s| s.is_pinned()).cloned().collect()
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
        for l in self.rail_lines() {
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
        let fleet = SavedFleet::of(net);
        let mended = self.mend_cycles(&m, &mids);
        // A line that loses a join after its first mend keeps only the final result.
        self.mend.mended.retain(|l| m.binary_search(l).is_err());
        self.mend.mended.extend(&mended);
        self.mend.mended.sort_unstable();
        self.mend.laid.sort_unstable();
        self.mend.laid.dedup();
        fleet.restore(&mut self.w.net);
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
        for l in self.rail_lines() {
            let net = &self.w.net;
            if !matches!(net.check_line(l), Err(Issue::NoLapBack { .. })) {
                continue;
            }
            let Some(saved) = net.line_data(l) else { continue };
            let view = View::of_built(self.w.was_built(l));
            let mut d = saved.clone();
            // The load leaves a loop it can't route without stops on its second lap.
            if d.runs[1].is_empty() {
                d.runs[1] = crate::track::runs::return_lap(net, &d.runs[0], &[], &d.path);
            }
            if d.runs[1].is_empty() || !CycleInput::on_track(net, l, &mut d, view) {
                d = saved;
                if !super::lines::single_lap(net, &mut d) {
                    continue;
                }
                let saved_lap_runs = {
                    let rr = d.run_rules(net);
                    net.check_route_with(l, &d.stops, &d.path, true, None, d.rules(&rr, l), &d.runs).is_ok()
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
        let fleet = SavedFleet::of(&self.w.net);
        let mut lines = vec![];
        for (l, d) in set {
            let one_way = d.one_way;
            if self.w.net.set_line(l, Some(d)).is_ok() {
                lines.push(l);
                if one_way {
                    self.mend.one_way.push(l);
                }
            }
        }
        fleet.restore(&mut self.w.net);
        self.settle_mended(&lines, Some(&lines));
    }

    /// 0.4 ran a line without asking whether its way back was built, so an old save's line can load with it on planned
    /// track. That track is built free only where the line then runs and no other line breaks. Track in a planned move
    /// stays: building it makes the move.
    pub(super) fn build_old_returns(&mut self) {
        let net = &self.w.net;
        let ran: Vec<u32> = self.rail_lines().filter(|&l| net.check_line(l).is_ok()).collect();
        let waiting: Vec<u32> = ran.iter().copied().filter(|&l| self.w.was_built(l) && !net.line_constructed(l)).collect();
        if waiting.is_empty() {
            return;
        }
        let fleet = SavedFleet::of(net);
        for l in waiting {
            let net = &self.w.net;
            let mut edges: Vec<u32> = self.stored_paths(l).into_iter().flatten().filter(|&&p| !net.entry_built(p)).map(|&p| path_edge(p)).collect();
            edges.sort_unstable();
            edges.dedup();
            if edges.is_empty() || edges.iter().any(|&e| net.move_plan.touches_edge(net, e)) {
                continue;
            }
            let ops = self.construct_ops(&edges, &[], &[]);
            let Ok((inv, _, _)) = self.w.apply_rerouted(Op::Batch(ops), true) else { continue };
            let net = &self.w.net;
            if !net.line_constructed(l) || ran.iter().any(|&x| net.check_line(x).is_err()) {
                let _ = self.w.apply_rerouted(inv, false);
            }
        }
        fleet.restore(&mut self.w.net);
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
                    self.mend.laid.push(l);
                }
                ok[l as usize] = added.is_some();
                added.is_some()
            })
            .map(|(_, l)| l)
            .collect()
    }

    pub(super) fn far_end_lines(&self) -> Vec<u32> {
        let net = &self.w.net;
        self.rail_lines().filter(|&l| {
            !net.line_broken[l as usize] && CycleInput::line(net, l, View::of_built(net.line_constructed(l)))
                .is_some_and(|inp| !net.far_end_turns(&inp.runs(), self.stored_paths(l)).is_empty())
        }).collect()
    }

    /// A mend keeps the first repair that runs, found before the save's joins were all stored. Call it once every join and
    /// track step is done: each mended line left with a detour gets a last try.
    /// A save from 0.5 (`saved_since_04`) doesn't say which detours an earlier load's mend stored, so its other lines with
    /// one are routed again too, on existing track.
    pub(super) fn relay_detours(&mut self, saved_since_04: bool) {
        let lines = self.mend.mended.iter().copied().filter(|&l| self.has_detour(l)).collect();
        let laid = self.relay_load_lines(lines, Some(MidRun::LastTry));
        self.mend.laid.extend(laid);
        self.mend.laid.sort_unstable();
        self.mend.laid.dedup();
        if saved_since_04 {
            let lines = self.rail_lines()
                .filter(|&l| self.mend.mended.binary_search(&l).is_err() && self.routed_by_game(l) && self.has_detour(l))
                .collect();
            self.relay_load_lines(lines, None);
        }
    }

    /// Whether line `l` runs on built track by a route the player chose no part of but its stops.
    fn routed_by_game(&self, l: u32) -> bool {
        !self.line_broken(l) && self.w.was_built(l) && self.w.net.line_data(l).is_some_and(|d| {
            !d.exact && d.vias.is_empty() && d.xo_drops.is_empty() && !d.runs.iter().flatten().any(|s| s.is_pinned() || s.one)
        })
    }

    /// What line `l`'s stored round trip costs, and its length, m.
    fn stored_trip(&self, l: u32) -> (RouteCost, f64) {
        let net = &self.w.net;
        let paths = self.stored_paths(l).map(|p| p.to_vec());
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
            let net = &self.w.net;
            let ok: Vec<_> = (0..net.line_count() as u32)
                .map(|l| net.line_ok(l) && !net.line_broken[l as usize] && net.check_line(l).is_ok())
                .collect();
            lines.retain(|&l| ok[l as usize]);
            let fleet = SavedFleet::of(net);
            let lay = mid.filter(|_| self.turnbacks_enabled());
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
            fleet.restore(&mut self.w.net);
            if !kept.is_empty() {
                // (the other lines keep their routes past the crossovers a last try laid for these)
                self.settle_mended(&kept, only_better.then_some(&kept[..]));
            }
        }
        laid
    }

    fn mend_on_track(&mut self, l: u32, ok: &[bool], was: Option<(RouteCost, f64)>) -> bool {
        self.try_turns(l, None, &mut Laid::default(), |api, plan| api.keeps_mend(l, plan, ok, was))
    }

    /// Each rail line that fails its check takes a way on the track that is there, laying none. One with no way stays
    /// as it was.
    pub(super) fn route_broken_lines(&mut self) {
        let lines: Vec<u32> = self.rail_lines().filter(|&l| self.w.net.check_line(l).is_err()).collect();
        let fleet = SavedFleet::of(&self.w.net);
        for l in lines {
            self.mend_on_track(l, &[], None);
        }
        fleet.restore(&mut self.w.net);
        self.w.derive_pending();
    }

    /// Whether line `l` runs as `laid` leaves it, on a round trip quicker and shorter (m) than `was` where given, and
    /// every line of `ok` on a piece it split still runs.
    pub(super) fn keeps_mend(&self, l: u32, laid: &Laid, ok: &[bool], was: Option<(RouteCost, f64)>) -> bool {
        let net = &self.w.net;
        let on_new = |x| self.stored_paths(x).into_iter().flatten().any(|&p| laid.edges.contains(&path_edge(p)));
        !laid.sketched.is_empty()
            && net.check_line(l).is_ok()
            && was.is_none_or(|(was, was_m)| {
                let (cost, m) = self.stored_trip(l);
                cost.better_than(was, 1e-3) && m < was_m
            })
            && (laid.edges.is_empty() || self.rail_lines().filter(|&x| x != l && ok[x as usize] && on_new(x)).all(|x| net.check_line(x).is_ok()))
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
                self.w.unsketch(inv);
                keep = false;
            }
        }
        if keep {
            laid.sketched.clear();
            for &x in &laid.singles {
                if self.w.net.edge_ok(x) {
                    self.w.net.auto_turnbacks.push(x);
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

/// Test fixtures, the synthetic network (`bench::synth`), and `realsave`: line `id` as `d`, with the crossovers its
/// cycle needs laid as the game's line-add lays them (built like their hosts) and its runs written as that cycle: one
/// op, so one undo.
#[cfg(any(test, not(target_arch = "wasm32")))]
pub fn cycle_line(w: &mut TrackWorld, id: u32, mut d: LineData) -> Op {
    if !d.exact && !d.stops.is_empty() && (d.runs[0].is_empty() || d.runs[0].len() != d.stops.len() || d.runs[0].iter().zip(&d.stops).any(|(r, &s)| r.serves != s)) {
        use crate::track::runs::PathHint;
        let hint = if d.path.is_empty() { PathHint::Search(crate::track::net::View::Planned.into()) } else { PathHint::Run0(&d.path, None) };
        d.runs = crate::track::runs::autofill(&w.net, &d.runs, &d.stops, d.one_way, hint);
        d.back = None;
    }
    if !d.one_way && d.back.as_ref().is_none_or(|b| b.path.is_empty()) {
        let _ = crate::track::net::CycleInput::on_track(&w.net, id, &mut d, crate::track::net::View::Planned);
    }
    let mut api = TrackApi::of_world(std::mem::replace(w, TrackWorld::new(Network::new(0.0, 0.0, true))));
    let line = Op::Line { id, data: Some(d) };
    let mut ops = vec![line.clone()];
    if let Ok(inv) = api.w.sketch(line, false) {
        let mut laid = Laid::default();
        let _ = api.lay_line(id, true, MidRun::Never, false, false, crate::track::net::View::Planned, &mut laid, None);
        api.unsketch_laid(&mut laid);
        api.w.unsketch(inv);
        ops.extend(laid.ops);
    }
    *w = api.into_world();
    if ops.len() == 1 { ops.pop().unwrap() } else { Op::Batch(ops) }
}

#[cfg(test)]
#[path = "mend_tests.rs"]
pub(crate) mod mend_tests;
