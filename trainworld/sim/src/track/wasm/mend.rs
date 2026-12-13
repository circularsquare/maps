//! A save from before a line had to run one full cycle
//! (`save::OLD_CYCLES`) is derived as its own build judged it (`Network::cycle_lenient`), and then each line that ran by
//! that rule but closes no cycle by today's is mended once, free and off the undo history, as an edit would lay its
//! crossovers (`lay_line`). A line it cannot mend is left as saved and stops. After repairs, the edit's writer
//! retries running lines whose returns failed the fill or whose routes changed, except those already mended.

use super::*;
use super::crossovers::{Laid, MidRun};
use crate::track::runs::RunStop;

/// What the last load's mend did.
#[derive(Default)]
pub(crate) struct MendOut {
    /// The lines mended, in id order.
    pub mended: Vec<u32>,
    /// The lines it could not mend, which stop, and why.
    pub stopped: Vec<(u32, Issue)>,
    /// T-6111: lines broken by dropping old cross-track links that could not be mended with crossovers, which stop.
    pub stopped_links: Vec<u32>,
    pub retries: std::collections::BTreeSet<u32>,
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
}

impl SavedFleet {
    fn of(n: &Network) -> SavedFleet {
        SavedFleet {
            tph: n.line_tph.clone(),
            tph_rest: n.line_tph_rest.clone(),
            trains: n.line_trains.clone(),
            auto: n.line_auto.clone(),
            phase: [n.line_phase.clone(), n.line_phase_rest.clone()],
            split: [n.line_split.clone(), n.line_split_rest.clone()],        }
    }

    fn restore(self, n: &mut Network) {
        let [phase, phase_rest] = self.phase;
        let [split, split_rest] = self.split;
        (n.line_tph, n.line_tph_rest, n.line_trains, n.line_auto) = (self.tph, self.tph_rest, self.trains, self.auto);
        (n.line_phase, n.line_phase_rest, n.line_split, n.line_split_rest) = (phase, phase_rest, split, split_rest);    }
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

    /// Close the load's lenient window, and mend each line that ran under it (including `NoWayBack` lines whose
    /// old save had no stored return and no partner lookup) but closes no cycle now (Option A), plus (`mend_loops`)
    /// any loop whose lap does not close (I1), plus (`link_broken`, T-6111) lines broken by dropping old cross-track
    /// links. The window is closed whatever happens.
    pub(super) fn mend_old_cycles(&mut self, mend_loops: bool, link_broken: &[u32], retry: &[u32]) {
        let net = &mut self.w.net;
        let lenient = std::mem::replace(&mut net.cycle_lenient, false);
        let net = &self.w.net;
        let ran = |l: u32| !net.line_broken[l as usize] || self.no_return(l);
        let open_lap = |l: u32| mend_loops && crate::track::net::stops_closed(net.line_stops(l))
            && self.no_return(l) && !self.runs_join(l);
        // Only lines admitted by the old save rules can change direction or count as newly stopped.
        let mut old = Vec::new();
        let mut m = Vec::new();
        for l in self.rail_lines() {
            let old_rule = (lenient && ran(l) && net.check_line(l).is_err()) || open_lap(l) || link_broken.contains(&l);
            if old_rule {
                old.push(l);
            }
            if old_rule || retry.binary_search(&l).is_ok() {
                m.push(l);
            }
        }
        if m.is_empty() {
            return;
        }
        let fleet = SavedFleet::of(net);
        self.mend.mended = self.mend_cycles(&m, link_broken);
        // Try One way only after the mend has had its chance to save both laps.
        let rings = self.one_way_old_rings(&old);
        self.mend.mended.extend(rings);
        self.mend.mended.sort_unstable();
        fleet.restore(&mut self.w.net);
        self.reload_as_saved(&m);
        let net = &self.w.net;
        self.mend.stopped_links = link_broken.iter().copied().filter(|&l| net.line_broken[l as usize]).collect();
        self.mend.stopped = old
            .iter()
            .copied()
            .filter(|&l| !link_broken.contains(&l) && net.line_broken[l as usize])
            .filter_map(|l| Some((l, net.check_line(l).err()?)))
            .collect();
    }

    fn one_way_old_rings(&mut self, lines: &[u32]) -> Vec<u32> {
        let mut changed = Vec::new();
        for &id in lines {
            let net = &self.w.net;
            if !crate::track::net::stops_closed(net.line_stops(id)) || !matches!(net.check_line(id), Err(Issue::NoLapBack { .. })) {
                continue;
            }
            let Some(mut d) = net.line_data(id) else { continue };
            super::lines::close_way(net, id, &mut d);
            if d.one_way {
                if let Ok(undo) = self.w.sketch(Op::Line { id, data: Some(d) }, false) {
                    if self.w.net.check_line(id).is_ok() {
                        changed.push(id);
                    } else {
                        self.w.unsketch(undo);
                    }
                }
            }
        }
        changed
    }

    fn reload_as_saved(&mut self, lines: &[u32]) {
        // Closing the lenient window can stop even a line whose mend made no edit.
        self.w.net.touch_lines(lines);
        let settled = self.w.net.rates_settled;
        (self.w.net.rates_from_save, self.w.net.pace_from_save, self.w.net.phases_placed) = (settled, settled, true);
        self.w.resettle();
    }

    /// Mend `lines` in id order (a crossover laid for one is existing track for the next): each line's cycle crossovers
    /// laid built like their hosts and its runs written as its cheapest cycle, kept where the line then passes the
    /// strict check and every line on a piece it split passes as before, else rolled back. The lines mended.
    pub(super) fn mend_cycles(&mut self, lines: &[u32], link_broken: &[u32]) -> Vec<u32> {
        let n = self.w.net.line_count() as u32;
        // (the lines that pass the strict check now: none of `lines` until it is mended)
        let mut ok: Vec<bool> = (0..n).map(|l| self.w.net.line_ok(l) && !self.w.net.line_broken[l as usize] && !lines.contains(&l)).collect();
        lines
            .iter()
            .copied()
            .enumerate()
            .filter(|&(k, l)| {
                crate::progress::step_of("mending old lines", crate::progress::Unit::Lines, k, lines.len());
                let mid = if link_broken.contains(&l) { MidRun::UntilClosed } else { MidRun::Never };
                let keep = self.mend_one(l, &ok, mid, self.legacy_trials(l));
                ok[l as usize] = keep;
                keep
            })
            .map(|(_, l)| l)
            .collect()
    }

    pub(super) fn relay_load_lines(&mut self, mut lines: Vec<u32>) {
        lines.sort_unstable();
        lines.dedup();
        lines.retain(|l| self.mend.mended.binary_search(l).is_err());
        if !lines.is_empty() {
            let net = &self.w.net;
            let ok: Vec<_> = (0..net.line_count() as u32)
                .map(|l| net.line_ok(l) && !net.line_broken[l as usize] && net.check_line(l).is_ok())
                .collect();
            lines.retain(|&l| ok[l as usize]);
            let fleet = SavedFleet::of(net);
            let enabled = self.turnbacks_enabled();
            // Even a rejected relay leaves a running line to protect from later splits.
            let kept: Vec<_> = lines.iter().enumerate().filter_map(|(k, &l)| {
                crate::progress::step_of("line repairs", crate::progress::Unit::Lines, k, lines.len());
                let sets = vec![self.line_legacy_ends(l)];
                let keep = if enabled {
                    self.mend_one(l, &ok, MidRun::UntilClosed, Some(sets))
                } else {
                    self.mend_on_track(l, &sets, &ok)
                };
                keep.then_some(l)
            }).collect();
            fleet.restore(&mut self.w.net);
            if !kept.is_empty() {
                self.reload_as_saved(&kept);
            }
        }
    }

    fn mend_on_track(&mut self, l: u32, sets: &[Vec<u32>], ok: &[bool]) -> bool {
        self.try_turns(l, sets, None, &mut Laid::default(), |api, plan| api.keeps_mend(l, plan, ok))
    }

    fn keeps_mend(&self, l: u32, laid: &Laid, ok: &[bool]) -> bool {
        let net = &self.w.net;
        let on_new = |x: u32| {
            let back = net.line_back[x as usize].as_ref().map_or(&[][..], |b| &b.path[..]);
            net.line_path(x).iter().chain(back).any(|&p| laid.edges.contains(&path_edge(p)))
        };
        !laid.sketched.is_empty()
            && {
                let (_, branched, refused) = net.opened_spreads(&crate::track::ends::LaidEnds::of(&laid.edges));
                branched.is_empty() && refused.is_empty()
            }
            && net.check_line(l).is_ok()
            && (laid.edges.is_empty() || self.rail_lines().filter(|&x| x != l && ok[x as usize] && on_new(x)).all(|x| net.check_line(x).is_ok()))
    }

    fn mend_one(&mut self, l: u32, ok: &[bool], mid: MidRun, trials: Option<Vec<Vec<u32>>>) -> bool {
        let mut laid = Laid::default();
        let mark = laid.mark();
        let mut sketched = false;
        let mut accept = |api: &Self, plan: &Laid| {
            sketched |= !plan.sketched.is_empty();
            api.keeps_mend(l, plan, ok)
        };
        let mut keep = if let Some(sets) = &trials {
            self.try_turns(l, sets, Some((true, mid)), &mut laid, accept)
        } else {
            let _ = self.lay_line(l, true, mid, false, None, &mut laid);
            accept(self, &laid)
        };
        if keep {
            let laid_ends = crate::track::ends::LaidEnds::of(&laid.edges);
            laid.sketched.clear();
            // R4: the sketches are kept as laid, so the ends an edit stores on what it lays (`end_ops`) are stored here
            let ends = self.w.end_ops(&laid_ends, crate::track::ends::EndFrame::Laid);
            if !ends.is_empty() {
                let _ = self.w.sketch(Op::Batch(ends), false);
            }
            for &x in &laid.singles {
                if self.w.net.edge_ok(x) {
                    self.w.net.auto_turnbacks.push(x);
                }
            }
        } else {
            self.unlay_to(&mut laid, mark);
            // A crossover can break a neighbour even when this cycle needs no new track.
            if sketched {
                if let Some(sets) = trials {
                    keep = self.mend_on_track(l, &sets, ok);
                } else {
                    let data = self.w.net.line_data(l);
                    if self.write_cycle_runs(l, false, None, None) {
                        keep = self.w.net.check_line(l).is_ok();
                        if !keep {
                            self.w.unsketch(Op::Line { id: l, data });
                        }
                    }
                }
            }
        }
        keep
    }

    /// Each line's data and strict standing before the load's repairs (`reroute_against_ways`,
    /// `stop_every_pass`), for `undo_worse`.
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

/// Test fixtures and the synthetic network (`bench::synth`): line `id` as `d`, with the crossovers its cycle needs laid
/// as the game's line-add lays them (built like their hosts) and its runs written as that cycle: one op, so one undo.
#[cfg(any(test, not(target_arch = "wasm32")))]
pub(crate) fn cycle_line(w: &mut TrackWorld, id: u32, mut d: LineData) -> Op {
    if !d.exact && !d.stops.is_empty() && (d.runs[0].is_empty() || d.runs[0].len() != d.stops.len() || d.runs[0].iter().zip(&d.stops).any(|(r, &s)| r.serves != s)) {
        d.runs = crate::track::runs::autofill(&w.net, &d.runs, &d.stops, d.one_way, Some(crate::track::runs::PathHint::Run0(&d.path)));
        d.back = None;
    }
    if !d.one_way && !d.balloon() && d.back.is_none() {
        let _ = crate::track::net::CycleInput::on_track(&w.net, id, &mut d);
    }
    let mut api = TrackApi::of_world(std::mem::replace(w, TrackWorld::new(Network::new(0.0, 0.0, true))));
    let line = Op::Line { id, data: Some(d) };
    let mut ops = vec![line.clone()];
    if let Ok(inv) = api.w.sketch(line, false) {
        let mut laid = Laid::default();
        let _ = api.lay_line(id, true, MidRun::Never, false, None, &mut laid);
        api.unsketch_laid(&mut laid);
        api.w.unsketch(inv);
        ops.extend(laid.ops);
    }
    *w = api.into_world();
    if ops.len() == 1 { ops.pop().unwrap() } else { Op::Batch(ops) }
}

#[wasm_bindgen]
impl TrackApi {
    pub fn retry_legacy(&mut self, l: u32) -> u32 {
        if !self.mend.retries.remove(&l) || self.w.net.line_legacy_ends(l).is_empty() {
            return 1;
        }
        // A sketch already updates line_broken, including neighbours it would stop.
        let ok: Vec<_> = self.w.net.line_broken.iter().map(|&broken| !broken).collect();
        let mut laid = Laid::default();
        // One commit reports all changed track even when both ends now fit.
        for s in self.line_legacy_ends(l) {
            let mut remaining = self.line_legacy_ends(l);
            remaining.retain(|&x| x != s);
            self.try_turns(l, &[remaining], Some((true, MidRun::Never)), &mut laid, |api, plan| api.keeps_mend(l, plan, &ok));
        }
        self.unsketch_laid(&mut laid);
        let result = if laid.ops.is_empty() { 1 } else { self.run_free_off_history(Op::Batch(laid.ops)) };
        if result != 0 {
            self.release(&laid.nodes, &laid.edges);
        }
        result
    }
}

#[cfg(test)]
#[path = "mend_tests.rs"]
pub(crate) mod mend_tests;
