//! A save from before a line had to run one full cycle
//! (`save::OLD_CYCLES`) is derived as its own build judged it (`Network::cycle_lenient`), and then each line that ran by
//! that rule but closes no cycle by today's is mended once, free and off the undo history, as an edit would lay its
//! crossovers (`lay_line`). A line it cannot mend is left as saved and stops. Valid lines are not touched.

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
    /// Close the load's lenient window, and mend each line that ran under it (including `NoWayBack` lines whose
    /// old save had no stored return and no partner lookup) but closes no cycle now (Option A), plus (`mend_loops`)
    /// any loop whose lap does not close (I1), plus (`link_broken`, T-6111) lines broken by dropping old cross-track
    /// links. The window is closed whatever happens.
    pub(super) fn mend_old_cycles(&mut self, mend_loops: bool, link_broken: &[u32]) {
        let net = &mut self.w.net;
        let lenient = std::mem::replace(&mut net.cycle_lenient, false);
        let net = &self.w.net;
        let no_return = |l: u32| matches!(net.check_line(l), Err(Issue::NoWayBack { .. } | Issue::NoLapBack { .. }));
        let ran = |l: u32| !net.line_broken[l as usize] || no_return(l);
        let open_lap = |l: u32| mend_loops && crate::track::net::stops_closed(net.line_stops(l))
            && no_return(l) && !self.runs_join(l);
        let m: Vec<u32> = self.rail_lines().filter(|&l| (lenient && ran(l) && net.check_line(l).is_err()) || open_lap(l) || link_broken.contains(&l)).collect();
        if m.is_empty() {
            return;
        }
        let fleet = SavedFleet::of(net);
        self.mend.mended = self.mend_cycles(&m, link_broken);
        fleet.restore(&mut self.w.net);
        self.reload_as_saved(&m);
        let net = &self.w.net;
        self.mend.stopped_links = link_broken.iter().copied().filter(|&l| net.line_broken[l as usize]).collect();
        self.mend.stopped = m
            .iter()
            .copied()
            .filter(|&l| !link_broken.contains(&l) && net.line_broken[l as usize])
            .filter_map(|l| Some((l, net.check_line(l).err()?)))
            .collect();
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
                self.mend_one(l, &mut ok, mid)
            })
            .map(|(_, l)| l)
            .collect()
    }

    /// Lay line `l`'s cycle crossovers and write its runs as that cycle, kept where `l` then passes the strict check
    /// and every line of `ok` on a piece it split still passes, else rolled back. Whether it was kept.
    fn mend_one(&mut self, l: u32, ok: &mut [bool], mid: MidRun) -> bool {
        let mut laid = Laid::default();
        let _ = self.lay_line(l, true, mid, false, &mut laid);
        let net = &self.w.net;
        let on_new = |x: u32| {
            let back = net.line_back[x as usize].as_ref().map_or(&[][..], |b| &b.path[..]);
            net.line_path(x).iter().chain(back).any(|&p| laid.edges.contains(&path_edge(p)))
        };
        let laid_ends = crate::track::ends::LaidEnds::of(&laid.edges);
        let sketched = !laid.sketched.is_empty();
        let mut keep = sketched
            && net.opened_spreads(&laid_ends).1.is_empty()
            && net.check_line(l).is_ok()
            && (0..ok.len() as u32).filter(|&x| x != l && ok[x as usize] && on_new(x)).all(|x| net.check_line(x).is_ok());
        if keep {
            laid.sketched.clear();
            // R4: the sketches are kept as laid, so the ends an edit stores on what it lays (`end_ops`) are stored here
            let ends = self.w.end_ops(&laid_ends, crate::track::ends::EndFrame::Laid);
            if !ends.is_empty() {
                let _ = self.w.sketch(Op::Batch(ends), false);
            }
            for &x in &laid.singles {
                if self.w.net.edge_ok(x) && !self.w.net.edge_built[x as usize] {
                    self.w.net.auto_turnbacks.push(x);
                }
            }
        } else {
            let (nodes, edges): (Vec<u32>, Vec<u32>) = (std::mem::take(&mut laid.nodes), std::mem::take(&mut laid.edges));
            self.unsketch_laid(&mut laid);
            self.release(&nodes, &edges);
            // A crossover can break a neighbour even when this cycle needs no new track.
            if sketched {
                let data = self.w.net.line_data(l);
                if self.write_cycle_runs(l, false, None) {
                    keep = self.w.net.check_line(l).is_ok();
                    if !keep {
                        self.w.unsketch(Op::Line { id: l, data });
                    }
                }
            }
        }
        ok[l as usize] = keep;
        keep
    }

    /// Each line's data and strict standing before the load's repairs (`reroute_against_ways`,
    /// `stop_every_pass`), for `undo_worse`.
    pub(super) fn lines_before_repairs(&self) -> Vec<Option<LineWas>> {
        let net = &self.w.net;
        (0..net.line_count() as u32).map(|l| net.line_data(l).map(|d| (d, !net.line_broken[l as usize]))).collect()
    }

    /// A repair keeps a line only where it is no more broken than before and its pinned stops are
    /// where they were; the others of `changed` go back as they were. Whether any went back.
    pub(super) fn undo_worse(&mut self, was: &[Option<LineWas>], changed: &[u32]) -> bool {
        let mut any = false;
        for &l in changed {
            let Some(Some((d, ran))) = was.get(l as usize) else { continue };
            let net = &self.w.net;
            let worse = (*ran && net.line_broken[l as usize]) || net.line_data(l).is_some_and(|now| pins(&now) != pins(d));
            if worse && self.w.net.set_line(l, Some(d.clone())).is_ok() {
                any = true;
            }
        }
        any
    }
}

/// Test fixtures and the synthetic network (`bench::synth`): line `id` as `d`, with the crossovers its cycle needs laid
/// as the game's line-add lays them (built like their hosts) and its runs written as that cycle: one op, so one undo.
#[cfg(any(test, not(target_arch = "wasm32")))]
pub(crate) fn cycle_line(w: &mut TrackWorld, id: u32, mut d: LineData) -> Op {
    if !d.exact && !d.stops.is_empty() && (d.runs[0].is_empty() || d.runs[0].len() != d.stops.len() || d.runs[0].iter().zip(&d.stops).any(|(r, &s)| r.serves != s)) {
        d.runs = crate::track::runs::autofill(&w.net, &d.runs, &d.stops, d.one_way, Some(crate::track::runs::PathHint::Run0(&d.path)));
    }
    if !d.one_way && !d.balloon() && d.back.is_none() {
        let _ = crate::track::net::CycleInput::on_track(&w.net, id, &mut d);
    }
    let mut api = TrackApi::of_world(std::mem::replace(w, TrackWorld::new(Network::new(0.0, 0.0, true))));
    let line = Op::Line { id, data: Some(d) };
    let mut ops = vec![line.clone()];
    if let Ok(inv) = api.w.sketch(line, false) {
        let mut laid = Laid::default();
        let _ = api.lay_line(id, true, MidRun::Never, false, &mut laid);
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
