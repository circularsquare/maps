//! One owner for which platforms a turning run end uses (`Network::end_turn`, T-7000) and the shared arrival-side
//! scissors and branch lookups (`TurnNeed`, `other_platform_slot`, `Network::turn_need`, `Network::arrival_start`,
//! `Network::throat_crossover`, `Network::throat_scissors`, `Network::throat_branch`) used by both service building
//! and D2 scissors placement. The finder walks every pair a plain joint offers that the line runs on
//! (`Network::throat_walk`).

use super::xo_room::ThroatStep;
use super::{entry_field, entry_part, part_field, path_dir, path_edge, path_key, with_key, Network, PathEntry, View};
use crate::track::compile::TrackId;
use crate::track::pair_walk::placement::pair_on;
use crate::track::shunt::WALK_LEGS;

/// Maximum entries in an `AltWay` (`branch` up to `WALK_LEGS` plus a crossover leg).
pub const ALT_WAY_MAX: usize = WALK_LEGS + 2;

/// One partner-platform path at a spreading Terminal end (`way_in`: leaving the arriving run to the alt stop;
/// `way_out`: leaving the alt stop to join the departing run). Empty (`len == 0`) if it failed to join.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AltWay {
    pub entries: [PathEntry; ALT_WAY_MAX],
    pub len: u8,
}

impl Default for AltWay {
    fn default() -> Self {
        Self { entries: [entry_part(0, 0, 0, 0); ALT_WAY_MAX], len: 0 }
    }
}

impl AltWay {
    pub fn as_slice(&self) -> &[PathEntry] {
        &self.entries[..self.len as usize]
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// Where a line's run turns back at a stop on a piece of 2+ tracks: the track `slot_in` it arrives on and the track
/// `slot_out` across the crossover it leaves on.
#[derive(Clone, Copy, Debug)]
pub(in crate::track) struct TurnNeed {
    pub(in crate::track) station: u32,
    pub(in crate::track) edge: u32,
    pub(in crate::track) dir_in: u32,
    pub(in crate::track) slot_in: usize,
    pub(in crate::track) slot_out: usize,
    pub(in crate::track) is_terminal: bool,
}

impl TurnNeed {
    /// A train arriving at `station` on `edge` in direction `dir_in` on `slot_in` and leaving on `slot_out`.
    pub(in crate::track) fn at(net: &Network, station: u32, edge: u32, dir_in: u32, slot_in: usize, slot_out: usize) -> TurnNeed {
        let is_terminal = net.station_upgrades(station) & crate::track::upgrades::TERMINAL != 0;
        TurnNeed { station, edge, dir_in, slot_in, slot_out, is_terminal }
    }
}

/// One piece along an `EndAlt`'s arrival-side branch, with its walk direction (`true` toward end B) and alternate slot.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AltStep {
    pub edge: u32,
    pub fwd: bool,
    pub alt_slot: usize,
}

/// Arrival-side scissors or branch turning onto a partner platform track at a 2+-track Terminal end.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EndAlt {
    /// Platform piece the train arrives and leaves on.
    pub piece: u32,
    /// Alternate platform track slot on `piece` (`other_platform_slot`).
    pub slot_alt: usize,
    /// Alternate platform `TrackId` on `piece`.
    pub alt_track: TrackId,
    /// Trailing and facing scissors legs as `(crossover single edge, host mid piece)`, or `None` where a branch joins
    /// the tracks.
    pub legs: Option<[(u32, u32); 2]>,
    /// Pieces along the arrival-side branch from `piece` through the farther scissors leg's host, or up to the branch.
    pub branch: [AltStep; WALK_LEGS],
    /// Number of valid entries in `branch`.
    pub branch_len: u8,
    /// Partner train's path leaving the arriving run and ending at the stop on `alt_track`.
    pub way_in: AltWay,
    /// Partner train's path leaving the stop on `alt_track` and joining the departing run.
    pub way_out: AltWay,
}

impl EndAlt {
    pub fn branch(&self) -> &[AltStep] {
        &self.branch[..self.branch_len as usize]
    }
}

/// Which platforms a run's turning end uses, decided once in `Network::end_turn` when service is built.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EndTurn {
    /// Terminus station node (`None` when the run does not turn back at its end).
    pub station: Option<u32>,
    /// Arrival platform track key.
    pub arrival_key: Option<u8>,
    /// Alternate platform and its arrival-side scissors or branch, where this end turns across both platforms.
    pub alt: Option<EndAlt>,
    pub missing_crossover: bool,
}

impl EndTurn {
    /// Platform places this end can stand waiting trains on (`LineSvc::end_places`).
    pub fn places(&self) -> u8 {
        if self.alt.is_some() { 2 } else { 1 }
    }

    /// Whether train bays spread across both platforms (`line_run_rows`' `SPREADS` bits).
    pub fn spreads(&self) -> bool {
        self.alt.is_some()
    }
}

fn alt_steps(steps: &[ThroatStep]) -> ([AltStep; WALK_LEGS], usize) {
    let mut out = [AltStep::default(); WALK_LEGS];
    let n = steps.len().min(WALK_LEGS);
    for (dst, &st) in out[..n].iter_mut().zip(&steps[..n]) {
        *dst = AltStep { edge: st.edge, fwd: st.fwd, alt_slot: st.slots[1] };
    }
    (out, n)
}

/// The other track paired with `s_in` at a Terminal end: its partner when that is another slot with a platform at
/// `station`, else the nearest other platform slot, else its partner (if distinct).
pub(in crate::track) fn other_platform_slot(net: &Network, station: u32, edge: u32, s_in: usize) -> Option<usize> {
    let recs = net.edge_recs.get(edge as usize)?;
    let partner = recs
        .recs()
        .get(s_in)
        .and_then(|r| r.partner)
        .and_then(|k| recs.slot_of(k))
        .map(|s| s as usize)
        .filter(|&s| s != s_in);
    if let Some(p) = partner.filter(|&p| net.slot_has_platform(station, edge, p, false)) {
        return Some(p);
    }
    (0..recs.n() as usize)
        .filter(|&s| s != s_in && net.slot_has_platform(station, edge, s, false))
        .min_by_key(|&s| s.abs_diff(s_in))
        .or(partner)
}

impl Network {
    /// Turn need at arrival entry `a`, pairing its track with `other_platform_slot` on the station's 2+-track piece.
    pub(in crate::track) fn turn_need(&self, a: PathEntry) -> Option<TurnNeed> {
        let station = self.path_nodes(a).1;
        let e = self.anchor_of(station).map_or(path_edge(a), |x| x.0);
        if !self.edge_ok(e) || self.edge_tracks[e as usize] < 2 || path_edge(a) != e {
            return None;
        }
        let s_in = self.edge_recs[e as usize].slot_of(path_key(a))? as usize;
        let s_out = other_platform_slot(self, station, e, s_in)?;
        Some(TurnNeed::at(self, station, e, path_dir(a), s_in, s_out))
    }

    /// Where a turnback for `need` starts on its arrival side: `(edge, start_s, fwd, slots)`.
    pub(in crate::track) fn arrival_start(&self, need: &TurnNeed) -> Option<(u32, f64, bool, [usize; 2])> {
        let (s, fwd) = self.arrival_side(need.station, need.edge, need.dir_in)?;
        Some((need.edge, s, fwd, [need.slot_in, need.slot_out]))
    }

    /// The crossover of `need`'s two tracks nearest its platform on the arrival side, within the terminal throat
    /// (trailing or facing as `facing` asks, either where None), on `line`'s tracks where given.
    pub(in crate::track) fn throat_crossover(
        &self,
        need: &TurnNeed,
        facing: Option<bool>,
        line: Option<[&[PathEntry]; 2]>,
        view: View,
    ) -> Option<u32> {
        let (e, s, fwd, slots) = self.arrival_start(need)?;
        self.crossover_on_side_info(need.station, e, s, fwd, slots, facing, line, view).map(|x| x.0)
    }

    /// Nearest arrival-side branch of `need` holding both a trailing and a facing crossover leg on `line`'s tracks
    /// (or any pair where `line` is `None`), returning `(xo_trail, xo_face, branch, branch_len)` where `branch` runs
    /// from `need.edge` through the farther leg's host.
    pub(in crate::track) fn throat_scissors(
        &self,
        need: &TurnNeed,
        line: Option<[&[PathEntry]; 2]>,
        view: View,
    ) -> Option<((u32, u32), (u32, u32), [AltStep; WALK_LEGS], u8)> {
        let (e, s, fwd, slots) = self.arrival_start(need)?;
        let (xo_trail, xo_face, steps, len) = self.throat_walk(need.station, e, s, fwd, slots, line, view, |branch| {
            let last = branch.last()?;
            let last_t = self.crossover_at_node_info(last.edge, last.fwd as u32, last.slots, Some(false), view);
            let last_f = self.crossover_at_node_info(last.edge, last.fwd as u32, last.slots, Some(true), view);
            if last_t.is_none() && last_f.is_none() {
                return None;
            }
            let find = |facing: bool, at_last: Option<(u32, u32, u32, [usize; 2], bool)>| {
                branch[..branch.len() - 1]
                    .iter()
                    .find_map(|st| self.crossover_at_node_info(st.edge, st.fwd as u32, st.slots, Some(facing), view))
                    .or(at_last)
                    .map(|(xo, mid_e, _, _, _)| (xo, mid_e))
            };
            let trail = find(false, last_t)?;
            let face = find(true, last_f)?;
            let mut steps = [ThroatStep { edge: 0, fwd: false, slots: [0, 0] }; WALK_LEGS];
            let len = branch.len().min(WALK_LEGS);
            steps[..len].copy_from_slice(&branch[..len]);
            Some((trail, face, steps, len))
        })?;
        let (mut out, mut out_len) = alt_steps(&steps[..len]);
        let (mut seen_trail, mut seen_face) = (false, false);
        for &st in &steps[..len] {
            if st.edge == xo_trail.1 {
                seen_trail = true;
            }
            if st.edge == xo_face.1 {
                seen_face = true;
            }
        }
        let mut cur = steps[len - 1];
        while !(seen_trail && seen_face) && out_len < WALK_LEGS {
            let Some((oe, ow, nslots)) = pair_on(self, cur.edge, cur.fwd as u32, cur.slots) else { break };
            if out[..out_len].iter().any(|s| s.edge == oe) {
                break;
            }
            let nfwd = ow == 0;
            out[out_len] = AltStep { edge: oe, fwd: nfwd, alt_slot: nslots[1] };
            out_len += 1;
            if oe == xo_trail.1 {
                seen_trail = true;
            }
            if oe == xo_face.1 {
                seen_face = true;
            }
            cur = ThroatStep { edge: oe, fwd: nfwd, slots: nslots };
        }
        Some((xo_trail, xo_face, out, out_len as u8))
    }

    /// Nearest arrival-side branch of `need` whose far end links both tracks onto a shared two-way single track
    /// (compiled `partner == Some(self)`) that `line` runs on (where given), returning `(branch, branch_len)` from
    /// `need.edge` up to the branch.
    pub(in crate::track) fn throat_branch(
        &self,
        need: &TurnNeed,
        line: Option<[&[PathEntry]; 2]>,
        view: View,
    ) -> Option<([AltStep; WALK_LEGS], u8)> {
        let (e, s, fwd, slots) = self.arrival_start(need)?;
        let (out, len) = self.throat_walk(need.station, e, s, fwd, slots, line, view, |branch| {
            let last = branch.last()?;
            let c = last.edge << 1 | last.fwd as u32;
            let l0 = self.linked_ends(c, last.slots[0]);
            let l1 = self.linked_ends(c, last.slots[1]);
            let shared = l0.iter().any(|&(oc, oslot)| {
                if !l1.contains(&(oc, oslot)) {
                    return false;
                }
                let oe = oc >> 1;
                let Some(okey) = self.edge_ok(oe).then(|| self.edge_recs[oe as usize].recs().get(oslot).map(|r| r.key)).flatten() else {
                    return false;
                };
                if let Some(paths) = line {
                    if !paths.iter().any(|path| path.iter().any(|&p| path_edge(p) == oe && path_key(p) == okey)) {
                        return false;
                    }
                }
                self.piece_tracks(oe).find(|&t| self.track(t).key == okey).is_some_and(|t| self.track(t).partner == Some(t))
            });
            shared.then(|| alt_steps(branch))
        })?;
        Some((out, len as u8))
    }

    /// Build one partner-platform way from `branch` and `legs` against `target` (`depart_path` when `!is_in`,
    /// `arrive_path` when `is_in`). Prefers walking straight along `branch` on alt slots to join `target` directly,
    /// else steps onto `target` over an outward leg of `legs`.
    fn build_alt_way(
        &self,
        branch: &[AltStep],
        legs: Option<[(u32, u32); 2]>,
        stub_out: PathEntry,
        target: &[PathEntry],
        is_in: bool,
    ) -> AltWay {
        let matches_target = |far_node: u32, far_links: &[(u32, usize)]| -> bool {
            let check = |p: PathEntry| {
                let pe = path_edge(p);
                if !self.edge_ok(pe) {
                    return false;
                }
                let node = if is_in { self.path_nodes(p).1 } else { self.path_nodes(p).0 };
                if node != far_node {
                    return false;
                }
                let w = if is_in { 1 - path_dir(p) } else { path_dir(p) };
                let Some(slot) = self.edge_recs[pe as usize].slot_of(path_key(p)).map(|s| s as usize) else {
                    return false;
                };
                far_links.contains(&(pe << 1 | w, slot))
            };
            if is_in {
                target[..target.len().saturating_sub(1)].iter().rev().any(|&p| check(p))
            } else {
                target.iter().skip(1).any(|&p| check(p))
            }
        };
        let step_entry = |i: usize, step: AltStep| -> Option<PathEntry> {
            if i == 0 {
                return Some(stub_out);
            }
            let key = self.edge_recs.get(step.edge as usize)?.recs().get(step.alt_slot)?.key;
            Some(entry_part(step.edge, key, 0, if step.fwd { 0 } else { 1 }))
        };
        let finish = |mut entries: [PathEntry; ALT_WAY_MAX], len: usize| -> AltWay {
            if is_in {
                entries[..len].reverse();
                for p in &mut entries[..len] {
                    *p = entry_field(path_edge(*p), path_key(*p), part_field(*p), 1 - path_dir(*p));
                }
            }
            AltWay { entries, len: len as u8 }
        };

        // Pass 1: direct join along `branch` on alt slots (avoids double-crossing on separate scissors).
        let mut entries = [entry_part(0, 0, 0, 0); ALT_WAY_MAX];
        let mut len = 0usize;
        for (i, &step) in branch.iter().enumerate() {
            let Some(pe) = step_entry(i, step) else { break };
            entries[len] = pe;
            len += 1;
            let out_w = step.fwd as u32;
            let far_node = self.end_node(step.edge, out_w);
            let far_links = self.linked_ends(step.edge << 1 | out_w, step.alt_slot);
            if matches_target(far_node, &far_links) {
                return finish(entries, len);
            }
        }

        // Pass 2: step onto `target` over a scissors leg going outward from `branch[i]`.
        if let Some([xo_trail, xo_face]) = legs {
            len = 0;
            for (i, &step) in branch.iter().enumerate() {
                let Some(pe) = step_entry(i, step) else { break };
                entries[len] = pe;
                len += 1;
                let out_w = step.fwd as u32;
                let far_node = self.end_node(step.edge, out_w);
                let far_links = self.linked_ends(step.edge << 1 | out_w, step.alt_slot);
                for xo in [xo_trail.0, xo_face.0] {
                    if !self.edge_ok(xo) {
                        continue;
                    }
                    for xo_near_w in [0u32, 1] {
                        if self.end_node(xo, xo_near_w) != far_node || !far_links.contains(&(xo << 1 | xo_near_w, 0)) {
                            continue;
                        }
                        let xo_far_w = 1 - xo_near_w;
                        let xo_far_node = self.end_node(xo, xo_far_w);
                        if branch[..=i].iter().any(|s| self.end_node(s.edge, 1 - s.fwd as u32) == xo_far_node) {
                            continue;
                        }
                        let xo_far_links = self.linked_ends(xo << 1 | xo_far_w, 0);
                        if matches_target(xo_far_node, &xo_far_links) {
                            let xo_key = self.edge_recs[xo as usize].recs()[0].key;
                            entries[len] = entry_part(xo, xo_key, 0, xo_near_w);
                            len += 1;
                            return finish(entries, len);
                        }
                    }
                }
            }
        }
        AltWay::default()
    }

    /// Decide which platforms a turning end at `station` uses, from its arriving and departing entries, whether the
    /// player picked a platform (`set`), whether to skip blueprint tracks/platforms (`built_only`), and the arriving
    /// and departing run paths `[arrive_path, depart_path]`.
    pub(in crate::track) fn end_turn(
        &self,
        station: u32,
        arrive: PathEntry,
        depart: PathEntry,
        set: bool,
        built_only: bool,
        line: [&[PathEntry]; 2],
    ) -> EndTurn {
        let e_stub = path_edge(arrive);
        let arrival_key = Some(path_key(arrive));
        let is_terminal = self.station_upgrades(station) & crate::track::upgrades::TERMINAL != 0;
        let mut missing_crossover = false;
        let alt = (|| {
            let tracks = if built_only { self.built_tracks(e_stub) } else { self.edge_tracks[e_stub as usize] };
            if !self.edge_ok(e_stub)
                || tracks < 2
                || set
                || !is_terminal
                || !self.turns_back(arrive, depart)
                || path_edge(depart) != e_stub
                || path_key(depart) != path_key(arrive)
            {
                return None;
            }
            let recs = &self.edge_recs[e_stub as usize];
            let slot_used = recs.slot_of(path_key(arrive))? as usize;
            let slot_alt = other_platform_slot(self, station, e_stub, slot_used)?;
            if (built_only && recs.recs()[slot_alt].planned) || !self.slot_has_platform(station, e_stub, slot_alt, built_only) {
                return None;
            }
            let key_alt = recs.recs()[slot_alt].key;
            let alt_track = self.piece_tracks(e_stub).find(|&t| self.track(t).key == key_alt)?;
            let need = TurnNeed::at(self, station, e_stub, path_dir(arrive), slot_used, slot_alt);
            let view = View::of_built(built_only);
            let (legs, branch, branch_len) = if let Some((xo_trail, xo_face, branch, branch_len)) = self.throat_scissors(&need, Some(line), view) {
                (Some([xo_trail, xo_face]), branch, branch_len)
            } else {
                let Some((branch, branch_len)) = self.throat_branch(&need, Some(line), view) else {
                    missing_crossover = !built_only
                        || (self.throat_scissors(&need, Some(line), View::Planned).is_none()
                            && self.throat_branch(&need, Some(line), View::Planned).is_none());
                    return None;
                };
                (None, branch, branch_len)
            };
            let stub_out = with_key(depart, key_alt);
            let way_in = self.build_alt_way(&branch[..branch_len as usize], legs, stub_out, line[0], true);
            let way_out = self.build_alt_way(&branch[..branch_len as usize], legs, stub_out, line[1], false);
            if way_in.is_empty() || way_out.is_empty() {
                return None;
            }
            if built_only && !way_in.as_slice().iter().chain(way_out.as_slice()).all(|&p| self.entry_built(p)) {
                return None;
            }
            Some(EndAlt { piece: e_stub, slot_alt, alt_track, legs, branch, branch_len, way_in, way_out })
        })();
        EndTurn { station: Some(station), arrival_key, alt, missing_crossover }
    }
}
