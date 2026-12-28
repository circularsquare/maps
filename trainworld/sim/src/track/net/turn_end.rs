//! One owner for which platforms a turning run end uses (`Network::end_turn`, T-7000) and the shared arrival-side
//! scissors and branch lookups (`TurnNeed`, `other_platform_slot`, `Network::turn_need`, `Network::arrival_start`,
//! `Network::throat_crossover`, `Network::throat_scissors`, `Network::throat_branch`) used by both service building
//! and D2 scissors placement. The finder walks every pair a plain joint offers that the line runs on
//! (`Network::throat_walk`).

use super::xo_room::ThroatStep;
use super::{entry_field, entry_part, part_field, path_dir, path_edge, path_key, with_key, Network, PathEntry, View};
use crate::track::compile::TrackId;
use crate::track::shunt::WALK_LEGS;

/// Maximum entries in an `AltWay` (`branch` up to `WALK_LEGS` plus a crossover leg).
pub const ALT_WAY_MAX: usize = WALK_LEGS + 2;

/// One partner-platform path at a spreading Terminal end (`way_in`: leaving the arriving run to the alt stop;
/// `way_out`: leaving the alt stop to join the departing run). Empty (`len == 0`) if it failed to join.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AltWay {
    pub entries: [PathEntry; ALT_WAY_MAX],
    pub len: u8,
    /// Index in the run's path (`arrive_path` for `way_in`, `depart_path` for `way_out`) where this way joins it.
    pub join_idx: u32,
    /// Metres from the start of `path[join_idx]` to the join point, or `None` when joining at the end of
    /// `path[join_idx]` (`seg_off[join_idx + 1]`).
    pub join_off: Option<f64>,
}

impl Default for AltWay {
    fn default() -> Self {
        Self { entries: [entry_part(0, 0, 0, 0); ALT_WAY_MAX], len: 0, join_idx: 0, join_off: None }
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

/// Arrival-side scissors or branch turning onto a partner platform track at a 2+-track Terminal end.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EndAlt {
    /// Platform piece the train arrives and leaves on.
    pub piece: u32,
    /// Alternate platform track slot on `piece` (`other_platform_slot`).
    pub slot_alt: usize,
    /// Alternate platform `TrackId` on `piece`.
    pub alt_track: TrackId,
    /// Trailing and facing scissors crossover single edges, or `None` where a branch joins the tracks.
    pub legs: Option<[u32; 2]>,
    /// Stretches along the arrival-side branch on alternate tracks from `piece` through the farther scissors leg's host,
    /// or up to the branch.
    pub branch: [PathEntry; WALK_LEGS],
    /// Number of valid entries in `branch`.
    pub branch_len: u8,
    /// Partner train's path leaving the arriving run and ending at the stop on `alt_track`.
    pub way_in: AltWay,
    /// Partner train's path leaving the stop on `alt_track` and joining the departing run.
    pub way_out: AltWay,
}

impl EndAlt {
    pub fn branch(&self) -> &[PathEntry] {
        &self.branch[..self.branch_len as usize]
    }
}

/// Why a turning end with a second platform uses one. The numbers go to the app (`END_WHY` in `app/src/game/endWhy.ts`),
/// which shows the highest where a station's ends differ.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EndWhy {
    /// Trains leave the platform forward: they turn beyond the station.
    Past = 1,
    NoTerminal = 2,
    /// The line's end is set to one platform (`runs::end_platform_set`).
    Set = 3,
    MissingCrossover = 4,
    /// A leg of the Terminal's crossover is missing and has no room.
    NoRoom = 5,
}

impl EndWhy {
    /// `why` as the app reads it, 0 for none.
    pub fn code(why: Option<EndWhy>) -> f64 {
        why.map_or(0.0, |w| w as u8 as f64)
    }
}

/// Which platforms a run's turning end uses, decided once in `Network::end_turn` when service is built.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EndTurn {
    /// Terminus station node (`None` when the run does not turn back at its end).
    pub station: Option<u32>,
    /// Arrival platform track key.
    pub arrival_key: Option<u8>,
    /// Alternate platform and its arrival-side scissors or branch, where this end turns across both platforms.
    pub alt: Option<EndAlt>,
    /// Why its trains use one platform; `None` where they use both, the end has no second platform, or neither a
    /// Terminal, A nor a crossover would open it.
    pub why: Option<EndWhy>,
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

fn alt_steps(net: &Network, steps: &[ThroatStep]) -> ([PathEntry; WALK_LEGS], usize) {
    let mut out = [entry_part(0, 0, 0, 0); WALK_LEGS];
    let n = steps.len().min(WALK_LEGS);
    for (dst, &st) in out[..n].iter_mut().zip(&steps[..n]) {
        let key = net.edge_recs[path_edge(st.entry) as usize].recs()[st.slots[1]].key;
        *dst = with_key(st.entry, key);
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
    /// Turn need at arrival entry `a`, pairing its track with `other_platform_slot` on the station's 2+-track piece. None on
    /// a ring, whose trains change track with no crossover.
    pub(in crate::track) fn turn_need(&self, a: PathEntry) -> Option<TurnNeed> {
        let station = self.path_nodes(a).1;
        let e = self.anchor_of(station).map_or(path_edge(a), |x| x.0);
        if !self.edge_ok(e) || self.edge_tracks[e as usize] < 2 || path_edge(a) != e || self.edge_kind[e as usize].spec().ring {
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
    ) -> Option<(u32, u32, [PathEntry; WALK_LEGS], u8)> {
        let (e, s, fwd, slots) = self.arrival_start(need)?;
        let other_end = |xo: u32, n: u32| if self.edge_a[xo as usize] == n { self.edge_b[xo as usize] } else { self.edge_a[xo as usize] };
        let ((xo_trail, trail_far), (xo_face, face_far), steps, len) = self.throat_walk(need.station, e, s, fwd, slots, line, view, |branch| {
            let last = branch.last()?;
            let xo_at = |st: &ThroatStep, facing: bool| {
                let (xo, _, _, _, _) = self.crossover_at_node_info(
                    st.far_node,
                    path_edge(st.entry),
                    u32::from(path_dir(st.entry) == 0),
                    st.slots,
                    Some(facing),
                    view,
                )?;
                Some((xo, other_end(xo, st.far_node)))
            };
            let last_t = xo_at(last, false);
            let last_f = xo_at(last, true);
            if last_t.is_none() && last_f.is_none() {
                return None;
            }
            let find = |facing: bool, at_last: Option<(u32, u32)>| {
                branch[..branch.len() - 1].iter().find_map(|st| xo_at(st, facing)).or(at_last)
            };
            let trail = find(false, last_t)?;
            let face = find(true, last_f)?;
            let mut steps = [ThroatStep { entry: entry_part(0, 0, 0, 0), far_node: 0, slots: [0, 0] }; WALK_LEGS];
            let len = branch.len().min(WALK_LEGS);
            steps[..len].copy_from_slice(&branch[..len]);
            Some((trail, face, steps, len))
        })?;
        let (mut out, mut out_len) = alt_steps(self, &steps[..len]);
        let (mut seen_trail, mut seen_face) = (false, false);
        for &st in &steps[..len] {
            if st.far_node == trail_far {
                seen_trail = true;
            }
            if st.far_node == face_far {
                seen_face = true;
            }
        }
        let mut cur = steps[len - 1];
        while !(seen_trail && seen_face) && out_len < WALK_LEGS {
            let cur_e = path_edge(cur.entry);
            let cur_w = u32::from(path_dir(cur.entry) == 0);
            let Some((oe, ow, nslots)) = self.next_pair_at(cur.far_node, cur_e, cur_w, cur.slots) else { break };
            let Some(alt_key) = self.edge_recs.get(oe as usize).and_then(|r| r.recs().get(nslots[1])).map(|r| r.key) else { break };
            let st = self.stretch_from(cur.far_node, oe << 1 | ow, alt_key, view);
            if st.entries.is_empty()
                || out_len + st.entries.len() > WALK_LEGS
                || st.entries.iter().any(|&pe| out[..out_len].iter().any(|&p| path_edge(p) == oe && part_field(p) == part_field(pe)))
            {
                break;
            }
            for &pe in &st.entries {
                out[out_len] = pe;
                out_len += 1;
            }
            if st.far == trail_far {
                seen_trail = true;
            }
            if st.far == face_far {
                seen_face = true;
            }
            cur = ThroatStep { entry: *st.entries.last().unwrap(), far_node: st.far, slots: nslots };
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
    ) -> Option<([PathEntry; WALK_LEGS], u8)> {
        let (e, s, fwd, slots) = self.arrival_start(need)?;
        let (out, len) = self.throat_walk(need.station, e, s, fwd, slots, line, view, |branch| {
            let last = branch.last()?;
            let c = path_edge(last.entry) << 1 | u32::from(path_dir(last.entry) == 0);
            let l0 = self.linked_ends_at(last.far_node, c, last.slots[0]);
            let l1 = self.linked_ends_at(last.far_node, c, last.slots[1]);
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
            shared.then(|| alt_steps(self, branch))
        })?;
        Some((out, len as u8))
    }

    /// Build one partner-platform way from `branch` and `legs` against `target` (`depart_path` when `!is_in`,
    /// `arrive_path` when `is_in`). Prefers walking straight along `branch` on alt slots to join `target` directly,
    /// else steps onto `target` over an outward leg of `legs`.
    fn build_alt_way(
        &self,
        branch: &[PathEntry],
        legs: Option<[u32; 2]>,
        target: &[PathEntry],
        is_in: bool,
    ) -> AltWay {
        let target_stretches = self.stretches(target);
        let match_target = |far_node: u32, far_links: &[(u32, usize)]| -> Option<(u32, Option<f64>)> {
            let check = |st: crate::track::derived::PathStretch| -> Option<(u32, Option<f64>)> {
                let p = st.entry;
                let pe = path_edge(p);
                if !self.edge_ok(pe) {
                    return None;
                }
                let node = if is_in { self.path_nodes(p).1 } else { self.path_nodes(p).0 };
                if node != far_node {
                    return None;
                }
                let w = if is_in { 1 - path_dir(p) } else { path_dir(p) };
                let slot = self.edge_recs[pe as usize].slot_of(path_key(p))? as usize;
                far_links.contains(&(pe << 1 | w, slot)).then(|| {
                    let off = if is_in {
                        (!st.at_end).then(|| st.off + self.entry_len(p))
                    } else {
                        Some(st.off)
                    };
                    (st.index as u32, off)
                })
            };
            if is_in {
                target_stretches[..target_stretches.len().saturating_sub(1)].iter().rev().find_map(|&st| check(st))
            } else {
                target_stretches.iter().skip(1).find_map(|&st| check(st))
            }
        };
        let finish = |mut entries: [PathEntry; ALT_WAY_MAX], len: usize, (join_idx, join_off): (u32, Option<f64>)| -> AltWay {
            if is_in {
                entries[..len].reverse();
                for p in &mut entries[..len] {
                    *p = entry_field(path_edge(*p), path_key(*p), part_field(*p), 1 - path_dir(*p));
                }
            }
            AltWay { entries, len: len as u8, join_idx, join_off }
        };

        // Pass 1: direct join along `branch` on alt slots (avoids double-crossing on separate scissors).
        let mut entries = [entry_part(0, 0, 0, 0); ALT_WAY_MAX];
        let mut len = 0usize;
        for &pe in branch {
            let (e, out_w) = (path_edge(pe), u32::from(path_dir(pe) == 0));
            let Some(alt_slot) = self.edge_recs.get(e as usize).and_then(|r| r.slot_of(path_key(pe))).map(|s| s as usize) else { break };
            entries[len] = pe;
            len += 1;
            let far_node = self.path_nodes(pe).1;
            let far_links = self.linked_ends_at(far_node, e << 1 | out_w, alt_slot);
            if let Some(join) = match_target(far_node, &far_links) {
                return finish(entries, len, join);
            }
        }

        // Pass 2: step onto `target` over a scissors leg going outward from `branch[i]`.
        if let Some([xo_trail, xo_face]) = legs {
            len = 0;
            for (i, &pe) in branch.iter().enumerate() {
                let (e, out_w) = (path_edge(pe), u32::from(path_dir(pe) == 0));
                let Some(alt_slot) = self.edge_recs.get(e as usize).and_then(|r| r.slot_of(path_key(pe))).map(|s| s as usize) else { break };
                entries[len] = pe;
                len += 1;
                let far_node = self.path_nodes(pe).1;
                let far_links = self.linked_ends_at(far_node, e << 1 | out_w, alt_slot);
                for xo in [xo_trail, xo_face] {
                    if !self.edge_ok(xo) {
                        continue;
                    }
                    for xo_near_w in [0u32, 1] {
                        if self.end_node(xo, xo_near_w) != far_node || !far_links.contains(&(xo << 1 | xo_near_w, 0)) {
                            continue;
                        }
                        let xo_far_w = 1 - xo_near_w;
                        let xo_far_node = self.end_node(xo, xo_far_w);
                        if branch[..=i].iter().any(|&p| self.path_nodes(p).0 == xo_far_node) {
                            continue;
                        }
                        let xo_far_links = self.linked_ends(xo << 1 | xo_far_w, 0);
                        if let Some(join) = match_target(xo_far_node, &xo_far_links) {
                            let xo_key = self.edge_recs[xo as usize].recs()[0].key;
                            entries[len] = entry_part(xo, xo_key, 0, xo_near_w);
                            len += 1;
                            return finish(entries, len, join);
                        }
                    }
                }
            }
        }
        AltWay::default()
    }

    /// Decide which platforms a turning end at `station` uses, and why only one, from its arriving and departing entries, whether the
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
        let mut why = None;
        let alt = (|| {
            let tracks = if built_only { self.built_tracks(e_stub) } else { self.edge_tracks[e_stub as usize] };
            if !self.edge_ok(e_stub) || tracks < 2 {
                return None;
            }
            let recs = &self.edge_recs[e_stub as usize];
            let slot_used = recs.slot_of(path_key(arrive))? as usize;
            let slot_alt = other_platform_slot(self, station, e_stub, slot_used)?;
            if (built_only && recs.recs()[slot_alt].planned) || !self.slot_has_platform(station, e_stub, slot_alt, built_only) {
                return None;
            }
            let need = TurnNeed::at(self, station, e_stub, path_dir(arrive), slot_used, slot_alt);
            let lacks_room = || {
                [false, true].into_iter().any(|facing| {
                    self.throat_crossover(&need, Some(facing), Some(line), View::Planned).is_none() && !self.leg_has_room(&need, facing)
                })
            };
            if !self.turns_back(arrive, depart) {
                // reversing before it is back at the station: the turn was moved past it (a loop reverses nowhere)
                let moved = || line[1].windows(2).take_while(|w| self.path_nodes(w[0]).1 != station).any(|w| self.turns_back(w[0], w[1]));
                why = Some(if is_terminal && !set && moved() && lacks_room() { EndWhy::NoRoom } else { EndWhy::Past });
                return None;
            }
            if path_edge(depart) != e_stub || path_key(depart) != path_key(arrive) {
                return None;
            }
            if !is_terminal {
                // the game's words never offer a tram stop a terminal
                why = (!self.tram_stop(station)).then_some(EndWhy::NoTerminal);
                return None;
            }
            if set {
                why = Some(EndWhy::Set);
                return None;
            }
            let key_alt = recs.recs()[slot_alt].key;
            let alt_track = self.piece_tracks(e_stub).find(|&t| self.track(t).key == key_alt)?;
            let view = View::of_built(built_only);
            let (legs, branch, branch_len) = if let Some((xo_trail, xo_face, branch, branch_len)) = self.throat_scissors(&need, Some(line), view) {
                (Some([xo_trail, xo_face]), branch, branch_len)
            } else {
                let Some((branch, branch_len)) = self.throat_branch(&need, Some(line), view) else {
                    let missing = !built_only
                        || (self.throat_scissors(&need, Some(line), View::Planned).is_none()
                            && self.throat_branch(&need, Some(line), View::Planned).is_none());
                    why = missing.then(|| if lacks_room() { EndWhy::NoRoom } else { EndWhy::MissingCrossover });
                    return None;
                };
                (None, branch, branch_len)
            };
            let way_in = self.build_alt_way(&branch[..branch_len as usize], legs, line[0], true);
            let way_out = self.build_alt_way(&branch[..branch_len as usize], legs, line[1], false);
            if way_in.is_empty() || way_out.is_empty() {
                return None;
            }
            if built_only && !way_in.as_slice().iter().chain(way_out.as_slice()).all(|&p| self.entry_built(p)) {
                return None;
            }
            Some(EndAlt { piece: e_stub, slot_alt, alt_track, legs, branch, branch_len, way_in, way_out })
        })();
        EndTurn { station: Some(station), arrival_key, alt, why }
    }
}
