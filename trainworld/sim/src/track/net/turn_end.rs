//! One owner for which platforms a turning run end uses (`Network::end_turn`, T-7000) and the shared arrival-side
//! scissors lookup (`TurnNeed`, `other_platform_slot`, `Network::turn_need`, `Network::arrival_start`,
//! `Network::throat_crossover`, `Network::throat_scissors`) used by both service building and D2 scissors placement.
//! The finder walks every pair a plain joint offers that the line runs on (`Network::throat_walk`).

use super::xo_room::ThroatStep;
use super::{path_dir, path_edge, path_key, Network, PathEntry};
use crate::track::compile::TrackId;
use crate::track::pair_walk::placement::pair_on;
use crate::track::shunt::WALK_LEGS;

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

/// One piece along an `EndAlt`'s scissors branch, with its walk direction (`true` toward end B) and alternate slot.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AltStep {
    pub edge: u32,
    pub fwd: bool,
    pub alt_slot: usize,
}

/// Arrival-side scissors turning onto a partner platform track at a 2+-track Terminal end.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EndAlt {
    /// Platform piece the train arrives and leaves on.
    pub piece: u32,
    /// Alternate platform track slot on `piece` (`other_platform_slot`).
    pub slot_alt: usize,
    /// Alternate platform `TrackId` on `piece`.
    pub alt_track: TrackId,
    /// Trailing scissors leg: `(crossover single edge, host mid piece)`.
    pub xo_trail: (u32, u32),
    /// Facing scissors leg: `(crossover single edge, host mid piece)`.
    pub xo_face: (u32, u32),
    /// Pieces along the arrival-side branch from `piece` through the farther scissors leg's host.
    pub branch: [AltStep; WALK_LEGS],
    /// Number of valid entries in `branch`.
    pub branch_len: u8,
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
    /// Alternate platform and its two arrival-side scissors legs, where this end turns across both platforms.
    pub alt: Option<EndAlt>,
    /// Platform places this end can stand waiting trains on (`LineSvc::end_places`).
    pub places: u8,
    /// Whether train bays spread across both platforms (`line_run_rows`' `SPREADS` bits).
    pub spreads: bool,
}

impl EndTurn {
    pub fn places(&self) -> u8 {
        self.places.max(1)
    }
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
    ) -> Option<u32> {
        let (e, s, fwd, slots) = self.arrival_start(need)?;
        self.crossover_on_side_info(need.station, e, s, fwd, slots, facing, line).map(|x| x.0)
    }

    /// Nearest arrival-side branch of `need` holding both a trailing and a facing crossover leg on `line`'s tracks
    /// (or any pair where `line` is `None`), returning `(xo_trail, xo_face, branch, branch_len)` where `branch` runs
    /// from `need.edge` through the farther leg's host.
    pub(in crate::track) fn throat_scissors(
        &self,
        need: &TurnNeed,
        line: Option<[&[PathEntry]; 2]>,
    ) -> Option<((u32, u32), (u32, u32), [AltStep; WALK_LEGS], u8)> {
        let (e, s, fwd, slots) = self.arrival_start(need)?;
        let (xo_trail, xo_face, steps, len) = self.throat_walk(need.station, e, s, fwd, slots, line, |branch| {
            let last = branch.last()?;
            let last_t = self.crossover_at_node_info(last.edge, last.fwd as u32, last.slots, Some(false));
            let last_f = self.crossover_at_node_info(last.edge, last.fwd as u32, last.slots, Some(true));
            if last_t.is_none() && last_f.is_none() {
                return None;
            }
            let find = |facing: bool, at_last: Option<(u32, u32, u32, [usize; 2], bool)>| {
                branch[..branch.len() - 1]
                    .iter()
                    .find_map(|st| self.crossover_at_node_info(st.edge, st.fwd as u32, st.slots, Some(facing)))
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
        let mut out = [AltStep::default(); WALK_LEGS];
        let mut out_len = 0usize;
        let (mut seen_trail, mut seen_face) = (false, false);
        for &st in &steps[..len] {
            out[out_len] = AltStep { edge: st.edge, fwd: st.fwd, alt_slot: st.slots[1] };
            out_len += 1;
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

    /// Decide which platforms a turning end at `station` uses, from its arriving and departing entries, whether the
    /// player picked a platform (`set`), and the line's paths.
    pub(in crate::track) fn end_turn(
        &self,
        station: u32,
        arrive: PathEntry,
        depart: PathEntry,
        set: bool,
        line: [&[PathEntry]; 2],
    ) -> EndTurn {
        let e_stub = path_edge(arrive);
        let arrival_key = Some(path_key(arrive));
        let is_terminal = self.station_upgrades(station) & crate::track::upgrades::TERMINAL != 0;
        if !self.edge_ok(e_stub) || self.edge_tracks[e_stub as usize] < 2 {
            // Single-track shapes keep today's Terminal rule until L4.
            let spreads = !set && is_terminal;
            let places = if spreads { self.platform_tracks(station).max(1) } else { 1 };
            return EndTurn { station: Some(station), arrival_key, alt: None, places, spreads };
        }
        let alt = (|| {
            if set || !is_terminal || !self.turns_back(arrive, depart) || path_edge(depart) != e_stub || path_key(depart) != path_key(arrive) {
                return None;
            }
            let recs = &self.edge_recs[e_stub as usize];
            let slot_used = recs.slot_of(path_key(arrive))? as usize;
            let slot_alt = other_platform_slot(self, station, e_stub, slot_used)?;
            if !self.slot_has_platform(station, e_stub, slot_alt, false) {
                return None;
            }
            let key_alt = recs.recs()[slot_alt].key;
            let alt_track = self.piece_tracks(e_stub).find(|&t| self.track(t).key == key_alt)?;
            let need = TurnNeed::at(self, station, e_stub, path_dir(arrive), slot_used, slot_alt);
            let (xo_trail, xo_face, branch, branch_len) = self.throat_scissors(&need, Some(line))?;
            Some(EndAlt { piece: e_stub, slot_alt, alt_track, xo_trail, xo_face, branch, branch_len })
        })();
        let spreads = alt.is_some();
        let places = if spreads { 2 } else { 1 };
        EndTurn { station: Some(station), arrival_key, alt, places, spreads }
    }
}
