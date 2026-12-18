//! One owner for which platforms a turning run end uses (`Network::end_turn`, T-7000) and the shared arrival-side
//! scissors lookup (`TurnNeed`, `other_platform_slot`, `Network::turn_need`, `Network::arrival_start`,
//! `Network::throat_crossover`) used by both service building and D2 scissors placement.

use super::{path_dir, path_edge, path_key, Network, PathEntry};
use crate::track::compile::TrackId;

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

/// Arrival-side scissors turning onto a partner platform track at a 2+-track Terminal end.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EndAlt {
    /// Platform piece the train arrives and leaves on.
    pub piece: u32,
    /// Arrival track slot on `piece`.
    pub slot_used: usize,
    /// Alternate platform track slot on `piece` (`other_platform_slot`).
    pub slot_alt: usize,
    /// Alternate platform `TrackId` on `piece`.
    pub alt_track: TrackId,
    /// Direction walking out from the platform on the arrival side (`true` toward piece end B).
    pub arr_fwd: bool,
    /// Trailing scissors leg: `(crossover single edge, host mid piece)`.
    pub xo_trail: (u32, u32),
    /// Facing scissors leg: `(crossover single edge, host mid piece)`.
    pub xo_face: (u32, u32),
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

    fn throat_crossover_info(&self, need: &TurnNeed, facing: Option<bool>) -> Option<(u32, u32)> {
        let (e, s, fwd, slots) = self.arrival_start(need)?;
        let (single, mid_e, _, _) = self.crossover_on_side_info(need.station, e, s, fwd, slots, facing)?;
        Some((single, mid_e))
    }

    /// The crossover of `need`'s two tracks nearest its platform on the arrival side, within the terminal throat
    /// (trailing or facing as `facing` asks, either where None).
    pub(in crate::track) fn throat_crossover(&self, need: &TurnNeed, facing: Option<bool>) -> Option<u32> {
        self.throat_crossover_info(need, facing).map(|x| x.0)
    }

    /// Decide which platforms a turning end at `station` uses, from its arriving and departing entries and whether the
    /// player picked a platform (`set`).
    pub(in crate::track) fn end_turn(&self, station: u32, arrive: PathEntry, depart: PathEntry, set: bool) -> EndTurn {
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
            let (_, _, arr_fwd, _) = self.arrival_start(&need)?;
            let xo_trail = self.throat_crossover_info(&need, Some(false))?;
            let xo_face = self.throat_crossover_info(&need, Some(true))?;
            Some(EndAlt { piece: e_stub, slot_used, slot_alt, alt_track, arr_fwd, xo_trail, xo_face })
        })();
        let spreads = alt.is_some();
        let places = if spreads { 2 } else { 1 };
        EndTurn { station: Some(station), arrival_key, alt, places, spreads }
    }
}
