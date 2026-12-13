//! Stations and their platforms as records (T-3959, stage 4a1), the one-track queries, set_station, check_station and
//! platform_reach. T-4043: a station has its own id (`StationId`) and its stop nodes (`node_station`); `StationData`,
//! `station_data` and `set_station` keep the node-keyed shape every caller (edits, undo, the save, the app) uses: a
//! read by node is the station at that stop node, and a platform's id stays its stop node's.

use super::*;
use crate::track::compile::{TrackId, WAY_AB, WAY_BA};
use std::collections::HashSet;

/// Picked home piece, end, heading-flip flag and laid `Where::End` platforms for a by-axis node station.
#[derive(Clone, Debug, PartialEq)]
pub struct HomePick {
    pub piece: u32,
    pub end: u8,
    pub flip: bool,
    pub at: PlatformsAt,
}

/// Whether planned tracks count as usable when laying or following platforms: always when `planned` is set, and also
/// on a piece whose tracks are all planned so stations on it keep a home piece.
fn include_planned(recs: &[super::super::tracks::TrackRec], planned: bool) -> bool {
    planned || recs.iter().all(|r| r.planned)
}

impl Network {
    /// T-4941: preserve each surviving track's platform face (laid sides, edge uses, planned sides) when an anchor's
    /// platforms are re-laid (`anchor_followed`, `station_one_op`), and carry the blueprint bit onto a platform re-laid
    /// onto a track that was not already in `was`.
    pub(crate) fn keep_faces(was: &PlatformsAt, to: &mut PlatformsAt) {
        for (k, slot) in to.iter_mut().enumerate() {
            let PlatformAt::On { piece, key, face, .. } = slot;
            if *face != 0 {
                continue;
            }
            if let Some(of) = was.iter().find_map(|a| match *a {
                PlatformAt::On { piece: op, key: ok, face: of, .. } if op == *piece && ok == *key && of != 0 => Some(of),
                _ => None,
            }) {
                *face = of;
            } else if !was.iter().any(|a| matches!(*a, PlatformAt::On { piece: op, key: ok, .. } if op == *piece && ok == *key)) {
                if let Some(PlatformAt::On { face: wf, .. }) = was.get(k) {
                    if face_blueprint(*wf) {
                        *face = *wf;
                    }
                }
            }
        }
    }

    pub(crate) fn loose_end_reached(&self, piece: u32, mid: f64, keys: &[u8], reach: f64) -> Option<(bool, u32, f64)> {
        self.platform_walk_from(piece, mid, keys, reach)?.into_iter().enumerate().filter_map(|(side, walk)| {
            let stop = walk.stop?;
            let n = self.end_node(stop.piece, stop.end);
            (matches!(stop.meets, Meets::End) && self.node_ports[n as usize].n == 1 && self.platform_len(n) == 0)
                .then_some((side == 1, n, stop.covered))
        }).min_by(|a, b| a.2.total_cmp(&b.2))
    }

    /// The way (`WAY_*`) of a piece platform `k` serves where `along` is `one_for_travel` of the heading there: platform
    /// 0 carries trains along the node's axis, 1 against it.
    pub(crate) fn platform_way(along: u8, k: usize) -> u8 {
        if along as usize == k + 1 { WAY_AB } else { WAY_BA }
    }

    // ---- the station at a node, field by field (0, false, empty or None where there is none)

    /// The station at stop node `n`.
    pub fn station(&self, n: u32) -> Option<&Station> {
        let s = *self.node_station.get(n as usize)?;
        self.stations.get(s as usize).and_then(|s| s.as_ref())
    }
    /// The station at stop node `n`, to change a field every stop node of it shares.
    pub(crate) fn station_mut(&mut self, n: u32) -> Option<&mut Station> {
        let s = *self.node_station.get(n as usize)?;
        self.stations.get_mut(s as usize).and_then(|s| s.as_mut())
    }
    /// T-4043: the station node `n` is a stop node of.
    pub fn station_of(&self, n: u32) -> Option<StationId> {
        self.node_station.get(n as usize).copied().filter(|&s| s != NO_STATION).map(StationId)
    }
    /// T-4043: station `s`'s stop nodes, ascending (none for an id no station has).
    pub fn station_nodes(&self, s: StationId) -> &[u32] {
        self.stations.get(s.0 as usize).and_then(|r| r.as_ref()).map_or(&[], |r| r.nodes.as_slice())
    }
    /// A free station id for a new station (claimed when `set_station` puts one there).
    fn alloc_station(&mut self) -> u32 {
        self.station_free.pop().unwrap_or_else(|| {
            self.stations.push(None);
            self.stations.len() as u32 - 1
        })
    }
    /// T-3964: the id `alloc_station` would give a new station now, to put a stop node in a station of its own (Make a
    /// separate station).
    pub fn next_station_id(&self) -> StationId {
        StationId(self.station_free.last().copied().unwrap_or(self.stations.len() as u32))
    }
    fn claim_station(&mut self, id: u32) {
        while self.stations.len() <= id as usize {
            self.stations.push(None);
            let s = self.stations.len() as u32 - 1;
            if s != id {
                self.station_free.push(s);
            }
        }
        self.station_free.retain(|&x| x != id);
    }
    /// Node `n` leaves its station; a station left with no stop node is freed. The stop nodes it leaves, for the touch.
    fn leave_station(&mut self, n: u32) -> Vec<u32> {
        let Some(s) = self.station_of(n) else { return vec![] };
        self.node_station[n as usize] = NO_STATION;
        let i = s.0 as usize;
        let rest = self.stations[i].as_mut().map_or(vec![], |r| {
            r.nodes.retain(|&m| m != n);
            r.nodes.clone()
        });
        if rest.is_empty() {
            if let Some(old) = self.stations[i].take() {
                for p in &old.spread {
                    self.touch.spread_edges.push(p.piece);
                }
            }
            self.station_free.push(s.0);
        }
        *self.spread_index.borrow_mut() = None;
        rest
    }
    /// Stop node `n`'s platforms with their ids (T-4517, T-5041: in list order; legacy by-axis stations hold along
    /// then against).
    pub fn node_platforms(&self, n: u32) -> impl Iterator<Item = (PlatformId, &Platform)> {
        self.node_platforms.get(n as usize).map_or(&[][..], |v| v.as_slice()).iter().filter_map(|&p| Some((PlatformId(p), self.platforms.get(p as usize)?.as_ref()?)))
    }
    /// Platform `p`.
    pub fn platform(&self, p: PlatformId) -> Option<&Platform> {
        self.platforms.get(p.0 as usize).and_then(|x| x.as_ref())
    }
    /// Stop node `n`'s legacy axis platforms: along its axis (`Axis(false)`), then against it (`Axis(true)`).
    pub fn axis_platform_ids(&self, n: u32) -> [Option<PlatformId>; 2] {
        let by = |against| self.node_platforms(n).find(|x| x.1.place == PlatformPlace::Axis(against)).map(|x| x.0);
        [by(false), by(true)]
    }
    /// Its platform length, m; 0 where node `n` has no station.
    pub fn platform_len(&self, n: u32) -> u16 {
        self.node_platforms(n).next().map_or(0, |p| p.1.len)
    }
    fn alloc_platform(&mut self) -> u32 {
        self.platform_free.pop().unwrap_or_else(|| {
            self.platforms.push(None);
            self.platforms.len() as u32 - 1
        })
    }
    pub fn station_name(&self, n: u32) -> &str {
        self.station(n).map_or("", |s| s.name.as_str())
    }
    pub fn station_named(&self, n: u32) -> bool {
        self.station(n).is_some_and(|s| s.named)
    }
    pub fn station_built(&self, n: u32) -> bool {
        self.station(n).is_some_and(|s| s.built)
    }
    pub fn station_day(&self, n: u32) -> u32 {
        self.station(n).map_or(0, |s| s.day)
    }
    pub fn station_off(&self, n: u32) -> bool {
        self.station(n).is_some_and(|s| s.off)
    }
    pub fn station_upgrades(&self, n: u32) -> u8 {
        self.station(n).map_or(0, |s| s.upgrades)
    }
    /// `StationData::one`, from its platforms: 0 on two or more tracks (or none), 1 only along the fixed axis, 2 only
    /// against it. For by-track stations, derived from having one platform and the way its track runs.
    pub fn station_one(&self, n: u32) -> u8 {
        self.one_way_of(n, false)
    }
    /// `station_one`, ignoring platforms still in the blueprint (`face_blueprint`, T-5066).
    pub fn station_one_built(&self, n: u32) -> u8 {
        self.one_way_of(n, true)
    }
    fn one_way_of(&self, n: u32, skip_blueprint: bool) -> u8 {
        let mut it = self.node_platforms(n).map(|x| x.1).filter(|p| {
            !(skip_blueprint && matches!(p.at(), Some(PlatformAt::On { face, .. }) if face_blueprint(face)))
        });
        let Some(first) = it.next() else { return 0 };
        if it.next().is_some() {
            return 0;
        }
        match first.place {
            PlatformPlace::Axis(false) => 1,
            PlatformPlace::Axis(true) => 2,
            PlatformPlace::Track(at) => self.platform_one_way(at),
        }
    }
    /// The `StationData::one` way (1 along the fixed axis, 2 against it) for a single by-track platform `at`,
    /// read from track records so it holds before `derive()` too.
    fn platform_one_way(&self, at: PlatformAt) -> u8 {
        let PlatformAt::On { piece, key, along, .. } = at;
        if !self.edge_ok(piece) {
            return 1;
        }
        let recs = &self.edge_recs[piece as usize];
        let Some(slot) = recs.slot_of(key).map(usize::from) else { return 1 };
        let pieces = self.edge_pieces(piece);
        let th = if pieces.is_empty() {
            let (a, b) = (self.edge_a[piece as usize] as usize, self.edge_b[piece as usize] as usize);
            (self.node_y[b] - self.node_y[a]).atan2(self.node_x[b] - self.node_x[a])
        } else {
            let len = self.edge_len[piece as usize];
            geom::pos_at(pieces, along.s(len).clamp(0.0, len)).2
        };
        let along = one_for_travel(th);
        let w = self.slot_way(piece, slot);
        match (w & WAY_AB != 0, w & WAY_BA != 0) {
            (true, false) => along,
            (false, true) => 3 - along,
            _ => {
                let k = recs.recs().len();
                if k >= 2 {
                    if (2 * slot >= k) == self.right_hand { along } else { 3 - along }
                } else {
                    1
                }
            }
        }
    }
    pub fn station_fare(&self, n: u32) -> u32 {
        self.station(n).map_or(0, |s| s.fare)
    }
    pub fn station_own(&self, n: u32) -> &str {
        self.station(n).map_or("", |s| s.own.as_str())
    }
    pub fn station_berth(&self, n: u32) -> Option<[f64; 2]> {
        self.station(n).and_then(|s| s.berth)
    }
    pub fn station_road(&self, n: u32) -> Option<f64> {
        self.station(n).and_then(|s| s.road)
    }
    /// The days constructed stations were first constructed, by node (0 where none), for `built_days`.
    pub fn station_days(&self) -> Vec<u32> {
        (0..self.node_count() as u32).map(|n| self.station_day(n)).collect()
    }
    /// Sets station `n`'s platform length, keeping its records otherwise; 0 takes its platforms away (a test's shortcut
    /// past `set_station`).
    #[cfg(test)]
    pub(crate) fn set_platform_len(&mut self, n: u32, len: u16) {
        let ids = std::mem::take(&mut self.node_platforms[n as usize]);
        for &p in &ids {
            if len == 0 {
                self.platforms[p as usize] = None;
            } else if let Some(x) = self.platforms[p as usize].as_mut() {
                x.len = len;
            }
        }
        if len == 0 {
            self.platform_free.extend(ids.iter().rev());
        } else {
            self.node_platforms[n as usize] = ids;
        }
    }
    /// A one-track station's platform to the node's other track (T-3332: the running side flipped, so its track now
    /// carries the other way). Only legacy by-axis platforms flip here; by-track platforms stay on their track.
    pub(crate) fn flip_one(&mut self, n: u32) {
        let ids = self.node_platforms[n as usize].clone();
        for p in ids {
            if let Some(x) = self.platforms[p as usize].as_mut() {
                if let PlatformPlace::Axis(against) = &mut x.place {
                    *against = !*against;
                }
            }
        }
        let platforms = &self.platforms;
        self.node_platforms[n as usize].sort_by_key(|&p| match platforms[p as usize].as_ref().map(|x| x.place) {
            Some(PlatformPlace::Axis(false)) => 0u8,
            Some(PlatformPlace::Axis(true)) => 1,
            _ => 2,
        });
    }

    pub fn station_data(&self, n: u32) -> Option<StationData> {
        let platform = if self.node_ok(n) { self.platform_len(n) } else { 0 };
        let s = self.station(n).filter(|_| platform > 0)?;
        Some(StationData { platform, name: s.name.clone(), named: s.named, built: s.built, off: s.off, upgrades: s.upgrades, berth: s.berth, day: s.day, one: self.station_one(n), fare: s.fare, own: s.own.clone(), road: s.road, at: self.platforms_at(n), id: None })
    }
    /// Where stop node `n`'s platforms lie, as `set_station` takes them.
    fn platforms_at(&self, n: u32) -> PlatformsAt {
        PlatformsAt(self.node_platforms(n).filter_map(|x| x.1.at()).collect())
    }
    /// Tracks at a station (2 if any of its edges is double); an anchor's or home-piece station's, its piece's.
    pub fn node_tracks(&self, n: u32) -> u8 {
        if let Some((e, _)) = self.home_of(n) {
            return self.edge_tracks.get(e as usize).copied().unwrap_or(1);
        }
        let p = &self.node_ports[n as usize];
        p.ends().iter().map(|&c| self.edge_tracks[(c >> 1) as usize]).max().unwrap_or(2)
    }
    /// Tracks a station's platforms are on, for its price: 1 for a one-track station (T-3332); where its platforms
    /// name their tracks (T-4035), one each. T-4520: an anchor or home-piece station on a piece with a track still in
    /// the blueprint, as Construct will lay its platforms (`anchor_follow_ops`), so the blueprint total holds what
    /// Construct charges.
    pub fn station_tracks(&self, n: u32) -> u8 {
        if let Some((e, w)) = self.home_of(n).filter(|a| self.edge_planned(a.0)) {
            let at = self.platforms_at(n);
            let at = self.anchor_followed(e, w, self.station_one(n), &at, true).unwrap_or(at);
            let mut keys: Vec<u8> = vec![];
            for a in at.all() {
                let PlatformAt::On { key, .. } = a;
                if !keys.contains(key) {
                    keys.push(*key);
                }
            }
            return keys.len() as u8;
        }
        self.platform_tracks_of(n, false)
    }

    /// `station_tracks` by where its platforms are now: an anchor beside a track in the blueprint priced as built
    /// (`station_price_built`, T-4520), a platform on a track in the blueprint (T-4849) or still in the blueprint itself
    /// (`face_blueprint`, T-5066) not counted.
    pub(crate) fn platform_tracks_now(&self, n: u32) -> u8 {
        self.platform_tracks_of(n, true)
    }

    fn platform_tracks_of(&self, n: u32, skip_blueprint: bool) -> u8 {
        if self.by_track(n) {
            // a station on single track has both its platforms on its one track
            // (every platform, in any order: a platform past the two can name a track an earlier one does)
            let mut keys: Vec<Option<(u32, u8)>> = vec![];
            for p in self.node_platforms(n).map(|x| x.1).filter(|p| {
                !p.at().is_some_and(|a| self.on_planned(a) || (skip_blueprint && matches!(a, PlatformAt::On { face, .. } if face_blueprint(face))))
            }) {
                let k = p.at().map(|PlatformAt::On { piece, key, .. }| (piece, key));
                if !keys.contains(&k) {
                    keys.push(k);
                }
            }
            keys.len() as u8
        } else if self.station_one(n) != 0 {
            1
        } else {
            self.node_tracks(n)
        }
    }

    // ---- platforms by track (T-4035)

    /// A platform on a track still in the blueprint (T-4849): it waits for Construct, serving nothing and priced then.
    fn on_planned(&self, a: PlatformAt) -> bool {
        match a {
            PlatformAt::On { piece, key, .. } if self.edge_ok(piece) => self.edge_recs[piece as usize].recs().iter().any(|r| r.key == key && r.planned),
            _ => false,
        }
    }

    /// T-5066: whether stop node `n` has any platform still in the blueprint (`face_blueprint`).
    pub fn has_blueprint_platforms(&self, n: u32) -> bool {
        self.node_platforms(n).any(|(_, p)| matches!(p.at(), Some(PlatformAt::On { face, .. }) if face_blueprint(face)))
    }

    /// Station `n`'s platforms name their tracks (`PlatformAt`), not the node's axis.
    pub fn by_track(&self, n: u32) -> bool {
        self.node_platforms(n).any(|x| x.1.at().is_some())
    }
    /// Station `n`'s home piece and place along it, from its first `On` platform.
    pub fn home_of(&self, n: u32) -> Option<(u32, Where)> {
        self.node_platforms(n).find_map(|x| match x.1.at() {
            Some(PlatformAt::On { piece, along, .. }) => Some((piece, along)),
            _ => None,
        })
    }
    /// For a home-piece station at node `n` (`Where::End`), the key on its home piece that track `t` serves:
    /// `t`'s own key when on the home piece, else the key of its `home_mate` across `n`.
    pub fn home_track(&self, n: u32, t: TrackId) -> Option<u8> {
        let (h, Where::End(i)) = self.home_of(n)? else { return None };
        let tr = self.track(t);
        if tr.piece == h {
            return Some(tr.key);
        }
        if !self.edge_ok(h) || !self.edge_ok(tr.piece) {
            return None;
        }
        let c_t = self.node_ports.get(n as usize)?.ends().iter().copied().find(|&c| (c >> 1) == tr.piece)?;
        let s_t = self.edge_recs[tr.piece as usize].slot_of(tr.key)?;
        let ms = self.home_mate(n, c_t, s_t as usize, h << 1 | u32::from(i))?;
        self.edge_recs[h as usize].recs().get(ms).map(|r| r.key)
    }
    /// Station `n`'s home piece and end index when every platform of `n` is `On { piece: h, along: End(end), .. }`
    /// on one live piece ending at `n` (one source of truth for `homed_ends` and `validate`).
    pub fn home_end(&self, n: u32) -> Option<(u32, u8)> {
        let (h, Where::End(end)) = self.home_of(n)? else { return None };
        if end > 1 || !self.edge_ok(h) || self.end_node(h, u32::from(end)) != n {
            return None;
        }
        self.node_platforms(n)
            .all(|(_, q)| matches!(q.at(), Some(PlatformAt::On { piece, along: Where::End(e_i), .. }) if piece == h && e_i == end))
            .then_some((h, end))
    }
    /// Pick a home piece for a live on-track station on 1 or 2 ports that has no home yet: `(piece, end, flip, th)`.
    /// Shared by `home_at` (by-axis stations) and `TrackRemap::home`'s slot arm (T-5861).
    pub fn home_pick(&self, n: u32) -> Option<(u32, u8, bool, f64)> {
        if !self.node_ok(n) || !self.is_station(n) || self.trackless(n) || self.home_of(n).is_some() {
            return None;
        }
        let ports = self.node_ports.get(n as usize)?;
        if ports.n == 0 || ports.n > 2 {
            return None;
        }
        let has_built = |e: u32| self.edge_built[e as usize] && self.edge_recs[e as usize].recs().iter().any(|r| !r.planned);
        let (piece, end) = ports
            .ends()
            .iter()
            .copied()
            .map(|c| (c >> 1, (c & 1) as u8))
            .filter(|&(e, w)| self.edge_ok(e) && self.end_node(e, u32::from(w)) == n)
            .max_by_key(|&(e, _)| (has_built(e), self.edge_recs[e as usize].n(), std::cmp::Reverse(e)))?;
        let along = Where::End(end);
        let pcs = self.edge_pieces(piece);
        let th = if pcs.is_empty() {
            self.node_heading[n as usize]
        } else {
            geom::pos_at(pcs, along.s(self.edge_len[piece as usize])).2
        };
        let flip = !pcs.is_empty() && (self.node_heading[n as usize] - th).cos() < 0.0;
        Some((piece, end, flip, th))
    }
    /// Pick a home piece and lay initial `Where::End` platforms for a live by-axis node station (`at` empty).
    pub fn home_at(&self, n: u32) -> Option<HomePick> {
        let d = self.station_data(n)?;
        if !d.at.is_empty() {
            return None;
        }
        let (piece, end, flip, th) = self.home_pick(n)?;
        let along = Where::End(end);
        let pcs = self.edge_pieces(piece);
        // Convert `one` into `anchor_laid`'s compass frame (`one_for_travel`) when the same physical
        // direction gets different labels on the node's heading vs the home piece's heading (curved near-N/S joint).
        let piece_label = one_for_travel(if flip { th + std::f64::consts::PI } else { th });
        let one = match self.station_one(n) {
            o @ (1 | 2) if !pcs.is_empty() && one_for_travel(self.node_heading[n as usize]) != piece_label => 3 - o,
            o => o,
        };
        let at = self.anchor_laid(piece, along, one, false);
        if at.is_empty() {
            return None;
        }
        Some(HomePick { piece, end, flip, at })
    }
    /// T-5914: stations at piece `e`'s two ends whose home piece is `e` (`Where::End(i)` matching that end).
    /// Reads records only, so it works inside a batch before `derive`.
    pub fn homed_ends(&self, e: u32) -> impl Iterator<Item = u32> + '_ {
        (0u8..2).filter_map(move |i| {
            if !self.edge_ok(e) {
                return None;
            }
            let n = self.end_node(e, u32::from(i));
            (self.home_end(n) == Some((e, i))).then_some(n)
        })
    }
    /// T-5914: platforms of station `m` after its home piece is deleted and handed over by `hand`.
    /// Carries every platform through `hand.platform` (leaving unmapped ones on the deleted piece so `anchor_followed`
    /// drops them, re-lays an empty survivor set, or makes a passing place on single track), or clears where `to` is `None`.
    pub(crate) fn handed_at(&self, m: u32, hand: &crate::track::world::TrackRemap) -> Option<PlatformsAt> {
        let crate::track::world::TrackRemap::Hand { node, to, .. } = *hand else { return None };
        if m != node {
            return None;
        }
        let d = self.station_data(m)?;
        let Some((to_edge, to_end)) = to else {
            return Some(PlatformsAt::default());
        };
        let mut at = d.at;
        for a in at.all_mut() {
            let _ = hand.platform(a);
        }
        Some(self.anchor_followed(to_edge, Where::End(to_end), d.one, &at, false).unwrap_or(at))
    }
    /// T-4035: station `n` is an anchor (a station off the track: no ports, its platforms on a piece's tracks): that
    /// piece and the platforms' middle there, m.
    pub fn anchor_of(&self, n: u32) -> Option<(u32, f64)> {
        if self.node_ports.get(n as usize).map_or(true, |p| p.n != 0) {
            return None;
        }
        let (piece, along) = self.home_of(n)?;
        Some((piece, along.mid()?))
    }
    /// T-4037: where an anchor's platforms go on piece `e`, their middle at `mid`, for `one` (`StationData::one`):
    /// one platform for trains along the fixed axis and one against it (`one` 0 both, 1 along, 2 against), each on
    /// the outer track trains run that way on (slots run from the left looking from a to b), on single track both on
    /// its one track (a passing place, its loop drawn). Empty where `e` is not live. T-4520: on the tracks trains run
    /// on, so none on a track still in the blueprint, which gets its platform once built (`anchor_follow_ops`) unless
    /// the station tool put one there (T-4849, `template_at`).
    pub fn anchor_at(&self, e: u32, mid: f64, one: u8) -> PlatformsAt {
        self.anchor_laid(e, Where::Mid(mid), one, false)
    }
    /// T-4037, T-4517, T-5041: where an anchor or home-piece station on piece `e` (at `w`, platforms `at` for `one`)
    /// puts its platforms when the piece is laid again, or None where they stay. Surviving tracks keep their platforms
    /// and faces; a drawn passing loop (two platforms on one built track) spreads onto two tracks once more usable
    /// tracks exist (`planned` counts blueprint tracks as built for Construct pricing); a multi-platform station
    /// reduced to one usable track becomes a passing place on that track (`anchor_laid` with `one = 0`, matching node
    /// stations); if no platform's track survives, re-lays with `anchor_laid`.
    pub(crate) fn anchor_followed(&self, e: u32, w: Where, one: u8, at: &PlatformsAt, planned: bool) -> Option<PlatformsAt> {
        if !self.edge_ok(e) {
            return None;
        }
        let recs = self.edge_recs[e as usize].recs();
        let all_planned = include_planned(recs, planned);
        let usable = |i: usize| all_planned || !recs[i].planned;
        let at_i = |key: u8| recs.iter().position(|r| r.key == key);
        let usable_n = (0..recs.len()).filter(|&i| usable(i)).count();
        let live = |a: &PlatformAt| matches!(a, PlatformAt::On { piece, key, .. } if *piece == e && at_i(*key).is_some());
        let doubled = usable_n > 1
            && at.len() == 2
            && {
                let (PlatformAt::On { key: k0, .. }, PlatformAt::On { key: k1, .. }) = (at[0], at[1]);
                k0 == k1 && at_i(k0).is_some_and(usable)
            };
        let all_live = at.iter().all(live);
        let has_dup = usable_n > 1 && {
            let mut seen = vec![];
            at.iter().any(|&PlatformAt::On { key, .. }| {
                if seen.contains(&key) {
                    true
                } else {
                    seen.push(key);
                    false
                }
            })
        };
        if all_live && !doubled && !has_dup {
            return None;
        }
        let out = if doubled {
            let mut laid = self.anchor_laid(e, w, 0, planned);
            Self::keep_faces(at, &mut laid);
            laid
        } else {
            let mut kept: Vec<PlatformAt> = at.iter().copied().filter(live).collect();
            if usable_n > 1 {
                let mut seen = vec![];
                kept.retain(|a| match *a {
                    PlatformAt::On { key, .. } if !seen.contains(&key) => {
                        seen.push(key);
                        true
                    }
                    _ => false,
                });
            }
            if kept.is_empty() {
                let mut laid = self.anchor_laid(e, w, one, planned);
                Self::keep_faces(at, &mut laid);
                laid
            } else if usable_n == 1 && at.len() >= 2 && kept.len() < 2 {
                // Multi-platform station reduced to one usable track: keep it as a passing place (both platforms on
                // the surviving track).
                let mut laid = self.anchor_laid(e, w, 0, planned);
                Self::keep_faces(at, &mut laid);
                laid
            } else {
                PlatformsAt(kept)
            }
        };
        (&out != at).then_some(out)
    }
    /// `anchor_at`, with `planned` over every track of `e` as Construct leaves them (those still in the blueprint too).
    pub fn anchor_laid(&self, e: u32, w: Where, one: u8, planned: bool) -> PlatformsAt {
        if !self.edge_ok(e) {
            return PlatformsAt::default();
        }
        let s = w.s(self.edge_len[e as usize]).clamp(0.0, self.edge_len[e as usize]);
        let th = geom::pos_at(self.edge_pieces(e), s).2;
        self.anchor_laid_on(&self.edge_recs[e as usize], th, e, w, one, planned)
    }
    /// `anchor_laid` for a piece's tracks `tracks` that run at heading `th` where the platforms sit (the
    /// old-save converter lays them on a piece not yet recorded). On a piece with ways of its own (T-4038) the running
    /// side's track may run the other way, so a platform goes on the track running its way nearest the running side's
    /// (the running side's own where it does), and on the running side's where no track runs that way.
    pub fn anchor_laid_on(&self, tracks: &super::super::tracks::Tracks, th: f64, e: u32, w: Where, one: u8, planned: bool) -> PlatformsAt {
        let mut at = vec![];
        let all_planned = include_planned(tracks.recs(), planned);
        let recs: Vec<&super::super::tracks::TrackRec> = tracks.recs().iter().filter(|r| all_planned || !r.planned).collect();
        let n = recs.len();
        if n == 0 {
            return PlatformsAt(at);
        }
        let ab = if self.right_hand { n - 1 } else { 0 };
        let along = one_for_travel(th);
        let slots = if along == 1 { [ab, n - 1 - ab] } else { [n - 1 - ab, ab] };
        // the ways as the tracks run now: a track held until Construct runs both (`Tracks::holds`)
        let ways = tracks.ways(self.right_hand);
        let runs = |r: &super::super::tracks::TrackRec| {
            let s = tracks.slot_of(r.key).map_or(0, usize::from);
            if !planned && tracks.holds(s) { WAY_AB | WAY_BA } else { ways[s] | r.opened }
        };
        for (k, &d) in slots.iter().enumerate() {
            if one == 0 || one as usize == k + 1 {
                // platform k carries trains along the node's axis (0) or against it
                let need = Self::platform_way(along, k);
                let i = (0..n).filter(|&j| runs(recs[j]) & need != 0).min_by_key(|&j| (j.abs_diff(d), j)).unwrap_or(d);
                at.push(PlatformAt::On { piece: e, key: recs[i].key, along: w, face: 0 });
            }
        }
        PlatformsAt(at)
    }
    /// T-4037: the anchors on piece `e` by their records, not the compiled cuts (which an edit's batch has not derived
    /// yet), in chainage order: (node, middle).
    pub fn anchors_by_record(&self, e: u32) -> Vec<(u32, f64)> {
        let mut v: Vec<(u32, f64)> = self
            .platforms
            .iter()
            .filter_map(|p| {
                let p = p.as_ref()?;
                match p.at() {
                    Some(PlatformAt::On { piece, along: Where::Mid(mid), .. }) if piece == e && self.node_ports.get(p.node as usize).is_some_and(|x| x.n == 0) => Some((p.node, mid)),
                    _ => None,
                }
            })
            .collect();
        v.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
        v.dedup_by_key(|a| a.0);
        v
    }
    /// The slot of track `t` across node `n`, from the left looking along the node's axis;
    /// for an anchor or home-piece station, its slot on its home piece. None where `t` has no end at `n`.
    pub fn axis_slot(&self, n: u32, t: TrackId) -> Option<u8> {
        let tr = self.track(t);
        let e = tr.piece;
        let recs = self.edge_recs.get(e as usize)?;
        let slot = recs.slot_of(tr.key)?;
        if self.anchor_of(n).is_some_and(|a| a.0 == e) {
            return Some(slot);
        }
        if let Some((h, Where::End(_))) = self.home_of(n) {
            return self.edge_recs.get(h as usize)?.slot_of(self.home_track(n, t)?);
        }
        self.axis_swap(n, e, slot)
    }
    /// Slot `s` on piece `e` as node `n`'s axis slot, or axis slot `s` as one on `e` (the map is its own inverse); None
    /// where `e` has no end at `n` or `s` is off it.
    pub(crate) fn axis_swap(&self, n: u32, e: u32, s: u8) -> Option<u8> {
        let p = self.node_ports.get(n as usize)?;
        let k = (0..p.n as usize).find(|&k| p.end[k] >> 1 == e)?;
        let count = self.edge_recs.get(e as usize)?.n();
        // a piece leaving along the axis from its end a, or arriving along it at its end b, has its slots as they are
        let as_is = (p.side[k] == 1) == (p.end[k] & 1 == 0);
        (s < count).then(|| if as_is { s } else { count - 1 - s })
    }
    /// T-5429: the piece station `n`'s platform slots count on and where along it the station stands, m (`home_of`).
    /// Every station whose platforms name their tracks has one, so the map's box and picking cover every track they are on.
    pub fn slot_place(&self, n: u32) -> Option<(u32, f64)> {
        let (e, w) = self.home_of(n).filter(|a| self.edge_ok(a.0))?;
        Some((e, w.s(self.edge_len[e as usize])))
    }
    /// Drawn lateral offsets (m, left looking a to b) of every slot of station `n`'s piece at the station (`slot_place`).
    pub fn station_slot_offs(&self, n: u32) -> Vec<f64> {
        self.slot_place(n).map_or(vec![], |(e, s)| self.slot_offs_at(e, s))
    }
    /// T-5429: the slot on piece `e` (from the left looking a to b) of station `n`'s platform at `a`, or across `n`
    /// through the node's axis slots when `e` is another piece ending at `n`; None where it has none on `e`.
    pub fn slot_on(&self, n: u32, e: u32, a: PlatformAt) -> Option<u8> {
        let PlatformAt::On { piece, key, .. } = a;
        let s = self.edge_recs.get(piece as usize)?.slot_of(key)?;
        if piece == e { Some(s) } else { self.axis_swap(n, e, self.axis_swap(n, piece, s)?) }
    }
    /// The platform of station `n` (its id) whose track is `t`, where its platforms name their tracks.
    pub(crate) fn platform_on(&self, n: u32, t: TrackId) -> Option<PlatformId> {
        self.platform_on_as(n, t, false)
    }
    /// `platform_on`, with `built_only` ignoring platforms still in the blueprint (`face_blueprint`, T-5066).
    pub(crate) fn platform_on_as(&self, n: u32, t: TrackId, built_only: bool) -> Option<PlatformId> {
        let tr = self.track(t);
        let home_key = self.home_track(n, t);
        self.node_platforms(n).find(|x| {
            !(built_only && matches!(x.1.at(), Some(PlatformAt::On { face, .. }) if face_blueprint(face)))
                && match x.1.at() {
                    Some(PlatformAt::On { key, along: Where::End(_), .. }) => home_key == Some(key),
                    Some(PlatformAt::On { piece, key, .. }) => piece == tr.piece && key == tr.key,
                    None => false,
                }
        }).map(|x| x.0)
    }
    /// Tracks arriving at station `n` from `side` (0 or 1). Shared by `side_places`, `platform_ways`, and `side_stops`.
    pub(crate) fn side_arriving_tracks(&self, n: u32, side: u8) -> Vec<TrackId> {
        let mut out = vec![];
        if side >= 2 || !self.node_ok(n) {
            return out;
        }
        if let Some((e, _)) = self.anchor_of(n).filter(|a| self.edge_ok(a.0)) {
            let bit = if side == 0 { WAY_AB } else { WAY_BA };
            for t in self.piece_tracks(e) {
                if self.track(t).way & bit != 0 {
                    out.push(t);
                }
            }
            return out;
        }
        let p = &self.node_ports[n as usize];
        for k in (0..p.n as usize).filter(|&k| p.side[k] == side) {
            let c = p.end[k];
            let (e, w) = (c >> 1, c & 1);
            let inn = if w == 0 { WAY_BA } else { WAY_AB };
            for t in self.piece_tracks(e) {
                if self.track(t).way & inn != 0 {
                    out.push(t);
                }
            }
        }
        out
    }
    /// T-4765: the platforms of stop node `n` that trains arriving there stop at (`stop_point`), each with the ways it
    /// serves as bits of `one_for_travel` (1 eastward, 2 westward), so ways compare between stations. At a track end a
    /// train leaves the platform it stopped at the other way, so a platform there serves both.
    pub fn platform_ways(&self, n: u32) -> Vec<(PlatformId, u8)> {
        let mut out: Vec<(PlatformId, u8)> = vec![];
        if !self.node_ok(n) || self.platform_len(n) == 0 {
            return out;
        }
        let mut add = |p: PlatformId, w: u8| match out.iter_mut().find(|x| x.0 == p) {
            Some(x) => x.1 |= w,
            None => out.push((p, w)),
        };
        let (h, one_port) = if let Some((e, mid)) = self.anchor_of(n).filter(|a| self.edge_ok(a.0)) {
            (geom::pos_at(self.edge_pieces(e), mid.clamp(0.0, self.edge_len[e as usize])).2, false)
        } else {
            (self.node_heading[n as usize], self.node_ports[n as usize].n == 1)
        };
        for side in 0..2u8 {
            let w = if one_port { 3 } else { one_for_travel(h + side as f64 * std::f64::consts::PI) };
            for t in self.side_arriving_tracks(n, side) {
                if let Some(sp) = self.stop_point_as(n, side, t, true) {
                    add(sp.platform, w);
                }
            }
        }
        out
    }
    /// T-4024: the slot (across node `m`, looking along its axis) of the track each of the station's two platforms
    /// serves by the axis today (`stop_point`), None for a platform it does not have.
    pub(crate) fn axis_platform_slots(&self, m: u32) -> [Option<u8>; 2] {
        let net = self;
        let p = &net.node_ports[m as usize];
        let mut out = [None; 2];
        for k in 0..p.n as usize {
            let c = p.end[k];
            // trains arrive at the node there on tracks running toward its end `c & 1`
            let inn = if c & 1 == 0 { WAY_BA } else { WAY_AB };
            for t in net.piece_tracks(c >> 1) {
                if net.track(t).way & inn == 0 {
                    continue;
                }
                let Some(sp) = net.stop_point(m, p.side[k], t) else { continue };
                let i = match net.platform(sp.platform).map(|p| p.place) {
                    Some(PlatformPlace::Axis(false)) => 0,
                    Some(PlatformPlace::Axis(true)) => 1,
                    _ => continue,
                };
                if out[i].is_none() {
                    out[i] = net.axis_slot(m, t);
                }
            }
        }
        // a platform no arriving track stops at (a terminus's second, where trains arrive one way only) takes a
        // track the other does not
        let have = net.station_data(m).map_or(0, |d| d.one);
        for i in 0..2 {
            if out[i].is_none() && (have == 0 || have as usize == i + 1) && p.n > 0 {
                let c = p.end[0];
                out[i] = net.piece_tracks(c >> 1).filter_map(|t| net.axis_slot(m, t)).find(|s| out[1 - i] != Some(*s));
            }
        }
        out
    }
    /// T-4765: the ways stop node `n` serves (`platform_ways`), 0 for none.
    pub fn served_ways(&self, n: u32) -> u8 {
        self.platform_ways(n).iter().fold(0, |a, x| a | x.1)
    }
    /// T-4765: some way at stop node `n` stops at two platforms, so a stop there already has two platform tracks (passing
    /// tracks would pool them twice). Only where platforms name their tracks: by the axis a way has one.
    pub fn two_platforms_a_way(&self, n: u32) -> bool {
        self.by_track(n) && {
            let v = self.platform_ways(n);
            [1u8, 2].iter().any(|&w| v.iter().filter(|x| x.1 & w != 0).count() > 1)
        }
    }
    /// T-3332: a station with its platform on one track only (ignoring blueprint platforms).
    pub fn one_track(&self, n: u32) -> bool {
        if !self.node_ok(n) || self.platform_len(n) == 0 {
            return false;
        }
        let mut it = self.node_platforms(n).filter(|(_, p)| {
            !matches!(p.at(), Some(PlatformAt::On { face, .. }) if face_blueprint(face))
        });
        it.next().is_some() && it.next().is_none()
    }
    /// A station whose platform is on one track: a one way station, or any stop on single track, a passing loop
    /// station (`loops::on_loop`) included, as it is priced. It pays `UPKEEP_ONE_PLATFORM_SHARE` of the upkeep.
    pub fn one_platform(&self, n: u32) -> bool {
        self.node_ok(n)
            && self.platform_len(n) > 0
            && (self.one_track(n) || self.node_tracks(n) == 1 || crate::track::loops::on_loop(self, n, self.station_built(n)))
    }
    /// T-3332: a one-track station where trains cannot pass: on single track. A tram stop is the
    /// same (T-3563): one placed as a passing station is a loop its trams meet at.
    pub fn no_passing(&self, n: u32) -> bool {
        self.node_ok(n) && self.node_tracks(n) == 1 && self.one_track(n)
    }
    /// Whether the node's heading points along the axis a one-track station's way is stored against
    /// (`one_for_travel`).
    pub fn axis_along_heading(&self, n: u32) -> bool {
        one_for_travel(self.node_heading[n as usize]) == 1
    }
    /// T-3332: a one-track station on double track: the side (`port_side`) the trains it serves
    /// arrive from (a train arriving from side 0 runs along the heading). None for any other node.
    pub fn one_side(&self, n: u32) -> Option<u8> {
        if !self.one_track(n) || self.node_tracks(n) < 2 || (self.node_ports[n as usize].n != 2 && self.anchor_of(n).is_none()) {
            return None;
        }
        Some(if (self.station_one_built(n) == 1) == self.axis_along_heading(n) { 0 } else { 1 })
    }
    /// `StationData::one` for a one-track station at `n` serving trains that arrive from `side`.
    pub fn one_for_side(&self, n: u32, side: u8) -> u8 {
        if (side == 0) == self.axis_along_heading(n) { 1 } else { 2 }
    }
    /// T-3332: per stop of a run over `segs` (`stop_idx` into its nodes), whether its trains pass it
    /// on the other track from its platform. At a run's first stop it is the track a train arriving
    /// to turn there comes in on (the one it leaves by, the other way), or for a circle the one it
    /// comes round on.
    pub fn run_passes(&self, segs: &[PathEntry], stop_idx: &[u32], circle: bool) -> Vec<bool> {
        self.run_passes_as(segs, stop_idx, circle, false)
    }
    /// `run_passes`, with `built_only` skipping platforms still in the blueprint (`face_blueprint`, T-5066) so running
    /// trains pass them without stopping until Construct.
    pub fn run_passes_as(&self, segs: &[PathEntry], stop_idx: &[u32], circle: bool, built_only: bool) -> Vec<bool> {
        let node_at = |k: usize| if k == 0 { self.path_nodes(segs[0]).0 } else { self.path_nodes(segs[k - 1]).1 };
        let arrive = |p: PathEntry| self.arrive_side(p);
        stop_idx.iter().enumerate().map(|(j, &k)| {
            let k = k as usize;
            let n = node_at(k);
            if !self.by_track(n) && self.one_side(n).is_none() {
                return false;
            }
            let (side, p) = if k > 0 { (arrive(segs[k - 1]), segs[k - 1]) } else if circle { (segs.last().and_then(|&p| arrive(p)), *segs.last().unwrap()) } else { (self.leave_side(segs[0]), segs[0]) };
            if j == 0 && k == 0 && !circle {
                return self.first_stop_point_as(n, p, built_only).is_none();
            }
            let t = self.entry_track(p).unwrap_or(TrackId(u32::MAX));
            side.and_then(|s| self.stop_point_as(n, s, t, built_only)).is_none()
        }).collect()
    }
    /// Where a run leaving station `n` on entry `p` stands there first, having turned (or a train arriving to turn
    /// there): by the side it leaves by, and where platforms name their tracks, on a track a train turning into `p`
    /// arrives on (`turns_into`, or a stub turn's at its R), which on double track is not the one it leaves by.
    pub fn first_stop_point(&self, n: u32, p: PathEntry) -> Option<crate::track::stops::StopPoint> {
        self.first_stop_point_as(n, p, false)
    }
    /// `first_stop_point`, with `built_only` skipping platforms still in the blueprint (`face_blueprint`, T-5066).
    pub fn first_stop_point_as(&self, n: u32, p: PathEntry, built_only: bool) -> Option<crate::track::stops::StopPoint> {
        let side = self.leave_side(p)?;
        if !self.by_track(n) {
            return self.stop_point_as(n, side, self.entry_track(p).unwrap_or(TrackId(u32::MAX)), built_only);
        }
        // (no turn there, as on one-way single track: the run starts on its partner where one exists, else its own track)
        let mut ins = self.turns_into(p);
        ins.extend(self.stub_turns_into(p));
        if ins.is_empty() {
            if let Some(mate) = self.partner_entry(p) {
                ins.push(mate);
            }
            ins.push(p);
        }
        // T-4772: on the track whose partner it leaves by where that turns into it, as the return lookup pairs them
        // (`partner_entry`: its own track where that runs both ways), so a train turning back on its own track stands there
        let mate = self.partner_entry(p).and_then(|q| self.track_of(q));
        ins.sort_by_key(|&q| mate.is_none() || self.entry_track(q) != mate);
        ins.into_iter().find_map(|q| self.stop_point_as(n, side, self.entry_track(q)?, built_only))
    }

    /// A station's upgrades, US$M (`upgrades::cost` at its level, water, platform and track).
    pub fn station_upgrades_price(&self, n: u32, bits: u8, wet: bool) -> f64 {
        let i = n as usize;
        super::upgrades::cost(bits, self.node_level[i], wet, self.node_price_kind(n))
    }
    /// Gives stop node `n` exactly `want` as its platforms, all `len` m long: its own ids reused in order, more taken
    /// from the free list, any left over freed so the next ones come back in the same order.
    fn set_node_platforms(&mut self, n: u32, len: u16, want: Vec<PlatformPlace>) {
        let mut ids = std::mem::take(&mut self.node_platforms[n as usize]);
        let surplus = ids.split_off(want.len().min(ids.len()));
        for &p in &surplus {
            self.platforms[p as usize] = None;
        }
        self.platform_free.extend(surplus.iter().rev());
        while ids.len() < want.len() {
            ids.push(self.alloc_platform());
        }
        for (&p, place) in ids.iter().zip(want) {
            self.platforms[p as usize] = Some(Platform { node: n, len, place });
        }
        self.node_platforms[n as usize] = ids;
    }
    pub fn set_station(&mut self, node: u32, data: Option<StationData>) -> Result<Option<StationData>, Issue> {
        if !self.node_ok(node) {
            return Err(Issue::NoSuchNode { node });
        }
        let was = self.station_of(node);
        let old = self.station_data(node).map(|d| StationData { id: was, ..d });
        let i = node as usize;
        // T-4043: every stop node of the stations it leaves and joins, whose labels and records read the change
        let mut nodes = vec![node];
        // T-4249: what a bus line's stops read of a station (`bus::reach`), there, constructed, a BRT station, at every
        // stop node of the stations it leaves and joins (a field set through one is every one's)
        let mut seen_at: Vec<u32> = vec![node];
        seen_at.extend(was.map_or(&[][..], |s| self.station_nodes(s)));
        seen_at.extend(data.as_ref().and_then(|d| d.id).map_or(&[][..], |s| self.station_nodes(s)));
        seen_at.sort_unstable();
        seen_at.dedup();
        let seen = |net: &Network, n: u32| net.station_data(n).map(|d| (d.built, d.road));
        let before: Vec<Option<(bool, Option<f64>)>> = seen_at.iter().map(|&n| seen(self, n)).collect();
        // T-4043: no platform is no station: the node leaves its record, so no record is left on a node that is no
        // station (a node freed and used again would join it)
        let removal = data.is_none();
        match data.filter(|d| d.platform > 0) {
            None => {
                for l in (0..self.line_count() as u32).filter(|_| removal) {
                    if self.line_ok(l) && (self.line_stops(l).contains(&node) || (self.exact_asymmetric(l) && self.line_runs[l as usize][1].iter().any(|s| s.node == node))) {
                        return Err(Issue::StationInUse { node, line: l });
                    }
                }
                // (a station a run stops at in place of a stop of its line, its pick, is picked again in the
                // same edit: `TrackWorld::pick_ops`, T-3960)
                nodes.extend(self.leave_station(node));
                self.set_node_platforms(node, 0, vec![]);
            }
            Some(d) => {
                // (a one-track station has at most one platform; refuse a conflicting non-zero `one` with 2+ tracks)
                if d.one != 0 && d.at.len() > 1 {
                    return Err(Issue::OneTrackHere { node });
                }
                let day = self.day_for(d.built, d.day, old.as_ref().map_or(0, |o| o.day));
                // T-4012: a BRT station's waiting room is built in (`BRT_STATION`), so one a save bought is dropped, not counted twice
                let upgrades = d.upgrades & super::upgrades::ALL & if d.road.is_some() { !super::upgrades::WAITING_ROOM } else { 0xff };
                let s = match d.id {
                    Some(s) => s.0,
                    None => was.map_or_else(|| self.alloc_station(), |s| s.0),
                };
                if was.is_some_and(|w| w.0 != s) {
                    nodes.extend(self.leave_station(node));
                }
                self.claim_station(s);
                let (mut members, spread, legacy) = self.stations[s as usize].take().map(|r| (r.nodes, r.spread, r.legacy)).unwrap_or_default();
                if let Err(k) = members.binary_search(&node) {
                    members.insert(k, node);
                }
                nodes.extend(members.iter().copied());
                self.stations[s as usize] = Some(Station { nodes: members, name: d.name, named: d.named, built: d.built, off: d.off && !d.built, upgrades, berth: d.berth, day, fare: d.fare, own: d.own, road: d.road, spread, legacy });
                self.node_station[i] = s;
                *self.spread_index.borrow_mut() = None;
                // (a middle to the mm, as the save holds it)
                let round = |a: PlatformAt| match a {
                    PlatformAt::On { piece, key, along: Where::Mid(mid), face } => PlatformAt::On { piece, key, along: Where::Mid((mid * 1000.0).round() / 1000.0), face },
                    other => other,
                };
                let want: Vec<PlatformPlace> = if !d.at.is_empty() {
                    d.at.iter().map(|&a| PlatformPlace::Track(round(a))).collect()
                } else {
                    // Legacy by-axis station: `one` 0 both sides, 1 only along the node's axis, 2 only against it
                    let one = d.one.min(2);
                    [false, true]
                        .into_iter()
                        .enumerate()
                        .filter(|&(k, _)| one == 0 || one as usize == k + 1)
                        .map(|(_, against)| PlatformPlace::Axis(against))
                        .collect()
                };
                self.set_node_platforms(node, d.platform, want);
            }
        }
        // T-4080: a kept stop's connection to this station starts or stops holding
        if self.keeps.iter().flatten().any(|k| seen_at.iter().any(|&n| k.links.contains(&bus::keep::KeepLink::Station(n)))) {
            self.keep_epoch = self.keep_epoch.wrapping_add(1);
        }
        nodes.sort_unstable();
        nodes.dedup();
        for (&n, b) in seen_at.iter().zip(before) {
            let a = seen(self, n);
            if a != b {
                let built = [a, b].iter().any(|x| x.is_some_and(|x| x.0));
                self.touch.station_places.push(([self.node_x[n as usize], self.node_y[n as usize]], built));
            }
        }
        if self.names_changed.len() > 1 << 20 {
            self.names_changed.clear();
            self.names_all = true;
        }
        for n in nodes {
            self.touch.stations.push(n);
            self.names_changed.push(n);
            self.touch_node(n);
        }
        Ok(old)
    }

    /// T-5170: replace station `node`'s stored spread pushes (`Station::spread`), recording old and new push pieces
    /// in `touch.spread_edges` so lines running on them are re-timed; returns the previous pushes.
    pub fn set_station_spread(&mut self, node: u32, pushes: Vec<Push>) -> Vec<Push> {
        let Some(st) = self.station_mut(node) else { return vec![] };
        if st.spread == pushes {
            return st.spread.clone();
        }
        let new_pieces: Vec<u32> = pushes.iter().map(|p| p.piece).collect();
        let old = std::mem::replace(&mut st.spread, pushes);
        for p in &old {
            self.touch.spread_edges.push(p.piece);
        }
        self.touch.spread_edges.extend(new_pieces);
        *self.spread_index.borrow_mut() = None;
        old
    }

    /// How far a station's platform reaches along each of its edges.
    /// How near an anchor's middle, along its platform tracks, a joint that stops the platform walk may not lie, m:
    /// half its platform and 1 m. `check_anchor` refuses one nearer (`PlatformRoom`); a joint at this distance or
    /// farther stays as the player left it.
    pub fn platform_clear(platform: u16) -> f64 {
        platform as f64 / 2.0 + 1.0
    }

    pub fn platform_reach(&self, n: u32) -> f64 {
        let i = n as usize;
        let plat = self.platform_len(i as u32) as f64;
        // an anchor's platforms lie either side of its middle, as a through station's
        if self.node_ports[i].n <= 1 && self.anchor_of(n).is_none() {
            plat
        } else {
            plat / 2.0
        }
    }

    pub(super) fn check_station(&self, n: u32, idx: Option<&PlatformIndex>, out: &mut Vec<Issue>) {
        let i = n as usize;
        if let Some(b) = self.station_berth(i as u32) {
            // a port's landing is on the shore, which the coarse masks may call water
            // T-3419: a waiting room is the one upgrade a port takes
            if self.node_ports[i].n > 0 || self.station_upgrades(i as u32) & !super::upgrades::WAITING_ROOM != 0 || !self.node_level[i].is_ground() {
                out.push(Issue::NotAtPort { node: n });
            }
            if !super::ferry::berth_ok(self, [self.node_x[i], self.node_y[i]], b) {
                out.push(Issue::PortBerth { node: n });
            }
            return;
        }
        if let Some(h) = self.station_road(i as u32) {
            // T-3378: beside a road (the app's test; a road on a bridge stands over water); park and ride from an older
            // save still loads
            if self.node_ports[i].n > 0 || self.station_upgrades(i as u32) & !super::upgrades::PARK_RIDE != 0 || !self.node_level[i].is_ground() || !h.is_finite() {
                out.push(Issue::NotAtBrtStation { node: n });
            }
            return;
        }
        let plat = self.platform_len(i as u32);
        let (pmin, pmax) = self.node_kind(n).spec().platform;
        if !(pmin..=pmax).contains(&plat) || plat % PLATFORM_STEP != 0 {
            out.push(Issue::PlatformLength { node: n });
        }
        let p = self.node_ports[i];
        if p.n == 0 && self.by_track(n) {
            self.check_anchor(n, idx, out);
            self.check_ground_water(n, out);
            return;
        }
        // A station whose track was removed waits for new track (its lines are broken).
        if p.n > 2 {
            out.push(Issue::StationJunction { node: n });
            return;
        }
        let reach = self.platform_reach(n);
        // per end, the room for the platform's reach: the piece less 1 m and the reach of a station at its far end
        let spare = |c: u32| {
            let other = self.end_node(c >> 1, 1 - (c & 1));
            self.edge_len[(c >> 1) as usize] - 1.0 - if self.platform_len(other) > 0 { self.platform_reach(other) } else { 0.0 }
        };
        // a station at a node cannot slide: the longest platform that fits it where it stands, a terminal's on its one
        // piece, a through station's twice its shorter side
        let shorter = p.ends().iter().map(|&c| spare(c)).fold(f64::INFINITY, f64::min);
        let room = if p.n <= 1 { shorter } else { 2.0 * shorter };
        for &c in p.ends() {
            let (e, which) = (c >> 1, c & 1);
            let len = self.edge_len[e as usize];
            if reach > spare(c) {
                // a station has no walk to record what stops it: named here from the far node as the walk would
                let other = self.end_node(e, 1 - which);
                let ports = self.node_ports[other as usize].n;
                let meets = if self.platform_len(other) > 0 {
                    Meets::Station
                } else if ports < 2 {
                    Meets::End
                } else if ports > 2 {
                    Meets::Junction
                } else {
                    let keys: Vec<u8> = self.edge_recs[e as usize].recs().iter().map(|r| r.key).collect();
                    self.anchor_continues_across(e, 1 - which, &keys).err().unwrap_or(Meets::Joint)
                };
                out.push(Issue::PlatformRoom { node: n, meets, at: other, room: room.max(0.0) as f32 });
            }
            let (a, b) = if which == 0 { (0.0, reach) } else { (len - reach, len) };
            if geom::on_ramp(self.edge_vert(e), a, b) {
                out.push(Issue::PlatformNotLevel { node: n });
            }
            for x in &self.crossings {
                let s = if x.e1 == e { x.s1 } else if x.e2 == e { x.s2 } else { continue };
                if s >= a - 1.0 && s <= b + 1.0 {
                    out.push(Issue::PlatformCrossing { node: n });
                }
            }
        }
        self.check_ground_water(n, out);
    }

    /// A station at ground level over water: nearer the ground than a whole level, as flat track is (`geom::low_over_water`),
    /// which street tram track skips on the edge (T-4754: 0.4 and 0.6 too).
    fn check_ground_water(&self, n: u32, out: &mut Vec<Issue>) {
        let i = n as usize;
        if self.node_level[i].is_near_ground() && self.water_mask.is_water(self.node_x[i], self.node_y[i]) {
            out.push(Issue::StationGroundOverWater { node: n });
        }
    }

    /// T-4035: an anchor's platforms: on one live piece, one middle, each its own track of the piece, the whole
    /// length on the piece clear of the stations at its ends and of other anchors' platforms, level, with no flat
    /// crossing. (No tool places one yet, so the issues are the station tool's: `Tracks` for a track not there.)
    fn check_anchor(&self, n: u32, idx: Option<&PlatformIndex>, out: &mut Vec<Issue>) {
        let ps: Vec<PlatformAt> = self.node_platforms(n).filter_map(|x| x.1.at()).collect();
        let Some(PlatformAt::On { piece: e, along: Where::Mid(mid), .. }) = ps.first().copied() else {
            out.push(Issue::room(n, Meets::End));
            return;
        };
        let mut keys = vec![];
        for q in &ps {
            match *q {
                // both on one track where the piece has one trains run on (T-4520: a second still in the blueprint)
                PlatformAt::On { piece, key, along: Where::Mid(m), .. } if piece == e && m == mid && self.edge_ok(e) && self.edge_recs[e as usize].slot_of(key).is_some() && (!keys.contains(&key) || self.edge_recs[e as usize].recs().iter().filter(|r| !r.planned).count() == 1) => keys.push(key),
                _ => {
                    out.push(Issue::PlatformOffTrack { node: n });
                    return;
                }
            }
        }
        // T-5170: station spreads are computed and validated only on platform edits (`TrackWorld::apply_rerouted`),
        // never re-validated by unrelated track edits touching this piece.
        let mut uniq_keys = keys.clone();
        uniq_keys.sort_unstable();
        uniq_keys.dedup();
        let owned;
        let clear = Self::platform_clear(self.platform_len(n));
        let (sides, covers): (&[PlatformSide; 2], &[PlatformCover]) = match idx.and_then(|x| x.walks.get(&n)) {
            Some((s, c)) => (s, c),
            None => {
                let half = self.platform_len(n) as f64 / 2.0;
                let Some(s) = self.platform_walk_from(e, mid, &uniq_keys, clear) else { return };
                let c = self.cover_from(e, mid, half, uniq_keys.clone(), &s);
                owned = (s, c);
                (&owned.0, &owned.1)
            }
        };
        out.extend(self.room_issue(n, e, mid, &uniq_keys, sides, clear));
        // another anchor's platform on the same tracks of a piece this one stands on
        let overlap = |other: u32| Issue::PlatformRoom { node: n, meets: Meets::Station, at: other, room: -1.0 };
        for span in covers {
            if geom::on_ramp(self.edge_vert(span.piece), span.from, span.to) {
                out.push(Issue::PlatformNotLevel { node: n });
            }
            for x in &self.crossings {
                let s = if x.e1 == span.piece { x.s1 } else if x.e2 == span.piece { x.s2 } else { continue };
                if s >= span.from - 1.0 && s <= span.to + 1.0 {
                    out.push(Issue::PlatformCrossing { node: n });
                }
            }
            // T-5067: single track is the only real unit; anchors on disjoint tracks of the same piece may overlap lengthwise
            if let Some(idx) = idx {
                for &(other, ofrom, oto, ref okeys) in idx.on_piece(span.piece) {
                    if other != n && okeys.iter().any(|k| span.keys.contains(k)) && span.from < oto && ofrom < span.to {
                        out.push(overlap(other));
                    }
                }
            } else {
                for other in self.platforms_on(span.piece, 0.0) {
                    if other.node == n || !other.keys.iter().any(|k| span.keys.contains(k)) {
                        continue;
                    }
                    let oh = self.platform_len(other.node) as f64 / 2.0;
                    if span.from < other.mid + oh && other.mid - oh < span.to {
                        out.push(overlap(other.node));
                    }
                }
            }
        }
        // T-5294: refuse placing an anchor platform on a crossover host piece if a crossover single spanning
        // `(edge_a, edge_b)` touches or crosses any of this station's platform slots.
        if self.edge_tracks[e as usize] >= 2 {
            let (n1, n2) = (self.edge_a[e as usize], self.edge_b[e as usize]);
            let recs = &self.edge_recs[e as usize];
            let plat_slots: Vec<usize> = uniq_keys.iter().filter_map(|&k| recs.slot_of(k).map(|s| s as usize)).collect();
            let map_to_host = |xo: u32, xw: u32, hw: u32| -> Option<usize> {
                let hc = e << 1 | hw;
                for (ce, oslot) in self.linked_ends(xo << 1 | xw, 0) {
                    for (mc, mslot) in self.linked_ends(ce, oslot) {
                        if mc == hc {
                            return Some(mslot);
                        }
                    }
                }
                None
            };
            if self.node_ok(n1) && self.node_ok(n2) {
                for &c in self.node_ports[n1 as usize].ends() {
                    let s = c >> 1;
                    if s == e || !self.is_crossover_single(s) {
                        continue;
                    }
                    let sw = c & 1;
                    if self.end_node(s, 1 - sw) != n2 {
                        continue;
                    }
                    if let (Some(ma), Some(mb)) = (map_to_host(s, sw, 0), map_to_host(s, 1 - sw, 1)) {
                        let (lo, hi) = (ma.min(mb), ma.max(mb));
                        if plat_slots.iter().any(|&ps| ps >= lo && ps <= hi) {
                            out.push(Issue::PlatformCrossing { node: n });
                            break;
                        }
                    }
                }
            }
        }
    }

    pub(crate) fn anchor_keys(&self, n: u32, e: u32) -> Vec<u8> {
        let mut keys: Vec<u8> = self.node_platforms(n).filter_map(|x| match x.1.at() {
            Some(PlatformAt::On { piece, key, .. }) if piece == e => Some(key),
            _ => None,
        }).collect();
        keys.sort_unstable();
        keys.dedup();
        keys
    }

    /// The stretch a platform starting at chainage `s` on `piece` (on tracks `keys`, reaching `reach` m each way) runs
    /// along (side 0 toward `piece`'s a end): across each joint its tracks continue over (`anchor_continues_across`)
    /// while that joint lies nearer than `reach` (plus the platform reach of a station there), and the joint it stops
    /// at nearer than that. None where `piece` is not live.
    pub(crate) fn platform_walk_from(&self, piece: u32, s: f64, keys: &[u8], reach: f64) -> Option<[PlatformSide; 2]> {
        if !self.edge_ok(piece) {
            return None;
        }
        let len = self.edge_len[piece as usize];
        Some([(0u32, s), (1, len - s)].map(|(which, avail)| self.platform_walk_side(piece, which, avail, keys, reach)))
    }

    /// One side of `platform_walk_from`: from `avail` m short of `piece`'s end `which`, on across joints.
    fn platform_walk_side(&self, piece: u32, which: u32, avail: f64, keys: &[u8], reach: f64) -> PlatformSide {
        let (mut cur_e, mut cur_w, mut cur_keys, mut cur_flip, mut covered) = (piece, which, keys.to_vec(), false, avail);
        let mut hops = vec![];
        let mut seen = vec![piece];
        loop {
            let other = self.end_node(cur_e, cur_w);
            let station_reach = if self.platform_len(other) > 0 { self.platform_reach(other) } else { 0.0 };
            if covered >= reach + station_reach {
                return PlatformSide { hops, stop: None };
            }
            // a piece met again is a loop of track shorter than the platform
            match self.anchor_continues_across(cur_e, cur_w, &cur_keys).and_then(|x| if seen.contains(&x.0) { Err(Meets::End) } else { Ok(x) }) {
                Ok((next_e, end, next_keys)) => {
                    let next_flip = cur_flip ^ (cur_w == end);
                    seen.push(next_e);
                    hops.push(PlatformHop { piece: next_e, end, covered, flip: next_flip, keys: next_keys.clone() });
                    covered += self.edge_len[next_e as usize];
                    (cur_e, cur_w, cur_keys, cur_flip) = (next_e, 1 - end, next_keys, next_flip);
                }
                Err(meets) => return PlatformSide { hops, stop: Some(PlatformStop { piece: cur_e, end: cur_w, covered, meets }) },
            }
        }
    }

    /// T-6067: the one refusal for anchor `n`'s platform (middle `mid` on `piece`, on tracks `keys`, needing `clear` m
    /// each way, `platform_clear`) where its walk (`sides`) stops short: what it meets on the side short by more, and
    /// the longest platform that fits between the two stops where moving it clear of that would not fit it. None where
    /// it fits.
    pub(crate) fn room_issue(&self, n: u32, piece: u32, mid: f64, keys: &[u8], sides: &[PlatformSide; 2], clear: f64) -> Option<Issue> {
        // a stop's node, the reach of a station there, and how far short of it the platform's clear end is
        let at = |s: PlatformStop| {
            let node = self.end_node(s.piece, s.end);
            let reach = if self.platform_len(node) > 0 { self.platform_reach(node) } else { 0.0 };
            (node, reach, clear + reach - s.covered)
        };
        let k = match [sides[0].stop, sides[1].stop] {
            [Some(a), Some(b)] => usize::from(at(b).2 > at(a).2),
            [Some(_), None] => 0,
            [None, Some(_)] => 1,
            [None, None] => return None,
        };
        let stop = sides[k].stop?;
        let (node, _, short) = at(stop);
        // the other side, where free, walked again as far as the platform moved `short` m its way would need
        let other = sides[1 - k].stop.or_else(|| {
            let avail = if k == 0 { self.edge_len[piece as usize] - mid } else { mid };
            self.platform_walk_side(piece, 1 - k as u32, avail, keys, clear + short).stop
        });
        // between the two stops, less 1 m and a station's reach kept clear at each
        let room = other.map_or(-1.0, |o| {
            let spare = |s: PlatformStop| s.covered - at(s).1 - 1.0;
            let r = (spare(stop) + spare(o)).max(0.0);
            if r >= 2.0 * (clear - 1.0) { -1.0 } else { r }
        });
        Some(Issue::PlatformRoom { node: n, meets: stop.meets, at: node, room: room as f32 })
    }

    /// The stretch anchor `n`'s platform tracks run along each way from its middle (`platform_walk_from`). None where
    /// `n` is not an anchor.
    pub(crate) fn platform_walk(&self, n: u32) -> Option<[PlatformSide; 2]> {
        let (e, mid) = self.anchor_of(n)?;
        let keys = self.anchor_keys(n, e);
        self.platform_walk_from(e, mid, &keys, Self::platform_clear(self.platform_len(n)))
    }

    fn cover_from(&self, e: u32, mid: f64, half: f64, keys: Vec<u8>, sides: &[PlatformSide; 2]) -> Vec<PlatformCover> {
        let len = self.edge_len[e as usize];
        let mut out = vec![PlatformCover { piece: e, from: (mid - half).max(0.0), to: (mid + half).min(len), mid, keys, flip: false }];
        for side in sides {
            for hop in &side.hops {
                let hlen = self.edge_len[hop.piece as usize];
                if let Some((from, to)) = hop.span(hlen, half) {
                    let hmid = if hop.end == 0 { -hop.covered } else { hlen + hop.covered };
                    out.push(PlatformCover { piece: hop.piece, from, to, mid: hmid, keys: hop.keys.clone(), flip: hop.flip });
                }
            }
        }
        out
    }

    /// Build a per-piece platform cover index once for `anchors` (1 walk each) so `validate` checks overlaps in O(1)
    /// and skips anchors whose walk misses the edited scope.
    pub(super) fn platform_index(&self, anchors: &[u32]) -> PlatformIndex {
        use std::collections::HashMap;
        let mut walks = HashMap::with_capacity(anchors.len());
        let mut by_piece: HashMap<u32, Vec<(u32, f64, f64, Vec<u8>)>> = HashMap::new();
        for &n in anchors {
            let Some((e, mid)) = self.anchor_of(n).filter(|&(e, _)| self.edge_ok(e)) else { continue };
            let keys = self.anchor_keys(n, e);
            let half = self.platform_len(n) as f64 / 2.0;
            let Some(sides) = self.platform_walk_from(e, mid, &keys, Self::platform_clear(self.platform_len(n))) else { continue };
            let covers = self.cover_from(e, mid, half, keys, &sides);
            for c in &covers {
                by_piece.entry(c.piece).or_default().push((n, c.from, c.to, c.keys.clone()));
            }
            walks.insert(n, (sides, covers));
        }
        PlatformIndex { walks, by_piece }
    }

    /// Anchors whose platform walk covers or stops at a joint incident to at least one piece in `pieces` (1 Dijkstra +
    /// at most 1 walk per nearby anchor).
    pub(crate) fn anchors_touching(&self, pieces: &[u32]) -> Vec<u32> {
        if pieces.is_empty() {
            return vec![];
        }
        let set: std::collections::HashSet<u32> = pieces.iter().copied().collect();
        self.anchors_near(pieces)
            .into_iter()
            .filter(|&n| {
                let Some((e, _)) = self.anchor_of(n) else { return false };
                if set.contains(&e) {
                    return true;
                }
                self.platform_walk(n).is_some_and(|sides| self.walk_touches(&sides, &set))
            })
            .collect()
    }

    /// Anchors whose platform stands on at least one piece in `pieces` (1 Dijkstra + at most 1 walk per nearby anchor).
    pub(crate) fn anchors_covering(&self, pieces: &[u32]) -> Vec<u32> {
        if pieces.is_empty() {
            return vec![];
        }
        let set: std::collections::HashSet<u32> = pieces.iter().copied().collect();
        self.anchors_near(pieces)
            .into_iter()
            .filter(|&n| {
                let Some((e, _)) = self.anchor_of(n) else { return false };
                if set.contains(&e) {
                    return true;
                }
                let half = self.platform_len(n) as f64 / 2.0;
                self.platform_walk(n).is_some_and(|sides| sides.into_iter().flat_map(|s| s.hops).any(|h| set.contains(&h.piece) && h.covered < half))
            })
            .collect()
    }

    fn walk_touches(&self, sides: &[PlatformSide; 2], scope: &std::collections::HashSet<u32>) -> bool {
        sides.iter().any(|s| {
            s.hops.iter().any(|h| scope.contains(&h.piece))
                || s.stop.is_some_and(|st| {
                    let other = self.end_node(st.piece, st.end);
                    self.node_ok(other) && self.node_ports[other as usize].ends().iter().any(|&c| scope.contains(&(c >> 1)))
                })
        })
    }

    /// Every piece anchor `n`'s platform stands on: its stretch `[from, to]` from end a (m) and its track keys there.
    /// Empty where `n` is not an anchor.
    pub(crate) fn platform_cover(&self, n: u32) -> Vec<PlatformCover> {
        let Some((e, mid)) = self.anchor_of(n).filter(|&(e, _)| self.edge_ok(e)) else { return vec![] };
        let keys = self.anchor_keys(n, e);
        let half = self.platform_len(n) as f64 / 2.0;
        let Some(sides) = self.platform_walk_from(e, mid, &keys, Self::platform_clear(self.platform_len(n))) else { return vec![] };
        self.cover_from(e, mid, half, keys, &sides)
    }

    pub(crate) fn platform_reaches_joint(&self, e: u32, mid: f64, len: u16) -> bool {
        self.edge_ok(e) && mid.min(self.edge_len[e as usize] - mid) < Self::platform_clear(len)
    }

    fn platform_pieces(&self, n: u32) -> impl Iterator<Item = u32> {
        let home = self.home_of(n).map(|(e, _)| e);
        let walk = self.anchor_of(n).filter(|&(e, mid)| self.platform_reaches_joint(e, mid, self.platform_len(n))).and_then(|_| self.platform_walk(n));
        home.into_iter().chain(walk.into_iter().flatten().flat_map(|side| side.hops).map(|hop| hop.piece))
    }

    // Only a boundary piece can carry a platform out of the set. Switching also follows interior
    // stations and their other stops, while explicit Construct only needs the track across joints.
    pub(crate) fn platform_closure(&self, edges: &[u32], switching: Option<&[u32]>) -> (HashSet<u32>, HashSet<u32>) {
        let planned = |e: u32| self.edge_ok(e) && (!self.edge_built[e as usize] || self.edge_recs[e as usize].any_planned());
        let mut pieces: HashSet<_> = edges.iter().copied().collect();
        let mut pending: Vec<_> = pieces.iter().copied().filter(|&e| planned(e)).collect();
        let mut stops = HashSet::new();
        let mut stations = HashSet::new();
        let mut todo = switching.unwrap_or_default().to_vec();
        loop {
            while let Some(n) = todo.pop() {
                if !stops.insert(n) { continue; }
                if switching.is_some() {
                    if let Some(s) = self.station_of(n).filter(|&s| stations.insert(s)) {
                        todo.extend(self.station_nodes(s));
                    }
                }
                // A built station can still stand on blueprint track.
                for piece in self.platform_pieces(n) {
                    if planned(piece) && pieces.insert(piece) {
                        pending.push(piece);
                    }
                }
            }
            let Some(e) = pending.pop() else { break };
            if switching.is_some() {
                todo.extend(self.stops_cut_on(e).chain(self.homed_ends(e)));
            }
            let boundary = [0, 1].into_iter().any(|end| {
                self.node_ports[self.end_node(e, end) as usize].ends().iter().any(|&c| !pieces.contains(&(c >> 1)) && planned(c >> 1))
            });
            if boundary {
                todo.extend(self.platforms_on(e, Self::platform_clear(0)).into_iter().map(|p| p.node));
            }
        }
        (pieces, stops)
    }

    pub(crate) fn platform_group(&self, edges: &[u32], stations: &[u32]) -> (HashSet<u32>, HashSet<u32>) {
        let (mut pieces, mut stops) = self.platform_closure(edges, Some(stations));
        pieces.retain(|&e| self.edge_ok(e) && !self.edge_built[e as usize]);
        stops.retain(|&n| self.is_station(n) && !self.station_built(n));
        (pieces, stops)
    }

    // Lengthening, joining and older saves can leave a platform partly switched off.
    pub(crate) fn held_off(&self, edges: &[u32], stations: &[u32]) -> (HashSet<u32>, HashSet<u32>) {
        let (mut pieces, mut stops) = self.platform_group(edges, stations);
        pieces.retain(|&e| !self.edge_off[e as usize]);
        stops.retain(|&n| !self.station_off(n));
        (pieces, stops)
    }

    /// Every anchor whose platform stands on (or comes within `margin` m of) piece `e`, with its middle in `e`'s
    /// chainage (may lie off `e`), its track keys on `e`, its sorted anchor keys (`own`, index-aligned with `keys`),
    /// and whether `e` runs opposite to its anchor piece (`flip`).
    pub(crate) fn platforms_on(&self, e: u32, margin: f64) -> Vec<PlatformOn> {
        if !self.edge_ok(e) {
            return vec![];
        }
        let margin = margin.max(0.0);
        let len = self.edge_len[e as usize];
        let mut out = vec![];
        for n in self.anchors_near_within(&[e], crate::track::params::PLATFORM_MAX as f64 / 2.0 + margin) {
            let Some((pe, mid)) = self.anchor_of(n) else { continue };
            let own = self.anchor_keys(n, pe);
            if pe == e {
                out.push(PlatformOn { node: n, mid, keys: own.clone(), own, flip: false });
                continue;
            }
            let reach = self.platform_len(n) as f64 / 2.0 + margin;
            let Some(sides) = self.platform_walk_from(pe, mid, &own, reach) else { continue };
            for hop in sides.into_iter().flat_map(|s| s.hops) {
                if hop.piece == e && hop.covered < reach {
                    let mid_on_e = if hop.end == 0 { -hop.covered } else { len + hop.covered };
                    out.push(PlatformOn { node: n, mid: mid_on_e, keys: hop.keys, own, flip: hop.flip });
                    break;
                }
            }
        }
        out.sort_by(|a, b| a.mid.total_cmp(&b.mid).then(a.node.cmp(&b.node)));
        out
    }

    /// Every `(piece, PlatformOn)` whose anchor stands on one of `pieces`, running one platform walk per unique
    /// anchor (no `pieces_near` Dijkstra; for spatial box callers like `facing_island_partner`).
    pub(crate) fn platforms_in(&self, pieces: &[u32]) -> Vec<(u32, PlatformOn)> {
        let mut anchors: Vec<u32> = pieces.iter().copied().filter(|&e| self.edge_ok(e)).flat_map(|e| self.stops_cut_on(e)).collect();
        anchors.sort_unstable();
        anchors.dedup();
        let mut out = vec![];
        for n in anchors {
            let Some((pe, mid)) = self.anchor_of(n) else { continue };
            let own = self.anchor_keys(n, pe);
            out.push((pe, PlatformOn { node: n, mid, keys: own.clone(), own: own.clone(), flip: false }));
            let half = self.platform_len(n) as f64 / 2.0;
            let Some(sides) = self.platform_walk_from(pe, mid, &own, half) else { continue };
            for hop in sides.into_iter().flat_map(|s| s.hops) {
                if hop.covered < half {
                    let len = self.edge_len[hop.piece as usize];
                    let mid_on_e = if hop.end == 0 { -hop.covered } else { len + hop.covered };
                    out.push((hop.piece, PlatformOn { node: n, mid: mid_on_e, keys: hop.keys, own: own.clone(), flip: hop.flip }));
                }
            }
        }
        out
    }

    /// The anchors whose `platform_walk` can run on onto, or stop at a joint onto, one of `pieces`: those on a piece
    /// within `NEAR_REACH_M` along the track of one. An edit looks only at the stations near what it touched, so its
    /// cost does not grow with the world.
    pub(crate) fn anchors_near(&self, pieces: &[u32]) -> Vec<u32> {
        self.anchors_near_within(pieces, NEAR_REACH_M)
    }

    fn anchors_near_within(&self, pieces: &[u32], reach: f64) -> Vec<u32> {
        if pieces.is_empty() {
            return vec![];
        }
        let mut out: Vec<u32> = self.pieces_near_within(pieces, reach).into_iter().flat_map(|e| self.stops_cut_on(e)).collect();
        out.sort_unstable();
        out.dedup();
        out
    }

    /// `pieces` and every live piece reachable within `NEAR_REACH_M` along the track from their ends (`anchors_near`).
    pub(crate) fn pieces_near(&self, pieces: &[u32]) -> std::collections::HashSet<u32> {
        self.pieces_near_within(pieces, NEAR_REACH_M)
    }

    /// `pieces` and every live piece reachable within `reach` m along the track from their ends.
    pub(crate) fn pieces_near_within(&self, pieces: &[u32], reach: f64) -> std::collections::HashSet<u32> {
        use std::cmp::Reverse;
        use std::collections::{BinaryHeap, HashMap, HashSet};
        let mut seen: HashSet<u32> = pieces.iter().copied().collect();
        if seen.is_empty() {
            return seen;
        }
        let mut best: HashMap<u32, f64> = HashMap::new();
        let mut heap: BinaryHeap<Reverse<(u64, u32)>> = BinaryHeap::new();
        for &e in &seen {
            if (e as usize) >= self.edge_a.len() {
                continue;
            }
            for end in [0, 1] {
                let n = self.end_node(e, end);
                if self.node_ok(n) && best.insert(n, 0.0).is_none() {
                    heap.push(Reverse((0.0f64.to_bits(), n)));
                }
            }
        }
        while let Some(Reverse((bits, n))) = heap.pop() {
            let d = f64::from_bits(bits);
            if best.get(&n).is_some_and(|&b| d > b) {
                continue;
            }
            for &c in self.node_ports[n as usize].ends() {
                let (p, w) = (c >> 1, c & 1);
                if !self.edge_ok(p) {
                    continue;
                }
                seen.insert(p);
                let nd = d + self.edge_len[p as usize];
                if nd <= reach {
                    let m = self.end_node(p, 1 - w);
                    if self.node_ok(m) && best.get(&m).map_or(true, |&b| nd < b) {
                        best.insert(m, nd);
                        heap.push(Reverse((nd.to_bits(), m)));
                    }
                }
            }
        }
        seen
    }

    /// The stretch within `out` m of anchor `n`'s middle along its platform tracks, per piece (from end a, m): on its
    /// piece, and on each piece its platform runs on onto (`platform_walk`) from the joint it enters there, while
    /// `across` takes that joint node, each cut at its piece's ends; so a station's track split into pieces takes the
    /// stretch one piece would (T-5410). Empty where `n` is not an anchor.
    pub(crate) fn anchor_stretch(&self, n: u32, out: f64, across: &dyn Fn(u32) -> bool) -> Vec<(u32, (f64, f64))> {
        let (Some((e, mid)), Some(sides)) = (self.anchor_of(n), self.platform_walk(n)) else { return vec![] };
        let len = self.edge_len[e as usize];
        let hops = sides
            .iter()
            .flat_map(|s| s.hops.iter().take_while(|h| across(self.end_node(h.piece, h.end))))
            .filter_map(|h| Some((h.piece, h.span(self.edge_len[h.piece as usize], out)?)));
        std::iter::once((e, ((mid - out).max(0.0), (mid + out).min(len)))).chain(hops).collect()
    }

    /// Whether a platform covering all of `cur_e`'s tracks continues across `end_node(cur_e, which)` onto a peer piece
    /// (`anchor_continues_across`, R41/R42).
    pub(crate) fn platform_continues_across(&self, cur_e: u32, which: u32) -> Option<u32> {
        if !self.edge_ok(cur_e) {
            return None;
        }
        let keys: Vec<u8> = self.edge_recs[cur_e as usize].recs().iter().map(|r| r.key).collect();
        self.anchor_continues_across(cur_e, which, &keys).ok().map(|(next_e, _, _)| next_e)
    }

    /// `anchor_continues_across` for a platform covering all of `cur_e`'s tracks: what stops it at
    /// `end_node(cur_e, which)`, None where it runs on.
    #[cfg(test)]
    pub(crate) fn platform_stop_reason(&self, cur_e: u32, which: u32) -> Option<Meets> {
        let keys: Vec<u8> = self.edge_recs[cur_e as usize].recs().iter().map(|r| r.key).collect();
        self.anchor_continues_across(cur_e, which, &keys).err()
    }

    /// Whether all of a platform's tracks (`cur_keys`) on `cur_e` continue 1-to-1 in line across `end_node(cur_e, which)`
    /// onto one peer piece of the same kind and building state, with no turnout, crossover or flat crossing on them; if
    /// not, what stops them. At a plain joint between pieces of different track counts that is the count, whichever
    /// check failed first (a double's outer track running on into a single is also out of line): it is what the player sees.
    fn anchor_continues_across(&self, cur_e: u32, which: u32, cur_keys: &[u8]) -> Result<(u32, u32, Vec<u8>), Meets> {
        self.continues_across(cur_e, which, cur_keys).map_err(|m| {
            let p = &self.node_ports[self.end_node(cur_e, which) as usize];
            let count = |c: &u32| self.edge_tracks[(c >> 1) as usize] != self.edge_tracks[cur_e as usize];
            if m != Meets::Station && p.n == 2 && p.ends().iter().any(count) { Meets::Count } else { m }
        })
    }

    fn continues_across(&self, cur_e: u32, which: u32, cur_keys: &[u8]) -> Result<(u32, u32, Vec<u8>), Meets> {
        let other = self.end_node(cur_e, which);
        if self.platform_len(other) > 0 {
            return Err(Meets::Station);
        }
        let ports = self.node_ports[other as usize].n;
        if ports < 2 {
            return Err(Meets::End);
        }
        let turnout = if ports > 2 { Meets::Junction } else { Meets::Joint };
        let cur_recs = &self.edge_recs[cur_e as usize];
        let mut target: Option<(u32, usize)> = None;
        let mut next_keys: Vec<u8> = Vec::with_capacity(cur_keys.len());
        for &key in cur_keys {
            let slot = cur_recs.slot_of(key).ok_or(Meets::Joint)? as usize;
            let (peer_e, peer_w, peer_slot) = self.track_step(cur_e, which as usize, slot, Through::OneToOne).ok_or(turnout)?;
            if let Some(t) = target {
                if t != (peer_e, peer_w) {
                    return Err(Meets::Junction);
                }
            } else {
                if self.edge_kind[peer_e as usize] != self.edge_kind[cur_e as usize] {
                    return Err(Meets::Kind);
                }
                if self.edge_built[peer_e as usize] != self.edge_built[cur_e as usize] {
                    return Err(Meets::Built);
                }
                target = Some((peer_e, peer_w));
            }
            let peer_rec = self.edge_recs[peer_e as usize].recs().get(peer_slot).ok_or(Meets::Joint)?;
            let sign = f64::from(2 * i8::from(which as usize != peer_w) - 1);
            if (self.track_own(cur_e, key) - sign * self.track_own(peer_e, peer_rec.key)).abs() >= 0.05 {
                return Err(Meets::Shift);
            }
            if peer_rec.planned != cur_recs.recs()[slot].planned {
                return Err(Meets::Built);
            }
            next_keys.push(peer_rec.key);
        }
        let (next_e, next_w) = target.ok_or(Meets::Joint)?;
        if ports > 2 && !self.node_flying[other as usize] {
            let p = &self.node_ports[other as usize];
            let my_port = p.find(cur_e, which).ok_or(Meets::Junction)? as u8;
            let nt = self.node_compiled(other);
            let mut mine: Vec<(f64, f64)> = Vec::with_capacity(cur_keys.len());
            let mut others: Vec<(f64, f64)> = Vec::new();
            for &(a, b) in &nt.moves {
                let (x, y) = (&nt.ends[a as usize], &nt.ends[b as usize]);
                let mv = if p.side[x.port as usize] == 0 { (x.pos as f64, y.pos as f64) } else { (y.pos as f64, x.pos as f64) };
                let is_mine = (x.port == my_port && cur_keys.contains(&self.track(x.track).key)) || (y.port == my_port && cur_keys.contains(&self.track(y.track).key));
                if is_mine {
                    mine.push(mv);
                } else {
                    others.push(mv);
                }
            }
            for &m in &mine {
                if others.iter().any(|&o| (m.0 - o.0) * (m.1 - o.1) < 0.0) {
                    return Err(Meets::Junction);
                }
            }
        }
        Ok((next_e, next_w as u32, next_keys))
    }
}

/// Per-piece platform covers for a set of anchors, built once per `validate` call (`Network::platform_index`).
pub(super) struct PlatformIndex {
    walks: std::collections::HashMap<u32, ([PlatformSide; 2], Vec<PlatformCover>)>,
    by_piece: std::collections::HashMap<u32, Vec<(u32, f64, f64, Vec<u8>)>>,
}

impl PlatformIndex {
    pub(super) fn on_piece(&self, piece: u32) -> &[(u32, f64, f64, Vec<u8>)] {
        self.by_piece.get(&piece).map_or(&[], Vec::as_slice)
    }

    pub(super) fn touches(&self, net: &Network, n: u32, scope: &std::collections::HashSet<u32>) -> bool {
        if net.anchor_of(n).is_some_and(|(e, _)| scope.contains(&e)) {
            return true;
        }
        self.walks.get(&n).is_some_and(|(sides, _)| net.walk_touches(sides, scope))
    }
}

/// Distance along track within which an anchor's platform can reach an edited piece (`Network::pieces_near`): half the
/// longest platform plus 200 m (another station's reach or a loop's run-out).
const NEAR_REACH_M: f64 = crate::track::params::PLATFORM_MAX as f64 / 2.0 + 200.0;

/// A piece an anchor's platform stands on (`Network::platform_cover`): chainage `[from, to]` from end a, m, its
/// middle in that piece's chainage (may lie off the piece), its track keys on that piece, and whether the piece runs
/// opposite to the anchor piece (`flip`).
pub(crate) struct PlatformCover {
    pub piece: u32,
    pub from: f64,
    pub to: f64,
    pub mid: f64,
    pub keys: Vec<u8>,
    pub flip: bool,
}

/// An anchor whose platform stands on (or within `margin` of) a piece (`Network::platforms_on`): its stop node,
/// its middle in that piece's chainage (may lie off the piece), its track keys on that piece, its sorted anchor keys
/// (`own`, index-aligned with `keys`), and whether the piece runs opposite to the anchor piece (`flip`).
pub(crate) struct PlatformOn {
    pub node: u32,
    pub mid: f64,
    pub keys: Vec<u8>,
    pub own: Vec<u8>,
    pub flip: bool,
}

impl PlatformOn {
    /// Whether `slot` on `edge` (the piece this `PlatformOn` stands on) carries one of this platform's tracks.
    pub(crate) fn has_slot(&self, net: &Network, edge: u32, slot: usize) -> bool {
        net.edge_recs[edge as usize].recs().get(slot).is_some_and(|r| self.keys.contains(&r.key))
    }

    /// Whether `slots` (inclusive range, or any track when `None`) hits any track of this platform on `edge`.
    pub(crate) fn hits_slots(&self, net: &Network, edge: u32, slots: Option<[usize; 2]>) -> bool {
        match slots {
            Some([s0, s1]) => (s0.min(s1)..=s0.max(s1)).any(|sl| self.has_slot(net, edge, sl)),
            None => true,
        }
    }

    /// Track key on this piece matching `anchor_key` on the anchor piece.
    pub(crate) fn key_on(&self, anchor_key: u8) -> Option<u8> {
        self.own.iter().position(|&k| k == anchor_key).and_then(|i| self.keys.get(i).copied())
    }
}

/// One way of an anchor's platform walk (`Network::platform_walk`).
pub(crate) struct PlatformSide {
    pub hops: Vec<PlatformHop>,
    pub stop: Option<PlatformStop>,
}

/// A piece the platform runs on onto: entered at its end `end`, `covered` m from the anchor's middle, whether its
/// orientation is flipped relative to the anchor piece (`flip`), on tracks `keys`.
pub(crate) struct PlatformHop {
    pub piece: u32,
    pub end: u32,
    pub covered: f64,
    pub flip: bool,
    pub keys: Vec<u8>,
}

impl PlatformHop {
    /// The stretch of this piece (`len` m long) lying within `out` m of the anchor's middle, from end a, m; None where
    /// none does.
    pub(crate) fn span(&self, len: f64, out: f64) -> Option<(f64, f64)> {
        let left = out - self.covered;
        (left > 0.0).then(|| if self.end == 0 { (0.0, left.min(len)) } else { ((len - left).max(0.0), len) })
    }
}

/// The joint the platform stops at too near: piece `piece`'s end `end`, `covered` m from the anchor's middle, and what
/// stops it there (T-6067).
#[derive(Clone, Copy)]
pub(crate) struct PlatformStop {
    pub piece: u32,
    pub end: u32,
    pub covered: f64,
    pub meets: Meets,
}

#[cfg(test)]
mod tests {
    use crate::track::net::{StationData, StationId};
    use crate::track::save::{decode_read, encode};
    use crate::track::tests::{edge, node, station, world};
    use crate::track::world::Op;

    /// T-4043: station ids apart from node ids. Two stations whose ids are not their nodes'; one joins the other (as
    /// Join to station will), so one station holds two stop nodes: a field set through one is the other's, both are
    /// one complex, the save gives them back as one station with every field, undo puts each id back and the bytes as
    /// they were, and removing one stop node keeps the station.
    #[test]
    fn a_station_with_two_stop_nodes_saves_undoes_and_keeps_its_id() {
        let mut w = world();
        let n: Vec<u32> = (0..4).map(|k| node(&mut w, k as f64 * 1000.0, 0.0, 0)).collect();
        for k in 0..3 {
            edge(&mut w, n[k], n[k + 1], &[], 0).unwrap();
        }
        let (b, c) = (n[1], n[2]);
        station(&mut w, c, 200);
        station(&mut w, b, 200);
        let (sb, sc) = (w.net.station_of(b).unwrap(), w.net.station_of(c).unwrap());
        assert_eq!((sb, sc), (StationId(1), StationId(0)), "ids in the order placed, not the nodes'");
        assert_eq!((w.net.station_nodes(sb), w.net.station_nodes(sc)), (&[b][..], &[c][..]));
        let before = encode(&w.net);
        let complex = |w: &crate::track::world::TrackWorld| {
            let cx = w.net.complexes(|_| true);
            let of = |m: u32| cx.of[cx.stations.binary_search(&m).unwrap()];
            of(b) == of(c)
        };
        assert!(!complex(&w), "1 km apart: two complexes");

        // c joins b's station
        let d = w.net.station_data(c).unwrap();
        assert_eq!(d.id, None, "a read names no id, so a copy is a station of its own");
        w.apply(Op::Station { node: c, data: Some(StationData { id: Some(sb), ..d }) }).unwrap();
        assert_eq!((w.net.station_of(b), w.net.station_of(c)), (Some(sb), Some(sb)));
        assert_eq!(w.net.station_nodes(sb), &[b, c]);
        assert!(w.net.station_nodes(sc).is_empty(), "c's own station is freed");
        assert!(complex(&w) && w.net.complex_of(b).contains(&c), "one station: one complex");
        let d = w.net.station_data(b).unwrap();
        w.apply(Op::Station { node: b, data: Some(StationData { fare: 3 << 8 | 2, own: "Own".into(), ..d }) }).unwrap();
        assert_eq!((w.net.station_fare(c), w.net.station_own(c)), (3 << 8 | 2, "Own"), "a field set through b is c's");
        assert_eq!(w.net.station_name(b), w.net.station_name(c));

        // saved and loaded: one station, every field as it was
        let bytes = encode(&w.net);
        assert!(bytes.windows(4).any(|x| x == b"LSJ1"));
        assert!(!before.windows(4).any(|x| x == b"LSJ1"), "one stop node each: no block");
        let (back, unread) = decode_read(&bytes).unwrap();
        assert_eq!(unread, 0);
        assert_eq!(back.station_of(b), back.station_of(c));
        assert_eq!(back.station_nodes(back.station_of(b).unwrap()), &[b, c]);
        for m in [b, c] {
            assert_eq!(back.station_data(m), w.net.station_data(m), "node {m}");
        }
        assert_eq!(encode(&back), bytes);

        // undo puts each id back, and the bytes
        w.undo().unwrap().unwrap();
        w.undo().unwrap().unwrap();
        assert_eq!((w.net.station_of(b), w.net.station_of(c)), (Some(sb), Some(sc)));
        assert_eq!((w.net.station_nodes(sb), w.net.station_nodes(sc)), (&[b][..], &[c][..]));
        assert!(!complex(&w));
        assert_eq!(encode(&w.net), before);
        w.redo().unwrap().unwrap();
        assert_eq!(w.net.station_nodes(sb), &[b, c], "redo joins it again");

        // removing one stop node keeps the station; its undo joins it again
        w.apply(Op::Station { node: c, data: None }).unwrap();
        assert_eq!((w.net.station_of(b), w.net.station_of(c)), (Some(sb), None));
        assert_eq!(w.net.station_nodes(sb), &[b]);
        w.undo().unwrap().unwrap();
        assert_eq!(w.net.station_nodes(sb), &[b, c]);
        // and removing both frees it
        w.apply(Op::Batch(vec![Op::Station { node: b, data: None }, Op::Station { node: c, data: None }])).unwrap();
        assert!(w.net.station_nodes(sb).is_empty() && w.net.station_of(b).is_none());
    }

    /// A world with stations at b and c 1 km apart, c joined to b's station.
    fn joined() -> (crate::track::world::TrackWorld, u32, u32, StationId) {
        let mut w = world();
        let n: Vec<u32> = (0..4).map(|k| node(&mut w, k as f64 * 1000.0, 0.0, 0)).collect();
        for k in 0..3 {
            edge(&mut w, n[k], n[k + 1], &[], 0).unwrap();
        }
        let (b, c) = (n[1], n[2]);
        station(&mut w, b, 200);
        station(&mut w, c, 200);
        let s = w.net.station_of(b).unwrap();
        let d = w.net.station_data(c).unwrap();
        w.apply(Op::Station { node: c, data: Some(StationData { id: Some(s), ..d }) }).unwrap();
        assert_eq!(w.net.station_nodes(s), &[b, c]);
        (w, b, c, s)
    }

    /// T-4043 review: a frame conversion keeps a station's two stop nodes one station.
    #[test]
    fn a_frame_conversion_keeps_a_joined_station() {
        let (w, b, c, _) = joined();
        let bytes = crate::track::save::convert_frame(&encode(&w.net), crate::track::frame::FrameKind::Merc).unwrap();
        assert!(bytes.windows(4).any(|x| x == b"LSJ1"));
        let (back, unread) = decode_read(&bytes).unwrap();
        assert_eq!(unread, 0);
        let s = back.station_of(b).unwrap();
        assert_eq!(back.station_of(c), Some(s));
        assert_eq!(back.station_nodes(s), &[b, c]);
    }

    /// T-4043 review: a station set with no platform is no station, so its node keeps no record: it leaves a shared
    /// station (which stays), and its own is freed, so a node used again later joins nothing.
    #[test]
    fn a_station_set_with_no_platform_leaves_no_record() {
        let (mut w, b, c, s) = joined();
        let d = w.net.station_data(c).unwrap();
        w.net.set_station(c, Some(StationData { platform: 0, ..d.clone() })).unwrap();
        assert_eq!((w.net.station_of(c), w.net.station_nodes(s)), (None, &[b][..]));
        let d = w.net.station_data(b).unwrap();
        w.net.set_station(b, Some(StationData { platform: 0, ..d })).unwrap();
        assert!(w.net.station_of(b).is_none() && w.net.station_nodes(s).is_empty(), "freed");
    }

    /// T-4043 review: constructing a station through one stop node tells the bus lines near every stop node of it.
    #[test]
    fn a_change_through_one_stop_node_touches_every_stop_nodes_place() {
        let (mut w, b, c, _) = joined();
        w.net.take_touch();
        let d = w.net.station_data(b).unwrap();
        w.net.set_station(b, Some(StationData { built: false, ..d })).unwrap();
        let places = w.net.take_touch().station_places;
        for m in [b, c] {
            let p = [w.net.node_x[m as usize], w.net.node_y[m as usize]];
            assert!(places.iter().any(|x| x.0 == p && x.1), "node {m}: {places:?}");
        }
    }

    /// T-4517 review: a stop node's platforms are counted by track whatever order they come in (an extra naming the
    /// track an earlier one did is that track once).
    #[test]
    fn platforms_naming_a_track_twice_count_it_once() {
        use crate::track::net::{PlatformAt, PlatformsAt, Where};
        let mut w = world();
        let n: Vec<u32> = (0..3).map(|k| node(&mut w, k as f64 * 1000.0, 0.0, 0)).collect();
        let e0 = edge(&mut w, n[0], n[1], &[], 0).unwrap();
        edge(&mut w, n[1], n[2], &[], 0).unwrap();
        station(&mut w, n[1], 200);
        let d = w.net.station_data(n[1]).unwrap();
        let at = PlatformsAt(vec![
            PlatformAt::On { piece: e0, key: 0, along: Where::End(1), face: 0 },
            PlatformAt::On { piece: e0, key: 1, along: Where::End(1), face: 0 },
            PlatformAt::On { piece: e0, key: 0, along: Where::End(1), face: 0 },
        ]);
        w.net.set_station(n[1], Some(StationData { at, ..d })).unwrap();
        assert_eq!(w.net.node_platforms(n[1]).count(), 3);
        assert_eq!(w.net.platform_tracks_now(n[1]), 2);
    }
}
