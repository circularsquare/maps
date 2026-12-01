//! Stations and their platforms as records (T-3959, stage 4a1), the one-track queries, set_station, check_station and
//! platform_reach. T-4043: a station has its own id (`StationId`) and its stop nodes (`node_station`); `StationData`,
//! `station_data` and `set_station` keep the node-keyed shape every caller (edits, undo, the save, the app) uses: a
//! read by node is the station at that stop node, and a platform's id stays its stop node's.

use super::*;
use crate::track::compile::{TrackId, WAY_AB, WAY_BA};

impl Network {
    /// T-4941: preserve each surviving track's platform face (laid sides, edge uses, planned sides) when an anchor's
    /// axis platforms are re-laid (`anchor_followed`, `station_one_op`).
    pub(crate) fn keep_faces(was: &PlatformsAt, axis: &mut [Option<PlatformAt>; 2]) {
        for (k, slot) in axis.iter_mut().enumerate() {
            let Some(PlatformAt::On { piece, key, face, .. }) = slot else { continue };
            if *face != 0 {
                continue;
            }
            let old = match was.axis[k] {
                Some(PlatformAt::On { piece: op, key: ok, face: of, .. }) if op == *piece && ok == *key && of != 0 => Some(of),
                _ => was.all().find_map(|a| match *a {
                    PlatformAt::On { piece: op, key: ok, face: of, .. } if op == *piece && ok == *key && of != 0 => Some(of),
                    _ => None,
                }),
            };
            if let Some(of) = old {
                *face = of;
            } else if !was.all().any(|a| matches!(*a, PlatformAt::On { piece: op, key: ok, .. } if op == *piece && ok == *key)) {
                if let Some(PlatformAt::On { face: wf, .. }) = was.axis[k] {
                    if face_blueprint(wf) {
                        *face = wf;
                    }
                }
            }
        }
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
            self.stations[i] = None;
            self.station_free.push(s.0);
        }
        rest
    }
    /// Stop node `n`'s platforms with their ids: along its axis, against it, then the rest (T-4517).
    pub fn node_platforms(&self, n: u32) -> impl Iterator<Item = (PlatformId, &Platform)> {
        self.node_platforms.get(n as usize).map_or(&[][..], |v| v.as_slice()).iter().filter_map(|&p| Some((PlatformId(p), self.platforms.get(p as usize)?.as_ref()?)))
    }
    /// Platform `p`.
    pub fn platform(&self, p: PlatformId) -> Option<&Platform> {
        self.platforms.get(p.0 as usize).and_then(|x| x.as_ref())
    }
    /// Stop node `n`'s two platforms the node's axis names: along it, then against it, None where it has none there.
    pub fn station_platforms(&self, n: u32) -> [Option<&Platform>; 2] {
        let by = |w| self.node_platforms(n).map(|x| x.1).find(|p| p.way == w);
        [by(PlatformWay::Along), by(PlatformWay::Against)]
    }
    /// `station_platforms`' ids.
    pub fn axis_platform_ids(&self, n: u32) -> [Option<PlatformId>; 2] {
        let by = |w| self.node_platforms(n).find(|x| x.1.way == w).map(|x| x.0);
        [by(PlatformWay::Along), by(PlatformWay::Against)]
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
    /// `StationData::one`, from its platforms: 0 on both tracks (or none), 1 only along its node's axis, 2 only
    /// against it.
    pub fn station_one(&self, n: u32) -> u8 {
        match self.station_platforms(n) {
            [Some(_), None] => 1,
            [None, Some(_)] => 2,
            _ => 0,
        }
    }
    /// `station_one`, ignoring platforms still in the blueprint (`face_blueprint`, T-5066).
    pub fn station_one_built(&self, n: u32) -> u8 {
        let built = |p: Option<&Platform>| p.is_some_and(|p| !matches!(p.at, Some(PlatformAt::On { face, .. }) if face_blueprint(face)));
        match self.station_platforms(n).map(built) {
            [true, false] => 1,
            [false, true] => 2,
            _ => 0,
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
    /// carries the other way).
    pub(crate) fn flip_one(&mut self, n: u32) {
        let ids = self.node_platforms[n as usize].clone();
        for p in ids {
            if let Some(x) = self.platforms[p as usize].as_mut() {
                x.way = match x.way {
                    PlatformWay::Along => PlatformWay::Against,
                    PlatformWay::Against => PlatformWay::Along,
                    w => w,
                };
            }
        }
        let platforms = &self.platforms;
        self.node_platforms[n as usize].sort_by_key(|&p| platforms[p as usize].as_ref().map(|x| x.way));
    }

    pub fn station_data(&self, n: u32) -> Option<StationData> {
        let platform = if self.node_ok(n) { self.platform_len(n) } else { 0 };
        let s = self.station(n).filter(|_| platform > 0)?;
        Some(StationData { platform, name: s.name.clone(), named: s.named, built: s.built, off: s.off, upgrades: s.upgrades, berth: s.berth, day: s.day, one: self.station_one(n), fare: s.fare, own: s.own.clone(), road: s.road, at: self.platforms_at(n), id: None })
    }
    /// Where stop node `n`'s platforms lie, as `set_station` takes them.
    fn platforms_at(&self, n: u32) -> PlatformsAt {
        PlatformsAt { axis: self.station_platforms(n).map(|p| p.and_then(|p| p.at)), extra: self.node_platforms(n).filter(|x| x.1.way == PlatformWay::Extra).filter_map(|x| x.1.at).collect() }
    }
    /// Tracks at a station (2 if any of its edges is double); an anchor's, its piece's.
    pub fn node_tracks(&self, n: u32) -> u8 {
        if let Some((e, _)) = self.anchor_of(n) {
            return self.edge_tracks.get(e as usize).copied().unwrap_or(1);
        }
        let p = &self.node_ports[n as usize];
        p.ends().iter().map(|&c| self.edge_tracks[(c >> 1) as usize]).max().unwrap_or(2)
    }
    /// Tracks a station's platforms are on, for its price: 1 for a one-track station (T-3332); where its platforms
    /// name their tracks (T-4035), one each. T-4520: an anchor on a piece with a track still in the blueprint, as
    /// Construct will lay its platforms (`anchor_follow_ops`), so the blueprint total holds what Construct charges.
    pub fn station_tracks(&self, n: u32) -> u8 {
        if let Some((e, mid)) = self.anchor_of(n).filter(|a| self.edge_planned(a.0)) {
            let at = self.platforms_at(n);
            let at = self.anchor_followed(e, mid, self.station_one(n), &at, true).unwrap_or(at);
            let mut keys: Vec<u8> = vec![];
            for a in at.all() {
                if let PlatformAt::On { key, .. } = a {
                    if !keys.contains(key) {
                        keys.push(*key);
                    }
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
            let mut keys: Vec<Option<PlatformAt>> = vec![];
            for p in self.node_platforms(n).map(|x| x.1).filter(|p| {
                !p.at.is_some_and(|a| self.on_planned(a) || (skip_blueprint && matches!(a, PlatformAt::On { face, .. } if face_blueprint(face))))
            }) {
                let k = p.at.map(|a| match a { PlatformAt::On { piece, key, .. } => PlatformAt::On { piece, key, mid: 0.0, face: 0 }, s => s });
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
        self.node_platforms(n).any(|(_, p)| matches!(p.at, Some(PlatformAt::On { face, .. }) if face_blueprint(face)))
    }

    /// Station `n`'s platforms name their tracks (`PlatformAt`), not the node's axis.
    pub fn by_track(&self, n: u32) -> bool {
        self.node_platforms(n).any(|x| x.1.at.is_some())
    }
    /// T-4035: station `n` is an anchor (a station off the track: no ports, its platforms on a piece's tracks): that
    /// piece and the platforms' middle there, m.
    pub fn anchor_of(&self, n: u32) -> Option<(u32, f64)> {
        if self.node_ports.get(n as usize).map_or(true, |p| p.n != 0) {
            return None;
        }
        self.node_platforms(n).find_map(|x| match x.1.at {
            Some(PlatformAt::On { piece, mid, .. }) => Some((piece, mid)),
            _ => None,
        })
    }
    /// T-4037: where an anchor's platforms go on piece `e`, their middle at `mid`, for `one` (`StationData::one`):
    /// platform 0 carries trains along the node's axis, 1 against it (`set_station`), as at a node station: each on
    /// the outer track trains run that way on (slots run from the left looking from a to b), on single track both on
    /// its one track (a passing place, its loop drawn); a one-track station's only the one its way names. None each
    /// where `e` is not live. T-4520: on the tracks trains run on, so none on a track still in the blueprint, which gets
    /// its platform once built (`anchor_follow_ops`) unless the station tool put one there (T-4849, `template_at`).
    pub fn anchor_at(&self, e: u32, mid: f64, one: u8) -> [Option<PlatformAt>; 2] {
        self.anchor_laid(e, mid, one, false)
    }
    /// T-4037, T-4517: where anchor stands on piece `e` (middle `mid`, platforms `at` for `one`) its platforms go when the piece is
    /// laid again, or None where they stay. The two the axis names go where its way puts them on the tracks there now
    /// (`anchor_laid`) when one's track is gone, no longer runs its trains' way, or both are on one built track where
    /// trains have more (`planned` counts the tracks still in the blueprint as built for that, as Construct will leave
    /// them). T-4849: a platform on a track in the blueprint stays there, and none is laid onto one. A platform past the
    /// two goes with its track: one whose track is gone is dropped, and so is one on a track the two now take. (`TrackWorld::anchor_follow_ops` makes the edit; `station_tracks` prices what Construct leaves.)
    pub(crate) fn anchor_followed(&self, e: u32, mid: f64, one: u8, at: &PlatformsAt, planned: bool) -> Option<PlatformsAt> {
        if !self.edge_ok(e) {
            return None;
        }
        let recs = self.edge_recs[e as usize].recs();
        let usable = |i: usize| planned || !recs[i].planned;
        let at_i = |key: u8| recs.iter().position(|r| r.key == key);
        let ways = self.slot_ways(e);
        let s = mid.clamp(0.0, self.edge_len[e as usize]);
        let along = one_for_travel(geom::pos_at(self.edge_pieces(e), s).2);
        // platform k serves trains along the node's axis (0) or against it (`anchor_laid`): one way of the piece
        let need = |k: usize| Self::platform_way(along, k);
        let keys: Vec<(usize, u8)> = at.axis.iter().enumerate().filter_map(|(k, a)| match a { Some(PlatformAt::On { key, .. }) => Some((k, *key)), _ => None }).collect();
        // a platform whose track is gone, a one-track station's whose track no longer runs the way its trains go (a
        // held track given its own way at Construct), both on one built track where trains have more
        let gone = |key: u8| at_i(key).is_none();
        let off = keys.iter().any(|&(k, key)| at_i(key).map_or(true, |i| one != 0 && ways.get(i).map_or(true, |&w| (w & need(k)) == 0)));
        let usable_n = (0..recs.len()).filter(|&i| usable(i)).count();
        let doubled = usable_n > 1 && keys.len() == 2 && keys[0].1 == keys[1].1 && at_i(keys[0].1).is_some_and(usable);
        let live = |a: &PlatformAt| matches!(a, PlatformAt::On { key, .. } if at_i(*key).is_some());
        if !(off || doubled || !at.extra.iter().all(live)) {
            return None;
        }
        let was = at;
        let mut at = was.clone();
        if doubled || (off && usable_n <= 2) {
            at.axis = self.anchor_laid(e, mid, one, planned);
            Self::keep_faces(was, &mut at.axis);
        } else if off {
            // T-4770 (T-4758 b7): on three tracks or more the two are never laid again on the running side's outer
            // tracks: one whose track is gone goes alone, a live extra taking its place, else the other stays as a
            // one-track station (`anchor_follow_ops`); a one-track station's track running the other way keeps it
            // (its way changes with the track's, `way_station_ops`)
            for &(k, _) in keys.iter().filter(|x| gone(x.1)) {
                let taken: Vec<u8> = at.axis.iter().flatten().filter_map(|a| match a { PlatformAt::On { key, .. } if !gone(*key) => Some(*key), _ => None }).collect();
                let pick = at.extra.iter().position(|a| live(a) && !matches!(a, PlatformAt::On { key, .. } if taken.contains(key)));
                at.axis[k] = pick.map(|i| at.extra.remove(i));
            }
            if at.axis.iter().all(|a| a.is_none()) {
                at.axis = self.anchor_laid(e, mid, one, planned);
                Self::keep_faces(was, &mut at.axis);
            }
        }
        // (the two may now stand on a track an extra does, and an extra does not repeat a track)
        let mut taken: Vec<u8> = at.axis.iter().flatten().filter_map(|a| match a { PlatformAt::On { key, .. } => Some(*key), _ => None }).collect();
        at.extra.retain(|a| match a {
            PlatformAt::On { key, .. } if live(a) && !taken.contains(key) => {
                taken.push(*key);
                true
            }
            _ => false,
        });
        (at != *was).then_some(at)
    }
    /// `anchor_at`, with `planned` over every track of `e` as Construct leaves them (those still in the blueprint too).
    pub fn anchor_laid(&self, e: u32, mid: f64, one: u8, planned: bool) -> [Option<PlatformAt>; 2] {
        if !self.edge_ok(e) {
            return [None; 2];
        }
        let th = geom::pos_at(self.edge_pieces(e), mid.clamp(0.0, self.edge_len[e as usize])).2;
        self.anchor_laid_on(&self.edge_recs[e as usize], th, e, mid, one, planned)
    }
    /// `anchor_laid` for a piece's tracks `tracks` that run at heading `th` where the platforms' middle is (the
    /// old-save converter lays them on a piece not yet recorded). On a piece with ways of its own (T-4038) the running
    /// side's track may run the other way, so a platform goes on the track running its way nearest the running side's
    /// (the running side's own where it does), and on the running side's where no track runs that way.
    pub fn anchor_laid_on(&self, tracks: &super::super::tracks::Tracks, th: f64, e: u32, mid: f64, one: u8, planned: bool) -> [Option<PlatformAt>; 2] {
        let mut at = [None; 2];
        let recs: Vec<&super::super::tracks::TrackRec> = tracks.recs().iter().filter(|r| planned || !r.planned).collect();
        let n = recs.len();
        if n == 0 {
            return at;
        }
        let ab = if self.right_hand { n - 1 } else { 0 };
        let along = one_for_travel(th);
        let slots = if along == 1 { [ab, n - 1 - ab] } else { [n - 1 - ab, ab] };
        // the ways as the tracks run now: a track held until Construct runs both (`Tracks::holds`), one taking its way
        // from what it connects to by that (T-4775)
        let ways = self.run_ways_of(e, tracks);
        let runs = |r: &super::super::tracks::TrackRec| {
            let s = tracks.slot_of(r.key).map_or(0, usize::from);
            if !planned && tracks.holds(s) { WAY_AB | WAY_BA } else { ways[s] }
        };
        for (k, &d) in slots.iter().enumerate() {
            if one == 0 || one as usize == k + 1 {
                // platform k carries trains along the node's axis (0) or against it
                let need = Self::platform_way(along, k);
                let i = (0..n).filter(|&j| runs(recs[j]) & need != 0).min_by_key(|&j| (j.abs_diff(d), j)).unwrap_or(d);
                at[k] = Some(PlatformAt::On { piece: e, key: recs[i].key, mid, face: 0 });
            }
        }
        at
    }
    /// T-4037: the anchors on piece `e` by their records, not the compiled cuts (which an edit's batch has not derived
    /// yet), in chainage order: (node, middle).
    pub fn anchors_by_record(&self, e: u32) -> Vec<(u32, f64)> {
        let mut v: Vec<(u32, f64)> = self
            .platforms
            .iter()
            .filter_map(|p| {
                let p = p.as_ref()?;
                match p.at {
                    Some(PlatformAt::On { piece, mid, .. }) if piece == e && self.node_ports.get(p.node as usize).is_some_and(|x| x.n == 0) => Some((p.node, mid)),
                    _ => None,
                }
            })
            .collect();
        v.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
        v.dedup_by_key(|a| a.0);
        v
    }
    /// The slot of track `t` across node `n`, from the left looking along the node's axis (T-4035, `PlatformAt::Slot`);
    /// for an anchor, its slot on its piece. None where `t` has no end at `n`.
    pub fn axis_slot(&self, n: u32, t: TrackId) -> Option<u8> {
        let tr = self.track(t);
        let e = tr.piece;
        let recs = self.edge_recs.get(e as usize)?;
        let slot = recs.slot_of(tr.key)?;
        if self.anchor_of(n).is_some_and(|a| a.0 == e) {
            return Some(slot);
        }
        let p = &self.node_ports[n as usize];
        let k = (0..p.n as usize).find(|&k| p.end[k] >> 1 == e)?;
        // a piece leaving along the axis from its end a, or arriving along it at its end b, has its slots as they are
        let as_is = (p.side[k] == 1) == (p.end[k] & 1 == 0);
        Some(if as_is { slot } else { recs.recs().len() as u8 - 1 - slot })
    }
    /// The platform of station `n` (its id) whose track is `t`, where its platforms name their tracks.
    pub(crate) fn platform_on(&self, n: u32, t: TrackId) -> Option<PlatformId> {
        self.platform_on_as(n, t, false)
    }
    /// `platform_on`, with `built_only` ignoring platforms still in the blueprint (`face_blueprint`, T-5066).
    pub(crate) fn platform_on_as(&self, n: u32, t: TrackId, built_only: bool) -> Option<PlatformId> {
        let tr = self.track(t);
        let at = self.axis_slot(n, t);
        self.node_platforms(n).find(|x| {
            !(built_only && matches!(x.1.at, Some(PlatformAt::On { face, .. }) if face_blueprint(face)))
                && match x.1.at {
                    Some(PlatformAt::Slot(s)) => at == Some(s),
                    Some(PlatformAt::On { piece, key, .. }) => piece == tr.piece && key == tr.key,
                    None => false,
                }
        }).map(|x| x.0)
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
        if let Some((e, mid)) = self.anchor_of(n).filter(|a| self.edge_ok(a.0)) {
            let th = geom::pos_at(self.edge_pieces(e), mid.clamp(0.0, self.edge_len[e as usize])).2;
            for t in self.piece_tracks(e) {
                for (dir, _) in [(0u8, WAY_AB), (1, WAY_BA)].into_iter().filter(|x| self.track(t).way & x.1 != 0) {
                    if let Some(sp) = self.stop_point_as(n, dir, t, true) {
                        add(sp.platform, one_for_travel(th + dir as f64 * std::f64::consts::PI));
                    }
                }
            }
            return out;
        }
        let p = &self.node_ports[n as usize];
        let h = self.node_heading[n as usize];
        for k in 0..p.n as usize {
            let c = p.end[k];
            // trains arrive on the tracks running toward the piece's end at the node; from side 0 along its heading
            let inn = if c & 1 == 0 { WAY_BA } else { WAY_AB };
            let w = if p.n == 1 { 3 } else { one_for_travel(if p.side[k] == 0 { h } else { h + std::f64::consts::PI }) };
            for t in self.piece_tracks(c >> 1).filter(|&t| self.track(t).way & inn != 0) {
                if let Some(sp) = self.stop_point_as(n, p.side[k], t, true) {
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
                let i = match net.platform(sp.platform).map(|p| p.way) {
                    Some(PlatformWay::Along) => 0,
                    Some(PlatformWay::Against) => 1,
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
    /// T-3332: a station with its platform on one track only (`StationData::one`, ignoring blueprint platforms).
    pub fn one_track(&self, n: u32) -> bool {
        self.node_ok(n) && self.platform_len(n) > 0 && self.station_one_built(n) != 0
    }
    /// A station whose platform is on one track: a one way station, or any stop on single track, a passing loop
    /// station (`loops::on_loop`) included, as it is priced. It pays `UPKEEP_ONE_PLATFORM_SHARE` of the upkeep.
    pub fn one_platform(&self, n: u32) -> bool {
        self.node_ok(n)
            && self.platform_len(n) > 0
            && (self.station_one_built(n) != 0 || self.node_tracks(n) == 1 || crate::track::loops::on_loop(self, n, self.station_built(n)))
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
            if self.one_side(n).is_none() && !self.by_track(n) {
                return false;
            }
            let (side, p) = if k > 0 { (arrive(segs[k - 1]), segs[k - 1]) } else if circle { (segs.last().and_then(|&p| arrive(p)), *segs.last().unwrap()) } else { (self.leave_side(segs[0]), segs[0]) };
            if j == 0 && k == 0 && !circle {
                return self.first_stop_point_as(n, p, built_only).is_none();
            }
            let t = self.track_of(p).unwrap_or(TrackId(u32::MAX));
            side.and_then(|s| self.stop_point_as(n, s, t, built_only)).is_none()
        }).collect()
    }
    /// Where a run leaving station `n` on entry `p` stands there first, having turned (or a train arriving to turn
    /// there): by the side it leaves by, and where platforms name their tracks, on a track a train turning into `p`
    /// arrives on (`turns_into`), which on double track is not the one it leaves by.
    pub fn first_stop_point(&self, n: u32, p: PathEntry) -> Option<crate::track::stops::StopPoint> {
        self.first_stop_point_as(n, p, false)
    }
    /// `first_stop_point`, with `built_only` skipping platforms still in the blueprint (`face_blueprint`, T-5066).
    pub fn first_stop_point_as(&self, n: u32, p: PathEntry, built_only: bool) -> Option<crate::track::stops::StopPoint> {
        let side = self.leave_side(p)?;
        if !self.by_track(n) {
            return self.stop_point_as(n, side, self.track_of(p).unwrap_or(TrackId(u32::MAX)), built_only);
        }
        // (no turn there, as on one-way single track: the run starts on its partner where one exists, else its own track)
        let mut ins = self.turns_into(p);
        if ins.is_empty() {
            if let Some(mate) = self.partner_entry(p) {
                ins.push(mate);
            }
            ins.push(p);
        }
        // T-4772: on the track whose partner it leaves by where that turns into it, as the return lookup pairs them
        // (`partner_entry`: its own track where that runs both ways), so a train turning back on its own track stands there
        let mate = self.partner_entry(p).and_then(|q| self.track_of(q));
        ins.sort_by_key(|&q| mate.is_none() || self.track_of(q) != mate);
        ins.into_iter().find_map(|q| self.stop_point_as(n, side, self.track_of(q)?, built_only))
    }

    /// A station's upgrades, US$M (`upgrades::cost` at its level, water, platform and track).
    pub fn station_upgrades_price(&self, n: u32, bits: u8, wet: bool) -> f64 {
        let i = n as usize;
        super::upgrades::cost(bits, self.node_level[i], wet, self.node_price_kind(n))
    }
    /// Gives stop node `n` exactly `want` as its platforms, all `len` m long: its own ids reused in order, more taken
    /// from the free list, any left over freed so the next ones come back in the same order.
    fn set_node_platforms(&mut self, n: u32, len: u16, want: Vec<(PlatformWay, Option<PlatformAt>)>) {
        let mut ids = std::mem::take(&mut self.node_platforms[n as usize]);
        let surplus = ids.split_off(want.len().min(ids.len()));
        for &p in &surplus {
            self.platforms[p as usize] = None;
        }
        self.platform_free.extend(surplus.iter().rev());
        while ids.len() < want.len() {
            ids.push(self.alloc_platform());
        }
        for (&p, (way, at)) in ids.iter().zip(want) {
            self.platforms[p as usize] = Some(Platform { node: n, len, way, at });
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
                    if self.line_ok(l) && self.line_stops(l).contains(&node) {
                        return Err(Issue::StationInUse { node, line: l });
                    }
                }
                // (a station a run stops at in place of a stop of its line, its pick, is picked again in the
                // same edit: `TrackWorld::pick_ops`, T-3960)
                nodes.extend(self.leave_station(node));
                self.set_node_platforms(node, 0, vec![]);
            }
            Some(d) => {
                // (a platform past the two the axis names has its own track, and the one-track way names one of the two)
                if d.one != 0 && !d.at.extra.is_empty() {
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
                let mut members = self.stations[s as usize].take().map_or(vec![], |r| r.nodes);
                if let Err(k) = members.binary_search(&node) {
                    members.insert(k, node);
                }
                nodes.extend(members.iter().copied());
                self.stations[s as usize] = Some(Station { nodes: members, name: d.name, named: d.named, built: d.built, off: d.off && !d.built, upgrades, berth: d.berth, day, fare: d.fare, own: d.own, road: d.road });
                self.node_station[i] = s;
                // `one`: 0 a platform on each track, 1 only along the node's axis, 2 only against it
                let one = d.one.min(2);
                // (a middle to the mm, as the save holds it)
                let round = |a: PlatformAt| match a {
                    PlatformAt::On { piece, key, mid, face } => PlatformAt::On { piece, key, mid: (mid * 1000.0).round() / 1000.0, face },
                    slot => slot,
                };
                let mut want: Vec<(PlatformWay, Option<PlatformAt>)> = [PlatformWay::Along, PlatformWay::Against]
                    .into_iter()
                    .enumerate()
                    .filter(|&(k, _)| one == 0 || one as usize == k + 1)
                    .map(|(k, w)| (w, d.at.axis[k].map(round)))
                    .collect();
                want.extend(d.at.extra.iter().map(|&a| (PlatformWay::Extra, Some(round(a)))));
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

    /// How far a station's platform reaches along each of its edges.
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

    pub(super) fn check_station(&self, n: u32, out: &mut Vec<Issue>) {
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
            self.check_anchor(n, out);
            self.check_ground_water(n, out);
            return;
        }
        // A station whose track was removed waits for new track (its lines are broken).
        if p.n > 2 {
            out.push(Issue::StationJunction { node: n });
            return;
        }
        let reach = self.platform_reach(n);
        for &c in p.ends() {
            let (e, which) = (c >> 1, c & 1);
            let len = self.edge_len[e as usize];
            let other = self.end_node(e, 1 - which);
            let other_reach = if self.platform_len(other) > 0 { self.platform_reach(other) } else { 0.0 };
            if reach + other_reach > len - 1.0 {
                let ports = self.node_ports[other as usize].n;
                out.push(if other_reach > 0.0 {
                    Issue::PlatformStation { node: n }
                } else if ports == 2 {
                    Issue::PlatformJoint { node: n }
                } else if ports > 2 {
                    Issue::PlatformJunction { node: n }
                } else {
                    Issue::PlatformTooLong { node: n }
                });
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
    fn check_anchor(&self, n: u32, out: &mut Vec<Issue>) {
        let ps: Vec<PlatformAt> = self.node_platforms(n).filter_map(|x| x.1.at).collect();
        let Some(PlatformAt::On { piece: e, mid, .. }) = ps.first().copied() else {
            out.push(Issue::PlatformTooLong { node: n });
            return;
        };
        let mut keys = vec![];
        for q in &ps {
            match *q {
                // both on one track where the piece has one trains run on (T-4520: a second still in the blueprint)
                PlatformAt::On { piece, key, mid: m, .. } if piece == e && m == mid && self.edge_ok(e) && self.edge_recs[e as usize].slot_of(key).is_some() && (!keys.contains(&key) || self.edge_recs[e as usize].recs().iter().filter(|r| !r.planned).count() == 1) => keys.push(key),
                _ => {
                    out.push(Issue::PlatformOffTrack { node: n });
                    return;
                }
            }
        }
        // T-3976: room to push the tracks apart for its platforms between them (T-4829: as laid now and as Construct will
        // lay them, so Construct never meets a spread with no room it took on)
        let own_spread = match self.station_spread(n) {
            Ok(laid) => {
                if self.station_planned(n) {
                    match self.station_spread_as(n, true) {
                        Ok(planned) => Some((laid, Some(planned))),
                        Err(i) => {
                            out.push(i);
                            None
                        }
                    }
                } else {
                    Some((laid, None))
                }
            }
            Err(i) => {
                out.push(i);
                None
            }
        };
        // and not so as to take it from a station near it: a platform in another station's S zone leaves that spread no room
        if !self.edge_vert(e).is_empty() && self.edge_ok(e) && self.spread_blocked_with(n, e, mid, own_spread) {
            out.push(Issue::NoRoomToSpread { node: n });
        }
        let half = self.platform_len(n) as f64 / 2.0;
        let (a, b) = (mid - half, mid + half);
        let len = self.edge_len[e as usize];
        for (which, room) in [(0u32, a), (1, len - b)] {
            let other = self.end_node(e, which);
            let reach = if self.platform_len(other) > 0 { self.platform_reach(other) } else { 0.0 };
            if room < reach + 1.0 {
                let ports = self.node_ports[other as usize].n;
                out.push(if reach > 0.0 {
                    Issue::PlatformStation { node: n }
                } else if ports == 2 {
                    Issue::PlatformJoint { node: n }
                } else if ports > 2 {
                    Issue::PlatformJunction { node: n }
                } else {
                    Issue::PlatformTooLong { node: n }
                });
            }
        }
        for m in self.anchors_on(e).filter(|&m| m != n) {
            let Some((_, mm)) = self.anchor_of(m) else { continue };
            // T-5067: single track is the only real unit; anchors on disjoint tracks of the same piece may overlap lengthwise
            let shares = self.node_platforms(m).any(|(_, p)| matches!(p.at, Some(PlatformAt::On { piece, key, .. }) if piece == e && keys.contains(&key)));
            if shares && (mm - mid).abs() < half + self.platform_len(m) as f64 / 2.0 {
                out.push(Issue::PlatformStation { node: n });
            }
        }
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
        use crate::track::net::{PlatformAt, PlatformsAt};
        let mut w = world();
        let n: Vec<u32> = (0..3).map(|k| node(&mut w, k as f64 * 1000.0, 0.0, 0)).collect();
        for k in 0..2 {
            edge(&mut w, n[k], n[k + 1], &[], 0).unwrap();
        }
        station(&mut w, n[1], 200);
        let d = w.net.station_data(n[1]).unwrap();
        let at = PlatformsAt { axis: [Some(PlatformAt::Slot(0)), Some(PlatformAt::Slot(1))], extra: vec![PlatformAt::Slot(0)] };
        w.net.set_station(n[1], Some(StationData { at, ..d })).unwrap();
        assert_eq!(w.net.node_platforms(n[1]).count(), 3);
        assert_eq!(w.net.platform_tracks_now(n[1]), 2);
    }
}
