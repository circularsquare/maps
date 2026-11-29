//! Stations and their platforms as records (T-3959, stage 4a1), the one-track queries, set_station, check_station and
//! platform_reach. A station's id is its node's in this stage, and `StationData`, `station_data` and `set_station`
//! keep the node-keyed shape every caller (edits, undo, the save, the app) uses, over the records.

use super::*;
use crate::track::compile::TrackId;

/// The platform ids of station `s`: along its node's axis, then against it.
fn platform_ids(s: u32) -> [usize; 2] {
    [2 * s as usize, 2 * s as usize + 1]
}

impl Network {
    // ---- the station at a node, field by field (0, false, empty or None where there is none)

    pub fn station(&self, n: u32) -> Option<&Station> {
        self.stations.get(n as usize).and_then(|s| s.as_ref())
    }
    pub(crate) fn station_mut(&mut self, n: u32) -> Option<&mut Station> {
        self.stations.get_mut(n as usize).and_then(|s| s.as_mut())
    }
    /// Station `s`'s platforms: along its node's axis, then against it, None where it has none there.
    pub fn station_platforms(&self, s: u32) -> [Option<&Platform>; 2] {
        platform_ids(s).map(|p| self.platforms.get(p).and_then(|x| x.as_ref()))
    }
    /// Its platform length, m; 0 where node `n` has no station.
    pub fn platform_len(&self, n: u32) -> u16 {
        let [a, b] = self.station_platforms(n);
        a.or(b).map_or(0, |p| p.len)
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
        for p in platform_ids(n) {
            if len == 0 {
                self.platforms[p] = None;
            } else if let Some(x) = self.platforms[p].as_mut() {
                x.len = len;
            }
        }
    }
    /// A one-track station's platform to the node's other track (T-3332: the running side flipped, so its track now
    /// carries the other way).
    pub(crate) fn flip_one(&mut self, n: u32) {
        let [a, b] = platform_ids(n);
        self.platforms.swap(a, b);
        for p in [a, b] {
            if let Some(x) = self.platforms[p].as_mut() {
                x.along = p == a;
            }
        }
    }

    pub fn station_data(&self, n: u32) -> Option<StationData> {
        let platform = if self.node_ok(n) { self.platform_len(n) } else { 0 };
        let s = self.station(n).filter(|_| platform > 0)?;
        Some(StationData { platform, name: s.name.clone(), named: s.named, built: s.built, off: s.off, upgrades: s.upgrades, berth: s.berth, day: s.day, one: self.station_one(n), fare: s.fare, own: s.own.clone(), road: s.road, at: self.station_platforms(n).map(|p| p.and_then(|p| p.at)) })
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
            let mut keys: Vec<u8> = self.anchor_laid(e, mid, self.station_one(n), true).iter().flatten().filter_map(|a| match a { PlatformAt::On { key, .. } => Some(*key), _ => None }).collect();
            keys.dedup();
            return keys.len() as u8;
        }
        self.platform_tracks_now(n)
    }

    /// `station_tracks` by where its platforms are now: an anchor beside a track in the blueprint priced as built
    /// (`station_price_built`, T-4520).
    pub(crate) fn platform_tracks_now(&self, n: u32) -> u8 {
        if self.by_track(n) {
            // a station on single track has both its platforms on its one track
            let mut keys: Vec<Option<PlatformAt>> = self.station_platforms(n).iter().flatten().map(|p| p.at.map(|a| match a { PlatformAt::On { piece, key, .. } => PlatformAt::On { piece, key, mid: 0.0 }, s => s })).collect();
            keys.dedup();
            keys.len() as u8
        } else if self.station_one(n) != 0 {
            1
        } else {
            self.node_tracks(n)
        }
    }

    // ---- platforms by track (T-4035)

    /// Station `n`'s platforms name their tracks (`PlatformAt`), not the node's axis.
    pub fn by_track(&self, n: u32) -> bool {
        self.station_platforms(n).iter().flatten().any(|p| p.at.is_some())
    }
    /// T-4035: station `n` is an anchor (a station off the track: no ports, its platforms on a piece's tracks): that
    /// piece and the platforms' middle there, m.
    pub fn anchor_of(&self, n: u32) -> Option<(u32, f64)> {
        if self.node_ports.get(n as usize).map_or(true, |p| p.n != 0) {
            return None;
        }
        self.station_platforms(n).iter().flatten().find_map(|p| match p.at {
            Some(PlatformAt::On { piece, mid, .. }) => Some((piece, mid)),
            _ => None,
        })
    }
    /// T-4037: where an anchor's platforms go on piece `e`, their middle at `mid`, for `one` (`StationData::one`):
    /// platform 0 carries trains along the node's axis, 1 against it (`set_station`), as at a node station: each on
    /// the outer track trains run that way on (slots run from the left looking from a to b), on single track both on
    /// its one track (a passing place, its loop drawn); a one-track station's only the one its way names. None each
    /// where `e` is not live. T-4520: on the tracks trains run on, so none on a track still in the blueprint (it gets
    /// its platform once built, `anchor_follow_ops`).
    pub fn anchor_at(&self, e: u32, mid: f64, one: u8) -> [Option<PlatformAt>; 2] {
        self.anchor_laid(e, mid, one, false)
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
    /// old-save converter lays them on a piece not yet recorded).
    pub fn anchor_laid_on(&self, tracks: &super::super::tracks::Tracks, th: f64, e: u32, mid: f64, one: u8, planned: bool) -> [Option<PlatformAt>; 2] {
        let mut at = [None; 2];
        let recs: Vec<&super::super::tracks::TrackRec> = tracks.recs().iter().filter(|r| planned || !r.planned).collect();
        let n = recs.len();
        if n == 0 {
            return at;
        }
        let ab = if self.right_hand { n - 1 } else { 0 };
        let slots = if one_for_travel(th) == 1 { [ab, n - 1 - ab] } else { [n - 1 - ab, ab] };
        for (k, &i) in slots.iter().enumerate() {
            if one == 0 || one as usize == k + 1 {
                at[k] = Some(PlatformAt::On { piece: e, key: recs[i].key, mid });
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
            .flatten()
            .filter_map(|p| match p.at {
                Some(PlatformAt::On { piece, mid, .. }) if piece == e && self.node_ports.get(p.station as usize).is_some_and(|x| x.n == 0) => Some((p.station, mid)),
                _ => None,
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
    pub(crate) fn platform_on(&self, n: u32, t: TrackId) -> Option<u32> {
        let tr = self.track(t);
        let at = self.axis_slot(n, t);
        platform_ids(n).into_iter().find(|&p| match self.platforms.get(p).and_then(|x| x.as_ref()).and_then(|x| x.at) {
            Some(PlatformAt::Slot(s)) => at == Some(s),
            Some(PlatformAt::On { piece, key, .. }) => piece == tr.piece && key == tr.key,
            None => false,
        }).map(|p| p as u32)
    }
    /// T-3332: a station with its platform on one track only (`StationData::one`).
    pub fn one_track(&self, n: u32) -> bool {
        self.node_ok(n) && self.platform_len(n) > 0 && self.station_one(n) != 0
    }
    /// A station whose platform is on one track: a one way station, or any stop on single track (a
    /// passing loop makes its tracks double). It pays `UPKEEP_ONE_PLATFORM_SHARE` of the upkeep.
    pub fn one_platform(&self, n: u32) -> bool {
        self.node_ok(n) && self.platform_len(n) > 0 && (self.station_one(n) != 0 || (self.node_tracks(n) == 1 && self.station_upgrades(n) & crate::track::upgrades::PASSING == 0))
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
        Some(if (self.station_one(n) == 1) == self.axis_along_heading(n) { 0 } else { 1 })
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
                return self.first_stop_point(n, p).is_none();
            }
            let t = self.track_of(p).unwrap_or(TrackId(u32::MAX));
            side.and_then(|s| self.stop_point(n, s, t)).is_none()
        }).collect()
    }
    /// Where a run leaving station `n` on entry `p` stands there first, having turned (or a train arriving to turn
    /// there): by the side it leaves by, and where platforms name their tracks, on a track a train turning into `p`
    /// arrives on (`turns_into`), which on double track is not the one it leaves by.
    pub fn first_stop_point(&self, n: u32, p: PathEntry) -> Option<crate::track::stops::StopPoint> {
        let side = self.leave_side(p)?;
        if !self.by_track(n) {
            return self.stop_point(n, side, self.track_of(p).unwrap_or(TrackId(u32::MAX)));
        }
        // (no turn there, as on one-way single track: the run starts on its own track)
        let ins = self.turns_into(p);
        let ins = if ins.is_empty() { vec![p] } else { ins };
        ins.into_iter().find_map(|q| self.stop_point(n, side, self.track_of(q)?))
    }

    /// A station's upgrades, US$M (`upgrades::cost` at its level, water, platform and track).
    pub fn station_upgrades_price(&self, n: u32, bits: u8, wet: bool) -> f64 {
        let i = n as usize;
        super::upgrades::cost(bits, self.node_level[i], wet, self.platform_len(i as u32), self.node_price_kind(n))
    }
    pub fn set_station(&mut self, node: u32, data: Option<StationData>) -> Result<Option<StationData>, Issue> {
        if !self.node_ok(node) {
            return Err(Issue::NoSuchNode { node });
        }
        let old = self.station_data(node);
        let i = node as usize;
        // T-4249: what a bus line's stops read of a station (`bus::reach`): there, constructed, a BRT station
        let seen = |s: Option<&StationData>| s.filter(|d| d.platform > 0).map(|d| (d.built, d.road));
        let bus_sees = seen(old.as_ref()) != seen(data.as_ref());
        let built = [&old, &data].iter().any(|s| seen(s.as_ref()).is_some_and(|x| x.0));
        match data {
            None => {
                for l in 0..self.line_count() as u32 {
                    if self.line_ok(l) && self.line_stops(l).contains(&node) {
                        return Err(Issue::StationInUse { node, line: l });
                    }
                }
                // (a station a run stops at in place of a stop of its line, its pick, is picked again in the
                // same edit: `TrackWorld::pick_ops`, T-3960)
                self.stations[i] = None;
                for p in platform_ids(node) {
                    self.platforms[p] = None;
                }
            }
            Some(d) => {
                let day = self.day_for(d.built, d.day, old.as_ref().map_or(0, |o| o.day));
                // T-4012: a BRT station's waiting room is built in (`BRT_STATION`), so one a save bought is dropped, not counted twice
                let upgrades = d.upgrades & super::upgrades::ALL & if d.road.is_some() { !super::upgrades::WAITING_ROOM } else { 0xff };
                self.stations[i] = Some(Station { name: d.name, named: d.named, built: d.built, off: d.off && !d.built, upgrades, berth: d.berth, day, fare: d.fare, own: d.own, road: d.road });
                // `one`: 0 a platform on each track, 1 only along the node's axis, 2 only against it
                let one = d.one.min(2);
                for (k, p) in platform_ids(node).into_iter().enumerate() {
                    let here = d.platform > 0 && (one == 0 || one as usize == k + 1);
                    // (a middle to the mm, as the save holds it)
                    let at = d.at[k].map(|a| match a {
                        PlatformAt::On { piece, key, mid } => PlatformAt::On { piece, key, mid: (mid * 1000.0).round() / 1000.0 },
                        slot => slot,
                    });
                    self.platforms[p] = here.then_some(Platform { station: node, len: d.platform, along: k == 0, at });
                }
            }
        }
        // T-4080: a kept stop's connection to this station starts or stops holding
        if self.keeps.iter().flatten().any(|k| k.links.contains(&bus::keep::KeepLink::Station(node))) {
            self.keep_epoch = self.keep_epoch.wrapping_add(1);
        }
        self.touch.stations.push(node);
        if bus_sees {
            self.touch.station_places.push(([self.node_x[i], self.node_y[i]], built));
        }
        if self.names_changed.len() > 1 << 20 {
            self.names_changed.clear();
            self.names_all = true;
        }
        self.names_changed.push(node);
        self.touch_node(node);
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
            if self.node_ports[i].n > 0 || self.station_upgrades(i as u32) & !super::upgrades::WAITING_ROOM != 0 || self.node_level[i] != 0 {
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
            if self.node_ports[i].n > 0 || self.station_upgrades(i as u32) & !super::upgrades::PARK_RIDE != 0 || self.node_level[i] != 0 || !h.is_finite() {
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

    /// A station at ground level over water.
    fn check_ground_water(&self, n: u32, out: &mut Vec<Issue>) {
        let i = n as usize;
        if self.node_level[i] == 0 && self.water_mask.is_water(self.node_x[i], self.node_y[i]) {
            out.push(Issue::StationGroundOverWater { node: n });
        }
    }

    /// T-4035: an anchor's platforms: on one live piece, one middle, each its own track of the piece, the whole
    /// length on the piece clear of the stations at its ends and of other anchors' platforms, level, with no flat
    /// crossing. (No tool places one yet, so the issues are the station tool's: `Tracks` for a track not there.)
    fn check_anchor(&self, n: u32, out: &mut Vec<Issue>) {
        let ps: Vec<PlatformAt> = self.station_platforms(n).iter().flatten().filter_map(|p| p.at).collect();
        let Some(PlatformAt::On { piece: e, mid, .. }) = ps.first().copied() else {
            out.push(Issue::PlatformTooLong { node: n });
            return;
        };
        let mut keys = vec![];
        for q in &ps {
            match *q {
                // both on one track where the piece has one trains run on (T-4520: a second still in the blueprint)
                PlatformAt::On { piece, key, mid: m } if piece == e && m == mid && self.edge_ok(e) && self.edge_recs[e as usize].slot_of(key).is_some() && (!keys.contains(&key) || self.edge_recs[e as usize].recs().iter().filter(|r| !r.planned).count() == 1) => keys.push(key),
                _ => {
                    out.push(Issue::PlatformOffTrack { node: n });
                    return;
                }
            }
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
            if (mm - mid).abs() < half + self.platform_len(m) as f64 / 2.0 {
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
