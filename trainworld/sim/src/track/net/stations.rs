//! Stations and their platforms as records (T-3959, stage 4a1), the one-track queries, set_station, check_station and
//! platform_reach. A station's id is its node's in this stage, and `StationData`, `station_data` and `set_station`
//! keep the node-keyed shape every caller (edits, undo, the save, the app) uses, over the records.

use super::*;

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
        Some(StationData { platform, name: s.name.clone(), named: s.named, built: s.built, off: s.off, upgrades: s.upgrades, berth: s.berth, day: s.day, one: self.station_one(n), fare: s.fare, own: s.own.clone(), road: s.road })
    }
    /// Tracks at a station (2 if any of its edges is double).
    pub fn node_tracks(&self, n: u32) -> u8 {
        let p = &self.node_ports[n as usize];
        p.ends().iter().map(|&c| self.edge_tracks[(c >> 1) as usize]).max().unwrap_or(2)
    }
    /// Tracks a station's platforms are on, for its price: 1 for a one-track station (T-3332).
    pub fn station_tracks(&self, n: u32) -> u8 {
        if self.station_one(n) != 0 { 1 } else { self.node_tracks(n) }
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
        if !self.one_track(n) || self.node_tracks(n) < 2 || self.node_ports[n as usize].n != 2 {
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
    pub fn run_passes(&self, segs: &[u32], stop_idx: &[u32], circle: bool) -> Vec<bool> {
        let node_at = |k: usize| if k == 0 { self.path_nodes(segs[0]).0 } else { self.path_nodes(segs[k - 1]).1 };
        let arrive = |p: u32| self.port_side(path_edge(p), 1 - path_dir(p));
        stop_idx.iter().map(|&k| {
            let k = k as usize;
            let n = node_at(k);
            if self.one_side(n).is_none() {
                return false;
            }
            let side = if k > 0 { arrive(segs[k - 1]) } else if circle { segs.last().and_then(|&p| arrive(p)) } else { self.port_side(path_edge(segs[0]), path_dir(segs[0])) };
            side.and_then(|s| self.stop_point(n, s)).is_none()
        }).collect()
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
        match data {
            None => {
                for l in 0..self.line_count() as u32 {
                    if self.line_ok(l) && self.line_stops(l).contains(&node) {
                        return Err(Issue::StationInUse { node, line: l });
                    }
                }
                // T-3348: nor where a run stops in place of a stop of its line (the platform on its own
                // track beside it): without it the line has no way back
                if self.way_limited(node) {
                    for l in 0..self.line_count() as u32 {
                        if self.line_ok(l) && self.way_stops(self.line_stops(l), self.line_path(l), self.line_ones(l)).is_some_and(|(f, b)| f.contains(&node) || b.contains(&node)) {
                            return Err(Issue::StationInUse { node, line: l });
                        }
                    }
                }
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
                    self.platforms[p] = here.then_some(Platform { station: node, len: d.platform, along: k == 0 });
                }
            }
        }
        self.touch.stations.push(node);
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
        if self.node_ports[i].n <= 1 {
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
        if self.node_level[i] == 0 && self.water_mask.is_water(self.node_x[i], self.node_y[i]) {
            out.push(Issue::StationGroundOverWater { node: n });
        }
    }
}
