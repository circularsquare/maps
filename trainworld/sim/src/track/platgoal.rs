//! Platform places, picks and the cycle router's platform lean (`aimed_platform`). Where a station's platforms name
//! their tracks, each arrival maps to its platform (`arrive_place`), and a line's stored path sets its picks
//! (`RunStop::place`, cached in `line_plats` for the router's lean and readback).
//!
//! Everything here goes by the single track a train arrives on and the platform beside it (`stop_point`); the key a
//! pick names a platform by is read in `platform_place` alone, and a track's place across the tracks beside it in
//! `running_rank` and `place_slot` alone.

use super::compile::{WAY_AB, WAY_BA};
use super::net::{path_dir, Network, PathEntry, PlatformId, StopRules};

/// `rules`' platform picks at station `n`, per side.
pub fn picks_at(rules: StopRules, n: u32) -> [Option<u8>; 2] {
    let mut a = [None; 2];
    for &(s, side, place) in rules.plats {
        if s == n && side < 2 && a[side as usize].is_none() {
            a[side as usize] = Some(place);
        }
    }
    a
}

impl Network {
    /// The key a line's pick names platform `id` of station `n` by (`PlatformAt::place`); None where its record names no
    /// track (a station by the node's axis, where a way has one platform).
    pub fn platform_place(&self, n: u32, id: PlatformId) -> Option<u8> {
        self.node_platforms(n).find(|x| x.0 == id).and_then(|x| x.1.at()).map(|a| a.place())
    }

    /// The key of the platform a train arriving at station `n` from `side` on track `t` stops at, where `n`'s platforms
    /// name their tracks.
    pub fn arrive_place(&self, n: u32, side: u8, t: super::compile::TrackId) -> Option<u8> {
        if !self.by_track(n) {
            return None;
        }
        let sp = self.stop_point(n, side, t)?;
        self.platform_place(n, sp.platform)
    }

    /// The keys of the platforms at station `n` that trains arriving from `side` stop at, one per track, where its
    /// platforms name their tracks; empty elsewhere.
    pub fn side_places(&self, n: u32, side: u8) -> Vec<u8> {
        self.track_places(n, side, self.side_arriving_tracks(n, side))
    }

    /// The way trains run at platform `side` of station `s` (radians, world frame): arriving by side 0 runs along the
    /// node's heading.
    pub fn side_heading(&self, s: u32, side: u8) -> Option<f64> {
        if side == super::runs::EXACT_ONLY {
            self.leg_heading(s).or_else(|| self.one_side(s).map(|w| self.node_heading[s as usize] + if w == 0 { 0.0 } else { std::f64::consts::PI }))
        } else {
            Some(self.node_heading[s as usize] + if side == 0 { 0.0 } else { std::f64::consts::PI })
        }
    }

    /// Automatic `(side, place)` for a blank exact stop at station `s`: the competing side whose heading best matches
    /// the straight-line bearing from `prev` (or from `s` to `next` for a first stop); side 0 wins with no neighbour.
    /// Returns `None` when no side competes (e.g. a station whose only side is `EXACT_ONLY`).
    pub fn facing_stand(&self, s: u32, prev: Option<u32>, next: Option<u32>) -> Option<(u8, Option<u8>)> {
        if !self.node_ok(s) {
            return None;
        }
        let mut cands: Vec<(u8, Option<u8>)> = Vec::with_capacity(2);
        if self.by_track(s) {
            for side in 0..2u8 {
                if let Some(&place) = self.side_places(s, side).first() {
                    cands.push((side, Some(place)));
                }
            }
        } else if self.can_one_stop(s) {
            cands.push((0, None));
            cands.push((1, None));
        } else if let Some(side) = self.one_side(s) {
            cands.push((side, None));
        }
        match cands.len() {
            0 => None,
            1 => Some(cands[0]),
            _ => {
                let (x, y) = (self.node_x[s as usize], self.node_y[s as usize]);
                let bearing = prev
                    .filter(|&p| self.node_ok(p))
                    .and_then(|p| {
                        let (dx, dy) = (super::frame::wrap_dx(x - self.node_x[p as usize]), y - self.node_y[p as usize]);
                        (dx * dx + dy * dy > 1e-12).then(|| dy.atan2(dx))
                    })
                    .or_else(|| {
                        next.filter(|&n| self.node_ok(n)).and_then(|n| {
                            let (dx, dy) = (super::frame::wrap_dx(self.node_x[n as usize] - x), self.node_y[n as usize] - y);
                            (dx * dx + dy * dy > 1e-12).then(|| dy.atan2(dx))
                        })
                    });
                let Some(b) = bearing else { return Some(cands[0]) };
                let err = |side: u8| {
                    self.side_heading(s, side)
                        .map_or(f64::INFINITY, |h| super::geom::wrap(h - b).abs())
                };
                Some(if err(cands[0].0) <= err(cands[1].0) { cands[0] } else { cands[1] })
            }
        }
    }

    pub(crate) fn against_places(&self, n: u32, side: u8) -> Vec<u8> {
        let tracks = self.side_tracks(n, side).into_iter().filter_map(|(t, bit)| {
            (self.track(t).way == (WAY_AB | WAY_BA) ^ bit).then_some(t)
        });
        self.track_places(n, side, tracks)
    }

    fn track_places(&self, n: u32, side: u8, tracks: impl IntoIterator<Item = super::compile::TrackId>) -> Vec<u8> {
        let mut out: Vec<u8> = vec![];
        if !self.node_ok(n) || !self.by_track(n) {
            return out;
        }
        for t in tracks {
            if let Some(p) = self.arrive_place(n, side, t) {
                if !out.contains(&p) {
                    out.push(p);
                }
            }
        }
        out
    }

    /// The keys of the platforms at station `n` reachable arriving from `side`: `side_places` plus the platform of each
    /// far-flavour stub turn's wrong-way last leg turning at `n` from `side`. Empty for by-axis stations.
    pub fn reachable_places(&self, n: u32, side: u8) -> Vec<u8> {
        let mut out = self.side_places(n, side);
        if !self.node_ok(n) || !self.by_track(n) {
            return out;
        }
        for t in self.stub_arrivals(n, side) {
            if let Some(p) = self.arrive_place(n, side, t) {
                if !out.contains(&p) {
                    out.push(p);
                }
            }
        }
        out
    }

    /// T-5140: all distinct platform places at `by_track` station `n` (one per served track, regardless of current
    /// track direction), sorted by slot across the station. Empty for by-axis stations.
    pub fn station_places(&self, n: u32) -> Vec<u8> {
        let mut out: Vec<u8> = vec![];
        if !self.node_ok(n) || !self.by_track(n) {
            return out;
        }
        for (_, p) in self.node_platforms(n) {
            if let Some(a) = p.at() {
                let place = a.place();
                if !out.contains(&place) {
                    out.push(place);
                }
            }
        }
        out.sort_by_key(|&p| self.place_slot(n, p));
        out
    }

    /// The lines whose picks stop at platform `place` of station `n` for trains arriving from `side`.
    pub fn plat_users(&self, n: u32, side: u8, place: u8) -> usize {
        (0..self.line_count() as u32).filter(|&l| self.line_ok(l) && self.line_plats(l).contains(&(n, side, place))).count()
    }

    /// How far from the running side the track entry `p` runs on is, among the tracks beside it: 0 for the outermost
    /// on the running side (the right with right-hand running), one more per track across.
    pub fn running_rank(&self, p: PathEntry) -> i32 {
        let Some(t) = self.track_of(p) else { return 0 };
        let tr = self.track(t);
        let Some(recs) = self.edge_recs.get(tr.piece as usize) else { return 0 };
        let (Some(slot), n) = (recs.slot_of(tr.key), recs.recs().len() as i32) else { return 0 };
        // (slots run from the left looking a to b)
        let left = if path_dir(p) == 0 { slot as i32 } else { n - 1 - slot as i32 };
        if self.right_hand { n - 1 - left } else { left }
    }

    /// Whether a train of `line` arriving at station `n` from `side` on entry `p` stops at the platform a stop with no
    /// pick aims at among two or more serving that way (`Aim::tied`): the one fewest other lines' picks use, then the
    /// one nearest the running side. True where the way has fewer than two, or `n`'s platforms name no tracks.
    pub fn aimed_platform(&self, n: u32, side: u8, p: PathEntry, line: Option<u32>) -> bool {
        if !self.node_ok(n) || !self.by_track(n) {
            return true;
        }
        let users = |place: u8| (0..self.line_count() as u32).filter(|&l| Some(l) != line && self.line_ok(l) && self.line_plats(l).contains(&(n, side, place))).count();
        // (each way in: its piece, the direction trains run on it toward `n`, and the tracks running that way)
        let ins: Vec<(u32, u32, u8)> = match self.anchor_of(n).filter(|a| self.edge_ok(a.0)) {
            Some((e, _)) => vec![(e, side as u32, if side == 0 { WAY_AB } else { WAY_BA })],
            None => {
                let ports = &self.node_ports[n as usize];
                (0..ports.n as usize).filter(|&k| ports.side[k] == side).map(|k| {
                    let c = ports.end[k];
                    if c & 1 == 0 { (c >> 1, 1, WAY_BA) } else { (c >> 1, 0, WAY_AB) }
                }).collect()
            }
        };
        let mut keys = vec![];
        for (e, dir, bit) in ins {
            for t in self.piece_tracks(e).filter(|&t| self.track(t).way & bit != 0) {
                if let Some(place) = self.arrive_place(n, side, t) {
                    keys.push((place, users(place), self.running_rank(super::net::entry(e, self.track(t).key, dir))));
                }
            }
        }
        let mut places: Vec<u8> = keys.iter().map(|k| k.0).collect();
        places.sort_unstable();
        places.dedup();
        if places.len() < 2 {
            return true;
        }
        let Some(place) = self.entry_track(p).and_then(|t| self.arrive_place(n, side, t)) else { return true };
        let best = keys.iter().map(|k| (k.1, k.2)).min();
        best.is_none_or(|b| (users(place), self.running_rank(p)) <= b)
    }

    /// A platform key of station `n` as a place across its tracks, to tell how near two platforms are.
    pub fn place_slot(&self, n: u32, place: u8) -> i32 {
        match self.home_of(n) {
            Some((e, _)) => self.edge_recs.get(e as usize).and_then(|r| r.slot_of(place)).map_or(place as i32, |s| s as i32),
            None => place as i32,
        }
    }

    /// Where a run over `stops` (its own order) and `path` stops at stations with two or more platforms serving the way
    /// it arrives (`run_places`, at those).
    pub fn run_plats(&self, stops: &[u32], path: &[PathEntry], rules: StopRules, came_in: Option<PathEntry>) -> Vec<(u32, u8, u8)> {
        self.run_places(stops, path, rules, came_in).into_iter().filter(|&(s, side, _)| self.side_places(s, side).len() > 1).collect()
    }

    /// Where a run over `stops` (its own order) and `path` stops at stations whose platforms name their tracks:
    /// station, port side and platform key, the first for each station and side. A run's first stop is where it stands
    /// first (`start_stand`, `came_in` the hop it came in on there).
    pub fn run_places(&self, stops: &[u32], path: &[PathEntry], rules: StopRules, came_in: Option<PathEntry>) -> Vec<(u32, u8, u8)> {
        let mut out: Vec<(u32, u8, u8)> = vec![];
        if path.is_empty() || !stops.iter().any(|&s| self.node_ok(s) && self.by_track(s)) {
            return out;
        }
        let sn = self.stop_nodes_for(path, stops);
        let Some((at, _)) = self.match_run(&sn.nodes, stops, &self.stop_turns(&sn, path), rules, &sn.arr) else { return out };
        for (j, &s) in stops.iter().enumerate() {
            if !self.node_ok(s) || !self.by_track(s) {
                continue;
            }
            let k = at[j];
            let got = if k == 0 {
                self.start_stand(came_in, path).and_then(|(side, place)| Some((side, place?)))
            } else {
                let pin = sn.arr[k - 1];
                self.arrive_side(pin).and_then(|side| Some((side, self.arrive_place(s, side, self.entry_track(pin)?)?)))
            };
            if let Some((side, place)) = got {
                if !out.iter().any(|x| (x.0, x.1) == (s, side)) {
                    out.push((s, side, place));
                }
            }
        }
        out
    }

    /// T-4776: the stations of a run over `stops` (its own order) and `path` it passes on a track with no platform there
    /// while one serves the way it arrives (stations whose platforms name their tracks). The return lookup
    /// (`partner_back`) maps a track onto its partner, which on a piece of 3 or more need not be beside a platform where
    /// the track it pairs with is.
    pub fn platform_misses(&self, stops: &[u32], path: &[PathEntry], rules: StopRules) -> Vec<u32> {
        if path.is_empty() || !stops.iter().any(|&s| self.node_ok(s) && self.by_track(s)) {
            return vec![];
        }
        let sn = self.stop_nodes_for(path, stops);
        let Some((at, _)) = self.match_run(&sn.nodes, stops, &self.stop_turns(&sn, path), rules, &sn.arr) else { return vec![] };
        stops.iter().zip(at).filter(|&(&s, k)| {
            if !self.node_ok(s) || !self.by_track(s) {
                return false;
            }
            // (a run's first stop is where it stands first, having turned there, as `run_plats` reads it)
            let pin = (k > 0).then(|| sn.arr[k - 1]);
            let Some(side) = pin.map_or_else(|| self.leave_side(path[0]), |p| self.arrive_side(p)) else { return false };
            let stands = match pin {
                None => self.first_stop_point(s, path[0]).is_some(),
                Some(p) => self.entry_track(p).is_some_and(|t| self.arrive_place(s, side, t).is_some()),
            };
            !stands && !self.side_places(s, side).is_empty()
        }).map(|(&s, _)| s).collect()
    }

    /// Whether a run over `stops` and `path` stops at `rules`' picks wherever it stops at a station with one for that
    /// side (a pick no platform serving that way names counting as none).
    pub fn run_at_picks(&self, stops: &[u32], path: &[PathEntry], rules: StopRules) -> bool {
        rules.plats.is_empty()
            || self.run_plats(stops, path, rules, None).iter().all(|&(s, side, place)| picks_at(rules, s)[side as usize].map_or(true, |p| p == place || !self.side_places(s, side).contains(&p)))
    }

    /// Whether the station platform `(station, side, place)` itself still exists and is reachable arriving from `side`.
    pub fn exact_plat_exists(&self, (st, side, place): (u32, u8, u8)) -> bool {
        self.node_ok(st) && self.is_station(st) && self.reachable_places(st, side).contains(&place)
    }

    /// T-5140: the track of platform `place` of by-track station `s` that trains arriving from `side` (0 or 1) stop on,
    /// as (piece, slot, the way bit they arrive on there).
    pub fn place_track(&self, s: u32, side: u8, place: u8) -> Option<(u32, usize, u8)> {
        if side >= 2 || !self.node_ok(s) || !self.by_track(s) {
            return None;
        }
        if let Some((e, _)) = self.home_of(s).filter(|a| self.edge_ok(a.0)) {
            let slot = self.edge_recs[e as usize].slot_of(place)? as usize;
            return Some((e, slot, if side == 0 { WAY_AB } else { WAY_BA }));
        }
        let p = &self.node_ports[s as usize];
        let k = (0..p.n as usize).find(|&k| p.side[k] == side && self.edge_ok(p.end[k] >> 1))?;
        let c = p.end[k];
        let e = c >> 1;
        let n = self.edge_recs[e as usize].recs().len();
        let as_is = (p.side[k] == 1) == (c & 1 == 0);
        let slot = if as_is { place as usize } else { n.checked_sub(1 + place as usize)? };
        (slot < n).then_some((e, slot, if c & 1 == 0 { WAY_BA } else { WAY_AB }))
    }

    /// A loop's closing arrival `last` at its first stop, where trains leave on `first`: at a station with two or more
    /// platforms serving the way it arrives, it must carry on into `first` (arrive on the platform it leaves from).
    pub fn closes_on_track(&self, first: PathEntry, last: PathEntry) -> bool {
        let n = self.path_nodes(first).0;
        let Some(side) = self.arrive_side(last) else { return true };
        !self.by_track(n) || self.side_places(n, side).len() < 2 || self.move_ok(last, first)
    }

    /// The key of the platform a loop's closing hop is to arrive at, at its first stop `n` from `side`, where trains leave
    /// on `first`: the one beside `first`'s track, where two or more serve that way.
    pub fn close_place(&self, n: u32, side: u8, first: PathEntry) -> Option<u8> {
        if !self.by_track(n) || self.side_places(n, side).len() < 2 {
            return None;
        }
        let t = self.track_of(first)?;
        self.platform_on(n, t).and_then(|id| self.platform_place(n, id))
    }
}
