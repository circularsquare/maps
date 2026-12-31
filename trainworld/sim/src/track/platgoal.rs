//! Platform places, picks and the cycle router's platform lean (`aimed_platform`). Where a station's platforms name
//! their tracks, each arrival maps to its platform (`arrive_place`), and a line's stored path sets its picks
//! (`RunStop::place`, cached in `line_plats` for the router's lean and readback).
//!
//! Everything here goes by the single track a train arrives on and the platform beside it (`stop_point`); the key a
//! pick names a platform by is read in `platform_place` alone, and a track's place across the tracks beside it in
//! `running_rank` and `place_slot` alone.

use super::compile::{WAY_AB, WAY_BA};
use super::net::{path_dir, LoopKind, Network, PathEntry, PlatformId, StopRules};
use super::runs::{RunStop, Runs};
use std::collections::{BTreeMap, HashMap, HashSet};

/// The lines at a station's platforms (`Network::plat_uses`). They are kept by id, so the line being routed can be left out.
#[derive(Default)]
pub struct PlatUses {
    /// Per side, `ways_in`.
    ways: [Vec<(u8, i32)>; 2],
    /// Line and platform, whichever side it comes from.
    through: Vec<(u32, u8)>,
    /// Line, side and platform.
    stops: Vec<(u32, u8, u8)>,
}

/// `Network::aimed_platform`'s answer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Aim {
    Aimed,
    /// Another platform is better, though none has fewer lines running through.
    Other,
    /// Another platform has fewer lines running through.
    RunThrough,
}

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

    /// Stop `s` at the same platform for trains that come in the other way. None unless it is picked, on a platform whose
    /// track runs one way.
    pub(crate) fn turned_round(&self, s: &RunStop) -> Option<RunStop> {
        let place = s.place.filter(|_| s.picked() && s.side < 2)?;
        (0..2).any(|side| self.against_places(s.node, side).contains(&place)).then(|| RunStop { side: 1 - s.side, ..*s })
    }

    /// The platform a stop picked on `place` of station `n` takes after a running-side switch (`switched_key`). Where
    /// that track has none, the nearest to it whose track runs that way; where no platform's does, `place`.
    pub(crate) fn switched_place(&self, n: u32, place: u8) -> u8 {
        let Some((e, _)) = self.home_of(n).filter(|a| self.edge_ok(a.0)) else { return place };
        let to = self.switched_key(e, place);
        let places = self.station_places(n);
        if to == place || places.contains(&to) {
            return to;
        }
        let way = |key| self.piece_tracks(e).find(|&t| self.track(t).key == key).map_or(0, |t| self.track(t).way);
        // (by `place`'s own track, which runs one way where its key switched; the partner may run both)
        let old = (WAY_AB | WAY_BA) ^ way(place);
        places.into_iter().filter(|&p| way(p) & old != 0)
            .min_by_key(|&p| (self.place_slot(n, p) - self.place_slot(n, to)).abs())
            .unwrap_or(place)
    }

    fn track_places(&self, n: u32, side: u8,tracks: impl IntoIterator<Item = super::compile::TrackId>) -> Vec<u8> {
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

    /// The lines that run through each station of `at` without stopping there that way, `at` naming each station with
    /// its lines (`rail_lines_at`): per station, each line with the side it arrives from and the platform beside its
    /// track (None where that track has none), once per side. Each line's route is walked once, however many stations
    /// it passes.
    pub(crate) fn through_places(&self, at: &[(u32, Vec<u32>)]) -> HashMap<u32, Vec<(u32, u8, Option<u8>)>> {
        let mut stations: BTreeMap<u32, HashSet<u32>> = BTreeMap::new();
        for (n, lines) in at {
            for &l in lines {
                stations.entry(l).or_default().insert(*n);
            }
        }
        let mut out: HashMap<u32, Vec<(u32, u8, Option<u8>)>> = HashMap::new();
        for (l, here) in stations {
            let back = self.line_back[l as usize].as_ref().map(|b| &b.path[..]);
            for (n, side, place) in self.passes(self.line_path(l), back, self.line_runs(l), self.line_runs_once(l), &here) {
                out.entry(n).or_default().push((l, side, place));
            }
        }
        out
    }

    /// `through_places` of one line on `path` and `back` with the stops `used`, running `once` round or both ways.
    pub(crate) fn passes(&self, path: &[PathEntry], back: Option<&[PathEntry]>, used: &Runs, once: bool, here: &HashSet<u32>) -> Vec<(u32, u8, Option<u8>)> {
        let back = back.filter(|_| !once);
        // (a line with no stored return runs back on its way out's partner tracks)
        let mirrored = if back.is_none() && !once { path } else { &[] };
        let arrivals = path.iter().chain(back.unwrap_or_default()).map(|&p| (self.path_nodes(p).1, self.arrive_side(p), p))
            .chain(mirrored.iter().map(|&p| (self.path_nodes(p).0, self.leave_side(p), self.reverse_entry(p))));
        let mut seen: HashSet<_> = used.iter().flatten().map(|s| (s.node, s.side)).collect();
        let mut out = vec![];
        for (n, side, p) in arrivals {
            let Some(side) = side.filter(|&s| here.contains(&n) && seen.insert((n, s))) else { continue };
            out.push((n, side, self.entry_track(p).and_then(|t| self.arrive_place(n, side, t))));
        }
        out
    }

    /// Whether `line` ends at stop node `n`. Its trains may turn back beyond the platforms and run through again, but they
    /// pass no other train there. A circle ends nowhere. Both runs count: where an exact line's ways end at different
    /// stops, trains still turn from one way's last to the other's first.
    pub(crate) fn ends_at(&self, line: u32, n: u32) -> bool {
        self.line_loop(line) != LoopKind::Circle
            && self.line_runs(line).iter().flat_map(|run| run.first().into_iter().chain(run.last())).any(|s| s.node == n)
    }

    /// How lines use the platforms of each of `stations`, for `aimed_platform`; empty where no way in has a choice.
    /// A line ending here stops here wherever it turns back, so its return does not count as running through.
    pub(crate) fn plat_uses(&self, stations: &[u32]) -> Vec<(u32, PlatUses)> {
        let mut out: Vec<(u32, PlatUses)> = stations.iter().map(|&n| {
            let ways = [0, 1].map(|side| self.ways_in(n, side));
            let choice = ways.iter().any(|w| w.iter().any(|x| x.0 != w[0].0));
            (n, if choice { PlatUses { ways, ..Default::default() } } else { PlatUses::default() })
        }).collect();
        let has_choice = |uses: &PlatUses| uses.ways.iter().any(|w| !w.is_empty());
        let asked: Vec<u32> = out.iter().filter(|x| has_choice(&x.1)).map(|x| x.0).collect();
        let at = super::passing::rail_lines_at(self, &asked);
        let mut through = self.through_places(&at);
        for ((n, uses), (_, lines)) in out.iter_mut().filter(|x| has_choice(&x.1)).zip(&at) {
            for &l in lines {
                uses.stops.extend(self.line_plats(l).iter().filter(|x| x.0 == *n).map(|x| (l, x.1, x.2)));
            }
            uses.through = through.remove(n).unwrap_or_default().into_iter()
                .filter_map(|(l, _, place)| (!self.ends_at(l, *n)).then_some((l, place?))).collect();
            // (a line running through both ways on one track is one line there)
            uses.through.sort_unstable();
            uses.through.dedup();
        }
        out
    }

    /// How many lines but `but` use each platform of station `n`, by key: stop there, turn back there or run past it, on
    /// either way.
    pub(crate) fn place_users(&self, n: u32, but: u32) -> [usize; 16] {
        let mut at = super::passing::rail_lines_at(self, &[n]);
        at[0].1.retain(|&l| l != but);
        let mut keys: Vec<(u32, u16)> = at[0].1.iter().map(|&l| {
            let stops = self.line_plats(l).iter().filter(|x| x.0 == n).fold(0, |keys, x| keys | 1u16 << x.2);
            let lists = self.line_runs(l).iter().filter_map(|run| run.last()).filter(|s| s.node == n).fold(0, |keys, s| keys | s.lit);
            (l, stops | lists)
        }).collect();
        for (l, _, place) in self.through_places(&at).remove(&n).unwrap_or_default() {
            if let (Some(place), Some(x)) = (place, keys.iter_mut().find(|x| x.0 == l)) {
                x.1 |= 1 << place;
            }
        }
        std::array::from_fn(|p| keys.iter().filter(|x| x.1 >> p & 1 != 0).count())
    }

    /// Each track a train may arrive at station `n` on from `side`, as its platform and `running_rank`.
    fn ways_in(&self, n: u32, side: u8) -> Vec<(u8, i32)> {
        if !self.node_ok(n) || !self.by_track(n) {
            return vec![];
        }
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
        let mut out = vec![];
        for (e, dir, bit) in ins {
            for t in self.piece_tracks(e).filter(|&t| self.track(t).way & bit != 0) {
                if let Some(place) = self.arrive_place(n, side, t) {
                    out.push((place, self.running_rank(super::net::entry(e, self.track(t).key, dir))));
                }
            }
        }
        out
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
        if self.side_of(tr.piece) { n - 1 - left } else { left }
    }

    /// How a train of `line` arriving at station `n` (`uses` its platforms) from `side` on entry `p` stands to the
    /// platform a stop with no pick aims at: the one fewest other lines run through, then the one fewest stop at, then
    /// the one nearest the running side. `Aimed` where the way has fewer than two platforms.
    pub fn aimed_platform(&self, uses: &PlatUses, n: u32, side: u8, p: PathEntry, line: Option<u32>) -> Aim {
        let ways = uses.ways.get(side as usize).map_or(&[][..], |w| w);
        if ways.iter().all(|w| w.0 == ways[0].0) {
            return Aim::Aimed;
        }
        let Some(place) = self.entry_track(p).and_then(|t| self.arrive_place(n, side, t)) else { return Aim::Aimed };
        let rank = |(place, across): (u8, i32)| {
            let through = uses.through.iter().filter(|x| x.1 == place && Some(x.0) != line).count();
            let stops = uses.stops.iter().filter(|x| (x.1, x.2) == (side, place) && Some(x.0) != line).count();
            (through, stops, across)
        };
        let here = rank((place, self.running_rank(p)));
        match ways.iter().map(|&w| rank(w)).min() {
            Some(best) if best.0 < here.0 => Aim::RunThrough,
            Some(best) if best < here => Aim::Other,
            _ => Aim::Aimed,
        }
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
    pub fn run_plats(&self, e: f64, stops: &[u32], path: &[PathEntry], rules: StopRules, came_in: Option<PathEntry>) -> Vec<(u32, u8, u8)> {
        self.run_places(e, stops, path, rules, came_in).into_iter().filter(|&(s, side, _)| self.side_places(s, side).len() > 1).collect()
    }

    /// Where a run over `stops` (its own order) and `path` stops at stations whose platforms name their tracks:
    /// station, port side and platform key, the first for each station and side. A run's first stop is where it stands
    /// first (`start_stand`, `came_in` the hop it came in on there).
    pub fn run_places(&self, e: f64, stops: &[u32], path: &[PathEntry], rules: StopRules, came_in: Option<PathEntry>) -> Vec<(u32, u8, u8)> {
        let mut out: Vec<(u32, u8, u8)> = vec![];
        if path.is_empty() || !stops.iter().any(|&s| self.node_ok(s) && self.by_track(s)) {
            return out;
        }
        let sn = self.stop_nodes_for(path, stops);
        let Some((at, _)) = self.match_run(&sn.nodes, stops, &self.stop_turns(e, &sn, path), rules, &sn.arr) else { return out };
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
    pub fn platform_misses(&self, e: f64, stops: &[u32], path: &[PathEntry], rules: StopRules) -> Vec<u32> {
        if path.is_empty() || !stops.iter().any(|&s| self.node_ok(s) && self.by_track(s)) {
            return vec![];
        }
        let sn = self.stop_nodes_for(path, stops);
        let Some((at, _)) = self.match_run(&sn.nodes, stops, &self.stop_turns(e, &sn, path), rules, &sn.arr) else { return vec![] };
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
    pub fn run_at_picks(&self, e: f64, stops: &[u32], path: &[PathEntry], rules: StopRules) -> bool {
        rules.plats.is_empty()
            || self.run_plats(e, stops, path, rules, None).iter().all(|&(s, side, place)| picks_at(rules, s)[side as usize].map_or(true, |p| p == place || !self.side_places(s, side).contains(&p)))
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
