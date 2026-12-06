//! T-4772 (stage 2b of notes/T-4758.md): routing aims at platforms. Where a station's platforms name their tracks, a
//! hop of a line arrives on a track with a platform serving the way it comes in: the line's pick there
//! (`LineData::plats`) where it has one and can reach it, else the first platform reached, platforms reached within
//! `PLAT_TIE_S` of it counting as equally quick (the one fewest lines' picks use, then the one nearest the running side).
//! A pick it cannot reach gives way to the serving platform reached nearest it, and a station with no serving platform
//! reachable to the first arrival, as before. A line's stored path wins: its picks follow where it stops (`plats_now`).
//!
//! Everything here goes by the single track a train arrives on and the platform beside it (`stop_point`); the key a
//! pick names a platform by is read in `platform_place` alone, and a track's place across the tracks beside it in
//! `running_rank` and `place_slot` alone.

use super::compile::{WAY_AB, WAY_BA};
use super::net::{path_dir, Network, PathEntry, PlatformId, StopRules};

/// Platforms reached within this long of the first count as equally quick (her 11-29: "maybe 20s"), s.
pub const PLAT_TIE_S: f64 = 20.0;
/// How much longer than the first arrival at a stop a hop looks on for a platform it aims at, s: a detour longer than
/// this to reach a platform is no way to serve it (and keeps a hop's search bounded).
pub const PLAT_REACH_S: f64 = 120.0;

/// A line's platform picks at a hop's two ends, per port side trains arrive by: at `from` read only where the hop starts
/// a run (it stands there first, `first_stop_point`), at `to` where it arrives. T-4929: and the waypoints the hop goes
/// through, in running order (`vias::hop_vias_of`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct HopEnds {
    pub from: [Option<u8>; 2],
    pub to: [Option<u8>; 2],
    /// Required leaving side at `from` when starting a run (`Arrived::None`), matching `Network::leave_side`.
    pub from_side: Option<u8>,
    /// T-3973: the line (`StopRules::line`), as the tracks open only to some lines are searched for it.
    pub line: Option<u32>,
    pub vias: [Option<super::vias::HopVia>; super::vias::MAX_HOP_VIAS],
}

impl HopEnds {
    /// The ends of hop `hop_idx` from `from` to `to` by `rules`' picks; `start`: the hop starts the run.
    pub fn of(rules: StopRules, from: u32, to: u32, hop_idx: usize, start: bool) -> HopEnds {
        HopEnds { from: if start { picks_at(rules, from) } else { [None; 2] }, to: picks_at(rules, to), from_side: None, line: rules.line, vias: super::vias::hop_vias_of(rules.vias, hop_idx as u32) }
    }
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

/// Where a rail line's runs stop (`Network::stops_at`): each run's stations in run 0's order (`way_stops`), and the
/// platforms both runs stop at where a way has two or more (`run_plats`).
#[derive(Clone, Debug, PartialEq)]
pub struct StopsAt {
    fwd: Vec<u32>,
    back: Vec<u32>,
    plats: Vec<(u32, u8, u8)>,
}

impl StopsAt {
    /// The first of the line's stops whose trains stop at another station or platform in `now` (a stop whose
    /// platforms are no longer told apart there counts as none moved).
    pub fn moved_at(&self, now: &StopsAt) -> Option<u32> {
        let station = |a: &[u32], b: &[u32]| a.iter().zip(b).find(|x| x.0 != x.1).map(|x| *x.0);
        let platform = self.plats.iter().find(|x| now.plats.iter().any(|y| (y.0, y.1) == (x.0, x.1) && y.2 != x.2)).map(|x| x.0);
        if self.fwd.len() != now.fwd.len() || self.back.len() != now.back.len() {
            return self.fwd.first().copied();
        }
        station(&self.fwd, &now.fwd).or_else(|| station(&self.back, &now.back)).or(platform)
    }
}

/// Where a hop's search ends at its stop `to` (`Network::find_hop`, `PathTree::path`): fed each entry settled (`tick`)
/// and each arrival at `to` (`offer`) in time order, it says when the search may stop, and `finish` names the arrival.
pub(crate) struct Aim {
    to: u32,
    want: Option<u8>,
    picks: [Option<u8>; 2],
    /// per side, the places of the platforms serving it; None where `to`'s platforms do not name their tracks
    serving: Option<[Vec<u8>; 2]>,
    /// the first arrival (on the side wanted), any track: time, entry, side
    first: Option<(f64, u64, u8)>,
    /// the first arrival at each serving platform: time, side, place, entry
    cands: Vec<(f64, u8, u8, u64)>,
    /// the first arrival at a platform of a side with two or more and no pick, whose leeway is running
    lead: Option<(f64, u8)>,
    hit: Option<(u64, u8)>,
    /// T-3975: relaxed search waits past `PLAT_REACH_S` and never falls back to a non-picked / non-platform track.
    strict: bool,
    /// T-3975: when `strict`, refuse arriving on an unserved side if the other side has a platform (e.g. a terminus).
    must_stop: bool,
}

impl Aim {
    pub(crate) fn new(net: &Network, to: u32, want: Option<u8>, picks: [Option<u8>; 2]) -> Aim {
        let serving = net.by_track(to).then(|| [net.side_places(to, 0), net.side_places(to, 1)]);
        let picks = match &serving {
            Some(s) => [0, 1].map(|k: usize| picks[k].filter(|p| s[k].contains(p))),
            None => [None; 2],
        };
        Aim { to, want, picks, serving, first: None, cands: vec![], lead: None, hit: None, strict: false, must_stop: false }
    }

    pub(crate) fn new_strict(net: &Network, to: u32, want: Option<u8>, picks: [Option<u8>; 2], must_stop: bool) -> Aim {
        let mut a = Aim::new(net, to, want, picks);
        a.strict = true;
        a.must_stop = must_stop;
        a
    }

    /// An entry settled at time `t`: whether the search may stop.
    pub(crate) fn tick(&mut self, net: &Network, t: f64) -> bool {
        if self.hit.is_some() {
            return true;
        }
        if let Some((t0, side)) = self.lead {
            if t > t0 + PLAT_TIE_S {
                self.hit = self.tied(net, t0, side);
                return true;
            }
            return false;
        }
        if self.strict {
            return false;
        }
        self.first.is_some_and(|f| t > f.0 + PLAT_REACH_S)
    }

    /// An arrival at `to` at time `t` from `side` on entry `p`: whether the search may stop.
    pub(crate) fn offer(&mut self, net: &Network, t: f64, side: u8, p: PathEntry) -> bool {
        if self.tick(net, t) {
            return true;
        }
        if self.want.is_some_and(|w| w != side) {
            return false;
        }
        if self.first.is_none() {
            self.first = Some((t, p.raw(), side));
        }
        let Some(serving) = &self.serving else {
            self.hit = Some((p.raw(), side));
            return true;
        };
        let s = &serving[side as usize];
        if s.is_empty() {
            if self.strict && self.must_stop && !serving[1 - side as usize].is_empty() {
                return false;
            }
            // (no platform serves that way: a run passes, as before)
            if self.lead.is_none() {
                self.hit = Some((p.raw(), side));
            }
            return self.lead.is_none();
        }
        let Some(place) = net.entry_track(p).and_then(|tr| net.arrive_place(self.to, side, tr)).filter(|x| s.contains(x)) else { return false };
        if !self.cands.iter().any(|c| (c.1, c.2) == (side, place)) {
            self.cands.push((t, side, place, p.raw()));
        }
        if self.lead.is_some() {
            return false;
        }
        match self.picks[side as usize] {
            Some(want) if want != place => false,
            None if s.len() > 1 => {
                self.lead = Some((t, side));
                false
            }
            _ => {
                self.hit = Some((p.raw(), side));
                true
            }
        }
    }

    /// Whether this aim takes an arrival at `to` on `p` from `side` as the one it ends at, taken alone: on the side wanted and
    /// at a platform it aims at.
    pub(crate) fn takes(mut self, net: &Network, side: u8, p: PathEntry) -> bool {
        self.offer(net, 0.0, side, p);
        if let (Some((t0, lead)), None) = (self.lead, self.hit) {
            self.hit = self.tied(net, t0, lead);
        }
        self.hit.is_some()
    }

    /// The arrival the search ends at, once it has stopped or run out: the entry and its side.
    pub(crate) fn finish(mut self, net: &Network) -> Option<(u64, u8)> {
        if let Some((t0, side)) = self.lead.filter(|_| self.hit.is_none()) {
            self.hit = self.tied(net, t0, side);
        }
        if self.hit.is_some() {
            return self.hit;
        }
        if self.strict && self.serving.is_some() {
            return None;
        }
        // a pick it cannot reach: the serving platform reached nearest it, then the first such; with none, the first arrival
        let near = |c: &(f64, u8, u8, u64)| self.picks[c.1 as usize].map_or(0, |p| (net.place_slot(self.to, c.2) - net.place_slot(self.to, p)).abs());
        let best = self.cands.iter().min_by(|a, b| near(a).cmp(&near(b)).then(a.0.total_cmp(&b.0)));
        best.map(|c| (c.3, c.1)).or(self.first.map(|f| (f.1, f.2)))
    }

    /// Of the platforms of `side` reached within the leeway of `t0`, the one fewest lines' picks use, then the one
    /// nearest the running side, then the first reached.
    fn tied(&self, net: &Network, t0: f64, side: u8) -> Option<(u64, u8)> {
        self.cands
            .iter()
            .filter(|c| c.1 == side && c.0 <= t0 + PLAT_TIE_S)
            .min_by_key(|c| (net.plat_users(self.to, side, c.2), net.running_rank(PathEntry::from_raw(c.3))))
            .map(|c| (c.3, side))
    }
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
        let mut out: Vec<u8> = vec![];
        if !self.node_ok(n) || !self.by_track(n) {
            return out;
        }
        let mut add = |t| {
            if let Some(p) = self.arrive_place(n, side, t) {
                if !out.contains(&p) {
                    out.push(p);
                }
            }
        };
        if let Some((e, _)) = self.anchor_of(n).filter(|a| self.edge_ok(a.0)) {
            let bit = if side == 0 { WAY_AB } else { WAY_BA };
            for t in self.piece_tracks(e).filter(|&t| self.track(t).way & bit != 0) {
                add(t);
            }
            return out;
        }
        let p = &self.node_ports[n as usize];
        for k in (0..p.n as usize).filter(|&k| p.side[k] == side) {
            let c = p.end[k];
            // trains arrive on the tracks running toward the piece's end at the node
            let inn = if c & 1 == 0 { WAY_BA } else { WAY_AB };
            for t in self.piece_tracks(c >> 1).filter(|&t| self.track(t).way & inn != 0) {
                add(t);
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
        match self.anchor_of(n) {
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

    /// T-4772: where a rail line over `stops` and `path` stops, its return run `back` (run 1's stops and path) where it
    /// has one; None where no stop could move to another station or platform (none way-limited, none whose platforms name
    /// their tracks), as `way_stops`' fast path.
    pub fn stops_at(&self, stops: &[u32], path: &[PathEntry], rules: StopRules, picks: &[(u32, u32)], back: Option<(Vec<u32>, Vec<PathEntry>)>) -> Option<StopsAt> {
        if !stops.iter().any(|&s| self.node_ok(s) && (self.way_limited(s) || self.by_track(s) || self.has_sister_pick(picks, stops, s))) {
            return None;
        }
        let (fwd, back_stops) = self.way_stops(stops, path, rules, picks)?;
        let mut plats = self.run_plats(&fwd, path, rules, back.as_ref().and_then(|b| b.1.last().copied()));
        if let Some((own, b)) = back {
            plats.extend(self.run_plats(&own, &b, rules, path.last().copied()).into_iter().map(|(s, side, p)| (s, side + 2, p)));
        }
        Some(StopsAt { fwd, back: back_stops, plats })
    }

    /// `path_serves` (a one-way station's stop passed on its own platform, or a one-way stop the player set arrived at
    /// by its side), and where the line has a pick there for the way `path` arrives, on that platform: a one-way
    /// station is routed through as a stop of its own (`route_legs_with`) when the route through the rest passes it on
    /// another.
    pub fn path_serves_at(&self, path: &[PathEntry], s: u32, rules: StopRules) -> bool {
        if !self.path_serves(path, s, rules.ones) {
            return false;
        }
        let picks = picks_at(rules, s);
        if picks.iter().all(|p| p.is_none()) {
            return true;
        }
        path.iter().filter(|&&p| self.path_nodes(p).1 == s).all(|&p| {
            let Some(side) = self.arrive_side(p) else { return true };
            let Some(want) = picks[side as usize].filter(|w| self.side_places(s, side).contains(w)) else { return true };
            self.entry_track(p).and_then(|t| self.arrive_place(s, side, t)) == Some(want)
        })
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

    /// Line `l`'s platform picks as its path and its return run stop now (`run_plats`), run 0's first: what the
    /// reconcile after an edit and a load sets (notes/T-4758.md "The path wins"). On a 1-stop line with no path yet,
    /// keep valid picks for that stop (T-5140: picking a track on stop #1 of an exact line sticks).
    pub fn plats_now(&self, l: u32) -> Vec<(u32, u8, u8)> {
        let picks = self.line_picks(l);
        if self.line_ok(l) && self.line_stops(l).len() == 1 && self.line_path(l).is_empty() && !self.line_plats(l).is_empty() {
            let kept: Vec<(u32, u8, u8)> = self
                .line_plats(l)
                .iter()
                .copied()
                .filter(|&(s, side, place)| {
                    let sp = self.side_places(s, side);
                    sp.len() > 1 && sp.contains(&place)
                })
                .collect();
            return super::net::tidy_plats(&kept, self.line_stops(l), picks);
        }
        let out: Vec<(u32, u8, u8)> = self.line_places(l).into_iter().filter(|&(s, side, _)| self.side_places(s, side).len() > 1).collect();
        if self.exact_asymmetric(l) {
            if let Some(b) = self.line_back.get(l as usize).and_then(|b| b.as_ref()) {
                let all: Vec<u32> = self.line_stops(l).iter().chain(&b.stops).copied().collect();
                return super::net::tidy_plats(&out, &all, picks);
            }
        }
        super::net::tidy_plats(&out, self.line_stops(l), picks)
    }

    /// Where rail line `l`'s path and its return run stop at stations whose platforms name their tracks (`run_places`),
    /// run 0's first, the first for each station and side.
    pub fn line_places(&self, l: u32) -> Vec<(u32, u8, u8)> {
        if !self.line_ok(l) || self.is_bus(l) || self.is_ferry(l) {
            return vec![];
        }
        let (stops, path, rules, picks) = (self.line_stops(l), self.line_path(l), self.line_rules(l), self.line_picks(l));
        let back_by_track = self.line_back.get(l as usize).and_then(|b| b.as_ref()).is_some_and(|b| b.stops.iter().any(|&s| self.node_ok(s) && self.by_track(s)));
        let pick_by_track = picks.iter().any(|&(_, m)| self.node_ok(m) && self.by_track(m));
        if !back_by_track && !pick_by_track && !stops.iter().any(|&s| self.node_ok(s) && self.by_track(s)) {
            return vec![];
        }
        let fwd_stops = (!picks.is_empty()).then(|| self.way_stops(stops, path, rules, picks).map(|(fwd, _)| fwd)).flatten();
        let back = (!self.runs_once(l, stops, path)).then(|| self.back_run(l)).flatten();
        let mut out = self.run_places(fwd_stops.as_deref().unwrap_or(stops), path, rules, back.as_ref().and_then(|b| b.1.last().copied()));
        if let Some((own, back)) = back {
            for x in self.run_places(&own, &back, rules, path.last().copied()) {
                if !out.iter().any(|y| (y.0, y.1) == (x.0, x.1)) {
                    out.push(x);
                }
            }
        }
        out
    }

    /// Whether the station platform `(station, side, place)` itself still exists, serves `side`, and is open to `open`.
    pub fn exact_plat_exists(&self, (st, side, place): (u32, u8, u8), open: Option<u32>) -> bool {
        self.node_ok(st) && self.is_station(st) && self.side_places(st, side).contains(&place) && self.place_open_to(st, side, place, open)
    }

    /// T-3973, T-5445: whether platform `place` of station `n`, reached from `side`, is on a track open to `open`
    /// (`key_open_to`): an anchor's key on its piece, a by-track node station's slot on the piece trains arrive by.
    /// Open where the track can't be found.
    pub fn place_open_to(&self, n: u32, side: u8, place: u8, open: Option<u32>) -> bool {
        if let Some((e, _)) = self.anchor_of(n) {
            return self.key_open_to(e, place, open);
        }
        let Some((e, slot, _)) = self.place_track(n, side, place) else { return true };
        self.edge_recs[e as usize].recs().get(slot).map_or(true, |r| self.key_open_to(e, r.key, open))
    }

    /// T-5140: the track of platform `place` of by-track station `s` that trains arriving from `side` (0 or 1) stop on,
    /// as (piece, slot, the way bit they arrive on there).
    pub fn place_track(&self, s: u32, side: u8, place: u8) -> Option<(u32, usize, u8)> {
        if side >= 2 || !self.node_ok(s) || !self.by_track(s) {
            return None;
        }
        if let Some((e, _)) = self.anchor_of(s).filter(|a| self.edge_ok(a.0)) {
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

    /// T-4897, T-5202: whether an exact line's stored stop point `(station, side, place)` holds: the platform still
    /// serves that side, open to the line (`open`), and the line's runs stop there (`places`).
    pub fn exact_plat_held(&self, x: (u32, u8, u8), open: Option<u32>, places: &[(u32, u8, u8)]) -> bool {
        self.exact_plat_exists(x, open) && places.contains(&x)
    }

    /// T-4772 / T-5416 §1.6: write each rail line's picked `(side, place)` into its Auto `RunStop`s and sync `line_plats`.
    pub fn keep_plats(&mut self) -> bool {
        let mut any = false;
        for l in 0..self.line_count() as u32 {
            let i = l as usize;
            if !self.line_ok(l) || self.is_bus(l) || self.is_ferry(l) {
                continue;
            }
            // T-5416: a simple line saved before its track made a station one-way (or two-way again) splits it afresh
            let runs = &self.line_runs[i];
            let open = !self.line_exact.get(i).copied().unwrap_or(false) &&!self.line_path(l).is_empty() && !runs[1].is_empty() && !crate::track::runs::exact_closed(&runs[0]);
            if open && !self.exact_asymmetric(l) && self.line_stops(l).iter().any(|&st| crate::track::runs::split_stale(self, runs, st)) {
                let order = self.line_stops(l).to_vec();
                // a saved path the track no longer runs (against a way set since) would split the station as it ran then
                let path = self.line_path(l);
                let runs_now = path.iter().all(|&p| self.edge_ok(crate::track::net::path_edge(p)) && self.entry_d(p).is_some()) && path.windows(2).all(|w| self.steps_on(w[0], w[1]));
                let refilled = crate::track::runs::autofill_with_path(self, runs, &order, self.line_one_way[i], runs_now.then_some(path));
                if refilled != self.line_runs[i] {
                    self.line_ones[i] = crate::track::runs::ones_of(self, &refilled, self.line_one_way[i]);
                    self.line_runs[i] = refilled;
                    any = true;
                }
            }
            let now = self.plats_now(l);
            for &(st, side, place) in &now {
                for run in &mut self.line_runs[i] {
                    for rs in run.iter_mut() {
                        if rs.node == st && !rs.is_pinned() && (rs.side == side || rs.side == crate::track::runs::EXACT_ONLY) {
                            if rs.side != side || rs.place != Some(place) {
                                rs.side = side;
                                rs.place = Some(place);
                                any = true;
                            }
                        }
                    }
                }
            }
            // T-5533 (I2): the picks reach only a side's stops where it has two platforms or more; a line some of whose
            // stops still stand nowhere its path or return run stops has every Auto stop stood where they stop
            if self.stops_off_path(l) {
                let mut runs = self.line_runs[i].clone();
                crate::track::runs::settle_auto(self, &mut runs, &[self.line_path(l).to_vec(), self.back_path(l).unwrap_or_default()]);
                if runs != self.line_runs[i] {
                    self.line_runs[i] = runs;
                    any = true;
                }
            }
            if !self.line_exact.get(i).copied().unwrap_or(false) && self.line_plats.get(i).is_some_and(|v| *v != now) {
                self.line_plats[i] = now;
                any = true;
            }
        }
        any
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
