//! T-3333 (notes/T-3333.md): a rail line run on both pairs of quad track. The player's switch is on
//! the line (`Twin::Parent`); the sim keeps a hidden second line (`Twin::Of`) on the other pair, in step
//! with it inside every edit (`TrackWorld::twin_ops`): at each stop the same station's other platform
//! the line's way where it has one (T-3970, a quad drawn as one piece), else the station beside. Each runs
//! one pair's trains, so the line's stored counts, rates and headways are one pair's while it is
//! split; the app shows the two added up. Capacity, timetables, boarding, money and demand see two
//! ordinary lines.

use crate::track::compile::{WAY_AB, WAY_BA};
use crate::track::net::{PathEntry, StopRules};
use super::geom;
use super::net::{LineData, Network};
use super::platgoal::picks_at;


#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Twin {
    #[default]
    None,
    /// The switch is on. `split`: the twin runs, so this line holds one pair's trains, rates and
    /// headways; otherwise the line runs alone on one pair with the whole line's.
    Parent { split: bool },
    /// The hidden twin of this line.
    Of(u32),
}

/// T-5003: one extra share's planned route (k >= 1; share 0 is the line itself).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShareRoute {
    pub stops: Vec<u32>,
    pub path: Vec<PathEntry>,
    pub plats: Vec<(u32, u8, u8)>,
}

/// T-5003: planned extra shares of a line (`Network::share_plan`): `routes` are the shares
/// (`1..`) that can run (total shares `1 + routes.len()`), `most` is the fewest platforms the
/// line's way at any stop (g6), and `why` explains why fewer than `most` shares (or only 1 when
/// `most < 2`) can run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SharePlan {
    pub routes: Vec<ShareRoute>,
    pub most: u8,
    pub why: Option<Why>,
}

/// Why a line with the switch on cannot run on both pairs (`Network::twin_plan`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Why {
    /// Not a rail line with two stops or more.
    NotRail,
    /// Stop `k` has no other platform the line's way, at its station or a station beside it on another track.
    Stop(usize),
    /// No track joins the stations beside stops `k` and `k + 1` in order.
    Hop(usize),
    /// The stations beside the stops are joined, but trains would turn back elsewhere or find no
    /// way back.
    Route,
    /// The line is built and the track or stations beside it are not.
    Unbuilt,
}

impl Why {
    /// `[kind, index]` for the app: 1 a stop, 2 a hop, 3 the route, 4 unbuilt, 5 not rail.
    pub fn code(self) -> [f64; 2] {
        match self {
            Why::Stop(k) => [1.0, k as f64],
            Why::Hop(k) => [2.0, k as f64],
            Why::Route => [3.0, 0.0],
            Why::Unbuilt => [4.0, 0.0],
            Why::NotRail => [5.0, 0.0],
        }
    }
}

/// A station is on the track beside a stop's when its node is at least this far off the stop's track,
/// ground m: half quad's 8 m between pairs (`wasm::QUAD_SPACING`); a station on the same track is on it.
const BESIDE_MIN_M: f64 = 4.0;
/// And at most this far: quad's pairs are 8 m apart, track drawn beside track 12 m
/// (`beside::BESIDE_SPACING`).
const BESIDE_MAX_M: f64 = 16.0;
/// The most the station's heading and the stop's track there may differ by (either way along).
const BESIDE_SIN: f64 = 0.1;
/// How many pieces of the stop's track either way are looked along for a station beside it: a
/// complex's platforms reach a few hundred metres at most, and pieces end at joints and stations.
const BESIDE_HOPS: usize = 8;

impl Network {
    pub fn line_twin_of(&self, l: u32) -> Twin {
        self.line_twin.get(l as usize).copied().unwrap_or_default()
    }

    /// T-5003: `(parent, k)` if line slot `l` is derived share `k` (`1..`) of player line `parent`.
    pub fn line_share_of(&self, l: u32) -> Option<(u32, u8)> {
        self.line_share.get(l as usize).copied().flatten()
    }

    /// T-5003: whether line slot `l` is a derived share row.
    pub fn is_share(&self, l: u32) -> bool {
        self.line_share_of(l).is_some()
    }

    /// T-5003: every live player line (skipping hidden twins and derived share rows).
    pub fn player_lines(&self) -> impl Iterator<Item = u32> + '_ {
        (0..self.line_count() as u32).filter(|&l| self.line_ok(l) && !self.is_twin(l))
    }

    /// T-5003: stored share count of player line `l` (0 = switch off, 1 = on running alone, P >= 2 = split over P shares).
    pub fn line_share_n(&self, l: u32) -> u8 {
        if self.is_share(l) {
            return 0;
        }
        let n = self.line_share_count.get(l as usize).copied().unwrap_or(0);
        if n > 0 {
            return n;
        }
        match self.line_twin_of(l) {
            Twin::Parent { split: true } => 2,
            Twin::Parent { split: false } => 1,
            _ => 0,
        }
    }

    /// T-5003: the share divisor/multiplier for whole-line vs per-share counts and headways on line `l`.
    pub fn share_div(&self, l: u32) -> u32 {
        if self.shares_on {
            self.line_share_n(l).max(1) as u32
        } else if self.line_twin_of(l) == (Twin::Parent { split: true }) {
            2
        } else {
            1
        }
    }

    /// T-5003: if line `l` is a derived share or hidden twin, `(parent, k, total_shares)` so its
    /// departures are pinned `k / total_shares` of its parent's headway after its parent.
    pub fn share_slot_of(&self, l: u32) -> Option<(u32, u8, u8)> {
        if let Some((p, k)) = self.line_share_of(l) {
            let n = self.line_shares(p).len().max(2) as u8;
            return Some((p, k, n));
        }
        match self.line_twin_of(l) {
            Twin::Of(p) => Some((p, 1, 2)),
            _ => None,
        }
    }

    /// The twin line of parent `l`, if one is made (when `shares_on`, share 1's slot).
    pub fn twin_line(&self, l: u32) -> Option<u32> {
        if self.shares_on {
            return self.line_shares(l).get(1).copied();
        }
        (0..self.line_count() as u32).find(|&t| self.line_ok(t) && self.line_twin_of(t) == Twin::Of(l))
    }

    /// The lines whose figures add up to line `l`'s, itself first, then its shares in order (T-5001, T-5003).
    pub fn line_shares(&self, l: u32) -> Vec<u32> {
        if self.shares_on {
            let mut extra: Vec<(u8, u32)> = (0..self.line_count() as u32)
                .filter_map(|t| {
                    if !self.line_ok(t) {
                        return None;
                    }
                    self.line_share_of(t).filter(|&(p, _)| p == l).map(|(_, k)| (k, t))
                })
                .collect();
            extra.sort_unstable_by_key(|x| x.0);
            return std::iter::once(l).chain(extra.into_iter().map(|x| x.1)).collect();
        }
        std::iter::once(l).chain(self.twin_line(l)).collect()
    }

    /// The player's line that `l` belongs to: its parent when `l` is a hidden twin or derived share, else `l` itself (T-3335, T-5003).
    pub fn line_parent(&self, l: u32) -> u32 {
        if let Some((p, _)) = self.line_share_of(l) {
            return p;
        }
        match self.line_twin_of(l) {
            Twin::Of(p) => p,
            _ => l,
        }
    }

    /// The stop node(s) of share `share` matching stop node `node` of line `line` (T-3335): `[node]` for the
    /// line itself, else every stop of `share` at the same index as `node` in `line`'s stops (deduplicated).
    pub fn share_stop_nodes(&self, line: u32, share: u32, node: u32) -> Vec<u32> {
        if share == line {
            return vec![node];
        }
        if !self.line_ok(line) || !self.line_ok(share) {
            return vec![];
        }
        let (ls, ss) = (self.line_stops(line), self.line_stops(share));
        let mut out = vec![];
        for (i, &s) in ls.iter().enumerate() {
            if s == node {
                if let Some(&n) = ss.get(i) {
                    if !out.contains(&n) {
                        out.push(n);
                    }
                }
            }
        }
        out
    }

    /// Whether `l` is a hidden twin or derived share row.
    pub fn is_twin(&self, l: u32) -> bool {
        matches!(self.line_twin_of(l), Twin::Of(_)) || self.is_share(l)
    }

    /// The station beside station `n` on another track (T-3356): of the stations in `n`'s complex,
    /// of its family of track (rail or tram), the nearest whose node lies on a track running beside
    /// `n`'s (4 to 16 m off it and parallel there), or with `n` on a track beside its own.
    pub fn station_beside(&self, n: u32) -> Option<u32> {
        if !self.node_ok(n) || self.platform_len(n) == 0 || self.trackless(n) {
            return None;
        }
        let i = n as usize;
        let family = self.node_kind(n).spec().family;
        let mut best: Option<(u32, f64)> = None;
        for m in self.complex_of(n) {
            let j = m as usize;
            if m == n || self.trackless(m) || self.node_kind(m).spec().family != family {
                continue;
            }
            let d = crate::track::frame::wrap_dx(self.node_x[j] - self.node_x[i]).hypot(self.node_y[j] - self.node_y[i]);
            if best.is_some_and(|b| b.1 <= d) || !(self.on_track_beside(n, m) || self.on_track_beside(m, n)) {
                continue;
            }
            best = Some((m, d));
        }
        best.map(|b| b.0)
    }

    /// Whether station `m`'s node lies on a track beside the track through station `n`: 4 to 16 m off
    /// it, parallel there, within `BESIDE_HOPS` pieces of `n` either way.
    fn on_track_beside(&self, n: u32, m: u32) -> bool {
        let j = m as usize;
        let (x, y, th) = (self.node_x[j], self.node_y[j], self.node_heading[j]);
        let k = self.k_at(y);
        // the pieces to look along from `n`: from its track ends, or an anchor's piece both ways (T-4037)
        let starts: Vec<(u32, u32)> = match self.anchor_of(n) {
            Some((e, _)) => vec![(e, self.edge_a[e as usize]), (e, self.edge_b[e as usize])],
            None => self.node_ports[n as usize].ends().iter().map(|&c| (c >> 1, n)).collect(),
        };
        for (e0, from0) in starts {
            let (mut e, mut from) = (e0, from0);
            for _ in 0..BESIDE_HOPS {
                let (s, dist) = self.project(e, x, y);
                let d = dist / k;
                if (BESIDE_MIN_M..=BESIDE_MAX_M).contains(&d) && (geom::pos_at(self.edge_pieces(e), s).2 - th).sin().abs() <= BESIDE_SIN {
                    return true;
                }
                // on through a plain piece end to the next piece
                let to = if self.edge_a[e as usize] == from { self.edge_b[e as usize] } else { self.edge_a[e as usize] };
                let ends = self.node_ports[to as usize].ends();
                if ends.len() != 2 {
                    break;
                }
                let Some(&next) = ends.iter().find(|&&c2| c2 >> 1 != e) else { break };
                (e, from) = (next >> 1, to);
            }
        }
        false
    }



    /// The twin's stops, path and platform picks for line `l`: at each stop, the same station where every way the line
    /// stops there has another platform (T-3970: `next_platforms`), else the station beside it; joined in order the way
    /// any line's are (`route_hops`), turning back where it does, with a way back, stopping at the platforms picked
    /// both ways, and built where `l` is. The picks are the ones the twin's runs then stop at (as `plats_now` reads them).
    #[allow(clippy::type_complexity)]
    pub fn twin_plan(&self, l: u32) -> Result<(Vec<u32>, Vec<PathEntry>, Vec<(u32, u8, u8)>), Why> {
        let i = l as usize;
        if !self.line_ok(l) || self.line_bus[i].is_some() || self.line_ferry[i].is_some() {
            return Err(Why::NotRail);
        }
        let stops = self.line_stops(l);
        if stops.len() < 2 || self.line_path(l).is_empty() {
            return Err(Why::NotRail);
        }
        // T-3970: where the line stops now, read only where a stop has several platforms a way (an old two-pair quad's
        // stations have one each)
        let own = if stops.iter().any(|&s| (0..2).any(|side| self.side_places(s, side).len() > 1)) { self.line_places(l) } else { vec![] };
        let mut twin = Vec::with_capacity(stops.len());
        let mut plats: Vec<(u32, u8, u8)> = vec![];
        // T-3332, T-4765: a twin serves the same ways (a one-track station's the same one way)
        let ways = |n: u32| self.served_ways(n);
        for (k, &s) in stops.iter().enumerate() {
            if let Some(next) = self.next_platforms(s, &own) {
                twin.push(s);
                plats.extend(next);
                continue;
            }
            match self.station_beside(s) {
                Some(t) if !stops.contains(&t) && ways(t) == ways(s) => twin.push(t),
                _ => return Err(Why::Stop(k)),
            }
        }
        // T-4772 (b5): at a station beside, the twin aims at its own platform picks, which follow its path as any line's do
        if let Some(t) = self.twin_line(l) {
            for &x in self.line_plats(t) {
                if !stops.contains(&x.0) && twin.contains(&x.0) && !plats.iter().any(|y| (y.0, y.1) == (x.0, x.1)) {
                    plats.push(x);
                }
            }
        }
        // the line's one-way stops at the stations the twin shares; no waypoints (`set_line` strips a twin's)
        let ones: Vec<(u32, u8)> = self.line_ones(l).iter().copied().filter(|x| twin.contains(&x.0)).collect();
        let rules = StopRules { ones: &ones, plats: &plats, vias: &[], line: Some(l), run: 0 };
        let path = self.route_hops(&twin, rules).map_err(Why::Hop)?;
        let once = self.line_runs_once(l);
        if self.check_route_with(l, &twin, &path, once, rules, &[]).is_err() {
            return Err(Why::Route);
        }
        if self.stop_reversals(&path).len() != self.stop_reversals(self.line_path(l)).len() {
            return Err(Why::Route);
        }
        let built = path.iter().all(|&p| self.entry_built(p)) && twin.iter().all(|&s| self.station_built(s));
        if self.line_constructed(l) && !built {
            return Err(Why::Unbuilt);
        }
        // (a pick out of reach is no error to the routing, which then stops elsewhere)
        let plats = if plats.is_empty() { plats } else { self.twin_stops_at(&twin, &path, rules, once).map_err(|k| Why::Hop(k.saturating_sub(1)))? };
        Ok((twin, path, plats))
    }

    /// T-3970: the platforms a share of a line's trains beside its own stops at at stop station `s`, for every way the
    /// line stops there (`own`, its `line_places`): the next platform that way across the tracks after the line's, in
    /// slot order and round; None where the line stops there a way only one platform serves, or not by track.
    fn next_platforms(&self, s: u32, own: &[(u32, u8, u8)]) -> Option<Vec<(u32, u8, u8)>> {
        let mut out = vec![];
        for &(_, side, place) in own.iter().filter(|x| x.0 == s) {
            let mut places = self.side_places(s, side);
            if places.len() < 2 {
                return None;
            }
            places.sort_by_key(|&p| self.place_slot(s, p));
            let k = places.iter().position(|&p| p == place)?;
            out.push((s, side, places[(k + 1) % places.len()]));
        }
        (!out.is_empty()).then_some(out)
    }

    /// T-3970: where a twin over `stops` and `path` stops, run 0 and its return, at stations with two or more platforms a
    /// way (as `plats_now` will read its picks); Err(k) where a run stops at stop `k` on another platform than
    /// `rules` picks there.
    fn twin_stops_at(&self, stops: &[u32], path: &[PathEntry], rules: StopRules, once: bool) -> Result<Vec<(u32, u8, u8)>, usize> {
        let back = if once { None } else { self.back_run_of(stops, path, rules) };
        let mut out: Vec<(u32, u8, u8)> = vec![];
        for (st, p) in std::iter::once((stops, path)).chain(back.as_ref().map(|b| (&b.0[..], &b.1[..]))) {
            for (s, side, place) in self.run_places(st, p, rules) {
                if picks_at(rules, s)[side as usize].is_some_and(|w| w != place) {
                    return Err(stops.iter().position(|&x| x == s).unwrap_or(0));
                }
                if !out.iter().any(|y| (y.0, y.1) == (s, side)) && self.side_places(s, side).len() > 1 {
                    out.push((s, side, place));
                }
            }
        }
        Ok(super::net::tidy_plats(&out, stops, &[]))
    }

    /// Why line `l`, its switch on, runs on fewer tracks than its stops allow; None when all shares
    /// run or the switch is off.
    pub fn twin_why(&self, l: u32) -> Option<Why> {
        if self.shares_on {
            return if self.line_share_n(l) == 0 { None } else { self.share_plan(l).why };
        }
        match self.line_twin_of(l) {
            Twin::Parent { split: false } => self.twin_plan(l).err(),
            _ => None,
        }
    }

    /// T-5003: platforms at stop node `n` serving `side` on tracks open to `line` (T-3973 purpose),
    /// where `n`'s platforms name their tracks.
    fn side_places_for(&self, n: u32, side: u8, line: u32) -> Vec<u8> {
        let mut out: Vec<u8> = vec![];
        if !self.node_ok(n) || !self.by_track(n) {
            return out;
        }
        let open = |t: super::compile::TrackId| {
            if self.only_sets.is_empty() {
                return true;
            }
            let only = self.track(t).only;
            only == 0 || self.only_lines(only).binary_search(&line).is_ok()
        };
        let mut add = |t| {
            if !open(t) {
                return;
            }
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
            let inn = if c & 1 == 0 { WAY_BA } else { WAY_AB };
            for t in self.piece_tracks(c >> 1).filter(|&t| self.track(t).way & inn != 0) {
                add(t);
            }
        }
        out
    }

    /// T-5003: travel heading of a train arriving at stop node `n` from `side` (0 or 1), radians.
    fn stop_side_heading(&self, n: u32, side: u8) -> Option<f64> {
        if let Some((e, mid)) = self.anchor_of(n).filter(|a| self.edge_ok(a.0)) {
            let th = geom::pos_at(self.edge_pieces(e), mid.clamp(0.0, self.edge_len[e as usize])).2;
            return Some(th + side as f64 * std::f64::consts::PI);
        }
        if self.node_ok(n) {
            return Some(self.node_heading[n as usize] + side as f64 * std::f64::consts::PI);
        }
        None
    }

    /// T-5003 (notes/T-4986.md "The data shape" & call 3): plan up to P - 1 extra shares for line `l`,
    /// where P (`most`) is the fewest platforms serving the line's way at any of its stops across
    /// every stop node of the station (T-4827) or a station beside on an old two-pair quad. Tracks
    /// whose purpose closes them to `l` are skipped (T-3973). When some shares cannot route, returns
    /// the shares that can along with the first refusal reason (call 3).
    pub fn share_plan(&self, l: u32) -> SharePlan {
        let i = l as usize;
        if !self.line_ok(l) || self.is_twin(l) || self.line_bus[i].is_some() || self.line_ferry[i].is_some() {
            return SharePlan { routes: vec![], most: 1, why: Some(Why::NotRail) };
        }
        let stops = self.line_stops(l);
        if stops.len() < 2 || self.line_path(l).is_empty() {
            return SharePlan { routes: vec![], most: 1, why: Some(Why::NotRail) };
        }
        let own = self.line_places(l);
        let mut per_stop: Vec<Vec<Option<(u32, Vec<(u32, u8, u8)>)>>> = Vec::with_capacity(stops.len());
        let mut open_counts: Vec<usize> = Vec::with_capacity(stops.len());
        for (k, &s) in stops.iter().enumerate() {
            let mut slots: Vec<Option<(u32, Vec<(u32, u8, u8)>)>> = vec![Some((s, vec![]))];
            let mut open_count: usize = 1;
            let own_at_s: Vec<(u8, u8)> = own.iter().filter(|x| x.0 == s).map(|x| (x.1, x.2)).collect();
            if !own_at_s.is_empty() {
                let mut per_side: Vec<(u8, Vec<u8>, Vec<u8>, usize)> = Vec::with_capacity(own_at_s.len());
                let mut ok = true;
                for &(side, place) in &own_at_s {
                    let mut all_places = self.side_places(s, side);
                    all_places.sort_by_key(|&p| self.place_slot(s, p));
                    let open_places = self.side_places_for(s, side, l);
                    if let Some(pos) = all_places.iter().position(|&p| p == place) {
                        per_side.push((side, all_places, open_places, pos));
                    } else {
                        ok = false;
                        break;
                    }
                }
                if ok && !per_side.is_empty() {
                    let n_self_open = per_side.iter().map(|x| x.2.len()).min().unwrap_or(1);
                    open_count += n_self_open.saturating_sub(1);
                    let n_self_all = per_side.iter().map(|x| x.1.len()).min().unwrap_or(1);
                    for step in 1..n_self_all {
                        let mut picks = Vec::with_capacity(per_side.len());
                        let mut all_open = true;
                        for (side, all_places, open_places, pos) in &per_side {
                            let picked = all_places[(pos + step) % all_places.len()];
                            if !open_places.contains(&picked) {
                                all_open = false;
                                break;
                            }
                            picks.push((s, *side, picked));
                        }
                        slots.push(all_open.then_some((s, picks)));
                    }
                }
            }
            let family = self.node_kind(s).spec().family;
            let ways_s = self.served_ways(s);
            let mut extra_nodes: Vec<u32> = vec![];
            if let Some(st) = self.station_of(s) {
                for &m in self.station_nodes(st) {
                    if m != s && !stops.contains(&m) && self.node_ok(m) && !self.trackless(m) && self.node_kind(m).spec().family == family {
                        extra_nodes.push(m);
                    }
                }
            }
            if extra_nodes.is_empty() && open_count == 1 {
                if let Some(t) = self.station_beside(s) {
                    if !stops.contains(&t) && self.served_ways(t) == ways_s {
                        extra_nodes.push(t);
                    }
                }
            }
            for m in extra_nodes {
                if self.by_track(m) && !own_at_s.is_empty() {
                    let mut per_side: Vec<(u8, Vec<u8>, Vec<u8>)> = Vec::with_capacity(own_at_s.len());
                    let mut ok = true;
                    for &(side_s, _) in &own_at_s {
                        let Some(th_s) = self.stop_side_heading(s, side_s) else {
                            ok = false;
                            break;
                        };
                        let side_m = [0u8, 1].into_iter().find(|&sm| {
                            self.stop_side_heading(m, sm).is_some_and(|th_m| (th_m - th_s).cos() > 0.5)
                        });
                        let Some(sm) = side_m else {
                            ok = false;
                            break;
                        };
                        let mut all_places = self.side_places(m, sm);
                        all_places.sort_by_key(|&p| self.place_slot(m, p));
                        let open_places = self.side_places_for(m, sm, l);
                        if open_places.is_empty() {
                            ok = false;
                            break;
                        }
                        per_side.push((sm, all_places, open_places));
                    }
                    if ok && !per_side.is_empty() {
                        let n_m_open = per_side.iter().map(|x| x.2.len()).min().unwrap_or(0);
                        open_count += n_m_open;
                        let n_m_all = per_side.iter().map(|x| x.1.len()).min().unwrap_or(0);
                        for step in 0..n_m_all {
                            let mut picks = vec![];
                            let mut all_open = true;
                            for (sm, all_places, open_places) in &per_side {
                                let picked = all_places[step];
                                if !open_places.contains(&picked) {
                                    all_open = false;
                                    break;
                                }
                                if all_places.len() > 1 {
                                    picks.push((m, *sm, picked));
                                }
                            }
                            slots.push(all_open.then_some((m, picks)));
                        }
                    }
                } else if self.served_ways(m) == ways_s {
                    open_count += 1;
                    slots.push(Some((m, vec![])));
                }
            }
            if open_count < 2 {
                return SharePlan { routes: vec![], most: 1, why: Some(Why::Stop(k)) };
            }
            open_counts.push(open_count);
            per_stop.push(slots);
        }
        let most = open_counts.into_iter().min().unwrap_or(1).min(u8::MAX as usize) as u8;
        let max_steps = per_stop.iter().map(|v| v.len()).min().unwrap_or(1);
        let once = self.line_runs_once(l);
        let own_revs = self.stop_reversals(self.line_path(l)).len();
        let built_l = self.line_constructed(l);
        let mut routes = Vec::with_capacity(most.saturating_sub(1) as usize);
        let mut why = None;
        for step in 1..max_steps {
            if 1 + routes.len() >= most as usize {
                break;
            }
            let mut s_stops = Vec::with_capacity(stops.len());
            let mut s_plats: Vec<(u32, u8, u8)> = vec![];
            let mut step_open = true;
            for stop_slots in &per_stop {
                let Some((node, picks)) = &stop_slots[step] else {
                    step_open = false;
                    break;
                };
                s_stops.push(*node);
                for &pk in picks {
                    if !s_plats.iter().any(|y| (y.0, y.1) == (pk.0, pk.1)) {
                        s_plats.push(pk);
                    }
                }
            }
            if !step_open {
                continue;
            }
            let ones: Vec<(u32, u8)> = self.line_ones(l).iter().copied().filter(|x| s_stops.contains(&x.0)).collect();
            let rules = StopRules { ones: &ones, plats: &s_plats, vias: &[], line: Some(l), run: 0 };
            let res = (|| -> Result<ShareRoute, Why> {
                let path = self.route_hops(&s_stops, rules).map_err(Why::Hop)?;
                if self.check_route_with(l, &s_stops, &path, once, rules, &[]).is_err() {
                    return Err(Why::Route);
                }
                if self.stop_reversals(&path).len() != own_revs {
                    return Err(Why::Route);
                }
                let built = path.iter().all(|&p| self.entry_built(p)) && s_stops.iter().all(|&s| self.station_built(s));
                if built_l && !built {
                    return Err(Why::Unbuilt);
                }
                let plats = if s_plats.is_empty() {
                    vec![]
                } else {
                    self.twin_stops_at(&s_stops, &path, rules, once).map_err(|k| Why::Hop(k.saturating_sub(1)))?
                };
                Ok(ShareRoute { stops: s_stops.clone(), path, plats })
            })();
            match res {
                Ok(route) => routes.push(route),
                Err(w) => {
                    if why.is_none() {
                        why = Some(w);
                    }
                }
            }
        }
        if 1 + routes.len() >= most as usize {
            why = None;
        }
        SharePlan { routes, most, why }
    }
}

/// T-5003: rescale a line's stored per-share counts, rates and headways from `from` shares to `to`
/// shares (whole-line count kept, rounded up to a multiple of `to`, notes/T-4986.md call 2).
pub fn rescale_shares(d: &mut LineData, from: u8, to: u8) {
    if from == to || from == 0 || to == 0 {
        return;
    }
    let (f, t) = (from as u32, to as u32);
    let count = |x: u32| (x * f).div_ceil(t);
    let head = |h: u32| ((h as u64 * t as u64) / f as u64) as u32;
    let rate = |r: f32| r * (from as f32) / (to as f32);
    d.trains = d.trains.map(|v| v.map(count));
    if let Some(c) = &mut d.weekend.counts { *c = c.map(count); }
    d.weekend.headways = d.weekend.headways.map(head);
    d.tph = d.tph.map(rate);
    d.auto = d.auto.map(|a| a.map(head));
    let x = &mut d.x;
    (x.trains, x.weekend_counts, x.weekend_headways) = (x.trains.map(count), x.weekend_counts.map(count), x.weekend_headways.map(head));
    (x.tph, x.auto) = (x.tph.map(rate), x.auto.map(head));
}

/// One pair's trains from the whole line's: half each, an odd count rounding up (as a loop's
/// two directions, T-798), a headway twice as long.
pub fn halve(d: &mut LineData) {
    d.trains = d.trains.map(|t| t.map(|x| x.div_ceil(2)));
    // T-3521: weekend counts set by hand are one pair's too, or each pair would run the whole line's
    if let Some(c) = &mut d.weekend.counts { *c = c.map(|x| x.div_ceil(2)); }
    d.weekend.headways = d.weekend.headways.map(|h| h * 2);
    d.tph = d.tph.map(|t| t / 2.0);
    d.auto = d.auto.map(|a| a.map(|h| h * 2));
    // T-3542: the midday and afternoon rows alike
    let x = &mut d.x;
    (x.trains, x.weekend_counts, x.weekend_headways) = (x.trains.map(|v| v.div_ceil(2)), x.weekend_counts.map(|v| v.div_ceil(2)), x.weekend_headways.map(|h| h * 2));
    (x.tph, x.auto) = (x.tph.map(|t| t / 2.0), x.auto.map(|h| h * 2));
}

/// The whole line's trains from one pair's: `halve` undone (an odd count stays even).
pub fn double(d: &mut LineData) {
    d.trains = d.trains.map(|t| t.map(|x| x * 2));
    if let Some(c) = &mut d.weekend.counts { *c = c.map(|x| x * 2); }
    d.weekend.headways = d.weekend.headways.map(|h| h / 2);
    d.tph = d.tph.map(|t| t * 2.0);
    d.auto = d.auto.map(|a| a.map(|h| h / 2));
    let x = &mut d.x;
    (x.trains, x.weekend_counts, x.weekend_headways) = (x.trains.map(|v| v * 2), x.weekend_counts.map(|v| v * 2), x.weekend_headways.map(|h| h / 2));
    (x.tph, x.auto) = (x.tph.map(|t| t * 2.0), x.auto.map(|h| h / 2));
}

/// The twin line's data for `parent` (its data now) on `stops`, `path` and platform picks `plats` (`twin_plan`),
/// keeping `was` (the twin as it stands) where the settle owns a figure: a headway line's counts, every rate.
pub fn twin_data(parent: u32, p: &LineData, stops: Vec<u32>, path: Vec<PathEntry>, plats: Vec<(u32, u8, u8)>, was: Option<&LineData>) -> LineData {
    let mut d = p.clone();
    // T-4013: the twin's stop beside each of the line's lets riders on and off as the line's does
    if stops.len() == p.stops.len() {
        d.only = p.only.iter().flat_map(|&(s, k)| p.stops.iter().zip(&stops).filter(move |x| *x.0 == s).map(move |x| (*x.1, k))).collect();
        d.only.dedup();
    }
    d.stops = stops;
    d.path = path;
    d.group = 0;
    d.group_name = String::new();
    d.group_look = Default::default();
    d.outer.clear();
    d.hand = false;
    d.exact = false;
    d.twin = Twin::Of(parent);
    // T-3960: the parent's picks name stations on its own pair; the twin's stops take none (a one-track station's
    // other way passes on the twin). T-3970: its platform picks are its own, the other platforms of stations it shares
    d.picks.clear();
    d.plats = plats;
    // T-4929: and no waypoints, which set_line strips from a twin
    d.vias.clear();
    if let Some(w) = was {
        d.tph = w.tph;
        d.x.tph = w.x.tph;
        if p.auto.is_some() && w.auto.is_some() {
            d.trains = w.trains;
            d.x.trains = w.x.trains;
        }
    }
    d
}

/// T-5003: a derived share slot's `LineData` for `parent`, identical to `twin_data` except `d.twin`
/// is `Twin::None` (share identity lives in `Network::line_share`, outside `LineData`).
pub fn share_data(parent: u32, p: &LineData, stops: Vec<u32>, path: Vec<PathEntry>, plats: Vec<(u32, u8, u8)>, was: Option<&LineData>) -> LineData {
    let mut d = twin_data(parent, p, stops, path, plats, was);
    d.twin = Twin::None;
    d
}
