//! T-4986 (notes/T-4986.md): a rail line run on every parallel track. The player's switch stores the
//! share count on the line (`Network::line_share_count`: 0 off, 1 on running alone, P >= 2 split over
//! P shares); the sim derives P - 1 hidden service rows (`Network::line_share`) at the end of every
//! edit, undo, redo, load and running-side flip (`TrackWorld::sync_shares`), outside the undo history.
//! Each share runs one equal part of the line's trains, pinned `k / P` of a headway after the line.
//! Capacity, timetables, boarding, money and demand see ordinary service lines; exports sum them back.

use crate::track::compile::{WAY_AB, WAY_BA};
use crate::track::net::{PathEntry, StopRules};
use super::geom;
use super::net::{LineData, Network};
use super::platgoal::picks_at;

/// One extra share's planned route (`k >= 1`; share 0 is the line itself).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShareRoute {
    pub stops: Vec<u32>,
    pub path: Vec<PathEntry>,
    pub plats: Vec<(u32, u8, u8)>,
}

/// Planned extra shares of a line (`Network::share_plan`): `routes` are the shares (`1..`) that can
/// run (total shares `1 + routes.len()`), `most` is the fewest platforms the line's way at any stop,
/// and `why` explains why fewer than `most` shares (or only 1 when `most < 2`) can run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SharePlan {
    pub routes: Vec<ShareRoute>,
    pub most: u8,
    pub why: Option<Why>,
}

/// Why a line with the switch on cannot run on all available tracks (`Network::share_plan`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Why {
    /// Not a rail line with two stops or more.
    NotRail,
    /// Stop `k` has no other platform the line's way, at its station or a station beside it on another track.
    Stop(usize),
    /// No track joins the stops for another share at hop `k` (`k` to `k + 1`).
    Hop(usize),
    /// Another track joins the stops, but trains would turn back elsewhere or find no way back.
    Route,
    /// The line is built and the other tracks or stations are not.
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
    /// `(parent, k)` if line slot `l` is derived share `k` (`1..`) of player line `parent`.
    pub fn line_share_of(&self, l: u32) -> Option<(u32, u8)> {
        self.line_share.get(l as usize).copied().flatten()
    }

    /// Whether line slot `l` is a derived share row.
    pub fn is_share(&self, l: u32) -> bool {
        self.line_share_of(l).is_some()
    }

    /// Every live player line (skipping derived share rows).
    pub fn player_lines(&self) -> impl Iterator<Item = u32> + '_ {
        (0..self.line_count() as u32).filter(|&l| self.line_ok(l) && !self.is_share(l))
    }

    /// Stored share count of player line `l` (0 = switch off, 1 = on running alone, P >= 2 = split over P shares).
    pub fn line_share_n(&self, l: u32) -> u8 {
        if self.is_share(l) {
            return 0;
        }
        self.line_share_count.get(l as usize).copied().unwrap_or(0)
    }

    /// The share divisor/multiplier for whole-line vs per-share counts and headways on line `l`.
    pub fn share_div(&self, l: u32) -> u32 {
        self.line_share_n(l).max(1) as u32
    }

    /// If line `l` is a derived share, `(parent, k, total_shares)` so its departures are pinned
    /// `k / total_shares` of its parent's headway after its parent.
    pub fn share_slot_of(&self, l: u32) -> Option<(u32, u8, u8)> {
        let (p, k) = self.line_share_of(l)?;
        let n = self.line_shares(p).len().max(2) as u8;
        Some((p, k, n))
    }

    /// The lines whose figures add up to line `l`'s, itself first, then its shares in order.
    pub fn line_shares(&self, l: u32) -> Vec<u32> {
        let mut extra: Vec<(u8, u32)> = (0..self.line_count() as u32)
            .filter_map(|t| {
                if !self.line_ok(t) {
                    return None;
                }
                self.line_share_of(t).filter(|&(p, _)| p == l).map(|(_, k)| (k, t))
            })
            .collect();
        extra.sort_unstable_by_key(|x| x.0);
        std::iter::once(l).chain(extra.into_iter().map(|x| x.1)).collect()
    }

    /// The player's line that `l` belongs to: its parent when `l` is a derived share, else `l` itself.
    pub fn line_parent(&self, l: u32) -> u32 {
        self.line_share_of(l).map_or(l, |(p, _)| p)
    }

    /// The stop node(s) of share `share` matching stop node `node` of line `line`: `[node]` for the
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

    /// Where a share over `stops` and `path` stops, run 0 and its return, at stations with two or more
    /// platforms a way (as `plats_now` will read its picks); Err(k) where a run stops at stop `k` on
    /// another platform than `rules` picks there.
    fn share_stops_at(&self, stops: &[u32], path: &[PathEntry], rules: StopRules, once: bool) -> Result<Vec<(u32, u8, u8)>, usize> {
        let back = if once { None } else { self.back_run_of(stops, path, rules) };
        let mut out: Vec<(u32, u8, u8)> = vec![];
        let back_in = back.as_ref().and_then(|b| b.1.last().copied());
        let runs = std::iter::once((stops, path, back_in)).chain(back.as_ref().map(|b| (&b.0[..], &b.1[..], path.last().copied())));
        for (st, p, came_in) in runs {
            for (s, side, place) in self.run_places(st, p, rules, came_in) {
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
    pub fn share_why(&self, l: u32) -> Option<Why> {
        if self.line_share_n(l) == 0 {
            None
        } else {
            self.share_plan(l).why
        }
    }

    /// Platforms at stop node `n` serving `side` on tracks open to `line` (T-3973 purpose),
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

    /// Travel heading of a train arriving at stop node `n` from `side` (0 or 1), radians.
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

    /// Plan up to P - 1 extra shares for line `l`, where P (`most`) is the fewest platforms serving
    /// the line's way at any of its stops across every stop node of the station (T-4827) or a station
    /// beside on an old two-pair quad. Tracks whose purpose closes them to `l` are skipped (T-3973).
    /// When some shares cannot route, returns the shares that can along with the first refusal reason.
    pub fn share_plan(&self, l: u32) -> SharePlan {
        let i = l as usize;
        if !self.line_ok(l) || self.is_share(l) || self.line_bus[i].is_some() || self.line_ferry[i].is_some() {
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
                    self.share_stops_at(&s_stops, &path, rules, once).map_err(|k| Why::Hop(k.saturating_sub(1)))?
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

/// Rescale a line's stored per-share counts, rates and headways from `from` shares to `to` shares
/// (whole-line count kept, rounded up to a multiple of `to`).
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

/// A derived share slot's `LineData` for `parent` (its data now) on `stops`, `path` and platform
/// picks `plats` (`share_plan`), keeping `was` (the share as it stands) where the settle owns a
/// figure: a headway line's counts, every rate.
pub fn share_data(p: &LineData, stops: Vec<u32>, path: Vec<PathEntry>, plats: Vec<(u32, u8, u8)>, was: Option<&LineData>) -> LineData {
    let mut d = p.clone();
    // T-4013: each share's stop lets riders on and off as the line's stop at that index does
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
    d.runs = [vec![], vec![]];
    // T-3960: the parent's picks name stations on its own track; a share's platform picks are its own
    d.picks.clear();
    d.plats = plats;
    // T-4929: and no waypoints, which set_line strips from a share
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
