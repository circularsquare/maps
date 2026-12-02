//! T-3333 (notes/T-3333.md): a rail line run on both pairs of quad track. The player's switch is on
//! the line (`Twin::Parent`); the sim keeps a hidden second line (`Twin::Of`) on the other pair, in step
//! with it inside every edit (`TrackWorld::twin_ops`): at each stop the same station's other platform
//! the line's way where it has one (T-3970, a quad drawn as one piece), else the station beside. Each runs
//! one pair's trains, so the line's stored counts, rates and headways are one pair's while it is
//! split; the app shows the two added up. Capacity, timetables, boarding, money and demand see two
//! ordinary lines.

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

    /// The twin line of parent `l`, if one is made.
    pub fn twin_line(&self, l: u32) -> Option<u32> {
        (0..self.line_count() as u32).find(|&t| self.line_ok(t) && self.line_twin_of(t) == Twin::Of(l))
    }

    /// The lines whose figures add up to line `l`'s, itself first, then its hidden twin if one is made (T-5001).
    pub fn line_shares(&self, l: u32) -> Vec<u32> {
        std::iter::once(l).chain(self.twin_line(l)).collect()
    }

    /// The player's line that `l` belongs to: its parent when `l` is a hidden twin, else `l` itself (T-3335).
    pub fn line_parent(&self, l: u32) -> u32 {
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

    /// Whether `l` is a hidden twin.
    pub fn is_twin(&self, l: u32) -> bool {
        matches!(self.line_twin_of(l), Twin::Of(_))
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
        Ok(super::net::tidy_plats(&out, stops))
    }

    /// Why line `l`, its switch on, runs on one pair now; None when it runs on both or the switch
    /// is off.
    pub fn twin_why(&self, l: u32) -> Option<Why> {
        match self.line_twin_of(l) {
            Twin::Parent { split: false } => self.twin_plan(l).err(),
            _ => None,
        }
    }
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
