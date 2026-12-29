//! T-3348 stage 1 (notes/T-3348.md): per-direction stops. A line stops at a station, and each run
//! stops at the platform on its own track: where a stop's own platform is not on a run's way (a
//! one-track station's platform on the other track, a one-way station's on its leg), that run stops at
//! the station stored on its run (`LineData::runs`, picked from the stop's complex whose platform its
//! trains pass on their own track). The line keeps one stop.

use crate::track::net::PathEntry;
use std::f64::consts::PI;

use super::compile::{TrackId, WAY_AB, WAY_BA};
use super::complexes::ComplexesOnce;
use super::net::{match_stops, path_dir, path_edge, Network, RoutedBack, StopRules};
use super::runs::{both_stands, serve_walk, Stand};

/// Riders change on foot between stations up to this far apart (demand `Params::xfer_walk_m`),
/// ground m (`wasm/joins.rs` reach limit for joining stations).
pub(crate) const WAY_WALK_M: f64 = 300.0;
/// A station runs a run's way when its track there is within 60 degrees of the run's heading.
const WAY_COS: f64 = 0.5;

/// T-3962: a stop the track chip shows (`Network::stop_ways`): its index in the line's stops, run 0's heading through
/// it (radians, world frame; run 1's the other way), per run the station it stops at (`u32::MAX`: it passes) and the
/// ones it could.
pub struct StopWay {
    pub index: usize,
    pub heading: f64,
    pub at: [u32; 2],
    pub choices: [Vec<u32>; 2],
}

/// Per row of a run, which of its own stops it is; None for a stop only the other run makes. The last row is the run's end,
/// even where its station is listed before. Each other stop takes the first row left at its station, so none is skipped for
/// a later one. Platforms in a row at one station share its row, which gives the first of them.
pub(crate) fn row_stands(rows: &[u32], own: &[Stand]) -> Vec<Option<usize>> {
    let mut out = vec![None; rows.len()];
    let (mut inner, mut stops) = (rows, own);
    if let (Some((&end, before)), Some((_, later))) = (rows.split_last(), own.split_first()) {
        let platforms = later.iter().rev().take_while(|s| s.node == end).count();
        if platforms > 0 {
            let listed = before.iter().rev().take_while(|&&n| n == end).count().min(platforms - 1);
            let i = own.len() - platforms + listed;
            out[before.len()] = Some(i);
            (inner, stops) = (before, &own[..i]);
        }
    }
    let mut next = 0;
    for (i, s) in stops.iter().enumerate() {
        if i > 0 && stops[i - 1].node == s.node && inner.get(next) != Some(&s.node) {
            continue;
        }
        if let Some(j) = (next..inner.len()).find(|&j| inner[j] == s.node) {
            out[j] = Some(i);
            next = j + 1;
        }
    }
    out
}

impl Network {
    /// Station `n`'s platform serves one way only: on one-way single track, or a one-track station
    /// on double track (T-3332). T-4770: on track that all runs one way, or by slot with a side trains arrive by and no
    /// platform for them there.
    pub fn way_limited(&self, n: u32) -> bool {
        self.one_side(n).is_some()
            || self.node_ports[n as usize].ends().iter().any(|&c| self.one_way_piece(c >> 1))
            || self.anchor_of(n).is_some_and(|(e, _)| self.one_way_piece(e) || (0..2).any(|dir| self.runs_way(e, dir) && !self.anchor_serves(n, e, dir)))
            || (self.port_count(n) > 0 && self.by_track(n) && {
                let (arrive, served) = self.side_stops(n);
                arrive & !served != 0
            })
    }

    /// Whether station `n` has platforms for one direction only: `way_limited(n)` and no other node of the same
    /// multi-track station serves the other way.
    pub(crate) fn one_way_station(&self, n: u32) -> bool {
        if !self.node_ok(n) || !self.way_limited(n) {
            return false;
        }
        let Some(st) = self.station_of(n) else { return true };
        let others = self.station_nodes(st);
        if others.len() <= 1 {
            return true;
        }
        let h = self.node_heading[n as usize];
        for th in [h, h + PI] {
            if !self.serves_heading(n, th) && others.iter().any(|&m| m != n && self.serves_heading(m, th)) {
                return false;
            }
        }
        true
    }

    /// T-4770: the port sides of node station `m` trains arrive by, and those where a track they arrive on has a
    /// platform (`stop_point`), as bits (1 side 0, 2 side 1): what `anchor_serves` asks of an anchor.
    fn side_stops(&self, m: u32) -> (u8, u8) {
        let (mut arrive, mut served) = (0u8, 0u8);
        for side in 0..2u8 {
            for t in self.side_arriving_tracks(m, side) {
                arrive |= 1 << side;
                if self.stop_point_as(m, side, t, true).is_some() {
                    served |= 1 << side;
                }
            }
        }
        (arrive, served)
    }

    /// Some track of piece `e` runs `dir` (0 a to b).
    fn runs_way(&self, e: u32, dir: u32) -> bool {
        self.piece_tracks(e).any(|t| self.track(t).way & if dir == 0 { WAY_AB } else { WAY_BA } != 0)
    }

    /// T-4036: trains running `dir` along piece `e` (0 a to b, along its heading) stop at anchor `m`'s platform: one
    /// stands on a track of `e` running that way.
    fn anchor_serves(&self, m: u32, e: u32, dir: u32) -> bool {
        self.piece_tracks(e).any(|t| self.track(t).way & if dir == 0 { WAY_AB } else { WAY_BA } != 0 && self.platform_on_as(m, t, true).is_some())
    }

    /// Whether trains running through station `m` along its heading (`along`), or against it, can
    /// stop at its platform.
    pub(crate) fn serves_way(&self, m: u32, along: bool) -> bool {
        if let Some((e, _)) = self.anchor_of(m) {
            return self.anchor_serves(m, e, if along { 0 } else { 1 });
        }
        let p = &self.node_ports[m as usize];
        if self.port_count(m) != 2 {
            return false;
        }
        // a train arriving from side 0 runs along the heading
        let ws = if along { 0 } else { 1 };
        if self.one_side(m).is_some_and(|w| w != ws) || (self.by_track(m) && self.side_stops(m).1 & (1 << ws) == 0) {
            return false;
        }
        let (Some(i), Some(j)) = ((0..2).find(|&i| p.side[i] == ws), (0..2).find(|&j| p.side[j] != ws)) else { return false };
        self.port_moves(m, i, j)
    }

    /// Other stations of `s`'s complex of the same track family, nearest first (no trackless ports).
    pub(crate) fn way_group(&self, s: u32, cx: &ComplexesOnce) -> Vec<u32> {
        let i = s as usize;
        let family = self.node_kind(s).spec().family;
        let dist = |m: u32| crate::track::frame::wrap_dx(self.node_x[m as usize] - self.node_x[i]).hypot(self.node_y[m as usize] - self.node_y[i]);
        let ok = |m: u32| m != s && self.is_station(m) && !self.trackless(m) && self.node_kind(m).spec().family == family;
        let mut out: Vec<u32> = self.complexes_in(cx).members(s).filter(|&m| ok(m)).collect();
        out.sort_by(|&a, &b| dist(a).total_cmp(&dist(b)));
        out
    }

    /// Heading (radians, world frame) opposite `kept`'s way: `kept.side`, else `leg_heading`, else built platforms.
    pub(crate) fn unserved_heading(&self, kept: crate::track::runs::RunStop) -> Option<f64> {
        let m = kept.node;
        if !self.node_ok(m) || !self.is_station(m) { return None; }
        if kept.side < 2 { return Some(self.node_heading[m as usize] + if kept.side == 0 { PI } else { 0.0 }); }
        self.leg_heading(m).map(|h| h + PI).or_else(|| match (self.serves_way(m, true), self.serves_way(m, false)) {
            (true, false) => Some(self.node_heading[m as usize] + PI),
            (false, true) => Some(self.node_heading[m as usize]),
            _ => None,
        })
    }

    /// Other stations of `s`'s complex of the same track family that serve heading `th` (radians, world frame) and
    /// are not in `skip`, nearest first. Used by the stop list's track chip (`stop_ways`).
    pub(crate) fn serving_members(&self, s: u32, th: f64, skip: &[u32], cx: &ComplexesOnce) -> Vec<u32> {
        if !self.node_ok(s) || !self.is_station(s) {
            return vec![];
        }
        self.way_group(s, cx).into_iter().filter(|&m| !skip.contains(&m) && self.serves_heading(m, th)).collect()
    }

    /// Whether station `s`'s own platform serves the forward (`[0]`) and return (`[1]`) runs on path entries `pin` and `pout`.
    pub(crate) fn own_ways(&self, s: u32, pin: PathEntry, pout: PathEntry) -> [bool; 2] {
        let anchor = self.by_track(s);
        let has = |p: PathEntry| self.track_of(p).is_some_and(|t| self.platform_on_as(s, t, true).is_some());
        let one = self.one_side(s);
        let fwd_ok = if anchor { has(pin) } else { self.arrive_side(pin).map_or(true, |sd| one.map_or(true, |w| w == sd)) };
        let back_ok = self.partner_entry(pout).is_some()
            && self.partner_entry(pin).is_some()
            && if anchor { has(self.reverse_entry(pout)) } else { one.map_or(true, |w| self.arrive_side(self.reverse_entry(pout)) == Some(w)) };
        [fwd_ok, back_ok]
    }

    /// Whether `own_ways` answers yes for at least one run at station `s`, whichever way a line passes it, `s` serving one
    /// direction only: a one-way station, which is split without asking it, or one whose every piece has two tracks, one
    /// each way, so a train passing on the wrong one has the platform on its way back.
    pub(crate) fn one_way_kept(&self, s: u32) -> bool {
        if self.leg_heading(s).is_some() {
            return true;
        }
        self.serves_way(s, true) != self.serves_way(s, false) && match self.anchor_of(s) {
            Some((e, _)) => self.one_each_way(e),
            None => self.node_ports[s as usize].ends().iter().all(|&c| self.one_each_way(c >> 1)),
        }
    }

    /// Whether piece `e` is two tracks, one each way, each the other's partner.
    pub(crate) fn one_each_way(&self, e: u32) -> bool {
        let tracks: Vec<TrackId> = self.piece_tracks(e).collect();
        let [t, u] = tracks[..] else { return false };
        let (a, b) = (self.track(t), self.track(u));
        matches!((a.way, b.way), (WAY_AB, WAY_BA) | (WAY_BA, WAY_AB)) && a.partner == Some(u) && b.partner == Some(t)
    }

    /// Whether trains heading `th` (radians, world frame) through station `m` stop at its platform on their own track.
    pub(crate) fn serves_heading(&self, m: u32, th: f64) -> bool {
        let c = (th - self.node_heading[m as usize]).cos();
        self.node_ok(m) && self.is_station(m) && c.abs() >= WAY_COS && self.serves_way(m, c > 0.0)
    }

    /// Another stop node of `s`'s own station, not in `taken`, whose platform serves heading `th` (radians, world frame).
    pub(crate) fn sister_serving(&self, s: u32, th: f64, taken: &[u32]) -> Option<u32> {
        self.station_nodes(self.station_of(s)?).iter().copied().find(|&m| m != s && !taken.contains(&m) && self.serves_heading(m, th))
    }

    /// T-3565: the heading (radians, world frame) trains run through station `s` on one-way single
    /// track, a one-way station; None for any other node (a one-track station on double track,
    /// T-3332, is none). T-4770: on any number of tracks that all run the one way (`one_way_piece`), a one-track
    /// station there too.
    pub fn leg_heading(&self, s: u32) -> Option<f64> {
        let i = s as usize;
        if !self.node_ok(s) || !self.is_station(s) || self.trackless(s) {
            return None;
        }
        // T-3961: an anchor on one-way single track (a split's leg station off the track), by its piece's way; its
        // heading is the piece's a to b
        if let Some((e, _)) = self.anchor_of(s) {
            let t = self.piece_tracks(e).next().filter(|_| self.one_way_piece(e))?;
            return Some(self.node_heading[i] + if self.track(t).way & WAY_AB != 0 { 0.0 } else { PI });
        }
        let p = &self.node_ports[i];
        if self.port_count(s) != 2 || p.ends().iter().any(|&c| !self.one_way_piece(c >> 1)) {
            return None;
        }
        // a train leaving by side 1 runs along the heading
        let k = (0..2).find(|&k| self.port_entries(p.end[k]).next().is_some())?;
        Some(self.node_heading[i] + if p.side[k] == 1 { 0.0 } else { PI })
    }

    /// T-3565: whether station `s` is a one-way station (`leg_heading`): a stop of its own, served
    /// once a round trip by the run along its track, never paired with one on the other leg (T-3605).
    pub fn leg_stop(&self, s: u32) -> bool {
        self.leg_heading(s).is_some()
    }

    /// T-3711: the side of station `s` (its port side) trains arrive by where a line's one-way stop
    /// the player set (`ones`) serves them; None where `s` is none, its side is not
    /// fixed yet, or the station is a one-way station already (its track says the way) or no plain
    /// two-port station.
    pub fn one_stop_side(&self, ones: &[(u32, u8)], s: u32) -> Option<u8> {
        let &(_, w) = ones.iter().find(|x| x.0 == s && x.1 < 2)?;
        self.can_one_stop(s).then_some(w)
    }

    /// T-3711: station `s` can be made a one-way stop: a plain station through which track runs
    /// (two port sides, or an anchor inside its piece), serving both ways (no one-way station, no platform on one
    /// track only).
    pub fn can_one_stop(&self, s: u32) -> bool {
        self.node_ok(s) && self.is_station(s) && !self.trackless(s) && self.one_side(s).is_none() && (self.port_count(s) == 2 || self.anchor_of(s).is_some()) && !self.leg_stop(s)
            // T-4770: platforms by track serving both ways
            && (!self.by_track(s) || self.served_ways(s) == 3)
    }

    /// The port side of the node a path's entry `p` arrives at, by which it arrives. T-4037: at a cut inside its
    /// piece (an anchor), its direction along the piece (0 a to b, along the anchor's heading).
    pub fn arrive_side(&self, p: PathEntry) -> Option<u8> {
        if self.at_cut(p) {
            return Some(path_dir(p) as u8);
        }
        self.path_side(self.path_nodes(p).1, path_edge(p), 1 - path_dir(p))
    }

    /// The port side of the node a path's entry `p` leaves, by which it leaves; at a cut, the side a train arriving
    /// the other way along the piece comes by (`arrive_side`), so carrying straight on leaves by the other side.
    pub fn leave_side(&self, p: PathEntry) -> Option<u8> {
        if self.from_cut(p) {
            return Some(1 - path_dir(p) as u8);
        }
        self.path_side(self.path_nodes(p).0, path_edge(p), path_dir(p))
    }

    /// Whether a run on `path` stops at stop `s` a line serves once (`legs`): its path passes the
    /// station, arriving by the side a one-way stop the player set serves (`one_stop_side`).
    pub fn path_serves(&self, path: &[PathEntry], s: u32, ones: &[(u32, u8)]) -> bool {
        match self.one_stop_side(ones, s) {
            None => self.path_has_node(path, s),
            Some(w) => path.iter().any(|&p| self.path_nodes(p).1 == s && self.arrive_side(p) == Some(w)),
        }
    }

    /// Per stop of a line, whether it is served once a round trip: a one-way station (`leg_stop`)
    /// or a one-way stop the player set (`one_stop_side`, T-3711); never an end (a one-way station there is
    /// `end_once`'s), nor any stop of a loop.
    pub fn legs(&self, stops: &[u32], ones: &[(u32, u8)]) -> Vec<bool> {
        let n = stops.len();
        let leg = |s: u32| self.leg_stop(s) || self.one_stop_side(ones, s).is_some();
        if n < 3 || stops[0] == stops[n - 1] || !stops[1..n - 1].iter().any(|&s| leg(s)) {
            return vec![false; n];
        }
        (0..n).map(|j| j > 0 && j + 1 < n && leg(stops[j])).collect()
    }

    /// Where run `rules.run` of a line stands on `path` (whose nodes `nodes` are, turning back at `must`) for each of the
    /// line's `rows` in that run's order, and whether it stops there. `stands` holds both runs' own stops (`both_stands`),
    /// placed where their trains stand (`serve_walk`, R24). Between the ends the rows also list stops only the other run
    /// makes: the run may pass those by, whatever track it takes there. Where the path misses one of the run's stops, or
    /// turns back at none, the rows are matched by station alone, so a refusal can name the stop.
    pub fn match_rows(&self, nodes: &[u32], rows: &[u32], stands: &[Vec<Stand>; 2], must: &[usize], rules: StopRules, path: &[PathEntry]) -> Option<(Vec<usize>, Vec<bool>)> {
        self.stood_rows(nodes, rows, stands, must, rules, path).or_else(|| {
            let own = &stands[usize::from(rules.run)];
            let mut passable = self.legs(rows, rules.ones);
            for j in 1..rows.len().saturating_sub(1) {
                passable[j] |= !own.iter().any(|s| s.node == rows[j]);
            }
            self.match_run_passable(nodes, rows, must, rules, path, &passable)
        })
    }

    fn stood_rows(&self, nodes: &[u32], rows: &[u32], stands: &[Vec<Stand>; 2], must: &[usize], rules: StopRules, path: &[PathEntry]) -> Option<(Vec<usize>, Vec<bool>)> {
        let r = usize::from(rules.run);
        let own = &stands[r];
        if own.len() < 2 || rows.len() < 2 {
            return None;
        }
        let visits = if rules.vias.is_none_or(|c| !c.has_vias()) {
            serve_walk(self, own, &[], 0.0, path)
        } else {
            let runs = stands.each_ref().map(|run| run.iter().map(|s| s.node).collect::<Vec<_>>());
            serve_walk(self, own, &self.cycle_vias(&runs[r], rules.vias, r), self.shunt_m(&runs), path)
        };
        if visits.served.contains(&false) || must.iter().any(|&k| !visits.at.contains(&(k as u32))) {
            return None;
        }
        let mut at: Vec<Option<usize>> = row_stands(rows, own).into_iter().map(|i| i.map(|i| visits.at[i] as usize)).collect();
        let last = rows.len() - 1;
        (at[0], at[last]) = (Some(0), Some(path.len()));
        for j in 1..last {
            if at[j].is_none() {
                let lo = at[..j].iter().rev().flatten().next().copied().unwrap();
                let hi = at[j + 1..].iter().flatten().next().copied().unwrap();
                let side = self.one_stop_side(rules.ones, rows[j]);
                at[j] = (lo + 1..hi).find(|&k| nodes[k] == rows[j]).filter(|&k| side.is_none() || self.arrive_side(path[k - 1]) == side);
            }
        }
        let mut stopped: Vec<bool> = at.iter().map(Option::is_some).collect();
        let at = self.place_passed(nodes, rows, must, at);
        self.apply_end_once(rows, rules.ones, path, &at, &mut stopped);
        Some((at, stopped))
    }

    /// Where line `l`'s runs stand at the stops they make (`both_stands`).
    pub(crate) fn line_stands(&self, l: u32) -> [Vec<Stand>; 2] {
        both_stands(self.line_runs(l), self.line_one_way.get(l as usize).copied().unwrap_or(false))
    }

    /// `match_stops` for one run of a line: where each of `stops` is among the run's path `nodes`
    /// (`must`: where it turns back), and whether the run stops there. A stop served once (`legs`)
    /// on the other run's way is passed: it keeps a place between its neighbours, at the node there
    /// nearest it, so every per-stop array keeps the line's stops. A one-way stop the player set
    /// (`ones`) is stopped at only where the run arrives by its side, read from `path` (the run's
    /// path, whose nodes `nodes` are). None when the stops do not match.
    /// T-4748: a run's first stop at a one-way station (a line, not a loop) is passed when the train turns back before
    /// the run's next stop (T-4818): it came in along its track on the other run and carries on the same way to turn
    /// back further on, so that stop is the arriving run's. A run that goes on round a one-way loop without turning
    /// back leaves from the stop where the other run arrived, and stops there.
    pub fn match_run(&self, nodes: &[u32], stops: &[u32], must: &[usize], rules: StopRules, path: &[PathEntry]) -> Option<(Vec<usize>, Vec<bool>)> {
        self.match_run_passable(nodes, stops, must, rules, path, &self.legs(stops, rules.ones))
    }

    /// `match_run` treating `passable` stops (the skeleton's dropped set in `autofill_in`) as skippable on this run.
    pub(crate) fn match_run_passable(&self, nodes: &[u32], stops: &[u32], must: &[usize], rules: StopRules, path: &[PathEntry], passable: &[bool]) -> Option<(Vec<usize>, Vec<bool>)> {
        let (at, mut stopped) = self.match_kept(nodes, stops, must, rules, path, passable).or_else(|| self.match_lent(nodes, stops, must, rules, path, passable))?;
        self.apply_end_once(stops, rules.ones, path, &at, &mut stopped);
        Some((at, stopped))
    }

    pub(crate) fn apply_end_once(&self, stops: &[u32], ones: &[(u32, u8)], path: &[PathEntry], at: &[usize], stopped: &mut [bool]) {
        if self.end_once(stops, ones) {
            let next = (1..stops.len()).find(|&j| stopped[j]).map_or(at[0], |j| at[j]);
            if self.path_reversals(path).into_iter().any(|k| k > at[0] && k <= next) {
                stopped[0] = false;
            }
        }
    }

    /// T-5426 (notes/T-5424-T-5426.md sections 3.3-3.4): `match_kept` where a run end that cannot turn a train
    /// (`turnless`) lends its turnaround to a reversal off the stops: the run's first reversal at a turn point before
    /// its second stop, lent by its first stop, or its last one after its second-to-last stop, lent by its last stop;
    /// both only where they lie on different stretches. Never on a loop, whose ends are one stop.
    fn match_lent(&self, nodes: &[u32], stops: &[u32], must: &[usize], rules: StopRules, path: &[PathEntry], passable: &[bool]) -> Option<(Vec<usize>, Vec<bool>)> {
        let n = stops.len();
        let (&first, &last) = (must.first()?, must.last()?);
        if n < 2 || stops[0] == stops[n - 1] {
            return None;
        }
        let lends = |k: usize, j: usize| self.turnless(stops[j]) && (1..=path.len()).contains(&k) && self.turn_point(path[k - 1]);
        let (head, tail) = (lends(first, 0), lends(last, n - 1));
        let tries = [(head, vec![first]), (tail, vec![last]), (head && tail && first != last && n > 2, vec![first, last])];
        tries.into_iter().filter(|t| t.0).find_map(|(_, drop)| {
            let rest: Vec<usize> = must.iter().copied().filter(|k| !drop.contains(k)).collect();
            let (at, stopped) = self.match_kept(nodes, stops, &rest, rules, path, passable)?;
            drop.iter().all(|&k| (k == first && head && k < at[1]) || (k == last && tail && k > at[n - 2])).then_some((at, stopped))
        })
    }

    /// T-4748: a run over `stops` (its own order) starts at a one-way station, which the run arriving there serves
    /// (`match_run`, whether the run turns back before its next stop).
    pub fn end_once(&self, stops: &[u32], ones: &[(u32, u8)]) -> bool {
        let n = stops.len();
        n >= 2 && stops[0] != stops[n - 1] && self.leg_stop(stops[0]) && !ones.iter().any(|x| x.0 == stops[0])
    }

    fn match_kept(&self, nodes: &[u32], stops: &[u32], must: &[usize], rules: StopRules, path: &[PathEntry], legs: &[bool]) -> Option<(Vec<usize>, Vec<bool>)> {
        // each kept one-way stop the player set arrived at by its side (`at` per kept stop)
        let sides_ok = |keep: &[bool], at: &[usize]| {
            let mut q = 0;
            (0..stops.len()).all(|j| {
                if !keep[j] {
                    return true;
                }
                let k = at[q];
                q += 1;
                !legs[j] || self.one_stop_side(rules.ones, stops[j]).map_or(true, |w| k > 0 && k <= path.len() && self.arrive_side(path[k - 1]) == Some(w))
            })
        };
        let all = vec![true; stops.len()];
        if let Some(at) = match_stops(nodes, stops, must) {
            if sides_ok(&all, &at) {
                return Some((at, all));
            }
        }
        if !legs.contains(&true) {
            return None;
        }
        // the rest must match; then each one stopped at once on the run's path, in the line's order,
        // is stopped at where the stops kept so far still match with it
        let mut keep: Vec<bool> = legs.iter().map(|&l| !l).collect();
        let kept = |keep: &[bool]| -> Vec<u32> { stops.iter().zip(keep).filter(|x| *x.1).map(|x| *x.0).collect() };
        let mut kat = match_stops(nodes, &kept(&keep), must)?;
        for j in 0..stops.len() {
            if !legs[j] || !nodes.contains(&stops[j]) {
                continue;
            }
            keep[j] = true;
            match match_stops(nodes, &kept(&keep), must).filter(|at| sides_ok(&keep, at)) {
                Some(at) => kat = at,
                None => keep[j] = false,
            }
        }
        let mut it = kat.into_iter();
        let at = keep.iter().map(|&k| if k { it.next() } else { None }).collect();
        Some((self.place_passed(nodes, stops, must, at), keep))
    }

    pub(crate) fn place_passed(&self, nodes: &[u32], stops: &[u32], must: &[usize], mut at: Vec<Option<usize>>) -> Vec<usize> {
        // The timetable keeps its endpoint rows even if the platform is no longer served.
        let last = at.len() - 1;
        at[0].get_or_insert(0);
        at[last].get_or_insert(nodes.len() - 1);
        for j in 1..last {
            if at[j].is_some() {
                continue;
            }
            let lo = at[j - 1].unwrap();
            let hi = at[j + 1..].iter().flatten().next().copied().unwrap();
            let (x, y) = (&self.node_x, &self.node_y);
            let s = stops[j] as usize;
            let d = |k: usize| (x[nodes[k] as usize] - x[s]).hypot(y[nodes[k] as usize] - y[s]);
            // never where the run turns back (a track end): that place is its turnaround's
            at[j] = Some((lo + 1..hi).filter(|&k| !must.contains(&k) && !self.turn_end(nodes[k])).min_by(|&a, &b| d(a).total_cmp(&d(b))).unwrap_or(lo));
        }
        at.into_iter().map(Option::unwrap).collect()
    }

    /// Whether `path` runs through node `n` (its first node included).
    fn path_has_node(&self, path: &[PathEntry], n: u32) -> bool {
        path.first().is_some_and(|&p| self.path_nodes(p).0 == n) || path.iter().any(|&p| self.path_nodes(p).1 == n)
    }

    /// Each run's stop nodes for a rail line's `stops` and forward `path`: run 0's, and run 1's in
    /// run 0's order (reversed, run 1's own). A stop between the ends that a run cannot stop at its
    /// way (its platform on the other track, or its track not running that way; a one-way station the
    /// run does not pass) is that run's stored pick (`picks`, T-3960) where it still serves that way and
    /// is no stop of the line; T-4938: a stored pick naming a sister node of the stop's own station
    /// overrides the stop's own node even when the own node also serves that way; run 0's only where
    /// the forward path passes it. Ends, and stops where trains turn back, keep theirs. None when the
    /// stops do not match the path.
    pub fn way_stops(&self, stops: &[u32], path: &[PathEntry], rules: StopRules, picks: &[(u32, u32)]) -> Option<(Vec<u32>, Vec<u32>)> {
        self.way_runs(stops, path, rules, picks, |s, th| self.pick_for(picks, s, th).filter(|m| !stops.contains(m)))
    }

    /// T-4938: whether `m` is another stop node of `s`'s own station.
    fn sister_of(&self, s: u32, m: u32) -> bool {
        s != m && self.node_ok(m) && self.station_of(s).is_some() && self.station_of(s) == self.station_of(m)
    }

    /// T-4938: a stored pick of stop `s` naming a sister node of the same station that serves heading `th`
    /// (not itself a stop of the line).
    fn sister_pick(&self, picks: &[(u32, u32)], stops: &[u32], s: u32, th: f64) -> Option<u32> {
        picks.iter().find(|&&(a, b)| a == s && !stops.contains(&b) && self.sister_of(s, b) && self.serves_heading(b, th)).map(|x| x.1)
    }

    /// T-4938: whether `picks` has any pick for stop `s` naming a sister node of the same station.
    pub(crate) fn has_sister_pick(&self, picks: &[(u32, u32)], stops: &[u32], s: u32) -> bool {
        picks.iter().any(|&(a, b)| a == s && !stops.contains(&b) && self.sister_of(s, b))
    }

    /// `way_stops` with `pick(stop, heading)` naming the station a run heading `heading` (radians, world frame)
    /// stops at in place of `stop`; a one-way station's other run asks only where `pick` may name one for it.
    /// `sister`: stored picks whose sister-node entries override even a stop whose own node serves that way (T-4938).
    fn way_runs(&self, stops: &[u32], path: &[PathEntry], rules: StopRules, sister: &[(u32, u32)], mut pick: impl FnMut(u32, f64) -> Option<u32>) -> Option<(Vec<u32>, Vec<u32>)> {
        if path.is_empty() || !stops.iter().any(|&s| self.node_ok(s) && (self.way_limited(s) || self.has_sister_pick(sister, stops, s))) {
            return Some((stops.to_vec(), stops.to_vec()));
        }
        // T-4036: on the stop nodes, so a stop may be an anchor
        let sn = self.stop_nodes_for(path, stops);
        let turns = self.stop_turns(&sn, path);
        let (at, stopped) = self.match_run(&sn.nodes, stops, &turns, rules, &sn.arr)?;
        let rev = self.path_turns(&sn, path);
        let legs = self.legs(stops, rules.ones);
        let last = sn.nodes.len() - 1;
        let (mut fwd, mut back) = (stops.to_vec(), stops.to_vec());
        for j in 1..stops.len().saturating_sub(1) {
            let (s, k) = (stops[j], at[j]);
            if legs[j] {
                // T-3960: a one-way station (no one-way stop the player set): the run that does not pass it on its own
                // track stops at its pick, heading the other way along it
                if let Some(h) = self.leg_heading(s).filter(|_| !rules.ones.iter().any(|x| x.0 == s)) {
                    if let Some(m) = pick(s, h + PI) {
                        if stopped[j] { back[j] = m } else { fwd[j] = m }
                    }
                }
                continue;
            }
            let has_sister = self.has_sister_pick(sister, stops, s);
            if !stopped[j] || !self.node_ok(s) || (!self.way_limited(s) && !has_sister) || k == 0 || k >= last || rev.contains(&k) {
                continue;
            }
            let (pin, pout) = (sn.arr[k - 1], sn.arr[k]);
            let Some(side) = self.arrive_side(pin) else { continue };
            // the forward run's heading through the stop
            let th = self.node_heading[s as usize] + if side == 0 { 0.0 } else { PI };
            let [fwd_ok, back_ok] = self.own_ways(s, pin, pout);
            if let Some(m) = self.sister_pick(sister, stops, s, th).filter(|m| sn.nodes.contains(m)) {
                fwd[j] = m;
            } else if !fwd_ok {
                if let Some(m) = pick(s, th) {
                    fwd[j] = m;
                }
            }
            if let Some(m) = self.sister_pick(sister, stops, s, th + PI) {
                back[j] = m;
            } else if !back_ok {
                if let Some(m) = pick(s, th + PI) {
                    back[j] = m;
                }
            }
        }
        if fwd != stops && self.match_run(&sn.nodes, &fwd, &turns, rules, &sn.arr).is_none() {
            fwd = stops.to_vec();
        }
        Some((fwd, back))
    }

    /// T-3962 (the stop list's track chip, 04-stops): line `l`'s stops between the ends where its two runs stop at
    /// different stations or a run could stop at a station other than the one it has: per stop, run 0's heading
    /// through it, and per run the station it stops at (read from `line_runs`) and the ones it could (its own
    /// platform where it serves that way, then its complex's, `serving_members`, none a stop of the line or another
    /// stop's stand-in).
    pub fn stop_ways(&self, l: u32) -> Vec<StopWay> {
        let (stops, path, rules, runs) = (self.line_stops(l), self.line_path(l), self.line_rules(l), self.line_runs(l));
        let picks = crate::track::runs::picks_of(runs);
        let has_pick = |s: u32| picks.iter().any(|&(a, b)| a == s && !stops.contains(&b));
        if path.is_empty() || !stops.iter().any(|&s| self.node_ok(s) && (self.way_limited(s) || has_pick(s))) {
            return vec![];
        }
        let fwd_opt = crate::track::runs::run_nodes_opt(runs, stops, 0);
        let back_opt = crate::track::runs::run_nodes_opt(runs, stops, 1);
        let fwd: Vec<u32> = fwd_opt.iter().zip(stops).map(|(&m, &s)| m.unwrap_or(s)).collect();
        let sn = self.stop_nodes_for(path, &self.line_run_stops(l)[0]);
        let turns = self.stop_turns(&sn, path);
        let Some((at, stopped)) = self.match_rows(&sn.nodes, &fwd, &self.line_stands(l), &turns, rules, &sn.arr) else { return vec![] };
        let rev = self.path_turns(&sn, path);
        let legs = self.legs(stops, rules.ones);
        let last = sn.nodes.len() - 1;
        let cx = ComplexesOnce::new();
        let mut out = vec![];
        for j in 1..stops.len().saturating_sub(1) {
            let (s, k) = (stops[j], at[j]);
            let th = if legs[j] {
                let Some(h) = self.leg_heading(s).filter(|_| !rules.ones.iter().any(|x| x.0 == s)) else { continue };
                if stopped[j] && fwd_opt[j] == Some(s) { h } else { h + PI }
            } else {
                if !stopped[j] || (!self.way_limited(s) && !has_pick(s)) || k == 0 || k >= last || rev.contains(&k) {
                    continue;
                }
                let Some(side) = self.arrive_side(sn.arr[k - 1]) else { continue };
                self.node_heading[fwd[j] as usize] + if side == 0 { 0.0 } else { PI }
            };
            let taken: Vec<u32> = stops.iter().copied().chain(picks.iter().filter(|x| x.0 != s).map(|x| x.1)).collect();
            let choices = |h: f64| -> Vec<u32> {
                let own = self.serves_heading(s, h).then_some(s);
                own.into_iter().chain(self.serving_members(s, h, &taken, &cx)).collect()
            };
            let ran = |m: Option<u32>, h: f64| m.filter(|&m| self.serves_heading(m, h)).unwrap_or(u32::MAX);
            let w = StopWay { index: j, heading: th, at: [ran(fwd_opt[j], th), ran(back_opt[j], th + PI)], choices: [choices(th), choices(th + PI)] };
            // shown where the two ways stop at two stations, or a way has a station to pick other than its own; a
            // way that passes with nothing beside is the half dot's alone
            let other = (0..2).any(|r| w.choices[r].iter().any(|&m| m != w.at[r]));
            if (w.at[0] != w.at[1] && !w.at.contains(&u32::MAX)) || other {
                out.push(w);
            }
        }
        out
    }

    pub(crate) fn run_heading(&self, l: u32, j: usize) -> Option<f64> {
        let (stops, path, rules, runs) = (self.line_stops(l), self.line_path(l), self.line_rules(l), self.line_runs(l));
        let n = stops.len();
        if j == 0 || j + 1 >= n || path.is_empty() {
            return None;
        }
        let fwd = crate::track::runs::run_nodes(runs, stops, 0);
        let sn = self.stop_nodes_for(path, &self.line_run_stops(l)[0]);
        let (at, stopped) = self.match_rows(&sn.nodes, &fwd, &self.line_stands(l), &self.stop_turns(&sn, path), rules, &sn.arr)?;
        if !stopped[j] || at[j] == 0 || at[j] + 1 >= sn.nodes.len() || self.path_turns(&sn, path).contains(&at[j]) {
            return None;
        }
        let side = self.arrive_side(sn.arr[at[j] - 1])?;
        Some(self.node_heading[fwd[j] as usize] + if side == 0 { 0.0 } else { PI })
    }

    pub(crate) fn stand_nodes(&self, s: u32) -> Vec<u32> {
        let mut nodes = self.station_of(s).map_or_else(Vec::new, |st| self.station_nodes(st).to_vec());
        nodes.retain(|&m| m != s);
        nodes
    }

    /// T-3960: of `picks`, the station stop `s` has for a run heading `th` (radians, world frame): one serving that way.
    fn pick_for(&self, picks: &[(u32, u32)], s: u32, th: f64) -> Option<u32> {
        picks.iter().find(|x| x.0 == s && self.serves_heading(x.1, th)).map(|x| x.1)
    }

    /// T-3954 (05-sim section 6): the return run as a lookup, no search: the forward path mapped entry by entry,
    /// backward, onto each track's partner (`partner_entry`), where every entry has one and the result stops at run
    /// 1's own stops in order (`nodes = [run 0 in stop order, run 1 in run 1's order]`). Else (Err) run 1's stops.
    pub fn partner_back(&self, stops: &[u32], path: &[PathEntry], rules: StopRules, nodes: [&[u32]; 2]) -> Result<(Vec<u32>, Vec<PathEntry>), Vec<u32>> {
        let [fwd_nodes, own] = nodes;
        // T-4024: a partner may end loose where its pair runs on (an added track), so a step onto or off a track with
        // a loose end (T-4067: or one linked by hand) must be a move or a turn its node holds (only such steps are
        // asked: old saves have no such end, so their returns stay as they were)
        let loose = |p: PathEntry| self.track_of(p).is_some_and(|t| self.track(t).apart());
        let back: Option<Vec<PathEntry>> = path.iter().rev().map(|&p| self.partner_entry(p)).collect::<Option<Vec<PathEntry>>>().filter(|b| {
            b.windows(2).all(|w| path_edge(w[0]) == path_edge(w[1]) || !(loose(w[0]) || loose(w[1])) || self.move_ok(w[0], w[1]) || self.turn_ok(w[0], w[1]))
        });
        if let Some(back) = back.filter(|_| self.serves_legs(stops, path, rules.ones)) {
            let fits = (own.len() == fwd_nodes.len() && own.iter().zip(fwd_nodes.iter().rev()).all(|(a, b)| a == b)) || {
                let sn = self.stop_nodes_for(&back, own);
                self.match_run(&sn.nodes, own, &self.stop_turns(&sn, &back), rules, &sn.arr).is_some()
            };
            // T-4772: and it stops at run 1's platform picks, else it is routed to them; T-4776: and on a platform wherever
            // one serves its way, but where run 0 passes too (the line is refused then, `missed_stops`)
            let on_platforms = || {
                let missed = self.platform_misses(own, &back, rules);
                missed.is_empty() || { let fwd = self.platform_misses(fwd_nodes, path, rules); missed.iter().all(|s| fwd.contains(s)) }
            };
            // T-5175: explicit return-run waypoints (`run == 1`) must be passed in their own hops, else route run 1.
            let back_vias_ok = || self.path_hits_vias_in_hop(self.shunt_m(&nodes), own, &back, rules.for_run(1), &self.cycle_vias(own, rules.vias, 1));
            if fits && self.run_at_picks(own, &back, rules) && on_platforms() && back_vias_ok() {
                return Ok((own.to_vec(), back));
            }
        }
        Err(own.to_vec())
    }

    /// T-3651: whether the forward `path` makes every stop served once (`legs`). One off it is the way back's to stop at,
    /// so the forward path run backward (the same track) will not do.
    fn serves_legs(&self, stops: &[u32], path: &[PathEntry], ones: &[(u32, u8)]) -> bool {
        stops.iter().zip(self.legs(stops, ones)).all(|(&s, leg)| !leg || self.path_serves(path, s, ones))
    }

    /// Whether 0.4 ran line `l` back along its way out: a 0.4 save holds no return, and 0.4 searched for another only
    /// where the way out can't be run backward. `partner_back` is stricter: a piece's odd track has no partner. Read
    /// before `migrate_runs`; false for a line saved with runs. A way out against its track was routed again by 0.4.
    pub(crate) fn retraced(&self, l: u32) -> bool {
        let (stops, path) = (self.line_stops(l), self.line_path(l));
        let ones = self.load_table.lines.get(l as usize).map_or(&[][..], |saved| &saved.ones);
        !path.is_empty() && self.line_runs(l)[0].is_empty() && !self.runs_once(l, stops, path) && self.serves_legs(stops, path, ones)
            && path.iter().all(|&p| self.track_of(p).is_some() && self.track_of(self.reverse_entry(p)).is_some())
    }

    /// Partner return candidate for line `l` before run-1 comparison and route checks: none when `l` is set to run once,
    /// `partner_back` fails, or a closed loop's mapped lap leaves a cycle gap.
    pub(crate) fn partner_offer(&self, l: u32, stops: &[u32], path: &[PathEntry], rules: StopRules, nodes: [&[u32]; 2]) -> Option<RoutedBack> {
        if self.runs_once(l, stops, path) {
            return None;
        }
        let (own, bp) = self.partner_back(stops, path, rules, nodes).ok()?;
        let b = RoutedBack { stops: own, path: bp };
        if crate::track::net::stops_closed(stops) && self.cycle_gap(&[&b.path]).is_some() {
            return None;
        }
        Some(b)
    }

    /// Load fill (partner pass): drop a failing stored return where a one-way line runs once or
    /// `partner_back` passes, then store `partner_back` for two-way rail lines with no stored return where it passes
    /// `check_route_with` (leaving lines without a passing partner return to the writer pass in `reload_with`).
    pub fn keep_backs(&mut self) -> bool {
        let mut changed = false;
        for l in 0..self.line_count() as u32 {
            let i = l as usize;
            if !self.line_ok(l) || self.is_bus(l) || self.is_ferry(l) {
                continue;
            }
            // Saves up to 0.5.1 list only the stops a loop's way back makes, later ones may hold a line switched to or from
            // exact stops with the list it had before, and any may have a stop of the way back alone in a place the list no
            // longer gives it. Put right here, no later edit of the line moves its list.
            if !self.line_circuit[i].runs()[1].is_empty() && self.line_back[i].is_some() {
                let mut d = self.line_data(l).unwrap();
                if d.sync_kept(self) {
                    self.line_stops[i] = self.stops.replace(self.line_stops[i], &d.stops);
                    self.line_back[i] = d.back;
                    changed = true;
                }
            }
            let (stops, path, rules) = (self.line_stops(l), self.line_path(l), self.line_rules(l));
            if path.is_empty() {
                continue;
            }
            let once = self.runs_once(l, stops, path);
            let partner = || -> Option<RoutedBack> {
                let mut bwd = crate::track::runs::run_nodes(self.line_circuit[i].runs(), stops, 1);
                bwd.reverse();
                let fwd = crate::track::runs::run_nodes(self.line_circuit[i].runs(), stops, 0);
                let b = self.partner_offer(l, stops, path, rules, [&fwd, &bwd])?;
                let ex1 = &self.line_circuit[i].runs()[1];
                let has_pin = crate::track::runs::any_pinned(self.line_circuit[i].runs());
                if !ex1.is_empty() && (self.line_exact[i] || has_pin || crate::track::runs::asymmetric(self, self.line_circuit[i].runs(), self.line_exact[i], stops, path, once)) {
                    if b.stops.len() != ex1.len() || b.stops.iter().zip(ex1).any(|(&s, x)| s != x.node) {
                        return None;
                    }
                    if has_pin {
                        let picks = crate::track::runs::picks_of(self.line_circuit[i].runs());
                        let derived = self.derive_run_exact_stops(&b.stops, &b.path, rules.for_run(1), crate::track::runs::Pin::Pinned, &picks, path.last().copied());
                        if derived.len() != ex1.len() || !derived.iter().zip(ex1).all(|(a, b)| a.same_plat(b)) {
                            return None;
                        }
                    }
                }
                self.check_route_with(l, stops, path, false, Some(&b), rules, self.line_circuit[i].runs()).is_ok().then_some(b)
            };
            if self.line_back[i].is_some() {
                if self.check_route_with(l, stops, path, once, self.line_back[i].as_ref(), rules, self.line_circuit[i].runs()).is_ok() {
                    continue;
                }
                if once {
                    self.line_back[i] = None;
                    changed = true;
                    continue;
                }
                if let Some(b) = partner() {
                    self.line_back[i] = Some(b);
                    changed = true;
                }
            } else if let Some(b) = partner() {
                self.line_back[i] = Some(b);
                changed = true;
            }
        }
        changed
    }

    /// Line `l`'s stored return run (`line_back`).
    /// None when the line runs once round (one-way loop) or has none stored.
    pub fn back_run(&self, l: u32) -> Option<(Vec<u32>, Vec<PathEntry>)> {
        if self.line_runs_once(l) {
            return None;
        }
        self.line_back.get(l as usize).and_then(|b| b.as_ref()).map(|b| (b.stops.clone(), b.path.clone()))
    }
}
