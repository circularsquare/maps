//! T-3348 stage 1 (notes/T-3348.md): per-direction stops. A line stops at a station, and each run
//! stops at the platform on its own track: where a stop's own platform is not on a run's way (a
//! one-track station's platform on the other track, a one-way station's on its leg), that run stops at
//! the station the line stored for it (T-3960, track rework stage 4a2, notes/T-3960.md: picked at the
//! click from the stop's complex, or failing that within riders' change walk, whose platform its trains
//! pass on their own track; `LineData::picks`). The line keeps one stop.

use crate::track::net::PathEntry;
use std::f64::consts::PI;

use super::compile::{WAY_AB, WAY_BA};
use super::net::{entry, match_stops, path_dir, path_edge, path_key, path_part, with_part, Arrived, Network, RoutedBack, StopRules};
use super::platgoal::HopEnds;

/// Riders change on foot between stations up to this far apart (demand `Params::xfer_walk_m`),
/// ground m: how far a run's own platform may be from the stop's when the two are no complex.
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

/// T-4909: what a tap on another stop node of a stop's station does (`Network::stand_in`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum StandIn {
    /// A run stops at the node already (the stop's pick in use): the tap takes the stop `s` out.
    Out(u32),
    /// Run 1's way through stop `stop` (`heading`, radians, world frame) stops at the node from now on.
    Pick { stop: u32, heading: f64 },
    /// The node takes stop `s`'s place in the line's stops, run 0's path routed through it.
    Swap(u32),
}

/// T-3960: the first station stop `s`'s stored picks (`LineData::picks`) name, if any.
pub fn pick_of(picks: &[(u32, u32)], s: u32) -> Option<u32> {
    picks.iter().find(|x| x.0 == s).map(|x| x.1)
}

/// T-3960: `picks` as a line keeps them: at most two (one each way) per stop of `stops` that is not a one-way stop the
/// player set (`ones`, served one way by her word), none naming a stop of the line (two stations listed are two
/// stops, T-3605).
pub fn tidy_picks(picks: &[(u32, u32)], stops: &[u32], ones: &[(u32, u8)]) -> Vec<(u32, u32)> {
    let mut out: Vec<(u32, u32)> = vec![];
    for &(s, m) in picks {
        if s != m && stops.contains(&s) && !stops.contains(&m) && !ones.iter().any(|x| x.0 == s) && !out.contains(&(s, m)) && out.iter().filter(|x| x.0 == s).count() < 2 {
            out.push((s, m));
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
            || (self.node_ports[n as usize].n > 0 && self.by_track(n) && {
                let (arrive, served) = self.side_stops(n);
                arrive & !served != 0
            })
    }

    /// T-4770: the port sides of node station `m` trains arrive by, and those where a track they arrive on has a
    /// platform (`stop_point`), as bits (1 side 0, 2 side 1): what `anchor_serves` asks of an anchor.
    fn side_stops(&self, m: u32) -> (u8, u8) {
        let p = &self.node_ports[m as usize];
        let (mut arrive, mut served) = (0u8, 0u8);
        for k in 0..p.n as usize {
            let c = p.end[k];
            let inn = if c & 1 == 0 { WAY_BA } else { WAY_AB };
            for t in self.piece_tracks(c >> 1).filter(|&t| self.track(t).way & inn != 0) {
                arrive |= 1 << p.side[k];
                if self.stop_point_as(m, p.side[k], t, true).is_some() {
                    served |= 1 << p.side[k];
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
    fn serves_way(&self, m: u32, along: bool) -> bool {
        if let Some((e, _)) = self.anchor_of(m) {
            return self.anchor_serves(m, e, if along { 0 } else { 1 });
        }
        let p = &self.node_ports[m as usize];
        if p.n != 2 {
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

    /// The stations a stop at `s` may use on a run its own platform does not serve, nearest first:
    /// the other stations of its complex, then any within `WAY_WALK_M`; of its family of track, no
    /// port. `legs`: one-way stations too (T-3960's picks at a click); without, the rule saves from before
    /// stored picks are read by (T-3605: none for a one-way station, nor is one in any group).
    fn way_group(&self, s: u32, legs: bool) -> Vec<u32> {
        if !legs && self.leg_heading(s).is_some() {
            return vec![];
        }
        let i = s as usize;
        let family = self.node_kind(s).spec().family;
        let dist = |m: u32| crate::track::frame::wrap_dx(self.node_x[m as usize] - self.node_x[i]).hypot(self.node_y[m as usize] - self.node_y[i]);
        let reach = WAY_WALK_M * self.k_at(self.node_y[i]);
        let ok = |m: u32| m != s && self.is_station(m) && !self.trackless(m) && self.node_kind(m).spec().family == family && (legs || self.leg_heading(m).is_none());
        let mut out: Vec<u32> = self.complex_of(s).into_iter().filter(|&m| ok(m)).collect();
        out.sort_by(|&a, &b| dist(a).total_cmp(&dist(b)));
        let mut walk: Vec<u32> = (0..self.node_count() as u32).filter(|&m| ok(m) && !out.contains(&m) && dist(m) <= reach).collect();
        walk.sort_by(|&a, &b| dist(a).total_cmp(&dist(b)));
        out.extend(walk);
        out
    }

    /// The station of `s`'s group (`way_group`) where a run heading `th` (radians, world frame) at
    /// `s` stops: the nearest whose platform its trains pass on their own track, none of `skip`.
    pub(crate) fn way_station(&self, s: u32, th: f64, skip: &[u32], legs: bool) -> Option<u32> {
        self.way_group(s, legs).into_iter().find(|&m| !skip.contains(&m) && self.serves_heading(m, th))
    }

    /// Whether trains heading `th` (radians, world frame) through station `m` stop at its platform on their own track.
    fn serves_heading(&self, m: u32, th: f64) -> bool {
        let c = (th - self.node_heading[m as usize]).cos();
        self.node_ok(m) && self.is_station(m) && c.abs() >= WAY_COS && self.serves_way(m, c > 0.0)
    }

    /// The stations a click adding station `s` to a line may add in its place (`best_slot`): where
    /// `s` serves one way only, the others of its group that do too, nearest first; so a line clicked
    /// onto the leg its trains do not run along stops on the one they do.
    pub fn way_others(&self, s: u32) -> Vec<u32> {
        if !self.is_station(s) || !self.way_limited(s) {
            return vec![];
        }
        self.way_group(s, false).into_iter().filter(|&m| self.way_limited(m)).collect()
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
        if p.n != 2 || p.ends().iter().any(|&c| !self.one_way_piece(c >> 1)) {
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
    /// the player set (`ones`, `LineData::ones`) serves them; None where `s` is none, its side is not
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
        let i = s as usize;
        self.node_ok(s) && self.is_station(s) && !self.trackless(s) && self.one_side(s).is_none() && (self.node_ports[i].n == 2 || self.anchor_of(s).is_some()) && !self.leg_stop(s)
            // T-4770: platforms by track serving both ways
            && (!self.by_track(s) || self.served_ways(s) == 3)
    }

    /// The port side of the node a path's entry `p` arrives at, by which it arrives. T-4037: at a cut inside its
    /// piece (an anchor), its direction along the piece (0 a to b, along the anchor's heading).
    pub fn arrive_side(&self, p: PathEntry) -> Option<u8> {
        if self.at_cut(p) {
            return Some(path_dir(p) as u8);
        }
        self.port_side(path_edge(p), 1 - path_dir(p))
    }

    /// The port side of the node a path's entry `p` leaves, by which it leaves; at a cut, the side a train arriving
    /// the other way along the piece comes by (`arrive_side`), so carrying straight on leaves by the other side.
    pub fn leave_side(&self, p: PathEntry) -> Option<u8> {
        if self.from_cut(p) {
            return Some(1 - path_dir(p) as u8);
        }
        self.port_side(path_edge(p), path_dir(p))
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
        let (at, mut stopped) = self.match_kept(nodes, stops, must, rules, path).or_else(|| self.match_lent(nodes, stops, must, rules, path))?;
        if self.end_once(stops, rules.ones) {
            let next = (1..stops.len()).find(|&j| stopped[j]).map_or(at[0], |j| at[j]);
            if self.path_reversals(path).into_iter().any(|k| k > at[0] && k <= next) {
                stopped[0] = false;
            }
        }
        Some((at, stopped))
    }

    /// T-5426 (notes/T-5424-T-5426.md sections 3.3-3.4): `match_kept` where a run end that cannot turn a train
    /// (`turnless`) lends its turnaround to a reversal off the stops: the run's first reversal at a turn point before
    /// its second stop, lent by its first stop, or its last one after its second-to-last stop, lent by its last stop;
    /// both only where they lie on different stretches. Never on a loop, whose ends are one stop.
    fn match_lent(&self, nodes: &[u32], stops: &[u32], must: &[usize], rules: StopRules, path: &[PathEntry]) -> Option<(Vec<usize>, Vec<bool>)> {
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
            let (at, stopped) = self.match_kept(nodes, stops, &rest, rules, path)?;
            drop.iter().all(|&k| (k == first && head && k < at[1]) || (k == last && tail && k > at[n - 2])).then_some((at, stopped))
        })
    }

    /// T-4748: a run over `stops` (its own order) starts at a one-way station, which the run arriving there serves
    /// (`match_run`, whether the run turns back before its next stop).
    pub fn end_once(&self, stops: &[u32], ones: &[(u32, u8)]) -> bool {
        let n = stops.len();
        n >= 2 && stops[0] != stops[n - 1] && self.leg_stop(stops[0]) && !ones.iter().any(|x| x.0 == stops[0])
    }

    fn match_kept(&self, nodes: &[u32], stops: &[u32], must: &[usize], rules: StopRules, path: &[PathEntry]) -> Option<(Vec<usize>, Vec<bool>)> {
        let legs = self.legs(stops, rules.ones);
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
        let (x, y) = (&self.node_x, &self.node_y);
        let mut it = kat.into_iter();
        let mut at: Vec<Option<usize>> = keep.iter().map(|&k| if k { it.next() } else { None }).collect();
        for j in 0..stops.len() {
            if keep[j] {
                continue;
            }
            // the ends are kept, so a stop before and after it is
            let lo = at[j - 1]?;
            let hi = (j + 1..stops.len()).find_map(|q| at[q])?;
            let s = stops[j] as usize;
            let d = |k: usize| (x[nodes[k] as usize] - x[s]).hypot(y[nodes[k] as usize] - y[s]);
            // never where the run turns back (a track end): that place is its turnaround's
            at[j] = Some((lo + 1..hi).filter(|&k| !must.contains(&k) && !self.turn_end(nodes[k])).min_by(|&a, &b| d(a).total_cmp(&d(b))).unwrap_or(lo));
        }
        Some((at.into_iter().collect::<Option<Vec<usize>>>()?, keep))
    }

    /// T-3565: a line's route (`route_hops`) where some stops are one-way stations (`legs`): through
    /// the rest, stopping at those it passes; the way back, routed through the rest backward, stops
    /// at the others (`match_run` on each). A one-way station neither of those passes (faster track
    /// beside its leg, T-3651) is taken by the run that can without turning back more often
    /// (`leg_run`). One neither way stops at even so (off both ways' track, or listed against the
    /// way its track runs) is routed through as any stop. None when no stop is a one-way station, or
    /// that still leaves one neither way stops at: then the route goes through every stop.
    pub fn route_legs(&self, stops: &[u32], rules: StopRules) -> Option<Vec<PathEntry>> {
        self.route_legs_t(stops, rules, self.stops_tram(stops))
    }

    /// `route_legs` for a tram line or a train line (`tram`, T-3889).
    pub fn route_legs_t(&self, stops: &[u32], rules: StopRules, tram: bool) -> Option<Vec<PathEntry>> {
        self.route_legs_with(stops, rules, |stops, run| self.route_hops_plain_t(stops, rules.for_run(run), tram).ok())
    }

    pub(crate) fn route_legs_with(
        &self, stops: &[u32], rules: StopRules, mut route: impl FnMut(&[u32], u8) -> Option<Vec<PathEntry>>,
    ) -> Option<Vec<PathEntry>> {
        let mut legs = self.legs(stops, rules.ones);
        let matched = |p: &[PathEntry], stops: &[u32]| {
            let sn = self.stop_nodes_for(p, stops);
            self.match_run(&sn.nodes, stops, &self.stop_turns(&sn, p), rules, &sn.arr)
        };
        let n = stops.len();
        let rs: Vec<u32> = stops.iter().rev().copied().collect();
        let on = |p: &[PathEntry], s: u32| self.path_serves_at(p, s, rules);
        let opp = 1 - rules.run;
        while legs.contains(&true) {
            let through: Vec<u32> = (0..n).filter(|&j| !legs[j]).map(|j| stops[j]).collect();
            let mut base = route(&through, rules.run).filter(|p| !p.is_empty())?;
            let back: Vec<u32> = through.iter().rev().copied().collect();
            let mut back = route(&back, opp).filter(|p| !p.is_empty())?;
            // the ones served once that neither run passes yet, which a run then takes where it can
            let off: Vec<bool> = (0..n).map(|j| legs[j] && !on(&base, stops[j]) && !on(&back, stops[j])).collect();
            if off.contains(&true) {
                base = self.leg_run(stops, &legs, &off, rules, base, |s| route(s, rules.run));
                let roff: Vec<bool> = off.iter().rev().copied().collect();
                let rlegs: Vec<bool> = legs.iter().rev().copied().collect();
                let still: Vec<bool> = (0..n).map(|j| roff[j] && !on(&base, stops[n - 1 - j])).collect();
                if still.contains(&true) {
                    back = self.leg_run(&rs, &rlegs, &still, rules, back, |s| route(s, opp));
                }
            }
            let (_, fwd) = matched(&base, stops)?;
            let (_, rev) = matched(&back, &rs)?;
            let missed: Vec<usize> = (0..n).filter(|&j| !fwd[j] && !rev[n - 1 - j]).collect();
            if missed.is_empty() {
                return Some(base);
            }
            for j in missed {
                if !legs[j] {
                    return None;
                }
                legs[j] = false;
            }
        }
        None
    }

    /// T-3651: one run's route through `stops`: every stop not a one-way station (`legs` false), and
    /// each one-way station of `want`, in the stops' order, that the run can take without turning
    /// back more often. The quickest route through the rest alone may pass none of them where faster
    /// track runs beside the legs (passing tracks between two side platforms), and then neither run
    /// would stop there.
    fn leg_run(
        &self, stops: &[u32], legs: &[bool], want: &[bool], rules: StopRules, mut path: Vec<PathEntry>,
        mut route: impl FnMut(&[u32]) -> Option<Vec<PathEntry>>,
    ) -> Vec<PathEntry> {
        let mut keep: Vec<bool> = legs.iter().map(|&l| !l).collect();
        let kept = |keep: &[bool]| -> Vec<u32> { stops.iter().zip(keep).filter(|x| *x.1).map(|x| *x.0).collect() };
        let turns = self.path_reversals(&path).len();
        for j in 0..stops.len() {
            if !want[j] || self.path_serves_at(&path, stops[j], rules) {
                continue;
            }
            keep[j] = true;
            // a one-way stop the player set only where the run arrives by its side (T-3711)
            match route(&kept(&keep)).filter(|p| !p.is_empty() && self.path_reversals(p).len() <= turns && self.path_serves_at(p, stops[j], rules)) {
                Some(p) => path = p,
                None => keep[j] = false,
            }
        }
        path
    }

    /// Whether `path` runs through node `n` (its first node included).
    fn path_has_node(&self, path: &[PathEntry], n: u32) -> bool {
        path.first().is_some_and(|&p| self.path_nodes(p).0 == n) || path.iter().any(|&p| self.path_nodes(p).1 == n)
    }

    /// T-3651: `stops` (a run's stops in its order) with each of `extra` (one-way stations, none of
    /// them on the route through `stops`) put in where that run takes it without turning back more
    /// often, at the place its route costs least; those it cannot take are left out. The stops and
    /// their route, or None where `stops` have none. `tram`: a tram line's (T-3889).
    pub fn take_legs(&self, stops: &[u32], extra: &[u32], rules: StopRules, tram: bool) -> Option<(Vec<u32>, Vec<PathEntry>)> {
        self.take_legs_with(stops, extra, rules, |a, b, arrived, ends| self.find_hop(a, b, arrived, None, tram, ends).map(|h| h.0))
    }

    /// `take_legs` with a custom hop finder so callers with a `HopMemo` share cached searches (T-4045).
    pub(crate) fn take_legs_with(
        &self, stops: &[u32], extra: &[u32], rules: StopRules,
        mut find_hop: impl FnMut(u32, u32, Arrived, HopEnds) -> Option<Vec<PathEntry>>,
    ) -> Option<(Vec<u32>, Vec<PathEntry>)> {
        let mut hop = |a: u32, b: u32, k: usize, r: StopRules, arrived: Arrived| {
            find_hop(a, b, arrived, HopEnds::of(r, a, b, k, arrived == Arrived::None))
        };
        // `route_hops_plain` hop by hop (stops here are never a loop's), each hop's path and the side
        // it arrives on, so a slot reroutes only its own two hops and, where it arrives otherwise,
        // the hops after it
        let hops_from = |stops: &[u32], from: usize, arrived: Arrived, hop: &mut dyn FnMut(u32, u32, usize, StopRules, Arrived) -> Option<Vec<PathEntry>>| -> Option<Vec<Vec<PathEntry>>> {
            let vias = if rules.vias.is_empty() { vec![] } else { self.hop_vias(stops, rules.vias, rules.run) };
            let r = StopRules { vias: &vias, ..rules };
            let mut arrived = arrived;
            let mut out = vec![];
            for (off, w) in stops[from..].windows(2).enumerate() {
                let h = hop(w[0], w[1], from + off, r, arrived)?;
                arrived = Arrived::after(&h);
                out.push(h);
            }
            Some(out)
        };
        let joined = |hops: &[Vec<PathEntry>]| -> Vec<PathEntry> { hops.concat() };
        let len = |p: &[PathEntry]| -> f64 { p.iter().map(|&q| self.entry_len(q)).sum() };
        let mut stops = stops.to_vec();
        let mut hops = hops_from(&stops, 0, Arrived::None, &mut hop)?;
        let base = joined(&hops);
        if base.is_empty() {
            return None;
        }
        let turns = self.path_reversals(&base).len();
        for &s in extra {
            if hops.iter().any(|h| self.path_has_node(h, s)) {
                continue;
            }
            let mut best: Option<(f64, usize, Vec<Vec<PathEntry>>)> = None;
            for slot in 1..stops.len() {
                let arrived = if slot >= 2 { Arrived::after(&hops[slot - 2]) } else { Arrived::None };
                let (tvias, trial_stops) = if rules.vias.is_empty() {
                    (vec![], vec![])
                } else {
                    let mut ts = stops.clone();
                    ts.insert(slot, s);
                    let tv = self.hop_vias(&ts, rules.vias, rules.run);
                    (tv, ts)
                };
                let tr = if rules.vias.is_empty() { rules } else { StopRules { vias: &tvias, ..rules } };
                let Some(a) = hop(stops[slot - 1], s, slot - 1, tr, arrived) else { continue };
                let Some(b) = hop(s, stops[slot], slot, tr, Arrived::after(&a)) else { continue };
                let mut t: Vec<Vec<PathEntry>> = hops[..slot - 1].to_vec();
                // the rest of the hops stand where this one arrives as the one it replaces did
                let same = b.last() == hops[slot - 1].last();
                let arrived = Arrived::after(&b);
                t.push(a);
                t.push(b);
                if same {
                    t.extend(hops[slot..].iter().cloned());
                } else {
                    let rest = if trial_stops.is_empty() {
                        hops_from(&stops, slot, arrived, &mut hop)
                    } else {
                        hops_from(&trial_stops, slot + 1, arrived, &mut hop)
                    };
                    let Some(rest) = rest else { continue };
                    t.extend(rest);
                }
                let p = joined(&t);
                if self.path_reversals(&p).len() > turns {
                    continue;
                }
                let c = len(&p);
                if best.as_ref().map_or(true, |x| c < x.0 - 0.001) {
                    best = Some((c, slot, t));
                }
            }
            if let Some((_, slot, t)) = best {
                stops.insert(slot, s);
                hops = t;
            }
        }
        let path = joined(&hops);
        Some((stops, path))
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

    /// The stops an open line's return run written alongside forward `path` names, in its own order: run 1's
    /// `way_stops`, or `stops` reversed where they do not match the path.
    pub fn back_way_stops(&self, stops: &[u32], path: &[PathEntry], rules: StopRules, picks: &[(u32, u32)]) -> Vec<u32> {
        let mut back = self.way_stops(stops, path, rules, picks).map_or_else(|| stops.to_vec(), |w| w.1);
        back.reverse();
        back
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
            let arrive = |p: PathEntry| self.arrive_side(p);
            let Some(side) = arrive(pin) else { continue };
            // the forward run's heading through the stop
            let th = self.node_heading[s as usize] + if side == 0 { 0.0 } else { PI };
            let one = self.one_side(s);
            // T-4036, T-4770: where the platforms name their tracks (an anchor, a station by slot) a run stops where its
            // own track has one
            let anchor = self.by_track(s);
            let has = |p: PathEntry| self.track_of(p).is_some_and(|t| self.platform_on_as(s, t, true).is_some());
            let fwd_miss = if anchor { !has(pin) } else { one.is_some_and(|w| w != side) };
            if let Some(m) = self.sister_pick(sister, stops, s, th).filter(|m| sn.nodes.contains(m)) {
                fwd[j] = m;
            } else if fwd_miss {
                if let Some(m) = pick(s, th) {
                    fwd[j] = m;
                }
            }
            let back_ok = self.partner_entry(pout).is_some() && self.partner_entry(pin).is_some() && if anchor { has(self.reverse_entry(pout)) } else { one.map_or(true, |w| arrive(self.reverse_entry(pout)) == Some(w)) };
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
    /// different stations (a stored pick) or a run could stop at a station other than the one it has: per stop, run 0's heading through it, and
    /// per run the station it stops at and the ones it could (its own platform where it serves that way, then its
    /// group's, `way_group`, none a stop of the line or another stop's pick).
    pub fn stop_ways(&self, l: u32) -> Vec<StopWay> {
        let (stops, path, rules, picks) = (self.line_stops(l), self.line_path(l), self.line_rules(l), self.line_picks(l));
        if path.is_empty() || !stops.iter().any(|&s| self.node_ok(s) && (self.way_limited(s) || self.has_sister_pick(picks, stops, s))) {
            return vec![];
        }
        let Some((fwd, back)) = self.way_stops(stops, path, rules, picks) else { return vec![] };
        let sn = self.stop_nodes_for(path, stops);
        let turns = self.stop_turns(&sn, path);
        let Some((at, stopped)) = self.match_run(&sn.nodes, stops, &turns, rules, &sn.arr) else { return vec![] };
        let rev = self.path_turns(&sn, path);
        let legs = self.legs(stops, rules.ones);
        let last = sn.nodes.len() - 1;
        let mut out = vec![];
        for j in 1..stops.len().saturating_sub(1) {
            let (s, k) = (stops[j], at[j]);
            let th = if legs[j] {
                let Some(h) = self.leg_heading(s).filter(|_| !rules.ones.iter().any(|x| x.0 == s)) else { continue };
                if stopped[j] { h } else { h + PI }
            } else {
                if !stopped[j] || (!self.way_limited(s) && !self.has_sister_pick(picks, stops, s)) || k == 0 || k >= last || rev.contains(&k) {
                    continue;
                }
                let Some(side) = self.arrive_side(sn.arr[k - 1]) else { continue };
                self.node_heading[s as usize] + if side == 0 { 0.0 } else { PI }
            };
            let taken: Vec<u32> = stops.iter().copied().chain(picks.iter().filter(|x| x.0 != s).map(|x| x.1)).collect();
            let choices = |h: f64| -> Vec<u32> {
                let own = self.serves_heading(s, h).then_some(s);
                own.into_iter().chain(self.way_group(s, true).into_iter().filter(|&m| !taken.contains(&m) && self.serves_heading(m, h))).collect()
            };
            let ran = |m: u32, h: f64| if self.serves_heading(m, h) { m } else { u32::MAX };
            let w = StopWay { index: j, heading: th, at: [ran(fwd[j], th), ran(back[j], th + PI)], choices: [choices(th), choices(th + PI)] };
            // shown where the two ways stop at two stations, or a way has a station to pick other than its own; a
            // way that passes with nothing beside is the half dot's alone
            let other = (0..2).any(|r| w.choices[r].iter().any(|&m| m != w.at[r]));
            if (w.at[0] != w.at[1] && !w.at.contains(&u32::MAX)) || other {
                out.push(w);
            }
        }
        out
    }

    /// T-3962: line `l`'s stop `s`, for its run heading `th`, to stop at station `m` (its own, or one beside serving
    /// that way): the picks with that way's replaced. None where `m` does not serve that way.
    pub fn picks_with(&self, l: u32, s: u32, th: f64, m: u32) -> Option<Vec<(u32, u32)>> {
        if !self.serves_heading(m, th) {
            return None;
        }
        let mut picks: Vec<(u32, u32)> = self.line_picks(l).iter().copied().filter(|x| x.0 != s || !self.serves_heading(x.1, th)).collect();
        if m != s {
            picks.push((s, m));
        }
        Some(tidy_picks(&picks, self.line_stops(l), self.line_ones(l)))
    }

    /// T-4909: what a tap on station node `m`, no stop of line `l`, does where `m` is another stop node of the station one
    /// of the line's stops is at: the stand-in the stop's runs may use. T-4715: also where `m` is a staggered one-platform
    /// partner (not a one-way leg station, T-3605) of an interior one-track stop of the line, switching that direction's
    /// stored pick to `m`. None where it is neither (the tap adds a stop as ever) or serves neither way the stop's run 0 goes.
    pub fn stand_in(&self, l: u32, m: u32) -> Option<StandIn> {
        if !self.line_ok(l) || self.is_bus(l) || self.is_ferry(l) || !self.node_ok(m) || !self.is_station(m) {
            return None;
        }
        let (stops, path, rules, picks) = (self.line_stops(l), self.line_path(l), self.line_rules(l), self.line_picks(l));
        if stops.contains(&m) {
            return None;
        }
        let n = stops.len();
        let interior_heading = |j: usize| -> Option<f64> {
            if j == 0 || j + 1 >= n || path.is_empty() {
                return None;
            }
            let sn = self.stop_nodes_for(path, stops);
            let (at, stopped) = self.match_run(&sn.nodes, stops, &self.stop_turns(&sn, path), rules, &sn.arr)?;
            if !stopped[j] || at[j] == 0 || at[j] + 1 >= sn.nodes.len() || self.path_turns(&sn, path).contains(&at[j]) {
                return None;
            }
            let side = self.arrive_side(sn.arr[at[j] - 1])?;
            Some(self.node_heading[stops[j] as usize] + if side == 0 { 0.0 } else { PI })
        };
        if let Some(j) = self.station_of(m).and_then(|st| stops.iter().position(|&s| self.station_of(s) == Some(st))) {
            let s = stops[j];
            // a stand-in a run stops at: the tap takes the stop out, as a tap on the stop does
            if let Some((fwd, back)) = self.way_stops(stops, path, rules, picks) {
                if fwd[j] == m || back[j] == m {
                    return Some(StandIn::Out(s));
                }
            }
            // an end, a stop trains turn back at or a stop this run passes has no way through it: `m` takes its place
            let Some(th) = interior_heading(j) else { return Some(StandIn::Swap(s)) };
            let (along, against) = (self.serves_heading(m, th), self.serves_heading(m, th + PI));
            return match (along, against) {
                (false, false) => None,
                // run 1 alone: its pick (T-4938: a sister-node pick overrides `s` even when `s` serves that way too;
                // a player-set one-way stop keeps no picks, `tidy_picks`)
                (false, true) if !rules.ones.iter().any(|x| x.0 == s) => Some(StandIn::Pick { stop: s, heading: th + PI }),
                (false, true) => None,
                _ => Some(StandIn::Swap(s)),
            };
        }
        // T-4715: staggered one-platform pair on double track (separate stations; one-way leg stations stay two stops, T-3605)
        if self.leg_stop(m) || !self.way_limited(m) || n < 3 || path.is_empty() {
            return None;
        }
        let pick_for_stop = |j: usize| -> Option<StandIn> {
            let s = stops[j];
            if self.leg_stop(s) || !self.way_limited(s) {
                return None;
            }
            let th = interior_heading(j)?;
            match (self.serves_heading(m, th), self.serves_heading(m, th + PI)) {
                (false, true) if !self.serves_heading(s, th + PI) => Some(StandIn::Pick { stop: s, heading: th + PI }),
                (true, false) if !self.serves_heading(s, th) => Some(StandIn::Pick { stop: s, heading: th }),
                _ => None,
            }
        };
        if let Some(p) = (1..n - 1).find(|&j| picks.iter().any(|&(a, b)| a == stops[j] && b == m)).and_then(&pick_for_stop) {
            return Some(p);
        }
        let mi = m as usize;
        let dist = |s: u32| crate::track::frame::wrap_dx(self.node_x[s as usize] - self.node_x[mi]).hypot(self.node_y[s as usize] - self.node_y[mi]);
        (1..n - 1)
            .filter(|&j| !self.leg_stop(stops[j]) && self.way_limited(stops[j]) && self.way_group(stops[j], false).contains(&m))
            .filter_map(|j| pick_for_stop(j).map(|p| (dist(stops[j]), p)))
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .map(|x| x.1)
    }

    /// T-3960: the rule from before stored picks (T-3348, T-3605), which a save that stored none is read by: per
    /// stop a run cannot stop at, the nearest station of its group (`way_group`, no one-way station) whose platform
    /// that run's trains pass on their own track, none a stop of the line.
    pub fn old_picks(&self, stops: &[u32], path: &[PathEntry], rules: StopRules) -> Vec<(u32, u32)> {
        let mut out: Vec<(u32, u32)> = vec![];
        let _ = self.way_runs(stops, path, rules, &[], |s, th| {
            if self.leg_heading(s).is_some() {
                return None;
            }
            let m = self.way_station(s, th, stops, false)?;
            if !out.contains(&(s, m)) {
                out.push((s, m));
            }
            Some(m)
        });
        out
    }

    /// T-3960 (smart allocation, 04-stops): the picks for `stops` on `path` after a stop edit. A stop of `held`
    /// keeps its pick; a stop `fresh` says is new to the line gets one for the run that cannot stop at its own
    /// platform: the nearest station of its group (`way_group`, one-way stations included, so the click on one leg of
    /// a split takes the other leg's station for the other way) whose platform that run's trains pass on their own
    /// track, none a stop of the line or another stop's pick; any other stop keeps none.
    pub fn smart_picks(&self, stops: &[u32], path: &[PathEntry], rules: StopRules, held: &[(u32, u32)], fresh: impl Fn(u32) -> bool) -> Vec<(u32, u32)> {
        let mut out: Vec<(u32, u32)> = held.iter().copied().filter(|x| stops.contains(&x.0)).collect();
        let _ = self.way_runs(stops, path, rules, &[], |s, th| {
            if let Some(m) = self.pick_for(&out, s, th) {
                return Some(m);
            }
            if !fresh(s) {
                return None;
            }
            let taken: Vec<u32> = stops.iter().copied().chain(out.iter().map(|x| x.1)).collect();
            let m = self.way_station(s, th, &taken, true)?;
            out.push((s, m));
            Some(m)
        });
        out
    }

    /// T-3960: the stops of line `l` whose stored pick no longer serves (`way_stops` would not take it): its station
    /// gone, or no longer serving the way it stood in for.
    pub fn picks_gone(&self, l: u32) -> Vec<u32> {
        let picks = self.line_picks(l);
        let mut gone: Vec<u32> = picks.iter().filter(|&&(_, m)| !self.node_ok(m) || !self.is_station(m)).map(|x| x.0).collect();
        if picks.is_empty() || !gone.is_empty() {
            return gone;
        }
        let (stops, path, rules) = (self.line_stops(l), self.line_path(l), self.line_rules(l));
        let _ = self.way_runs(stops, path, rules, &[], |s, th| {
            pick_of(picks, s)?;
            let m = self.pick_for(picks, s, th);
            if m.is_none() && !gone.contains(&s) {
                gone.push(s);
            }
            m
        });
        gone
    }

    /// T-3960: of `picks`, the station stop `s` has for a run heading `th` (radians, world frame): one serving that way.
    fn pick_for(&self, picks: &[(u32, u32)], s: u32, th: f64) -> Option<u32> {
        picks.iter().find(|x| x.0 == s && self.serves_heading(x.1, th)).map(|x| x.1)
    }

    /// Run 0's stop nodes in its order (`way_stops`).
    pub fn fwd_stops_of(&self, stops: &[u32], path: &[PathEntry], rules: StopRules, picks: &[(u32, u32)]) -> Vec<u32> {
        self.way_stops(stops, path, rules, picks).map_or_else(|| stops.to_vec(), |w| w.0)
    }

    /// Run 1's stop nodes in its own order and its path (T-3094, T-3348): the partner lookup
    /// (`partner_back`) where it holds; else the route through them; failing that, the route through
    /// the line's own stops reversed. None when there is no way back. Worked out afresh each call; a
    /// line's own return is `back_run`. With no picks (`back_run_with` takes a line's).
    pub fn back_run_of(&self, stops: &[u32], path: &[PathEntry], rules: StopRules) -> Option<(Vec<u32>, Vec<PathEntry>)> {
        self.back_run_with(stops, path, rules, &[])
    }

    /// `back_run_of` with the stored picks `picks` (T-3960).
    pub fn back_run_with(&self, stops: &[u32], path: &[PathEntry], rules: StopRules, picks: &[(u32, u32)]) -> Option<(Vec<u32>, Vec<PathEntry>)> {
        match self.partner_back(stops, path, rules, picks) {
            Ok(b) => Some(b),
            Err(own) => self.routed_back(stops, path, rules, own),
        }
    }

    /// Run 1's own stop nodes in its order: run 1's `way_stops`, reversed.
    pub(crate) fn back_own(&self, stops: &[u32], path: &[PathEntry], rules: StopRules, picks: &[(u32, u32)]) -> Vec<u32> {
        let mut own = self.way_stops(stops, path, rules, picks).map_or_else(|| stops.to_vec(), |w| w.1);
        own.reverse();
        own
    }

    /// T-3954 (05-sim section 6): the return run as a lookup, no search: the forward path mapped entry by entry,
    /// backward, onto each track's partner (`partner_entry`), where every entry has one and the result stops at run
    /// 1's own stops in order. Else (Err) those stops, for `routed_back`.
    pub fn partner_back(&self, stops: &[u32], path: &[PathEntry], rules: StopRules, picks: &[(u32, u32)]) -> Result<(Vec<u32>, Vec<PathEntry>), Vec<u32>> {
        let rs: Vec<u32> = stops.iter().rev().copied().collect();
        let own = self.back_own(stops, path, rules, picks);
        // T-4024: a partner may end loose where its pair runs on (an added track), so a step onto or off a track with
        // a loose end (T-4067: or one linked by hand) must be a move or a turn its node holds (only such steps are
        // asked: old saves have no such end, so their returns stay as they were)
        let loose = |p: PathEntry| self.track_of(p).is_some_and(|t| self.track(t).apart());
        let back: Option<Vec<PathEntry>> = path.iter().rev().map(|&p| self.partner_entry(p)).collect::<Option<Vec<PathEntry>>>().filter(|b| {
            b.windows(2).all(|w| path_edge(w[0]) == path_edge(w[1]) || !(loose(w[0]) || loose(w[1])) || self.move_ok(w[0], w[1]) || self.turn_ok(w[0], w[1]))
        });
        // T-3651: a one-way station off the forward path is the way back's to stop at, so the forward
        // path run backward (the same track) will not do
        let legs = self.legs(stops, rules.ones);
        let legs_on = stops.iter().zip(&legs).all(|(&s, &l)| !l || self.path_serves(path, s, rules.ones));
        // (an empty path has no stops to move, so `own == rs`)
        if let Some(back) = back.filter(|_| legs_on) {
            let fits = own == rs || {
                let sn = self.stop_nodes_for(&back, &own);
                self.match_run(&sn.nodes, &own, &self.stop_turns(&sn, &back), rules, &sn.arr).is_some()
            };
            // T-4772: and it stops at run 1's platform picks, else it is routed to them; T-4776: and on a platform wherever
            // one serves its way, but where run 0 passes too (the line is refused then, `check_one_track`)
            let on_platforms = || {
                let missed = self.platform_misses(&own, &back, rules);
                missed.is_empty() || { let fwd = self.platform_misses(stops, path, rules); missed.iter().all(|s| fwd.contains(s)) }
            };
            // T-5175: explicit return-run waypoints (`run == 1`) must be passed in their own hops, else route run 1.
            let back_vias_ok = || {
                if !rules.vias.iter().any(|v| v.run == 1 && self.via_live(v)) {
                    return true;
                }
                if own.len() < 2 || back.is_empty() {
                    return false;
                }
                let sn = self.stop_nodes_for(&back, &own);
                let Some((at, _)) = self.match_run(&sn.nodes, &own, &self.stop_turns(&sn, &back), rules.for_run(1), &sn.arr) else {
                    return false;
                };
                rules.vias.iter().filter(|v| v.run == 1 && self.via_live(v)).all(|v| {
                    let k = v.hop_idx as usize;
                    if k + 1 >= own.len() {
                        return false;
                    }
                    let target = self.via_target(v.hop_via());
                    let (a, b) = (at[k].min(back.len()), at[k + 1].min(back.len()));
                    back[a..b].iter().any(|&p| self.via_hits(target, p))
                })
            };
            if fits && self.run_at_picks(&own, &back, rules) && on_platforms() && back_vias_ok() {
                return Ok((own, back));
            }
        }
        Err(own)
    }

    /// T-4772 (b2): a line's return run over `stops` and `path` is its path's partners (`partner_back`): every entry
    /// has one, and where the line has platform picks or return-run waypoints, the lookup satisfies them.
    pub fn partner_return(&self, stops: &[u32], path: &[PathEntry], rules: StopRules, picks: &[(u32, u32)]) -> bool {
        path.iter().all(|&p| self.partner_entry(p).is_some())
            && ((rules.plats.is_empty() && !rules.vias.iter().any(|v| v.run == 1)) || self.partner_back(stops, path, rules, picks).is_ok())
    }

    /// T-5181: when `partner_back` falls back to `routed_back` on a 3+ track line (e.g. because one terminus already has a
    /// `way = 3` turnback stub whose paired slot lost `Track::partner`), prefer the forward path's partner track at every
    /// stop that has no valid platform pick on its return side, so `Aim::tied`'s running-side tie-break never jumps the
    /// return run across tracks onto the opposite outer pair.
    fn back_partner_plats(&self, stops: &[u32], path: &[PathEntry], rules: StopRules, ret_stops: &[u32]) -> Vec<(u32, u8, u8)> {
        if path.is_empty() || !ret_stops.iter().any(|&s| self.node_ok(s) && self.by_track(s)) {
            return vec![];
        }
        let mut out: Vec<(u32, u8, u8)> = rules
            .plats
            .iter()
            .copied()
            .filter(|&(s, side, p)| self.node_ok(s) && side < 2 && self.side_places(s, side).contains(&p))
            .collect();
        let sn = self.stop_nodes_for(path, stops);
        let Some((at, _)) = self.match_run(&sn.nodes, stops, &self.stop_turns(&sn, path), rules, &sn.arr) else {
            return vec![];
        };
        let first_ret = ret_stops.first().copied();
        let mut added = false;
        for (j, &s) in stops.iter().enumerate() {
            if !self.node_ok(s) || !self.by_track(s) || !ret_stops.contains(&s) {
                continue;
            }
            let k = at[j];
            let is_start = Some(s) == first_ret;
            let p_fwd = if is_start {
                if k > 0 { sn.arr[k - 1] } else { path[0] }
            } else if k < sn.arr.len() {
                sn.arr[k]
            } else {
                path[0]
            };
            let e = path_edge(p_fwd);
            if !self.edge_ok(e) || self.edge_tracks[e as usize] < 2 {
                continue;
            }
            let dir_ret = 1 - path_dir(p_fwd);
            let ret_entry = self.partner_entry(p_fwd).or_else(|| {
                let recs = &self.edge_recs[e as usize];
                let s0 = recs.slot_of(path_key(p_fwd))? as usize;
                let ways = self.slot_ways(e);
                let want_bit = if dir_ret == 0 { WAY_AB } else { WAY_BA };
                let cand = (ways.len() % 2 == 0)
                    .then_some(s0 ^ 1)
                    .filter(|&x| x < ways.len() && ways[x] & want_bit != 0)
                    .or_else(|| (0..ways.len()).filter(|&x| x != s0 && ways[x] == (WAY_AB | WAY_BA)).min_by_key(|&x| x.abs_diff(s0)));
                let mate = cand?;
                Some(with_part(entry(e, recs.recs()[mate].key, dir_ret), path_part(p_fwd)))
            });
            let Some(ret) = ret_entry else { continue };
            let got = if is_start {
                self.leave_side(ret)
                    .and_then(|side| Some((side, self.platform_place(s, self.first_stop_point(s, ret)?.platform)?)))
            } else {
                self.arrive_side(ret)
                    .and_then(|side| Some((side, self.arrive_place(s, side, self.track_of(ret)?)?)))
            };
            let Some((side, place)) = got else { continue };
            let places = self.side_places(s, side);
            if places.len() > 1 && places.contains(&place) && !out.iter().any(|x| x.0 == s && x.1 == side) {
                out.push((s, side, place));
                added = true;
            }
        }
        if added { out } else { vec![] }
    }

    /// The return run routed through the network where the partner lookup fails (`own`: run 1's stops in its order):
    /// the route through them, else through the line's own stops reversed.
    fn routed_back(&self, stops: &[u32], path: &[PathEntry], rules: StopRules, own: Vec<u32>) -> Option<(Vec<u32>, Vec<PathEntry>)> {
        let rs: Vec<u32> = stops.iter().rev().copied().collect();
        let back_rules = rules.for_run(1);
        // T-3889: a tram line's, or a stretch of one on tram track
        let tram = self.stops_tram(stops) || self.path_tram(path);
        let paired_own = self.back_partner_plats(stops, path, rules, &own);
        let paired_rs = if own != rs { self.back_partner_plats(stops, path, rules, &rs) } else { vec![] };
        let try_from = |ret_stops: &[u32], paired: &[(u32, u8, u8)], last: PathEntry, fwd_revs: usize| -> Option<Vec<PathEntry>> {
            if !paired.is_empty() {
                if let Ok(p) = self.route_hops_from(ret_stops, StopRules { plats: paired, ..back_rules }, tram, crate::track::net::Arrived::Terminus(last)) {
                    if self.path_reversals(&p).len() <= fwd_revs {
                        return Some(p);
                    }
                }
            }
            if let Ok(p) = self.route_hops_from(ret_stops, back_rules, tram, crate::track::net::Arrived::Terminus(last)) {
                if self.path_reversals(&p).len() <= fwd_revs {
                    return Some(p);
                }
            }
            None
        };
        let try_plain = |ret_stops: &[u32], paired: &[(u32, u8, u8)]| -> Option<Vec<PathEntry>> {
            if !paired.is_empty() {
                if let Ok(p) = self.route_hops_t(ret_stops, StopRules { plats: paired, ..back_rules }, tram) {
                    return Some(p);
                }
            }
            self.route_hops_t(ret_stops, back_rules, tram).ok()
        };
        // T-5049: for an open line whose forward run's last entry can physically reverse (`way == 3`), route the
        // return from that arrival so trains run over the real turnback crossover. Never applies to closed circle loops
        // (whose return runs the opposite way round the circle). Far-side tail-track turnbacks are stored explicitly in
        // `line_back` by `reroute_share_real_loop`.
        if !(stops.len() >= 3 && stops[0] == stops[stops.len() - 1]) {
            if let Some(&last) = path.last() {
                if self.turns_from(last).next().is_some() {
                    let fwd_revs = self.path_reversals(path).len();
                    if let Some(p) = try_from(&own, &paired_own, last, fwd_revs) {
                        return Some((own, p));
                    }
                    if own != rs {
                        if let Some(p) = try_from(&rs, &paired_rs, last, fwd_revs) {
                            return Some((rs, p));
                        }
                    }
                }
            }
        }
        // T-5209: for a closed circle loop, seed the return run leaving `stops[0]` opposite to `path[0]` so asymmetric
        // or 2-stop loops (including those with crossover-touched tracks) route the opposite way round instead of taking
        // the shorter forward arc and failing `back_laps`.
        let balloon = rules.line.is_some_and(|l| self.line_balloon(l));
        if crate::track::net::stops_loop_kind(stops, balloon) == crate::track::net::LoopKind::Circle {
            if let Some(side) = path.first().and_then(|&p0| self.leave_side(p0)) {
                let fwd_revs = self.path_reversals(path).len();
                let arr = crate::track::net::Arrived::Side(side);
                let try_opp = |ret_stops: &[u32], paired: &[(u32, u8, u8)]| -> Option<Vec<PathEntry>> {
                    if ret_stops.first() != stops.first() {
                        return None;
                    }
                    if !paired.is_empty() {
                        if let Ok(p) = self.route_hops_from(ret_stops, StopRules { plats: paired, ..back_rules }, tram, arr) {
                            if self.path_reversals(&p).len() <= fwd_revs {
                                return Some(p);
                            }
                        }
                    }
                    if let Ok(p) = self.route_hops_from(ret_stops, back_rules, tram, arr) {
                        if self.path_reversals(&p).len() <= fwd_revs {
                            return Some(p);
                        }
                    }
                    None
                };
                if let Some(p) = try_opp(&own, &paired_own) {
                    return Some((own, p));
                }
                if own != rs {
                    if let Some(p) = try_opp(&rs, &paired_rs) {
                        return Some((rs, p));
                    }
                }
            }
        }
        if let Some(p) = try_plain(&own, &paired_own) {
            return Some((own, p));
        }
        if own != rs {
            if let Some(p) = try_plain(&rs, &paired_rs) {
                return Some((rs, p));
            }
        }
        None
    }

    /// T-3954: what line `l`'s return run is to keep (`line_back`): its routed return where the partner lookup fails
    /// and a route is found, else None (the lookup, which needs no keeping, or no way back, looked for again later).
    pub fn back_to_keep(&self, l: u32) -> Option<RoutedBack> {
        let (stops, path, rules) = (self.line_stops(l), self.line_path(l), self.line_rules(l));
        if !self.line_ok(l) || self.is_bus(l) || self.is_ferry(l) || path.is_empty() || self.runs_once(l, stops, path) {
            return None;
        }
        if (self.line_exact[l as usize] || crate::track::runs::any_pinned(&self.line_runs[l as usize])) && !self.line_runs[l as usize][1].is_empty() {
            let ex1 = &self.line_runs[l as usize][1];
            let back_nodes: Vec<u32> = ex1.iter().map(|s| s.node).collect();
            let back_stops: Vec<u32> = if self.line_exact[l as usize] {
                back_nodes.clone()
            } else {
                self.back_way_stops(stops, path, rules, self.line_picks(l))
            };
            let has_pin = crate::track::runs::any_pinned(&self.line_runs[l as usize]);
            if let Ok((own, back)) = self.partner_back(stops, path, rules, self.line_picks(l)) {
                if !has_pin && own == back_stops {
                    return None;
                }
                if has_pin {
                    let derived = self.derive_run_exact_stops(&own, &back, rules.for_run(1), crate::track::runs::Pin::Pinned, self.line_picks(l), path.last().copied());
                    if derived.len() == ex1.len() && derived.iter().zip(ex1).all(|(a, b)| a.same_plat(b)) {
                        return None;
                    }
                }
            }
            let tram = self.stops_tram(stops) || self.stops_tram(&back_nodes) || self.path_tram(path);
            return if has_pin {
                self.route_exact_hops(ex1, rules.for_run(1), tram, Arrived::None)
            } else {
                self.route_hops_t(&back_nodes, rules.for_run(1), tram)
            }
            .ok()
            .map(|p| RoutedBack { stops: back_stops, path: p });
        }
        let own = self.partner_back(stops, path, rules, self.line_picks(l)).err()?;
        self.routed_back(stops, path, rules, own).map(|(stops, path)| RoutedBack { stops, path })
    }

    /// T-3960: the lines a load found no stored picks for (`picks_due`: a save from before them) take the picks the
    /// rule of that time gives (`old_picks`), so they run as they did; with no undo, before their returns are kept.
    pub fn keep_old_picks(&mut self) {
        for l in std::mem::take(&mut self.picks_due) {
            if !self.line_ok(l) || self.is_bus(l) || self.is_ferry(l) {
                continue;
            }
            let picks = self.old_picks(self.line_stops(l), self.line_path(l), self.line_rules(l));
            self.line_picks[l as usize] = tidy_picks(&picks, self.line_stops(l), self.line_ones(l));
        }
    }

    /// T-3954: every rail line that keeps no return run — or whose old save carried a stale one that `check_route_with`
    /// now refuses while the worked-out return still runs — routes its own where it needs one (`back_to_keep`), with no
    /// undo: on a load, and where everything is derived again.
    pub fn keep_backs(&mut self) {
        for l in 0..self.line_count() as u32 {
            let stale = self.line_back[l as usize].is_some()
                && self.check_route_with(l, self.line_stops(l), self.line_path(l), self.line_runs_once(l), self.line_back[l as usize].as_ref(), self.line_rules(l), self.line_picks(l)).is_err()
                && self.check_route_with(l, self.line_stops(l), self.line_path(l), self.line_runs_once(l), None, self.line_rules(l), self.line_picks(l)).is_ok();
            if self.line_back[l as usize].is_none() || stale {
                self.line_back[l as usize] = self.back_to_keep(l);
            }
        }
    }

    /// Line `l`'s return run: its stored return (`line_back`), else worked out (`back_run_of`).
    /// None when the line runs once round (one-way loop, E4).
    pub fn back_run(&self, l: u32) -> Option<(Vec<u32>, Vec<PathEntry>)> {
        if self.line_runs_once(l) {
            return None;
        }
        if let Some(b) = self.line_back.get(l as usize).and_then(|b| b.as_ref()) {
            return Some((b.stops.clone(), b.path.clone()));
        }
        if (self.line_exact[l as usize] || crate::track::runs::any_pinned(&self.line_runs[l as usize])) && self.line_runs.get(l as usize).is_some_and(|r| !r[1].is_empty()) {
            let (stops, path, rules) = (self.line_stops(l), self.line_path(l), self.line_rules(l));
            if path.is_empty() || self.runs_once(l, stops, path) {
                return None;
            }
            let ex1 = &self.line_runs[l as usize][1];
            let back_nodes: Vec<u32> = ex1.iter().map(|s| s.node).collect();
            let back_stops: Vec<u32> = if self.line_exact[l as usize] {
                back_nodes.clone()
            } else {
                self.back_way_stops(stops, path, rules, self.line_picks(l))
            };
            let has_pin = crate::track::runs::any_pinned(&self.line_runs[l as usize]);
            if let Ok((own, back)) = self.partner_back(stops, path, rules, self.line_picks(l)) {
                if !has_pin && own == back_stops {
                    return Some((own, back));
                }
                if has_pin {
                    let derived = self.derive_run_exact_stops(&own, &back, rules.for_run(1), crate::track::runs::Pin::Pinned, self.line_picks(l), path.last().copied());
                    if derived.len() == ex1.len() && derived.iter().zip(ex1).all(|(a, b)| a.same_plat(b)) {
                        return Some((own, back));
                    }
                }
            }
            let tram = self.stops_tram(stops) || self.stops_tram(&back_nodes) || self.path_tram(path);
            return if has_pin {
                self.route_exact_hops(ex1, rules.for_run(1), tram, Arrived::None)
            } else {
                self.route_hops_t(&back_nodes, rules.for_run(1), tram)
            }
            .ok()
            .map(|p| (back_stops, p));
        }
        self.back_run_with(self.line_stops(l), self.line_path(l), self.line_rules(l), self.line_picks(l))
    }
}
