//! T-4749: the line tool's platform buttons (track-and-service.md "Platform stops"): each platform of a station a line
//! may stop at is on or off by itself, a through station's two (one each way) and a one-way or one-track station's one.

use super::lines::{edited_stops, edited_stops_memo, settle_picks, settle_stops, settle_stops_locked};
use super::*;
use crate::track::compile::{WAY_AB, WAY_BA};
use crate::track::net::{extract_virtual_hops, path_dir, path_edge, path_key};
use crate::track::perdir::pick_of;

/// The side of a station's only platform (`Network::way_limited`): a one-way station's or a one-track station's.
const ONLY: u8 = 2;
/// A `line_platforms` row's place where its platform names no track (a station by the node's axis, one platform a way).
const NO_PLACE: f64 = 255.0;

/// T-5237: what a click on one platform button would meet (`platform_reach`), so its hover and its refusal give the
/// click's own reason: taken (a crossover offer counts), no route (`LinePath`, `InsertStop`), no room for the crossovers
/// it needs between two stations (`NoRoomForCrossovers`), or only tram track joins it (`TramTrack`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum PlatReach {
    Ok,
    NoRoute,
    NoRoom(u32, u32),
    Tram,
}

impl PlatReach {
    /// `[why, from, to]`: why 1 taken, 0 no route, 2 no room between stations `from` and `to`, 3 tram track
    fn row(self) -> [f64; 3] {
        match self {
            PlatReach::Ok => [1.0, 0.0, 0.0],
            PlatReach::NoRoute => [0.0, 0.0, 0.0],
            PlatReach::NoRoom(from, to) => [2.0, from as f64, to as f64],
            PlatReach::Tram => [3.0, 0.0, 0.0],
        }
    }

    /// The crossover placer's answer as the click would take it (`finish_placer`): an offer is taken, no room refused
    /// with its stations; None where no crossover reaches it either.
    fn placed(outcome: &crossovers::PlacerOutcome) -> Option<PlatReach> {
        match *outcome {
            crossovers::PlacerOutcome::Offer => Some(PlatReach::Ok),
            crossovers::PlacerOutcome::NoRoom { from, to } => Some(PlatReach::NoRoom(from, to)),
            crossovers::PlacerOutcome::Unreachable => None,
        }
    }
}

/// The way trains run at a one-way or one-track station (radians, world frame), as `line_stop_ways` draws it.
fn only_heading(net: &Network, s: u32) -> Option<f64> {
    net.leg_heading(s).or_else(|| net.one_side(s).map(|w| net.node_heading[s as usize] + if w == 0 { 0.0 } else { PI }))
}

/// The sides of station `s` with a button each: a through station's two (`can_one_stop`; the port side its trains
/// arrive by, as `LineData::ones`), else a station's only platform where it serves one way.
fn platform_sides(net: &Network, s: u32) -> &'static [u8] {
    if !net.node_ok(s) || !net.is_station(s) || net.is_port(s) || net.trackless(s) {
        &[]
    } else if net.can_one_stop(s) {
        &[0, 1]
    } else if only_heading(net, s).is_some() {
        &[ONLY]
    } else if let Some(side) = buffer_side(net, s) {
        if side == 0 { &[0] } else { &[1] }
    } else {
        &[]
    }
}

/// T-4773: the one port side of a buffer-stop terminal (a station at a track's end) where two or more of its platforms,
/// each on its own track, serve the trains arriving there: a line's pick there says which one it ends at.
fn buffer_side(net: &Network, s: u32) -> Option<u8> {
    let p = &net.node_ports[s as usize];
    (p.n == 1 && net.by_track(s) && net.side_places(s, p.side[0]).len() > 1).then_some(p.side[0])
}

/// T-5140: resolve `(edge, slot, want_way_bit)` for platform `place` of `by_track` station `s` on arrival `side` (0 or 1).
fn track_at_place(net: &Network, s: u32, side: u8, place: u8) -> Option<(u32, usize, u8)> {
    if side >= 2 || !net.node_ok(s) || !net.by_track(s) {
        return None;
    }
    if let Some((e, _)) = net.anchor_of(s).filter(|a| net.edge_ok(a.0)) {
        let slot = net.edge_recs[e as usize].slot_of(place)? as usize;
        let bit = if side == 0 { WAY_AB } else { WAY_BA };
        return Some((e, slot, bit));
    }
    let p = &net.node_ports[s as usize];
    let k = (0..p.n as usize).find(|&k| p.side[k] == side && net.edge_ok(p.end[k] >> 1))?;
    let c = p.end[k];
    let e = c >> 1;
    let w = c & 1;
    let n = net.edge_recs[e as usize].recs().len();
    let as_is = (p.side[k] == 1) == (w == 0);
    let slot = if as_is { place as usize } else { n.checked_sub(1 + place as usize)? };
    if slot >= n {
        return None;
    }
    let bit = if w == 0 { WAY_BA } else { WAY_AB };
    Some((e, slot, bit))
}

/// T-5140: whether platform `place` of `by_track` station `s` can serve `side` (0 or 1) for `open_line` in Exact stops
/// mode: either its track already carries `side`, or it is a flexible multi-track slot not purpose-barred and not
/// manually locked one-way (`TrackRec::set` on 3+ tracks).
fn place_flexible(net: &Network, s: u32, side: u8, place: u8, open_line: Option<u32>) -> bool {
    let Some((e, slot, bit)) = track_at_place(net, s, side, place) else { return false };
    let recs = net.edge_recs[e as usize].recs();
    let Some(rec) = recs.get(slot) else { return false };
    if !net.key_open_to(e, rec.key, open_line) {
        return false;
    }
    if net.slot_ways(e).get(slot).copied().unwrap_or(0) & bit != 0 {
        return true;
    }
    let n = recs.len();
    n >= 2 && !(n >= 3 && rec.set)
}

/// T-5140: all platform places at `by_track` station `s` shown for `side` (0 or 1) on an exact line.
fn exact_places_for_side(net: &Network, s: u32, side: u8, open_line: Option<u32>) -> Vec<u8> {
    net.station_places(s).into_iter().filter(|&p| place_flexible(net, s, side, p, open_line)).collect()
}

/// T-5140: trace track `slot` of multi-track piece `e` along its corridor, walking through both plain 2-port joints
/// and crossover turnouts (nodes where exactly one same-count piece continues on the opposite side), stopping at real
/// branches or track-count changes. Returns `(piece, slot, walked_ab)` like `Network::track_trace`.
fn corridor_trace(net: &Network, e: u32, slot: u8) -> Vec<(u32, u8, bool)> {
    let k = if net.edge_ok(e) { net.edge_tracks[e as usize] } else { 0 };
    if k < 2 || slot >= k {
        return vec![];
    }
    let mut seen = std::collections::HashSet::from([e]);
    let (mut ahead, mut behind) = (vec![(e, slot, true)], vec![]);
    for back in [false, true] {
        let (mut cur, mut fwd, left) = (e, !back, if back { k - 1 - slot } else { slot });
        loop {
            let n = net.end_node(cur, fwd as u32) as usize;
            let p = &net.node_ports[n];
            let here = cur << 1 | fwd as u32;
            let Some(mine) = p.find(cur, fwd as u32) else { break };
            let my_side = p.side[mine];
            let mut cands = (0..p.n as usize).filter_map(|j| {
                let c = p.end[j];
                let q = c >> 1;
                (c != here && p.side[j] != my_side && net.edge_ok(q) && net.edge_tracks[q as usize] == k).then_some(c)
            });
            let (Some(o), None) = (cands.next(), cands.next()) else { break };
            let q = o >> 1;
            if !seen.insert(q) {
                break;
            }
            let f = o & 1 == 0;
            let s = if f { left } else { k - 1 - left };
            if back { behind.push((q, s, !f)) } else { ahead.push((q, s, f)) }
            (cur, fwd) = (q, f);
        }
    }
    behind.reverse();
    behind.extend(ahead);
    behind
}

/// T-5140: sides shown for station `s`; in exact mode, any `by_track` through station on a multi-track bundle offers
/// both sides `[0, 1]` so unassigned tracks keep all `2n` buttons even if their default ways share one direction.
fn platform_sides_for(net: &Network, s: u32, exact: bool) -> &'static [u8] {
    if !exact {
        return platform_sides(net, s);
    }
    if !net.node_ok(s) || !net.is_station(s) || net.is_port(s) || net.trackless(s) {
        return &[];
    }
    let through = net.anchor_of(s).is_some() || net.node_ports[s as usize].n == 2;
    if net.by_track(s) && through && !net.leg_stop(s) {
        let multi = net
            .anchor_of(s)
            .map(|(e, _)| net.edge_ok(e) && net.edge_recs[e as usize].n() >= 2)
            .unwrap_or_else(|| net.node_ports[s as usize].ends().iter().any(|&c| net.edge_ok(c >> 1) && net.edge_recs[(c >> 1) as usize].n() >= 2));
        if multi {
            return &[0, 1];
        }
    }
    platform_sides(net, s)
}

/// The way trains run at platform `side` of station `s`: arriving by side 0 runs along the node's heading.
fn heading(net: &Network, s: u32, side: u8) -> Option<f64> {
    if side == ONLY { only_heading(net, s) } else { Some(net.node_heading[s as usize] + if side == 0 { 0.0 } else { PI }) }
}

/// The side of through station `p` whose trains run against those of stop `t` served one way (`t`'s pick).
fn side_against(net: &Network, t: u32, p: u32) -> Option<u8> {
    let a = only_heading(net, t)?;
    [0u8, 1].into_iter().find(|&w| heading(net, p, w).is_some_and(|b| (a + PI - b).cos() > 0.0))
}

/// T-5122: the single platform side (0 or 1) that an exact line uses at end stop `k` of `d`.
pub(super) fn exact_end_side(net: &Network, d: &LineData, k: usize) -> Option<u8> {
    let s = *d.stops.get(k)?;
    if d.stops.len() == 1 || d.path.is_empty() {
        return d.ones.iter().find(|x| x.0 == s).and_then(|&(_, w)| (w < 2).then_some(w));
    }
    if k + 1 == d.stops.len() {
        d.path.last().and_then(|&p| net.arrive_side(p))
    } else {
        d.path.first().and_then(|&p| net.leave_side(p).map(|w| 1 - w))
    }
}

/// T-5122: on an exact line, a former simple terminus that becomes an interior stop after a new stop is added
/// keeps only the single platform side it had, rather than implicitly auto-adding its opposite platform.
pub(super) fn preserve_exact_ends(net: &Network, before: &LineData, d: &mut LineData, new_stops: &[u32]) {
    if !before.exact || before.stops.len() < 2 || new_stops.len() <= before.stops.len() || closed(new_stops) {
        return;
    }
    let old_n = before.stops.len();
    for (old_k, &s) in [(0, &before.stops[0]), (old_n - 1, &before.stops[old_n - 1])] {
        let now_interior = new_stops.iter().position(|&x| x == s).is_some_and(|k| k > 0 && k + 1 < new_stops.len());
        if !now_interior || !net.can_one_stop(s) || net.station_upgrades(s) & crate::track::upgrades::TERMINAL != 0 {
            continue;
        }
        if let Some(side) = exact_end_side(net, before, old_k) {
            if net.side_places(s, side).len() < 2 {
                d.ones.retain(|x| x.0 != s);
                d.ones.push((s, side));
            }
        }
    }
}

/// Whether line `d`'s trains stop at platform `side` of station `s`. At an end both of a through station's are
/// (a stop there is served as any stop, T-3711), except on an exact line at a simple terminus (no Terminal upgrade
/// and 1 platform on this side), which uses only the single platform its trains arrive/depart on (T-5122); a station
/// another stop picked for its other way (`LineData::picks`) has the platform that way.
fn platform_on(net: &Network, d: &LineData, s: u32, side: u8) -> bool {
    let n = d.stops.len();
    if let Some(k) = d.stops.iter().position(|&x| x == s) {
        if side == ONLY {
            return true;
        }
        if k == 0 || k + 1 == n {
            if d.exact && net.station_upgrades(s) & crate::track::upgrades::TERMINAL == 0 && net.side_places(s, side).len() < 2 {
                if let Some(w) = exact_end_side(net, d, k) {
                    return w == side;
                }
            }
            return true;
        }
        return match d.ones.iter().find(|x| x.0 == s) {
            Some(&(_, w)) if w < 2 => w == side,
            _ => true,
        };
    }
    let Some(&(t, _)) = d.picks.iter().find(|x| x.1 == s) else { return false };
    side == ONLY || side_against(net, t, s).map_or(true, |w| w == side)
}

#[wasm_bindgen]
impl TrackApi {
    /// T-4749: the platforms of the network line `line` could stop at by their own buttons, `[node, side, heading, on,
    /// place, across]` each: side 0 and 1 a through station's two, 2 a one-way or one-track station's one
    /// (`platform_sides`); heading the way its trains run there (radians, world frame); on 1 where the line's trains stop
    /// there (`platform_on`). T-4773: one row per platform a side has, `place` its key for `platform_stop` (255 where
    /// the platform names no track) and `across` where it lies across the station, in tracks, growing to the right of
    /// the heading side 0 runs along; where a side has two or more platforms `on` is the one the line's pick names
    /// there. At a line's end only the side its trains arrive by has rows. Empty for a loop and a bus or ferry line,
    /// whose stops are clicked whole.
    pub fn line_platforms(&self, line: u32) -> Vec<f64> {
        let net = &self.w.net;
        let Some(d) = net.line_data(line) else { return vec![] };
        if d.bus.is_some() || d.ferry.is_some() || closed(&d.stops) {
            return vec![];
        }
        let mut out = vec![];
        for s in 0..net.node_count() as u32 {
            station_platforms(net, line, &d, s, &mut out);
        }
        out
    }

    /// T-5195, T-5237: what a click would meet at every platform row `line_platforms` emits at `station`, matching
    /// `platform_stop` without mutating state: `[side, place, why, from, to]` each, `why` as `PlatReach::row`.
    pub fn platform_reach(&mut self, line: u32, station: u32) -> Vec<f64> {
        let rows = {
            let net = &self.w.net;
            let Some(d) = net.line_data(line) else { return vec![] };
            if d.bus.is_some() || d.ferry.is_some() || closed(&d.stops) {
                return vec![];
            }
            let mut buf = vec![];
            station_platforms(net, line, &d, station, &mut buf);
            buf
        };
        let mut out = Vec::with_capacity(rows.len() / 6 * 5);
        let mut shared_memo = HopMemo::for_station_reach(station);
        let mut shared_relaxed = RelaxedMemo::default();
        for c in rows.chunks_exact(6) {
            let (side, on, place) = (c[1] as u8, c[3] == 1.0, c[4] as u32);
            let why = if on { PlatReach::Ok } else { self.can_platform_stop(line, station, side, place, &mut shared_memo, &mut shared_relaxed) };
            out.extend([side as f64, place as f64]);
            out.extend(why.row());
        }
        out
    }

    /// T-5140: other rail lines occupying each platform direction `[node, side, place, other_line]` for an exact line
    /// (`line` and its hidden twins excluded). Includes both lines stopping at and lines passing through each platform track.
    pub fn line_platform_users(&self, line: u32) -> Vec<f64> {
        let net = &self.w.net;
        let Some(d) = net.line_data(line) else { return vec![] };
        if !d.exact || d.bus.is_some() || d.ferry.is_some() || closed(&d.stops) {
            return vec![];
        }
        let my_root = net.line_parent(line);
        let mut seen: std::collections::HashSet<(u32, u8, u8, u32)> = Default::default();
        let mut out: Vec<f64> = vec![];
        let mut push = |s: u32, side: u8, place: u8, vis: u32| {
            if seen.insert((s, side, place, vis)) {
                out.extend([s as f64, side as f64, place as f64, vis as f64]);
            }
        };
        for other in 0..net.line_count() as u32 {
            if !net.line_ok(other) || net.is_bus(other) || net.is_ferry(other) {
                continue;
            }
            let vis = net.line_parent(other);
            if vis == my_root {
                continue;
            }
            let path = net.line_path(other);
            if path.is_empty() {
                continue;
            }
            // 1. Stops at `by_track` stations (forward and return)
            for (s, side, place) in net.line_places(other) {
                if side < 2 {
                    push(s, side, place, vis);
                }
            }
            // 2. Arrivals and departures on every traversed hop (catches express pass-throughs on anchor & node stations
            //    without falsely marking unreached anchors further down the same piece)
            let back = net.back_path(other);
            let entries = path.iter().copied().chain(back.into_iter().flatten());
            for pe in entries {
                let e = path_edge(pe);
                let key = path_key(pe);
                let dir = path_dir(pe) as u8;
                let (from, to) = net.path_nodes(pe);
                if net.node_ok(to) && net.is_station(to) {
                    if net.by_track(to) {
                        if let (Some(side), Some(tr)) = (net.arrive_side(pe), net.track_of(pe)) {
                            if side < 2 {
                                if let Some(place) = net.arrive_place(to, side, tr) {
                                    push(to, side, place, vis);
                                }
                            }
                        }
                    } else if let Some(side) = net.arrive_side(pe) {
                        if side < 2 {
                            push(to, side, NO_PLACE as u8, vis);
                        }
                    }
                }
                if net.node_ok(from) && net.is_station(from) && net.by_track(from) {
                    if net.anchor_of(from).is_some_and(|a| a.0 == e) {
                        if dir < 2 && net.station_places(from).contains(&key) {
                            push(from, dir, key, vis);
                        }
                    } else if let (Some(leave), Some(tr)) = (net.leave_side(pe), net.track_of(pe)) {
                        let side = 1 - leave;
                        if side < 2 {
                            if let Some(place) = net.arrive_place(from, side, tr) {
                                push(from, side, place, vis);
                            }
                        }
                    }
                }
            }
        }
        out
    }

    /// T-4749: a click on platform `side` of `station` (as `line_platforms` lists them) for line `id`. Off, the
    /// line's trains stop there that way: a stop of its own served one way, or, where its other platform is already
    /// stopped at, served both ways. On, they stop there no more and the station's other platform keeps its trains: a
    /// through station served both ways is served the other way only; a stop's only platform goes, and the station
    /// picked for its other way becomes the stop. At a line's end the stop goes. 2 when there is nowhere to put it.
    ///
    /// T-4773: `place` is the platform's key from `line_platforms` (255 where it names none). Where its side has two or
    /// more platforms, a click on one the line's pick there is not on moves the pick (the stop served that way again if
    /// it was not, the station added with the pick if the line did not stop there): the line is routed with its other
    /// picks as they are, and with only the new one where they leave it no way to reach it, else refused (2).
    pub fn platform_stop(&mut self, id: u32, station: u32, side: u32, place: u32) -> u32 {
        let Some(d0) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        let side = side.min(ONLY as u32) as u8;
        if d0.bus.is_some() || d0.ferry.is_some() || closed(&d0.stops) || !platform_sides_for(&self.w.net, station, d0.exact).contains(&side) {
            return self.refuse(Issue::LinePath { line: id });
        }
        // T-5140: on an exact line, clicking a flexible unassigned track in the opposite direction adjusts its way
        // along its traced stretch (flipping when unoccupied & another track covers the opposite way, else two-way)
        // atomically in the same undoable edit. Turning an already-on exact stop off never adjusts track ways.
        let exact_already_on = d0.exact && exact_has_plat(&self.w.net, &d0, station, side, place, None);
        let way_ops = if d0.exact && !exact_already_on && side < 2 && place < NO_PLACE as u32 {
            self.flex_way_ops_for(id, station, side, place as u8)
        } else {
            vec![]
        };
        let pre_inv = if way_ops.is_empty() {
            None
        } else {
            match self.w.sketch(Op::Batch(way_ops.clone()), false) {
                Ok(inv) => Some(inv),
                Err(mut v) => return self.refuse(v.swap_remove(0)),
            }
        };
        self.platform_stop_with_pre(id, station, side, place, way_ops, pre_inv)
    }

    /// T-5263 / T-5244 Stage 3: remove a single exact stop at `(run, idx)` from exact-mode line `id`. Always succeeds
    /// (never auto-adds/auto-removes other stops); if the remaining stops cannot be routed or have < 2 stops, the line
    /// is left not running (`path = []`) with its remaining `exact_stops` intact.
    pub fn remove_exact_stop(&mut self, id: u32, run: u32, idx: u32) -> u32 {
        let Some(mut d) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        if !d.exact || d.bus.is_some() || d.ferry.is_some() || self.w.net.is_share(id) {
            return self.refuse(Issue::LinePath { line: id });
        }
        let r = (run as usize).min(1);
        let i = idx as usize;
        if i >= d.exact_stops[r].len() {
            return self.refuse(Issue::LinePath { line: id });
        }
        let removed = d.exact_stops[r].remove(i);
        // A shared terminus is shown once in the list (run 0 end + matching run 1 end): remove its twin end too.
        if r == 0 && i == 0 && d.exact_stops[1].last() == Some(&removed) {
            d.exact_stops[1].pop();
        } else if r == 0 && i == d.exact_stops[0].len() && d.exact_stops[1].first() == Some(&removed) {
            d.exact_stops[1].remove(0);
        } else if r == 1 && i == 0 && d.exact_stops[0].last() == Some(&removed) {
            d.exact_stops[0].pop();
        } else if r == 1 && i == d.exact_stops[1].len() && d.exact_stops[0].first() == Some(&removed) {
            d.exact_stops[0].remove(0);
        }
        self.commit_exact_removal(id, d)
    }

    /// T-5263 / T-5244 Stage 3: insert `(station, side, place)` into exact-mode line `id` right after `(run, after_idx)`,
    /// preserving the clicked `(side, place)` and explicitly allowing duplicate stops (`allow_dup = true`).
    pub fn add_exact_stop_after(&mut self, id: u32, run: u32, after_idx: u32, station: u32, side: u32, place: u32) -> u32 {
        let Some(d0) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        if !d0.exact || d0.bus.is_some() || d0.ferry.is_some() || self.w.net.is_share(id) {
            return self.refuse(Issue::LinePath { line: id });
        }
        if !self.w.net.node_ok(station) || self.w.net.platform_len(station) == 0 {
            return self.refuse(Issue::StopNotStation { line: id, node: station });
        }
        if self.w.net.is_port(station) {
            return self.refuse(Issue::PortStop { line: id });
        }
        let side_u8 = side.min(crate::track::net::EXACT_ONLY as u32) as u8;
        let place_opt = (place < NO_PLACE as u32).then_some(place as u8);
        let way_ops = if side_u8 < 2 && place_opt.is_some() {
            self.flex_way_ops_for(id, station, side_u8, place_opt.unwrap())
        } else {
            vec![]
        };
        let mut pre_inv = if way_ops.is_empty() {
            None
        } else {
            match self.w.sketch(Op::Batch(way_ops.clone()), false) {
                Ok(inv) => Some(inv),
                Err(mut v) => return self.refuse(v.swap_remove(0)),
            }
        };
        let unsketch = |this: &mut Self, inv: &mut Option<Op>| {
            if let Some(i) = inv.take() {
                this.w.unsketch(i);
            }
        };
        let mut d = match self.w.net.line_data(id) {
            Some(d) => d,
            None => {
                unsketch(self, &mut pre_inv);
                return self.refuse(Issue::NoSuchLine { line: id });
            }
        };
        let r = (run as usize).min(1);
        let pos = if d.exact_stops[r].is_empty() { 0 } else { (after_idx as usize + 1).min(d.exact_stops[r].len()) };
        let new_stop = crate::track::net::ExactStop { node: station, side: side_u8, place: place_opt };
        if (pos > 0 && d.exact_stops[r][pos - 1].node == station) || (pos < d.exact_stops[r].len() && d.exact_stops[r][pos].node == station) {
            unsketch(self, &mut pre_inv);
            return self.refuse(Issue::StopTwice { line: id, node: station });
        }
        d.exact_stops[r].insert(pos, new_stop);
        d.stops = d.exact_stops[0].iter().map(|s| s.node).collect();
        d.hand = true;
        let back_nodes: Vec<u32> = d.exact_stops[1].iter().map(|s| s.node).collect();
        let tram = self.w.net.stops_tram(&d.stops) || self.w.net.stops_tram(&back_nodes) || self.w.net.path_tram(&d.path);
        let back_needed = !d.one_way && !closed(&d.stops) && !d.exact_stops[1].is_empty();
        let fwd_res = if d.exact_stops[0].len() >= 2 {
            self.w.net.route_exact_hops(&d.exact_stops[0], d.rules(id).for_run(0), tram, crate::track::net::Arrived::None)
        } else {
            Ok(vec![])
        };
        let back_res = if back_needed {
            if d.exact_stops[1].len() >= 2 {
                self.w.net
                    .route_exact_hops(&d.exact_stops[1], d.rules(id).for_run(1), tram, crate::track::net::Arrived::None)
                    .map(|bp| Some(crate::track::net::RoutedBack { stops: back_nodes.clone(), path: bp }))
            } else {
                Err(0)
            }
        } else {
            Ok(None)
        };
        if let (Ok(fp), Ok(bp)) = (fwd_res, back_res) {
            d.path = fp;
            let extra = if bp.is_some() {
                Some(Op::Back { id, back: bp })
            } else if self.w.net.line_back.get(id as usize).and_then(|b| b.as_ref()).is_some() {
                Some(Op::Back { id, back: None })
            } else {
                None
            };
            unsketch(self, &mut pre_inv);
            return self.run_line_turnbacks_inner(id, d, extra, way_ops, true);
        }
        let outcome = self.plan_crossovers_for_edit(crossovers::PendingLineEdit::Line {
            id,
            data: d,
            pick: place_opt.filter(|_| side_u8 < 2).map(|p| (station, side_u8, p)),
            req_side: (side_u8 < 2).then_some((station, side_u8)),
            force: None,
            drop_back: false,
            allow_dup: true,
        });
        if matches!(outcome, crossovers::PlacerOutcome::Offer) {
            if let Some(offer) = self.crossover_offer.as_mut() {
                offer.pre_ops = way_ops;
            }
            unsketch(self, &mut pre_inv);
            if let Some(code) = self.finish_placer(id, outcome) {
                return code;
            }
            return self.refuse(Issue::LinePath { line: id });
        }
        unsketch(self, &mut pre_inv);
        if let Some(code) = self.finish_placer(id, outcome) {
            return code;
        }
        self.refuse(Issue::LinePath { line: id })
    }
}

impl TrackApi {
    /// T-5140: compute track-way ops along `track_trace` when an exact-mode click targets a flexible track at
    /// `(station, side, place)` whose current way lacks `side`. Flips cleanly to `want` when no line uses the opposite
    /// direction and another track on the piece still carries it; otherwise upgrades to two-way (`WAY_AB | WAY_BA`).
    fn flex_way_ops_for(&mut self, id: u32, station: u32, side: u8, place: u8) -> Vec<Op> {
        let net = &self.w.net;
        let open = net.line_rules(id).line;
        if !place_flexible(net, station, side, place, open) {
            return vec![];
        }
        let Some((edge, slot, want_bit)) = track_at_place(net, station, side, place) else { return vec![] };
        if net.slot_ways(edge).get(slot).copied().unwrap_or(0) & want_bit != 0 {
            return vec![];
        }
        let trace = corridor_trace(net, edge, slot as u8);
        if trace.is_empty() {
            return vec![];
        }
        let mut pieces: Vec<(u32, EdgeData)> = vec![];
        for (p, s, fwd) in trace {
            let want_p = if fwd { want_bit } else { (WAY_AB | WAY_BA) ^ want_bit };
            let opp_p = (WAY_AB | WAY_BA) ^ want_p;
            let opp_dir = if opp_p == WAY_AB { 0u32 } else { 1u32 };
            let ways_now = net.slot_ways(p);
            if ways_now.get(s as usize).copied().unwrap_or(0) & want_p != 0 {
                continue;
            }
            let key = net.edge_recs[p as usize].recs()[s as usize].key;
            let opp_used = (0..net.line_count() as u32).any(|l| {
                if !net.line_ok(l) || net.is_bus(l) || net.is_ferry(l) {
                    return false;
                }
                let hit = |pe: crate::track::net::PathEntry| path_edge(pe) == p && path_key(pe) == key && path_dir(pe) == opp_dir;
                net.line_path(l).iter().copied().any(hit) || net.back_path(l).is_some_and(|bp| bp.into_iter().any(hit))
            });
            let other_has_opp = ways_now.iter().enumerate().any(|(i, &w)| i != s as usize && w & opp_p != 0);
            let new_way = if opp_used || !other_has_opp { WAY_AB | WAY_BA } else { want_p };
            let pin = net.voted_ways(p).is_some_and(|v| v[s as usize] & want_p == 0);
            let k = match pieces.iter().position(|x| x.0 == p) {
                Some(k) => k,
                None => {
                    let Some(ed) = net.edge_data(p) else { continue };
                    pieces.push((p, ed));
                    pieces.len() - 1
                }
            };
            pieces[k].1.tracks.set_slot_way_auto(s as usize, new_way, net.right_hand, pin);
        }
        if pieces.is_empty() {
            return vec![];
        }
        let edges: Vec<u32> = pieces.iter().map(|x| x.0).collect();
        let mut ops: Vec<Op> = pieces.into_iter().map(|(pid, d)| Op::Edge { id: pid, data: Some(d) }).collect();
        if let Ok((st_ops, _)) = self.way_station_ops(&ops, &edges) {
            ops.extend(st_ops);
        }
        let conns = self.way_conns(&ops);
        ops.extend(conns);
        ops
    }

    fn platform_stop_with_pre(&mut self, id: u32, station: u32, side: u8, place: u32, pre_ops: Vec<Op>, mut pre_inv: Option<Op>) -> u32 {
        let unsketch = |this: &mut Self, inv: &mut Option<Op>| {
            if let Some(i) = inv.take() {
                this.w.unsketch(i);
            }
        };
        let Some(mut d) = self.w.net.line_data(id) else {
            unsketch(self, &mut pre_inv);
            return self.refuse(Issue::NoSuchLine { line: id });
        };
        let net = &self.w.net;
        if d.exact && exact_has_plat(net, &d, station, side, place, None) {
            d.exact_stops[0].retain(|es| !exact_matches_plat(net, es, station, side, place, None));
            d.exact_stops[1].retain(|es| !exact_matches_plat(net, es, station, side, place, None));
            unsketch(self, &mut pre_inv);
            return self.commit_exact_removal(id, d);
        }
        let on = platform_on(net, &d, station, side);
        let n = d.stops.len();
        let places = if side < 2 { net.side_places(station, side) } else { vec![] };
        let want = u8::try_from(place).ok().filter(|p| places.len() > 1 && places.contains(p)).map(|p| (side, p));
        if let Some((_, p)) = want {
            if d.stops.contains(&station) {
                if !on || !d.plats.contains(&(station, side, p)) {
                    return self.move_pick(id, station, side, p, on, pre_ops, pre_inv);
                }
            } else if on && d.picks.iter().any(|x| x.1 == station) && !d.plats.contains(&(station, side, p)) {
                return self.move_pick(id, station, side, p, true, pre_ops, pre_inv);
            }
        }
        let Some(k) = d.stops.iter().position(|&x| x == station) else {
            let picked_by = d.picks.iter().find(|x| x.1 == station).map(|x| x.0);
            return match (picked_by, on) {
                // another stop's pick: that stop served one way
                (Some(t), true) => {
                    settle_picks(net, id, &mut d, Some((t, false)));
                    unsketch(self, &mut pre_inv);
                    self.run_line_turnbacks_pre(id, d, None, pre_ops)
                }
                // its other platform a stop's pick: a stop served both ways (the pick goes as it becomes a stop)
                (Some(_), false) => self.add_platform(id, station, None, None, None, pre_ops, pre_inv),
                (None, _) if side == ONLY => self.add_platform(id, station, None, Some((station, false)), None, pre_ops, pre_inv),
                (None, _) => self.add_platform(id, station, Some(side), None, want, pre_ops, pre_inv),
            };
        };
        let end = k == 0 || k + 1 == n;
        let mut stops = d.stops.clone();
        let mut req_side: Option<u8> = None;
        if !on {
            if end && d.exact && side < 2 {
                // T-5199: clicking the opposite platform of an exact terminus moves the terminus to that side
                // (never silently ignored or snapped back).
                d.ones.retain(|x| x.0 != station);
                d.ones.push((station, side));
                d.plats.retain(|x| x.0 != station || x.1 == side);
                req_side = Some(side);
            } else {
                // served the other way only: both ways again
                d.ones.retain(|x| x.0 != station);
                if side < 2 {
                    req_side = Some(side);
                }
            }
        } else if side != ONLY && !end && !d.ones.iter().any(|x| x.0 == station && x.1 < 2) {
            d.ones.retain(|x| x.0 != station);
            d.ones.push((station, 1 - side));
            req_side = Some(1 - side);
        } else if let Some(p) = pick_of(&d.picks, station).filter(|_| !end) {
            // its pick stands in for it, served the way it was
            for s in stops.iter_mut().filter(|s| **s == station) {
                *s = p;
            }
            d.ones.retain(|x| x.0 != station);
            if let Some(w) = net.can_one_stop(p).then(|| side_against(net, station, p)).flatten() {
                d.ones.push((p, w));
            }
            let Some((st, path)) = edited_stops(net, &stops, d.keeps_order(), d.rules(id)) else {
                unsketch(self, &mut pre_inv);
                return self.refuse(Issue::LinePath { line: id });
            };
            (d.stops, d.path) = (st, path);
            if !settle_stops(net, id, &mut d, Some((p, false))) {
                unsketch(self, &mut pre_inv);
                return self.refuse(Issue::LinePath { line: id });
            }
            unsketch(self, &mut pre_inv);
            return self.run_line_turnbacks_pre(id, d, None, pre_ops);
        } else {
            unsketch(self, &mut pre_inv);
            return self.take_stop(id, station);
        }
        stops = d.stops.clone();
        let cand = d.clone();
        let routed = edited_stops(net, &stops, d.keeps_order(), d.rules(id)).and_then(|(st, path)| {
            (d.stops, d.path) = (st, path);
            (settle_stops_locked(net, id, &mut d, None, req_side.map(|_| station))
                && req_side.map_or(true, |w| d.path.is_empty() || stops_at_side(net, id, &d, station, w)))
            .then_some(())
        });
        if routed.is_none() {
            if !on {
                let outcome = self.plan_crossovers_for_edit(crossovers::PendingLineEdit::Line {
                    id,
                    data: cand,
                    pick: None,
                    req_side: req_side.map(|w| (station, w)),
                    force: None,
                    drop_back: end,
                    allow_dup: false,
                });
                if matches!(outcome, crossovers::PlacerOutcome::Offer) {
                    if let Some(offer) = self.crossover_offer.as_mut() {
                        offer.pre_ops = pre_ops;
                    }
                    unsketch(self, &mut pre_inv);
                    if let Some(code) = self.finish_placer(id, outcome) {
                        return code;
                    }
                    return self.refuse(Issue::LinePath { line: id });
                }
                unsketch(self, &mut pre_inv);
                if let Some(code) = self.finish_placer(id, outcome) {
                    return code;
                }
                return self.refuse(Issue::LinePath { line: id });
            }
            unsketch(self, &mut pre_inv);
            return self.refuse(Issue::LinePath { line: id });
        }
        unsketch(self, &mut pre_inv);
        let extra = (!on && end).then_some(Op::Back { id, back: None });
        self.run_line_or_offer_pre(id, d, extra, None, req_side.map(|w| (station, w)), None, pre_ops)
    }

    /// T-4749: `station` put in line `id`'s stops as itself (`best_insert_exact`), a one-way stop the player set served
    /// by `side` where given, the picks settled with `force`. T-4773: `pick` (side, platform key) the platform it stops
    /// at, tried with the line's other picks as they are, then alone (except in exact mode, T-5199, where other picks
    /// are never cleared); None of them reaching it, the click is refused.
    fn add_platform(&mut self, id: u32, station: u32, side: Option<u8>, force: Option<(u32, bool)>, pick: Option<(u8, u8)>, pre_ops: Vec<Op>, mut pre_inv: Option<Op>) -> u32 {
        let Some(before) = self.w.net.line_data(id) else {
            if let Some(inv) = pre_inv.take() {
                self.w.unsketch(inv);
            }
            return self.refuse(Issue::NoSuchLine { line: id });
        };
        let mut memo = HopMemo::for_station_reach(station);
        match try_add_platform(&self.w.net, id, &before, station, side, force, pick, &mut memo) {
            Ok(d) => {
                if let Some(inv) = pre_inv.take() {
                    self.w.unsketch(inv);
                }
                self.run_line_or_offer_pre(id, d, None, pick.map(|(s, p)| (station, s, p)), side.filter(|&w| w < 2).map(|w| (station, w)), force, pre_ops)
            }
            Err(no_insert) => {
                if no_insert && self.train_kept_off(&before.stops, station) {
                    if let Some(inv) = pre_inv.take() {
                        self.w.unsketch(inv);
                    }
                    return self.refuse(Issue::TramTrack { line: id });
                }
                if let Some(code) = self.offer_add_platform(id, station, side, force, pick, pre_ops, pre_inv.take()) {
                    return code;
                }
                if no_insert {
                    self.issues.clear();
                    self.money_short = None;
                    2
                } else {
                    self.refuse(Issue::LinePath { line: id })
                }
            }
        }
    }

    /// T-5195: read-only dry-run of `platform_stop` for `(id, station, side, place)`, restoring any sketched track-way
    /// ops and `self.crossover_offer`. T-5237: with the reason the click would be refused for.
    fn can_platform_stop(&mut self, id: u32, station: u32, side: u8, place: u32, shared_memo: &mut HopMemo, shared_relaxed: &mut RelaxedMemo) -> PlatReach {
        let Some(d0) = self.w.net.line_data(id) else { return PlatReach::NoRoute };
        let side = side.min(ONLY);
        if d0.bus.is_some() || d0.ferry.is_some() || closed(&d0.stops) || !platform_sides_for(&self.w.net, station, d0.exact).contains(&side) {
            return PlatReach::NoRoute;
        }
        let way_ops = if d0.exact && side < 2 && place < NO_PLACE as u32 {
            self.flex_way_ops_for(id, station, side, place as u8)
        } else {
            vec![]
        };
        let mut pre_inv = if way_ops.is_empty() {
            None
        } else {
            match self.w.sketch(Op::Batch(way_ops), false) {
                Ok(inv) => Some(inv),
                Err(_) => return PlatReach::NoRoute,
            }
        };
        let saved_offer = self.crossover_offer.take();
        let why = if pre_inv.is_none() {
            self.can_platform_stop_with_pre(id, station, side, place, shared_memo, shared_relaxed)
        } else {
            let mut local_memo = HopMemo::for_station_reach(station);
            let mut local_relaxed = RelaxedMemo::default();
            self.can_platform_stop_with_pre(id, station, side, place, &mut local_memo, &mut local_relaxed)
        };
        self.crossover_offer = saved_offer;
        if let Some(inv) = pre_inv.take() {
            self.w.unsketch(inv);
        }
        why
    }

    fn can_platform_stop_with_pre(&mut self, id: u32, station: u32, side: u8, place: u32, memo: &mut HopMemo, r_memo: &mut RelaxedMemo) -> PlatReach {
        let Some(mut d) = self.w.net.line_data(id) else { return PlatReach::NoRoute };
        let net = &self.w.net;
        if d.exact && exact_has_plat(net, &d, station, side, place, None) {
            return PlatReach::Ok;
        }
        let on = platform_on(net, &d, station, side);
        let n = d.stops.len();
        let places = if side < 2 { net.side_places(station, side) } else { vec![] };
        let want = u8::try_from(place).ok().filter(|p| places.len() > 1 && places.contains(p)).map(|p| (side, p));
        if let Some((_, p)) = want {
            if d.stops.contains(&station) {
                if !on || !d.plats.contains(&(station, side, p)) {
                    return self.can_move_pick(id, station, side, p, on, memo);
                }
            } else if on && d.picks.iter().any(|x| x.1 == station) && !d.plats.contains(&(station, side, p)) {
                return self.can_move_pick(id, station, side, p, true, memo);
            }
        }
        let Some(k) = d.stops.iter().position(|&x| x == station) else {
            let picked_by = d.picks.iter().find(|x| x.1 == station).map(|x| x.0);
            return match (picked_by, on) {
                (Some(_), true) => PlatReach::Ok,
                (Some(_), false) => self.can_add_platform(id, station, None, None, None, memo, r_memo),
                (None, _) if side == ONLY => self.can_add_platform(id, station, None, Some((station, false)), None, memo, r_memo),
                (None, _) => self.can_add_platform(id, station, Some(side), None, want, memo, r_memo),
            };
        };
        let end = k == 0 || k + 1 == n;
        if !on {
            let req_side = if side < 2 { Some(side) } else { None };
            if end && d.exact && side < 2 {
                d.ones.retain(|x| x.0 != station);
                d.ones.push((station, side));
                d.plats.retain(|x| x.0 != station || x.1 == side);
            } else {
                d.ones.retain(|x| x.0 != station);
            }
            let cand = d.clone();
            let ok = edited_stops_memo(net, &d.stops, d.keeps_order(), d.rules(id), memo).is_some_and(|(st, path)| {
                (d.stops, d.path) = (st, path);
                settle_stops_locked(net, id, &mut d, None, req_side.map(|_| station))
                    && req_side.map_or(true, |w| d.path.is_empty() || stops_at_side(net, id, &d, station, w))
                    && (!d.exact || !crate::track::net::exact_stops_has_new_dup(net, &cand.exact_stops, &net.derive_exact_stops_for_data(id, &d)))
            });
            if ok {
                return PlatReach::Ok;
            }
            let outcome = self.plan_crossovers_for_edit(crossovers::PendingLineEdit::Line {
                id,
                data: cand,
                pick: None,
                req_side: req_side.map(|w| (station, w)),
                force: None,
                drop_back: end,
                allow_dup: false,
            });
            return PlatReach::placed(&outcome).unwrap_or(PlatReach::NoRoute);
        }
        PlatReach::Ok
    }

    fn can_add_platform(&mut self, id: u32, station: u32, side: Option<u8>, force: Option<(u32, bool)>, pick: Option<(u8, u8)>, memo: &mut HopMemo, r_memo: &mut RelaxedMemo) -> PlatReach {
        let Some(before) = self.w.net.line_data(id) else { return PlatReach::NoRoute };
        let no_insert = match try_add_platform(&self.w.net, id, &before, station, side, force, pick, memo) {
            Ok(_) => return PlatReach::Ok,
            Err(no_insert) => no_insert,
        };
        if no_insert && self.train_kept_off(&before.stops, station) {
            return PlatReach::Tram;
        }
        if !before.stops.is_empty() && !before.stops.iter().any(|&s| self.w.net.joined(s, station)) {
            return PlatReach::NoRoute;
        }
        let mut no_room = None;
        let tries = if pick.is_some() && !before.exact { 2 } else { 1 };
        for t in 0..tries {
            let mut d = before.clone();
            d.ones.retain(|x| x.0 != station);
            if let Some(w) = side {
                d.ones.push((station, w));
            }
            if let Some((s, p)) = pick {
                if t == 1 {
                    d.plats.clear();
                }
                d.plats.retain(|x| !(x.0 == station && x.1 == s));
                d.plats.push((station, s, p));
            }
            let Some(stops) = relaxed_insert_stops_memo(&self.w.net, &d.stops, station, d.rules(id), r_memo) else { continue };
            d.stops = stops;
            let outcome = self.plan_crossovers_for_edit(crossovers::PendingLineEdit::Line {
                id,
                data: d,
                pick: pick.map(|(s, p)| (station, s, p)),
                req_side: side.filter(|&w| w < 2).map(|w| (station, w)),
                force,
                drop_back: false,
                allow_dup: false,
            });
            match PlatReach::placed(&outcome) {
                Some(PlatReach::Ok) => return PlatReach::Ok,
                Some(room) => no_room = no_room.or(Some(room)),
                None => {}
            }
        }
        no_room.unwrap_or(PlatReach::NoRoute)
    }

    fn can_move_pick(&mut self, id: u32, station: u32, side: u8, place: u8, on: bool, memo: &mut HopMemo) -> PlatReach {
        let Some(d0) = self.w.net.line_data(id) else { return PlatReach::NoRoute };
        if try_move_pick(&self.w.net, id, &d0, station, side, place, on, memo).is_some() {
            return PlatReach::Ok;
        }
        let end = d0.stops.first() == Some(&station) || d0.stops.last() == Some(&station);
        let req_side = (side < 2 && (!end || d0.exact)).then_some((station, side));
        let mut no_room = None;
        let keeps: &[bool] = if d0.exact { &[true] } else { &[true, false] };
        for &keep in keeps {
            let outcome = self.plan_crossovers_for_edit(crossovers::PendingLineEdit::Line {
                id,
                data: move_pick_cand(&d0, station, side, place, on, keep),
                pick: Some((station, side, place)),
                req_side,
                force: None,
                drop_back: true,
                allow_dup: false,
            });
            match PlatReach::placed(&outcome) {
                Some(PlatReach::Ok) => return PlatReach::Ok,
                Some(room) => no_room = no_room.or(Some(room)),
                None => {}
            }
        }
        no_room.unwrap_or(PlatReach::NoRoute)
    }

    /// T-3975: plan crossovers when `add_platform` cannot reach `station` / `pick` without them.
    fn offer_add_platform(&mut self, id: u32, station: u32, side: Option<u8>, force: Option<(u32, bool)>, pick: Option<(u8, u8)>, pre_ops: Vec<Op>, mut pre_inv: Option<Op>) -> Option<u32> {
        let exact = self.w.net.line_data(id).is_some_and(|d| d.exact);
        let tries = if pick.is_some() && !exact { 2 } else { 1 };
        let mut no_room: Option<(u32, u32)> = None;
        let mut r_memo = RelaxedMemo::default();
        for t in 0..tries {
            let mut d = match self.w.net.line_data(id) {
                Some(d) => d,
                None => {
                    if let Some(inv) = pre_inv.take() {
                        self.w.unsketch(inv);
                    }
                    return None;
                }
            };
            d.ones.retain(|x| x.0 != station);
            if let Some(w) = side {
                d.ones.push((station, w));
            }
            if let Some((s, p)) = pick {
                if t == 1 {
                    d.plats.clear();
                }
                d.plats.retain(|x| !(x.0 == station && x.1 == s));
                d.plats.push((station, s, p));
            }
            let Some(stops) = relaxed_insert_stops_memo(&self.w.net, &d.stops, station, d.rules(id), &mut r_memo) else { continue };
            d.stops = stops;
            let outcome = self.plan_crossovers_for_edit(crossovers::PendingLineEdit::Line {
                id,
                data: d,
                pick: pick.map(|(s, p)| (station, s, p)),
                req_side: side.filter(|&w| w < 2).map(|w| (station, w)),
                force,
                drop_back: false,
                allow_dup: false,
            });
            match outcome {
                crossovers::PlacerOutcome::Offer => {
                    if let Some(offer) = self.crossover_offer.as_mut() {
                        offer.pre_ops = pre_ops;
                    }
                    if let Some(inv) = pre_inv.take() {
                        self.w.unsketch(inv);
                    }
                    return self.finish_placer(id, outcome);
                }
                crossovers::PlacerOutcome::NoRoom { from, to } => {
                    if no_room.is_none() {
                        no_room = Some((from, to));
                    }
                }
                crossovers::PlacerOutcome::Unreachable => {}
            }
        }
        if let Some(inv) = pre_inv.take() {
            self.w.unsketch(inv);
        }
        no_room.and_then(|(from, to)| self.finish_placer(id, crossovers::PlacerOutcome::NoRoom { from, to }))
    }

    /// T-4773: line `id`'s pick at `station` for trains arriving by `side` moved to platform `place` (`platform_stop`):
    /// the stop served both ways again if `on` is false. Routed with the line's other picks as they are; where they
    /// leave no way to it (trains keep their track between stations), with only this one, the others following where the
    /// line then stops (the reconcile after the edit). Neither reaching it, refused. The kept return goes with it: it
    /// would be read as where the line stops.
    fn move_pick(&mut self, id: u32, station: u32, side: u8, place: u8, on: bool, pre_ops: Vec<Op>, mut pre_inv: Option<Op>) -> u32 {
        let Some(d0) = self.w.net.line_data(id) else {
            if let Some(inv) = pre_inv.take() {
                self.w.unsketch(inv);
            }
            return self.refuse(Issue::NoSuchLine { line: id });
        };
        let end = d0.stops.first() == Some(&station) || d0.stops.last() == Some(&station);
        let req_side = (side < 2 && (!end || d0.exact)).then_some((station, side));
        let mut memo = HopMemo::for_station_reach(station);
        let Some(d) = try_move_pick(&self.w.net, id, &d0, station, side, place, on, &mut memo) else {
            let keeps: &[bool] = if d0.exact { &[true] } else { &[true, false] };
            let mut no_room: Option<(u32, u32)> = None;
            for &keep in keeps {
                let outcome = self.plan_crossovers_for_edit(crossovers::PendingLineEdit::Line {
                    id,
                    data: move_pick_cand(&d0, station, side, place, on, keep),
                    pick: Some((station, side, place)),
                    req_side,
                    force: None,
                    drop_back: true,
                    allow_dup: false,
                });
                match outcome {
                    crossovers::PlacerOutcome::Offer => {
                        if let Some(offer) = self.crossover_offer.as_mut() {
                            offer.pre_ops = pre_ops;
                        }
                        if let Some(inv) = pre_inv.take() {
                            self.w.unsketch(inv);
                        }
                        if let Some(code) = self.finish_placer(id, outcome) {
                            return code;
                        }
                        return self.refuse(Issue::LinePath { line: id });
                    }
                    crossovers::PlacerOutcome::NoRoom { from, to } => {
                        if no_room.is_none() {
                            no_room = Some((from, to));
                        }
                    }
                    crossovers::PlacerOutcome::Unreachable => {}
                }
            }
            if let Some(inv) = pre_inv.take() {
                self.w.unsketch(inv);
            }
            if let Some((from, to)) = no_room {
                if let Some(code) = self.finish_placer(id, crossovers::PlacerOutcome::NoRoom { from, to }) {
                    return code;
                }
            }
            return self.refuse(Issue::LinePath { line: id });
        };
        if let Some(inv) = pre_inv.take() {
            self.w.unsketch(inv);
        }
        self.run_line_or_offer_pre(id, d, Some(Op::Back { id, back: None }), Some((station, side, place)), req_side, None, pre_ops)
    }

    /// T-5263 / T-5244 Stage 3: commit an exact-mode stop removal directly from `d.exact_stops`, re-routing both runs
    /// when possible or leaving the line not running (`d.path = []`) when unroutable or < 2 stops. Never refuses.
    fn commit_exact_removal(&mut self, id: u32, mut d: LineData) -> u32 {
        let has_r0 = |n: u32| d.exact_stops[0].iter().any(|s| s.node == n);
        let has_r1 = |n: u32| d.exact_stops[1].iter().any(|s| s.node == n);
        let has_node = |n: u32| has_r0(n) || has_r1(n);
        let keeps_r1_only = d.stops.iter().copied().any(|n| !has_r0(n) && has_r1(n));
        if keeps_r1_only {
            d.stops.retain(|&n| has_node(n));
            d.stops.dedup();
        } else {
            d.stops = d.exact_stops[0].iter().map(|s| s.node).collect();
        }
        d.ones.retain(|x| has_node(x.0));
        for es in d.exact_stops[0].iter().chain(&d.exact_stops[1]) {
            if es.side < 2 && (has_r0(es.node) != has_r1(es.node)) {
                d.ones.retain(|x| x.0 != es.node);
                d.ones.push((es.node, es.side));
            }
        }
        d.plats.retain(|x| has_node(x.0));
        d.picks.retain(|x| has_node(x.0) && has_node(x.1));
        d.only.retain(|x| has_node(x.0));
        let fwd_nodes: Vec<u32> = d.exact_stops[0].iter().map(|s| s.node).collect();
        let back_nodes: Vec<u32> = d.exact_stops[1].iter().map(|s| s.node).collect();
        let tram = self.w.net.stops_tram(&d.stops) || self.w.net.stops_tram(&back_nodes) || self.w.net.path_tram(&d.path);
        let no_adj = |v: &[u32]| !v.windows(2).any(|w| w[0] == w[1]);
        let fwd_path = if d.exact_stops[0].len() >= 2 && no_adj(&fwd_nodes) {
            self.w.net.route_exact_hops(&d.exact_stops[0], d.rules(id).for_run(0), tram, crate::track::net::Arrived::None).ok()
        } else {
            None
        };
        let back_needed = !d.one_way && !closed(&d.stops) && !d.exact_stops[1].is_empty();
        let back = if back_needed && d.exact_stops[1].len() >= 2 && no_adj(&back_nodes) {
            self.w.net
                .route_exact_hops(&d.exact_stops[1], d.rules(id).for_run(1), tram, crate::track::net::Arrived::None)
                .ok()
                .map(|bp| crate::track::net::RoutedBack { stops: back_nodes.clone(), path: bp })
        } else {
            None
        };
        if let Some(fp) = fwd_path.filter(|_| !back_needed || back.is_some()) {
            d.path = fp;
            let had_back = self.w.net.line_back.get(id as usize).and_then(|b| b.as_ref()).is_some();
            let extra = if back.is_some() {
                Some(Op::Back { id, back })
            } else if had_back {
                Some(Op::Back { id, back: None })
            } else {
                None
            };
            return self.run_line_turnbacks_inner(id, d, extra, vec![], true);
        }
        d.path = vec![];
        let had_back = self.w.net.line_back.get(id as usize).and_then(|b| b.as_ref()).is_some();
        if had_back {
            self.run(Op::Batch(vec![Op::Line { id, data: Some(d) }, Op::Back { id, back: None }]))
        } else {
            self.run(Op::Line { id, data: Some(d) })
        }
    }
}

/// T-4773: whether line data `d`'s trains stop at platform `place` of `station` for those arriving by `side`, as the
/// reconcile after the edit will set its pick (`Network::plats_now`): where its path stops, else its return run (the
/// partner lookup where it stops at the picks, else routed to them).
pub(super) fn stops_at_pick(net: &Network, id: u32, d: &LineData, station: u32, side: u8, place: u8) -> bool {
    let rules = d.rules(id);
    let fwd_stops = (!d.picks.is_empty()).then(|| net.way_stops(&d.stops, &d.path, rules, &d.picks).map(|(fwd, _)| fwd)).flatten();
    let mut now = net.run_plats(fwd_stops.as_deref().unwrap_or(&d.stops), &d.path, rules);
    if now.contains(&(station, side, place)) {
        return true;
    }
    if let Some((own, back)) = net.back_run_with(&d.stops, &d.path, rules, &d.picks) {
        for x in net.run_plats(&own, &back, rules) {
            if !now.iter().any(|y| (y.0, y.1) == (x.0, x.1)) {
                now.push(x);
            }
        }
    }
    now.contains(&(station, side, place))
}

/// T-5244 Stage 3: whether stored `es` matches platform `(station, side, place)`.
fn exact_matches_plat(net: &Network, es: &crate::track::net::ExactStop, station: u32, side: u8, place: u32, first_place: Option<u8>) -> bool {
    if es.node != station {
        return false;
    }
    if !(es.side == side || side == ONLY || es.side == crate::track::net::EXACT_ONLY) {
        return false;
    }
    if place < NO_PLACE as u32 && net.by_track(station) {
        es.place == Some(place as u8) || (es.place.is_none() && first_place.map_or(true, |fp| fp == place as u8))
    } else {
        true
    }
}

/// T-5244 Stage 3: whether exact-mode line `d` has a stored stop at `(station, side, place)`.
fn exact_has_plat(net: &Network, d: &LineData, station: u32, side: u8, place: u32, first_place: Option<u8>) -> bool {
    d.exact_stops[0].iter().chain(&d.exact_stops[1]).any(|es| exact_matches_plat(net, es, station, side, place, first_place))
}

fn station_platforms(net: &Network, line: u32, d: &LineData, s: u32, out: &mut Vec<f64>) {
    let n = d.stops.len();
    for &side in platform_sides_for(net, s, d.exact) {
        let Some(h) = heading(net, s, side) else { continue };
        let row = |on: bool, place: f64, across: f64| [s as f64, side as f64, h, if on { 1.0 } else { 0.0 }, place, across];
        let open = net.line_rules(line).line;
        if d.exact && side < 2 && net.by_track(s) {
            let places = exact_places_for_side(net, s, side, open);
            if places.is_empty() {
                continue;
            }
            let first = places.first().copied();
            for p in places {
                out.extend(row(exact_has_plat(net, d, s, side, p as u32, first), p as f64, net.place_slot(s, p) as f64));
            }
            continue;
        }
        let on = if d.exact {
            exact_has_plat(net, d, s, side, NO_PLACE as u32, None)
        } else {
            platform_on(net, d, s, side)
        };
        let places = if side < 2 { net.side_places(s, side) } else { vec![] };
        // T-3973: no button for a platform on a track closed to the line
        let all = places.len();
        let places: Vec<_> = places.into_iter().filter(|&p| net.anchor_of(s).map_or(true, |(e, _)| net.key_open_to(e, p, open))).collect();
        if all > 0 && places.is_empty() {
            continue;
        }
        if places.len() < 2 {
            // (one platform: as before; across by the running side where its place is no track)
            let at = places.first().map_or_else(
                || match side {
                    ONLY => 0.0,
                    _ => if (side == 0) == net.right_hand { 0.5 } else { -0.5 },
                },
                |&p| net.place_slot(s, p) as f64,
            );
            out.extend(row(on, places.first().map_or(NO_PLACE, |&p| p as f64), at));
            continue;
        }
        let end = d.stops.iter().position(|&x| x == s).is_some_and(|k| k == 0 || k + 1 == n);
        if end && !d.plats.iter().any(|x| x.0 == s && x.1 == side) {
            continue;
        }
        for p in places {
            out.extend(row(on && d.plats.contains(&(s, side, p)), p as f64, net.place_slot(s, p) as f64));
        }
    }
}

/// T-5280: memo for `find_hop_relaxed` across slots and platform buttons of one station, keeping only
/// `(first, last, virtual_hop_count, time)` per hop so `relaxed_insert_stops_memo` runs in `O(stops)` instead of `O(stops^2)`.
type RelaxedKey = (u32, u32, Arrived, Option<u8>, bool, HopEnds, bool);
type RelaxedVal = (Option<PathEntry>, Option<PathEntry>, usize, f64);

#[derive(Default)]
struct RelaxedMemo(HashMap<RelaxedKey, Option<RelaxedVal>>);

impl RelaxedMemo {
    fn hop(&mut self, net: &Network, key: RelaxedKey) -> Option<RelaxedVal> {
        *self.0.entry(key).or_insert_with(|| {
            let (from, to, arrived, want, tram, ends, must_stop) = key;
            let (p, _) = net.find_hop_relaxed(from, to, arrived, want, tram, ends, must_stop)?;
            let v_count = extract_virtual_hops(&p).len();
            let time: f64 = p.iter().map(|&e| net.entry_time(e)).sum();
            Some((p.first().copied(), p.last().copied(), v_count, time))
        })
    }
}

/// T-5280: memoized + prefix/suffix equivalent of `crossovers::relaxed_insert_stops`.
fn relaxed_insert_stops_memo(net: &Network, old: &[u32], station: u32, rules: StopRules, r_memo: &mut RelaxedMemo) -> Option<Vec<u32>> {
    if old.contains(&station) || !net.node_ok(station) || net.platform_len(station) == 0 || old.iter().any(|&s| !net.node_ok(s) || net.platform_len(s) == 0) {
        return None;
    }
    let n = old.len();
    let tram = net.stops_tram(old) || net.tram_stop(station);
    let mut best: Option<(usize, f64, usize)> = None;
    if !closed(old) && rules.vias.is_empty() && n >= 2 {
        let hops = n - 1;
        let mut base_ok = vec![false; hops];
        let mut base_v = vec![0usize; hops];
        let mut base_t = vec![0.0; hops];
        let mut base_last: Vec<Option<PathEntry>> = vec![None; hops];
        let mut prev_last: Option<PathEntry> = None;
        for k in 0..hops {
            let arrived = prev_last.map_or(Arrived::None, Arrived::On);
            let ends = HopEnds::of(rules, old[k], old[k + 1], k, prev_last.is_none());
            let want = net.hop_want_side(old, k, rules, false);
            let must_stop = k + 2 == n || ends.to.iter().any(|p| p.is_some()) || want.is_some();
            if let Some((_, last, v, t)) = r_memo.hop(net, (old[k], old[k + 1], arrived, want, tram, ends, must_stop)) {
                base_ok[k] = true;
                base_v[k] = v;
                base_t[k] = t;
                base_last[k] = last.or(prev_last);
                prev_last = base_last[k];
            } else {
                break;
            }
        }
        let mut pref_ok = vec![false; n + 1];
        let mut pref_v = vec![0usize; n + 1];
        let mut pref_t = vec![0.0; n + 1];
        let mut pref_last: Vec<Option<PathEntry>> = vec![None; n + 1];
        pref_ok[0] = true;
        pref_ok[1] = true;
        for slot in 2..=n {
            let k = slot - 2;
            if pref_ok[slot - 1] && base_ok[k] {
                pref_ok[slot] = true;
                pref_v[slot] = pref_v[slot - 1] + base_v[k];
                pref_t[slot] = pref_t[slot - 1] + base_t[k];
                pref_last[slot] = base_last[k].or(pref_last[slot - 1]);
            }
        }
        let mut suff_ok = vec![false; n + 1];
        let mut suff_v = vec![0usize; n + 1];
        let mut suff_t = vec![0.0; n + 1];
        suff_ok[n] = true;
        suff_ok[n - 1] = true;
        for slot in (0..n - 1).rev() {
            if suff_ok[slot + 1] && base_ok[slot] {
                suff_ok[slot] = true;
                suff_v[slot] = base_v[slot] + suff_v[slot + 1];
                suff_t[slot] = base_t[slot] + suff_t[slot + 1];
            }
        }
        for slot in (0..=n).rev() {
            let (mut v_count, mut time, mut last) = if slot == n {
                // `old[n - 2] -> old[n - 1]` is no longer the last hop when `station` is appended after it.
                if !pref_ok[n - 1] {
                    continue;
                }
                let mut v = pref_v[n - 1];
                let mut t = pref_t[n - 1];
                let mut l = pref_last[n - 1];
                let arrived = l.map_or(Arrived::None, Arrived::On);
                let ends = HopEnds::of(rules, old[n - 2], old[n - 1], n - 2, l.is_none());
                let must_stop = ends.to.iter().any(|p| p.is_some());
                let Some((_, hl, hv, ht)) = r_memo.hop(net, (old[n - 2], old[n - 1], arrived, None, tram, ends, must_stop)) else { continue };
                v += hv;
                t += ht;
                if hl.is_some() {
                    l = hl;
                }
                (v, t, l)
            } else {
                if !pref_ok[slot] {
                    continue;
                }
                (pref_v[slot], pref_t[slot], pref_last[slot])
            };
            let mut ok = true;
            if slot > 0 {
                let is_last = slot == n;
                let arrived = last.map_or(Arrived::None, Arrived::On);
                let ends = HopEnds::of(rules, old[slot - 1], station, slot - 1, last.is_none());
                let want = if is_last && rules.run == 0 { net.one_stop_side(rules.ones, station) } else { None };
                let must_stop = is_last || ends.to.iter().any(|p| p.is_some()) || want.is_some();
                let Some((_, hl, hv, ht)) = r_memo.hop(net, (old[slot - 1], station, arrived, want, tram, ends, must_stop)) else { continue };
                v_count += hv;
                time += ht;
                if hl.is_some() {
                    last = hl;
                }
            }
            if slot < n {
                let is_last = slot + 1 == n;
                let arrived = last.map_or(Arrived::None, Arrived::On);
                let ends = HopEnds::of(rules, station, old[slot], slot, last.is_none());
                let want = if is_last && rules.run == 0 { net.one_stop_side(rules.ones, old[slot]) } else { None };
                let must_stop = is_last || ends.to.iter().any(|p| p.is_some()) || want.is_some();
                let Some((_, hl, hv, ht)) = r_memo.hop(net, (station, old[slot], arrived, want, tram, ends, must_stop)) else { continue };
                v_count += hv;
                time += ht;
                if hl.is_some() {
                    last = hl;
                }
                for j in slot..n - 1 {
                    if j > 0 && suff_ok[j] && last == base_last[j - 1] {
                        v_count += suff_v[j];
                        time += suff_t[j];
                        break;
                    }
                    let is_last = j + 2 == n;
                    let arrived = last.map_or(Arrived::None, Arrived::On);
                    let ends = HopEnds::of(rules, old[j], old[j + 1], j + 1, last.is_none());
                    let want = if is_last && rules.run == 0 { net.one_stop_side(rules.ones, old[j + 1]) } else { None };
                    let must_stop = is_last || ends.to.iter().any(|p| p.is_some()) || want.is_some();
                    let Some((_, hl, hv, ht)) = r_memo.hop(net, (old[j], old[j + 1], arrived, want, tram, ends, must_stop)) else {
                        ok = false;
                        break;
                    };
                    v_count += hv;
                    time += ht;
                    if hl.is_some() {
                        last = hl;
                    }
                }
            }
            if ok && best.as_ref().map_or(true, |b| v_count < b.0 || (v_count == b.0 && time < b.1 - 0.001)) {
                best = Some((v_count, time, slot));
            }
        }
        return best.map(|(_, _, slot)| {
            let mut stops = old.to_vec();
            stops.insert(slot, station);
            stops
        });
    }
    let slots = if closed(old) { 1..=n - 1 } else { 0..=n };
    for slot in slots.rev() {
        let mut stops = old.to_vec();
        stops.insert(slot, station);
        let vias = net.hop_vias(&stops, rules.vias, rules.run);
        let s_rules = StopRules { vias: &vias, ..rules };
        let closes = closed(&stops);
        let (mut prev_last, mut first_entry, mut v_count, mut time, mut ok) = (None, None, 0usize, 0.0, true);
        for (k, w) in stops.windows(2).enumerate() {
            let arrived = prev_last.map_or(Arrived::None, Arrived::On);
            let ends = HopEnds::of(s_rules, w[0], w[1], k, prev_last.is_none());
            let want = if closes && k + 2 == stops.len() {
                first_entry.and_then(|f| net.leave_side(f).map(|s| 1 - s))
            } else {
                net.hop_want_side(&stops, k, s_rules, closes)
            };
            let must_stop = k + 2 == stops.len() || ends.to.iter().any(|p| p.is_some()) || want.is_some();
            let Some((hf, hl, hv, ht)) = r_memo.hop(net, (w[0], w[1], arrived, want, tram, ends, must_stop)) else {
                ok = false;
                break;
            };
            if first_entry.is_none() {
                first_entry = hf;
            }
            if hl.is_some() {
                prev_last = hl;
            }
            v_count += hv;
            time += ht;
        }
        if ok && best.as_ref().map_or(true, |b| v_count < b.0 || (v_count == b.0 && time < b.1 - 0.001)) {
            best = Some((v_count, time, slot));
        }
    }
    best.map(|(_, _, slot)| {
        let mut stops = old.to_vec();
        stops.insert(slot, station);
        stops
    })
}

/// Shared direct-routing check for `add_platform` and `can_add_platform`. `Err(true)` when `best_insert_exact` failed
/// on the final try, `Err(false)` when routing/settling/pick-check failed.
fn try_add_platform(net: &Network, id: u32, before: &LineData, station: u32, side: Option<u8>, force: Option<(u32, bool)>, pick: Option<(u8, u8)>, memo: &mut HopMemo) -> Result<LineData, bool> {
    let tries = if pick.is_some() && !before.exact { 2 } else { 1 };
    let req_side = side.filter(|&w| w < 2);
    let mut last_no_insert = false;
    for t in 0..tries {
        let mut d = before.clone();
        d.ones.retain(|x| x.0 != station);
        if let Some(w) = side {
            d.ones.push((station, w));
        }
        if let Some((s, p)) = pick {
            if t == 1 {
                d.plats.clear();
            }
            d.plats.retain(|x| !(x.0 == station && x.1 == s));
            d.plats.push((station, s, p));
        }
        let Some((stops, _)) = best_insert_exact(net, id, station, memo, d.rules(id)) else {
            last_no_insert = true;
            continue;
        };
        last_no_insert = false;
        preserve_exact_ends(net, before, &mut d, &stops);
        let Some((stops, path)) = edited_stops_memo(net, &stops, d.keeps_order(), d.rules(id), memo) else { continue };
        (d.stops, d.path) = (stops, path);
        if !settle_stops_locked(net, id, &mut d, force, req_side.map(|_| station))
            || pick.is_some_and(|(s, p)| !d.path.is_empty() && !stops_at_pick(net, id, &d, station, s, p))
            || req_side.is_some_and(|w| !d.path.is_empty() && !stops_at_side(net, id, &d, station, w))
        {
            continue;
        }
        if before.exact {
            let new_exact = net.derive_exact_stops_for_data(id, &d);
            if crate::track::net::exact_stops_has_new_dup(net, &before.exact_stops, &new_exact) {
                continue;
            }
        }
        return Ok(d);
    }
    Err(last_no_insert)
}

fn move_pick_cand(d0: &LineData, station: u32, side: u8, place: u8, on: bool, keep: bool) -> LineData {
    let end = d0.stops.first() == Some(&station) || d0.stops.last() == Some(&station);
    let mut d = d0.clone();
    if !on {
        d.ones.retain(|x| x.0 != station);
        if d.exact && end && side < 2 {
            d.ones.push((station, side));
        }
    }
    if !keep {
        d.plats.clear();
    }
    if d.exact && end {
        d.plats.retain(|x| x.0 != station);
    } else {
        d.plats.retain(|x| !(x.0 == station && x.1 == side));
    }
    d.plats.push((station, side, place));
    d
}

fn try_move_pick(net: &Network, id: u32, d0: &LineData, station: u32, side: u8, place: u8, on: bool, memo: &mut HopMemo) -> Option<LineData> {
    let end = d0.stops.first() == Some(&station) || d0.stops.last() == Some(&station);
    let routed = |keep: bool, memo: &mut HopMemo| -> Option<LineData> {
        let mut d = move_pick_cand(d0, station, side, place, on, keep);
        let (stops, path) = edited_stops_memo(net, &d.stops, d.keeps_order(), d.rules(id), memo)?;
        (d.stops, d.path) = (stops, path);
        let side_ok = !d.exact || !end || side >= 2 || d.path.is_empty() || stops_at_side(net, id, &d, station, side);
        let ok = settle_stops_locked(net, id, &mut d, None, (side < 2).then_some(station))
            && side_ok
            && (d.path.is_empty() || stops_at_pick(net, id, &d, station, side, place))
            && (!d.exact || !crate::track::net::exact_stops_has_new_dup(net, &d0.exact_stops, &net.derive_exact_stops_for_data(id, &d)));
        ok.then_some(d)
    };
    let keeps: &[bool] = if d0.exact { &[true] } else { &[true, false] };
    keeps.iter().find_map(|&k| routed(k, memo))
}

/// T-5199: whether line data `d`'s trains actually stop at `station` on `side` (0 or 1): at an end stop of an open
/// line, matches `exact_end_side`; at an interior stop, either run arrives at `station` on `side`.
pub(super) fn stops_at_side(net: &Network, id: u32, d: &LineData, station: u32, side: u8) -> bool {
    if d.stops.len() <= 1 || d.path.is_empty() {
        return d.ones.contains(&(station, side));
    }
    let Some(k) = d.stops.iter().position(|&x| x == station) else { return false };
    if !closed(&d.stops) && (k == 0 || k + 1 == d.stops.len()) {
        return exact_end_side(net, d, k) == Some(side);
    }
    let one = [(station, side)];
    net.path_serves(&d.path, station, &one)
        || net.back_run_with(&d.stops, &d.path, d.rules(id), &d.picks).is_some_and(|(_, back)| net.path_serves(&back, station, &one))
}
