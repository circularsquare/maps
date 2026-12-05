//! T-4749: the line tool's platform buttons (track-and-service.md "Platform stops"): each platform of a station a line
//! may stop at is on or off by itself, a through station's two (one each way) and a one-way or one-track station's one.

use super::lines::{edited_stops_memo, settle_picks, settle_stops, settle_stops_locked};
use super::*;
use crate::track::compile::{WAY_AB, WAY_BA};
use crate::track::net::{extract_virtual_hops, path_dir, path_edge, path_key, EXACT_ONLY as ONLY};
use crate::track::perdir::pick_of;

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
}

/// Unified outcome of `plan_platform_click`, shared by `platform_stop` (live click) and `can_platform_stop` (hover dry-run).
enum PlatformClickPlan {
    Edit {
        data: LineData,
        extra: Option<Op>,
        pick: Option<(u32, u8, u8)>,
        req_side: Option<(u32, u8)>,
        force: Option<(u32, bool)>,
        offer_on_fail: bool,
    },
    ExactRemove(LineData),
    TakeStop,
    Offer,
    AlreadyOn,
    Refuse {
        reach: PlatReach,
        no_insert: bool,
        issue: Option<Issue>,
    },
}

fn plan_from_placer(outcome: crossovers::PlacerOutcome, no_insert: bool) -> PlatformClickPlan {
    match outcome {
        crossovers::PlacerOutcome::Offer => PlatformClickPlan::Offer,
        crossovers::PlacerOutcome::NoRoom { from, to } => PlatformClickPlan::Refuse { reach: PlatReach::NoRoom(from, to), no_insert: false, issue: None },
        crossovers::PlacerOutcome::Unreachable => PlatformClickPlan::Refuse { reach: PlatReach::NoRoute, no_insert, issue: None },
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
    net.run_end_side(&d.path, k + 1 == d.stops.len())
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
            if d.exact {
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
            shared_memo.next_station_row();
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
                        if let (Some(side), Some(tr)) = (net.arrive_side(pe), net.entry_track(pe)) {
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
                    } else if let (Some(leave), Some(tr)) = (net.leave_side(pe), net.entry_track(pe)) {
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
        let side = side.min(ONLY as u32) as u8;
        let mut memo = HopMemo::for_station_reach(station);
        let mut r_memo = RelaxedMemo::default();
        let (plan, pre_ops) = self.plan_platform_click(id, station, side, place, false, &mut memo, &mut r_memo);
        match plan {
            PlatformClickPlan::Edit { data, extra, pick, req_side, force, offer_on_fail } => {
                if offer_on_fail {
                    self.run_line_or_offer_pre(id, data, extra, pick, req_side, force, pre_ops)
                } else {
                    self.run_line_turnbacks_pre(id, data, extra, pre_ops)
                }
            }
            PlatformClickPlan::ExactRemove(d) => self.commit_exact_removal(id, d),
            PlatformClickPlan::TakeStop => self.take_stop(id, station),
            PlatformClickPlan::Offer => {
                if let Some(offer) = self.crossover_offer.as_mut() {
                    offer.pre_ops = pre_ops;
                }
                self.finish_placer(id, crossovers::PlacerOutcome::Offer)
                    .unwrap_or_else(|| self.refuse(Issue::LinePath { line: id }))
            }
            PlatformClickPlan::AlreadyOn => 0,
            PlatformClickPlan::Refuse { reach, no_insert, issue } => {
                if let Some(iss) = issue {
                    return self.refuse(iss);
                }
                match reach {
                    PlatReach::Tram => self.refuse(Issue::TramTrack { line: id }),
                    PlatReach::NoRoom(from, to) => self
                        .finish_placer(id, crossovers::PlacerOutcome::NoRoom { from, to })
                        .unwrap_or_else(|| self.refuse(Issue::LinePath { line: id })),
                    PlatReach::NoRoute if no_insert => {
                        self.issues.clear();
                        self.money_short = None;
                        2
                    }
                    PlatReach::NoRoute | PlatReach::Ok => self.refuse(Issue::LinePath { line: id }),
                }
            }
        }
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
        let was_closed = r == 0 && crate::track::net::exact_closed(&d.exact_stops[0]);
        let removed = d.exact_stops[r].remove(i);
        // A closed loop's first stop is shown once: removing it removes its closing twin and re-closes on the next stop.
        // A shared terminus is shown once in the list (run 0 end + matching run 1 end): remove its twin end too.
        if was_closed && i == 0 {
            d.exact_stops[0].pop();
            crate::track::net::reclose_exact_loop(&mut d.exact_stops[0], true);
        } else if r == 0 && i == 0 && d.exact_stops[1].last() == Some(&removed) {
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
        let side_u8 = side.min(ONLY as u32) as u8;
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
        sync_exact_fields(&mut d, false);
        d.hand = true;
        let had_back = self.w.net.line_back.get(id as usize).and_then(|b| b.as_ref()).is_some();
        if let Some((routed, extra)) = route_exact_runs(&self.w.net, id, &d, had_back) {
            unsketch(self, &mut pre_inv);
            return self.run_line_turnbacks_inner(id, routed, extra, way_ops, true);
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

    /// T-5195, T-5237, T-5348: read-only dry-run of `platform_stop` via `plan_platform_click` plus turnback/route
    /// validation (`validate_line_turnbacks_dry`), restoring `self.crossover_offer`.
    fn can_platform_stop(&mut self, id: u32, station: u32, side: u8, place: u32, shared_memo: &mut HopMemo, shared_relaxed: &mut RelaxedMemo) -> PlatReach {
        let saved_offer = self.crossover_offer.take();
        let (plan, pre_ops) = self.plan_platform_click(id, station, side.min(ONLY), place, true, shared_memo, shared_relaxed);
        let reach = match plan {
            PlatformClickPlan::Refuse { reach, .. } => reach,
            PlatformClickPlan::Edit { data, extra, pick, req_side, force, offer_on_fail } => {
                self.dry_run_platform_edit(id, data, extra, pick, req_side, force, offer_on_fail, pre_ops)
            }
            PlatformClickPlan::Offer => self.dry_run_crossover_offer(pre_ops),
            _ => PlatReach::Ok,
        };
        self.crossover_offer = saved_offer;
        reach
    }

    /// T-5348: mirror `finish_placer(PlacerOutcome::Offer)` without mutating world state, validating auto-applied
    /// offers through `validate_crossover_offer_dry` so hover reach agrees with `platform_stop`.
    fn dry_run_crossover_offer(&mut self, pre_ops: Vec<Op>) -> PlatReach {
        if let Some(offer) = self.crossover_offer.as_mut() {
            offer.pre_ops = pre_ops;
        }
        let tb_only = self.crossover_offer.as_ref().is_some_and(|o| o.turns_only());
        if self.auto_crossovers || (tb_only && self.turnbacks_enabled()) {
            match self.validate_crossover_offer_dry() {
                Ok(()) => PlatReach::Ok,
                Err(Issue::NoRoomForCrossovers { from, to, .. }) => PlatReach::NoRoom(from, to),
                Err(Issue::TramTrack { .. }) => PlatReach::Tram,
                Err(_) => PlatReach::NoRoute,
            }
        } else {
            PlatReach::Ok
        }
    }

    /// T-5348: mirror `run_line_or_offer_pre` / `run_line_turnbacks_pre` without mutating world state, so a platform
    /// circle only reports `PlatReach::Ok` when clicking it will actually succeed (or offer crossovers).
    #[allow(clippy::too_many_arguments)]
    fn dry_run_platform_edit(
        &mut self,
        id: u32,
        d: LineData,
        extra: Option<Op>,
        pick: Option<(u32, u8, u8)>,
        req_side: Option<(u32, u8)>,
        force: Option<(u32, bool)>,
        offer_on_fail: bool,
        pre_ops: Vec<Op>,
    ) -> PlatReach {
        let drop_back = matches!(extra, Some(Op::Back { .. }));
        let d_backup = d.clone();
        match self.validate_line_turnbacks_dry(id, d, extra, pre_ops.clone(), false) {
            Ok(()) => PlatReach::Ok,
            Err(Issue::NoRoomForCrossovers { from, to, .. }) => PlatReach::NoRoom(from, to),
            Err(Issue::TramTrack { .. }) => PlatReach::Tram,
            Err(Issue::OneTrackStop { .. } | Issue::NoWayBack { .. }) if offer_on_fail => {
                let pre_inv = if pre_ops.is_empty() {
                    None
                } else {
                    self.w.sketch(Op::Batch(pre_ops.clone()), false).ok()
                };
                let outcome = self.plan_crossovers_for_edit(crossovers::PendingLineEdit::Line {
                    id,
                    data: d_backup,
                    pick,
                    req_side,
                    force,
                    drop_back,
                    allow_dup: false,
                });
                if let Some(inv) = pre_inv {
                    self.w.unsketch(inv);
                }
                match outcome {
                    crossovers::PlacerOutcome::Offer => self.dry_run_crossover_offer(pre_ops),
                    crossovers::PlacerOutcome::NoRoom { from, to } => PlatReach::NoRoom(from, to),
                    crossovers::PlacerOutcome::Unreachable => PlatReach::NoRoute,
                }
            }
            Err(_) => PlatReach::NoRoute,
        }
    }

    /// T-5244 Stage 4: single planner shared by `platform_stop` and `can_platform_stop` (`platform_reach`), sketching
    /// any exact-mode flexible track-way ops and always unsketching before returning `(plan, way_ops)`.
    fn plan_platform_click(
        &mut self,
        id: u32,
        station: u32,
        side: u8,
        place: u32,
        dry_run: bool,
        shared_memo: &mut HopMemo,
        shared_relaxed: &mut RelaxedMemo,
    ) -> (PlatformClickPlan, Vec<Op>) {
        let Some(d0) = self.w.net.line_data(id) else {
            return (PlatformClickPlan::Refuse { reach: PlatReach::NoRoute, no_insert: false, issue: Some(Issue::NoSuchLine { line: id }) }, vec![]);
        };
        if d0.bus.is_some() || d0.ferry.is_some() || closed(&d0.stops) || !platform_sides_for(&self.w.net, station, d0.exact).contains(&side) {
            return (PlatformClickPlan::Refuse { reach: PlatReach::NoRoute, no_insert: false, issue: None }, vec![]);
        }
        // T-5140: on an exact line, clicking a flexible unassigned track in the opposite direction adjusts its way
        // along its traced stretch atomically in the same undoable edit. Turning an already-on exact stop off never adjusts track ways.
        let exact_already_on = d0.exact && exact_has_plat(&self.w.net, &d0, station, side, place, None);
        let way_ops = if d0.exact && !exact_already_on && side < 2 && place < NO_PLACE as u32 {
            self.flex_way_ops_for(id, station, side, place as u8)
        } else {
            vec![]
        };
        let mut pre_inv = if way_ops.is_empty() {
            None
        } else {
            match self.w.sketch(Op::Batch(way_ops.clone()), false) {
                Ok(inv) => Some(inv),
                Err(mut v) => {
                    return (PlatformClickPlan::Refuse { reach: PlatReach::NoRoute, no_insert: false, issue: Some(v.swap_remove(0)) }, vec![]);
                }
            }
        };
        let plan = if pre_inv.is_none() {
            self.plan_platform_click_sketched(id, station, side, place, dry_run, shared_memo, shared_relaxed)
        } else {
            let mut local_memo = HopMemo::for_station_reach(station);
            let mut local_relaxed = RelaxedMemo::default();
            self.plan_platform_click_sketched(id, station, side, place, dry_run, &mut local_memo, &mut local_relaxed)
        };
        if let Some(inv) = pre_inv.take() {
            self.w.unsketch(inv);
        }
        (plan, way_ops)
    }

    fn plan_platform_click_sketched(
        &mut self,
        id: u32,
        station: u32,
        side: u8,
        place: u32,
        dry_run: bool,
        memo: &mut HopMemo,
        r_memo: &mut RelaxedMemo,
    ) -> PlatformClickPlan {
        let Some(mut d) = self.w.net.line_data(id) else {
            return PlatformClickPlan::Refuse { reach: PlatReach::NoRoute, no_insert: false, issue: Some(Issue::NoSuchLine { line: id }) };
        };
        let net = &self.w.net;
        if d.exact && exact_has_plat(net, &d, station, side, place, None) {
            if dry_run {
                return PlatformClickPlan::AlreadyOn;
            }
            d.exact_stops[0].retain(|es| !exact_matches_plat(net, es, station, side, place, None));
            d.exact_stops[1].retain(|es| !exact_matches_plat(net, es, station, side, place, None));
            return PlatformClickPlan::ExactRemove(d);
        }
        // T-5407: on a broken/not-running exact line, `exact_stops` is the single source of truth; insert the clicked
        // platform into `exact_stops` rather than falling through to simple-mode `d.stops` / `Op::Back { back: None }`.
        if d.exact && d.path.is_empty() && (d.exact_stops[0].len() >= 2 || !d.exact_stops[1].is_empty()) {
            return self.plan_exact_broken_add(id, &d, station, side, place);
        }
        let on = platform_on(net, &d, station, side);
        let n = d.stops.len();
        let places = if side < 2 { net.side_places(station, side) } else { vec![] };
        let want = u8::try_from(place).ok().filter(|p| places.len() > 1 && places.contains(p)).map(|p| (side, p));
        if let Some((_, p)) = want {
            if d.stops.contains(&station) {
                if !on || !d.plats.contains(&(station, side, p)) {
                    return self.plan_move_pick(id, &d, station, side, p, on, memo);
                }
            } else if on && d.picks.iter().any(|x| x.1 == station) && !d.plats.contains(&(station, side, p)) {
                return self.plan_move_pick(id, &d, station, side, p, true, memo);
            }
        }
        let Some(k) = d.stops.iter().position(|&x| x == station) else {
            let picked_by = d.picks.iter().find(|x| x.1 == station).map(|x| x.0);
            return match (picked_by, on) {
                // another stop's pick: that stop served one way
                (Some(t), true) => {
                    if dry_run {
                        return PlatformClickPlan::AlreadyOn;
                    }
                    settle_picks(net, id, &mut d, Some((t, false)));
                    PlatformClickPlan::Edit { data: d, extra: None, pick: None, req_side: None, force: None, offer_on_fail: false }
                }
                // its other platform a stop's pick: a stop served both ways (the pick goes as it becomes a stop)
                (Some(_), false) => self.plan_add_platform(id, &d, station, None, None, None, memo, r_memo),
                (None, _) if side == ONLY => self.plan_add_platform(id, &d, station, None, Some((station, false)), None, memo, r_memo),
                (None, _) => self.plan_add_platform(id, &d, station, Some(side), None, want, memo, r_memo),
            };
        };
        let end = k == 0 || k + 1 == n;
        if !on {
            let req_side = (side < 2).then_some(side);
            if end && d.exact && side < 2 {
                // T-5199: clicking the opposite platform of an exact terminus moves the terminus to that side.
                d.ones.retain(|x| x.0 != station);
                d.ones.push((station, side));
                d.plats.retain(|x| x.0 != station || x.1 == side);
            } else {
                // served the other way only: both ways again
                d.ones.retain(|x| x.0 != station);
            }
            let cand = d.clone();
            let routed = edited_stops_memo(net, &d.stops, d.keeps_order(), d.rules(id), memo).and_then(|(st, path)| {
                (d.stops, d.path) = (st, path);
                (settle_stops_locked(net, id, &mut d, None, req_side.map(|_| station))
                    && req_side.map_or(true, |w| d.path.is_empty() || stops_at_side(net, id, &d, station, w))
                    && (!d.exact || !crate::track::net::exact_stops_has_new_dup(net, &cand.exact_stops, &net.derive_exact_stops_for_data(id, &d))))
                .then_some(())
            });
            if routed.is_some() {
                return PlatformClickPlan::Edit {
                    data: d,
                    extra: end.then_some(Op::Back { id, back: None }),
                    pick: None,
                    req_side: req_side.map(|w| (station, w)),
                    force: None,
                    offer_on_fail: true,
                };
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
            return plan_from_placer(outcome, false);
        }
        if dry_run {
            return PlatformClickPlan::AlreadyOn;
        }
        if side != ONLY && !end && !d.ones.iter().any(|x| x.0 == station && x.1 < 2) {
            d.ones.retain(|x| x.0 != station);
            d.ones.push((station, 1 - side));
            let routed = edited_stops_memo(net, &d.stops, d.keeps_order(), d.rules(id), memo).and_then(|(st, path)| {
                (d.stops, d.path) = (st, path);
                (settle_stops_locked(net, id, &mut d, None, Some(station))
                    && (d.path.is_empty() || stops_at_side(net, id, &d, station, 1 - side)))
                .then_some(())
            });
            return if routed.is_some() {
                PlatformClickPlan::Edit {
                    data: d,
                    extra: None,
                    pick: None,
                    req_side: Some((station, 1 - side)),
                    force: None,
                    offer_on_fail: true,
                }
            } else {
                PlatformClickPlan::Refuse { reach: PlatReach::NoRoute, no_insert: false, issue: None }
            };
        }
        if let Some(p) = pick_of(&d.picks, station).filter(|_| !end) {
            // its pick stands in for it, served the way it was
            let mut stops = d.stops.clone();
            for s in stops.iter_mut().filter(|s| **s == station) {
                *s = p;
            }
            d.ones.retain(|x| x.0 != station);
            if let Some(w) = net.can_one_stop(p).then(|| side_against(net, station, p)).flatten() {
                d.ones.push((p, w));
            }
            let Some((st, path)) = edited_stops_memo(net, &stops, d.keeps_order(), d.rules(id), memo) else {
                return PlatformClickPlan::Refuse { reach: PlatReach::NoRoute, no_insert: false, issue: None };
            };
            (d.stops, d.path) = (st, path);
            if !settle_stops(net, id, &mut d, Some((p, false))) {
                return PlatformClickPlan::Refuse { reach: PlatReach::NoRoute, no_insert: false, issue: None };
            }
            return PlatformClickPlan::Edit { data: d, extra: None, pick: None, req_side: None, force: None, offer_on_fail: false };
        }
        PlatformClickPlan::TakeStop
    }

    /// T-4749, T-4773, T-3975: plan adding `station` to line `id` (direct routing, then crossover offer if unreachable).
    fn plan_add_platform(
        &mut self,
        id: u32,
        before: &LineData,
        station: u32,
        side: Option<u8>,
        force: Option<(u32, bool)>,
        pick: Option<(u8, u8)>,
        memo: &mut HopMemo,
        r_memo: &mut RelaxedMemo,
    ) -> PlatformClickPlan {
        let req_side = side.filter(|&w| w < 2).map(|w| (station, w));
        // T-5348: when the player clicks a specific directional platform that the line's return run already traverses
        // (0 m detour), add it directly to the return run rather than detouring the forward run to reach that side.
        if side.is_some_and(|w| w < 2) {
            if let Some((d, back_op)) = try_add_return_platform(&self.w.net, id, before, station, side, pick) {
                return PlatformClickPlan::Edit {
                    data: d,
                    extra: Some(back_op),
                    pick: pick.map(|(s, p)| (station, s, p)),
                    req_side,
                    force,
                    offer_on_fail: false,
                };
            }
        }
        match try_add_platform(&self.w.net, id, before, station, side, force, pick, memo) {
            Ok(d) => PlatformClickPlan::Edit {
                data: d,
                extra: None,
                pick: pick.map(|(s, p)| (station, s, p)),
                req_side,
                force,
                offer_on_fail: true,
            },
            Err(no_insert) => {
                // T-5348: if the line's return run already traverses `(station, side, pick)`, accept it on the return
                // run (`exact_stops[1]` / `Op::Back`) without forcing a forward detour or refusing with `LinePath`.
                if let Some((d, back_op)) = try_add_return_platform(&self.w.net, id, before, station, side, pick) {
                    return PlatformClickPlan::Edit {
                        data: d,
                        extra: Some(back_op),
                        pick: pick.map(|(s, p)| (station, s, p)),
                        req_side,
                        force,
                        offer_on_fail: false,
                    };
                }
                if no_insert && self.train_kept_off(&before.stops, station) {
                    return PlatformClickPlan::Refuse { reach: PlatReach::Tram, no_insert: false, issue: None };
                }
                if !before.stops.is_empty() && !before.stops.iter().any(|&s| self.w.net.joined(s, station)) {
                    return PlatformClickPlan::Refuse { reach: PlatReach::NoRoute, no_insert, issue: None };
                }
                let tries = if pick.is_some() && !before.exact { 2 } else { 1 };
                let mut no_room: Option<(u32, u32)> = None;
                for t in 0..tries {
                    let mut d = add_platform_cand(before, station, side, pick, t == 1);
                    let Some(stops) = relaxed_insert_stops_memo(&self.w.net, &d.stops, station, d.rules(id), r_memo) else { continue };
                    d.stops = stops;
                    let outcome = self.plan_crossovers_for_edit(crossovers::PendingLineEdit::Line {
                        id,
                        data: d,
                        pick: pick.map(|(s, p)| (station, s, p)),
                        req_side,
                        force,
                        drop_back: false,
                        allow_dup: false,
                    });
                    match outcome {
                        crossovers::PlacerOutcome::Offer => return PlatformClickPlan::Offer,
                        crossovers::PlacerOutcome::NoRoom { from, to } => no_room = no_room.or(Some((from, to))),
                        crossovers::PlacerOutcome::Unreachable => {}
                    }
                }
                match no_room {
                    Some((from, to)) => PlatformClickPlan::Refuse { reach: PlatReach::NoRoom(from, to), no_insert: false, issue: None },
                    None => PlatformClickPlan::Refuse { reach: PlatReach::NoRoute, no_insert, issue: None },
                }
            }
        }
    }

    /// T-4773: plan moving line `id`'s pick at `station` for `side` to `place` (direct routing, then crossover offer).
    fn plan_move_pick(&mut self, id: u32, d0: &LineData, station: u32, side: u8, place: u8, on: bool, memo: &mut HopMemo) -> PlatformClickPlan {
        let end = d0.stops.first() == Some(&station) || d0.stops.last() == Some(&station);
        let req_side = (side < 2 && (!end || d0.exact)).then_some((station, side));
        if let Some((d, cy_back)) = try_move_pick(&self.w.net, id, d0, station, side, place, on, memo) {
            return PlatformClickPlan::Edit {
                data: d,
                extra: Some(Op::Back { id, back: cy_back }),
                pick: Some((station, side, place)),
                req_side,
                force: None,
                offer_on_fail: true,
            };
        }
        let keeps: &[bool] = if d0.exact { &[true] } else { &[true, false] };
        let mut no_room: Option<(u32, u32)> = None;
        for &keep in keeps {
            let outcome = self.plan_crossovers_for_edit(crossovers::PendingLineEdit::Line {
                id,
                data: move_pick_cand(d0, station, side, place, on, keep),
                pick: Some((station, side, place)),
                req_side,
                force: None,
                drop_back: true,
                allow_dup: false,
            });
            match outcome {
                crossovers::PlacerOutcome::Offer => return PlatformClickPlan::Offer,
                crossovers::PlacerOutcome::NoRoom { from, to } => no_room = no_room.or(Some((from, to))),
                crossovers::PlacerOutcome::Unreachable => {}
            }
        }
        match no_room {
            Some((from, to)) => PlatformClickPlan::Refuse { reach: PlatReach::NoRoom(from, to), no_insert: false, issue: None },
            None => PlatformClickPlan::Refuse { reach: PlatReach::NoRoute, no_insert: false, issue: None },
        }
    }

    /// T-5407: insert clicked platform `(station, side, place)` into a broken exact-mode line's `exact_stops`,
    /// preserving all remaining stops in both runs and picking the shortest valid routable insertion (or crossover offer).
    fn plan_exact_broken_add(&mut self, id: u32, d0: &LineData, station: u32, side: u8, place: u32) -> PlatformClickPlan {
        if !self.w.net.node_ok(station) || self.w.net.platform_len(station) == 0 || self.w.net.is_port(station) {
            return PlatformClickPlan::Refuse { reach: PlatReach::NoRoute, no_insert: false, issue: None };
        }
        let all_nodes: Vec<u32> = d0.exact_stops[0].iter().chain(&d0.exact_stops[1]).map(|s| s.node).collect();
        if self.train_kept_off(&all_nodes, station) {
            return PlatformClickPlan::Refuse { reach: PlatReach::Tram, no_insert: false, issue: None };
        }
        let place_opt = (place < NO_PLACE as u32).then_some(place as u8);
        let new_stop = crate::track::net::ExactStop { node: station, side, place: place_opt };
        let req_side = (side < 2).then_some((station, side));
        let pick = place_opt.filter(|_| side < 2).map(|p| (station, side, p));
        let had_back = self.w.net.line_back.get(id as usize).and_then(|b| b.as_ref()).is_some();
        let no_adj = |run: &[crate::track::net::ExactStop], pos: usize| -> bool {
            (pos == 0 || run[pos - 1].node != station) && (pos == run.len() || run[pos].node != station)
        };
        let r0_closed = crate::track::net::exact_closed(&d0.exact_stops[0]);
        let mut cands: Vec<[Vec<crate::track::net::ExactStop>; 2]> = Vec::new();
        // 1. Insert into run 0 (interior only if already closed loop).
        let (r0_lo, r0_hi) = if r0_closed { (1, d0.exact_stops[0].len().saturating_sub(1)) } else { (0, d0.exact_stops[0].len()) };
        for pos in r0_lo..=r0_hi {
            if no_adj(&d0.exact_stops[0], pos) {
                let mut r0 = d0.exact_stops[0].clone();
                r0.insert(pos, new_stop);
                cands.push([r0, d0.exact_stops[1].clone()]);
            }
        }
        // 2. Insert into run 1 (two-way open line).
        if !d0.one_way && !r0_closed {
            for pos in 0..=d0.exact_stops[1].len() {
                if no_adj(&d0.exact_stops[1], pos) {
                    let mut r1 = d0.exact_stops[1].clone();
                    r1.insert(pos, new_stop);
                    cands.push([d0.exact_stops[0].clone(), r1]);
                }
            }
            // 3. Shared terminus pairs: recover when a shared start or far terminus was removed from both runs.
            if !d0.exact_stops[1].is_empty() {
                if no_adj(&d0.exact_stops[0], 0) && no_adj(&d0.exact_stops[1], d0.exact_stops[1].len()) {
                    let mut r0 = d0.exact_stops[0].clone();
                    let mut r1 = d0.exact_stops[1].clone();
                    r0.insert(0, new_stop);
                    r1.push(new_stop);
                    cands.push([r0, r1]);
                }
                if no_adj(&d0.exact_stops[0], d0.exact_stops[0].len()) && no_adj(&d0.exact_stops[1], 0) {
                    let mut r0 = d0.exact_stops[0].clone();
                    let mut r1 = d0.exact_stops[1].clone();
                    r0.push(new_stop);
                    r1.insert(0, new_stop);
                    cands.push([r0, r1]);
                }
            }
        }
        let mut best: Option<(f64, LineData, Option<Op>)> = None;
        let mut placer_cands: Vec<LineData> = Vec::new();
        let two_way_with_back = !d0.one_way && !r0_closed && !d0.exact_stops[1].is_empty();
        for ex in cands {
            // A two-way exact line with a return run must never accidentally close `r0` into a loop (which would drop `r1`).
            if two_way_with_back && (ex[0].len() < 2 || ex[1].len() < 2 || crate::track::net::exact_closed(&ex[0])) {
                continue;
            }
            let mut d = d0.clone();
            d.exact_stops = ex;
            sync_exact_fields(&mut d, false);
            d.hand = true;
            if let Some((routed, extra)) = route_exact_runs(&self.w.net, id, &d, had_back) {
                let fwd_len: f64 = routed.path.iter().map(|&p| self.w.net.entry_len(p)).sum();
                let back_len: f64 = match &extra {
                    Some(Op::Back { back: Some(b), .. }) => b.path.iter().map(|&p| self.w.net.entry_len(p)).sum(),
                    _ => 0.0,
                };
                let total = fwd_len + back_len;
                if best.as_ref().map_or(true, |(b, _, _)| total < *b)
                    && self.validate_line_turnbacks_dry(id, routed.clone(), extra.clone(), vec![], false).is_ok()
                {
                    best = Some((total, routed, extra));
                    continue;
                }
            }
            if d.exact_stops[0].len() >= 2 && (d.one_way || crate::track::net::exact_closed(&d.exact_stops[0]) || d.exact_stops[1].is_empty() || d.exact_stops[1].len() >= 2) {
                placer_cands.push(d);
            }
        }
        if let Some((_, data, extra)) = best {
            return PlatformClickPlan::Edit { data, extra, pick, req_side, force: None, offer_on_fail: true };
        }
        let mut no_room: Option<(u32, u32)> = None;
        for cand in placer_cands {
            let outcome = self.plan_crossovers_for_edit(crossovers::PendingLineEdit::Line {
                id,
                data: cand,
                pick,
                req_side,
                force: None,
                drop_back: false,
                allow_dup: false,
            });
            match outcome {
                crossovers::PlacerOutcome::Offer => return PlatformClickPlan::Offer,
                crossovers::PlacerOutcome::NoRoom { from, to } => no_room = no_room.or(Some((from, to))),
                crossovers::PlacerOutcome::Unreachable => {}
            }
        }
        match no_room {
            Some((from, to)) => PlatformClickPlan::Refuse { reach: PlatReach::NoRoom(from, to), no_insert: false, issue: None },
            None => PlatformClickPlan::Refuse { reach: PlatReach::NoRoute, no_insert: false, issue: None },
        }
    }

    /// T-5263 / T-5244 Stage 3: commit an exact-mode stop removal directly from `d.exact_stops`, re-routing both runs
    /// when possible or leaving the line not running (`d.path = []`) when unroutable or < 2 stops. Never refuses.
    fn commit_exact_removal(&mut self, id: u32, mut d: LineData) -> u32 {
        sync_exact_fields(&mut d, true);
        let had_back = self.w.net.line_back.get(id as usize).and_then(|b| b.as_ref()).is_some();
        if let Some((routed, extra)) = route_exact_runs(&self.w.net, id, &d, had_back) {
            if self.run_line_turnbacks_inner(id, routed, extra, vec![], true) == 0 {
                return 0;
            }
        }
        d.path = vec![];
        if had_back {
            self.run(Op::Batch(vec![Op::Line { id, data: Some(d) }, Op::Back { id, back: None }]))
        } else {
            self.run(Op::Line { id, data: Some(d) })
        }
    }
}

/// Sync `d.stops`, `d.ones`, `d.plats`, `d.picks`, and `d.only` from `d.exact_stops` as single source of truth.
fn sync_exact_fields(d: &mut LineData, keep_r1_only_in_stops: bool) {
    let has_r0 = |n: u32| d.exact_stops[0].iter().any(|s| s.node == n);
    let has_r1 = |n: u32| d.exact_stops[1].iter().any(|s| s.node == n);
    let has_node = |n: u32| has_r0(n) || has_r1(n);
    if keep_r1_only_in_stops && d.stops.iter().copied().any(|n| !has_r0(n) && has_r1(n)) {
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
}

/// Route an exact-mode line's forward and optional return runs directly from `d.exact_stops`.
fn route_exact_runs(net: &Network, id: u32, d: &LineData, had_back: bool) -> Option<(LineData, Option<Op>)> {
    let fwd_nodes: Vec<u32> = d.exact_stops[0].iter().map(|s| s.node).collect();
    let back_nodes: Vec<u32> = d.exact_stops[1].iter().map(|s| s.node).collect();
    let tram = net.stops_tram(&d.stops) || net.stops_tram(&fwd_nodes) || net.stops_tram(&back_nodes) || net.path_tram(&d.path);
    let no_adj = |v: &[u32]| !v.windows(2).any(|w| w[0] == w[1]);
    let back_needed = !d.one_way && !crate::track::net::exact_closed(&d.exact_stops[0]) && !d.exact_stops[1].is_empty();
    let fp = if d.exact_stops[0].len() >= 2 && no_adj(&fwd_nodes) {
        net.route_exact_hops(&d.exact_stops[0], d.rules(id).for_run(0), tram, crate::track::net::Arrived::None).ok()?
    } else if !back_needed && d.exact_stops[0].len() < 2 {
        vec![]
    } else {
        return None;
    };
    let back = if back_needed {
        if d.exact_stops[1].len() < 2 || !no_adj(&back_nodes) {
            return None;
        }
        let bp = fp
            .last()
            .and_then(|&last| net.route_exact_hops(&d.exact_stops[1], d.rules(id).for_run(1), tram, crate::track::net::Arrived::Terminus(last)).ok())
            .or_else(|| net.route_exact_hops(&d.exact_stops[1], d.rules(id).for_run(1), tram, crate::track::net::Arrived::None).ok())?;
        Some(crate::track::net::RoutedBack { stops: back_nodes, path: bp })
    } else {
        None
    };
    let mut routed = d.clone();
    if !fp.is_empty() {
        net.fill_first_exact_stop(&mut routed.exact_stops[0], &fp);
    }
    routed.path = fp;
    let extra = if back.is_some() {
        Some(Op::Back { id, back })
    } else if had_back {
        Some(Op::Back { id, back: None })
    } else {
        None
    };
    Some((routed, extra))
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
    if !(es.side == side || side == ONLY || es.side == ONLY) {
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
            let mut ends = HopEnds::of(rules, old[k], old[k + 1], k, prev_last.is_none());
            if prev_last.is_none() {
                ends.from_side = net.hop_from_side(old, k, rules, false);
            }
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
                let mut ends = HopEnds::of(rules, station, old[slot], slot, last.is_none());
                if slot == 0 && rules.run == 0 {
                    ends.from_side = net.one_stop_side(rules.ones, station);
                }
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
            let mut ends = HopEnds::of(s_rules, w[0], w[1], k, prev_last.is_none());
            if prev_last.is_none() {
                ends.from_side = net.hop_from_side(&stops, k, s_rules, closes);
            }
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

fn add_platform_cand(before: &LineData, station: u32, side: Option<u8>, pick: Option<(u8, u8)>, clear_plats: bool) -> LineData {
    let mut d = before.clone();
    d.ones.retain(|x| x.0 != station);
    if let Some(w) = side {
        d.ones.push((station, w));
    }
    if let Some((s, p)) = pick {
        if clear_plats {
            d.plats.clear();
        }
        d.plats.retain(|x| !(x.0 == station && x.1 == s));
        d.plats.push((station, s, p));
    }
    d
}

/// Shared direct-routing check for `plan_add_platform`. `Err(true)` when `best_insert_exact` failed
/// on the final try, `Err(false)` when routing/settling/pick-check failed.
fn try_add_platform(net: &Network, id: u32, before: &LineData, station: u32, side: Option<u8>, force: Option<(u32, bool)>, pick: Option<(u8, u8)>, memo: &mut HopMemo) -> Result<LineData, bool> {
    let tries = if pick.is_some() && !before.exact { 2 } else { 1 };
    let req_side = side.filter(|&w| w < 2);
    let mut last_no_insert = false;
    for t in 0..tries {
        let mut d = add_platform_cand(before, station, side, pick, t == 1);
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

/// T-5348: when an open line's current return run (`back_run`) already passes through `(station, side, pick)` between
/// two return stops, insert `station` into the return run (`exact_stops[1]` for exact lines, or an interior one-way
/// stop in `d.stops` + `d.ones` for non-exact lines) while keeping both `d.path` and `ret_path` intact.
fn try_add_return_platform(
    net: &Network,
    id: u32,
    before: &LineData,
    station: u32,
    side: Option<u8>,
    pick: Option<(u8, u8)>,
) -> Option<(LineData, Op)> {
    if before.one_way
        || closed(&before.stops)
        || before.stops.len() < 2
        || before.path.is_empty()
        || !net.node_ok(station)
        || net.platform_len(station) == 0
        || net.is_port(station)
    {
        return None;
    }
    if !net.stops_tram(&before.stops) && !net.path_tram(&before.path) && net.tram_stop(station) {
        return None;
    }
    let (ret_stops, ret_path) = net.back_run(id)?;
    if ret_stops.len() < 2 || ret_path.is_empty() {
        return None;
    }
    let sn = net.stop_nodes_for(&ret_path, &ret_stops);
    let turns = net.stop_turns(&sn, &ret_path);
    let (at, _) = net.match_run(&sn.nodes, &ret_stops, &turns, before.rules(id).for_run(1), &sn.arr)?;
    let req_side = side.filter(|&w| w < 2);
    let mut found: Option<(usize, usize)> = None;
    for idx in 1..sn.nodes.len().saturating_sub(1) {
        if sn.nodes[idx] != station {
            continue;
        }
        let arr = sn.arr[idx - 1];
        if req_side.is_some_and(|w| net.arrive_side(arr) != Some(w)) {
            continue;
        }
        if net.by_track(station) && !net.track_of(arr).is_some_and(|t| net.platform_on_as(station, t, true).is_some()) {
            continue;
        }
        if let Some((ps, pp)) = pick {
            let ok = net.arrive_side(arr) == Some(ps)
                && net.track_of(arr).and_then(|t| net.arrive_place(station, ps, t)) == Some(pp);
            if !ok {
                continue;
            }
        }
        if let Some(k) = (0..ret_stops.len() - 1).find(|&k| at[k] < idx && idx < at[k + 1]) {
            if ret_stops[k] != station && ret_stops[k + 1] != station {
                found = Some((k, idx));
                break;
            }
        }
    }
    let (k, idx) = found?;
    let arr = sn.arr[idx - 1];
    let actual_side = req_side.or_else(|| net.arrive_side(arr)).unwrap_or(ONLY);
    let place_opt = pick
        .map(|(_, p)| p)
        .or_else(|| {
            (actual_side < 2 && net.by_track(station))
                .then(|| net.track_of(arr).and_then(|t| net.arrive_place(station, actual_side, t)))
                .flatten()
        });
    let mut d = before.clone();
    let mut new_ret_stops = ret_stops.clone();
    new_ret_stops.insert(k + 1, station);
    if d.exact {
        if d.exact_stops[0].is_empty() && d.exact_stops[1].is_empty() {
            d.exact_stops = net.derive_exact_stops_for_data(id, before);
        }
        if d.exact_stops[1].len() != ret_stops.len() {
            d.exact_stops[1] = net.derive_run_exact_stops(&ret_stops, &ret_path, before.rules(id).for_run(1));
        }
        if k + 1 > d.exact_stops[1].len() {
            return None;
        }
        d.exact_stops[1].insert(k + 1, crate::track::net::ExactStop { node: station, side: actual_side, place: place_opt });
        if crate::track::net::exact_stops_has_new_dup(net, &before.exact_stops, &d.exact_stops) {
            return None;
        }
        net.match_run(&sn.nodes, &new_ret_stops, &turns, d.rules(id).for_run(1), &sn.arr)?;
    } else {
        d.ones.retain(|x| x.0 != station);
        if actual_side < 2 {
            d.ones.push((station, actual_side));
        }
        if let Some((ps, pp)) = pick {
            d.plats.retain(|x| !(x.0 == station && x.1 == ps));
            d.plats.push((station, ps, pp));
        }
        let fwd_slot = (d.stops.len() - 1).saturating_sub(k).clamp(1, d.stops.len() - 1);
        if d.stops[fwd_slot - 1] == station || d.stops[fwd_slot] == station {
            return None;
        }
        d.stops.insert(fwd_slot, station);
        let fwd_sn = net.stop_nodes_for(&d.path, &d.stops);
        net.match_run(&fwd_sn.nodes, &d.stops, &net.stop_turns(&fwd_sn, &d.path), d.rules(id), &fwd_sn.arr)?;
        net.match_run(&sn.nodes, &new_ret_stops, &turns, d.rules(id).for_run(1), &sn.arr)?;
    }
    let back_op = Op::Back {
        id,
        back: Some(crate::track::net::RoutedBack { stops: new_ret_stops, path: ret_path }),
    };
    Some((d, back_op))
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

fn try_move_pick(
    net: &Network,
    id: u32,
    d0: &LineData,
    station: u32,
    side: u8,
    place: u8,
    on: bool,
    memo: &mut HopMemo,
) -> Option<(LineData, Option<crate::track::net::RoutedBack>)> {
    let end = d0.stops.first() == Some(&station) || d0.stops.last() == Some(&station);
    let routed = |keep: bool, memo: &mut HopMemo| -> Option<(LineData, Option<crate::track::net::RoutedBack>)> {
        let mut d = move_pick_cand(d0, station, side, place, on, keep);
        let pick_ok = |d: &LineData| {
            (!d.exact || !end || side >= 2 || d.path.is_empty() || stops_at_side(net, id, d, station, side))
                && (d.path.is_empty() || stops_at_pick(net, id, d, station, side, place))
        };
        let (stops, path, cy_back) = match edited_stops_memo(net, &d.stops, d.keeps_order(), d.rules(id), memo) {
            Some((s, p)) if {
                let mut t = d.clone();
                (t.stops, t.path) = (s.clone(), p.clone());
                pick_ok(&t) && net.check_route_with(id, &s, &p, t.one_way, t.rules(id), &t.picks).is_ok()
            } => (s, p, None),
            _ => {
                // Under Option B a run can start on a stub-turn entry invisible to single-run `edited_stops_memo`.
                let (path, back) = crossovers::CycleInput::route_edit(net, id, &d)?;
                (d.stops.clone(), path, back)
            }
        };
        (d.stops, d.path) = (stops, path);
        let ok = (cy_back.is_some() || settle_stops_locked(net, id, &mut d, None, (side < 2).then_some(station)))
            && pick_ok(&d)
            && (!d.exact || !crate::track::net::exact_stops_has_new_dup(net, &d0.exact_stops, &net.derive_exact_stops_for_data(id, &d)));
        ok.then_some((d, cy_back))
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
