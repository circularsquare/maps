//! T-4749 / T-5416: the line tool's platform buttons and single `commit_runs` / `plan_click` pipeline.
//! Every stop edit builds `Runs` and commits through `commit_runs` (or `plan_removal_ops` for atomic delete batches).

use super::crossovers::{CycleInput, EditKind, PendingLineEdit, PlacerOutcome};
use super::*;
use crate::track::compile::{WAY_AB, WAY_BA};
use crate::track::net::{Arrived, Candidates, PathEntry, path_dir, path_edge, path_key, EXACT_ONLY as ONLY};
use crate::track::runs::{Pin, RunStop, Runs, autofill, exact_closed, has_plat, matches_plat, remove_at};

/// A `line_platforms` row's place where its platform names no track (a station by the node's axis, one platform a way).
const NO_PLACE: f64 = 255.0;

/// T-5237: what a click on one platform button would meet (`platform_reach`), so its hover and its refusal give the
/// click's own reason: taken (a crossover offer counts), no route (`LinePath`, `InsertStop`), no room for the crossovers
/// it needs between two stations (`NoRoomForCrossovers`), or only tram track joins it (`TramTrack`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum PlatReach {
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

/// The way trains run at a one-way or one-track station (radians, world frame), as `line_stop_ways` draws it.
fn only_heading(net: &Network, s: u32) -> Option<f64> {
    net.leg_heading(s).or_else(|| net.one_side(s).map(|w| net.node_heading[s as usize] + if w == 0 { 0.0 } else { PI }))
}

/// The sides of station `s` with a button each: a through station's two (`can_one_stop`; the port side its trains
/// arrive by), else a station's only platform where it serves one way.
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

/// T-5140: whether platform `place` of `by_track` station `s` can serve `side` (0 or 1) in Exact stops mode: either its
/// track already carries `side`, or it is a flexible multi-track slot not manually locked one-way (`TrackRec::set` on
/// 3+ tracks).
fn place_flexible(net: &Network, s: u32, side: u8, place: u8) -> bool {
    let Some((e, slot, bit)) = net.place_track(s, side, place) else { return false };
    let recs = net.edge_recs[e as usize].recs();
    let Some(rec) = recs.get(slot) else { return false };
    if net.slot_ways(e).get(slot).copied().unwrap_or(0) & bit != 0 {
        return true;
    }
    let n = recs.len();
    n >= 2 && !(n >= 3 && rec.set)
}

/// T-5140: all platform places at `by_track` station `s` shown for `side` (0 or 1) on an exact line.
fn exact_places_for_side(net: &Network, s: u32, side: u8) -> Vec<u8> {
    net.station_places(s).into_iter().filter(|&p| place_flexible(net, s, side, p)).collect()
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

/// T-5416 §2.4: whether any run of `d` has a stop at `(s, side)`.
fn platform_on(d: &LineData, s: u32, side: u8) -> bool {
    d.runs[0]
        .iter()
        .chain(&d.runs[1])
        .any(|rs| rs.node == s && (side == ONLY || rs.side == ONLY || rs.side == side))
}

#[wasm_bindgen]
impl TrackApi {
    /// T-4749: the platforms of the network line `line` could stop at by their own buttons, `[node, side, heading, on,
    /// place, across]` each. Empty for a loop and a bus or ferry line, whose stops are clicked whole.
    pub fn line_platforms(&self, line: u32) -> Vec<f64> {
        let net = &self.w.net;
        let Some(d) = net.line_data(line) else { return vec![] };
        if d.bus.is_some() || d.ferry.is_some() || closed(&d.stops) {
            return vec![];
        }
        let plats = net.line_plats(line);
        let mut out = vec![];
        for s in 0..net.node_count() as u32 {
            station_platforms(net, &d, plats, s, &mut out);
        }
        out
    }

    /// T-5195, T-5237, T-5416: what a click would meet at every platform row `line_platforms` emits at `station`,
    /// matching `platform_stop` without mutating state: `[side, place, why, from, to]` each, `why` as `PlatReach::row`.
    pub fn platform_reach(&mut self, line: u32, station: u32) -> Vec<f64> {
        let rows = {
            let net = &self.w.net;
            let Some(d) = net.line_data(line) else { return vec![] };
            if d.bus.is_some() || d.ferry.is_some() || closed(&d.stops) {
                return vec![];
            }
            let mut buf = vec![];
            station_platforms(net, &d, net.line_plats(line), station, &mut buf);
            buf
        };
        let mut out = Vec::with_capacity(rows.len() / 6 * 5);
        for c in rows.chunks_exact(6) {
            let (side, on, place) = (c[1] as u8, c[3] == 1.0, c[4] as u32);
            let why = if on { PlatReach::Ok } else { self.can_platform_stop(line, station, side, place) };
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
        let mut seen: std::collections::HashSet<(u32, u8, u8, u32)> = Default::default();
        let mut out: Vec<f64> = vec![];
        let mut push = |s: u32, side: u8, place: u8, vis: u32| {
            if seen.insert((s, side, place, vis)) {
                out.extend([s as f64, side as f64, place as f64, vis as f64]);
            }
        };
        for other in 0..net.line_count() as u32 {
            if other == line || !net.line_ok(other) || net.is_bus(other) || net.is_ferry(other) {
                continue;
            }
            let vis = other;
            let path = net.line_path(other);
            if path.is_empty() {
                continue;
            }
            for (s, side, place) in crate::track::runs::runs_places(net.line_runs(other)) {
                if side < 2 {
                    push(s, side, place, vis);
                }
            }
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

    /// T-4749 / T-5416 §2.1: click on platform `(station, side, place)` for line `id`.
    /// Edits only one run on Add, removes from whichever run(s) have it on Off, moves place on Move.
    pub fn platform_stop(&mut self, id: u32, station: u32, side: u32, place: u32) -> u32 {
        let side = side.min(ONLY as u32) as u8;
        match self.plan_click(id, station, side, place) {
            Ok((runs, pre_ops, kind)) => match self.commit_runs(id, runs, pre_ops, kind, false) {
                Ok(code) => code,
                Err(why) => self.refuse_reach(id, why),
            },
            Err(why) => self.refuse_reach(id, why),
        }
    }

    /// T-5263 / T-5416 §2.3: remove a single stop at `(run, idx)` from line `id`. Always succeeds;
    /// if the remaining stops cannot be routed or have < 2 stops, the line is left not running (`path = []`).
    pub fn remove_exact_stop(&mut self, id: u32, run: u32, idx: u32) -> u32 {
        let Some(mut d) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        if !d.exact || d.bus.is_some() || d.ferry.is_some() {
            return self.refuse(Issue::LinePath { line: id });
        }
        if !remove_at(&mut d.runs, run as usize, idx as usize) {
            return self.refuse(Issue::LinePath { line: id });
        }
        self.commit_runs(id, d.runs, vec![], EditKind::Removal, true).unwrap_or(0)
    }

    /// T-5263 / T-5416 §2.1: insert `(station, side, place)` into exact-mode line `id` right after `(run, after_idx)`,
    /// preserving the clicked `(side, place)` as `Pin::Pinned` and explicitly allowing duplicate stops (`allow_dup = true`).
    pub fn add_exact_stop_after(&mut self, id: u32, run: u32, after_idx: u32, station: u32, side: u32, place: u32) -> u32 {
        let Some(mut d) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        if !d.exact || d.bus.is_some() || d.ferry.is_some() {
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
        let r = (run as usize).min(1);
        let pos = if d.runs[r].is_empty() { 0 } else { (after_idx as usize + 1).min(d.runs[r].len()) };
        if (pos > 0 && d.runs[r][pos - 1].node == station) || (pos < d.runs[r].len() && d.runs[r][pos].node == station) {
            return self.refuse(Issue::StopTwice { line: id, node: station });
        }
        let way_ops = if side_u8 < 2 && place_opt.is_some() {
            self.flex_way_ops_for(station, side_u8, place_opt.unwrap())
        } else {
            vec![]
        };
        d.runs[r].insert(pos, RunStop::pinned(station, side_u8, place_opt));
        match self.commit_runs(id, d.runs, way_ops, EditKind::Add, true) {
            Ok(code) => code,
            Err(why) => self.refuse_reach(id, why),
        }
    }
}

/// The twin of stop `runs[r][idx]` where it is a shared end: the other run's copy on an open line,
/// or the same lap's closing/first copy on a balloon (whose first and last stop stand at the same platform).
fn end_twin(runs: &Runs, r: usize, idx: usize, balloon: bool) -> Option<(usize, usize)> {
    let node = runs[r].get(idx)?.node;
    if exact_closed(&runs[r]) {
        if !balloon {
            return None;
        }
        let last = runs[r].len() - 1;
        let j = if idx == 0 { last } else if idx == last { 0 } else { return None };
        return (runs[r][j].node == node).then_some((r, j));
    }
    let o = 1 - r;
    if runs[o].is_empty() || exact_closed(&runs[0]) {
        return None;
    }
    let j = if idx + 1 == runs[r].len() { 0 } else if idx == 0 { runs[o].len() - 1 } else { return None };
    (runs[o][j].node == node).then_some((o, j))
}

/// Pin stop `runs[r][idx]` to `(side, place)`, and its twin where it is a shared end, so both copies stay one stop.
pub(super) fn pin_with_twin(runs: &mut Runs, r: usize, idx: usize, side: u8, place: Option<u8>, balloon: bool) {
    for (rr, i) in std::iter::once((r, idx)).chain(end_twin(runs, r, idx, balloon)) {
        let s = &mut runs[rr][i];
        (s.side, s.place, s.pin) = (side, place, Pin::Pinned);
    }
}

/// The platform reach a refused stop edit reports.
fn reach_of(why: Issue) -> PlatReach {
    match why {
        Issue::NoRoomForCrossovers { from, to, .. } => PlatReach::NoRoom(from, to),
        Issue::TramTrack { .. } => PlatReach::Tram,
        _ => PlatReach::NoRoute,
    }
}

/// Per-run stop-to-stop fallback when no cycle closes on existing track: hands `lay_line` / `write_cycle_runs` runs
/// to lay turnback crossovers for, keeping each stop's platform (`plats`) unless `no_plats` is set.
/// None where a run has no route or the runs share no ends.
fn route_runs(net: &Network, id: u32, d: &LineData, no_plats: bool) -> Option<[Vec<PathEntry>; 2]> {
    if d.runs[0].len() < 2 {
        return None;
    }
    let is_loop = exact_closed(&d.runs[0]);
    let back_needed = !((d.one_way || d.balloon()) && is_loop) && !d.runs[1].is_empty();
    if back_needed {
        if d.runs[1].len() < 2 {
            return None;
        }
        if !is_loop && (d.runs[0].last()?.node != d.runs[1].first()?.node || d.runs[0].first()?.node != d.runs[1].last()?.node) {
            return None;
        }
    }
    let mut ld = d.clone();
    ld.sync_stops(net);
    let nodes = |r: usize| -> Vec<u32> { ld.runs[r].iter().map(|s| s.node).collect() };
    let (r0_nodes, r1_nodes) = (nodes(0), nodes(1));
    let tram = net.stops_tram(&r0_nodes) || net.stops_tram(&r1_nodes) || net.path_tram(&ld.path);
    let rr = ld.run_rules(net);
    let base = ld.rules(&rr, id);
    let rules = if no_plats { StopRules { plats: &[], ..base } } else { base };
    let route = |r: usize, n: &[u32], arrived: Arrived| {
        if ld.runs[r].iter().any(RunStop::is_pinned) {
            net.route_exact_hops(&ld.runs[r], rules.for_run(r as u8), tram, arrived).ok()
        } else {
            net.route_hops_t(n, rules.for_run(r as u8), tram).ok()
        }
    };
    let p0 = route(0, &r0_nodes, Arrived::None)?;
    // run 1 leaves the shared end the way run 0 came in where it can, not as if it started there
    let p1 = if !back_needed {
        vec![]
    } else if is_loop {
        route(1, &r1_nodes, Arrived::None).unwrap_or_default()
    } else {
        route(1, &r1_nodes, Arrived::after(&p0)).or_else(|| route(1, &r1_nodes, Arrived::None))?
    };
    Some([p0, p1])
}

/// Whether `d` is a simple line its stops and one-way stops describe: no Pinned stop but a player's one-way stop (one
/// run only, no platform), which `StopRules::ones` carries.
pub(super) fn routes_simply(d: &LineData) -> bool {
    !d.exact && (0..2).all(|r| d.runs[r].iter().all(|s| !s.is_pinned() || (s.place.is_none() && !d.runs[1 - r].iter().any(|x| x.serves == s.serves))))
}

/// Order stops and split leg stations into the run along their leg (`edited_stops_memo` + `autofill`), returning
/// the updated line and the stop-to-stop path (which open lines discard after splitting).
pub(super) fn simple_split(net: &Network, id: u32, d: &LineData, memo: &mut super::route_search::HopMemo) -> Option<(LineData, Vec<PathEntry>)> {
    let mut ld = d.clone();
    ld.sync_stops(net);
    let rr = ld.run_rules(net);
    let (s, p) = super::lines::edited_stops_memo(net, &ld.stops, ld.keeps_order(), ld.rules(&rr, id), memo).filter(|x| !x.1.is_empty())?;
    ld.runs = autofill(net, &ld.runs, &s, ld.one_way, Some(crate::track::runs::PathHint::Stops(&p)));
    Some((ld, p))
}

/// `d` routed on the track there is, with its routed return in `d.back` whenever it closes the cycle with run 0.
/// Simple lines split leg stops (`simple_split`), then take the one chain (`CycleInput::route` -> `route_runs`).
/// An edit that only moves the line's platforms (the same stops in the same order) never makes it reverse partway along
/// a run more often than it does now (as `route_search::turn_offers`): a way that turns back at track ends to keep the other
/// stops' platforms is no route for it, so they move along instead or the edit asks for crossovers. A new stop may need
/// a reversal (a branch), which the player asked for by adding it.
fn route_on_track_in(net: &Network, id: u32, d: &LineData, memo: &mut super::route_search::HopMemo) -> Option<LineData> {
    let nodes = |runs: &Runs| runs.each_ref().map(|r| r.iter().map(|s| s.node).collect::<Vec<u32>>());
    let old = net.line_data(id);
    let moved = old.as_ref().is_some_and(|o| nodes(&o.runs) == nodes(&d.runs));
    let now = old.as_ref().filter(|_| moved).map_or(0, |o| {
        let back = net.back_path(id).unwrap_or_default();
        net.runs_partway_reversals(&o.runs, [net.line_path(id), &back], o.balloon())
    });
    let split = if routes_simply(d)
        && !old.as_ref().is_some_and(|o| {
            let mut after = d.clone();
            after.sync_stops(net);
            let has_new = d.runs.iter().flatten().any(|s| !o.runs.iter().flatten().any(|x| x.node == s.node));
            let kept_o: Vec<u32> = o.stops.iter().copied().filter(|s| after.stops.contains(s)).collect();
            let kept_a: Vec<u32> = after.stops.iter().copied().filter(|s| o.stops.contains(s)).collect();
            !has_new && kept_o == kept_a
        })
    {
        simple_split(net, id, d, memo).map(|(ld, _)| ld)
    } else {
        None
    };
    let base = split.as_ref().unwrap_or(d);
    let fits = |rs: &[Vec<PathEntry>; 2]| !moved || net.runs_partway_reversals(&base.runs, [&rs[0], &rs[1]], base.balloon()) <= now;
    // Auto stops held where they are first, then free (notes/T-5416.md §1.5 B5)
    let runs = CycleInput::route(net, id, base).filter(fits).or_else(|| route_runs(net, id, base, false).filter(fits)).or_else(|| route_runs(net, id, base, true).filter(fits));
    runs.map(|rs| {
        let mut ld = base.clone();
        ld.back = CycleInput::apply_runs(net, id, &mut ld, rs);
        ld
    })
}

fn route_on_track(net: &Network, id: u32, d: &LineData) -> Option<LineData> {
    route_on_track_in(net, id, d, &mut super::route_search::HopMemo::new())
}

/// `route_on_track_in` with the turn-back-past-end and exact-line duplicate filters `commit_line_in` applies: shared
/// with loop offers (R36) and stop-click candidate pricing (`choose_runs`).
pub(super) fn route_existing_in(net: &Network, id: u32, d: &LineData, allow_dup: bool, memo: &mut super::route_search::HopMemo) -> Option<LineData> {
    route_on_track_in(net, id, d, memo).filter(|ld| !runs_turn_back_past_end(net, id, ld) && !net.new_dup_refused(id, ld, allow_dup))
}

/// `route_existing_in` with a fresh `HopMemo`.
pub(super) fn route_existing(net: &Network, id: u32, d: &LineData, allow_dup: bool) -> Option<LineData> {
    route_existing_in(net, id, d, allow_dup, &mut super::route_search::HopMemo::new())
}

/// T-5729 / T-5667: moving a closed loop's first stop unsets its loop kind (`apply_runs` fills it once a lap closes).
fn unset_moved_kind(net: &Network, id: u32, d: &mut LineData) {
    let old_stops = if net.line_ok(id) { net.line_stops(id) } else { &[] };
    if crate::track::net::stops_closed(old_stops) && old_stops.first().copied() != d.runs[0].first().map(|s| s.serves) {
        d.loop_kind = crate::track::net::LoopKind::None;
    }
}

/// Prepare a candidate `LineData` before pricing or committing: unset a closed loop's kind when its first stop moved
/// (unless `keep_kind` preserves `turn_end`'s explicit kind) and free any former shared end's departing copy (E21).
pub(super) fn settle_edit(net: &Network, id: u32, d: &mut LineData, keep_kind: bool) {
    if !keep_kind {
        unset_moved_kind(net, id, d);
    }
    if net.line_ok(id) {
        crate::track::runs::free_passed_ends(net.line_runs(id), &mut d.runs);
    }
}

/// Whether candidate `(p_new, c_new, ld_new)` beats `(p_old, c_old, ld_old)` under `choose_runs`'s single ranking:
/// lower pass wins; within pass 1, lower cycle cost wins, ties within `0.001` s broken by click order (appended after
/// `d0`'s last stop), then smaller `stop_spread` (cached in `old_spread`), then earlier candidate.
pub(super) fn beats_choice(
    net: &Network,
    id: u32,
    d0: &LineData,
    old: (u8, f64, Option<&LineData>),
    old_spread: &mut Option<f64>,
    new: (u8, f64, Option<&LineData>),
) -> bool {
    let (p_old, c_old, ld_old) = old;
    let (p_new, c_new, ld_new) = new;
    if p_new != p_old {
        return p_new < p_old;
    }
    if p_new != 1 {
        return c_new < c_old;
    }
    if c_new < c_old - 0.001 {
        return true;
    }
    if c_new > c_old + 0.001 {
        return false;
    }
    let (Some(a), Some(b)) = (ld_old, ld_new) else { return false };
    let appended = |ld: &LineData| !d0.stops.is_empty() && ld.stops.first() == d0.stops.first() && ld.stops.last() != d0.stops.last();
    let (a_old, a_new) = (appended(a), appended(b));
    if a_new != a_old {
        return a_new;
    }
    let spread = |ld: &LineData| {
        let rr = ld.run_rules(net);
        super::route_search::stop_spread(net, &ld.stops, &ld.path, ld.rules(&rr, id))
    };
    let held = *old_spread.get_or_insert_with(|| spread(a));
    spread(b) < held - 0.001
}

/// Score candidate `Runs` on the one router: existing track first (`route_existing_in` + `line_cycle_cost`, ranked by
/// `beats_choice`), then `route_runs` when turnbacks are off, then `propose_cycle`.
pub(super) fn choose_runs(
    net: &Network,
    id: u32,
    d0: &LineData,
    cands: &[Runs],
    one_track: bool,
    turnbacks_enabled: bool,
    memo: &mut super::route_search::HopMemo,
) -> Option<(usize, (u8, f64), Option<LineData>)> {
    if cands.is_empty() {
        return None;
    }
    let base_no_rev = one_track
        && net.line_ok(id)
        && !net.line_path(id).is_empty()
        && {
            let back = net.back_path(id).unwrap_or_default();
            net.runs_partway_reversals(net.line_runs(id), [net.line_path(id), &back], d0.balloon()) == 0
        };

    let mut best: Option<(usize, f64, Option<f64>, LineData)> = None;
    for (i, cand) in cands.iter().enumerate() {
        let mut ld = d0.clone();
        ld.runs = cand.clone();
        settle_edit(net, id, &mut ld, false);
        let Some(ld) = route_existing_in(net, id, &ld, false, memo) else { continue };
        if base_no_rev {
            let back = ld.back.as_ref().map_or(&[][..], |b| b.path.as_slice());
            if net.runs_partway_reversals(&ld.runs, [&ld.path, back], ld.balloon()) > 0 {
                continue;
            }
        }
        let Some(cost) = super::route_search::line_cycle_cost(net, id, &ld) else { continue };
        match &mut best {
            None => best = Some((i, cost, None, ld)),
            Some(b) => {
                if beats_choice(net, id, d0, (1, b.1, Some(&b.3)), &mut b.2, (1, cost, Some(&ld))) {
                    *b = (i, b.1.min(cost), None, ld);
                }
            }
        }
    }
    if let Some((i, rank, _, ld)) = best {
        return Some((i, (1, rank), Some(ld)));
    }
    if !turnbacks_enabled {
        let mut best2: Option<(usize, f64)> = None;
        for (i, cand) in cands.iter().enumerate() {
            let mut ld = d0.clone();
            ld.runs = cand.clone();
            settle_edit(net, id, &mut ld, false);
            if net.new_dup_refused(id, &ld, false) {
                continue;
            }
            let Some([p0, p1]) = route_runs(net, id, &ld, true) else { continue };
            if base_no_rev && net.runs_partway_reversals(&ld.runs, [&p0, &p1], ld.balloon()) > 0 {
                continue;
            }
            let cost = (p0.len() + p1.len()) as f64;
            if best2.as_ref().is_none_or(|b| cost < b.1) {
                best2 = Some((i, cost));
            }
        }
        if let Some((i, cost)) = best2 {
            return Some((i, (2, cost), None));
        }
    }
    let mut best3: Option<(usize, f64)> = None;
    for (i, cand) in cands.iter().enumerate() {
        let mut ld = d0.clone();
        ld.runs = cand.clone();
        settle_edit(net, id, &mut ld, false);
        if net.new_dup_refused(id, &ld, false) {
            continue;
        }
        if let Some(inp) = CycleInput::of(net, id, &ld, false) {
            if let Some(p) = net.propose_cycle(&inp.runs(), &mut Candidates::default()) {
                if base_no_rev && net.runs_partway_reversals(&ld.runs, [&p.cycle.runs[0], &p.cycle.runs[1]], ld.balloon()) > 0 {
                    continue;
                }
                if best3.as_ref().is_none_or(|b| p.cycle.cost_s < b.1) {
                    best3 = Some((i, p.cycle.cost_s));
                }
            }
        }
    }
    best3.map(|(i, cost)| (i, (3, cost), None))
}

/// Whether run path `p` passes the station it ends at and comes back to it on the track it passed it on, turning back
/// beyond it with no crossover: a platform of the other way reached only by turning back past the station, which a
/// click never takes (a turnback through a crossover there comes back on another track).
fn turns_back_past_end(net: &Network, p: &[PathEntry]) -> bool {
    let Some((&last, before)) = p.split_last() else { return false };
    let end = net.path_nodes(last).1;
    let Some(pass) = before.iter().position(|&e| net.path_nodes(e).1 == end) else { return false };
    let back = &p[pass..];
    back.iter().all(|&e| path_key(e) == path_key(last)) && back.windows(2).any(|w| net.turns_back(w[0], w[1]))
}

/// `turns_back_past_end` for either run of line `id` routed as `d` (its return in `d.back`) that ends at a station new
/// to the line: an end it had is left to turn as it does.
pub(super) fn runs_turn_back_past_end(net: &Network, id: u32, d: &LineData) -> bool {
    let back = d.back.as_ref().map_or(&[][..], |b| b.path.as_slice());
    let old = net.line_data(id).map(|o| o.runs).unwrap_or_default();
    let fresh = |p: &[PathEntry]| p.last().is_some_and(|&e| !old.iter().flatten().any(|s| s.node == net.path_nodes(e).1));
    [d.path.as_slice(), back].into_iter().any(|p| fresh(p) && turns_back_past_end(net, p))
}

impl TrackApi {
    pub(super) fn refuse_reach(&mut self, id: u32, why: PlatReach) -> u32 {
        match why {
            PlatReach::Tram => self.refuse(Issue::TramTrack { line: id }),
            PlatReach::NoRoom(from, to) => self.refuse(Issue::NoRoomForCrossovers { line: id, from, to }),
            PlatReach::NoRoute | PlatReach::Ok => self.refuse(Issue::LinePath { line: id }),
        }
    }

    /// T-5416 §2.3: plan `Op::Line` for a removal against the current (possibly sketched) network.
    /// Routes each run stop to stop (`route_runs`), else its cheapest cycle (`route_cycle`); if unroutable or < 2 stops,
    /// leaves the line not running (`path = []`, `back = None`). Never refuses and never commits.
    pub(super) fn plan_removal_ops(&self, id: u32, mut d: LineData) -> Vec<Op> {
        let net = &self.w.net;
        if let Some(ld) = route_on_track(net, id, &d) {
            return vec![Op::Line { id, data: Some(ld) }];
        }
        d.path = vec![];
        d.back = None;
        d.sync_stops(net);
        vec![Op::Line { id, data: Some(d) }]
    }

    /// T-5416 §2: the single commit path for every rail stop edit.
    pub(super) fn commit_runs(
        &mut self,
        id: u32,
        runs: Runs,
        pre_ops: Vec<Op>,
        kind: EditKind,
        allow_dup: bool,
    ) -> Result<u32, PlatReach> {
        let Some(mut d) = self.w.net.line_data(id) else { return Err(PlatReach::NoRoute) };
        d.runs = runs;
        self.commit_line(id, d, pre_ops, kind, allow_dup)
    }

    /// `commit_runs` for line data `d` whose other kept settings (`only`) changed with its runs.
    pub(super) fn commit_line(&mut self, id: u32, d: LineData, pre_ops: Vec<Op>, kind: EditKind, allow_dup: bool) -> Result<u32, PlatReach> {
        self.commit_line_in(id, d, pre_ops, kind, allow_dup, false)
    }

    pub(super) fn commit_line_in(&mut self, id: u32, mut d: LineData, pre_ops: Vec<Op>, kind: EditKind, allow_dup: bool, keep_kind: bool) -> Result<u32, PlatReach> {
        if d.bus.is_some() || d.ferry.is_some() {
            return Err(PlatReach::NoRoute);
        }
        // `keep_kind` lets `turn_end`'s explicit kind reach the search.
        settle_edit(&self.w.net, id, &mut d, keep_kind);
        if kind == EditKind::Removal {
            let pre_inv = if pre_ops.is_empty() {
                None
            } else {
                self.w.sketch(Op::Batch(pre_ops.clone()), false).ok()
            };
            let ops = self.plan_removal_ops(id, d.clone());
            if let Some(inv) = pre_inv {
                self.w.unsketch(inv);
            }
            let d_routed = ops.iter().rev().find_map(|op| match op {
                Op::Line { data: Some(ld), .. } => Some(ld.clone()),
                _ => None,
            });
            if let Some(ld) = d_routed.filter(|ld| !ld.path.is_empty()) {
                let r = self.run_line_turnbacks_kind(id, ld, pre_ops.clone(), true, EditKind::Removal);
                if r == 0 {
                    return Ok(0);
                }
            }
            // Fallback: commit not-running line so removal never refuses.
            d.path = vec![];
            d.back = None;
            d.sync_stops(&self.w.net);
            let mut all = pre_ops;
            all.push(Op::Line { id, data: Some(d) });
            let op = if all.len() == 1 { all.pop().unwrap() } else { Op::Batch(all) };
            let _ = self.run(op);
            return Ok(0);
        }

        // A line at one station (a platform each way there at most) is a valid non-running state: it needs >= 2 stops
        // to route.
        let one_station = d.runs[0].first().is_none_or(|a| d.runs[1].iter().all(|s| s.node == a.node));
        if d.runs[0].len() < 2 && d.runs[1].len() < 2 && one_station {
            d.path = vec![];
            d.back = None;
            d.sync_stops(&self.w.net);
            let mut all = pre_ops;
            all.push(Op::Line { id, data: Some(d) });
            let op = if all.len() == 1 { all.pop().unwrap() } else { Op::Batch(all) };
            return Ok(self.run(op));
        }

        // EditKind::Add: cheapest cycle on existing track (`route_on_track`, falling back to per-run `route_runs`);
        // `run_line_turnbacks` lays turnbacks and lane changes, and the planner is asked on OneTrackStop / NoWayBack.
        let sketch_pre = |this: &mut Self| if pre_ops.is_empty() { Ok(None) } else { this.w.sketch(Op::Batch(pre_ops.clone()), false).map(Some) };
        let Ok(pre_inv) = sketch_pre(self) else { return Err(PlatReach::NoRoute) };
        let routed_existing = route_existing(&self.w.net, id, &d, allow_dup);
        if let Some(inv) = pre_inv {
            self.w.unsketch(inv);
        }
        let mut refused = None;
        if let Some(ld) = routed_existing {
            let r = self.with_detour_offer(id, |a| a.run_line_turnbacks_kind(id, ld, pre_ops.clone(), allow_dup, EditKind::Add));
            if r == 0 {
                return Ok(0);
            }
            if !self.issues.iter().any(|i| matches!(i, Issue::OneTrackStop { .. } | Issue::NoWayBack { .. })) {
                return Ok(r);
            }
            refused = Some(r);
        }

        // Needs crossovers: plan through `plan_crossovers_for_edit_inner` while `pre_ops` is sketched.
        let pre_inv = sketch_pre(self).ok().flatten();
        let edit = PendingLineEdit::Line { id, data: d, allow_dup };
        let (outcome, offer_opt) = self.plan_crossovers_for_edit_inner(edit);
        if let Some(inv) = pre_inv {
            self.w.unsketch(inv);
        }
        let res = match (outcome, offer_opt) {
            (PlacerOutcome::Offer, Some(mut offer)) => {
                offer.pre_ops = pre_ops.clone();
                self.crossover_offer = Some(offer);
                let code = self
                    .finish_placer(id, PlacerOutcome::Offer)
                    .unwrap_or_else(|| self.refuse(Issue::LinePath { line: id }));
                Ok(code)
            }
            (PlacerOutcome::NoRoom { from, to }, _) => Err(PlatReach::NoRoom(from, to)),
            _ => Err(PlatReach::NoRoute),
        };
        // the stop-to-stop edit's own refusal where the planner finds nothing either
        match (refused, res) {
            (Some(r), Err(PlatReach::NoRoute)) => Ok(r),
            (_, res) => res,
        }
    }

    /// T-5416 §2.2 / T-5475: a dry run of `platform_stop`.
    pub(crate) fn can_platform_stop(&mut self, id: u32, station: u32, side: u8, place: u32) -> PlatReach {
        let out = self.dry(false, |a| a.platform_stop(id, station, side as u32, place));
        if out.value == 0 || out.offer {
            PlatReach::Ok
        } else {
            out.issues.into_iter().next().map_or(PlatReach::NoRoute, reach_of)
        }
    }

    /// T-5416 §2.1: plan a click on `(station, side, place)` for line `id`, returning `(runs, pre_ops, EditKind)`.
    fn plan_click(&mut self, id: u32, station: u32, side: u8, place: u32) -> Result<(Runs, Vec<Op>, EditKind), PlatReach> {
        let Some(d) = self.w.net.line_data(id) else { return Err(PlatReach::NoRoute) };
        if d.bus.is_some() || d.ferry.is_some() || exact_closed(&d.runs[0]) {
            return Err(PlatReach::NoRoute);
        }
        if !self.w.net.node_ok(station) || self.w.net.platform_len(station) == 0 || self.w.net.is_port(station) {
            return Err(PlatReach::NoRoute);
        }
        let all_nodes: Vec<u32> = d.runs[0].iter().chain(&d.runs[1]).map(|s| s.node).collect();
        if self.train_kept_off(&all_nodes, station) {
            return Err(PlatReach::Tram);
        }
        let place_opt = (place < NO_PLACE as u32).then_some(place as u8);
        let first_place = (side < 2 && self.w.net.by_track(station))
            .then(|| {
                if d.exact {
                    exact_places_for_side(&self.w.net, station, side).first().copied()
                } else {
                    self.w.net.side_places(station, side).first().copied()
                }
            })
            .flatten();

        // 1. Off: if either run has a stop matching `(station, side, place)`, remove it (and shared terminus twin).
        let mut runs_off = d.runs.clone();
        let mut removed_any = false;
        let mut stood_for: Vec<u32> = vec![];
        for r in 0..2 {
            while let Some(idx) = runs_off[r].iter().position(|s| matches_plat(&self.w.net, s, station, side, place, first_place)) {
                let s = runs_off[r][idx];
                if s.serves != s.node {
                    stood_for.push(s.serves);
                }
                remove_at(&mut runs_off, r, idx);
                removed_any = true;
            }
        }
        if removed_any {
            // a stand-in left for the station taken off becomes a stop of its own (T-4749)
            for s in runs_off.iter_mut().flatten().filter(|s| s.serves == station && s.node != station) {
                s.serves = s.node;
            }
            // Taking one side's platform off a simple line, or a stand-in's, leaves a one-way stop the player set:
            // Pinned, so later edits (the writer would stand it in again) keep it one way (notes/T-5416.md §1.2).
            let one_way_left: Vec<u32> = if self.w.net.can_one_stop(station) { vec![station] } else { stood_for };
            if !d.exact && !crate::track::runs::exact_closed(&runs_off[0]) {
                for st in one_way_left {
                    let kept: Vec<(usize, usize)> = (0..2).filter_map(|r| runs_off[r].iter().position(|s| s.serves == st).map(|i| (r, i))).collect();
                    if let [(r, i)] = kept[..] {
                        if i > 0 && i + 1 < runs_off[r].len() {
                            let s = &mut runs_off[r][i];
                            (s.pin, s.place) = (crate::track::runs::Pin::Pinned, None);
                        }
                    }
                }
            }
            return Ok((runs_off, vec![], EditKind::Removal));
        }

        let pre_ops = if side < 2 && place_opt.is_some() {
            self.flex_way_ops_for(station, side, place_opt.unwrap())
        } else {
            vec![]
        };

        // 2. Move:
        // (a) if a run stops at `station` on another platform of the same `side`, move its `place` and pin it.
        if side < 2 && place_opt.is_some() {
            let m0 = d.runs[0].iter().position(|s| s.node == station && (s.side == side || s.side == ONLY));
            let m1 = d.runs[1].iter().position(|s| s.node == station && (s.side == side || s.side == ONLY));
            let chosen = match (m0, m1) {
                (Some(i0), Some(i1)) => {
                    if !d.runs[0][i0].is_pinned() {
                        Some((0, i0))
                    } else if !d.runs[1][i1].is_pinned() {
                        Some((1, i1))
                    } else {
                        Some((0, i0))
                    }
                }
                (Some(i0), None) => Some((0, i0)),
                (None, Some(i1)) => Some((1, i1)),
                (None, None) => None,
            };
            if let Some((r, idx)) = chosen {
                let mut moved = d.runs.clone();
                pin_with_twin(&mut moved, r, idx, side, place_opt, d.balloon());
                if let Some(runs) = d.exact.then(|| self.other_end_follows(id, &d, &moved, r, idx, &pre_ops)).flatten() {
                    return Ok((runs, pre_ops, EditKind::Add));
                }
                return Ok((moved, pre_ops, EditKind::Add));
            }
        }
        // (b) on a running exact line, clicking the opposite side of a shared terminus moves that terminus (and its twin) to `(side, place_opt)`.
        if d.exact && !d.path.is_empty() && side < 2 && !d.runs[0].is_empty() {
            let opp = 1 - side;
            let last0 = d.runs[0].len() - 1;
            let shared_start = if d.balloon() && exact_closed(&d.runs[0]) {
                d.runs[0][last0].same_plat(&d.runs[0][0])
            } else {
                d.runs[1].is_empty() || d.runs[1].last().is_some_and(|b| b.same_plat(&d.runs[0][0]))
            };
            if shared_start && d.runs[0][0].node == station && d.runs[0][0].side == opp {
                let mut moved = d.runs.clone();
                pin_with_twin(&mut moved, 0, 0, side, place_opt, d.balloon());
                return Ok((moved, pre_ops, EditKind::Add));
            }
            let shared_end = d.runs[1].is_empty() || d.runs[1].first().is_some_and(|b| b.same_plat(&d.runs[0][last0]));
            if shared_end && last0 > 0 && d.runs[0][last0].node == station && d.runs[0][last0].side == opp {
                let mut moved = d.runs.clone();
                pin_with_twin(&mut moved, 0, last0, side, place_opt, d.balloon());
                return Ok((moved, pre_ops, EditKind::Add));
            }
        }

        // 0-stop line: clicking the first platform sets the first stop directly (valid non-running state).
        if d.runs[0].is_empty() && d.runs[1].is_empty() {
            return Ok(([vec![RunStop::pinned(station, side, place_opt)], vec![]], pre_ops, EditKind::Add));
        }
        // 1-stop exact line: its station's other side is where run 1 comes back to it (still not running).
        let lone = d.runs[0].first().filter(|a| d.runs[0].len() == 1 && d.runs[1].is_empty() && a.node == station && a.side < 2);
        if d.exact && !d.one_way && side < 2 && lone.is_some_and(|a| a.side != side) {
            return Ok(([d.runs[0].clone(), vec![RunStop::pinned(station, side, place_opt)]], pre_ops, EditKind::Add));
        }

        // 3. Simple mode, a click on a station not on the line: autofill both runs at each insert, pin the run that stops
        // at `(station, side)` (both copies of a new end), and take the cheapest. A click on one side's platform of a
        // station between the ends adds that platform only: the other run passes it (T-4749).
        let on_line = d.runs[0].iter().chain(&d.runs[1]).any(|s| s.node == station || s.serves == station);
        // a leg's station is a platform of its own: no pick on the other leg (T-4749)
        let one_side = side < 2 || self.w.net.leg_stop(station);
        if !d.exact && !on_line {
            // the line's stations, run-1-only ones included (`sync_stops`)
            let order = &d.stops;
            let cx = crate::track::complexes::ComplexesOnce::new();
            // Keep the pass-through slot first, then fill to 4 nearest: unlike a plain stop click, the pass-through
            // may arrive the wrong way for the clicked platform.
            let mut orders: Vec<Vec<u32>> = super::lines::stopped_at(&self.w.net, id, &d, station).into_iter().collect();
            let rest: Vec<Vec<u32>> = super::route_search::slot_orders(order, station, d.balloon())
                .into_iter()
                .filter(|o| !orders.contains(o))
                .collect();
            orders.extend(super::route_search::shortlist(&self.w.net, rest, 4usize.saturating_sub(orders.len())));
            let bases: Vec<Runs> = orders
                .into_iter()
                .map(|next| crate::track::runs::autofill_in(&self.w.net, &d.runs, &next, d.one_way, None, &cx))
                .collect();
            let pinned = |base: &Runs| -> Vec<Runs> {
                (0..2)
                    .filter_map(|r| {
                        let idx = base[r].iter().position(|s| s.node == station)?;
                        let mut c = base.clone();
                        pin_with_twin(&mut c, r, idx, side, place_opt, d.balloon());
                        if one_side && end_twin(&c, r, idx, d.balloon()).is_none() {
                            c[1 - r].retain(|s| s.serves != station);
                        }
                        Some(c)
                    })
                    .collect()
            };
            // the cheapest insert served both ways is where the station goes (§2.1 step 5), pinned in the priced stop
            // order (`routed.stops` after `simple_split`); other inserts only where the clicked platform can't be
            // reached there
            let at = self.with_pre_ops(&pre_ops, |net, tb| {
                let mut memo = super::route_search::HopMemo::new();
                choose_runs(net, id, &d, &bases, false, tb, &mut memo).map(|(i, _, ld)| {
                    ld.map(|routed| crate::track::runs::autofill_in(net, &d.runs, &routed.stops, d.one_way, None, &cx))
                        .unwrap_or_else(|| bases[i].clone())
                })
            });
            if let Some(best) = at.and_then(|b| self.pick_best_runs(id, &d, pinned(&b), &pre_ops)) {
                return Ok((best, pre_ops, EditKind::Add));
            }
            if let Some(best) = self.pick_best_runs(id, &d, bases.iter().flat_map(pinned).collect(), &pre_ops) {
                return Ok((best, pre_ops, EditKind::Add));
            }
            return Err(PlatReach::NoRoute);
        }

        let new_stop = RunStop::pinned(station, side, place_opt);
        // 1-stop -> 2-stop two-way line: pair both runs `[A, B]` and `[B, A]` so the cycle can close.
        if d.runs[0].len() == 1 && d.runs[1].is_empty() && !d.one_way && d.runs[0][0].node != station {
            let a = d.runs[0][0];
            let pair_cands = vec![
                [vec![a, new_stop], vec![new_stop, a]],
                [vec![new_stop, a], vec![a, new_stop]],
            ];
            if let Some(best) = self.pick_best_runs(id, &d, pair_cands, &pre_ops) {
                return Ok((best, pre_ops, EditKind::Add));
            }
            return Err(PlatReach::NoRoute);
        }

        // 4. Add into ONE run (exact mode, or simple mode adding the opposite side to a one-way stop), shortlisted
        // per run to pass-through slots plus straight-line-nearest slots (E22).
        let no_adj = |run: &[RunStop], pos: usize| -> bool {
            (pos == 0 || run[pos - 1].node != station) && (pos == run.len() || run[pos].node != station)
        };
        let shortlist_run = |r: usize, path: &[PathEntry]| -> Vec<Runs> {
            let nodes: Vec<u32> = d.runs[r].iter().map(|s| s.node).collect();
            let pass = super::lines::passed_slots(&self.w.net, id, path, &nodes, station);
            let mut kept: Vec<usize> = vec![];
            let mut rest: Vec<(usize, Vec<u32>)> = vec![];
            for pos in 0..=d.runs[r].len() {
                if !no_adj(&d.runs[r], pos) {
                    continue;
                }
                if pass.contains(&pos) {
                    kept.push(pos);
                } else {
                    let mut order = nodes.clone();
                    order.insert(pos, station);
                    rest.push((pos, order));
                }
            }
            let surv = super::route_search::shortlist(
                &self.w.net,
                rest.iter().map(|(_, o)| o.clone()).collect(),
                4usize.saturating_sub(kept.len()),
            );
            for o in surv {
                if let Some((pos, _)) = rest.iter().find(|(_, ro)| ro == &o) {
                    kept.push(*pos);
                }
            }
            kept.into_iter()
                .map(|pos| {
                    let mut next = d.runs.clone();
                    next[r].insert(pos, new_stop);
                    next
                })
                .collect()
        };
        let mut cands = shortlist_run(0, &d.path);
        if !d.one_way {
            let back = self.w.net.back_path(id).unwrap_or_default();
            cands.extend(shortlist_run(1, &back));
            // Broken-line exception (§2.1 step 3): shared-terminus pair candidates stay outside the per-run shortlist.
            if d.path.is_empty() && !d.runs[1].is_empty() {
                if no_adj(&d.runs[0], 0) && no_adj(&d.runs[1], d.runs[1].len()) {
                    let mut r0 = d.runs[0].clone();
                    let mut r1 = d.runs[1].clone();
                    r0.insert(0, new_stop);
                    r1.push(new_stop);
                    cands.push([r0, r1]);
                }
                if no_adj(&d.runs[0], d.runs[0].len()) && no_adj(&d.runs[1], 0) {
                    let mut r0 = d.runs[0].clone();
                    let mut r1 = d.runs[1].clone();
                    r0.push(new_stop);
                    r1.insert(0, new_stop);
                    cands.push([r0, r1]);
                }
            }
        }
        // Terminus-extension candidates: when adding a new station past a shared terminus (`r0.last() == r1.first()` or
        // `r0.first() == r1.last()`), extend that terminus into `new_stop`. Per end, candidate 1 (keeping the former
        // terminus in both runs; E21 frees its departing copy) is tried first; candidates 2 and 3 (keeping the former
        // terminus in one run only) are included only when that end's candidate 1 does not price at all (design-2:90).
        let mut end_exts: Vec<(Runs, [Runs; 2])> = vec![];
        if !on_line && !d.one_way && !d.runs[0].is_empty() && !d.runs[1].is_empty() {
            if d.runs[0].last().zip(d.runs[1].first()).is_some_and(|(a, b)| a.node == b.node)
                && no_adj(&d.runs[0], d.runs[0].len())
                && (d.runs[1].len() < 2 || d.runs[1][1].node != station)
            {
                let mut kb = d.runs.clone();
                kb[0].push(new_stop);
                kb[1].insert(0, new_stop);
                let mut ow0 = d.runs.clone();
                ow0[0].push(new_stop);
                ow0[1][0] = new_stop;
                let mut ow1 = d.runs.clone();
                *ow1[0].last_mut().unwrap() = new_stop;
                ow1[1].insert(0, new_stop);
                end_exts.push((kb, [ow0, ow1]));
            }
            if d.runs[0].first().zip(d.runs[1].last()).is_some_and(|(a, b)| a.node == b.node)
                && no_adj(&d.runs[0], 0)
                && (d.runs[1].len() < 2 || d.runs[1][d.runs[1].len() - 2].node != station)
            {
                let mut kb = d.runs.clone();
                kb[0].insert(0, new_stop);
                kb[1].push(new_stop);
                let mut ow0 = d.runs.clone();
                ow0[0].insert(0, new_stop);
                *ow0[1].last_mut().unwrap() = new_stop;
                let mut ow1 = d.runs.clone();
                ow1[0][0] = new_stop;
                ow1[1].push(new_stop);
                end_exts.push((kb, [ow0, ow1]));
            }
        }
        // Filter out candidates that would accidentally close a two-way line into a loop (duplicate platforms are
        // refused in `choose_runs` via `new_dup_refused`).
        let had_r1 = !d.runs[1].is_empty();
        let not_closed = |ex: &Runs| !(had_r1 && exact_closed(&ex[0]));
        cands.retain(not_closed);

        let best = self.with_pre_ops(&pre_ops, |net, tb| {
            let mut memo = super::route_search::HopMemo::new();
            let mut all: Vec<Runs> = vec![];
            for (kb, ow) in end_exts {
                if not_closed(&kb) && choose_runs(net, id, &d, std::slice::from_ref(&kb), false, tb, &mut memo).is_some() {
                    all.push(kb);
                } else {
                    all.extend(ow.into_iter().filter(not_closed));
                }
            }
            all.extend(cands);
            choose_runs(net, id, &d, &all, false, tb, &mut memo).map(|(i, _, _)| all.swap_remove(i))
        });
        if let Some(best) = best {
            return Ok((best, pre_ops, EditKind::Add));
        }

        Err(PlatReach::NoRoute)
    }

    /// An open exact line's runs with its end `moved[r][idx]` moved, the other run's copy of it and both copies of the
    /// other end left Auto where the runs then stop, where the moved end alone leaves them no way on the track there is
    /// (with no crossover, each end's platforms hold the tracks the line runs on). None where the move routes as it is,
    /// or freeing those does not help.
    fn other_end_follows(&mut self, id: u32, d: &LineData, moved: &Runs, r: usize, idx: usize, pre_ops: &[Op]) -> Option<Runs> {
        if exact_closed(&moved[r]) {
            return None;
        }
        end_twin(moved, r, idx, false)?;
        let far = if idx == 0 { moved[r].len() - 1 } else { 0 };
        let with = |runs: &Runs| LineData { runs: runs.clone(), ..d.clone() };
        let pre_inv = if pre_ops.is_empty() { None } else { self.w.sketch(Op::Batch(pre_ops.to_vec()), false).ok() };
        let net = &self.w.net;
        let freed = route_on_track(net, id, &with(moved)).is_none().then(|| {
            let mut freed = moved.clone();
            for (rr, i) in std::iter::once((r, far)).chain(end_twin(moved, r, far, false)).chain(end_twin(moved, r, idx, false)) {
                freed[rr][i].pin = Pin::Auto;
            }
            route_on_track(net, id, &with(&freed)).map(|ld| ld.runs)
        });
        if let Some(inv) = pre_inv {
            self.w.unsketch(inv);
        }
        freed.flatten()
    }

    fn with_pre_ops<T>(&mut self, pre_ops: &[Op], f: impl FnOnce(&Network, bool) -> T) -> T {
        let pre_inv = if pre_ops.is_empty() {
            None
        } else {
            self.w.sketch(Op::Batch(pre_ops.to_vec()), false).ok()
        };
        let out = f(&self.w.net, self.turnbacks_enabled());
        if let Some(inv) = pre_inv {
            self.w.unsketch(inv);
        }
        out
    }

    /// Score candidate `Runs` on the one router (`choose_runs` + `beats_choice`), with `pre_ops` sketched.
    pub(super) fn pick_best_runs(&mut self, id: u32, d0: &LineData, mut cands: Vec<Runs>, pre_ops: &[Op]) -> Option<Runs> {
        if cands.is_empty() {
            return None;
        }
        let best = self.with_pre_ops(pre_ops, |net, tb| {
            let mut memo = super::route_search::HopMemo::new();
            choose_runs(net, id, d0, &cands, false, tb, &mut memo).map(|(i, _, _)| i)
        });
        best.map(|i| cands.swap_remove(i))
    }

    /// T-5140: compute track-way ops along `track_trace` when a click targets a flexible track at
    /// `(station, side, place)` whose current way lacks `side`.
    fn flex_way_ops_for(&mut self, station: u32, side: u8, place: u8) -> Vec<Op> {
        let net = &self.w.net;
        if !place_flexible(net, station, side, place) {
            return vec![];
        }
        let Some((edge, slot, want_bit)) = net.place_track(station, side, place) else { return vec![] };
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
        if let Ok(st_ops) = self.way_station_ops(&ops, &edges) {
            ops.extend(st_ops);
        }
        let conns = self.way_conns(&ops);
        ops.extend(conns);
        ops
    }
}

fn station_platforms(net: &Network, d: &LineData, plats: &[(u32, u8, u8)], s: u32, out: &mut Vec<f64>) {
    let n = d.stops.len();
    for &side in platform_sides_for(net, s, d.exact) {
        let Some(h) = heading(net, s, side) else { continue };
        let row = |on: bool, place: f64, across: f64| [s as f64, side as f64, h, if on { 1.0 } else { 0.0 }, place, across];
        if d.exact && side < 2 && net.by_track(s) {
            let places = exact_places_for_side(net, s, side);
            if places.is_empty() {
                continue;
            }
            let first = places.first().copied();
            for p in places {
                out.extend(row(has_plat(net, &d.runs, s, side, p as u32, first), p as f64, net.place_slot(s, p) as f64));
            }
            continue;
        }
        let on = if d.exact {
            has_plat(net, &d.runs, s, side, NO_PLACE as u32, None)
        } else {
            platform_on(d, s, side)
        };
        let places = if side < 2 { net.side_places(s, side) } else { vec![] };
        if places.len() < 2 {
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
        if end && !plats.iter().any(|x| x.0 == s && x.1 == side) {
            continue;
        }
        for p in places {
            out.extend(row(on && plats.contains(&(s, side, p)), p as f64, net.place_slot(s, p) as f64));
        }
    }
}
