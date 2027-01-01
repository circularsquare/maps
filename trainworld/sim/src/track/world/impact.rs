//! T-5417 (notes/T-5417.md): single affected-line pass and unified edit-impact report.
//! Unrelated valid lines stay frozen; only edited, broken/mended, bridged (a drawn crossover, track laid again under them) lines, or lines given a shorter way for a detour are re-derived.

use super::*;
use std::collections::HashMap;
use crate::track::net::conns::NodeEnd;
use crate::track::net::detour::{detour_limit, join_box, HOP_EXTRA_M};
use crate::track::compile::{WAY_AB, WAY_BA};
use crate::track::net::{path_key, with_part, CycleInput, CycleRuns, RouteCost, RunStop, View};
use crate::track::tracks::{Join, TrackRec, Tracks};
use crate::track::complexes::ComplexesOnce;
use crate::track::runs::{autofill_in, exact_closed, resplit, resplit_routed, seed_empty_lap1, stops_moved, PathHint, Runs};

/// Wire discriminant returned by `TrackApi::edit_impact` (`to_triples`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Impact { Broken = 1, Rerouted = 2, StopMoved = 3, LostStop = 4, LostVias = 5, Mended = 7, Bridged = 8 }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LineImpact { pub line: u32, pub kind: Impact, pub at: u32 }

/// `Kept`: a line that still runs, given only its return and its Auto stops afresh, never run 0.
/// `Settle`: a valid untouched-route line whose stop station was edited, settled in place without emitting `Rerouted` or blocking `Bridged`.
/// `Shorter`: a line with a detour the edit's track is a shorter way for, with those hops as it ran them. It moves only
/// where one of them gets shorter, so a shorter way that lacks a crossover moves nothing else of the line.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum Why { Edited, Broken, Bridged, Shorter(Vec<RanHop>), Kept, Settle }

#[derive(Clone, Debug, PartialEq)]
pub(super) struct RanHop { run: usize, at: usize, from: u32, to: u32, m: f64 }

/// Whether `paths`, run by line `d`, whose cycle is `c`, make one of `hops` shorter, by over a metre: a split piece's
/// halves don't add up to it exactly.
fn shortens(net: &Network, d: &LineData, c: &CycleRuns, paths: [&[PathEntry]; 2], hops: &[RanHop]) -> bool {
    let mut any = false;
    net.line_hops(d, c, paths, |h| any |= hops.iter().any(|x| (x.run, x.at, x.from, x.to) == (h.run, h.at, h.from, h.to) && h.whole_m(net) < x.m - 1.0));
    any
}

/// Pre-edit snapshot of live non-share rail lines (P is only known after pass 3).
pub(super) struct Frozen {
    pub(super) live: Vec<bool>,
    pub(super) broken: Vec<bool>,
    pub(super) built: Vec<bool>,
    runs: Vec<Option<Runs>>,
    pub(super) vias: Vec<usize>,
    /// The return each valid line ran before the edit (`back_path` is worked out live, so after it it is the new one).
    pub(super) backs: Vec<Option<Vec<PathEntry>>>,
    /// Whether a planned line's pre-edit stored path took a `past` step (may become unmarked once a new crossover is drawn).
    pub(super) past: Vec<bool>,
    /// What a line returning on the partner track ran before a crossover the player draws on its piece: its stored runs
    /// swap tracks at a terminus where no train can, so they price no turn (`RouteCost::INF`: no cycle closed).
    pub(super) cycle_s: Vec<(u32, RouteCost)>,
    /// The way each piece of single track took by itself (`Network::edge_infer`), kept only where lines are looked at again
    /// for a shorter way (`lines_shortened`).
    pub(super) ways: Vec<u8>,
    /// The length of each piece.
    pub(super) lens: Vec<f64>,
}

// An Exact line's list can omit a station still served on the way back.
fn served_stations([out, back]: &Runs, stops: &[u32]) -> Vec<u32> {
    let mut stations = if out.is_empty() && back.is_empty() {
        stops.to_vec()
    } else {
        out.iter().chain(back).map(|s| s.serves).collect()
    };
    stations.sort_unstable();
    stations.dedup();
    stations
}

// Undo runs in batch order, so the last restoration of a line holds its pre-edit state.
pub(super) fn restored_lines<'a>(inv: &'a Op, lines: &mut HashMap<u32, Option<&'a LineData>>) {
    match inv {
        Op::RestoreLine { id, data } => { lines.insert(*id, data.as_ref()); }
        Op::Batch(ops) => ops.iter().for_each(|op| restored_lines(op, lines)),
        _ => {}
    }
}

impl Frozen {
    pub(super) fn capture(net: &Network, info: &OpInfo, drawn_xos: &[u32], was_built: impl Fn(u32) -> bool) -> Self {
        let n = net.line_count();
        let (mut live, mut broken, mut built, mut runs, mut vias, mut backs, mut past) = (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n));
        for l in 0..n as u32 {
            let (ok, brk) = (is_rail_parent(net, l), net.line_broken.get(l as usize).copied().unwrap_or(false));
            let is_built = ok && was_built(l);
            live.push(ok);
            broken.push(brk);
            built.push(is_built);
            runs.push(None);
            vias.push(if ok { net.circuit(l).all_vias().count() } else { 0 });
            let back = (ok && !brk).then(|| net.back_path(l).unwrap_or_default());
            past.push(ok && !brk && !is_built && back.as_deref().is_some_and(|bp| {
                let [r0, r1] = net.line_run_stops(l);
                net.paths_past([&r0, &r1], [net.line_path(l), bp], View::Planned)
            }));
            backs.push(back);
        }
        let cycle_s = (0..n as u32)
            .filter(|&l| !drawn_xos.is_empty() && live[l as usize] && !broken[l as usize] && net.line_back[l as usize].is_none() && net.line_path(l).iter().any(|&p| info.hosts.contains(&path_edge(p))))
            .map(|l| (l, net.line_data(l).and_then(|d| CycleInput::filled(net, l, &d, View::of_built(built[l as usize]))).and_then(|oc| net.cycle_rank(&oc.runs(), &net.route_cycle(&oc.runs())?.runs)).unwrap_or(RouteCost::INF)))
            .collect();
        let mut frozen = Self { live, broken, built, runs, vias, backs, past, cycle_s, ways: vec![], lens: net.edge_len.clone() };
        frozen.hold(net, &info.lines);
        frozen.hold(net, &info.station_lines);
        frozen
    }

    /// Track renames have now carried the stops along. Compare in those names unless the edit itself set the line.
    pub(super) fn hold(&mut self, net: &Network, pool: &[u32]) {
        for &l in pool {
            let i = l as usize;
            if self.live.get(i) == Some(&true) && !self.broken[i] && is_rail_parent(net, l) {
                self.runs[i].get_or_insert_with(|| net.line_runs(l).clone());
            }
        }
    }

    pub(super) fn follow_cuts(&mut self, net: &Network, cuts: &[TrackRemap]) {
        for c in cuts {
            if let (TrackRemap::Split { edge, new_edge, .. }, false) = (c, self.ways.is_empty()) {
                let way = self.ways.get(*edge as usize).copied().unwrap_or(0);
                if self.ways.len() <= *new_edge as usize { self.ways.resize(*new_edge as usize + 1, 0); }
                self.ways[*new_edge as usize] = way;
            }
        }
        let mut pieces: Vec<u32> = cuts.iter().filter_map(|c| match *c {
            TrackRemap::Split { edge, new_edge, .. } => Some([edge, new_edge]),
            _ => None,
        }).flatten().collect();
        if pieces.is_empty() { return; }
        pieces.sort_unstable();
        pieces.dedup();
        let mut lines = net.lines_over(&pieces);
        lines.sort_unstable();
        lines.dedup();
        for l in lines {
            if let Some(back) = self.backs.get_mut(l as usize).and_then(Option::as_mut) {
                for cut in cuts {
                    *back = cut.path(back);
                }
            }
        }
    }
}

/// The ways (`WAY_*`) of single track set to `way` (`TrackRec::way`), `infer` where it is not set.
fn single_ways(way: u8, infer: u8) -> u8 {
    match if way == 0 { infer } else { way } { 1 => WAY_AB, 2 => WAY_BA, _ => WAY_AB | WAY_BA }
}

/// Whether trains may do something on `d` that they couldn't on piece `from` of `net`, which it is laid over: another type,
/// a higher limit, one more track, way or constructed track, or a joint opened. A track may take over the ways of one gone.
/// Answered for a planned line and for a running one, which only constructed track opens something for.
fn opens(net: &Network, from: u32, d: &EdgeData) -> [bool; 2] {
    if !net.edge_ok(from) { return [true, d.built]; }
    let (i, old) = (from as usize, &net.edge_recs[from as usize]);
    // (a running line's ways above a planned line's)
    let ways = |t: &Tracks, built: bool| -> Vec<(u8, u8)> {
        let w = if t.n() == 1 { vec![single_ways(t.single_way(), net.edge_infer[i])] } else { t.run_ways(net.right_hand) };
        t.recs().iter().zip(w).map(|(r, w)| (r.key, if built && !r.planned { w << 2 | w } else { w })).collect()
    };
    let (was, now) = (ways(old, net.edge_built[i]), ways(&d.tracks, d.built));
    let gone = was.iter().filter(|o| !now.iter().any(|n| n.0 == o.0)).fold(0, |g, o| g | o.1);
    let kmh = |limit: u16| if limit == 0 { u16::MAX } else { limit };
    let retyped = |r: &TrackRec| old.slot_of(r.key).is_some() && d.tracks.kind_of(r.key, d.kind) != net.track_kind(from, r.key);
    let faster = d.kind != net.edge_kind[i] || d.tracks.recs().iter().any(retyped) || kmh(d.limit) > kmh(net.edge_limit[i]);
    let gained = now.iter().fold(0, |g, n| g | n.1 & !was.iter().find(|o| o.0 == n.0).map_or(gone, |o| o.1 | gone));
    let mut open = [faster || gained & 3 != 0, faster && d.built || gained >> 2 != 0];
    for (o, n) in old.recs().iter().flat_map(|o| d.tracks.recs().iter().filter(|n| n.key == o.key).map(move |n| (o, n))) {
        for (w, node) in [net.edge_a[i], net.edge_b[i]].into_iter().enumerate() {
            if node == [d.a, d.b][w] && (o.end[w] == 0 && n.end[w] != 0 || o.join[w] == Join::Loose && n.join[w] != Join::Loose) {
                // (joined to track that is still a blueprint, it opens with that track)
                let meets_built = || net.ports_at(node).ends().iter().any(|&c| c >> 1 != from && net.edge_built[(c >> 1) as usize]);
                open = [true, open[1] || d.built && !n.planned && meets_built()];
            }
        }
    }
    open
}

fn is_rail_parent(net: &Network, l: u32) -> bool {
    net.line_ok(l) && !net.is_bus(l) && !net.is_ferry(l)
}

/// Whether line `l`, run as `runs` on `paths`, routes again onto a track whose platforms its stops stand at: a stop
/// of it stands nowhere its path stops (I2). An exact line is the player's own route, left as it is (an old save's
/// kept off its path, T-5533, too: docs/track-rules.md puts the player's act above routes staying put).
fn reroutes_off_path(net: &Network, l: u32, runs: &Runs, paths: [&[PathEntry]; 2]) -> bool {
    !net.line_exact[l as usize] && net.invariant_line(l) && net.runs_off_path(runs, paths)
}

/// `lines`: the lines the player edits, not those an op only carries along with the track under them (`follows`).
/// `laid`: the pieces there before that it grows, by a track or by joining a track end that had none (a passing loop
/// doubled and joined up), not those it only re-sends. `built_up`: the pieces there before that it gives more constructed
/// tracks. `opened`: the pieces it lets the trains of planned lines, and of running ones, do more on
/// (`opens`), or joins at a node. `hosts`: the pieces it splits. `unkept`: carried lines whose kept return the op drops, routed again as `Why::Kept` so the return follows the run's new places.
/// `no_route`: the lines not searched for again in this edit (`apply_rerouted_except`).
#[derive(Clone, Default)]
pub(super) struct OpInfo {
    station_lines: Vec<u32>,
    pub(super) lines: Vec<u32>,
    pub(super) adds_track: bool,
    pub(super) track_or_station: bool,
    pub(super) laid: Vec<u32>,
    pub(super) built_up: Vec<u32>,
    opened: [Vec<u32>; 2],
    pub(super) widened: Vec<u32>,
    pub(super) hosts: Vec<u32>,
    pub(super) unkept: Vec<u32>,
    pub(super) pairs: Vec<u32>,
    pub(super) no_route: Vec<u32>,
}

impl OpInfo {
    /// The splits made after the op's own, which `op_info` has followed.
    pub(super) fn follow_cuts(&mut self, cuts: &[TrackRemap]) {
        for cut in cuts {
            if let TrackRemap::Split { edge, new_edge, .. } = *cut { self.split(edge, new_edge); }
        }
        for v in [&mut self.widened, &mut self.laid, &mut self.built_up].into_iter().chain(&mut self.opened) { v.sort_unstable(); v.dedup(); }
    }

    fn split(&mut self, edge: u32, new_edge: u32) {
        for v in [&mut self.widened, &mut self.laid, &mut self.built_up].into_iter().chain(&mut self.opened) {
            if v.contains(&edge) { v.push(new_edge); }
        }
    }
}

/// `op` as it is about to apply to `net`.
pub(super) fn op_info(net: &Network, op: &Op) -> OpInfo {
    fn walk<'a>(net: &Network, op: &'a Op, info: &mut OpInfo, pieces: &mut Vec<u32>, at: &mut Vec<u32>, sets: &mut Vec<(u32, Option<&'a LineData>)>, halves: &mut Vec<(u32, u32)>) {
        // The piece there before the op that `e` was cut from, itself where the op cut it from none.
        let whole = |e: u32| halves.iter().find(|h| h.0 == e).map_or(e, |h| h.1);
        match op {
            Op::Line { id, data } | Op::RestoreLine { id, data } | Op::CarryLine { id, data } => sets.push((*id, data.as_ref())),
            Op::Edge { id, data } => {
                info.track_or_station = true;
                pieces.push(*id);
                if let Some(d) = data {
                    info.adds_track = true;
                    let from = whole(*id);
                    let had = net.edge_ok(from).then(|| &net.edge_recs[from as usize]);
                    if d.tracks.n() >= 2 && had.is_some_and(|h| h.n() == 1) {
                        info.widened.push(*id);
                    }
                    // (a half's end at the cut is new, not joined up)
                    if had.is_some_and(|h| d.tracks.n() > h.n() || from == *id && h.recs().iter().zip(d.tracks.recs()).any(|(o, n)| (0..2).any(|w| o.end[w] == 0 && n.end[w] != 0))) {
                        info.laid.push(*id);
                    }
                    for (v, open) in info.opened.iter_mut().zip(opens(net, from, d)) {
                        if open { v.push(*id); }
                    }
                    if had.is_some() && d.built && d.tracks.recs().iter().filter(|r| !r.planned).count() > net.built_tracks(from) as usize {
                        info.built_up.push(*id);
                    }
                }
            }
            Op::DeleteEdge { id } => { info.track_or_station = true; pieces.push(*id); }
            Op::Station { node, .. } => { info.track_or_station = true; at.push(*node); }
            Op::Split { edge, new_edge, .. } => {
                halves.push((*new_edge, whole(*edge)));
                info.split(*edge, *new_edge);
                info.track_or_station = true;
                info.hosts.push(*edge);
                pieces.extend([*edge, *new_edge]);
            }
            Op::Conns { node, conns } => {
                info.track_or_station = true;
                info.adds_track = true;
                // (an end that is new belongs to track laid, or to a cut, which opens nothing)
                let added: Vec<_> = conns.iter().filter(|&&(a, b)| !net.conns_at(*node).contains(&(a.min(b), a.max(b)))).collect();
                if !added.is_empty() {
                    let ends = net.node_ends(*node);
                    let end = |id: u32| ends.iter().find(|x| x.at.id == id);
                    let built = |x: &NodeEnd| net.edge_built[x.edge as usize] && !net.edge_recs[x.edge as usize].recs()[x.slot].planned;
                    for (a, b) in added.iter().filter_map(|&&(a, b)| Some((end(a)?, end(b)?))) {
                        info.opened[0].extend([a.edge, b.edge]);
                        if built(a) && built(b) { info.opened[1].extend([a.edge, b.edge]); }
                    }
                }
            }
            Op::Link { pair, .. } | Op::Apart { pair, .. } => info.pairs.extend_from_slice(pair),
            Op::Batch(v) => v.iter().for_each(|o| walk(net, o, info, pieces, at, sets, halves)),
            _ => {}
        }
    }
    let mut info = OpInfo::default();
    let (mut pieces, mut at, mut sets) = (vec![], vec![], vec![]);
    walk(net, op, &mut info, &mut pieces, &mut at, &mut sets, &mut vec![]);
    at.extend(net.anchors_covering(&pieces));
    for (l, d) in sets {
        match d {
            Some(d) if follows(net, l, d, &pieces, &at) => {
                // A station-only edit can move a stop without changing its route. Only a track edit can rename it.
                if pieces.is_empty() { info.station_lines.push(l); }
                if net.line_back.get(l as usize).and_then(|b| b.as_ref()).is_some() && d.back.is_none() {
                    info.unkept.push(l);
                }
            }
            _ => info.lines.push(l),
        }
    }
    for v in [&mut info.lines, &mut info.laid, &mut info.built_up, &mut info.widened, &mut info.unkept, &mut info.pairs] { v.sort_unstable(); v.dedup(); }
    info
}

/// Whether `d` only carries live line `l` along with the track under it (remaps, joins): its path changed only on `pieces` the op lays or removes, its stops' sides and platforms only at stations
/// the op sets or that stand on those pieces (`at`), so a platform the player picks is their edit, and its waypoints moved only along those pieces.
fn follows(net: &Network, l: u32, d: &LineData, pieces: &[u32], at: &[u32]) -> bool {
    if pieces.is_empty() && at.is_empty() { return false; }
    let Some(now) = net.line_ok(l).then(|| net.line_data(l)).flatten() else { return false };
    let kept = |p: &[PathEntry]| { let mut v: Vec<PathEntry> = p.iter().filter(|&&p| !pieces.contains(&path_edge(p))).map(|&p| with_part(p, 0)).collect(); v.dedup(); v };
    let bare = |x: &LineData| {
        let mut b = LineData { path: vec![], back: None, ..x.clone() };
        b.circuit.each_stop(|s| if at.contains(&s.node) { s.put(s.node, 0, None) });
        b.circuit.each_spot(|v| if pieces.contains(&v.piece) { v.s = 0.0 });
        b
    };
    kept(&now.path) == kept(&d.path) && bare(&now) == bare(d)
}

pub fn to_triples(rows: &[LineImpact]) -> Vec<f64> {
    rows.iter().flat_map(|r| [r.line as f64, r.kind as u8 as f64, r.at as f64]).collect()
}

fn corridor_slots(net: &Network, e: u32, slot: usize) -> Vec<(u32, u8)> {
    let mut out = vec![];
    if !net.edge_ok(e) { return out; }
    let Some(k0) = net.edge_recs[e as usize].recs().get(slot).map(|r| r.key) else { return out };
    out.push((e, k0));
    for w in 0..2 {
        let (mut seen, mut cur) = (vec![e], slot);
        for (ne, _, map) in net.corridor_walk(e, w, &mut seen) {
            let Some(&ns) = map.get(cur) else { break };
            let Some(rec) = net.edge_recs[ne as usize].recs().get(ns) else { break };
            cur = ns;
            out.push((ne, rec.key));
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

impl TrackWorld {
    /// T-5417 §1: collect candidate pool `P` and affected set `A` after pass 3.
    pub(super) fn affected_lines(&self, info: &OpInfo, t: &super::net::Touch, der: &super::net::Derived, was: &Frozen, drawn_xos: &[u32], allow_mend: bool, cx: &ComplexesOnce) -> (Vec<(u32, Why)>, Vec<u32>) {
        let net = &self.net;
        let fresh = &der.checked;
        let (mut edges, mut nodes): (Vec<u32>, Vec<u32>) = (t.edges.iter().chain(&der.edges).chain(&der.ways).copied().collect(), t.stations.iter().chain(&der.nodes).chain(&info.pairs).copied().collect());
        for v in [&mut edges, &mut nodes] { v.sort_unstable(); v.dedup(); }
        let mut pool = net.lines_over(&edges);
        pool.extend_from_slice(&info.lines);
        let has_dead = edges.iter().any(|&e| !net.edge_ok(e));
        let can_mend = allow_mend && info.adds_track;
        if has_dead || !nodes.is_empty() || can_mend {
            // A failed search can only see track joined to its stops.
            let part = std::cell::LazyCell::new(|| {
                let ends = edges.iter().filter(|&&e| net.edge_ok(e)).flat_map(|&e| [net.edge_a[e as usize], net.edge_b[e as usize]]);
                net.track_part(nodes.iter().copied().chain(ends))
            });
            for l in (0..net.line_count() as u32).filter(|&l| is_rail_parent(net, l)) {
                // Reads stored paths before `gone_ops` clears dead entries.
                let dead = has_dead && net.line_path(l).iter().any(|&p| edges.binary_search(&path_edge(p)).is_ok());
                let hit_n = !nodes.is_empty() && (net.line_stops(l).iter().any(|s| nodes.binary_search(s).is_ok()) || net.line_runs(l).iter().any(|r| r.iter().any(|s| nodes.binary_search(&s.node).is_ok())));
                let mend = can_mend && was.broken.get(l as usize) == Some(&true) && net.stops_in_part(l, &part);
                if dead || hit_n || mend { pool.push(l); }
            }
        }
        pool.retain(|&l| is_rail_parent(net, l));
        pool.sort_unstable();
        pool.dedup();
        #[cfg(test)]
        if can_mend {
            crate::track::scans::without_counting(|| {
                for (i, &broken) in was.broken.iter().enumerate() {
                    let l = i as u32;
                    if broken && is_rail_parent(net, l) && pool.binary_search(&l).is_err() {
                        let view = View::of_built(was.built.get(l as usize).copied().unwrap_or(false));
                        let route = net.line_data(l).and_then(|d| CycleInput::filled(net, l, &d, view)).and_then(|input| net.route_cycle(&input.runs()));
                        assert!(route.is_none(), "skipped a repairable line {l}");
                    }
                }
            });
        }
        let mut affected = vec![];
        let mut settle_cands = vec![];
        for &l in &pool {
            let was_brk = was.broken.get(l as usize).copied().unwrap_or(false);
            if info.lines.binary_search(&l).is_ok() {
                affected.push((l, if info.track_or_station && (was_brk || !net.line_path(l).is_empty()) && net.line_issue_in(l, fresh).is_some() { Why::Broken } else { Why::Edited }));
            } else if was_brk {
                if allow_mend { affected.push((l, Why::Broken)); }
            } else {
                let touched_stop = net.line_stops(l).iter().any(|st| nodes.binary_search(st).is_ok())
                    || net.line_runs(l).iter().flatten().any(|s| s.node != s.serves && nodes.binary_search(&s.node).is_ok());
                let stale = touched_stop && {
                    let bp = net.back_path(l).unwrap_or_default();
                    let view = View::of_built(was.built.get(l as usize).copied().unwrap_or(false)).with_pick(net.line_pick[l as usize]);
                    resplit(net, net.line_runs(l), net.line_exact[l as usize], net.line_stops(l), net.line_one_way[l as usize], Some([net.line_path(l), &bp]), view, cx).is_some()
                };
                if stale {
                    affected.push((l, Why::Kept));
                } else if net.line_issue_in(l, fresh).is_some() {
                    affected.push((l, Why::Broken));
                } else {
                    let unkept = info.unkept.binary_search(&l).is_ok() && net.line_back[l as usize].is_none();
                    if unkept || reroutes_off_path(net, l, net.line_runs(l), [net.line_path(l), &net.back_path(l).unwrap_or_default()]) {
                        affected.push((l, Why::Kept));
                    } else if touched_stop {
                        settle_cands.push(l);
                    }
                }
            }
        }
        // `Bridged`: a valid line the edit's track may shorten, either a crossover the player drew joining two tracks it
        // runs on, or a piece it runs on that the edit grows (a passing loop at its end station, whose Y it may turn on).
        // It is asked once, when the track becomes usable for it: a planned line when it is drawn, a running line when it
        // is constructed. `rederive_ops` moves it only onto a cycle >= 1 s faster
        let pairs: Vec<_> = drawn_xos.iter().copied()
            .filter(|&s| net.edge_ok(s) && net.edge_tracks[s as usize] == 1 && net.crossover(s).is_some())
            .filter_map(|s| Some((net.edge_built[s as usize], corridor_slots(net, net.linked_ends(s << 1, 0).first()?.0 >> 1, net.linked_ends(s << 1, 0).first()?.1), corridor_slots(net, net.linked_ends(s << 1 | 1, 0).first()?.0 >> 1, net.linked_ends(s << 1 | 1, 0).first()?.1))))
            .collect();
        if !pairs.is_empty() || !info.laid.is_empty() || !info.built_up.is_empty() {
            let mut pieces = [&info.laid[..], &info.built_up].concat();
            pieces.extend(pairs.iter().flat_map(|(_, a, b)| a.iter().chain(b)).map(|&(e, _)| e));
            pieces.sort_unstable();
            pieces.dedup();
            let mut candidates = net.lines_over(&pieces);
            candidates.sort_unstable();
            candidates.dedup();
            for l in candidates {
                if !is_rail_parent(net, l) || affected.iter().any(|x| x.0 == l) || was.broken.get(l as usize).copied().unwrap_or(false) || net.line_issue_in(l, fresh).is_some() { continue; }
                let back = net.back_path(l).unwrap_or_default();
                let uses = |slots: &[(u32, u8)]| net.line_path(l).iter().chain(&back).any(|&p| slots.binary_search(&(path_edge(p), path_key(p))).is_ok());
                let was_built = was.built.get(l as usize).copied().unwrap_or(false);
                let grown = if was_built { &info.built_up } else { &info.laid };
                let on_grown = net.line_path(l).iter().chain(&back).any(|&p| grown.binary_search(&path_edge(p)).is_ok());
                if on_grown || pairs.iter().any(|(built, x, y)| *built == was_built && uses(x) && uses(y)) { affected.push((l, Why::Bridged)); pool.push(l); }
            }
        }
        for l in settle_cands {
            if !affected.iter().any(|x| x.0 == l) {
                affected.push((l, Why::Settle));
            }
        }
        if allow_mend {
            // (0 is both ways: single track that takes another way than the one it had gains a direction)
            let turned = der.ways.iter().copied().filter(|&e| net.edge_ok(e) && net.oneway_of(e) == 0 && was.ways.get(e as usize).is_some_and(|&w| w != 0 && w != net.edge_infer[e as usize]));
            let opened = info.opened.each_ref().map(|v| v.iter().copied().chain(turned.clone()).filter(|&e| net.edge_ok(e)).collect());
            let shorter = self.lines_shortened(opened, was, fresh, |l| info.no_route.contains(&l) || affected.iter().any(|x| x.0 == l && x.1 != Why::Settle));
            pool.extend(shorter.iter().map(|x| x.0));
            affected.extend(shorter);
        }
        pool.extend(net.line_broken.iter().zip(&was.broken).enumerate().filter(|(_, (&now, &prev))| now && !prev).map(|(l, _)| l as u32));
        pool.sort_unstable();
        pool.dedup();
        (affected, pool)
    }

    /// Each line not in `skip` with a detour whose shorter way passes a place the edit opened, on the track
    /// `rederive_ops` routes it on: one of the pieces `opened` for its kind (planned, running), or for a crossover or a merge those at its ends, since the shorter way
    /// is measured whichever tracks connect. A running line asks only about constructed pieces.
    fn lines_shortened(&self, opened: [Vec<u32>; 2], was: &Frozen, fresh: &[u32], skip: impl Fn(u32) -> bool) -> Vec<(u32, Why)> {
        let net = &self.net;
        if opened.iter().all(Vec::is_empty) { return vec![]; }
        let places = |opened: &[u32], usable: &dyn Fn(u32) -> bool| {
            let mut at: Vec<u32> = opened.iter().copied().filter(|&e| usable(e)).collect();
            let hosts: Vec<u32> = at.iter().filter(|&&e| net.edge_recs[e as usize].is_crossover() || net.host_run(e).is_some())
                .flat_map(|&e| [net.edge_a[e as usize], net.edge_b[e as usize]])
                .flat_map(|n| net.ports_at(n).ends().iter().map(|&c| c >> 1).collect::<Vec<_>>())
                .filter(|&e| usable(e)).collect();
            at.extend(hosts);
            at.sort_unstable();
            at.dedup();
            let at: Vec<(u32, [f64; 4])> = at.into_iter().filter_map(|e| Some((e, net.edge_box(e)?))).collect();
            let round = at.iter().map(|x| x.1).reduce(join_box);
            (at, round)
        };
        let (built, live) = (places(&opened[1], &|e| net.built_tracks(e) > 0), places(&opened[0], &|_| true));
        let mut out = vec![];
        for l in 0..net.line_count() as u32 {
            let was_built = was.built.get(l as usize).copied().unwrap_or(false);
            let (pieces, round) = if was_built { &built } else { &live };
            let Some(round) = *round else { continue };
            if !is_rail_parent(net, l) || was.broken.get(l as usize).copied().unwrap_or(false) || net.line_runs_once(l) || skip(l) { continue; }
            let in_reach = |from: u32, to: u32, straight: f64, m: f64| {
                let limit = detour_limit(m);
                straight < limit && net.past_box_m(from, round, to) < limit && pieces.iter().any(|x| net.past_box_m(from, x.1, to) < limit)
            };
            // A hop is no longer than its run minus the straight lines between the run's other stops, which rules out most
            // lines before their stops are looked up on their paths. The partner tracks' return is as long as run 0, so with
            // the same stops it has the same hops.
            let [away, home] = net.line_runs(l);
            let stored = net.line_back[l as usize].as_ref().map_or(&[][..], |b| &b.path);
            let same = stored.is_empty() && (home.is_empty() || away.iter().map(|s| s.node).eq(home.iter().rev().map(|s| s.node)));
            let far = |stops: &[RunStop], path: &[PathEntry]| {
                let straight = |w: &[RunStop]| net.passage_m(w[0].node, w[1].node);
                let spare = path.iter().map(|&p| net.entry_len(p)).sum::<f64>() - stops.windows(2).map(straight).sum::<f64>();
                spare > HOP_EXTRA_M && stops.windows(2).any(|w| in_reach(w[0].node, w[1].node, straight(w), spare + straight(w)))
            };
            if !(far(away, net.line_path(l)) || !same && far(if home.is_empty() { away } else { home }, if stored.is_empty() { net.line_path(l) } else { stored })) || net.line_issue_in(l, fresh).is_some() { continue; }
            let (Some(d), back) = (net.line_data(l), net.back_path(l).unwrap_or_default()) else { continue };
            let mut hops = vec![];
            let real_m = |h: &crate::track::net::detour::Hop| Some(h.whole_m(net)).filter(|&m| in_reach(h.from, h.to, net.passage_m(h.from, h.to), m));
            net.each_detour(l, &d, [&d.path, &back], View::of_built(was_built).with_pick(d.pick), real_m, |h, m, _, short| {
                if short.iter().any(|&p| pieces.binary_search_by_key(&path_edge(p), |x| x.0).is_ok()) {
                    hops.push(RanHop { run: h.run, at: h.at, from: h.from, to: h.to, m });
                }
            });
            if !hops.is_empty() { out.push((l, Why::Shorter(hops))); }
        }
        out
    }

    /// T-5417 §2.1: re-derive only affected lines over existing edges and emit `Rerouted` / `Bridged` rows.
    pub(super) fn rederive_ops(&self, affected: &[(u32, Why)], was: &Frozen, cx: &ComplexesOnce, fresh: &[u32], no_route: &[u32]) -> (Vec<Op>, Vec<LineImpact>) {
        let (net, mut ops, mut rows) = (&self.net, vec![], vec![]);
        for (l, why) in affected {
            let l = *l;
            if !is_rail_parent(net, l) { continue; }
            if *why == Why::Edited && (net.line_path(l).is_empty() || net.line_issue_in(l, fresh).is_some()) { continue; }
            debug_assert!(
                *why != Why::Edited || net.line_runs_once(l) || net.line_back[l as usize].is_some(),
                "edited two-way rail line {l} has no stored return"
            );
            let Some(mut d) = net.line_data(l) else { continue };
            // Both laps are routed for the stops they get, so a missing one gets its stops first.
            if exact_closed(&d.circuit.runs()[0]) && !d.one_way && d.circuit.runs()[1].is_empty() {
                let path = if net.gone_entry([&d.path, &[]]).is_none() { d.path.clone() } else { vec![] };
                d.circuit.update_runs(net, |runs| seed_empty_lap1(net, runs, &path));
                if d.circuit.runs()[1].is_empty() { continue; }
            }
            // (the return it ran: kept, else its partner run back)
            let old_back = was.backs.get(l as usize).cloned().flatten().unwrap_or_else(|| net.back_path(l).unwrap_or_default());
            let was_built = was.built.get(l as usize).copied().unwrap_or(false);
            let view = View::of_built(was_built);
            let route_once = |ld: &LineData| {
                if no_route.contains(&l) { return None; }
                CycleInput::filled(net, l, ld, view).and_then(|oc| {
                    let cr = oc.runs();
                    let cy = net.route_cycle(&cr)?;
                    let was_past = was.past.get(l as usize).copied().unwrap_or(false);
                    let old_s = || {
                        was.cycle_s.iter().find(|x| x.0 == l).map(|x| x.1).or_else(|| {
                            // (the return it runs if it stays, moved with its path onto tracks laid again and round
                            // stations placed; `old_back` is the one from before that)
                            let paths = [ld.path.clone(), net.back_path(l).unwrap_or_default()];
                            net.cycle_rank(&cr, &paths).map(|c| RouteCost::new(c.past || was_past, c.secs))
                        })
                    };
                    // (plain seconds on both sides: the search's own cost holds its platform leans too)
                    if matches!(why, Why::Bridged | Why::Shorter(_)) && !old_s().zip(net.cycle_rank(&cr, &cy.runs)).is_some_and(|(old_s, new_s)| new_s.better_than(old_s, 1.0)) { return None; }
                    if matches!(why, Why::Shorter(hops) if !shortens(net, ld, &cr, [&cy.runs[0], &cy.runs[1]], hops)) { return None; }
                    Some((cy.runs, ()))
                })
            };
            if *why == Why::Kept {
                let bp = net.back_path(l).unwrap_or_default();
                if let Some((cand, runs, ())) = resplit_routed(net, l, &d, Some([&d.path, &bp]), view, cx, route_once) {
                    let path_changed = runs[0] != d.path || runs[1] != old_back;
                    d.circuit.set_runs(net, cand);
                    d.back = CycleInput::apply_runs(net, &mut d, runs);
                    ops.push(Op::Line { id: l, data: Some(d) });
                    if path_changed && !was.broken.get(l as usize).copied().unwrap_or(false) {
                        rows.push(LineImpact { line: l, kind: Impact::Rerouted, at: 0 });
                    }
                    continue;
                }
            }
            if matches!(why, Why::Edited | Why::Kept | Why::Settle) {
                let old_runs = d.circuit.runs().clone();
                let bp = net.back_path(l).unwrap_or_default();
                let balloon = d.balloon();
                d.circuit.settle_auto(net, &[d.path.clone(), bp.clone()], balloon, d.exact);
                // (a kept line still off its path once settled routes again below; these ops stand where that finds no
                // route, and its ops, coming later, win where it does)
                let off = *why == Why::Kept && (reroutes_off_path(net, l, d.circuit.runs(), [&d.path, &bp]) || net.line_issue_in(l, fresh).is_some());
                if *d.circuit.runs() != old_runs {
                    d.sync_stops(net);
                    ops.push(Op::Line { id: l, data: Some(d.clone()) });
                }
                if *why == Why::Kept && bp != old_back { rows.push(LineImpact { line: l, kind: Impact::Rerouted, at: 0 }); }
                if !off { continue; }
            }
            d.circuit.update_runs(net, |runs| crate::track::runs::move_unserved_one_way(net, runs, &d.stops, d.exact, None));
            let Some((mut runs, ())) = route_once(&d) else {
                if *why == Why::Bridged {
                    let old_runs = d.circuit.runs().clone();
                    let bp = net.back_path(l).unwrap_or_default();
                    let balloon = d.balloon();
                    d.circuit.settle_auto(net, &[d.path.clone(), bp], balloon, d.exact);
                    if *d.circuit.runs() != old_runs {
                        d.sync_stops(net);
                        ops.push(Op::Line { id: l, data: Some(d) });
                    }
                }
                continue;
            };
            if !d.exact && d.circuit.runs()[0].is_empty() {
                d.circuit.set_runs(net, autofill_in(net, d.circuit.runs(), &d.stops, d.one_way, PathHint::Run0(&runs[0], (!runs[1].is_empty()).then_some(&runs[1])), cx));
            } else if let Some((cand, runs2, ())) = resplit_routed(net, l, &d, Some([&runs[0], &runs[1]]), view, cx, route_once) {
                d.circuit.set_runs(net, cand);
                runs = runs2;
            }
            let path_changed = runs[0] != d.path || runs[1] != old_back;
            d.back = CycleInput::apply_runs(net, &mut d, runs);
            ops.push(Op::Line { id: l, data: Some(d) });
            if matches!(why, Why::Bridged | Why::Shorter(_)) { rows.push(LineImpact { line: l, kind: Impact::Bridged, at: 0 }); }
            else if path_changed && !was.broken.get(l as usize).copied().unwrap_or(false) { rows.push(LineImpact { line: l, kind: Impact::Rerouted, at: 0 }); }
        }
        // (a kept line routed again may note Rerouted twice)
        rows.dedup();
        (ops, rows)
    }

    /// T-5417 §2.2: post-pass diff over `P ∪ A` for `LostStop`, `Broken`, `Mended`, `StopMoved`, `LostVias`.
    pub(super) fn diff_impact(&self, pool: &[u32], was: &Frozen, inv: &Op, rows: &mut Vec<LineImpact>) {
        let net = &self.net;
        let mut originals = HashMap::new();
        if !pool.is_empty() { restored_lines(inv, &mut originals); }
        for &l in pool {
            let li = l as usize;
            if !was.live.get(li).copied().unwrap_or(false) || !is_rail_parent(net, l) { continue; }
            if let Some(Some(old)) = originals.get(&l) {
                let before = served_stations(old.circuit.runs(), &old.stops);
                let now = served_stations(net.line_runs(l), net.line_stops(l));
                let mut lost = before.into_iter().filter(|st| now.binary_search(st).is_err()).peekable();
                // (a line that loses a stop is rerouted by it: the lost stop says more)
                if lost.peek().is_some() { rows.retain(|r| !(r.line == l && r.kind == Impact::Rerouted)); }
                rows.extend(lost.map(|at| LineImpact { line: l, kind: Impact::LostStop, at }));
            }
            let (now_brk, was_brk) = (net.line_broken[li], was.broken[li]);
            if now_brk && !was_brk {
                rows.retain(|r| !(r.line == l && matches!(r.kind, Impact::Rerouted | Impact::Bridged)));
                rows.push(LineImpact { line: l, kind: Impact::Broken, at: 0 });
            } else if !now_brk && was_brk {
                rows.push(LineImpact { line: l, kind: Impact::Mended, at: 0 });
            } else if !now_brk && !was_brk && !rows.iter().any(|r| r.line == l && r.kind == Impact::Bridged) {
                if let Some(before) = &was.runs[li] {
                    for at in stops_moved(before, net.line_runs(l)) {
                        if net.line_stops(l).contains(&at) { rows.push(LineImpact { line: l, kind: Impact::StopMoved, at }); }
                    }
                }
            }
            let vias = net.circuit(l).all_vias().count();
            if vias < was.vias[li] { rows.push(LineImpact { line: l, kind: Impact::LostVias, at: (was.vias[li] - vias) as u32 }); }
        }
    }
}

#[cfg(test)]
impl Network {
    pub(in crate::track) fn frozen_past(&self) -> Vec<bool> {
        Frozen::capture(self, &OpInfo::default(), &[], |l| self.line_constructed(l)).past
    }
}

#[cfg(test)]
#[path = "impact_tests.rs"]
mod tests;
