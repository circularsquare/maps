//! T-5417 (notes/T-5417.md): single affected-line pass and unified edit-impact report.
//! Unrelated valid lines stay frozen; only edited, broken/mended, or manual-crossover-bridged lines are re-derived.

use super::*;
use crate::track::net::{path_key, with_part, CycleRuns, RunStop, StopRules, TurnCosts};
use crate::track::runs::{any_pinned, autofill, autofill_with_path, exact_closed, settle_auto, split_stale};
use crate::track::vias::HopVia;

/// Wire discriminant shared with `app/src/game/impact.ts`.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Impact { Broken = 1, Rerouted = 2, StopMoved = 3, LostStop = 4, LostVias = 5, NeedsCrossover = 6, Mended = 7, Bridged = 8 }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LineImpact { pub line: u32, pub kind: Impact, pub at: u32 }

/// `Kept`: a line that still runs, given only its routed return (`back_to_keep`) and its Auto stops afresh, never run 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Why { Edited, Broken, Bridged, Kept }

/// Pre-edit snapshot of live non-share rail lines (P is only known after pass 3).
pub(super) struct Frozen {
    pub(super) live: Vec<bool>,
    pub(super) broken: Vec<bool>,
    pub(super) stops: Vec<Vec<u32>>,
    pub(super) plats: Vec<Vec<(u32, u8, u8)>>,
    pub(super) picks: Vec<Vec<(u32, u32)>>,
    pub(super) vias: Vec<usize>,
    /// The return each valid line ran before the edit (`back_path` is worked out live, so after it it is the new one).
    pub(super) backs: Vec<Option<Vec<PathEntry>>>,
    /// What a line returning on the partner track ran before a crossover the player draws on its piece: its stored runs
    /// swap tracks at a terminus where no train can, so they price no turn (`f64::INFINITY`: no cycle closed).
    pub(super) cycle_s: Vec<(u32, f64)>,
}

impl Frozen {
    pub(super) fn capture(net: &Network, info: &OpInfo, manual_xo: bool) -> Self {
        let n = net.line_count();
        let (mut live, mut broken, mut stops, mut plats, mut picks, mut vias, mut backs) = (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n));
        for l in 0..n as u32 {
            let (ok, brk) = (is_rail_parent(net, l), net.line_broken.get(l as usize).copied().unwrap_or(false));
            live.push(ok);
            broken.push(brk);
            stops.push(if ok { net.line_stops(l).to_vec() } else { vec![] });
            plats.push(if ok && !brk { line_plats_snap(net, l) } else { vec![] });
            picks.push(if ok && !brk { net.line_picks(l).to_vec() } else { vec![] });
            vias.push(if ok { net.line_vias(l).len() } else { 0 });
            backs.push((ok && !brk).then(|| net.back_path(l).unwrap_or_default()));
        }
        let cycle_s = (0..n as u32)
            .filter(|&l| manual_xo && live[l as usize] && !broken[l as usize] && net.line_back[l as usize].is_none() && net.line_path(l).iter().any(|&p| info.hosts.contains(&path_edge(p))))
            .map(|l| (l, net.line_data(l).and_then(|d| OwnedCycle::of(net, l, &d)).and_then(|oc| net.route_cycle(&oc.as_runs(), None)).map_or(f64::INFINITY, |cy| cy.cost_s)))
            .collect();
        Self { live, broken, stops, plats, picks, vias, backs, cycle_s }
    }
}

fn is_rail_parent(net: &Network, l: u32) -> bool {
    net.line_ok(l) && !net.is_share(l) && !net.is_bus(l) && !net.is_ferry(l)
}

fn line_plats_snap(net: &Network, l: u32) -> Vec<(u32, u8, u8)> {
    let mut out: Vec<_> = net.line_runs(l).iter().flat_map(|r| r.iter())
        .filter_map(|s| s.place.filter(|_| s.side < 2 && net.side_places(s.node, s.side).len() >= 2).map(|pl| (s.node, s.side, pl)))
        .collect();
    out.sort_unstable();
    out.dedup();
    out
}

/// `lines`: the lines the player edits, not those an op only carries along with the track under them (`follows`).
/// `hosts`: the pieces it splits. `unkept`: carried lines whose kept return the op drops (`outer_plat_ops` moving a stop to
/// a passing platform), routed again as `Why::Kept` so the return follows the run's new places.
pub(super) struct OpInfo { pub(super) lines: Vec<u32>, pub(super) adds_track: bool, pub(super) track_or_station: bool, pub(super) new_edges: Vec<u32>, pub(super) hosts: Vec<u32>, pub(super) unkept: Vec<u32> }

/// `op` as it is about to apply to `net`.
pub(super) fn op_info(net: &Network, op: &Op) -> OpInfo {
    fn walk<'a>(net: &Network, op: &'a Op, info: &mut OpInfo, pieces: &mut Vec<u32>, at: &mut Vec<u32>, sets: &mut Vec<(u32, Option<&'a LineData>)>, backs: &mut Vec<(u32, bool)>) {
        match op {
            Op::Line { id, data } => sets.push((*id, data.as_ref())),
            Op::Back { id, back } => backs.push((*id, back.is_none())),
            Op::Edge { id, data } => {
                info.track_or_station = true;
                pieces.push(*id);
                if data.is_some() {
                    info.adds_track = true;
                    // (a piece there before, a crossover re-sent among others, is no new crossover)
                    if !net.edge_ok(*id) { info.new_edges.push(*id); }
                }
            }
            Op::DeleteEdge { id } => { info.track_or_station = true; pieces.push(*id); }
            Op::Station { node, .. } => { info.track_or_station = true; at.push(*node); }
            Op::Split { edge, new_edge, .. } => { info.track_or_station = true; info.new_edges.push(*new_edge); info.hosts.push(*edge); pieces.extend([*edge, *new_edge]); }
            Op::Conns { .. } => { info.track_or_station = true; info.adds_track = true; }
            Op::Batch(v) => v.iter().for_each(|o| walk(net, o, info, pieces, at, sets, backs)),
            _ => {}
        }
    }
    let mut info = OpInfo { lines: vec![], adds_track: false, track_or_station: false, new_edges: vec![], hosts: vec![], unkept: vec![] };
    let (mut pieces, mut at, mut sets, mut backs) = (vec![], vec![], vec![], vec![]);
    walk(net, op, &mut info, &mut pieces, &mut at, &mut sets, &mut backs);
    at.extend(pieces.iter().filter(|&&e| net.edge_ok(e)).flat_map(|&e| net.anchors_on(e)));
    let mut carried = vec![];
    for (l, d) in sets {
        if d.is_some_and(|d| follows(net, l, d, &pieces, &at)) { carried.push(l) } else { info.lines.push(l) }
    }
    // (a return set alone is the player's; one set with a carried line is carried too, as `clear_lines` cuts both)
    for (l, dropped) in backs {
        if !carried.contains(&l) { info.lines.push(l) } else if dropped { info.unkept.push(l) }
    }
    for v in [&mut info.lines, &mut info.new_edges, &mut info.unkept] { v.sort_unstable(); v.dedup(); }
    info
}

/// Whether `d` only carries live line `l` along with the track under it (`plats_renamed`, `ones_flipped`, `clear_lines`,
/// joins): its path changed only on `pieces` the op lays or removes, its stops' sides and platforms only at stations
/// the op sets or that stand on those pieces (`at`), so a platform the player picks is their edit.
fn follows(net: &Network, l: u32, d: &LineData, pieces: &[u32], at: &[u32]) -> bool {
    let Some(now) = net.line_ok(l).then(|| net.line_data(l)).flatten() else { return false };
    let kept = |p: &[PathEntry]| { let mut v: Vec<PathEntry> = p.iter().filter(|&&p| !pieces.contains(&path_edge(p))).map(|&p| with_part(p, 0)).collect(); v.dedup(); v };
    let bare = |x: &LineData| {
        let mut b = LineData { path: vec![], ..x.clone() };
        b.plats.iter_mut().filter(|p| at.contains(&p.0)).for_each(|p| (p.1, p.2) = (0, 0));
        b.ones.iter_mut().filter(|o| at.contains(&o.0)).for_each(|o| o.1 = 0);
        b.runs.iter_mut().flatten().filter(|s| at.contains(&s.node)).for_each(|s| (s.side, s.place) = (0, None));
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

struct OwnedCycle { runs: [Vec<u32>; 2], vias: [Vec<(usize, HopVia)>; 2], exact: [Vec<RunStop>; 2], one_way: bool, tram: bool, line: u32, turn_s: TurnCosts }

impl OwnedCycle {
    fn of(net: &Network, l: u32, d: &LineData) -> Option<Self> {
        let src = if d.runs[0].is_empty() && d.stops.len() >= 2 { autofill(net, &d.runs, &d.stops, d.one_way) } else { d.runs.clone() };
        if src[0].len() < 2 { return None; }
        let (is_loop, nodes) = (exact_closed(&src[0]), |r: &[RunStop]| r.iter().map(|s| s.node).collect::<Vec<u32>>());
        let (one_way, r0) = (d.one_way && is_loop, nodes(&src[0]));
        let (r1, ex1) = if one_way { (vec![], vec![]) } else if is_loop && src[1].is_empty() { (r0.iter().rev().copied().collect(), vec![]) } else if src[1].len() < 2 { return None; } else {
            let r1_n = nodes(&src[1]);
            if !is_loop && (r0.last() != r1_n.first() || r0.first() != r1_n.last()) { return None; }
            (r1_n, src[1].clone())
        };
        let runs = [r0, r1];
        let vias = [0, 1].map(|r| net.hop_vias(&runs[r], &d.vias, r as u8).iter().map(|v| (v.hop_idx as usize, v.hop_via())).collect());
        let tram = net.stops_tram(&runs[0]) || net.stops_tram(&runs[1]) || net.path_tram(&d.path);
        Some(Self { vias, exact: [src[0].clone(), ex1], one_way, tram, line: l, turn_s: TurnCosts { terminus_s: d.turnaround_s as f64, dwell_s: d.dwell_s as f64 }, runs })
    }
    fn as_runs(&self) -> CycleRuns<'_> {
        CycleRuns { runs: [&self.runs[0], &self.runs[1]], vias: [&self.vias[0], &self.vias[1]], one_way: self.one_way, tram: self.tram, line: Some(self.line), turn_s: self.turn_s, exact: [&self.exact[0], &self.exact[1]], fresh: &[] }
    }
}

/// Stop-to-stop fallback for `Why::Broken` when no closed physical cycle exists (e.g. `auto_crossovers = false`); None,
/// so the stored data stays, where the line would not run on what it finds either.
fn fallback_route(net: &Network, l: u32, d: &LineData) -> Option<(Vec<PathEntry>, Option<RoutedBack>)> {
    let (once, tram, pinned) = (net.line_runs_once(l), net.stops_tram(&d.stops), any_pinned(&d.runs));
    if !net.pinned_open(l) {
        return None;
    }
    let try_rules = |rules: StopRules| -> Option<(Vec<PathEntry>, Option<RoutedBack>)> {
        let fwd_ok = !d.path.is_empty() && d.path.iter().all(|&p| net.edge_ok(path_edge(p)) && net.dir_ok(p) && net.open_to(p, rules.line))
            && net.check_route(l, &d.stops, &d.path, once || net.runs_once(l, &d.stops, &d.path)).is_ok();
        let path = if fwd_ok { d.path.clone() } else if pinned && !d.runs[0].is_empty() {
            net.route_exact_hops(&d.runs[0], rules, tram, super::net::Arrived::None).ok()?
        } else { net.route_hops_t(&d.stops, rules, tram).ok()? };
        if path.is_empty() || net.check_route(l, &d.stops, &path, once || net.runs_once(l, &d.stops, &path)).is_err() { return None; }
        let back = if once || net.runs_once(l, &d.stops, &path) { None } else if pinned && !d.runs[1].is_empty() {
            Some(RoutedBack { stops: d.runs[1].iter().map(|s| s.node).collect(), path: net.route_exact_hops(&d.runs[1], rules.for_run(1), tram, super::net::Arrived::None).ok()? })
        } else { let (stops, path) = net.back_run_with(&d.stops, &path, rules, &d.picks)?; Some(RoutedBack { stops, path }) };
        let runs_once = once || net.runs_once(l, &d.stops, &path);
        net.check_route_back(l, &d.stops, &path, runs_once, back.as_ref(), rules, &d.picks).is_ok().then_some((path, back))
    };
    try_rules(d.rules(l)).or_else(|| (!pinned).then(|| try_rules(StopRules { plats: &[], ..d.rules(l) })).flatten())
}

impl TrackWorld {
    /// T-5417 §1: collect candidate pool `P` and affected set `A` after pass 3.
    pub(super) fn affected_lines(&self, info: &OpInfo, t: &super::net::Touch, der: &super::net::Derived, was: &Frozen, manual_xo: bool, allow_mend: bool) -> (Vec<(u32, Why)>, Vec<u32>) {
        let net = &self.net;
        let (mut edges, mut nodes): (Vec<u32>, Vec<u32>) = (t.edges.iter().chain(&der.edges).chain(&der.ways).copied().collect(), t.stations.iter().chain(&der.nodes).copied().collect());
        for v in [&mut edges, &mut nodes] { v.sort_unstable(); v.dedup(); }
        let (mut pool, has_dead) = (info.lines.clone(), edges.iter().any(|&e| !net.edge_ok(e)));
        for &e in edges.iter().filter(|&&e| net.edge_ok(e)) { pool.extend_from_slice(net.lines_on_edge(e)); }
        pool.extend(net.back_over(&edges));
        if has_dead || !nodes.is_empty() || (allow_mend && info.adds_track) {
            for l in (0..net.line_count() as u32).filter(|&l| is_rail_parent(net, l)) {
                let dead = has_dead && (net.line_path(l).iter().any(|&p| edges.binary_search(&path_edge(p)).is_ok()) || net.line_back[l as usize].as_ref().is_some_and(|b| b.path.iter().any(|&p| edges.binary_search(&path_edge(p)).is_ok())));
                let hit_n = !nodes.is_empty() && (net.line_stops(l).iter().any(|s| nodes.binary_search(s).is_ok()) || net.line_runs(l).iter().any(|r| r.iter().any(|s| nodes.binary_search(&s.node).is_ok())));
                if dead || hit_n || (allow_mend && info.adds_track && was.broken.get(l as usize).copied().unwrap_or(false)) { pool.push(l); }
            }
        }
        pool.retain(|&l| is_rail_parent(net, l));
        pool.sort_unstable();
        pool.dedup();
        let mut affected = vec![];
        for &l in &pool {
            let was_brk = was.broken.get(l as usize).copied().unwrap_or(false);
            if info.lines.binary_search(&l).is_ok() {
                affected.push((l, if info.track_or_station && !net.line_path(l).is_empty() && net.check_line(l).is_err() { Why::Broken } else { Why::Edited }));
            } else if was_brk {
                if allow_mend { affected.push((l, Why::Broken)); }
            } else {
                let partner_brk = net.line_back[l as usize].is_none() && !net.line_runs_once(l) && !net.line_path(l).is_empty()
                    && net.line_path(l).iter().any(|&p| net.partner_entry(p).map_or(true, |q| !net.dir_ok(q) || !net.open_to(q, net.line_rules(l).line)));
                let stale = !net.line_exact[l as usize] && !net.line_path(l).is_empty() && !net.exact_asymmetric(l)
                    && net.line_stops(l).iter().any(|&st| nodes.binary_search(&st).is_ok() && split_stale(net, net.line_runs(l), st));
                let unkept = info.unkept.binary_search(&l).is_ok() && net.line_back[l as usize].is_none();
                if net.check_line(l).is_err() { affected.push((l, Why::Broken)); } else if partner_brk || stale || unkept { affected.push((l, Why::Kept)); }
            }
        }
        if manual_xo {
            let pairs: Vec<_> = info.new_edges.iter().copied()
                .filter(|&s| net.edge_ok(s) && net.edge_tracks[s as usize] == 1 && net.crossover_host_chain(s).is_some())
                .filter_map(|s| Some((corridor_slots(net, net.linked_ends(s << 1, 0).first()?.0 >> 1, net.linked_ends(s << 1, 0).first()?.1), corridor_slots(net, net.linked_ends(s << 1 | 1, 0).first()?.0 >> 1, net.linked_ends(s << 1 | 1, 0).first()?.1))))
                .collect();
            if !pairs.is_empty() {
                for l in 0..net.line_count() as u32 {
                    if !is_rail_parent(net, l) || affected.iter().any(|x| x.0 == l) || was.broken.get(l as usize).copied().unwrap_or(false) || net.check_line(l).is_err() { continue; }
                    let back = net.back_path(l).unwrap_or_default();
                    let uses = |slots: &[(u32, u8)]| net.line_path(l).iter().chain(&back).any(|&p| slots.binary_search(&(path_edge(p), path_key(p))).is_ok());
                    if pairs.iter().any(|(x, y)| uses(x) && uses(y)) { affected.push((l, Why::Bridged)); pool.push(l); }
                }
                pool.sort_unstable();
                pool.dedup();
            }
        }
        (affected, pool)
    }

    /// T-5417 §2.1: re-derive only affected lines over existing edges and emit `Rerouted` / `Bridged` rows.
    pub(super) fn rederive_ops(&self, affected: &[(u32, Why)], was: &Frozen) -> (Vec<Op>, Vec<LineImpact>) {
        let (net, mut ops, mut rows) = (&self.net, vec![], vec![]);
        for &(l, why) in affected {
            if !is_rail_parent(net, l) { continue; }
            if why == Why::Edited && (net.line_path(l).is_empty() || net.check_line(l).is_err()) { continue; }
            let Some(mut d) = net.line_data(l) else { continue };
            // (the return it ran: kept, else its partner run back)
            let old_back = was.backs.get(l as usize).cloned().flatten().unwrap_or_else(|| net.back_path(l).unwrap_or_default());
            if matches!(why, Why::Edited | Why::Kept) {
                let old_runs = d.runs.clone();
                if why == Why::Kept && !d.exact && d.stops.iter().any(|&st| split_stale(net, &d.runs, st)) {
                    d.runs = autofill_with_path(net, &d.runs, &d.stops, d.one_way, Some(&d.path));
                }
                let back = net.line_back[l as usize].clone().or_else(|| net.back_to_keep(l));
                // (no kept return: it runs its partner run back on the path as it is now, not the one it ran before)
                let bp = back.as_ref().map_or_else(|| net.back_path(l).unwrap_or_default(), |b| b.path.clone());
                settle_auto(net, &mut d.runs, &[d.path.clone(), bp.clone()]);
                if d.runs != old_runs {
                    d.sync_views(net);
                    ops.push(Op::Line { id: l, data: Some(d) });
                    ops.push(Op::Back { id: l, back });
                } else if back != net.line_back[l as usize] {
                    ops.push(Op::Back { id: l, back });
                }
                if why == Why::Kept && bp != old_back { rows.push(LineImpact { line: l, kind: Impact::Rerouted, at: 0 }); }
                continue;
            }
            let (new_r0, new_back) = if let Some(cy) = OwnedCycle::of(net, l, &d).and_then(|oc| {
                let cr = oc.as_runs();
                let cy = net.route_cycle(&cr, None)?;
                let old_s = || was.cycle_s.iter().find(|x| x.0 == l).map(|x| x.1).or_else(|| net.cycle_cost(&cr, &[d.path.clone(), old_back.clone()]));
                if why == Why::Bridged && !old_s().is_some_and(|old_s| cy.cost_s + 1.0 <= old_s) { return None; }
                Some(cy)
            }) {
                let [r0, r1] = cy.runs;
                (r0, (!r1.is_empty()).then(|| RoutedBack { stops: d.routed_back_stops(net, l), path: r1 }))
            } else if why == Why::Broken { let Some(r) = fallback_route(net, l, &d) else { continue }; r } else { continue };
            let new_bp = new_back.as_ref().map(|b| b.path.clone()).unwrap_or_default();
            let path_changed = new_r0 != d.path || new_bp != old_back;
            if !d.exact && (d.runs[0].is_empty() || d.stops.iter().any(|&st| split_stale(net, &d.runs, st))) {
                d.runs = autofill_with_path(net, &d.runs, &d.stops, d.one_way, Some(&new_r0));
            }
            d.path = new_r0;
            settle_auto(net, &mut d.runs, &[d.path.clone(), new_bp]);
            d.sync_views(net);
            let back = new_back.map(|b| RoutedBack { stops: d.routed_back_stops(net, l), path: b.path });
            ops.push(Op::Line { id: l, data: Some(d) });
            ops.push(Op::Back { id: l, back });
            if why == Why::Bridged { rows.push(LineImpact { line: l, kind: Impact::Bridged, at: 0 }); }
            else if path_changed && !was.broken.get(l as usize).copied().unwrap_or(false) { rows.push(LineImpact { line: l, kind: Impact::Rerouted, at: 0 }); }
        }
        (ops, rows)
    }

    /// T-5417 §2.2: post-pass diff over `P ∪ A` for `LostStop`, `Broken`, `Mended`, `StopMoved`, `LostVias`.
    pub(super) fn diff_impact(&self, pool: &[u32], was: &Frozen, rows: &mut Vec<LineImpact>) {
        let net = &self.net;
        for &l in pool {
            let li = l as usize;
            if !was.live.get(li).copied().unwrap_or(false) || !is_rail_parent(net, l) { continue; }
            let now_stops = net.line_stops(l);
            for &st in &was.stops[li] { if !now_stops.contains(&st) { rows.push(LineImpact { line: l, kind: Impact::LostStop, at: st }); } }
            let (now_brk, was_brk) = (net.line_broken[li], was.broken[li]);
            if now_brk && !was_brk {
                rows.retain(|r| !(r.line == l && matches!(r.kind, Impact::Rerouted | Impact::Bridged)));
                rows.push(LineImpact { line: l, kind: Impact::Broken, at: 0 });
            } else if !now_brk && was_brk {
                rows.push(LineImpact { line: l, kind: Impact::Mended, at: 0 });
            } else if !now_brk && !was_brk && !rows.iter().any(|r| r.line == l && r.kind == Impact::Bridged) {
                let (now_plats, now_picks, mut seen) = (line_plats_snap(net, l), net.line_picks(l), vec![]);
                for &(st, _, _) in &was.plats[li] {
                    // (a side left with one platform has none other to move to: its places were only renumbered)
                    if now_stops.contains(&st) && !seen.contains(&st) && now_plats.iter().any(|x| x.0 == st) {
                        seen.push(st);
                        if !was.plats[li].iter().filter(|x| x.0 == st).eq(now_plats.iter().filter(|x| x.0 == st)) { rows.push(LineImpact { line: l, kind: Impact::StopMoved, at: st }); }
                    }
                }
                for &(st, old_pick) in &was.picks[li] {
                    if now_stops.contains(&st) && !seen.contains(&st) && now_picks.iter().find(|x| x.0 == st).map(|x| x.1) != Some(old_pick) {
                        seen.push(st);
                        rows.push(LineImpact { line: l, kind: Impact::StopMoved, at: st });
                    }
                }
            }
            if net.line_vias(l).len() < was.vias[li] { rows.push(LineImpact { line: l, kind: Impact::LostVias, at: (was.vias[li] - net.line_vias(l).len()) as u32 }); }
        }
    }
}

#[cfg(all(test, feature = "track-api"))]
#[path = "impact_tests.rs"]
mod tests;
