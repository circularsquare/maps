//! T-5417 (notes/T-5417.md): single affected-line pass and unified edit-impact report.
//! Unrelated valid lines stay frozen; only edited, broken/mended, or bridged (a drawn crossover, track laid again under them) lines are re-derived.

use super::*;
use crate::track::net::{path_key, with_part, CycleInput};
use crate::track::complexes::ComplexesOnce;
use crate::track::runs::{autofill_in, resplit, resplit_routed, seed_empty_lap1, settle_auto, PathHint, Runs};

/// Wire discriminant returned by `TrackApi::edit_impact` (`to_triples`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Impact { Broken = 1, Rerouted = 2, StopMoved = 3, LostStop = 4, LostVias = 5, Mended = 7, Bridged = 8 }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LineImpact { pub line: u32, pub kind: Impact, pub at: u32 }

/// `Kept`: a line that still runs, given only its return (`line_back`, or `back_run` for an open line with none) and its Auto stops afresh, never run 0.
/// `RingLap1`: a both-ways ring with no stored lap 1 after a track edit, routed by the writer to regain lap 1 when track allows (E13).
/// `Settle`: a valid untouched-route line whose stop station was edited, settled in place without emitting `Rerouted` or blocking `Bridged`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Why { Edited, Broken, Bridged, Kept, RingLap1, Settle }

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
            picks.push(if ok && !brk { crate::track::runs::picks_of(net.line_runs(l)) } else { vec![] });
            vias.push(if ok { net.line_vias(l).len() } else { 0 });
            backs.push((ok && !brk).then(|| net.back_path(l).unwrap_or_default()));
        }
        let cycle_s = (0..n as u32)
            .filter(|&l| manual_xo && live[l as usize] && !broken[l as usize] && net.line_back[l as usize].is_none() && net.line_path(l).iter().any(|&p| info.hosts.contains(&path_edge(p))))
            .map(|l| (l, net.line_data(l).and_then(|d| CycleInput::filled(net, l, &d)).and_then(|oc| net.route_cycle(&oc.runs())).map_or(f64::INFINITY, |cy| cy.cost_s)))
            .collect();
        Self { live, broken, stops, plats, picks, vias, backs, cycle_s }
    }

    /// T-5655: the platforms the lines stopped at, as named after the edit turned the stations of `turned` round
    /// (`turned_ops`), so a stop that stays on its track is not read as moved.
    pub(super) fn turn(&mut self, turned: &[super::ops::Turned]) {
        for p in &mut self.plats {
            p.iter_mut().for_each(|x| turned.iter().for_each(|t| _ = t.plat(x)));
            p.sort_unstable();
        }
    }

    /// T-5914: the platforms the lines stopped at, as named after `remaps` (e.g. a deleted home piece handing its
    /// station over), so a stop that stays on its track is not read as moved.
    pub(super) fn carry(&mut self, remaps: &[super::remap::TrackRemap]) {
        if remaps.is_empty() {
            return;
        }
        for p in &mut self.plats {
            for x in p.iter_mut() {
                for r in remaps {
                    if let Some((ns, np)) = r.stop_place(x.0, x.1, Some(x.2)) {
                        (x.1, x.2) = (ns, np.unwrap_or(u8::MAX));
                    }
                }
            }
            p.sort_unstable();
        }
    }
}

fn is_rail_parent(net: &Network, l: u32) -> bool {
    net.line_ok(l) && !net.is_bus(l) && !net.is_ferry(l)
}

/// Whether line `l`, run as `runs` on `paths`, routes again onto a track whose platforms its stops stand at: a stop
/// of it stands nowhere its path stops (I2). An exact line is the player's own route, left as it is (an old save's
/// kept off its path, T-5533, too: docs/track-rules.md puts the player's act above routes staying put).
fn reroutes_off_path(net: &Network, l: u32, runs: &Runs, paths: [&[PathEntry]; 2]) -> bool {
    !net.line_exact[l as usize] && net.invariant_line(l) && net.runs_off_path(runs, paths, net.line_balloon(l))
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
/// `laid`: the pieces there before that it grows, by a track or by joining a track end that had none (a passing loop
/// doubled and joined up), not those it only re-sends. `hosts`: the pieces it splits. `unkept`: carried lines whose kept return the op drops, routed again as `Why::Kept` so the return follows the run's new places.
#[derive(Clone)]
pub(super) struct OpInfo { pub(super) lines: Vec<u32>, pub(super) adds_track: bool, pub(super) track_or_station: bool, pub(super) new_edges: Vec<u32>, pub(super) laid: Vec<u32>, pub(super) hosts: Vec<u32>, pub(super) unkept: Vec<u32>, pub(super) pairs: Vec<u32> }

/// `op` as it is about to apply to `net`.
pub(super) fn op_info(net: &Network, op: &Op) -> OpInfo {
    fn walk<'a>(net: &Network, op: &'a Op, info: &mut OpInfo, pieces: &mut Vec<u32>, at: &mut Vec<u32>, sets: &mut Vec<(u32, Option<&'a LineData>)>) {
        match op {
            Op::Line { id, data } => sets.push((*id, data.as_ref())),
            Op::Edge { id, data } => {
                info.track_or_station = true;
                pieces.push(*id);
                if let Some(d) = data {
                    info.adds_track = true;
                    let had = net.edge_ok(*id).then(|| &net.edge_recs[*id as usize]);
                    if had.is_some_and(|h| d.tracks.n() > h.n() || h.recs().iter().zip(d.tracks.recs()).any(|(o, n)| (0..2).any(|w| o.end[w] == 0 && n.end[w] != 0))) {
                        info.laid.push(*id);
                    }
                    // (a piece there before, a crossover re-sent among others, is no new crossover)
                    if !net.edge_ok(*id) { info.new_edges.push(*id); }
                }
            }
            Op::DeleteEdge { id } => { info.track_or_station = true; pieces.push(*id); }
            Op::Station { node, .. } => { info.track_or_station = true; at.push(*node); }
            Op::Split { edge, new_edge, .. } => { info.track_or_station = true; info.new_edges.push(*new_edge); info.hosts.push(*edge); pieces.extend([*edge, *new_edge]); }
            Op::Conns { .. } => { info.track_or_station = true; info.adds_track = true; }
            Op::Link { pair, .. } | Op::Apart { pair, .. } => info.pairs.extend_from_slice(pair),
            Op::Batch(v) => v.iter().for_each(|o| walk(net, o, info, pieces, at, sets)),
            _ => {}
        }
    }
    let mut info = OpInfo { lines: vec![], adds_track: false, track_or_station: false, new_edges: vec![], laid: vec![], hosts: vec![], unkept: vec![], pairs: vec![] };
    let (mut pieces, mut at, mut sets) = (vec![], vec![], vec![]);
    walk(net, op, &mut info, &mut pieces, &mut at, &mut sets);
    at.extend(net.anchors_covering(&pieces));
    for (l, d) in sets {
        match d {
            Some(d) if follows(net, l, d, &pieces, &at) => {
                if net.line_back.get(l as usize).and_then(|b| b.as_ref()).is_some() && d.back.is_none() {
                    info.unkept.push(l);
                }
            }
            _ => info.lines.push(l),
        }
    }
    for v in [&mut info.lines, &mut info.new_edges, &mut info.laid, &mut info.unkept, &mut info.pairs] { v.sort_unstable(); v.dedup(); }
    info
}

/// Whether `d` only carries live line `l` along with the track under it (`plats_renamed`, `ones_flipped`, `clear_lines`,
/// joins): its path changed only on `pieces` the op lays or removes, its stops' sides and platforms only at stations
/// the op sets or that stand on those pieces (`at`), so a platform the player picks is their edit.
fn follows(net: &Network, l: u32, d: &LineData, pieces: &[u32], at: &[u32]) -> bool {
    if pieces.is_empty() && at.is_empty() { return false; }
    let Some(now) = net.line_ok(l).then(|| net.line_data(l)).flatten() else { return false };
    let kept = |p: &[PathEntry]| { let mut v: Vec<PathEntry> = p.iter().filter(|&&p| !pieces.contains(&path_edge(p))).map(|&p| with_part(p, 0)).collect(); v.dedup(); v };
    let bare = |x: &LineData| {
        let mut b = LineData { path: vec![], back: None, ..x.clone() };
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

impl TrackWorld {
    /// T-5417 §1: collect candidate pool `P` and affected set `A` after pass 3.
    pub(super) fn affected_lines(&self, info: &OpInfo, t: &super::net::Touch, der: &super::net::Derived, was: &Frozen, manual_xo: bool, allow_mend: bool, cx: &ComplexesOnce) -> (Vec<(u32, Why)>, Vec<u32>) {
        let net = &self.net;
        let (mut edges, mut nodes): (Vec<u32>, Vec<u32>) = (t.edges.iter().chain(&der.edges).chain(&der.ways).copied().collect(), t.stations.iter().chain(&der.nodes).chain(&info.pairs).copied().collect());
        for v in [&mut edges, &mut nodes] { v.sort_unstable(); v.dedup(); }
        let (mut pool, has_dead) = (info.lines.clone(), edges.iter().any(|&e| !net.edge_ok(e)));
        for &e in edges.iter().filter(|&&e| net.edge_ok(e)) { pool.extend_from_slice(net.lines_on_edge(e)); }
        pool.extend(net.back_over(&edges));
        if has_dead || !nodes.is_empty() || info.track_or_station {
            for l in (0..net.line_count() as u32).filter(|&l| is_rail_parent(net, l)) {
                let dead = has_dead && (net.line_path(l).iter().any(|&p| edges.binary_search(&path_edge(p)).is_ok()) || net.line_back[l as usize].as_ref().is_some_and(|b| b.path.iter().any(|&p| edges.binary_search(&path_edge(p)).is_ok())));
                let hit_n = !nodes.is_empty() && (net.line_stops(l).iter().any(|s| nodes.binary_search(s).is_ok()) || net.line_runs(l).iter().any(|r| r.iter().any(|s| nodes.binary_search(&s.node).is_ok())));
                let mend = allow_mend && info.adds_track && was.broken.get(l as usize).copied().unwrap_or(false);
                if dead || hit_n || mend || (info.track_or_station && net.ring_needs_lap1(l)) { pool.push(l); }
            }
        }
        pool.retain(|&l| is_rail_parent(net, l));
        pool.sort_unstable();
        pool.dedup();
        let mut affected = vec![];
        let mut settle_cands = vec![];
        for &l in &pool {
            let was_brk = was.broken.get(l as usize).copied().unwrap_or(false);
            if info.lines.binary_search(&l).is_ok() {
                affected.push((l, if info.track_or_station && !net.line_path(l).is_empty() && net.check_line(l).is_err() { Why::Broken } else { Why::Edited }));
            } else if was_brk {
                if allow_mend { affected.push((l, Why::Broken)); }
            } else {
                let touched_stop = net.line_stops(l).iter().any(|st| nodes.binary_search(st).is_ok())
                    || net.line_runs(l).iter().flatten().any(|s| s.node != s.serves && nodes.binary_search(&s.node).is_ok());
                let stale = touched_stop
                    && resplit(net, net.line_runs(l), net.line_exact[l as usize], net.line_stops(l), net.line_one_way[l as usize], Some(net.line_path(l)), cx).is_some();
                if stale {
                    affected.push((l, Why::Kept));
                } else if net.check_line(l).is_err() {
                    affected.push((l, Why::Broken));
                } else {
                    let unkept = info.unkept.binary_search(&l).is_ok() && net.line_back[l as usize].is_none();
                    if unkept || reroutes_off_path(net, l, net.line_runs(l), [net.line_path(l), &net.back_path(l).unwrap_or_default()]) {
                        affected.push((l, Why::Kept));
                    } else if info.track_or_station && net.ring_needs_lap1(l) {
                        affected.push((l, Why::RingLap1));
                    } else if touched_stop {
                        settle_cands.push(l);
                    }
                }
            }
        }
        // `Bridged`: a valid line the edit's track may shorten, either a crossover the player draws joining two tracks it
        // runs on, or a piece it runs on that the edit grows (`laid`: a drawn passing loop at its end station, whose Y it
        // may turn on); `rederive_ops` moves it only onto a cycle >= 1 s faster
        let pairs: Vec<_> = if !manual_xo { vec![] } else {
            info.new_edges.iter().copied()
                .filter(|&s| net.edge_ok(s) && net.edge_tracks[s as usize] == 1 && net.crossover_host_chain(s).is_some())
                .filter_map(|s| Some((corridor_slots(net, net.linked_ends(s << 1, 0).first()?.0 >> 1, net.linked_ends(s << 1, 0).first()?.1), corridor_slots(net, net.linked_ends(s << 1 | 1, 0).first()?.0 >> 1, net.linked_ends(s << 1 | 1, 0).first()?.1))))
                .collect()
        };
        if !pairs.is_empty() || !info.laid.is_empty() {
            for l in 0..net.line_count() as u32 {
                if !is_rail_parent(net, l) || affected.iter().any(|x| x.0 == l) || was.broken.get(l as usize).copied().unwrap_or(false) || net.check_line(l).is_err() { continue; }
                let back = net.back_path(l).unwrap_or_default();
                let uses = |slots: &[(u32, u8)]| net.line_path(l).iter().chain(&back).any(|&p| slots.binary_search(&(path_edge(p), path_key(p))).is_ok());
                let on_laid = net.line_path(l).iter().chain(&back).any(|&p| info.laid.binary_search(&path_edge(p)).is_ok());
                if on_laid || pairs.iter().any(|(x, y)| uses(x) && uses(y)) { affected.push((l, Why::Bridged)); pool.push(l); }
            }
            pool.sort_unstable();
            pool.dedup();
        }
        for l in settle_cands {
            if !affected.iter().any(|x| x.0 == l) {
                affected.push((l, Why::Settle));
            }
        }
        pool.extend(net.line_broken.iter().zip(&was.broken).enumerate().filter(|(_, (&now, &prev))| now && !prev).map(|(l, _)| l as u32));
        pool.sort_unstable();
        pool.dedup();
        (affected, pool)
    }

    /// T-5417 §2.1: re-derive only affected lines over existing edges and emit `Rerouted` / `Bridged` rows.
    pub(super) fn rederive_ops(&self, affected: &[(u32, Why)], was: &Frozen, track_or_station: bool, cx: &ComplexesOnce) -> (Vec<Op>, Vec<LineImpact>) {
        let (net, mut ops, mut rows) = (&self.net, vec![], vec![]);
        for &(l, why) in affected {
            if !is_rail_parent(net, l) { continue; }
            if why == Why::Edited && (net.line_path(l).is_empty() || net.check_line(l).is_err()) { continue; }
            debug_assert!(
                why != Why::Edited || net.line_runs_once(l) || net.line_back[l as usize].is_some(),
                "edited two-way rail line {l} has no stored return"
            );
            let Some(mut d) = net.line_data(l) else { continue };
            // (the return it ran: kept, else its partner run back)
            let old_back = was.backs.get(l as usize).cloned().flatten().unwrap_or_else(|| net.back_path(l).unwrap_or_default());
            let mut lap1_only = why == Why::RingLap1;
            let route_once = |ld: &LineData, lap1: bool| {
                CycleInput::filled(net, l, ld).and_then(|oc| {
                    let cr = oc.runs();
                    let cy = net.route_cycle(&cr)?;
                    let old_s = || was.cycle_s.iter().find(|x| x.0 == l).map(|x| x.1).or_else(|| net.cycle_cost(&cr, &[ld.path.clone(), old_back.clone()]));
                    if why == Why::Bridged && !old_s().is_some_and(|old_s| cy.cost_s + 1.0 <= old_s) { return None; }
                    if lap1 && cy.runs[1].is_empty() { return None; }
                    Some((cy.runs, ()))
                })
            };
            if matches!(why, Why::Kept | Why::RingLap1) {
                let bp = net.back_path(l).unwrap_or_default();
                if let Some((cand, runs, ())) = resplit_routed(net, l, &d, Some([&d.path, &bp]), cx, |ld| route_once(ld, lap1_only)) {
                    let path_changed = runs[0] != d.path || runs[1] != old_back;
                    d.runs = cand;
                    if d.runs[1].is_empty() && !runs[1].is_empty() {
                        seed_empty_lap1(net, &mut d, &runs[0], cx);
                    }
                    d.back = CycleInput::apply_runs(net, l, &mut d, runs);
                    if !(lap1_only && d.back.is_none()) {
                        ops.push(Op::Line { id: l, data: Some(d) });
                        if path_changed && !was.broken.get(l as usize).copied().unwrap_or(false) {
                            rows.push(LineImpact { line: l, kind: Impact::Rerouted, at: 0 });
                        }
                    }
                    continue;
                }
            }
            if matches!(why, Why::Edited | Why::Kept | Why::Settle) {
                let old_runs = d.runs.clone();
                let bp = net.back_path(l).unwrap_or_default();
                let balloon = d.balloon();
                settle_auto(net, &mut d.runs, &[d.path.clone(), bp.clone()], balloon, d.exact);
                // (a kept line still off its path once settled routes again below; these ops stand where that finds no
                // route, and its ops, coming later, win where it does)
                let off = why == Why::Kept && (reroutes_off_path(net, l, &d.runs, [&d.path, &bp]) || net.check_line(l).is_err());
                let ring_lap1 = track_or_station && net.ring_needs_lap1(l);
                if ring_lap1 && !off { lap1_only = true; }
                if d.runs != old_runs {
                    d.sync_stops(net);
                    ops.push(Op::Line { id: l, data: Some(d.clone()) });
                }
                if why == Why::Kept && bp != old_back { rows.push(LineImpact { line: l, kind: Impact::Rerouted, at: 0 }); }
                if !off && !ring_lap1 { continue; }
            }
            let Some((mut runs, ())) = route_once(&d, lap1_only) else {
                if why == Why::Bridged {
                    let old_runs = d.runs.clone();
                    let bp = net.back_path(l).unwrap_or_default();
                    let balloon = d.balloon();
                    settle_auto(net, &mut d.runs, &[d.path.clone(), bp], balloon, d.exact);
                    if d.runs != old_runs {
                        d.sync_stops(net);
                        ops.push(Op::Line { id: l, data: Some(d) });
                    }
                }
                continue;
            };
            if !d.exact && d.runs[0].is_empty() {
                d.runs = autofill_in(net, &d.runs, &d.stops, d.one_way, false, Some(PathHint::Run0(&runs[0])), cx);
            } else if let Some((cand, runs2, ())) = resplit_routed(net, l, &d, Some([&runs[0], &runs[1]]), cx, |ld| route_once(ld, lap1_only)) {
                d.runs = cand;
                runs = runs2;
            }
            let path_changed = runs[0] != d.path || runs[1] != old_back;
            if d.runs[1].is_empty() && !runs[1].is_empty() {
                seed_empty_lap1(net, &mut d, &runs[0], cx);
            }
            d.back = CycleInput::apply_runs(net, l, &mut d, runs);
            if lap1_only && d.back.is_none() { continue; }
            ops.push(Op::Line { id: l, data: Some(d) });
            if why == Why::Bridged { rows.push(LineImpact { line: l, kind: Impact::Bridged, at: 0 }); }
            else if path_changed && !was.broken.get(l as usize).copied().unwrap_or(false) { rows.push(LineImpact { line: l, kind: Impact::Rerouted, at: 0 }); }
        }
        // (a kept line routed again may note Rerouted twice)
        rows.dedup();
        (ops, rows)
    }

    /// T-5417 §2.2: post-pass diff over `P ∪ A` for `LostStop`, `Broken`, `Mended`, `StopMoved`, `LostVias`.
    pub(super) fn diff_impact(&self, pool: &[u32], was: &Frozen, rows: &mut Vec<LineImpact>) {
        let net = &self.net;
        for &l in pool {
            let li = l as usize;
            if !was.live.get(li).copied().unwrap_or(false) || !is_rail_parent(net, l) { continue; }
            let now_stops = net.line_stops(l);
            // (a line that loses a stop is rerouted by it: the lost stop says more)
            if was.stops[li].iter().any(|st| !now_stops.contains(st)) { rows.retain(|r| !(r.line == l && r.kind == Impact::Rerouted)); }
            for &st in &was.stops[li] { if !now_stops.contains(&st) { rows.push(LineImpact { line: l, kind: Impact::LostStop, at: st }); } }
            let (now_brk, was_brk) = (net.line_broken[li], was.broken[li]);
            if now_brk && !was_brk {
                rows.retain(|r| !(r.line == l && matches!(r.kind, Impact::Rerouted | Impact::Bridged)));
                rows.push(LineImpact { line: l, kind: Impact::Broken, at: 0 });
            } else if !now_brk && was_brk {
                rows.push(LineImpact { line: l, kind: Impact::Mended, at: 0 });
            } else if !now_brk && !was_brk && !rows.iter().any(|r| r.line == l && r.kind == Impact::Bridged) {
                let (now_plats, now_picks, mut seen) = (line_plats_snap(net, l), crate::track::runs::picks_of(net.line_runs(l)), vec![]);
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
