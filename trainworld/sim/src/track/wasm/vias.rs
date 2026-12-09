//! T-4929: a rail line's waypoints (`track/vias.rs`): the shift click on a track while its stops are edited, the click
//! on one that takes it out, and where the map draws them.

use super::*;
use crate::track::net::CycleInput;
use crate::track::vias::{Via, MAX_HOP_VIAS};

#[wasm_bindgen]
impl TrackApi {
    /// T-4929: a waypoint on the track in `slot` of piece `edge` (0 for its one track), `at` its share of the way along
    /// the piece from end a, added to rail line `id`: in the hop, and among that hop's waypoints, where the line's full
    /// out+back route costs least (`order_cost`); its stops stay as they are. One undoable edit, free. 0 done; refused
    /// for a bus, ferry or hidden twin line, a place that is no number, a track not there, a hop holding `MAX_HOP_VIAS`
    /// already, and where no route passes it.
    pub fn add_line_via(&mut self, id: u32, edge: u32, slot: u32, at: f64) -> u32 {
        self.put_line_via(id, None, None, edge, slot, at)
    }

    /// T-5175: `add_line_via` pinned to exact hop `after` of run `run` (0 forward, 1 return), as Exact Stops "Add
    /// waypoint after stop N" uses. When `from` and `to` are non-negative, verifies hop `after` still connects
    /// `(from, to)` and re-finds the nearest matching hop if an earlier queued stop edit shifted indices (or refuses
    /// if that hop no longer exists).
    pub fn add_line_via_at(&mut self, id: u32, edge: u32, slot: u32, at: f64, run: u32, after: u32, from: i32, to: i32) -> u32 {
        if run > 1 {
            return self.refuse(Issue::LinePath { line: id });
        }
        let expected = (from >= 0 && to >= 0).then(|| (from as u32, to as u32));
        self.put_line_via(id, None, Some((run as u8, after, expected)), edge, slot, at)
    }

    /// T-4984: move line `id`'s waypoint `k` to track `slot` of piece `edge` at share `at`, as one undoable edit;
    /// refused with the old waypoint left as it was if no route passes the new track.
    pub fn move_line_via(&mut self, id: u32, k: u32, edge: u32, slot: u32, at: f64) -> u32 {
        self.put_line_via(id, Some(k), None, edge, slot, at)
    }

    fn put_line_via(&mut self, id: u32, replace: Option<u32>, after: Option<(u8, u32, Option<(u32, u32)>)>, edge: u32, slot: u32, at: f64) -> u32 {
        if !at.is_finite() {
            return self.refuse(Issue::LinePath { line: id });
        }
        let found = {
            let net = &self.w.net;
            let d = net.line_data(id);
            let rail = d.as_ref().is_some_and(|d| d.bus.is_none() && d.ferry.is_none() && d.stops.len() >= 2);
            let key = net.edge_ok(edge).then(|| net.edge_recs[edge as usize].recs().get(slot as usize).map(|r| r.key)).flatten();
            match (d, key) {
                (None, _) => Err((Issue::NoSuchLine { line: id }, None)),
                (Some(_), _) if !rail => Err((Issue::LinePath { line: id }, None)),
                (_, None) => Err((Issue::NoSuchEdge { edge }, None)),
                (Some(mut d), Some(key)) => {
                    let mut prefer = None;
                    if let Some(k) = replace {
                        if k as usize >= d.vias.len() {
                            return self.refuse(Issue::LinePath { line: id });
                        }
                        let old = d.vias.remove(k as usize);
                        prefer = Some((old.run, old.hop_idx));
                    }
                    // (on the save's decimetre grid, so a load gives back the waypoint placed)
                    let len = net.edge_len[edge as usize];
                    let s = ((at.clamp(0.0, 1.0) * len * 10.0).round().min((len * 10.0).floor()) / 10.0) as f32;
                    let v = Via { piece: edge, key, s, hop: (0, 0), hop_idx: 0, run: 0 };
                    match via_slot(net, id, &d, v, after, prefer) {
                        Some((vias, runs, placed)) => Ok((d, vias, runs, placed)),
                        None => {
                            let relaxed = via_slot_relaxed(net, id, &d, v, after, prefer).map(|(vias, placed)| {
                                let mut cand = d;
                                cand.vias = vias;
                                (cand, placed)
                            });
                            Err((Issue::LinePath { line: id }, relaxed))
                        }
                    }
                }
            }
        };
        match found {
            Ok((mut d, vias, runs, placed)) => {
                let via_xy = self.w.net.via_xy(&placed);
                let prev_matches = self.count_matching_vias(id, replace, placed.key, via_xy);
                let tb_before = self.placed_turnbacks.clone();
                d.vias = vias;
                d.back = CycleInput::apply_runs(&self.w.net, id, &mut d, runs);
                let d_backup = d.clone();
                let r = self.run_line_turnbacks(id, d);
                if r == 0 {
                    return self.verify_via_placed(id, placed.key, via_xy, prev_matches, tb_before);
                }
                if self.issues.iter().any(|i| matches!(i, Issue::OneTrackStop { .. } | Issue::NoWayBack { .. })) {
                    let outcome = self.plan_crossovers_for_edit(crossovers::PendingLineEdit::Via { id, data: d_backup, via: placed, xy: via_xy });
                    if let Some(code) = self.finish_placer(id, outcome) {
                        return if code == 0 {
                            self.verify_via_placed(id, placed.key, via_xy, prev_matches, tb_before)
                        } else {
                            code
                        };
                    }
                }
                r
            }
            Err((issue, relaxed)) => {
                if let Some((cand, via)) = relaxed {
                    let via_xy = self.w.net.via_xy(&via);
                    let prev_matches = self.count_matching_vias(id, replace, via.key, via_xy);
                    let tb_before = self.placed_turnbacks.clone();
                    let outcome = self.plan_crossovers_for_edit(crossovers::PendingLineEdit::Via { id, data: cand, via, xy: via_xy });
                    if let Some(code) = self.finish_placer(id, outcome) {
                        return if code == 0 {
                            self.verify_via_placed(id, via.key, via_xy, prev_matches, tb_before)
                        } else {
                            code
                        };
                    }
                }
                self.refuse(issue)
            }
        }
    }

    /// T-5203: count waypoints on line `id` (excluding `skip`, if moving one) matching track `key` within 2 m of `xy`.
    fn count_matching_vias(&self, id: u32, skip: Option<u32>, key: u8, xy: (f64, f64)) -> usize {
        let net = &self.w.net;
        net.line_vias(id)
            .iter()
            .enumerate()
            .filter(|&(i, v)| {
                skip != Some(i as u32)
                    && v.key == key
                    && {
                        let p = net.via_xy(v);
                        (p.0 - xy.0).hypot(p.1 - xy.1) < 2.0
                    }
            })
            .count()
    }

    /// T-5203: verify the newly placed/moved waypoint survived `run_line_turnbacks` and `vias_now`; if it was stripped,
    /// roll back the edit and refuse so the caller gets an issue instead of a silent drop.
    fn verify_via_placed(
        &mut self,
        id: u32,
        key: u8,
        xy: (f64, f64),
        prev_matches: usize,
        tb_before: std::collections::HashMap<(u32, u32), crossovers::TurnbackRecord>,
    ) -> u32 {
        if self.count_matching_vias(id, None, key, xy) > prev_matches {
            return 0;
        }
        let _ = self.step(false);
        self.w.clear_redo();
        self.placed_turnbacks = tb_before;
        self.crossover_offer = None;
        self.refuse(Issue::LinePath { line: id })
    }

    /// T-4929: line `id`'s waypoint `k` (its place in `line_vias`) taken out, and the line routed again through its
    /// stops and the waypoints left (where that finds no route its path stays). One undoable edit.
    pub fn drop_line_via(&mut self, id: u32, k: u32) -> u32 {
        let Some(mut d) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        if k as usize >= d.vias.len() {
            return self.refuse(Issue::LinePath { line: id });
        }
        d.vias.remove(k as usize);
        if let Some((_, runs)) = route_via_cand(&self.w.net, id, &d, false)
            .filter(|(_, rs)| !rs[0].is_empty() && (closed(&d.stops) || (!rs[1].is_empty() && self.w.net.runs_gap(false, [&rs[0], &rs[1]]).is_none())))
        {
            d.back = CycleInput::apply_runs(&self.w.net, id, &mut d, runs);
        }
        self.run_line_turnbacks(id, d)
    }

    /// T-4929, T-4984, T-5175: line `id`'s waypoints in running order, six numbers each: the piece, its track's slot,
    /// its share of the way along the piece from end a, its place among the line's waypoints (`drop_line_via`,
    /// `move_line_via`), its exact hop index in its run's stop list (-1 if not found), and its run (0 forward, 1 return).
    /// Those whose track is gone are left out.
    pub fn line_vias(&self, id: u32) -> Vec<f64> {
        let net = &self.w.net;
        let stops = net.line_stops(id);
        let back_stops: Option<Vec<u32>> = net
            .line_vias(id)
            .iter()
            .any(|v| v.run == 1)
            .then(|| net.back_run(id).map_or_else(|| stops.iter().rev().copied().collect(), |b| b.0));
        net.line_vias(id)
            .iter()
            .enumerate()
            .filter_map(|(k, v)| {
                let slot = net.edge_ok(v.piece).then(|| net.edge_recs[v.piece as usize].slot_of(v.key)).flatten()?;
                let len = net.edge_len[v.piece as usize];
                let st: &[u32] = if v.run == 0 { stops } else { back_stops.as_deref().unwrap_or(&[]) };
                let idx = v.hop_idx as usize;
                let gap = if idx + 1 < st.len() && (st[idx], st[idx + 1]) == v.hop {
                    idx as f64
                } else {
                    st.windows(2).position(|w| (w[0], w[1]) == v.hop).map_or(-1.0, |g| g as f64)
                };
                Some([v.piece as f64, slot as f64, if len > 0.0 { (v.s as f64 / len).clamp(0.0, 1.0) } else { 0.5 }, k as f64, gap, v.run as f64])
            })
            .flatten()
            .collect()
    }
}

/// Candidate hops `(run, hop_idx, (from, to))` for a run `r` (`stops_r`), putting `prefer` first on ties.
/// When `after` carries expected stop endpoints `(from, to)` from Exact Stops, verifies hop `ak` still names `(from, to)`
/// (in `stops_r` or `visit_stops`, covering picked stand-in stations) and otherwise re-finds the nearest occurrence of
/// `(from, to)` if an earlier queued stop edit shifted indices, or returns empty if the hop no longer exists.
fn run_hop_cands(run: u8, stops_r: &[u32], visit_stops: &[u32], after: Option<(u8, u32, Option<(u32, u32)>)>, prefer: Option<(u8, u32)>) -> Vec<(u8, u32, (u32, u32))> {
    if let Some((ar, ak, expected)) = after {
        if ar != run {
            return vec![];
        }
        let k = ak as usize;
        if let Some((from, to)) = expected {
            let matches_at = |i: usize| {
                (stops_r[i], stops_r[i + 1]) == (from, to)
                    || (i + 1 < visit_stops.len() && (visit_stops[i], visit_stops[i + 1]) == (from, to))
            };
            if k + 1 < stops_r.len() && matches_at(k) {
                return vec![(run, ak, (stops_r[k], stops_r[k + 1]))];
            }
            return (0..stops_r.len().saturating_sub(1))
                .filter(|&i| matches_at(i))
                .min_by_key(|&i| i.abs_diff(k))
                .map(|i| (run, i as u32, (stops_r[i], stops_r[i + 1])))
                .into_iter()
                .collect();
        }
        return if k + 1 < stops_r.len() { vec![(run, ak, (stops_r[k], stops_r[k + 1]))] } else { vec![] };
    }
    let mut out: Vec<(u8, u32, (u32, u32))> = stops_r.windows(2).enumerate().map(|(k, w)| (run, k as u32, (w[0], w[1]))).collect();
    if let Some((pr, pk)) = prefer {
        if pr == run {
            if let Some(pos) = out.iter().position(|x| x.1 == pk) {
                let item = out.remove(pos);
                out.insert(0, item);
            }
        }
    }
    out
}

/// Route a waypoint candidate or drop as its cheapest cycle on existing track (`free_plats`: drop Auto platform picks,
/// matching the crossover planner's Via input).
pub(super) fn route_via_cand(net: &Network, id: u32, d: &LineData, free_plats: bool) -> Option<(CycleInput, [Vec<PathEntry>; 2])> {
    let inp = CycleInput::filled(net, id, d)?;
    let inp = if free_plats { inp.without_plats() } else { inp };
    let mut cr = inp.runs();
    let cy = net.route_cycle(&cr, None).or_else(|| {
        if !cr.lap.no_partway {
            return None;
        }
        cr.lap.no_partway = false;
        net.route_cycle(&cr, None)
    })?;
    Some((inp, cy.runs))
}

/// `d`'s waypoints with `v` put in, and the cycle routed through them: searches forward and return hops (or only `after`
/// if pinned), routing each candidate with `CycleInput`, scoring full out+back `order_cost` and verifying `v` is hit in
/// its exact hop. For a two-way or paired track with no explicit `after`, tries forward hops first so symmetric corridors
/// move both directions together, falling back to return hops if forward finds no route or adds reversals; for a 1-way
/// unpaired track, always searches both runs. None where no cycle passes it.
fn via_slot(net: &Network, id: u32, d: &LineData, v: Via, after: Option<(u8, u32, Option<(u32, u32)>)>, prefer: Option<(u8, u32)>) -> Option<(Vec<Via>, [Vec<PathEntry>; 2], Via)> {
    let target = net.via_target(v.hop_via());
    let one_way_loop = closed(&d.stops) && d.one_way;
    let had_back = !one_way_loop && (!closed(&d.stops) || !net.runs_once(id, &d.stops, &d.path));
    let fwd_visits: Option<Vec<u32>> = (after.is_some_and(|a| a.0 == 0 && a.2.is_some()) && !crate::track::runs::picks_of(&d.runs).is_empty())
        .then(|| crate::track::runs::run_nodes(&d.runs, &d.stops, 0));
    let cur_back = (!one_way_loop).then(|| net.back_run(id)).flatten();
    let back_stops: Vec<u32> = if one_way_loop {
        vec![]
    } else {
        cur_back.as_ref().map_or_else(|| d.stops.iter().rev().copied().collect(), |b| b.0.clone())
    };
    let base_revs = net.path_reversals(&d.path).len() + cur_back.as_ref().map_or(0, |(_, bp)| net.path_reversals(bp).len());
    let has_partner = net.via_has_partner(&v);
    let rr = d.run_rules(net);
    let mut best: Option<(bool, f64, usize, Vec<Via>, [Vec<PathEntry>; 2], Via)> = None;
    let try_cands = |cands: Vec<(u8, u32, (u32, u32))>, best: &mut Option<(bool, f64, usize, Vec<Via>, [Vec<PathEntry>; 2], Via)>| {
        for (run, hop_idx, hop) in cands {
            let held: Vec<usize> = d.vias.iter().enumerate().filter(|x| x.1.run == run && x.1.hop_idx == hop_idx).map(|x| x.0).collect();
            if held.len() >= MAX_HOP_VIAS {
                continue;
            }
            let mut targets = Vec::with_capacity(held.len() + 1);
            targets.push(target);
            for &h in &held {
                if net.via_live(&d.vias[h]) {
                    targets.push(net.via_target(d.vias[h].hop_via()));
                }
            }
            for j in 0..=held.len() {
                let pos = held.get(j).copied().unwrap_or_else(|| held.last().map_or(d.vias.len(), |&h| h + 1));
                let placed = Via { hop, hop_idx, run, ..v };
                let is_loop = closed(&d.stops);
                let once = is_loop && d.one_way;
                if once && run == 1 {
                    continue;
                }
                let mut cand = d.clone();
                cand.vias.insert(pos, placed);
                let Some((inp, runs)) = route_via_cand(net, id, &cand, false) else { continue };
                if runs[0].is_empty()
                    || (!is_loop && (runs[1].is_empty() || net.runs_gap(false, [&runs[0], &runs[1]]).is_some()))
                    || ((run == 1 || (is_loop && had_back)) && runs[1].is_empty())
                {
                    continue;
                }
                let rules = StopRules { vias: &cand.vias, plats: &[], ..d.rules(&rr, id) };
                let r = run as usize;
                let hit = net.path_hits_vias_in_hop(&inp.runs[r], &runs[r], if r == 0 { rules } else { rules.for_run(1) }, hop_idx, &targets);
                if !hit {
                    continue;
                }
                let keeps_back = once || !is_loop || !runs[1].is_empty();
                let c = order_cost(net, &runs[0]) + if runs[1].is_empty() { 0.0 } else { order_cost(net, &runs[1]) };
                let revs = net.path_reversals(&runs[0]).len() + net.path_reversals(&runs[1]).len();
                if best.as_ref().map_or(true, |b| (keeps_back && !b.0) || (keeps_back == b.0 && c < b.1 - 0.001)) {
                    *best = Some((keeps_back, c, revs, cand.vias, runs, placed));
                }
            }
        }
    };
    try_cands(run_hop_cands(0, &d.stops, fwd_visits.as_deref().unwrap_or(&d.stops), after, prefer), &mut best);
    let try_return = !one_way_loop
        && (after.is_some_and(|a| a.0 == 1)
            || !has_partner
            || prefer.is_some_and(|p| p.0 == 1)
            || best.as_ref().map_or(true, |b| (had_back && !b.0) || b.2 > base_revs));
    if try_return {
        try_cands(run_hop_cands(1, &back_stops, &back_stops, after, prefer), &mut best);
    }
    best.map(|b| (b.3, b.4, b.5))
}

/// T-3975, T-5175: `via_slot` over the relaxed graph, searching forward and return hops and scoring full out+back
/// `(virtual_hops, time)`.
fn via_slot_relaxed(net: &Network, id: u32, d: &LineData, v: Via, after: Option<(u8, u32, Option<(u32, u32)>)>, prefer: Option<(u8, u32)>) -> Option<(Vec<Via>, Via)> {
    let target = net.via_target(v.hop_via());
    let tram = net.stops_tram(&d.stops);
    let one_way_loop = closed(&d.stops) && d.one_way;
    let had_back = !one_way_loop && (!closed(&d.stops) || !net.runs_once(id, &d.stops, &d.path));
    let fwd_visits: Option<Vec<u32>> = (after.is_some_and(|a| a.0 == 0 && a.2.is_some()) && !crate::track::runs::picks_of(&d.runs).is_empty())
        .then(|| crate::track::runs::run_nodes(&d.runs, &d.stops, 0));
    let back_stops: Vec<u32> = if one_way_loop {
        vec![]
    } else {
        net.back_run(id)
            .map_or_else(|| d.stops.iter().rev().copied().collect(), |b| b.0)
    };
    let has_partner = net.via_has_partner(&v);
    let rr = d.run_rules(net);
    let mut best: Option<(usize, usize, f64, Vec<Via>, Via)> = None;
    let try_cands = |cands: Vec<(u8, u32, (u32, u32))>, best: &mut Option<(usize, usize, f64, Vec<Via>, Via)>| {
        for (run, hop_idx, hop) in cands {
            let held: Vec<usize> = d.vias.iter().enumerate().filter(|x| x.1.run == run && x.1.hop_idx == hop_idx).map(|x| x.0).collect();
            if held.len() >= MAX_HOP_VIAS {
                continue;
            }
            let mut targets = Vec::with_capacity(held.len() + 1);
            targets.push(target);
            for &h in &held {
                if net.via_live(&d.vias[h]) {
                    targets.push(net.via_target(d.vias[h].hop_via()));
                }
            }
            for j in 0..=held.len() {
                let pos = held.get(j).copied().unwrap_or_else(|| held.last().map_or(d.vias.len(), |&h| h + 1));
                let placed = Via { hop, hop_idx, run, ..v };
                let mut vias = d.vias.clone();
                vias.insert(pos, placed);
                // T-5049: ignore stale platform picks when planning a waypoint on another track (same as `Aim::new`).
                let rules = StopRules { vias: &vias, plats: &[], ..d.rules(&rr, id) };
                let Ok(fwd_hops) = net.route_hops_relaxed(&d.stops, rules, tram) else { continue };
                let rev_hops = if one_way_loop {
                    if run == 1 {
                        continue;
                    }
                    None
                } else {
                    match net.route_hops_relaxed(&back_stops, rules.for_run(1), tram) {
                        Ok(h) => Some(h),
                        Err(_) if !closed(&d.stops) || run == 1 || had_back => continue,
                        Err(_) => None,
                    }
                };
                let hit = if run == 0 {
                    fwd_hops.get(hop_idx as usize).is_some_and(|(_, _, p)| targets.iter().all(|&t| p.iter().any(|&e| net.via_hits(t, e))))
                } else {
                    rev_hops.as_ref().and_then(|h| h.get(hop_idx as usize)).is_some_and(|(_, _, p)| targets.iter().all(|&t| p.iter().any(|&e| net.via_hits(t, e))))
                };
                if !hit {
                    continue;
                }
                let run_revs = |hops: &[(u32, u32, Vec<PathEntry>)]| -> (usize, usize) {
                    let full: Vec<PathEntry> = hops.iter().flat_map(|(_, _, p)| p.iter().copied()).collect();
                    let stops: Vec<u32> = hops.iter().flat_map(|&(a, b, _)| [a, b]).collect();
                    let revs = net.path_reversals(&full).len();
                    let v_turns = (1..full.len())
                        .filter(|&k| {
                            let (a, b) = (full[k - 1], full[k]);
                            crate::track::net::path_edge(a) == crate::track::net::path_edge(b)
                                && crate::track::net::path_dir(a) == 1 - crate::track::net::path_dir(b)
                                && !net.turn_ok(a, b)
                                && !net.shunt_at(&stops, &full, k)
                        })
                        .count();
                    (revs, v_turns)
                };
                let (r0, vt0) = run_revs(&fwd_hops);
                let (r1, vt1) = rev_hops.as_deref().map_or((0, 0), run_revs);
                let revs = r0 + r1;
                let v_count: usize = vt0
                    + vt1
                    + fwd_hops
                        .iter()
                        .chain(rev_hops.iter().flatten())
                        .map(|(_, _, p)| crate::track::net::extract_virtual_hops(p).len())
                        .sum::<usize>();
                let time: f64 = fwd_hops
                    .iter()
                    .chain(rev_hops.iter().flatten())
                    .flat_map(|(_, _, p)| p.iter())
                    .map(|&e| net.entry_time(e))
                    .sum();
                if best.as_ref().map_or(true, |b| {
                    revs < b.0 || (revs == b.0 && (v_count < b.1 || (v_count == b.1 && time < b.2 - 0.001)))
                }) {
                    *best = Some((revs, v_count, time, vias, placed));
                }
            }
        }
    };
    try_cands(run_hop_cands(0, &d.stops, fwd_visits.as_deref().unwrap_or(&d.stops), after, prefer), &mut best);
    let try_return = !one_way_loop
        && (after.is_some_and(|a| a.0 == 1) || !has_partner || prefer.is_some_and(|p| p.0 == 1) || best.is_none());
    if try_return {
        try_cands(run_hop_cands(1, &back_stops, &back_stops, after, prefer), &mut best);
    }
    best.map(|b| (b.3, b.4))
}
