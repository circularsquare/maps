//! T-4929: a rail line's waypoints (`track/vias.rs`): the shift click on a track while its stops are edited, the click
//! on one that takes it out, and where the map draws them.

use super::*;
use crate::track::net::{Candidates, Cycle, CycleInput};
use crate::track::vias::{Via, MAX_HOP_VIAS};

#[wasm_bindgen]
impl TrackApi {
    /// T-4929: a waypoint on the track in `slot` of piece `edge` (0 for its one track), `at` its share of the way along
    /// the piece from end a, added to rail line `id`: in the hop, and among that hop's waypoints, where the line's full
    /// cycle costs least in seconds (`route_cycle` / `propose_cycle`); its stops stay as they are. One undoable edit,
    /// free. 0 done; refused for a bus, ferry or hidden twin line, a place that is no number, a track not there, a hop
    /// holding `MAX_HOP_VIAS` already, and where no route passes it.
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
                        Some(ViaSlot::OnTrack(vias, runs, placed)) => Ok((d, vias, runs, placed)),
                        Some(ViaSlot::Proposed(vias, placed)) => {
                            d.vias = vias;
                            Err((Issue::LinePath { line: id }, Some((d, placed))))
                        }
                        None => Err((Issue::LinePath { line: id }, None)),
                    }
                }
            }
        };
        match found {
            Ok((mut d, vias, runs, placed)) => {
                let via_xy = self.w.net.via_xy(&placed);
                d.vias = vias;
                d.back = CycleInput::apply_runs(&self.w.net, id, &mut d, runs);
                let d_backup = d.clone();
                let r = self.run_line_turnbacks(id, d);
                if r == 0 {
                    return 0;
                }
                if self.issues.iter().any(|i| matches!(i, Issue::OneTrackStop { .. } | Issue::NoWayBack { .. } | Issue::NoLapBack { .. })) {
                    let outcome = self.plan_crossovers_for_edit(crossovers::PendingLineEdit::Via { id, data: d_backup, via: placed, xy: via_xy });
                    if let Some(code) = self.finish_placer(id, outcome) {
                        return code;
                    }
                }
                r
            }
            Err((issue, relaxed)) => {
                if let Some((cand, via)) = relaxed {
                    let via_xy = self.w.net.via_xy(&via);
                    let outcome = self.plan_crossovers_for_edit(crossovers::PendingLineEdit::Via { id, data: cand, via, xy: via_xy });
                    if let Some(code) = self.finish_placer(id, outcome) {
                        return code;
                    }
                }
                self.refuse(issue)
            }
        }
    }

    /// T-4929: line `id`'s waypoint `k` (its place in `line_vias`) taken out, and the line routed again through its
    /// stops and the waypoints left (where that finds no route its path stays). One undoable edit.
    pub fn drop_line_via(&mut self, id: u32, k: u32) -> u32 {
        let Some(mut d) = self.w.net.line_data(id) else { return self.refuse(Issue::NoSuchLine { line: id }) };
        if k as usize >= d.vias.len() {
            return self.refuse(Issue::LinePath { line: id });
        }
        d.vias.remove(k as usize);
        if let Some((_, cy)) = route_via_cand(&self.w.net, id, &d, false)
            .filter(|(_, cy)| !cy.runs[0].is_empty() && (closed(&d.stops) || (!cy.runs[1].is_empty() && self.w.net.runs_gap(false, [&cy.runs[0], &cy.runs[1]]).is_none())))
        {
            d.back = CycleInput::apply_runs(&self.w.net, id, &mut d, cy.runs);
        }
        self.with_detour_offer(id, |a| a.run_line_turnbacks_kind(id, d, vec![], false, crossovers::EditKind::Removal))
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
/// Unpinned (`after` None), cut to the `SHORTLIST_K` hops nearest `via_xy` by straight-line added distance, plus any
/// hop in `passed` (where the line's current path already passes the waypoint) and `prefer`'s hop if cut, kept in hop
/// order with `prefer` first.
/// When `after` carries expected stop endpoints `(from, to)` from Exact Stops, verifies hop `ak` still names `(from, to)`
/// (in `stops_r` or `visit_stops`, covering picked stand-in stations) and otherwise re-finds the nearest occurrence of
/// `(from, to)` if an earlier queued stop edit shifted indices, or returns empty if the hop no longer exists.
fn run_hop_cands(
    net: &Network,
    via_xy: (f64, f64),
    run: u8,
    stops_r: &[u32],
    visit_stops: &[u32],
    passed: &[u32],
    after: Option<(u8, u32, Option<(u32, u32)>)>,
    prefer: Option<(u8, u32)>,
) -> Vec<(u8, u32, (u32, u32))> {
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
    if out.len() > SHORTLIST_K {
        out.sort_by(|a, b| net.via_hop_added_m(via_xy, a.2.0, a.2.1).total_cmp(&net.via_hop_added_m(via_xy, b.2.0, b.2.1)));
        out.truncate(SHORTLIST_K);
        let mut keep = |pk: u32| {
            let k = pk as usize;
            if k + 1 < stops_r.len() && !out.iter().any(|x| x.1 == pk) {
                out.push((run, pk, (stops_r[k], stops_r[k + 1])));
            }
        };
        for &pk in passed {
            keep(pk);
        }
        if let Some((pr, pk)) = prefer {
            if pr == run {
                keep(pk);
            }
        }
        out.sort_by_key(|x| x.1);
    }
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
pub(super) fn route_via_cand(net: &Network, id: u32, d: &LineData, free_plats: bool) -> Option<(CycleInput, Cycle)> {
    let inp = CycleInput::filled(net, id, d)?;
    let inp = if free_plats { inp.without_plats() } else { inp };
    let mut cr = inp.runs();
    let cy = net.route_cycle(&cr).or_else(|| {
        if !cr.no_partway {
            return None;
        }
        cr.no_partway = false;
        net.route_cycle(&cr)
    })?;
    Some((inp, cy))
}

enum ViaSlot {
    OnTrack(Vec<Via>, [Vec<PathEntry>; 2], Via),
    Proposed(Vec<Via>, Via),
}

/// `d`'s waypoints with `v` put in, and which pass priced it: Pass 1 routes each shortlisted candidate on existing track
/// (`route_via_cand`), ranking by `Cycle::cost_s` (forward wins ties; `keeps_back` first) and verifying `v` is hit in
/// its exact hop. Where Pass 1 finds nothing, Pass 3 prices the same shortlist with `propose_cycle` (`without_plats`),
/// checking the input's resolved `vias` (a lane-change proposal repeats a piece/part so `path_hits_vias_in_hop` would
/// misread it) and ranking by `cost_s`. For a paired track with no explicit `after`, tries run 0 first so symmetric
/// corridors move both directions together. None where no cycle passes it.
fn via_slot(net: &Network, id: u32, d: &LineData, v: Via, after: Option<(u8, u32, Option<(u32, u32)>)>, prefer: Option<(u8, u32)>) -> Option<ViaSlot> {
    let via_xy = net.via_xy(&v);
    let target = net.via_target(v.hop_via());
    let is_loop = closed(&d.stops);
    let one_way_loop = (is_loop && d.one_way) || d.balloon();
    let had_back = !one_way_loop && (!is_loop || !net.runs_once(id, &d.stops, &d.path));
    let fwd_visits: Option<Vec<u32>> = (after.is_some_and(|a| a.0 == 0 && a.2.is_some()) && !crate::track::runs::picks_of(&d.runs).is_empty())
        .then(|| crate::track::runs::run_nodes(&d.runs, &d.stops, 0));
    let cur_back = (!one_way_loop).then(|| net.back_run(id)).flatten();
    let back_stops: Vec<u32> = if one_way_loop {
        vec![]
    } else {
        cur_back.as_ref().map_or_else(|| d.stops.iter().rev().copied().collect(), |b| b.0.clone())
    };
    let has_partner = net.via_has_partner(&v);
    let rr = d.run_rules(net);
    let passed_hops = |r: u8, st: &[u32], path: &[PathEntry]| -> Vec<u32> {
        if after.is_some() || st.len().saturating_sub(1) <= SHORTLIST_K || path.is_empty() {
            return vec![];
        }
        let Some((pos, end_of)) = net.stop_places(id, r, st, path) else { return vec![] };
        (0..st.len() - 1)
            .filter(|&k| {
                let (a, b) = (pos[k].min(path.len()), end_of[k + 1].min(path.len()));
                a < b && path[a..b].iter().any(|&p| net.via_hits(target, p))
            })
            .map(|k| k as u32)
            .collect()
    };
    let fwd_passed = if after.is_none() && d.stops.len().saturating_sub(1) > SHORTLIST_K {
        let fwd_nodes = crate::track::runs::run_nodes(&d.runs, &d.stops, 0);
        passed_hops(0, &fwd_nodes, &d.path)
    } else {
        vec![]
    };
    let fwd_cands = run_hop_cands(net, via_xy, 0, &d.stops, fwd_visits.as_deref().unwrap_or(&d.stops), &fwd_passed, after, prefer);
    let mut ret_cands: Option<Vec<(u8, u32, (u32, u32))>> = None;
    let build_ret = || {
        let ret_passed = cur_back.as_ref().map_or_else(Vec::new, |(bs, bp)| passed_hops(1, bs, bp));
        run_hop_cands(net, via_xy, 1, &back_stops, &back_stops, &ret_passed, after, prefer)
    };

    let mut best: Option<(bool, f64, Vec<Via>, [Vec<PathEntry>; 2], Via)> = None;
    let try_on_track = |cands: &[(u8, u32, (u32, u32))], best: &mut Option<(bool, f64, Vec<Via>, [Vec<PathEntry>; 2], Via)>| {
        for &(run, hop_idx, hop) in cands {
            if one_way_loop && run == 1 {
                continue;
            }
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
                let mut cand = d.clone();
                cand.vias.insert(pos, placed);
                let Some((inp, cy)) = route_via_cand(net, id, &cand, false) else { continue };
                if cy.runs[0].is_empty()
                    || (!is_loop && (cy.runs[1].is_empty() || net.runs_gap(false, [&cy.runs[0], &cy.runs[1]]).is_some()))
                    || ((run == 1 || (is_loop && had_back)) && cy.runs[1].is_empty())
                {
                    continue;
                }
                let rules = StopRules { vias: &cand.vias, plats: &[], ..d.rules(&rr, id) };
                let r = run as usize;
                let hit = net.path_hits_vias_in_hop(&inp.runs[r], &cy.runs[r], if r == 0 { rules } else { rules.for_run(1) }, hop_idx, &targets);
                if !hit {
                    continue;
                }
                let keeps_back = one_way_loop || !is_loop || !cy.runs[1].is_empty();
                let c = cy.cost_s;
                if best.as_ref().map_or(true, |b| (keeps_back && !b.0) || (keeps_back == b.0 && c < b.1 - 0.001)) {
                    *best = Some((keeps_back, c, cand.vias, cy.runs, placed));
                }
            }
        }
    };
    try_on_track(&fwd_cands, &mut best);
    let try_return = !one_way_loop
        && (after.is_some_and(|a| a.0 == 1)
            || !has_partner
            || prefer.is_some_and(|p| p.0 == 1)
            || best.as_ref().map_or(true, |b| had_back && !b.0));
    if try_return {
        let rc = ret_cands.get_or_insert_with(&build_ret);
        try_on_track(rc, &mut best);
    }
    if let Some((_, _, vias, runs, placed)) = best {
        return Some(ViaSlot::OnTrack(vias, runs, placed));
    }

    let mut best3: Option<(bool, f64, Vec<Via>, Via)> = None;
    let try_propose = |cands: &[(u8, u32, (u32, u32))], best3: &mut Option<(bool, f64, Vec<Via>, Via)>| {
        for &(run, hop_idx, hop) in cands {
            if one_way_loop && run == 1 {
                continue;
            }
            let held: Vec<usize> = d.vias.iter().enumerate().filter(|x| x.1.run == run && x.1.hop_idx == hop_idx).map(|x| x.0).collect();
            if held.len() >= MAX_HOP_VIAS {
                continue;
            }
            for j in 0..=held.len() {
                let pos = held.get(j).copied().unwrap_or_else(|| held.last().map_or(d.vias.len(), |&h| h + 1));
                let placed = Via { hop, hop_idx, run, ..v };
                let mut cand = d.clone();
                cand.vias.insert(pos, placed);
                let Some(inp) = CycleInput::of(net, id, &cand, false) else { continue };
                let inp = inp.without_plats();
                let r = run as usize;
                let cr = inp.runs();
                let want = (hop_idx as usize, placed.hop_via());
                if !cr.vias[r].contains(&want)
                    || !held.iter().all(|&h| !net.via_live(&d.vias[h]) || cr.vias[r].contains(&(hop_idx as usize, d.vias[h].hop_via())))
                {
                    continue;
                }
                let Some(prop) = net.propose_cycle(&cr, &mut Candidates::default()) else { continue };
                // `runs_gap` checks compiled moves only and rejects proposed crossovers; `propose_cycle` only returns a
                // closed cycle over existing + proposed moves.
                if prop.cycle.runs[0].is_empty()
                    || (!is_loop && prop.cycle.runs[1].is_empty())
                    || ((run == 1 || (is_loop && had_back)) && prop.cycle.runs[1].is_empty())
                {
                    continue;
                }
                let keeps_back = one_way_loop || !is_loop || !prop.cycle.runs[1].is_empty();
                let c = prop.cycle.cost_s;
                if best3.as_ref().map_or(true, |b| (keeps_back && !b.0) || (keeps_back == b.0 && c < b.1 - 0.001)) {
                    *best3 = Some((keeps_back, c, cand.vias, placed));
                }
            }
        }
    };
    try_propose(&fwd_cands, &mut best3);
    let try_return3 = !one_way_loop
        && (after.is_some_and(|a| a.0 == 1)
            || !has_partner
            || prefer.is_some_and(|p| p.0 == 1)
            || best3.as_ref().map_or(true, |b| had_back && !b.0));
    if try_return3 {
        let rc = ret_cands.get_or_insert_with(&build_ret);
        try_propose(rc, &mut best3);
    }
    best3.map(|b| ViaSlot::Proposed(b.2, b.3))
}
