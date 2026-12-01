//! T-4929: a rail line's waypoints (`track/vias.rs`): the shift click on a track while its stops are edited, the click
//! on one that takes it out, and where the map draws them.

use super::*;
use crate::track::twin::Twin;
use crate::track::vias::{Via, MAX_HOP_VIAS};

#[wasm_bindgen]
impl TrackApi {
    /// T-4929: a waypoint on the track in `slot` of piece `edge` (0 for its one track), `at` its share of the way along
    /// the piece from end a, added to rail line `id`: in the hop, and among that hop's waypoints, where the line's route
    /// then costs least (`order_cost`); its stops stay as they are. One undoable edit, free. 0 done; refused for a bus,
    /// ferry or hidden twin line, a place that is no number, a track not there, a hop holding `MAX_HOP_VIAS` already, and where no route passes it.
    pub fn add_line_via(&mut self, id: u32, edge: u32, slot: u32, at: f64) -> u32 {
        self.put_line_via(id, None, edge, slot, at)
    }

    /// T-4984: move line `id`'s waypoint `k` to track `slot` of piece `edge` at share `at`, as one undoable edit;
    /// refused with the old waypoint left as it was if no route passes the new track.
    pub fn move_line_via(&mut self, id: u32, k: u32, edge: u32, slot: u32, at: f64) -> u32 {
        self.put_line_via(id, Some(k), edge, slot, at)
    }

    fn put_line_via(&mut self, id: u32, replace: Option<u32>, edge: u32, slot: u32, at: f64) -> u32 {
        if !at.is_finite() {
            return self.refuse(Issue::LinePath { line: id });
        }
        let found = {
            let net = &self.w.net;
            let d = net.line_data(id);
            let rail = d.as_ref().is_some_and(|d| d.bus.is_none() && d.ferry.is_none() && !matches!(d.twin, Twin::Of(_)) && d.stops.len() >= 2);
            let key = net.edge_ok(edge).then(|| net.edge_recs[edge as usize].recs().get(slot as usize).map(|r| r.key)).flatten();
            match (d, key) {
                (None, _) => Err((Issue::NoSuchLine { line: id }, None)),
                (Some(_), _) if !rail => Err((Issue::LinePath { line: id }, None)),
                (_, None) => Err((Issue::NoSuchEdge { edge }, None)),
                (Some(mut d), Some(key)) => {
                    if let Some(k) = replace {
                        if k as usize >= d.vias.len() {
                            return self.refuse(Issue::LinePath { line: id });
                        }
                        d.vias.remove(k as usize);
                    }
                    let s = (at.clamp(0.0, 1.0) * net.edge_len[edge as usize]) as f32;
                    let v = Via { piece: edge, key, s, hop: (0, 0) };
                    match via_slot(net, id, &d, v) {
                        Some((vias, path, placed)) => Ok((d, vias, path, placed)),
                        None => {
                            let relaxed = via_slot_relaxed(net, id, &d, v).map(|(vias, placed)| {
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
            Ok((mut d, vias, path, placed)) => {
                (d.vias, d.path) = (vias, path);
                let d_backup = d.clone();
                let r = self.run_line_turnbacks(id, d, None);
                if r != 0 && self.issues.iter().any(|i| matches!(i, Issue::OneTrackStop { .. } | Issue::NoWayBack { .. })) {
                    let xy = self.w.net.via_xy(&placed);
                    let outcome = self.plan_crossovers_for_edit(crossovers::PendingLineEdit::Via { id, data: d_backup, via: placed, xy });
                    if let Some(code) = self.finish_placer(id, outcome) {
                        return code;
                    }
                }
                r
            }
            Err((issue, relaxed)) => {
                if let Some((cand, via)) = relaxed {
                    let xy = self.w.net.via_xy(&via);
                    let outcome = self.plan_crossovers_for_edit(crossovers::PendingLineEdit::Via { id, data: cand, via, xy });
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
        if let Some(path) = self.w.net.route(&d.stops, d.rules(id)) {
            d.path = path;
        }
        self.run_line_turnbacks(id, d, None)
    }

    /// T-4929, T-4984: line `id`'s waypoints in running order, five numbers each: the piece, its track's slot, its share of the
    /// way along the piece from end a, its place among the line's waypoints (`drop_line_via`, `move_line_via`), and its
    /// hop's index in `line_stops` (-1 if not found). Those whose track is gone are left out.
    pub fn line_vias(&self, id: u32) -> Vec<f64> {
        let net = &self.w.net;
        let stops = net.line_stops(id);
        net.line_vias(id)
            .iter()
            .enumerate()
            .filter_map(|(k, v)| {
                let slot = net.edge_ok(v.piece).then(|| net.edge_recs[v.piece as usize].slot_of(v.key)).flatten()?;
                let len = net.edge_len[v.piece as usize];
                let gap = stops.windows(2).position(|w| (w[0], w[1]) == v.hop).map_or(-1.0, |g| g as f64);
                Some([v.piece as f64, slot as f64, if len > 0.0 { (v.s as f64 / len).clamp(0.0, 1.0) } else { 0.5 }, k as f64, gap])
            })
            .flatten()
            .collect()
    }
}

/// `d`'s waypoints with `v` put in, and the route through them: in each hop and before each of its waypoints or after the
/// last, the place whose route passes `v` and costs least (`order_cost`). None where no route passes it.
fn via_slot(net: &Network, id: u32, d: &LineData, v: Via) -> Option<(Vec<Via>, Vec<PathEntry>, Via)> {
    let mut best: Option<(f64, Vec<Via>, Vec<PathEntry>, Via)> = None;
    let target = net.via_target(v.hop_via());
    for w in d.stops.windows(2) {
        let hop = (w[0], w[1]);
        let held: Vec<usize> = d.vias.iter().enumerate().filter(|x| x.1.hop == hop).map(|x| x.0).collect();
        if held.len() >= MAX_HOP_VIAS {
            continue;
        }
        for j in 0..=held.len() {
            let pos = held.get(j).copied().unwrap_or_else(|| held.last().map_or(d.vias.len(), |&h| h + 1));
            let placed = Via { hop, ..v };
            let mut vias = d.vias.clone();
            vias.insert(pos, placed);
            let Some(path) = net.route(&d.stops, StopRules { vias: &vias, ..d.rules(id) }) else { continue };
            if !path.iter().any(|&p| net.via_hits(target, p)) {
                continue;
            }
            let c = order_cost(net, &path);
            if best.as_ref().map_or(true, |b| c < b.0) {
                best = Some((c, vias, path, placed));
            }
        }
    }
    best.map(|b| (b.1, b.2, b.3))
}

/// T-3975: `via_slot` over the relaxed graph, returning the best `(vias, placed_via)` with fewest virtual hops then least time.
fn via_slot_relaxed(net: &Network, id: u32, d: &LineData, v: Via) -> Option<(Vec<Via>, Via)> {
    let mut best: Option<(usize, f64, Vec<Via>, Via)> = None;
    let target = net.via_target(v.hop_via());
    let tram = net.stops_tram(&d.stops);
    for w in d.stops.windows(2) {
        let hop = (w[0], w[1]);
        let held: Vec<usize> = d.vias.iter().enumerate().filter(|x| x.1.hop == hop).map(|x| x.0).collect();
        if held.len() >= MAX_HOP_VIAS {
            continue;
        }
        for j in 0..=held.len() {
            let pos = held.get(j).copied().unwrap_or_else(|| held.last().map_or(d.vias.len(), |&h| h + 1));
            let placed = Via { hop, ..v };
            let mut vias = d.vias.clone();
            vias.insert(pos, placed);
            // T-5049: ignore stale platform picks when planning a waypoint on another track (same as `Aim::new`).
            let Ok(hops) = net.route_hops_relaxed(&d.stops, StopRules { vias: &vias, plats: &[], ..d.rules(id) }, tram) else { continue };
            if !hops.iter().any(|(_, _, p)| p.iter().any(|&e| net.via_hits(target, e))) {
                continue;
            }
            let v_count: usize = hops.iter().map(|(_, _, p)| crate::track::net::extract_virtual_hops(p).len()).sum();
            let time: f64 = hops.iter().flat_map(|(_, _, p)| p.iter()).map(|&e| net.entry_time(e)).sum();
            if best.as_ref().map_or(true, |b| v_count < b.0 || (v_count == b.0 && time < b.1 - 0.001)) {
                best = Some((v_count, time, vias, placed));
            }
        }
    }
    best.map(|b| (b.2, b.3))
}
