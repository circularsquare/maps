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
        if !at.is_finite() {
            return self.refuse(Issue::LinePath { line: id });
        }
        let found = {
            let net = &self.w.net;
            let d = net.line_data(id);
            let rail = d.as_ref().is_some_and(|d| d.bus.is_none() && d.ferry.is_none() && !matches!(d.twin, Twin::Of(_)) && d.stops.len() >= 2);
            let key = net.edge_ok(edge).then(|| net.edge_recs[edge as usize].recs().get(slot as usize).map(|r| r.key)).flatten();
            match (d, key) {
                (None, _) => Err(Issue::NoSuchLine { line: id }),
                (Some(_), _) if !rail => Err(Issue::LinePath { line: id }),
                (_, None) => Err(Issue::NoSuchEdge { edge }),
                (Some(d), Some(key)) => {
                    let s = (at.clamp(0.0, 1.0) * net.edge_len[edge as usize]) as f32;
                    via_slot(net, id, &d, Via { piece: edge, key, s, hop: (0, 0) }).map(|(vias, path)| (d, vias, path)).ok_or(Issue::LinePath { line: id })
                }
            }
        };
        match found {
            Ok((mut d, vias, path)) => {
                (d.vias, d.path) = (vias, path);
                self.run(Op::Line { id, data: Some(d) })
            }
            Err(issue) => self.refuse(issue),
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
        self.run(Op::Line { id, data: Some(d) })
    }

    /// T-4929: line `id`'s waypoints in running order, four numbers each: the piece, its track's slot, its share of the
    /// way along the piece from end a, and its place among the line's waypoints (`drop_line_via`). Those whose track is
    /// gone are left out.
    pub fn line_vias(&self, id: u32) -> Vec<f64> {
        let net = &self.w.net;
        net.line_vias(id)
            .iter()
            .enumerate()
            .filter_map(|(k, v)| {
                let slot = net.edge_ok(v.piece).then(|| net.edge_recs[v.piece as usize].slot_of(v.key)).flatten()?;
                let len = net.edge_len[v.piece as usize];
                Some([v.piece as f64, slot as f64, if len > 0.0 { (v.s as f64 / len).clamp(0.0, 1.0) } else { 0.5 }, k as f64])
            })
            .flatten()
            .collect()
    }
}

/// `d`'s waypoints with `v` put in, and the route through them: in each hop and before each of its waypoints or after the
/// last, the place whose route passes `v` and costs least (`order_cost`). None where no route passes it.
fn via_slot(net: &Network, id: u32, d: &LineData, v: Via) -> Option<(Vec<Via>, Vec<PathEntry>)> {
    let mut best: Option<(f64, Vec<Via>, Vec<PathEntry>)> = None;
    let target = net.via_target(v.hop_via());
    for w in d.stops.windows(2) {
        let hop = (w[0], w[1]);
        let held: Vec<usize> = d.vias.iter().enumerate().filter(|x| x.1.hop == hop).map(|x| x.0).collect();
        if held.len() >= MAX_HOP_VIAS {
            continue;
        }
        for j in 0..=held.len() {
            let pos = held.get(j).copied().unwrap_or_else(|| held.last().map_or(d.vias.len(), |&h| h + 1));
            let mut vias = d.vias.clone();
            vias.insert(pos, Via { hop, ..v });
            let Some(path) = net.route(&d.stops, StopRules { vias: &vias, ..d.rules(id) }) else { continue };
            if !path.iter().any(|&p| net.via_hits(target, p)) {
                continue;
            }
            let c = order_cost(net, &path);
            if best.as_ref().map_or(true, |b| c < b.0) {
                best = Some((c, vias, path));
            }
        }
    }
    best.map(|b| (b.1, b.2))
}
