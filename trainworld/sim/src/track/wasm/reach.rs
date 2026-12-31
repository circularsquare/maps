use super::*;
use crate::track::net::{entry_part, path_dir, ShuntRule, StepCache, StepKind, StepRules};
use crate::track::shunt::FarTurn;
use crate::track::stubturn::Way;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

impl Network {
    // Initial exits are not entries. Returning to the start must still pay for the loop.
    fn reach_from(&self, starts: [PathEntry; 2], bounds: [f64; 2], tram: bool) -> Vec<[f64; 4]> {
        let mut dist = vec![[f64::INFINITY; 4]; self.d_slots()];
        let shunt_m = self.shunt_m(&[&[] as &[u32]; 2]);
        let far = FarTurn { shunt_m, tram, mirror: &[] };
        let mut cache: HashMap<PathEntry, StepCache> = HashMap::new();
        for (seed, start) in starts.into_iter().enumerate() {
            if self.track_of(start).is_none() { continue; }
            let mut heap = BinaryHeap::new();
            // (the fewest metres to the end of an entry, by how a train's run stands there and whether it just shunted)
            let mut best: HashMap<(PathEntry, Way, bool), f64> = HashMap::new();
            // Blueprint branches end shorter windows of the same through path.
            for p in self.windows_ahead(start) {
                let Some((a, b)) = self.path_window(p) else { continue };
                if a <= bounds[0] && b >= bounds[1] {
                    let extra = if seed == 0 { b - bounds[1] } else { bounds[0] - a };
                    // (how the train came here isn't known, and the other two ways may go nowhere these can't)
                    for way in self.ways_on(p).filter(|way| matches!(way, Way::Own | Way::Over)) {
                        heap.push(Reverse((extra.to_bits(), p, way, false)));
                    }
                }
            }
            // Nonnegative metres sort in the same order as their bits.
            while let Some(Reverse((bits, p, way, from_shunt))) = heap.pop() {
                let metres = f64::from_bits(bits);
                if best.get(&(p, way, from_shunt)).is_some_and(|&b| metres > b) { continue; }
                let rules = StepRules {
                    may_turn: self.turn_point(p),
                    shunt: Some(ShuntRule { slot: 0, shunt_m, stops: &[] }),
                    from_shunt,
                    stops: [&[]; 2],
                    way,
                    far,
                    view: crate::track::net::View::AsBuilt.with_pick(crate::track::params::TrainType::Train),
                };
                self.train_steps(cache.entry(p).or_default(), p, rules, |step| {
                    // (it may not stop at a station it can't come through)
                    if step.way == Way::Owes && self.at_station(step.q) { return; }
                    let (next, shunts) = if let StepKind::Shunt { metres: extra, .. } = step.kind {
                        (metres + extra, true)
                    } else {
                        let Some(d) = self.entry_d(step.q) else { return };
                        let at = &mut dist[self.d_slot(d)][2 * seed + path_dir(step.q) as usize];
                        *at = at.min(metres);
                        (metres + self.entry_len(step.q), false)
                    };
                    let to = (step.q, step.way, shunts);
                    if best.get(&to).is_none_or(|&b| next < b) {
                        best.insert(to, next);
                        heap.push(Reverse((next.to_bits(), step.q, step.way, shunts)));
                    }
                });
            }
        }
        dist
    }
}

#[wasm_bindgen]
impl TrackApi {
    // Only the seed offsets change within the header interval. The start row covers
    // the whole through part, including any intervening blueprint branches.
    pub fn track_reach(&self, edge: u32, slot: u32, at: f64) -> Vec<f32> {
        let n = &self.w.net;
        if !at.is_finite() || !n.edge_ok(edge) || n.edge_busway(edge) { return vec![]; }
        let tracks = &n.edge_recs[edge as usize];
        let Some(r) = tracks.recs().get(slot as usize) else { return vec![] };
        let s = at.clamp(0.0, 1.0) * n.edge_len[edge as usize];
        let part = n.blueprint_part(edge, s);
        let starts = [0, 1].map(|dir| entry_part(edge, r.key, part, dir));
        let Some(d) = starts.iter().find_map(|&p| n.table_d(p)) else { return vec![] };
        let (a, b, _) = n.d_window(d);
        let mut bounds = [a, b];
        for branch in tracks.blueprint_nodes() {
            let x = branch.chainage();
            if x < s { bounds[0] = bounds[0].max(x); } else { bounds[1] = bounds[1].min(x); }
        }
        let dist = n.reach_from(starts, bounds, n.edge_tram(edge));
        let mut out = vec![bounds[0] as f32, bounds[1] as f32];
        for (i, row) in dist.into_iter().enumerate() {
            if i != n.d_slot(d) && row.iter().all(|v| v.is_infinite()) { continue; }
            let id = n.d_of_slot(i);
            let e = n.d_piece(id);
            let key = n.track(n.d_track(id)).key;
            let Some(slot) = n.edge_recs[e as usize].slot_of(key) else { continue };
            let (lo, hi, _) = n.d_window(id);
            out.extend([e as f32, slot as f32, lo as f32, hi as f32]);
            out.extend(row.map(|v| if v.is_finite() { v as f32 } else { f32::NAN }));
        }
        out
    }
}
