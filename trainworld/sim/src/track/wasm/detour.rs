//! The line view measures each hop against usable track. Crossover offers compare whole cycles.

use super::*;
use crate::track::net::detour::{stored_runs, visit_s, Hop};
use crate::track::net::{line_runs_once, path_key, with_key, Candidates, CycleRuns, LineView};
use crate::track::runs::Stand;

/// Detour length ratio trigger: offer when the line's cycle is >= 1.5x as long as the one with crossovers.
pub(super) const DETOUR_LEN_RATIO: f64 = 1.5;
/// Detour time trigger (s): offer when the line's cycle is >= 2 minutes slower than the one with crossovers.
pub(in crate::track::wasm) const DETOUR_TIME_S: f64 = 120.0;

/// One stop-to-stop hop of a live run path.
pub(in crate::track::wasm) type RunHop = (u32, u32, Vec<PathEntry>);

pub(in crate::track::wasm) fn cycle_len_m(net: &Network, cycle: &CycleRuns, runs: &[Vec<PathEntry>; 2]) -> f64 {
    let e = net.shunt_m(&cycle.runs);
    (0..2)
        .filter(|&r| !runs[r].is_empty())
        .map(|r| {
            let nodes = crate::track::runs::run_visits(net, cycle, r, &runs[r]).nodes(net, &runs[r]);
            net.entry_runs(e, &nodes, &runs[r]).into_iter().map(|x| x.0).sum::<f64>()
        })
        .sum()
}

fn split_run_hops(net: &Network, e: f64, stops: &[u32], own: &[u32], stands: &[Vec<Stand>; 2], path: &[PathEntry], rules: StopRules) -> Vec<RunHop> {
    if stops.len() < 2 || path.is_empty() {
        return vec![];
    }
    let sn = net.stop_nodes_for(path, own);
    let turns = net.stop_turns(e, &sn, path);
    let Some((at, stopped)) = net.match_rows(&sn.nodes, stops, stands, &turns, rules, path) else {
        return vec![];
    };
    let active: Vec<(usize, u32)> = stops.iter().enumerate().filter(|&(k, _)| stopped[k]).map(|(k, &st)| (at[k], st)).collect();
    active.windows(2).filter(|w| w[0].0 < w[1].0 && w[1].0 <= path.len()).map(|w| (w[0].1, w[1].1, path[w[0].0..w[1].0].to_vec())).collect()
}

pub(in crate::track::wasm) fn detour_place(net: &Network, view: LineView, arrival: Option<PathEntry>, short: &[PathEntry], onward: &[PathEntry]) -> Option<u32> {
    let arrival = arrival.filter(|&p| net.hop_track_ok(view, p))?;
    let mut tracks = vec![arrival];
    let mut place = None;
    for (i, &step) in short.iter().chain(onward).enumerate() {
        let at_stop = i == 0 || i == short.len();
        let leads = |p, step| {
            let same = with_key(step, path_key(p));
            // A stop may cut a stub leg whose track runs the other way in the ordinary move table.
            let standing = at_stop && path_edge(p) == path_edge(step);
            net.moves_from(p).map(|(q, _)| q).chain(net.stub_from(p))
                .filter(move |&q| with_key(step, path_key(q)) == q)
                .chain(standing.then_some(same))
                .filter(move |&q| net.hop_track_ok(view, q))
        };
        let mut next: Vec<_> = tracks.iter().copied().flat_map(|p| leads(p, step)).collect();
        if next.is_empty() {
            // A second obstruction, or a turn no track can make, would make a single ring misleading.
            // A one-sided branch may only be joined in the opposite direction.
            let joined = |a, b| net.hop_tracks(view, a).any(|p| leads(p, b).next().is_some());
            if place.is_some() || i >= short.len()
                || !(joined(tracks[0], step) || joined(net.reverse_entry(step), net.reverse_entry(tracks[0]))) {
                return None;
            }
            place = Some(net.path_nodes(step).0);
            next.extend(net.hop_tracks(view, step));
        }
        next.sort_unstable();
        next.dedup();
        tracks = next;
    }
    place
}

#[wasm_bindgen]
impl TrackApi {
    /// Rows of from, to, actual m, shortest m, junction lon/lat (NaN if absent), point count and lon/lat pairs.
    pub fn line_detours(&self, id: u32) -> Vec<f64> {
        let net = &self.w.net;
        let mut out = vec![];
        // A one-way circle goes round one way on purpose, so a long hop there is no detour to show.
        if !net.line_ok(id) || net.is_bus(id) || net.is_ferry(id) || self.line_broken(id) {
            return out;
        }
        let Some(d) = net.line_data(id).filter(|d| !line_runs_once(d)) else { return out };
        let edit = net.edit_from(id);
        let view = edit.see(net, &d);
        let frame = net.frame();
        let Some(ls) = self.svc_line(id) else { return out };
        let real_m = |h: &Hop| {
            let run = &ls.runs[h.run];
            Some(visit_s(run, h.end)? - visit_s(run, h.start)?)
        };
        net.each_detour(id, &d, stored_runs(&d), view, real_m, |h, real, least, short| {
            let place = detour_place(net, view, h.arrival, &short, h.onward);
            let (lng, lat) = place.map_or((f64::NAN, f64::NAN), |n| frame.to_lonlat(net.node_x[n as usize], net.node_y[n as usize]));
            let windows: Vec<[f64; 2]> = short.iter().map(|&p| net.path_window(p).unwrap().into()).collect();
            let pts = super::service::sample_path_points(net, &short, &windows, [None; 2], super::runrows::ALT_STEP_M);
            out.extend([h.from as f64, h.to as f64, real, least, lng, lat, (pts.len() / 2) as f64]);
            for pt in pts.chunks_exact(2) {
                let (x, y) = frame.to_lonlat(pt[0], pt[1]);
                out.extend([x, y]);
            }
        });
        out
    }
}

fn station_multi_track(net: &Network, n: u32) -> bool {
    if !net.node_ok(n) {
        return false;
    }
    if let Some((e, _)) = net.anchor_of(n) {
        return net.edge_ok(e) && net.edge_tracks[e as usize] >= 2;
    }
    net.node_ports[n as usize].ends().iter().any(|&c| {
        let e = c >> 1;
        net.edge_ok(e) && net.edge_tracks[e as usize] >= 2
    })
}

fn hop_on_multi_track(net: &Network, hop: &RunHop) -> bool {
    station_multi_track(net, hop.0)
        || station_multi_track(net, hop.1)
        || hop.2.iter().any(|&p| {
            let e = path_edge(p);
            net.edge_ok(e) && net.edge_tracks[e as usize] >= 2
        })
}

fn is_detour(actual_len: f64, actual_time: f64, short_len: f64, short_time: f64) -> bool {
    (short_len > 0.0 && actual_len >= DETOUR_LEN_RATIO * short_len) || (actual_time - short_time >= DETOUR_TIME_S)
}

impl TrackApi {
    /// Snapshot every hop `(from, to, hop_path)` of line `id`'s forward and return runs before a line edit,
    /// so `check_detour_offer` only inspects hops added or changed by this edit (preventing re-nagging on
    /// previously declined detours).
    pub(in crate::track::wasm) fn snapshot_line_hops(&self, id: u32) -> HashSet<RunHop> {
        let mut out = HashSet::new();
        let net = &self.w.net;
        if !net.line_ok(id) || net.is_bus(id) || net.is_ferry(id) {
            return out;
        }
        let Some(d) = net.line_data(id) else { return out };
        let rules = net.line_rules(id);
        let [fwd, ret] = [0, 1].map(|r| crate::track::runs::way_rows(d.circuit.runs(), &d.stops, r).nodes);
        let (own, stands) = (net.line_run_stops(id), net.line_stands(id));
        let e = net.shunt_m(&own);
        out.extend(split_run_hops(net, e, &fwd, &own[0], &stands, &d.path, rules));
        if !(closed(&d.stops) && d.one_way) {
            if let Some(back_path) = net.back_path(id) {
                out.extend(split_run_hops(net, e, &ret, &own[1], &stands, &back_path, rules.for_run(1)));
            }
        }
        out
    }

    /// T-5055: after a rail line's own edit succeeds and changed a hop on 2+ tracks, compare its cheapest cycle on
    /// existing track with the cheapest one laying crossovers; when that is >= 1.5x shorter or >= 2 minutes faster,
    /// lay its crossovers on a sketch, verify the line on them, and store `self.crossover_offer` with `saved_s`.
    pub(in crate::track::wasm) fn check_detour_offer(&mut self, id: u32, before_hops: &HashSet<RunHop>) {
        let net = &self.w.net;
        if !net.line_ok(id) || net.is_bus(id) || net.is_ferry(id) {
            return;
        }
        let Some(d) = net.line_data(id) else { return };
        if !self.snapshot_line_hops(id).iter().any(|h| !before_hops.contains(h) && hop_on_multi_track(net, h)) {
            return;
        }
        // (the line's own view throughout, so it is offered only crossovers it would run over)
        let from = net.edit_from(id);
        let Some(inp) = CycleInput::of(net, id, &d, from.see(net, &d)) else { return };
        let cycle = inp.runs();
        let Some(now) = net.route_cycle(&cycle) else { return };
        let Some(best) = net.propose_cycle(&cycle, &mut Candidates::default()).filter(|p| !p.laid.is_empty()) else { return };
        // (the search's own cost holds its platform leans, which no rider saves; track not laid yet has no other price)
        let Some(now_s) = net.cycle_cost(&cycle, &now.runs) else { return };
        if !is_detour(cycle_len_m(net, &cycle, &now.runs), now_s, cycle_len_m(net, &cycle, &best.cycle.runs), best.cycle.cost_s) {
            return;
        }
        let via_xys = d.circuit.all_vias().map(|(_, _, v)| net.edge_ok(v.piece).then(|| net.via_xy(&v))).collect();
        // (one candidate per round, as an edit lays them: a split piece leaves a second candidate on it a dead id)
        let mut laid = Laid { from, ..Laid::default() };
        let edit = PendingLineEdit::Detour { id, data: d, via_xys };
        let verified = self.lay_used(id, false, &mut laid, |api, laid, again| {
            if !again {
                let mut known = super::turns::seed_known(laid, Some((inp.clone(), Some(now.clone()))));
                let _ = api.lay_input(&inp, false, MidRun::Lay, false, laid, &mut known);
            }
            api.sketch_pending(&edit, laid)
        });
        let after = verified.then_some(()).and_then(|_| {
            let net = &self.w.net;
            let d = net.line_data(id)?;
            let inp = CycleInput::of(net, id, &d, laid.see(net, &d))?;
            net.cycle_cost(&inp.runs(), &net.route_cycle(&inp.runs())?.runs)
        });
        let saved_s = after.map_or(0.0, |after_s| now_s - after_s);
        let offered = saved_s > 1.0 && laid.specs.len() == laid.singles.len();
        let price = self.price_laid(&mut laid, offered);
        if offered {
            self.set_offer(CrossoverOffer { line: id, price, previews: laid.previews, specs: laid.specs, edit, pre_ops: vec![], saved_s: Some(saved_s) });
        }
    }
}

#[cfg(test)]
#[path = "detour_tests.rs"]
pub(in crate::track::wasm) mod detour_tests;
