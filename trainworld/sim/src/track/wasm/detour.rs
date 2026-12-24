//! T-5055 (Stage 3 of notes/T-3975-split.md): crossover offer when a line's own edit leaves it running a long way
//! round for want of a crossover.
//!
//! Runs ONLY on the edited line's own stop/platform/via/route edit (invoked from `run_line_turnbacks_kind`
//! after a rail edit succeeds), never on track-edit reroutes of other lines. With automatic crossovers on the edit has
//! laid what pays already (`lay_edit`); else the player builds the crossover(s) or keeps the longer route.
//! T-5415: the long way round is measured on the line's whole cycle (`route_cycle`), as it stands against the cheapest
//! proposed cycle (`propose_cycle`), so the detour and the turnbacks are priced by one rule.

use super::*;
use crate::track::net::{Candidates, Cycle};

/// Detour length ratio trigger: offer when the line's cycle is >= 1.5x as long as the one with crossovers.
pub(super) const DETOUR_LEN_RATIO: f64 = 1.5;
/// Detour time trigger (s): offer when the line's cycle is >= 2 minutes slower than the one with crossovers.
pub(super) const DETOUR_TIME_S: f64 = 120.0;

/// One stop-to-stop hop of a live run path.
pub(in crate::track::wasm) type RunHop = (u32, u32, Vec<PathEntry>);

fn split_run_hops(net: &Network, stops: &[u32], own: &[u32], path: &[PathEntry], rules: StopRules) -> Vec<RunHop> {
    if stops.len() < 2 || path.is_empty() {
        return vec![];
    }
    let sn = net.stop_nodes_for(path, own);
    let turns = net.stop_turns(&sn, path);
    let Some((at, stopped)) = net.match_rows(&sn.nodes, stops, own, &turns, rules, path) else {
        return vec![];
    };
    let active: Vec<(usize, u32)> = stops.iter().enumerate().filter(|&(k, _)| stopped[k]).map(|(k, &st)| (at[k], st)).collect();
    active.windows(2).filter(|w| w[0].0 < w[1].0 && w[1].0 <= path.len()).map(|w| (w[0].1, w[1].1, path[w[0].0..w[1].0].to_vec())).collect()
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
        let fwd = crate::track::runs::run_nodes(&d.runs, &d.stops, 0);
        let own = net.line_run_stops(id);
        out.extend(split_run_hops(net, &fwd, &own[0], &d.path, rules));
        if !(closed(&d.stops) && d.one_way) {
            if let Some((back_stops, back_path)) = net.back_run(id) {
                out.extend(split_run_hops(net, &back_stops, &own[1], &back_path, rules.for_run(1)));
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
        let Some(now) = net.route_cycle(&inp.runs()) else { return };
        let Some(best) = net.propose_cycle(&inp.runs(), &mut Candidates::default()).filter(|p| !p.laid.is_empty()) else { return };
        let len = |c: &Cycle| c.runs.iter().flatten().map(|&p| net.entry_len(p)).sum::<f64>();
        // (the search's own cost holds its platform leans, which no rider saves; track not laid yet has no other price)
        let Some(now_s) = net.cycle_cost(&inp.runs(), &now.runs) else { return };
        if !is_detour(len(&now), now_s, len(&best.cycle), best.cycle.cost_s) {
            return;
        }
        let via_xys = d.vias.iter().map(|v| net.edge_ok(v.piece).then(|| net.via_xy(v))).collect();
        // (one candidate per round, as an edit lays them: a split piece leaves a second candidate on it a dead id)
        let mut laid = Laid { from, ..Laid::default() };
        let mut known = super::turns::seed_known(&laid, Some((inp.clone(), Some(now.clone()))));
        let _ = self.lay_input(&inp, false, MidRun::Lay, false, &mut laid, &mut known);
        let fits = !laid.singles.is_empty();
        let edit = PendingLineEdit::Detour { id, data: d, via_xys };
        let verified = fits.then(|| build_pending_line(&self.w.net, &edit, &laid)).flatten().and_then(|(lid, mut ld)| {
            self.w.net.fit_kind(lid, &mut ld);
            self.w.sketch(Op::Line { id: lid, data: Some(ld) }, true).ok()
        });
        let after = verified.as_ref().and_then(|_| {
            let net = &self.w.net;
            let d = net.line_data(id)?;
            let inp = CycleInput::of(net, id, &d, laid.see(net, &d))?;
            net.cycle_cost(&inp.runs(), &net.route_cycle(&inp.runs())?.runs)
        });
        let saved_s = after.map_or(0.0, |after_s| now_s - after_s);
        let price: f64 = laid.singles.iter().map(|&s| self.w.net.edge_cost[s as usize]).sum();
        if let Some(inv) = verified {
            self.w.unsketch(inv);
        }
        self.unsketch_laid(&mut laid);
        self.release(&laid.nodes, &laid.edges);
        if saved_s > 1.0 && laid.specs.len() == laid.singles.len() {
            self.set_offer(CrossoverOffer { line: id, price, previews: laid.previews, specs: laid.specs, edit, pre_ops: vec![], saved_s: Some(saved_s) });
        }
    }
}

#[cfg(test)]
#[path = "detour_tests.rs"]
pub(in crate::track::wasm) mod detour_tests;
